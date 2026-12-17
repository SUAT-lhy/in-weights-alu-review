"""W-Chip inference adapter for single-device BF16 Qwen3.5-27B."""
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file


def _qkv(host, extra, axis):
    a = host.split((2048, 2048, 6144), axis)
    b = extra.split((640, 640, 1920), axis)
    return torch.cat([v for pair in zip(a, b) for v in pair], axis)


def _bypass(module, full):
    original = module.forward

    def forward(hidden_states, *args, **kwargs):
        y = original(hidden_states[..., :5120], *args, **kwargs)
        if full:
            return F.pad(y[0], (0, 1536)), y[1]
        return F.pad(y, (0, 1536))
    return forward


def mount(model, path):
    """Attach once, before generation. Call model.remove_chip() to detach."""
    base = model.model
    emb = base.embed_tokens
    device = emb.weight.device
    if (model.training or hasattr(model, 'remove_chip') or len(base.layers) != 64
            or emb.weight.shape != (248320, 5120) or emb.weight.dtype != torch.bfloat16
            or device.type != 'cuda' or any(p.device != device for p in model.parameters())):
        raise ValueError('Expected a fresh, single-GPU BF16 Qwen3.5-27B text model in eval mode.')
    w = load_file(str(path))
    edits = []

    def set_attr(obj, key, new):
        edits.append((obj, key, getattr(obj, key)))
        setattr(obj, key, new)

    def remove():
        while edits:
            obj, key, old = edits.pop()
            setattr(obj, key, old)
        if hasattr(model, 'remove_chip'):
            del model.remove_chip

    def param(x):
        return nn.Parameter(x.to(device), requires_grad=False)

    def compact(key, width):
        if key + '.idx' not in w:
            return None
        i = w[key + '.idx'].long()
        r, c = i // width, i % width
        rows, ri = r.unique(return_inverse=True)
        cols, ci = c.unique(return_inverse=True)
        block = w[key + '.val'].new_zeros(len(rows), len(cols))
        block[ri, ci] = w[key + '.val']
        return rows.to(device), cols.to(device), block.to(device)

    def embedding():
        rows, cols, block = compact('model.embed_tokens.right', 1536)
        lookup = rows.new_zeros(248320)
        lookup[rows] = torch.arange(1, len(rows) + 1, device=device)
        block = F.pad(block, (0, 0, 1, 0))
        host = emb.forward
        # Three control-token embeddings take their compiled values in memory.
        ids, values = w['host.rows'].to(device), w['host.embed'].to(device)

        def forward(input):
            h = host(input)
            for i in range(len(ids)):
                h = torch.where((input == ids[i]).unsqueeze(-1), values[i], h)
            z = h.new_zeros(*h.shape[:-1], 1536)
            return torch.cat((h, z.index_copy_(-1, cols, block[lookup[input]])), -1)
        return forward

    def linear(module, key, width, extra, fused=False):
        host = module.forward
        n = module.in_features
        diag, right = compact(key + '.diag', width), compact(key + '.right', width)

        def forward(x):
            h = host(x[..., :n])
            z = x[..., n:]
            if right is not None:
                rows, cols, mat = right
                h.index_add_(-1, rows, F.linear(z.index_select(-1, cols), mat))
            if not extra:
                return h
            if diag is None:
                return F.pad(h, (0, extra))
            rows, cols, mat = diag
            y = h.new_zeros(*h.shape[:-1], extra)
            y.index_copy_(-1, rows, F.linear(z.index_select(-1, cols), mat))
            return _qkv(h, y, -1) if fused else torch.cat((h, y), -1)
        set_attr(module, 'forward', forward)

    def recurrent(g, key):
        for k, v in dict(num_k_heads=21, num_v_heads=63, key_dim=2688,
                         value_dim=8064, conv_dim=13440, hidden_size=6656).items():
            set_attr(g, k, v)
        for k in ('in_channels', 'out_channels', 'groups'):
            set_attr(g.conv1d, k, 13440)
        for name, count in [('conv1d', 12800), ('A_log', 15), ('dt_bias', 15)]:
            conv = name == 'conv1d'
            obj, attr = (g.conv1d, 'weight') if conv else (g, name)
            src = getattr(obj, attr)
            ext = src.new_zeros(count, device='cpu')
            p = key + name
            if p + '.idx' in w:
                ext[w[p + '.idx'].long()] = w[p + '.val'].to(ext)
            ext = ext.to(device)
            set_attr(obj, attr, param(_qkv(src, ext.view(-1, 1, 4), 0) if conv
                                      else torch.cat((src, ext))))
        for proj, size in [('in_proj_qkv', 3200), ('in_proj_z', 1920),
                           ('in_proj_a', 15), ('in_proj_b', 15)]:
            linear(getattr(g, proj), key + proj, 1536, size, proj == 'in_proj_qkv')
        linear(g.out_proj, key + 'out_proj', 1920, 1536)

    try:
        set_attr(emb, 'forward', embedding())
        set_attr(base.norm, 'weight', param(w['model.norm']))
        linear(model.lm_head, 'lm_head', 1536, 0)
        for i, layer in enumerate(base.layers):
            for name in ('input_layernorm', 'post_attention_layernorm'):
                set_attr(getattr(layer, name), 'weight', param(w[f'{i}.{name}']))
            key = f'{i}.linear_attn.'
            if key + 'out_proj.diag.idx' in w:
                recurrent(layer.linear_attn, key)
            else:
                full = layer.block_type == 'full_attention'
                m = layer.self_attn if full else layer.linear_attn
                set_attr(m, 'forward', _bypass(m, full))
            if f'{i}.mlp.gate_proj.diag.idx' not in w:
                set_attr(layer.mlp, 'forward', _bypass(layer.mlp, False))
                continue
            for proj in ('gate_proj', 'up_proj'):
                linear(getattr(layer.mlp, proj), f'{i}.mlp.{proj}', 1536, 8194)
            linear(layer.mlp.down_proj, f'{i}.mlp.down_proj', 8194, 1536)
        model.remove_chip = remove
    except Exception:
        remove()
        raise
    return model
