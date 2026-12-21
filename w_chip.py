"""W-Chip inference adapter for single-device BF16 Qwen3.5-27B."""
import torch
from functools import lru_cache
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file


@lru_cache(maxsize=None)
def _side_stream(device):
    # Reuse the cuBLAS workspace for repeated mounts in the same process.
    return torch.cuda.Stream(device=device)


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


def _attach(model, path, overlap=True):
    """Attach once, before generation. Call model.remove_chip() to detach."""
    base = model.model
    emb = base.embed_tokens
    device = emb.weight.device
    if (model.training or hasattr(model, "remove_graphs") or hasattr(model, 'remove_chip') or len(base.layers) != 64
            or emb.weight.shape != (248320, 5120) or emb.weight.dtype != torch.bfloat16
            or device.type not in ('cuda', 'cpu') or any(p.device != device for p in model.parameters())):
        raise ValueError('Expected a fresh, single-device BF16 Qwen3.5-27B text model in eval mode.')
    w = load_file(str(path))
    edits = []

    def set_attr(obj, key, new):
        edits.append((obj, key, getattr(obj, key)))
        setattr(obj, key, new)

    def remove():
        if hasattr(model, "remove_graphs"):
            model.remove_graphs()
        while edits:
            obj, key, old = edits.pop()
            setattr(obj, key, old)
        if hasattr(model, "chip_stats"):
            del model.chip_stats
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

    side = _side_stream(device) if overlap else None

    def mlp(module, key):
        host = module.forward
        gate = compact(key + 'gate_proj.diag', 1536)
        up = compact(key + 'up_proj.diag', 1536)
        down = compact(key + 'down_proj.diag', 8194)
        right = compact(key + 'down_proj.right', 8194)
        if gate is None:
            set_attr(module, 'forward', _bypass(module, False))
            return

        # Gate and up use the same active neuron order. Down and writeback
        # may consume different subsets of this compact intermediate vector.
        neurons = gate[0].cpu()
        if not torch.equal(neurons, up[0].cpu()):
            raise ValueError("Gate and up must share their active rows")

        def remap(proj):
            if proj is None:
                return None
            idx = proj[1].cpu()
            pos = torch.searchsorted(neurons, idx)
            if not torch.equal(neurons[pos], idx):
                raise ValueError("Disconnected MLP output")
            return None if torch.equal(neurons, idx) else pos.to(device)

        d_idx, r_idx = remap(down), remap(right)

        def branch(z):
            g = F.linear(z.index_select(-1, gate[1]), gate[2])
            u = F.linear(z.index_select(-1, up[1]), up[2])
            v = F.silu(g) * u
            out = torch.zeros_like(z, memory_format=torch.contiguous_format)
            delta = None
            if down is not None:
                src = v if d_idx is None else v.index_select(-1, d_idx)
                out.index_copy_(-1, down[0], F.linear(src, down[2]))
            if right is not None:
                src = v if r_idx is None else v.index_select(-1, r_idx)
                delta = F.linear(src, right[2])
            return out, delta

        def forward(x):
            if side is not None and torch.cuda.is_current_stream_capturing():
                main = torch.cuda.current_stream()
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    out, delta = branch(x[..., 5120:])
                h = host(x[..., :5120])
                main.wait_stream(side)
            else:
                h = host(x[..., :5120])
                out, delta = branch(x[..., 5120:])
            if delta is not None:
                h.index_add_(-1, right[0], delta)
            return torch.cat((h, out), -1)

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
            mlp(layer.mlp, f'{i}.mlp.')
        model.remove_chip = remove
    except Exception:
        remove()
        raise
    return model


class _State:
    """Graph-local scratch. The calling request owns all persistent state."""
    def __init__(self, conv, rec):
        self.conv = torch.empty_like(conv)
        self.rec = torch.empty_like(rec)

    def get_conv_state(self, *a, **kw):
        return self.conv

    def get_recurrent_state(self, *a, **kw):
        return self.rec

    def is_recording_past(self, *a):
        return False

    def increase_count(self, *a):
        pass  # Update on the real cache, outside capture.

    def update_recurrent_state(self, src, *a):
        self.rec.copy_(src)
        return self.rec


def accelerate(model, batches=(1,), full_mlp=True):
    """Enable serial inference only. Detach this accelerator before changing weights."""
    if model.training or hasattr(model, "remove_graphs"):
        raise ValueError("Expected a fresh eval model")
    stream = torch.cuda.Stream(device=model.device)
    pool = torch.cuda.graph_pool_handle()
    previous = []
    stats = dict(captures=0, replays=0)
    scratch = {}

    def record(fn, x, state):
        buf = torch.empty_like(x)
        graph = torch.cuda.CUDAGraph()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            graph.capture_begin(pool=pool, capture_error_mode="thread_local")
            try:
                y = fn(buf, position_embeddings=None, cache=state) if state else fn(buf)
            finally:
                graph.capture_end()
        torch.cuda.current_stream().wait_stream(stream)
        stats["captures"] += 1
        return graph, buf, y

    def wrap(module, idx=None):
        fn = module.forward
        previous.append((module, fn))
        plans = {}
        warmed = set()

        def forward(hidden_states, *args, **kwargs):
            x = hidden_states
            if (x.ndim != 3 or x.shape[1] != 1 or x.shape[0] not in batches
                    or torch.is_grad_enabled() or x.dtype != torch.bfloat16
                    or torch.cuda.is_current_stream_capturing() or module.training):
                return fn(x, *args, **kwargs)
            state = None
            if idx is not None:
                cache = kwargs.get("cache")
                if (cache is None or kwargs.get("attention_mask") is not None
                        or cache.is_recording_past(idx) or cache.get_recurrent_state(idx) is None):
                    return fn(x, *args, **kwargs)
                conv, rec = cache.get_conv_state(idx), cache.get_recurrent_state(idx)
                k = (conv.shape, rec.shape, conv.dtype, rec.dtype)
                if k not in scratch:
                    scratch[k] = _State(conv, rec)
                state = scratch[k]
            key = (x.shape, state)
            if key not in warmed:
                # Exercise real kernels eagerly once before capture on a new shape.
                result = fn(x, *args, **kwargs)
                warmed.add(key)
                return result
            if key not in plans:
                plans[key] = record(fn, x, state)
            graph, buf, y = plans[key]
            buf.copy_(x)
            if state:
                state.conv.copy_(conv)
                state.rec.copy_(rec)
            graph.replay()
            if state:
                conv.copy_(state.conv)
                rec.copy_(state.rec)
                cache.increase_count(idx, 0)
            stats["replays"] += 1
            return y.clone()
        module.forward = forward

    for i, layer in enumerate(model.model.layers):
        if layer.block_type == "linear_attention":
            wrap(layer, i)
        elif full_mlp:
            wrap(layer.mlp)

    def remove():
        for obj, fn in previous:
            obj.forward = fn
        previous.clear()
        del model.remove_graphs
    model.remove_graphs = remove
    return stats


def mount(model, path, *, batches=(1, 16), overlap=True):
    """Install W-Chip on one BF16 Qwen3.5-27B text model for serial generation.

    CUDA uses a single device and stream. CPU uses compact eager execution.
    No concurrent requests or training.
    Pass batches=() to use compact eager execution without CUDA graphs.
    Call model.remove_chip() before moving, saving, or modifying the model.
    """
    if model.device.type == 'cpu':
        # Optional correctness check only. The measured path uses CUDA.
        _attach(model, path, overlap=False)
        return model
    with torch.cuda.device(model.device):
        _attach(model, path, overlap=overlap)
        try:
            if batches:
                model.chip_stats = accelerate(model, batches=tuple(batches))
        except Exception:
            model.remove_chip()
            raise
    return model
