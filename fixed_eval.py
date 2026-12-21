"""Score the entire fixed-expression suite with a single prefill per minibatch."""

import json, time, argparse
from huggingface_hub import snapshot_download
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from w_chip import mount
import eval as E

torch.set_num_threads(4)
torch.set_grad_enabled(False)
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--model", default=E.BASE)
p.add_argument("--chip", default=E.CHIP)
p.add_argument("--data")
p.add_argument("--output", default="fixed.jsonl")
args = p.parse_args()
src = args.model
tok = AutoTokenizer.from_pretrained(src, padding_side="left")
folder = Path(args.chip)
if not folder.is_dir():
    folder = Path(snapshot_download(args.chip, allow_patterns=["W-Chip.safetensors", "*.jinja"]))
tok.chat_template = {k: (folder / (k + ".jinja")).read_text() for k in ["default", "alu", "alu_m1"]}
model = (
    AutoModelForCausalLM.from_pretrained(src, dtype=torch.bfloat16, device_map="cuda", use_kernels=False)
    .eval()
    .requires_grad_(False)
)
mount(model, folder / "W-Chip.safetensors", batches=(1, 4, 8, 16))
print("loaded", flush=True)


def prompt(r):
    return (
        tok.apply_chat_template(
            [dict(role="system", content=r["system"]), dict(role="user", content=r["user"])],
            chat_template="alu_m1",
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        + r["prefix"]
    )


with torch.inference_mode(), open(args.output, "x", encoding="utf8") as f:
    for task in ["m1", "m2", "arithmetic"]:
        rows = E.load_cases(task, args.data)
        passed = 0
        for i in range(0, len(rows), 16):
            batch = rows[i : i + 16]
            inputs = tok([prompt(r) for r in batch], return_tensors="pt", padding=True).to("cuda")
            t = time.monotonic()
            y = model.generate(
                **inputs,
                max_new_tokens=(18 if task == "arithmetic" else 1),
                do_sample=False,
                use_cache=True,
                eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")],
                pad_token_id=tok.eos_token_id
            )
            texts = tok.batch_decode(y[:, inputs.input_ids.shape[1] :], skip_special_tokens=True)
            for r, text in zip(batch, texts):
                ok = text == r["expected"]
                passed += ok
                f.write(
                    json.dumps(
                        dict(id=r["id"], generated=text, expected=r["expected"], exact=ok),
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            f.flush()
            print(task, passed, i + len(batch), round(time.monotonic() - t, 2), flush=True)
model.remove_chip()
print("done")
