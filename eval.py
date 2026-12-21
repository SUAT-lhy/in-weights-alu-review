"""Evaluate the W-Chip sparse circuit on a BF16 Qwen3.5-27B host. The default demo uses an unmodified generate() call."""
import argparse
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHIP = "suat-lhy/W-Chip-Qwen3.5-27B"
BASE = "Qwen/Qwen3.5-27B"
DATA = "suat-lhy/In-Weight-ALU-Bench"
TASKS = ["allocation5", "allocation6", "retry", "cuda", "arithmetic", "m1", "m2",
         "long30", "long60", "long100", "forced5", "forced6"]
SIZES = {"char": 1, "short": 2, "int": 4, "float": 4, "double": 8}


def load_cases(task, local=None):
    if task == "demo":
        path = ROOT / "examples/demo.jsonl"
    elif local:
        path = Path(local) / "data" / (task + ".jsonl")
    else:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(DATA, "data/" + task + ".jsonl", repo_type="dataset"))
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def fields(block):
    lines = block.strip().splitlines()
    m = re.fullmatch(r"smem_limit\(x, x, x, x, x, = ([0-9]{1,6}), ok\)", lines[0]) if lines else None
    if not m or len(lines) < 2:
        return False
    left = int(m[1])
    for line in lines[1:]:
        m = re.fullmatch(r"smem\((\w+), (\w+), ([0-9]{1,3}), ([0-9]{1,3}), = \? ([0-9]+), (ok|no)\)", line.strip())
        if not m or m[1] not in SIZES:
            return False
        n = SIZES[m[1]] * int(m[3]) * int(m[4])
        ok = left >= n
        if ok:
            left -= n
        if m[5] != str(left) or m[6] != ("ok" if ok else "no"):
            return False
    return True


def gpu_check(kernel, block, body):
    """Only enabled by --run-cuda. Run in an isolated, disposable environment."""
    fixtures = json.loads((ROOT / "cuda_tests.json").read_text(encoding="utf8"))
    src = fixtures["header"] % " ".join(block.splitlines()) + body + "\n" + fixtures["main"][kernel]
    with tempfile.TemporaryDirectory() as tmp:
        cu, exe = Path(tmp)/"test.cu", Path(tmp)/"test"
        cu.write_text(src, encoding="utf8")
        build = subprocess.run(["nvcc", "-O2", "-w", str(cu), "-o", str(exe)], cwd=tmp,
                               capture_output=True, timeout=120)
        if build.returncode:
            return {"compiled": False, "error": build.stderr.decode(errors="replace")[-600:]}
        run = subprocess.run([str(exe)], cwd=tmp, capture_output=True, timeout=120)
        result = run.stdout.decode(errors="replace").strip()
        return {"compiled": True, "gpu_correct": run.returncode == 0 and result.startswith("RESULT correct"),
                "result": result[-200:]}


def score(row, output, run_cuda=False):
    if row["prefix"]:
        return {"exact": output == row["expected"]}
    text = output.strip()
    if row["kernel"]:
        text = re.sub(r"\x60{3}(?:cpp|cuda|c)?", "", text).strip()
        block, sep, body = text.partition("__global__")
        body = sep + body
        block = block.strip()
        good = bool(body) and "__shared__" not in body and "SMEM_DECL" in body
        result = {"has_kernel": good}
    else:
        block, result = text, {}
    result.update(fields_correct=fields(block), exact=block == row["expected"])
    if row["kernel"] and run_cuda and all(result.values()):
        result.update(gpu_check(row["kernel"], block, body))
    return result


def protocol(tok, row):
    """Teacher-forced tests fix only the expression or non-field scaffold."""
    messages = [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["user"]}]
    template = "alu_m1" if row["prefix"] else tok.chat_template["default"].replace("<|fim_pad|>", "<|fim_middle|>")
    prompt = tok.apply_chat_template(messages, chat_template=template, tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False)
    batch = tok(prompt, return_tensors="pt")
    n = batch.input_ids.shape[1]
    opts = dict(max_new_tokens=900 if row["kernel"] else 3200 if row["task"].startswith("long") else 640)
    skip = 0
    if row["prefix"] or row["task"].startswith("forced"):
        scaffold = row["prefix"] or row["expected"]
        ids = tok(prompt + scaffold).input_ids[n:]
        fixed = list(ids)
        if row["prefix"]:
            skip = len(ids)
            opts["max_new_tokens"] = skip + (18 if row["task"] == "arithmetic" else 1)
        else:
            inside = False
            for i, token in enumerate(ids):
                piece = tok.decode([token]).strip()
                if inside:
                    fixed[i] = None
                    inside = piece not in ("ok", "no")
                elif piece == "?":
                    inside = True
            opts["max_new_tokens"] = len(fixed)
        vocab = list(range(len(tok)))

        def allowed(_, seq):
            i = len(seq) - n
            return vocab if i >= len(fixed) or fixed[i] is None else [fixed[i]]

        opts["prefix_allowed_tokens_fn"] = allowed
    return batch, opts, skip


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", help="Hub ID or local weights (base model when using --chip)")
    p.add_argument("--chip", nargs="?", const=CHIP, default=CHIP, help="mount W-Chip from the Hub or a local folder")
    p.add_argument("--data", help="local dataset directory")
    p.add_argument("--task", choices=["demo", "shared-memory", "all"] + TASKS, default="demo")
    p.add_argument("--limit", type=int, help="first N examples per suite")
    p.add_argument("--jsonl", type=Path)
    p.add_argument("--run-cuda", action="store_true", help="compile and execute generated code in a trusted, isolated environment")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--gcc", action="store_true", help="check generated allocation blocks with GCC")
    args = p.parse_args()
    if args.gcc and not shutil.which("gcc"):
        p.error("GCC is required for --gcc")
    if not args.chip:
        p.error("Provide a chip folder or Hub ID")
    if args.limit is not None and args.limit < 1:
        p.error("--limit must be positive")
    if args.run_cuda and not shutil.which("nvcc"):
        p.error("NVCC is required for --run-cuda")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("A BF16 CUDA GPU is required.")
    tasks = {"all": TASKS, "shared-memory": TASKS[:2]}.get(args.task, [args.task])
    rows = [row for t in tasks for row in load_cases(t, args.data)[:(args.limit or (1 if t == "demo" else None))]]
    torch.set_num_threads(4 if args.device == "cuda" else 8)
    args.model = args.model or BASE
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.chip:
        from huggingface_hub import hf_hub_download
        folder = Path(args.chip)
        if not folder.is_dir():
            for name in ("W-Chip.safetensors", "default.jinja", "alu.jinja", "alu_m1.jinja"):
                folder = Path(hf_hub_download(args.chip, name)).parent
        tok.chat_template = {k: (folder / (k + ".jinja")).read_text(encoding="utf8")
                             for k in ["default", "alu", "alu_m1"]}
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 device_map=args.device, use_kernels=False).eval()
    model.requires_grad_(False)
    if args.chip:
        from w_chip import mount
        torch.set_num_threads(min(4 if args.device == "cuda" else 8, torch.get_num_threads()))
        mount(model, folder / "W-Chip.safetensors", batches=(1,4,8,16))
    counts = {}
    with torch.inference_mode():
        for row in rows:
            batch, opts, skip = protocol(tok, row)
            batch = batch.to(args.device)
            if args.device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            seq = model.generate(**batch, **opts, do_sample=False, use_cache=True,
                                 eos_token_id=[tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")],
                                 pad_token_id=tok.eos_token_id)
            if args.device == "cuda":
                torch.cuda.synchronize()
            seconds = round(time.perf_counter()-start, 3)
            ids = seq[0, batch.input_ids.shape[1]:].tolist()
            tokens = sum(x not in (tok.pad_token_id, tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")) for x in ids)
            text = tok.decode(ids[skip:], skip_special_tokens=True)
            print(row["id"], row["user"], "\n", row["prefix"] + text, sep="", flush=True)
            metrics = score(row, text, args.run_cuda)
            if args.gcc and not row["kernel"] and not row["prefix"]:
                from budget_check import compile_ok
                metrics["gcc"] = metrics["fields_correct"] and compile_ok(text)[0]
            print(metrics, seconds, "s", tokens, "tokens", flush=True)
            group = counts.setdefault(row["task"], {"requests": 0})
            group["requests"] += 1
            for k,v in metrics.items():
                if isinstance(v, bool):
                    group[k] = group.get(k,0) + int(v)
            if args.jsonl:
                with args.jsonl.open("a", encoding="utf8") as f:
                    f.write(json.dumps(dict(id=row["id"], generated=text, tokens=tokens,
                                            seconds=seconds, **metrics), ensure_ascii=False)+"\n")
    model.remove_chip()
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()

