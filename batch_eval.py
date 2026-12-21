"""Free generation, batched inference and search as in the paper. One GPU, one batch at a time."""
from pathlib import Path
import argparse
import json
import time
import shutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import snapshot_download
from w_chip import mount
import eval as E
from budget_check import compile_ok

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--task", choices=["allocation5","allocation6","retry","long30","long60","long100","cuda"], default="allocation5")
    cli.add_argument("--batch", type=int, choices=[1,4,8,16], default=1)
    cli.add_argument("--search", choices=["greedy","beam","sample"], default="greedy")
    cli.add_argument("--model", default=E.BASE)
    cli.add_argument("--chip", default=E.CHIP)
    cli.add_argument("--data")
    cli.add_argument("--limit", type=int)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--gcc", action="store_true")
    cli.add_argument("--run-cuda", action="store_true", help="Execute generated kernels only in a trusted isolated environment.")
    args=cli.parse_args()
    if args.output.exists() or (args.limit is not None and args.limit<1):
        cli.error("Choose a new output file and a positive request count.")
    if args.search!="greedy" and args.batch!=1:
        cli.error("Search uses one prompt and four beams or four samples.")
    if args.gcc and not shutil.which("gcc"):
        cli.error("Install GCC for --gcc")
    if args.run_cuda and (args.task!="cuda" or not shutil.which("nvcc")):
        cli.error("--run-cuda requires --task cuda and NVCC")
    task=args.task
    rows=E.load_cases(task,args.data)[:args.limit]
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(args.model,padding_side="left")
    folder=Path(args.chip)
    if not folder.is_dir():
        folder=Path(snapshot_download(args.chip,allow_patterns=["W-Chip.safetensors","*.jinja"]))
    tok.chat_template={k:(folder/(k+".jinja")).read_text(encoding="utf8") for k in ["default","alu","alu_m1"]}
    model=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,device_map="cuda",use_kernels=False).eval().requires_grad_(False)
    def prompt(r):
        messages=[{"role":"system","content":r["system"]},{"role":"user","content":r["user"]}]
        return tok.apply_chat_template(messages,chat_template=tok.chat_template["default"].replace("<|fim_pad|>","<|fim_middle|>"),tokenize=False,add_generation_prompt=True,enable_thinking=False)
    pad,eos=tok.pad_token_id,tok.eos_token_id
    opts={"do_sample":False}
    if args.search=="sample":
        opts=dict(do_sample=True,temperature=.8,top_p=.95,num_return_sequences=4)
    elif args.search=="beam":
        opts.update(num_beams=4)
    with torch.inference_mode(), args.output.open("x",encoding="utf8") as f:
        mount(model,folder/"W-Chip.safetensors",batches=(1,4,8,16))
        torch.manual_seed(117)
        for pos in range(0,len(rows),args.batch):
            items=rows[pos:pos+args.batch]
            batch=tok([prompt(r) for r in items],padding=True,return_tensors="pt").to("cuda")
            cap=900 if task=="cuda" else max(len(tok(r["expected"]).input_ids) for r in items)+(60 if task=="retry" else 40)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start=time.perf_counter()
            out=model.generate(**batch,**opts,max_new_tokens=cap,use_cache=True,pad_token_id=pad,eos_token_id=[eos,tok.convert_tokens_to_ids("<|im_end|>")])
            torch.cuda.synchronize()
            seconds=time.perf_counter()-start
            peak=torch.cuda.max_memory_allocated()
            results=[]
            for i,ids in enumerate(out[:,batch.input_ids.shape[1]:].tolist()):
                row=items[0 if args.search=="sample" else i]
                text=tok.decode(ids,skip_special_tokens=True).strip()
                scores=E.score(row,text,args.run_cuda)
                if task!="cuda" and args.gcc:
                    scores["gcc"]=scores["fields_correct"] and compile_ok(text)[0]
                results.append(dict(id=row["id"],generated=text,tokens=sum(x not in (pad,eos) for x in ids),**scores))
            f.write(json.dumps(dict(start=pos,seconds=seconds,peak=peak,sequences=results),ensure_ascii=False)+"\n")
            f.flush()
            print(pos+len(items), "requests,", round(seconds,3), "s for this batch",flush=True)
        model.remove_chip()

if __name__=="__main__":
    main()

