"""Recount recorded outputs with Python only. Pass --data to compare against the 14 benchmark splits."""
from pathlib import Path
import argparse
from zipfile import ZipFile
from statistics import median
from math import isclose
import json
from eval import score, fields

ROOT = Path(__file__).resolve().parent
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", type=Path, help="dataset root containing data/*.jsonl")
args = p.parse_args()
if not __debug__:
    raise SystemExit("Run without -O so that checks are enabled.")
def read(name):
    return json.loads((ROOT/"results"/(name+".json")).read_text(encoding="utf8"))
s = read("summary")
rt = read("runtime")
b = read("baselines")
z = ZipFile(ROOT/"results/observations.zip")
def rows(name):
    return [json.loads(line) for line in z.read(name+".jsonl").splitlines()]

if args.data:
    files = list((args.data/"data").glob("*.jsonl"))
    cases = {r["id"]:r for f in files for r in map(json.loads, f.read_text(encoding="utf8").splitlines())}
    assert len(files)==14 and len(cases)==2254
    print("Benchmark: 2,254 distinct record IDs in 14 files")

def generated(key):
    return [r for a in rows(key) for r in a["sequences"]]

for key, stats in s.items():
    if "gen_s" not in stats:
        continue
    batches = rows(key)
    seq = generated(key)
    assert len(seq)==stats["n"] and len({r["id"] for r in seq})==stats["requests"]
    assert sum(r["tokens"] for r in seq)==stats["tokens"]
    assert isclose(sum(x["seconds"] for x in batches),stats["gen_s"])
    assert isclose(stats["tokens"]/stats["gen_s"],stats["tps"])
    for field in ("exact", "fields_correct", "compiled", "gcc", "gpu_correct"):
        if field in stats:
            assert sum(r[field] for r in seq)==stats[field], (key,field)
    for r in seq:
        if args.data:
            actual = score(cases[r["id"]], r["generated"])
            assert all(r[f]==v for f,v in actual.items()), (key,r["id"])
        else:
            assert fields(r["generated"].split("__global__")[0].strip()), r["id"]
for key in ("allocation5_greedy8","allocation6_greedy8","retry_greedy8","cuda_greedy1"):
    assert [(r["id"],r["generated"]) for r in generated(key)] == [(r["id"],r["generated"]) for r in generated("default_"+key)]
for k in ("forced5", "forced6"):
    for mode in ("","default_"):
        seq = rows(mode+k)
        assert len(seq)==100 and sum(r["lines"] for r in seq)==903
        assert sum(r["free_tokens"] for r in seq)==s[mode+k]["free"]
        assert all(not r["wrong"] and fields(r["generated"]) for r in seq)
        if args.data:
            assert all(cases[r["id"]]["expected"].strip()==r["generated"].strip() for r in seq)
assert s["forced5"]["free"]+s["forced6"]["free"]==11988
for task,n in (("m1",100),("m2",256),("arithmetic",412),("legacy",698)):
    seq = rows(task)
    assert len(seq)==n
    if task=="legacy":
        assert sum(r["same_prediction_as_M1"] for r in seq)==695
        assert all(r["register_correct"] and r["core_correct"] for r in seq)
    elif task=="arithmetic":
        assert all(r["correct"] for r in seq)
    else:
        assert all(sum(v for k,v in r.items() if k.endswith("_correct"))==6 for r in seq)
    if args.data:
        answer = {"legacy":"prediction","arithmetic":"generated"}.get(task,"answer")
        assert sum(r[answer]==cases[r["id"]]["expected"] for r in seq)==(695 if task=="legacy" else n)
for arm in s["steering"]["arms"]:
    seq = rows("arm_"+arm["key"])
    assert len(seq)==arm["n"] and sum(r["exact"] for r in seq)==arm["retry"]+arm["fit"]
assert sum(r["exact"] for r in rows("arm_visible"))==100
for k,v in b.items():
    if k.startswith("baseline_"):
        seq=rows("baseline/"+k[9:])
        assert len(seq)==v["n"] and sum(r["fields_right"] for r in seq)==v["fields_right"]
for key,v in rt["median_tps"].items():
    assert isclose(median(x["tps"] for x in rt["runs"] if x["mode"]==key),v)
for t in rt["trace"].values():
    assert isclose(median(x[1] for x in t["prefill_decode_ms"]), t["median_step_ms"])
assert round(sum(x["seconds"] for x in rows("allocation5_greedy8")[:12])/96,2)==3.04
assert sum(s[k+"_greedy1"]["fields_correct"] for k in ["allocation5","allocation6"])==200
assert sum(s[k+"_greedy1"]["exact"] for k in ["allocation5","allocation6"])==199
assert s["retry_greedy1"]["exact"]==100 and s["cuda_greedy1"]["gpu_correct"]==12
print("Allocation: 200/200 field checks, 199/200 full responses")
print("Fixed fields: 11988/11988. Adaptive: 100/100. CUDA: 12/12 recorded GPU passes.")
print("All archived checks passed. No generated code was executed.")
