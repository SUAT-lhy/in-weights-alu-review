# In-Weight ALU

**Exact arithmetic, compiled directly into LLM weights.**

No fine-tuning. No external arithmetic tools. No custom decoding.

[Code](https://github.com/SUAT-lhy/in-weights-alu-review) · [Checkpoint](https://huggingface.co/suat-lhy/in-weights-alu-27b-review) · [Test data](https://huggingface.co/datasets/suat-lhy/In-Weight-ALU-Bench) · [16 MB adapter](https://huggingface.co/suat-lhy/W-Chip-Qwen3.5-27B) · [Quick start](#quick-start)

## What changes when a language model can count bytes?

Give Qwen3.5-27B a budget of 99,999 bytes and ask it to allocate `short hist[2][128]`. Each element takes two bytes. That leaves **99,487 bytes**. In this recorded example, the base model reported 99,743. The expanded model returned the exact balance in the same 50 generated tokens.

![Four ways to calculate the remaining bytes](assets/comparison.gif)

[Watch with playback controls](assets/comparison.mp4) · 22 seconds · Recorded outputs, illustrative timing

## Evaluation

The five-digit allocation benchmark scores a request as correct when every arithmetic field the model writes is correct. We also check that the generated declarations fit the budget and compare the complete text with a reference.

| Method | All fields correct | Mean tokens | Seconds per request |
|:--|--:|--:|--:|
| Qwen3.5-27B | 6/100 | 193.9 | 13.1 |
| Compiler feedback, up to five rounds | 8/100 | 948.7 | 65.5 |
| Thinking mode | 20/20 | 3,610.5 | 236.1 |
| In-process script | 100/100 | 185.1 | 12.0 |
| Round-trip script | 100/100 | 186.1 | 11.3 |
| **In-Weight ALU** | **100/100** | **186.1** | **15.6** |

All timings are local, single-request measurements. The round-trip script ran on the same machine with no added network delay. Thinking mode used a 20-request subset. In the five-digit suite, the expanded model matched 99 complete texts and omitted one line in the remaining request.

## How it works

We keep the host projections frozen and widen the residual stream from 5,120 to 6,656 coordinates. The added 1,536 coordinates carry numbers and control signals. The host writes a declaration. Gated DeltaNet registers capture its operands. Native MLPs multiply, add and compare. The language-model head emits the balance and decision. The host reads the result on the next decoding steps.

![Two residual paths and the token feedback loop](assets/fig1.svg)

The arithmetic runs inside the model. A single cached `generate()` call can produce a complete program. The engine uses ordinary autoregressive decoding.

## A CUDA kernel that fits

A stencil kernel needs a coefficient table and a tile. The coefficients use 40 of 49,152 bytes. The model reduces the tile from 256 rows to 128, then 64. The final tile uses 32,768 bytes and leaves **16,344 bytes**.

![The model halves the tile until it fits](assets/cuda.gif)

[Watch with playback controls](assets/cuda.mp4) · 17 seconds · Recorded allocation trace

After generation, fixed macros expand accepted declarations. NVCC compiles the kernel, and the test compares its GPU output with a CPU reference. All four variants of each kernel passed.

| Test | Result |
|:--|:--|
| Free-form allocations, five- and six-digit limits | 200/200 with correct fields and passing GCC budget assertions |
| Adaptive resizing | 60/60 required retries and 40/40 controls matched the reference |
| Fixed-format arithmetic | 11,988/11,988 emitted tokens across 1,806 lines |
| Matrix multiplication, stencil and reduction | 12/12 kernels compiled and passed GPU checks |
| Four-beam decoding | 50/50 requests |
| Four sampled candidates | 200/200 sequences per task for allocation and retry |
| Silent inputs | 240/240 matched the expanded circuit-off control, maximum logit difference 0.0 |

At batch size four, a 30-line request took 16.5 seconds of amortized generation time, compared with 18.46 seconds for the local round-trip script. A 100-line program still takes one model call. The line-by-line protocol requires 101.

## A related application: moving a part past glass

A gripper can stay inside its workspace and still hit a glass. During sideways motion, a guard can enforce a minimum height for the carried part. After it clears the glass, the gripper lowers the part onto the target.

![A low transfer path and a guarded path crossing above the glass](assets/guard.gif)

[Watch with playback controls](assets/guard.mp4) · 15 seconds · Application illustration

This schematic adapts the glass-transfer scenario from OrthoALU as Embodied Guard. It illustrates a related use of in-weight arithmetic. The results above measure the Qwen3.5-27B CUDA checkpoint.

## Quick start

Private staging build. Sign in with a Hugging Face account that has access to the private repositories used below. Install a CUDA-enabled PyTorch build before installing dependencies.

```bash
git clone https://github.com/SUAT-lhy/in-weights-alu-review.git
cd in-weights-alu-review
pip install -r requirements.txt
hf auth login
python eval.py
```

The demo loads the full model and generates the first allocation case. Allow at least 96 GB of free disk space for the checkpoint and additional space for caches. Use `--model PATH` to load a local checkpoint and `--data PATH` for local suites.

```bash
python eval.py --task shared-memory
python eval.py --task retry
python eval.py --task cuda --limit 1
python eval.py --task arithmetic --limit 5
python eval.py --task all --jsonl results.jsonl
```

**Free generation.** Allocation, retry, long programs and CUDA use ordinary cached greedy generation. The script prints the raw model response before scoring. For CUDA, exact match applies to the allocation block. GPU validation is a separate opt-in step. In an isolated disposable CUDA environment, use `--task cuda --run-cuda` to compile and run generated C++ with the bundled test harness. This executes generated code. The default command never compiles or executes it.

**Fixed inputs.** The arithmetic, M1 and M2 protocols constrain the input expression and leave the answer free. The forced-format suites constrain the declaration scaffold and leave all balance and verdict fields free. These protocols use the built-in Transformers prefix constraint. The all-task run covers the 12 generation suites. Silent inputs and historical next-token controls are separate diagnostic data.

**Measured setup.** One NVIDIA RTX PRO 6000 Blackwell Server Edition with 95.6 GiB of memory, PyTorch 2.12.1 and Transformers 5.25.1. The expanded checkpoint contains 47.70B parameters, approximately 95.4 GB in BF16. Single-request generation peaked at 89.3 GiB.

**Protocol.** Use cached decoding and write the allocation block before the kernel. Buffer dimensions range from 0 to 999. Limits and balances range from 0 to 999,999. The host selects the declarations and generates the kernel body. The compiled arithmetic evaluates the emitted requests.

## Run with the 16 MB W-Chip adapter

[W-Chip for Qwen3.5-27B](https://huggingface.co/suat-lhy/W-Chip-Qwen3.5-27B) reuses an existing BF16 text model. The adapter supplies compiled weights in a single 16,086,274-byte file. It loads three prompt templates and applies the circuit in memory. The original checkpoint files stay unchanged.

```bash
python eval.py --chip
python eval.py --chip --model /path/to/Qwen3.5-27B
python eval.py --chip --task retry --limit 1
```

On a single GPU, local attachment took **0.206 s** after the base model was loaded. Resident allocation rose by **101 MiB** to 53.93 GB. Median throughput on a short prompt went from 13.03 to 10.77 tokens/s (three runs of 48 tokens, including prefill). [Timings](results/timings.json) · [Generated examples](results/smoke.jsonl) · [GPU check](results/cuda.json) · [Fixed-expression results](results/fixed.jsonl)

## W-Chip results

On an RTX PRO 6000, W-Chip reproduced all eight demo outputs from the expanded checkpoint, including the full CUDA matrix multiplication kernel. NVCC compiled the generated kernel and its GPU result matched the CPU reference within the test tolerance. Two additional requests covered M1 and the six-digit fixed scaffold. All ten passed.

| Fixed expression | Exact answers |
|:--|--:|
| Signed comparison, M1 | 100/100 |
| Signed comparison, M2 | 256/256 |
| Decimal arithmetic | 412/412 |
| **Total** | **768/768** |

For this test, each request supplies the expression through the question mark. The model generates the answer greedily. We use left padding, batches of up to 16, a single prefill per batch and a fresh cache for every batch. Run `python fixed_eval.py` to reproduce the test. Use `--output PATH` to pick a new results file.

## Manuscript

Compiling Exact Arithmetic Logic Units into Frozen Large Language Models: A Fidelity-Preserving In-Weight Coprocessor via Orthogonal Subspace Expansion. Private review draft.
