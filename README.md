# In-Weight ALU

**A 16.09 MB arithmetic circuit for the frozen Qwen3.5-27B text model.**

[Paper](paper.pdf) · [W-Chip weights](https://huggingface.co/suat-lhy/W-Chip-Qwen3.5-27B) · [Benchmark](https://huggingface.co/datasets/suat-lhy/In-Weight-ALU-Bench) · [Quick start](#quick-start) · [Measurements](#measurements)

A CUDA kernel has 99,999 bytes available. How much is left after declaring `short hist[2][128]`? Each element uses two bytes. The base model reported **99,743**. With W-Chip attached, it generated **99,487**, the exact balance, in one call to `model.generate()`.

![A 512-byte allocation, the base model's answer, and how thinking, a client script and W-Chip get the correct balance](assets/comparison.gif)

[Play the comparison](assets/comparison.mp4) · 22 s · Recorded responses with illustrative playback timing

## Quick start

Use a Linux environment with BF16 support and enough GPU memory for the full text model, cache and workspace. We measured 50.73 GiB peak allocation in the short-prompt test on one RTX PRO 6000 Blackwell Server Edition. The review repositories require access on GitHub and Hugging Face.

```bash
git clone https://github.com/SUAT-lhy/in-weights-alu-review.git
cd in-weights-alu-review
python -m pip install -r requirements.txt
hf auth login
python eval.py
```

The first run loads [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B), retrieves the circuit and three templates from the private model repository, and runs the first bundled example. The original files stay unchanged. For an installed host, use `python eval.py --model /path/to/Qwen3.5-27B`.

```text
smem_limit(x, x, x, x, x, = 99999, ok)
smem(short, hist, 2, 128, = ? 99487, ok)
```

To inspect the recorded results on a laptop, run **`python verify_results.py`**. It requires only the Python standard library. For an optional CPU functional check, use `python eval.py --device cpu` on a machine with sufficient RAM for the full BF16 host.

## How the circuit fits into the model

![Frozen host and arithmetic channels share the residual stream, with a sparse write to the output logits](assets/fig1.png)

The compiler assigns registers and arithmetic operations to 1,536 additional coordinates alongside the original 5,120. W-Chip stores the live coefficients, indices, corrected normalization vectors and control-token embeddings. The loader builds compact projections in memory. Each emitted verdict returns through the token stream, so the model can act on the balance it just calculated.

[Orthogonal projections](assets/fig2.png) · [Register pipeline](assets/fig3.png) · [Steering interventions](assets/fig4.png) · [Stencil trace](assets/fig5.png)

## When the first tile is too large

A five-point stencil reserves 40 bytes for coefficients, leaving 49,112 bytes. A 256-row tile needs 131,072 bytes. The model halves the row count twice, accepts a 64-row tile and continues writing the kernel with **16,344 bytes left**.

![The stencil tile shrinks from 256 to 128 to 64 rows before compilation and GPU validation](assets/cuda.gif)

[Play the stencil example](assets/cuda.mp4) · 17 s · All 12 kernel variants compiled with NVCC and passed the numerical checks on GPU.

## Measurements

The five-digit benchmark counts a request as correct when **every emitted balance and decision** is correct. One hundred requests were tested per method, with 20 for thinking mode. Time includes prompt prefill. Each method uses its own execution path.

| Method | Correct requests | Mean seconds per request |
|:--|--:|--:|
| Qwen3.5-27B, direct | 6/100 | 13.1 |
| Compiler feedback, up to five rounds | 8/100 | 65.5 |
| Thinking mode | 20/20 | 236.1 |
| In-process script | 100/100 | 12.0 |
| Local round-trip script | 100/100 | 11.28 |
| **In-Weight ALU with W-Chip** | **100/100** | **9.17** |

### Correctness

| Task | Recorded outcome |
|:--|:--|
| Free generation, five and six digits | **200/200** field checks and GCC budget assertions, **199/200** full texts |
| Fixed declaration scaffold | **11,988/11,988** generated field tokens across 1,806 lines in 200 programs |
| Adaptive allocation | **100/100** full texts, including 60 retries and 40 direct fits |
| CUDA generation | **12/12** exact allocation blocks, compiled and numerically correct |
| Arithmetic | **100/100** two-factor and **256/256** four-factor comparisons, **412/412** decimal answers |
| Silent controls | **240/240** final-position logit vectors identical with the arithmetic outputs enabled or suppressed |
| Legacy regression | **698/698** register and flag checks, **695/698** archived next-token predictions matched |

One five-digit response omitted one of 16 declarations. The 15 emitted lines all had correct balances and decisions. With visible verdicts the model corrected **60/60** oversize allocations. Replacing rejection tokens with acceptance tokens reduced this to **0/60**.

### Generation time by batch size

Seconds per request equal total synchronized generation time divided by the number of requests. The round-trip script ran locally. B denotes batch size.

| Workload | Requests | Local round trip | W-Chip |
|:--|--:|--:|--:|
| Allocation, B1 | 100 | 11.28 | 9.17 |
| Allocation, B4 | 100 | — | 4.09 |
| Allocation, B8, paired | 96 | 3.72 | 3.04 |
| Allocation, B8, including final batch of four | 100 | — | 3.15 |
| Retry, B1 / B4 / B8 | 100 each | — | 7.85 / 3.04 / 1.89 |
| 30 lines, B1 | 20 | 46.1 | 34.98 |
| 30 lines, B4 | 20 | 18.46 | **11.14** |
| 60 lines, B4 | 8 | — | 23.23 |
| 100 lines, B4 | 8 | — | 37.97 |

At B4 the time per 30-line request fell by **39.6%**. All 20 passed field and compilation checks, with 19 exact texts and one omitted declaration. The 60- and 100-line tests each matched 8/8 full texts. Four-beam search matched 50/50 allocation prompts. For sampling, each of 50 prompts per task produced four matching continuations on both allocation and retry.

### Storage and inference cost

The host contains 26.896 billion text-model parameters, equivalent to 53.79 GB in BF16. The extra **16,086,274 bytes** are about **0.030%** of that volume. Median local attachment took **0.166 s** after loading the base. Six warm-up tokens including graph capture took **0.527 s**. Additional resident allocation after warm-up was **174.35 MiB**.

| Execution | Tokens/s including prefill | Fixed-input decode, ms/step | PyTorch dispatches/step |
|:--|--:|--:|--:|
| Default host | 14.27 | 81.17 | 7,492 |
| Host with CUDA Graph replay | 20.18 | 46.33 | 1,780 |
| **Host with W-Chip and replay** | **19.56** | **47.45** | **1,837** |

Throughput rose **37.0%** over the default host. With graph replay on both configurations the circuit cost **3.1%** in throughput. The first column uses the median of four generations with a 303-token prompt and 48 generated tokens. The second uses three runs of 48 identical input tokens after prefill. See [timings](results/runtime.json) and Section 5.5 of the paper.

## Reproduce the results

```bash
python eval.py --task shared-memory --gcc --jsonl allocations.jsonl
python eval.py --task retry --limit 5
python fixed_eval.py --output answers.jsonl
python batch_eval.py --task allocation5 --batch 8 --gcc --output allocation-b8.jsonl
python batch_eval.py --task long30 --batch 4 --gcc --output long30-b4.jsonl
python batch_eval.py --task allocation5 --search beam --limit 50 --output beam.jsonl
python batch_eval.py --task retry --search sample --limit 50 --output samples.jsonl
```

Use a fresh output path for each run. With local downloads, supply `--chip /path/to/chip` and `--data /path/to/benchmark` where the latter contains `data/*.jsonl`. The batch runner uses the reference length for the generation cap. Free generation selects its own tokens. The fixed-expression suite supplies each expression up to the answer. Fixed-format tests supply the declaration scaffold.

`python eval.py --task cuda` scores allocation blocks and checks the presence of the kernel. Compiling and executing generated CUDA is opt-in. Use `--run-cuda` only in an isolated, disposable GPU environment with NVCC. For serial inference, call `model.remove_chip()` before saving or moving a mounted model.

[Experiment index](results/README.md) · [Scores](results/summary.json) · [Baseline timings](results/baselines.json) · [Recorded outputs](results/observations.zip)

## Application idea · Embodied safety

A gripper can stay within reach and still hit a glass. A height check can hold lateral motion until the part clears the rim. The gripper can then cross and lower the part onto the target.

![A gantry tests reach alone on the left and reach plus vertical clearance on the right](assets/guard.gif)

[Play the illustration](assets/guard.mp4) · 15 s · Concept illustration inspired by [OrthoALU as Embodied Guard](https://github.com/SUAT-lhy/OrthoALUasEmbodiedGuard). The measurements above cover the arithmetic and CUDA experiments.
