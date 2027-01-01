SLUG: `reattention`

# Sub-experiment selection: ReAttention (arXiv 2407.15176, ICLR 2025)

- Paper: https://arxiv.org/abs/2407.15176 (v3)
- Code: https://github.com/OpenMOSS/ReAttention @ `a62514f169d821fadf962e51aad24c4e5a1643db` (branch `default`, the repository's default branch)
- Evaluation harness required by the README: OpenCompass 0.4.2 (`https://github.com/open-compass/opencompass` tag `0.4.2`, `dc8deb6af0d452c3134ce72693b460c1e1774ed6`), with `re_attention/` copied to `opencompass/models/` and `eval/` copied to the OpenCompass root, as the README says.

## What the paper does

ReAttention is **training-free, inference only**. Before ordinary attention, it runs a position-agnostic top-k selection over the KV cache. Each query then attends to a finite scope (global 32 + selected spans + local window), so the context can grow past the model's trained length. The headline claim (abstract, Sec. 3.2) is that ReAttention is "on par with" full attention on LongBench / L-Eval / InfiniteBench and beats StreamingLLM. The reported numbers are Tables 1, 2 and 5. There is no training, so there is no training loss. The "run" is a long-context generation evaluation through OpenCompass: chunked prefill of up to 31,500 tokens (`long_bench_cat=31500`), then greedy decoding.

## Candidates

Run times are estimates made before any run. LongBench sample counts and average lengths come from the LongBench paper. ReAttention's top-k path is only used when the input exceeds global + local = 32 + 8192 tokens for the 1.5B/3B/7B configs (32 + 4096 for LLaMA3-8B-8K). The full LongBench+L-Eval config is about 4,750 + 1,600 samples per model.

| # | Model (repo tag) | Benchmark subset (paper number) | fp16 weights | Est. run time (L4 / v5e eager) | Fits v5e-1 (16 GB) | Script/config in repo | Access |
|---|---|---|---|---|---|---|---|
| 1 | LLaMA3-8B-8K `-reattn-32.4x32.4096.512-gu-clip127-32k_cat` | LongBench avg (Tab. 1: 35.03) | 16.1 GB | > 15 h | **no** (weights alone ≥ HBM) | yes (`eval/eval_reattn_long.py`) | gated (meta-llama) |
| 2 | LLaMA3.1-8B-128K `-reattn-...-hu-clip256-32k_cat` | LongBench avg (Tab. 1: 38.63) | 16.1 GB | > 15 h | **no** | yes | gated |
| 3 | LLaMA3.2-3B-128K `-reattn-32.4x32.8192.512-hu-clip256-32k_cat` | LongBench ICL (Tab. 1/5: 58.13) | 6.4 GB | ~2 h / ~6–12 h | yes | yes | **gated** (meta-llama, needs licence acceptance) |
| 4 | Mistral-v0.3-7B / Qwen2.5-7B / InternLM2.5-7B | LongBench (Tab. 5) | 14.5–15.5 GB | > 10 h | no (weights + 32K KV cache + activations > 16 GB) | yes | open |
| 5 | **Qwen2.5-1.5B `qwen2_5_1b-reattn-32.4x32.8192.512-hu-clip256-32k_cat`** | **LongBench In-Context-Learning category (trec, triviaqa, samsum, lsht; 800 samples) (Tab. 5, "Qwen2-1B-32K +RA", ICL = 58.27)** | 3.1 GB | ~1 h / ~3–5 h | **yes** | **yes** (same config file) | open |
| 6 | Qwen2.5-1.5B, full LongBench + L-Eval (Tab. 5 LB avg 33.51, L-Eval 24.40) | all 21 + 12 subsets | 3.1 GB | ~8 h / > 24 h | yes | yes | open |
| 7 | Qwen2.5-1.5B, Synthetic category (Tab. 5: 10.17) | 600 samples | 3.1 GB | ~1 h / ~4 h | yes | yes | open; score near floor, little signal |
| 8 | NIAH (Fig. 2/3) 1M–4M tokens | needlebench | – | days | no (KV cache of 1M+ tokens) | yes | open; figures only, no numbers |

## Choice: candidate 5, Qwen2.5-1.5B + ReAttention on the LongBench ICL category

- **Criterion 1 (supports the headline claim, has a reported number).** The claim is "ReAttention ≈ full attention, better than StreamingLLM". Table 5 reports it for this model on this category: full 58.14, StreamingLLM 56.62, ReAttention 58.27. Of all categories for this model, ICL has the highest score, so it carries the most signal (Synthetic, at 10.17, is near the floor). All four ICL datasets have long inputs (trec about 5K words, triviaqa 8K, samsum 6K, lsht about 22K Chinese characters), so a large share of samples is over 8,224 tokens and goes through ReAttention's recall path.
- **Criterion 2 (script available).** The model, hyperparameters and datasets all come from `eval/eval_reattn_long.py` in the repository. The ICL datasets are 4 of the 33 dataset configs that file imports.
- **Criterion 3 (fits and finishes).** 1.5B fp16 weights (3.1 GB) plus a ≤ 31.5K-token KV cache (28 layers × 2 KV heads × 128 × 2 × 2 B × 31.5K ≈ 0.9 GB) fit easily in 16 GB. This is the smallest model in the repository config, and 800 samples with short outputs (32–128 tokens) is the cheapest category that still has signal. The full LongBench + L-Eval run for this model (candidate 6) would be far beyond 4 hours.
- **Criterion 4 (available).** Qwen2.5-1.5B is ungated on Hugging Face. LongBench is public (OpenCompass downloads `Longbench.zip` from its public OSS bucket, and it is also on HF as `THUDM/LongBench`). LLaMA3.2-3B (candidate 3) is in the main Table 1 but gated. It also has about 2× the compute of the 1.5B model, which would likely take the TPU run past the 4-hour budget, so on criterion 3 it is not the better choice. No permission is requested.
- **Caveat recorded.** The paper's Table 5 row is "Qwen2-1B-32K". The repository's config for that row points to `Qwen/Qwen2.5-1.5B` (`path_dict['qwen2_5_1b']`). We follow the repository, so the paper's 58.27 is context only, not a migration target. The migration target is the GPU run of the same code (Part A.3).

## Exact command and hyperparameters (from the repository)

Set up as the README says (OpenCompass 0.4.2; `re_attention/` → `opencompass/models/re_attention/` plus the registration line in `opencompass/models/__init__.py`; `eval/` → `opencompass/eval/`), then run from the OpenCompass root:

```
python run.py eval/eval_reattn_long_icl_qwen1b.py --dump-eval-details -r
```

`eval/eval_reattn_long_icl_qwen1b.py` is a config-only selection file added to the repository. It imports the original `eval/eval_reattn_long.py` unchanged and keeps (a) the one model entry `qwen2_5_1b-reattn-32.4x32.8192.512-hu-clip256-32k_cat` and (b) the four ICL datasets `LongBench_trec`, `LongBench_triviaqa`, `LongBench_samsum`, `LongBench_lsht`. Everything else is inherited verbatim:

| Setting | Value (from `eval/eval_reattn_long.py` / `re_attention_wrapper.py`) |
|---|---|
| model | `Qwen/Qwen2.5-1.5B` (HF), `model_type='qwen2'` |
| dtype | weights loaded `torch_dtype=torch.float16` (hard-coded in `_load_model`; the config's `bfloat16` is ignored by that call) |
| attention | `attn_implementation='flash_attention_2'` |
| ReAttention | `global_size=32, mid_size=4 (top-k), span_size=32, local_size=8192, chunk_size=512, recall_type='qk', pe_original=False, q_cache_len=0, rope_scaling=None, recall_option='default', unique_option='head_unique', recall_clip=256, key/value_compress_ratio=1` |
| input truncation | `long_bench_cat=31500` (keep the first and last 15,750 tokens) |
| decoding | greedy (`num_beams=1, do_sample=False`), `batch_size=1`, `max_out_len` per dataset from OpenCompass configs: trec 64, triviaqa 32, samsum 128, lsht 64 |
| evaluation set | full LongBench test split of each dataset: 200 + 200 + 200 + 200 = 800 samples |
| metrics | OpenCompass LongBench evaluators: trec accuracy (`LongBenchClassificationEvaluator`), triviaqa F1, samsum ROUGE-L, lsht accuracy; category score = mean of the four (as in Table 5) |
| seed | none used by the code path (greedy decoding is deterministic; no sampling). The same code and seeds (OpenCompass defaults) are used on GPU and TPU. |

**Smoke caps** (config only, `eval/eval_reattn_long_icl_qwen1b_smoke.py`): the same file with `reader_cfg['test_range']='[0:13]'` on each of the four datasets. That gives 52 samples (≥ 50 "steps"), the same per-sample code path (prefill, recall, generate), and one full OpenCompass evaluation/summary step. There is no checkpoint in this experiment.

## Consistency criteria (Part A.3), fixed before the first TPU run

The reference is the GPU (L4) run of the original code with the same config. Both runs use greedy decoding, so runs differ only through numerics: flash-attention vs the TPU attention path, the approximate Triton top-k kernel vs its TPU replacement, and fp16 arithmetic on different hardware. Such differences can flip a few greedy tokens and therefore a few samples. They must stay well below the effects the paper reports.

Justification from the paper (Table 5, ICL column):
- The effect the paper claims for ReAttention over StreamingLLM is, for this model, 58.27 − 56.62 = **1.65** points. Across all rows of Table 5 the smallest ICL gap of RA over SL is 1.44 (Qwen2-7B: 62.90 vs 61.46; Qwen2-72B 1.52; InternLM 2.57; Mistral 2.25; LLaMA3.1 3.49; LLaMA3-8B 5.21).
- The paper calls "on par" differences between RA and full attention of |Δ| ≤ 0.55 on ICL for 6 of 7 models (Qwen2-1B +0.13, Qwen2-7B +0.09, InternLM +0.30, LLaMA3.1 −0.07, Mistral −0.48, LLaMA3-8B −0.55; LLaMA3.2-3B −1.16).
- A backend difference must therefore be smaller than what the paper treats as "on par" (≈ 0.5) and clearly smaller than the RA–SL effect (1.65).

**Full run (criteria for Part A.3).** All must hold:

| id | metric | threshold | justification |
|---|---|---|---|
| F1 | LongBench ICL category score (mean of the 4 datasets), \|TPU − GPU\| | **≤ 0.5 points** | below the paper's "on par" tolerance (≤ 0.55, Tab. 5) and < 1/3 of the RA–SL gap for this model (1.65, Tab. 5) |
| F2 | each dataset score (trec, triviaqa, samsum, lsht), \|TPU − GPU\| | **≤ 2.0 points** each | 200 samples per dataset: one flipped sample is 0.5 points of accuracy, so 2.0 allows about 4 flipped samples per dataset from fp16/top-k numerics. Still smaller than the RA–SL gaps the paper reports per category |
| F3 | outputs present | 800 predictions written; all 4 scores finite; OpenCompass summary produced; exit 0 | A.1 |

Informational only (reported, not pass/fail): the fraction of the 800 predictions whose generated text is identical on TPU and GPU.

**Smoke run (looser check, 52 samples, 13 per dataset).** All must hold:

| id | metric | threshold |
|---|---|---|
| S1 | ICL category score (mean of 4), \|TPU − GPU\| | ≤ 6.0 points (13 samples per dataset: one flip = 7.7 points on one dataset = 1.9 on the mean; allows about 3 flips) |
| S2 | each dataset score, \|TPU − GPU\| | ≤ 20.0 points (about 2 flipped samples of 13) |
| S3 | outputs present | 52 predictions; 4 finite scores; summary produced; exit 0 |

No GPU reference run for the seed is needed beyond this: the code path has no randomness.

## Decisions log

- No permissions were requested. LLaMA models are gated and were not chosen, for runtime reasons given above.
