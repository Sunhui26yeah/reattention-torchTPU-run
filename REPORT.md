# ReAttention on TPU v5e with TorchTPU: migration report

**Paper:** ReAttention: Training-Free Infinite Context with Finite Attention Scope (arXiv 2407.15176)
**Original code:** https://github.com/OpenMOSS/ReAttention @ a62514f
**Migrated repo:** https://github.com/Sunhui26yeah/reattention-torchTPU-run

## Outcome

The TPU full run completed. Its results are consistent with the GPU full run under the criteria in SELECTION.md (F1–F3, committed in 2d2e4be before any TPU run and not changed since).

| dataset (LongBench ICL) | GPU L4, original code | TPU v5e, migrated | difference | criterion | result |
|---|---|---|---|---|---|
| trec | 71.50 | 71.50 | 0.00 | F2 ≤ 2.0 | PASS |
| triviaqa | 78.88 | 78.65 | −0.23 | F2 ≤ 2.0 | PASS |
| samsum | 42.73 | 42.64 | −0.09 | F2 ≤ 2.0 | PASS |
| lsht | 38.00 | 37.50 | −0.50 | F2 ≤ 2.0 | PASS |
| **ICL mean** | **57.78** | **57.57** | **−0.21** | F1 ≤ 0.5 | PASS |
| outputs (800 predictions, 4 finite scores, summary, exit 0) | yes | yes | – | F3 | PASS |

- 652 of 800 predictions (81.5%) have text identical to the GPU's. The rest diverge after fp16 rounding differences change a greedy token choice, usually late in the output.
- The paper reports 58.27 for this setting (Table 5, "Qwen2-1B-32K +RA"). The repo config uses Qwen2.5-1.5B (see SELECTION.md).

Final TPU full-run wall time: 20,559 s (5 h 42 min 39 s)
GPU full-run wall time: 7,125 s (1 h 58 min 45 s)

Figures: `curves.pdf`.
- Page 1: per-dataset scores and per-dataset time for the two full runs.
- Page 2: smoke scores and the effect of static shapes on TPU time.

This is an inference-only method, so there is no training loss curve.

## Experiment (unchanged between GPU and TPU)

- **Model and method:** Qwen2.5-1.5B with ReAttention, config `qwen2_5_1b-reattn-32.4x32.8192.512-hu-clip256-32k_cat`.
  - global 32, mid (top-k) 4, span 32, local 8192, chunk 512;
  - qk recall, head_unique, recall_clip 256;
  - inputs truncated to 31,500 tokens (middle cut).
- **Precision and decoding:** fp16 weights, greedy decoding.
- **Data:** OpenCompass 0.4.2, LongBench ICL category: trec, triviaqa, samsum, lsht. 200 samples each, 800 in total. max_out_len is 64, 32, 128 and 64 respectively.
- **Command:** `python run.py eval/eval_reattn_long_icl_qwen1b.py --dump-eval-details -r`. Smoke runs use `test_range [0:13]`.

## Environments

| | GPU reference | TPU |
|---|---|---|
| machine | issta-g2, g2-standard-8, 1× NVIDIA L4 | issta-v5e1, 1× TPU v5e chip (v5litepod-1) |
| Python / torch | 3.10, torch 2.6.0+cu124, triton 3.2.0, flash-attn 2.7.4.post1 | 3.12, torch 2.15.0 (CPU build) + torch_tpu 0.3.0, libtpu 0.0.55; no torch_xla |
| common | transformers 4.51.0, datasets 3.2.0, OpenCompass 0.4.2 (source tree on sys.path) | same |

GPU hardware fit (E8, #10): the upstream Triton top-k kernel asks for 102,400 B of shared memory, but the L4 allows 101,376 B. For the GPU reference only, `num_stages` was lowered from 3 to 2 at launch. This changes only the pipelining, not the math.

## What had to change for TPU (final_vs_original.diff)

There are 6 source files, with +261/−10 lines in `re_attention/`. Every TPU change is conditional on CUDA being unavailable, so the CUDA path is unchanged.

| change | file | why (issue) |
|---|---|---|
| `num_gpus=0` in the selection config | eval/eval_reattn_long_icl_qwen1b.py | OpenCompass LocalRunner asserts visible CUDA GPUs (#16) |
| guard the `flash_attn_func` lookup | re_attention_qwen2.py | NameError without flash-attn (#18) |
| `Qwen2TPUAttention` (SDPA with flash-attn's bottom-right causal mask), used when flash-attn is unavailable | re_attention_qwen2.py, wrapper | flash-attn is CUDA-only (#20) |
| `.cuda()` → `.to(_DEVICE)` | wrapper | no CUDA on TPU (#21) |
| PyTorch version of the Triton top-4 block-max kernel | einsum_topk_fuse20240907.py | Triton needs CUDA (#26). Checked against the kernel on L4: same top-4 on 110,592/110,592 rows |
| static-shape ReAttention cache (`update_tpu`) | cache_utils_v0921.py, re_attention_qwen2.py | see below (#30) |
| prefill padding to multiples of 512 and a fixed-shape greedy decode loop | wrapper, cache_utils_v0921.py | see below (#33) |
| launcher and collector scripts | scripts/tpu/ | run record |

The static-shape cache (#30) replaces dynamic shapes with fixed shapes, and TorchTPU compiles one program per shape. It uses:
- preallocated KV buffers with `index_copy_`;
- keys bucketed to 512 with a validity mask;
- recall via sort, first-occurrence and counts instead of `torch.unique`;
- CUDA's lowest-index tie-break for `topk` (verified on L4, 200/200);
- RoPE positions taken from the cumulative validity mask.

Checked on CPU against the original dynamic-shape update and attention: max |diff| 3.6e-7 in float32, with and without `recall_clip`.

## Performance work

- **Attempt 5:** the first passing TPU smoke took 39 min, with 31,256 XLA compilations (about 600 per sample) and a full-run estimate of 9.8 h. The causes were:
  - prefill chunk lengths that differ per sample, which recompile the whole 28-layer forward;
  - HF `generate()`, which grows `input_ids` and `attention_mask` and rebuilds `position_ids` at every step.
- **Attempt 6** (#33) fixed both on the TPU path:
  - chunks are padded to multiples of 512, with the real length kept in the cache and pad rows excluded from the recall vote and the attention;
  - greedy decoding (argmax, stop at eos or max_out_len) uses fixed `[1,1]` inputs.
- **Attempt 6 result:** compilations fell to 1,110, the smoke took 24 min, and the estimate dropped to 6.0 h.
- **Remaining cost:** decoding on long inputs (the recall path) takes about 0.35 s per step, because about 60 small ops run in each of 28 layers. This is why the TPU is about 2.9× slower than the L4 here. SDPA also falls back to the unfused kernel for fp16 (E17, #23).

## Attempts

8 of the 10 allowed attempts were used.

| # | type | result |
|---|---|---|
| 0–3 | setup | fail: TorchTPU/torch pin, pandas, pyext, pyarrow/numpy on py3.12 |
| 4 | smoke | fail: LocalRunner requires CUDA |
| 5 | smoke | pass: identical scores to GPU; 39 min; estimate 9.8 h |
| 6 | smoke | pass: ICL 65.50 vs 65.48; 24 min; estimate 6.0 h, run approved by the user |
| 7 | full | pass F1–F3 |

- Errors and warnings E1–E26 are GitHub issues; see `trace/errors.jsonl`.
- Still open: #10 (GPU hardware fit) and #23 (SDPA fallback warning).

## Cost and effort

- **TPU VM:** 8.50 h running, about $10.20.
- **GPU VM:** 2.77 h running, about $2.36.
- **Agent API:** $20.39 (`trace/agent_usage.json`).
- **Agent operation time:** 2,817 s, excluding run intervals and waits for the user.

## Caveats

- The GPU reference includes the L4 shared-memory fit (num_stages 3→2). Scores could differ slightly from an A100/H100 run of the untouched kernel.
- TPU and GPU agree within 0.5 points per dataset, but not bit for bit. fp16 reductions run in a different order on the two devices, and the TPU pads shapes, which changes matmul tiling. 18.5% of outputs differ in text.
- The TPU decode loop reproduces HF greedy search, but the inputs are padded. In a probe on 8 attempt-5 prompts, 6 gave text identical to HF `generate` on TPU and 2 diverged late in the output. The smoke and full scores still meet the criteria.
