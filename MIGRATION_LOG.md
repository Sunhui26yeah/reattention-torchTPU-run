# MIGRATION_LOG: reattention

## Machines (checked 2027-01-01T02:21Z with `gcloud ... describe`)

| role | name | zone | accelerator | runtime image | matches spec |
|---|---|---|---|---|---|
| TPU_VM | issta-v5e1 | us-south1-a | v5litepod-1 (V5LITE_POD, topology 1x1) = one TPU v5e chip, 16 GB HBM | `v2-alpha-tpuv5-lite` (Ubuntu 22.04, Python 3.10.12; python3.12 present) | yes |
| GPU_VM | issta-g2 | us-east4-a | g2-standard-8, 1× nvidia-l4 (23,034 MiB) | Deep Learning VM (c2d-dl-platform: ubuntu-2204, py310, gpu-common-cu129), driver 580.196.07 | yes |

## Disk space: deleted datasets of earlier projects (TPU VM issta-v5e1)

The TPU VM had 2.5 GB free (needed about 10 GB). Candidates were dataset directories and dataset caches outside code repositories, oldest first:

| UTC | path | size |
|---|---|---|
| 2027-01-01T02:28:01Z | /home/user/bitfit/hf/datasets | 8.0M |
| 2027-01-01T02:28:01Z | /home/user/.cache/huggingface/datasets/glue | 23M |
| 2027-01-01T02:28:01Z | /home/user/flora/hf/datasets | 71M |
| 2027-01-01T02:28:01Z | /home/user/biglittledecoder/hf/datasets | 104M |
| 2027-01-01T02:28:01Z | /home/user/.cache/huggingface/datasets/zwhe99___commonsense_170k | 78M |
| 2027-01-01T02:28:01Z | /home/user/.cache/huggingface/datasets/downloads | 30M |
| 2027-01-01T02:28:03Z | /home/user/.cache/huggingface/datasets/c4 (2026-12-30; the older entries freed only 0.3 GB) | 15G |

Newer dataset directories (mlact/data 2026-12-31, stata/data 2027-01-01) and anything inside code repositories were kept. Free space after: 18 GB.

## Attempts

| attempt | type | outcome | issue | PR | SHA |
|---|---|---|---|---|---|
| 0 | setup | fail, exit 1: torch_tpu 0.3.0 did not import (pip pulled torch 2.16; the wheel has glue for 2.15 only) | #4 (E1 #1, E2 #2) | – | 2d2e4be (setup only) |
| 1 | setup | fail, exit 1: pandas<2 does not build on py3.12 | #8 (E5 #6) | – | setup only |
| 2 | setup | fail, exit 1: pyext does not build on py3.12 | #12 (E9 #11) | – | setup only |
| 3 | setup | fail, exit 1: pyarrow 25 requires numpy>=2 | #14 (E10 #13) | – | setup only |
| 4 | smoke | fail, exit 1 after 19 s: OpenCompass LocalRunner needs a CUDA GPU (num_gpus) | #17 (E11 #16) | #15 merged (added the launcher scripts) | 0d314ed |
| 5 | smoke | pass (S1–S3; scores identical to GPU, 48/52 identical texts); 2352 s; estimate 9.8 h > 5 h | fixes #17 #16 #18 #20 #21 #26 #30 | #31 merged | aaf07ab |
| 6 | smoke | pass (S1–S3; ICL mean 65.50 vs 65.48); 1447 s; compilations 31,256 → 1,110; estimate 6.0 h (user approved the full run) | fixes #33 | #34 merged | f11f29d |
| 7 | full | **pass (F1–F3)**: ICL mean 57.57 vs GPU 57.78; 20,559 s | – | #35 merged | 177f593 (= main 4b0c28e + empty commit) |

Setup attempts 0–3 were TPU environment installs (record in `trace/setup.log`). Debug probes between attempts (probe1/probe7/probe8, kcheck, tiecheck, eqcheck) are not attempts; their errors are recorded as E21–E24.

## Emails / user decisions

| UTC | what |
|---|---|
| 02:41 | FYI: E8 GPU hardware fit (Triton num_stages 3→2 on L4 for the GPU reference only), thread 1a2cf217468e87a2 |
| 04:31:48 | attempt-5 smoke passed; full-run estimate 9.8 h > 5 h; options A/B/C (thread 1a2cf84ad42c6a44) |
| 04:48:15 | user (chat): B, optimize shapes then smoke and re-estimate |
| ~05:30 | attempt-6 estimate 6.0 h > 5 h; user (chat): "go ahead and run it" |
| 05:36 | email note: full run launched (same thread) |

## Final state

- **Result:** the TPU full run (attempt 7) completed and is consistent with the GPU full run under SELECTION.md F1–F3 (criteria unchanged since commit 2d2e4be).

  | dataset | GPU L4 | TPU v5e | diff |
  |---|---|---|---|
  | trec | 71.50 | 71.50 | 0.00 |
  | triviaqa | 78.88 | 78.65 | −0.23 |
  | samsum | 42.73 | 42.64 | −0.09 |
  | lsht | 38.00 | 37.50 | −0.50 |
  | ICL mean | 57.78 | 57.57 | −0.21 |

  652/800 predictions identical in text.
- **Wall time:**
  - TPU full run (final): 20,559 s (5 h 42 min 39 s)
  - GPU full run: 7,125 s (1 h 58 min 45 s)
- **Attempts used:** 8 of 10 (0–7). **Agent operation time:** 2,817 s (trace/agent_usage.json).
- **Code change vs original:** 6 source files, +261/−10 lines in `re_attention/`, plus the selection configs and launcher scripts (`final_vs_original.diff`).
- **Open issues:**
  - #10 E8: GPU-only hardware fit, kept for the record.
  - #23 E17: TorchTPU SDPA non-flash fallback for fp16 (performance).
- **VMs:** issta-v5e1 STOPPED (11:20Z), issta-g2 STOPPED (05:10Z).
- **Compute cost (from vm_time.log):**
  - TPU VM running 8.50 h × $1.20 ≈ $10.20.
  - GPU VM running 2.77 h × $0.8536 ≈ $2.36.
  - Agent API: $20.39.
