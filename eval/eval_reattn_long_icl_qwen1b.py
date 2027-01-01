# Sub-experiment selection (config only; see SELECTION.md).
# Imports the ORIGINAL eval/eval_reattn_long.py unchanged and keeps:
#   - the model entry qwen2_5_1b-reattn-32.4x32.8192.512-hu-clip256-32k_cat (paper Table 5, "Qwen2-1B-32K +RA")
#   - the LongBench In-Context-Learning category: trec, triviaqa, samsum, lsht (800 samples)
# All hyperparameters (ReAttention config, dtype, truncation, decoding, max_out_len) are inherited verbatim.
from mmengine.config import read_base

with read_base():
    from .eval_reattn_long import *  # noqa: F401,F403  (original config, unchanged)

_ICL = ['LongBench_trec', 'LongBench_triviaqa', 'LongBench_samsum', 'LongBench_lsht']
_MODEL = 'qwen2_5_1b-reattn-32.4x32.8192.512-hu-clip256-32k_cat'
datasets = [d for d in datasets if d['abbr'] in _ICL]
models = [m for m in models if m['abbr'] == _MODEL]
work_dir = './outputs/reattn_long_icl_qwen1b/'

# TPU migration (E11): OpenCompass LocalRunner only counts CUDA GPUs and asserts num_gpus <= that count.
# On the TPU VM there are none; request 0 so the task is launched, the model code places the model on the TPU.
for _m in models:
    _m['run_cfg']['num_gpus'] = 0
