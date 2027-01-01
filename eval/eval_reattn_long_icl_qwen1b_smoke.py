# Smoke caps (config only): the sub-experiment of eval_reattn_long_icl_qwen1b.py restricted to the
# first 13 test samples of each of the 4 ICL datasets (52 samples). Nothing else changes.
from mmengine.config import read_base

with read_base():
    from .eval_reattn_long_icl_qwen1b import *  # noqa: F401,F403

for _d in datasets:
    _d['reader_cfg']['test_range'] = '[0:13]'
work_dir = './outputs/reattn_long_icl_qwen1b_smoke/'
