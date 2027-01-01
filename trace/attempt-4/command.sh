# launched by: bash ~/reattention/att_launch.sh 4 smoke 0d314ed3e85274e371a5405c76e2e2b6cc69d55a  (scripts/tpu/att_launch.sh)
# TPU VM issta-v5e1. working directory: ~/reattention/opencompass (OpenCompass 0.4.2 + migration repo @ 0d314ed3e85274e371a5405c76e2e2b6cc69d55a installed per README: re_attention/ -> opencompass/models/, eval/ -> eval/)
# venv ~/reattention/venv (python 3.12, torch_tpu 0.3.0)
cd ~/reattention/opencompass
export PYTHONUNBUFFERED=1
python run.py eval/eval_reattn_long_icl_qwen1b_smoke.py --dump-eval-details -r
