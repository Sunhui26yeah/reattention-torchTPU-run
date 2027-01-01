# launched by: bash ~/reattention/att_launch.sh 6 smoke f11f29df6b7041d109693672fd8a06d06c458fcc  (scripts/tpu/att_launch.sh)
# TPU VM issta-v5e1. working directory: ~/reattention/opencompass (OpenCompass 0.4.2 + migration repo @ f11f29df6b7041d109693672fd8a06d06c458fcc installed per README: re_attention/ -> opencompass/models/, eval/ -> eval/)
# venv ~/reattention/venv (python 3.12, torch_tpu 0.3.0)
cd ~/reattention/opencompass
export PYTHONUNBUFFERED=1
python run.py eval/eval_reattn_long_icl_qwen1b_smoke.py --dump-eval-details -r
