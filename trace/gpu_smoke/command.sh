# launched as: bash ~/reattention/gpu_launch.sh smoke (vmfiles/gpu_launch.sh); hardware-fit patch: gpu_hwfit.diff (E8)
# GPU VM issta-g2 (NVIDIA L4). working directory: ~/reattention/opencompass (OpenCompass 0.4.2 + ReAttention repo @ 2d2e4bef3f67d9857fb572b9271ab74f56ec9bdb installed per README; GPU hardware-fit patch gpu_hwfit.diff: Triton num_stages 3->2, E8); venv ~/reattention/venv (python 3.10, README env + datasets==3.2.0 (E4), setuptools<81 (E6), OpenCompass source on sys.path via .pth (E7))
cd ~/reattention/opencompass
export PYTHONUNBUFFERED=1
python run.py eval/eval_reattn_long_icl_qwen1b_smoke.py --dump-eval-details -r
