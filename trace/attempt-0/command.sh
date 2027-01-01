# Attempt 0 (setup) on TPU VM issta-v5e1, working directory ~/reattention. Script: vmfiles/tpu_setup.sh (kept locally), first version:
cd ~/reattention && bash tpu_setup.sh base
# relevant step:
python3.12 -m venv venv && . venv/bin/activate
pip install --no-cache-dir -q -U pip setuptools wheel
pip install --no-cache-dir torch_tpu==0.3.0 --extra-index-url https://download.pytorch.org/whl/cpu
python -c "import torch; print(torch.__version__)"   # -> RuntimeError: Failed to load the backend extension: torch_tpu (E1)
