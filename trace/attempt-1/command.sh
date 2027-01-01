# Attempt 1 (setup) on TPU VM issta-v5e1, working directory ~/reattention: cd ~/reattention && bash tpu_setup.sh base
python3.12 -m venv venv && . venv/bin/activate && pip install --no-cache-dir -q -U pip setuptools wheel
pip install --no-cache-dir torch_tpu==0.3.0 torch==2.15.0 --extra-index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -e ./opencompass transformers==4.51.0 triton==3.2.0 torch==2.15.0 --extra-index-url https://download.pytorch.org/whl/cpu   # -> Failed to build 'pandas' (E5)
