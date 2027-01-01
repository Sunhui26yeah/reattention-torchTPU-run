# Attempt 2 (setup) on TPU VM issta-v5e1, working directory ~/reattention: cd ~/reattention && bash tpu_setup.sh base
echo '=== STEP opencompass 2027-01-01T02:39:02Z'
sed -e 's/^pandas<2.0.0$/pandas/' opencompass/requirements/runtime.txt
diff opencompass/requirements/runtime.txt req_tpu.txt
pip install --no-cache-dir -e ./opencompass --no-deps
tail -1
pip install --no-cache-dir -r req_tpu.txt transformers==4.51.0 triton==3.2.0 torch==2.15.0 datasets==3.2.0 'setuptools<81' --extra-index-url https://download.pytorch.org/whl/cpu
tail -3
