# Attempt 3 (setup) on TPU VM issta-v5e1, working directory ~/reattention: cd ~/reattention && bash tpu_setup.sh resume
mkdir -p /home/user/reattention
cd /home/user/reattention
case "$1" in
'[' resume = base ']'
. venv/bin/activate
TV=2.15.0
sed -e 's/^pandas<2.0.0$/pandas/' -e '/^pyext$/d' opencompass/requirements/runtime.txt
pip uninstall -y opencompass
echo /home/user/reattention/opencompass
pip install --no-cache-dir -r req_tpu.txt transformers==4.51.0 triton==3.2.0 torch==2.15.0 datasets==3.2.0 'setuptools<81' --extra-index-url https://download.pytorch.org/whl/cpu
tail -3
cd /home/user
python -c 'import torch,torch_tpu,transformers,opencompass,opencompass.datasets; from mmengine.utils import get_installed_path as g; print(g('\''opencompass'\'')); print(torch.__version__,transformers.__version__); x=torch.ones(3,device='\''tpu'\''); print((x+1).cpu())'
echo SETUP_FAILED check
exit 1
