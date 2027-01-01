#!/bin/bash
# att_launch.sh K TYPE SHA : check out SHA of the migration repo, install it into OpenCompass as the README says, run the command of SELECTION.md
K=$1 T=$2 S=$3; R=~/reattention/attempts/$K; rm -rf $R; mkdir -p $R/results
C=eval/eval_reattn_long_icl_qwen1b.py; WD=outputs/reattn_long_icl_qwen1b
[ "$T" = smoke ] && { C=eval/eval_reattn_long_icl_qwen1b_smoke.py; WD=outputs/reattn_long_icl_qwen1b_smoke; }
cd ~/reattention/ReAttention && git fetch -q origin && git checkout -q -f $S && git clean -fdq || { echo CHECKOUT_FAILED > $R/run.log; echo 99 > $R/exit; exit; }
cd ~/reattention/opencompass && rm -rf opencompass/models/re_attention eval $WD && cp -r ../ReAttention/re_attention opencompass/models/ && cp -r ../ReAttention/eval eval
grep -q ReAttentionCausalLM opencompass/models/__init__.py || echo 'from .re_attention.re_attention_wrapper import ReAttentionCausalLM' >> opencompass/models/__init__.py
. ~/reattention/venv/bin/activate; pip freeze > $R/pip_freeze.txt
ENVF=../ReAttention/scripts/tpu/env.sh; [ -f $ENVF ] && . $ENVF
CMD="python run.py $C --dump-eval-details -r"
{ printf '# TPU VM issta-v5e1. working directory: ~/reattention/opencompass (OpenCompass 0.4.2 + migration repo @ %s installed per README: re_attention/ -> opencompass/models/, eval/ -> eval/)\n# venv ~/reattention/venv (python 3.12, torch_tpu 0.3.0)\ncd ~/reattention/opencompass\nexport PYTHONUNBUFFERED=1\n' $S; [ -f $ENVF ] && { echo "# sourced scripts/tpu/env.sh:"; cat $ENVF; }; echo "$CMD"; } > $R/command.sh
date -u +%FT%TZ > $R/start
PYTHONUNBUFFERED=1 $CMD > $R/run.log 2>&1; echo $? > $R/exit_tmp
date -u +%FT%TZ > $R/end
bash ~/reattention/collect.sh $WD $R
mv $R/exit_tmp $R/exit
