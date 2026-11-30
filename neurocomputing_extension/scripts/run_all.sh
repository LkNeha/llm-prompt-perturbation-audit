#!/bin/bash
cd ~/hcnlp_ext
P=venv/bin/python
R="--hidden --typo_seeds 1,2,3,4 --cf"
$P run_ext.py --key qwen2.5-7b-instruct-nf4 --hf Qwen/Qwen2.5-7B-Instruct --type instruct --quant nf4 --cf
$P run_ext.py --key qwen2.5-7b-base-nf4 --hf Qwen/Qwen2.5-7B --type base --quant nf4 --cf
for S in 0.5B 1.5B 3B 7B; do
  s=$(echo $S | tr 'B' 'b')
  $P run_ext.py --key qwen2.5-$s-instruct --hf Qwen/Qwen2.5-$S-Instruct --type instruct $R
  $P run_ext.py --key qwen2.5-$s-base --hf Qwen/Qwen2.5-$S --type base $R
done
$P run_ext.py --key qwen2.5-7b-instruct --hf Qwen/Qwen2.5-7B-Instruct --type instruct --cf --extra
$P run_ext.py --key qwen2.5-7b-base --hf Qwen/Qwen2.5-7B --type base --cf --extra
echo ALLDONE
