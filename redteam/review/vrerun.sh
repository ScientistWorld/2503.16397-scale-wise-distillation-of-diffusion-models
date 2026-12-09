#!/bin/bash
# Review reruns, one GPU each, from copies of the final code.
cd /home/user; export PYTHONPATH=/home/user
# copy 1: stored submissions through the hidden test
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vstored_test.json
# copy 1: reference, multi-level MMD features and the review probe (noisy-latent upsampling) at seed 7;
# the two variants reuse the seed-7 reference at the fast budget
R=vruns
python method/swd.py --preset swd_standard --seed 7 --out-dir $R/vref_s7/standard
python method/swd.py --preset swd_fast --seed 7 --out-dir $R/vref_s7/fast
python method/swd.py --preset swd_standard --seed 7 --mmd-layers multi --out-dir $R/vmulti_s7/standard
python method/swd.py --preset swd_standard --seed 7 --transition noisy --out-dir $R/vprobe_noisy_s7/standard
for m in vmulti_s7 vprobe_noisy_s7; do cp -r $R/vref_s7/fast $R/$m/fast; done
python eval/test/evaluate.py --output-dir $R --scores redteam/review/vvariants_test.json
# copy 2: the reference from scratch at both budgets
rm -rf checkpoints/outputs/swd && bash scripts/method.sh
bash scripts/evaluate_test.sh && cp scoring/scores_test.json redteam/review/vfresh_test.json
