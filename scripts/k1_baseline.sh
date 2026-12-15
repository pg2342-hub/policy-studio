#!/bin/zsh
# K1: original policies, all 50 frozen tasks per domain (dev + held-out), 1 run.
cd "${0:A:h}/.."
export ANTHROPIC_API_KEY=$(security find-generic-password -a pg2342-hub -s ANTHROPIC_API_KEY -w)
export SPEND_CAP=${SPEND_CAP:-38}
for d in airline retail; do
  ids=(${(f)"$(python3 -c "import json;s=json.load(open('splits/split.json'))['domains']['$d'];print('\n'.join(s['dev']+s['held_out']))")"})
  RUN_LABEL=k1_baseline_$d uv run --project vendor/tau2-bench python scripts/run_tau2.py \
    --domain $d --task-ids $ids --num-trials 1 --max-concurrency 4 --auto-resume \
    --save-to $PWD/runs/k1_baseline_$d > runs/k1_baseline_$d.log 2>&1 &
done
wait
echo done
