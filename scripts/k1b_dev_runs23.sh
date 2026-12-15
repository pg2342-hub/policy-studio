#!/bin/zsh
# K1b: original policies, dev tasks only, runs 2 and 3 (seed 301 so trial seeds differ from K1's seed 300).
cd "${0:A:h}/.."
export ANTHROPIC_API_KEY=$(security find-generic-password -a pg2342-hub -s ANTHROPIC_API_KEY -w)
export SPEND_CAP=${SPEND_CAP:-38}
for d in airline retail; do
  ids=(${(f)"$(python3 -c "import json;print('\n'.join(json.load(open('splits/split.json'))['domains']['$d']['dev']))")"})
  RUN_LABEL=k1b_baseline_dev_$d uv run --project vendor/tau2-bench python scripts/run_tau2.py \
    --domain $d --task-ids $ids --num-trials 2 --seed 301 --max-concurrency 4 --auto-resume \
    --save-to $PWD/runs/k1b_baseline_dev_$d > runs/k1b_baseline_dev_$d.log 2>&1 &
done
wait
echo done
