#!/usr/bin/env bash
# Full experiment pipeline. Assumes the datasets are in ./datasets and GRIN is in ./third_party/grin.
set -e
cd "$(dirname "$0")"
mkdir -p logs
DATASETS="mhealth beijing pems08 pemsd7"

for d in $DATASETS; do
  python run_shrink_sweep.py "$d" 0 > "logs/sweep_${d}_0.out" 2>&1
done

for d in $DATASETS; do
  python run_all_sheaf_experiments.py "$d" 0 --abl > "logs/main_${d}_0.out" 2>&1
  for s in 1 2; do
    python run_all_sheaf_experiments.py "$d" "$s" --core > "logs/main_${d}_${s}.out" 2>&1
    python run_all_sheaf_experiments.py "$d" "$s" --extra > "logs/main_${d}_${s}x.out" 2>&1
  done
done

for d in $DATASETS; do
  for m in BRITS SAITS GRIN; do
    for s in 0 1 2; do
      python deep_baselines.py "$d" "$m" "$s" > "logs/deep_${d}_${m}_${s}.out" 2>&1
    done
  done
  for m in TimesNet iTransformer ImputeFormer; do
    python deep_baselines.py "$d" "$m" 0 > "logs/deep_${d}_${m}_0.out" 2>&1
  done
done

python aggregate.py
