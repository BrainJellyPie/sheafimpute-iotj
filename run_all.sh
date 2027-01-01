#!/usr/bin/env bash
# Full experiment pipeline. Assumes the datasets are in ./datasets and GRIN is in ./third_party/grin.
set -e
cd "$(dirname "$0")"
mkdir -p logs
MAIN="mhealth beijing pems08 pemsd7"
SETS="opportunity london kddbj"
LARGE="pemsbay pemsd7l beijing_t96 pemsd7_t96"

for d in $MAIN; do
  python run_shrink_sweep.py "$d" 0 > "logs/sweep_${d}_0.out" 2>&1
done

# main comparison and ablations
for d in $MAIN; do
  python run_all_sheaf_experiments.py "$d" 0 --abl > "logs/main_${d}_0.out" 2>&1
  for s in 1 2; do
    python run_all_sheaf_experiments.py "$d" "$s" --core > "logs/main_${d}_${s}.out" 2>&1
    python run_all_sheaf_experiments.py "$d" "$s" --extra > "logs/main_${d}_${s}x.out" 2>&1
  done
  for m in BRITS SAITS GRIN; do
    for s in 0 1 2; do
      python deep_baselines.py "$d" "$m" "$s" > "logs/deep_${d}_${m}_${s}.out" 2>&1
    done
  done
  for m in TimesNet iTransformer ImputeFormer; do
    python deep_baselines.py "$d" "$m" 0 > "logs/deep_${d}_${m}_0.out" 2>&1
  done
done

# networks with different channel sets or long natural gaps
for d in $SETS; do
  python run_all_sheaf_experiments.py "$d" 0 --core > "logs/main_${d}_0.out" 2>&1
  for m in BRITS SAITS GRIN TimesNet iTransformer ImputeFormer; do
    python deep_baselines.py "$d" "$m" 0 > "logs/deep_${d}_${m}_0.out" 2>&1
  done
done

# larger networks and windows of 96 steps
for d in $LARGE; do
  python run_all_sheaf_experiments.py "$d" 0 --core > "logs/main_${d}_0.out" 2>&1
  for m in BRITS SAITS GRIN; do
    python deep_baselines.py "$d" "$m" 0 > "logs/deep_${d}_${m}_0.out" 2>&1
  done
done

# contributions of sensor types and long gaps
for d in $MAIN opportunity london; do
  python run_all_sheaf_experiments.py "$d" 0 --types > "logs/types_${d}_0.out" 2>&1
done

# predictive distribution after each step, number of samples, variance scale, Student's t
for d in $MAIN; do
  for s in 0 1 2; do
    python uncertainty_study.py "$d" "$s" > "logs/uncertainty_${d}_${s}.out" 2>&1
  done
done

# time and memory
for d in opportunity pemsbay pemsd7 pemsd7l; do
  for m in BRITS SAITS TimesNet iTransformer ImputeFormer GRIN Sheaf-GMRF SheafImpute; do
    for q in train infer; do
      python measure_cost.py "$d" "$m" "$q" > "logs/cost_${d}_${m}_${q}.out" 2>&1
    done
  done
  python measure_cost.py "$d" Sheaf-GMRF mean > "logs/cost_${d}_mean.out" 2>&1
done

python aggregate.py
python analysis.py
