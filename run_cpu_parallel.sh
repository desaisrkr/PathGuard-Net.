#!/bin/bash
# Reproduces results/cpu_2seeds on a 4-core CPU: 28 training jobs, 4 at a time, one thread each.
# Usage (from the repository root):  bash scripts/run_cpu_parallel.sh
# Tuning first (validation only), then main comparison (8 methods x 2 seeds), ablation and sensitivity.
set -e
P=pathguard_net.py
OUT=results_cpu
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p $OUT
# 1) validation-only tuning of PathGuard-Net, 4 candidates in parallel, then pick the setting
i=0
for c in "paper-default" "ent=0.005" "w4=0.20 (comm weight)" "curr_frac=0.3"; do
  python3 $P --mode CPU --out $OUT/tune_$i --experiments tune --tune-only "$c" --threads 1 > $OUT/tune_$i.log 2>&1 &
  i=$((i+1))
done
wait
mkdir -p $OUT/tuned
python3 -c "import pandas as pd,glob; pd.concat([pd.read_csv(f) for f in sorted(glob.glob('$OUT/tune_*/tuning.csv'))]).to_csv('$OUT/tuned/tuning.csv',index=False)"
python3 $P --mode CPU --out $OUT/tuned --experiments tune --threads 1
# 2) all training jobs, 4 at a time
run_job() {
  IFS='|' read -r ex name seed <<< "$1"
  d="$OUT/job_$(echo "$ex-$name-$seed" | tr -c 'A-Za-z0-9=._-' '_')"
  if [ "$ex" = main ]; then
    python3 $P --mode CPU --out "$d" --experiments main --methods "$name" --seeds $seed --tuned-from $OUT/tuned --threads 1 > "$d.log" 2>&1
  else
    python3 $P --mode CPU --out "$d" --experiments $ex --names "$name" --seeds $seed --tuned-from $OUT/tuned --threads 1 > "$d.log" 2>&1
  fi
  echo "finished $1"
}
export -f run_job; export P OUT
tr '\n' '\0' < scripts/jobs.txt | xargs -0 -P 4 -I{} bash -c 'run_job "$@"' _ {}
# 3) merge into Tables 1-7 and Figs. 3-9
python3 $P --summarize $OUT --out $OUT/summary --threads 1
