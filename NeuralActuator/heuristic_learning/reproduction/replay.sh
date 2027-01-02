#!/usr/bin/env bash
# Rebuild both omission studies from the public recordings and archived equations.
set -euo pipefail
if (( $# != 0 )); then
    echo 'Usage: bash heuristic_learning/reproduction/replay.sh' >&2
    exit 2
fi
cd "$(dirname "$0")/../.."
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d)
printf 'Scratch directory: %s\n' "$work"
first=heuristic_learning/generalization/identification
second=heuristic_learning/generalization/separation

# Each audit uses training data alone. Check both locks before loading any evaluation trial.
for fold in x y z 200g 300g 400g 500g; do
    python "$first/observations.py" "$work/first" "$fold"
    python "$second/residuals.py" "$work/second" "$fold"
done
python "$first/experiment.py" audit "$work/first" --lock "$work/first.json"
cmp "$first/lock.json" "$work/first.json"
python "$second/registered.py" audit "$work/second" --lock "$work/second.json"
cmp "$second/lock.json" "$work/second.json"

python "$first/experiment.py" score "$work/predictions"
python "$first/endpoints.py" "$work/predictions" "$work/first_tables"
python "$first/diagnostics.py" "$work/predictions" "$work/first_tables"
diff -r "$first/results" "$work/first_tables"

# The second study checks every file in the preceding score directory before use.
python "$second/registered.py" score "$work/predictions" --out "$work/scores"
python "$second/reporting.py" "$work/scores" "$work/second_tables"
diff -r "$second/results" "$work/second_tables"
printf 'Both studies match the archived tables. Outputs remain in %s\n' "$work"
