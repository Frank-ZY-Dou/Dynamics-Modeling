#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${G1_XML:?Point G1_XML at the G1 g1.xml file}"
: "${WUJI_DIR:?Point WUJI_DIR at hand2/hand2_2/body}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export HB_LEFT_STACK=.07095 HB_LEDGE_Z=.585 HB_REAR_Z=.537 FOAM_E=.035

# Keep the published measurements and any earlier simulation separate.
mkdir run
cp inputs/commands.json inputs/pose.npz inputs/observations.json run/
python -B src/full_record.py run record
python -B src/full_record.py run replay
python -B src/independent.py run
python -B src/full_record.py run controls
python -B src/full_report.py run
python -B src/wuji_verify.py run
python -B src/stack_check.py run
python -B src/full_match.py run
python -B src/reference_score.py run
python -B src/release_test.py run
python -B src/edge_water.py run

# Reconstruct the detailed surface and stream after the contact checks.
python -B src/full_detail.py run
python -B src/foam_loads.py run
python -B src/foam_solid.py run
python -B src/foam_measures.py run
python -B src/foam_water.py run
python -B src/foam_water.py run/first
