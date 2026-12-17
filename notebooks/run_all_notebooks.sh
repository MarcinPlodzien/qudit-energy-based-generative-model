#!/usr/bin/env bash
# Execute all notebooks of the paper in order, in place, on the CPU, so that the stored notebooks contain the
# computation and its outputs.
#
#   bash notebooks/run_all_notebooks.sh              full pipeline: RECOMPUTE on, results to notebooks/output/results/
#   QUDIT_EBM_RECOMPUTE=0 bash notebooks/run_all_notebooks.sh     only redraw the figures from results/
#   QUDIT_EBM_RESULTS=/some/folder bash notebooks/run_all_notebooks.sh   write and read the results there
#   bash notebooks/run_all_notebooks.sh 07_fig6_capacity.ipynb    run only the notebooks named
#
# The full pipeline takes several hours on a 16-core CPU, most of it in the capacity scan (07). There is no
# execution timeout. Each notebook is run with nice -n 10, and its log goes to notebooks/output/logs/.
set -euo pipefail

cd "$(dirname "$0")"
export QUDIT_EBM_RECOMPUTE="${QUDIT_EBM_RECOMPUTE:-1}"
export JAX_PLATFORMS=cpu
export QUIMERAJAX_DEVICE=cpu

NOTEBOOKS=(
    00_model_and_setup.ipynb
    01_train_encoders.ipynb
    02_generate_images.ipynb
    03_fig1_protocol.ipynb
    04_fig2_landscape.ipynb
    05_fig3_scores.ipynb
    06_fig4_fig5_galleries.ipynb
    07_fig6_capacity.ipynb
    08_fig7_finite_temperature.ipynb
)
if [ "$#" -gt 0 ]; then
    NOTEBOOKS=("$@")
fi

mkdir -p output/logs
echo "QUDIT_EBM_RECOMPUTE=${QUDIT_EBM_RECOMPUTE}  QUDIT_EBM_RESULTS=${QUDIT_EBM_RESULTS:-default}"
for notebook in "${NOTEBOOKS[@]}"; do
    start=$(date +%s)
    echo "$(date '+%F %T')  running ${notebook}"
    nice -n 10 jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout=-1 "${notebook}" > "output/logs/${notebook%.ipynb}.log" 2>&1
    echo "$(date '+%F %T')  finished ${notebook} in $(( $(date +%s) - start )) s"
done
