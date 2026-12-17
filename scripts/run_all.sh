#!/usr/bin/env bash
# Every run of the paper, in order, on the CPU, then every figure. Writes results/ and figures/.
# Total cost on a 16-core CPU: several hours, dominated by the capacity runs.
# Run from the repository folder:  nice -n 10 bash scripts/run_all.sh
set -euo pipefail
export JAX_PLATFORMS=cpu QUIMERAJAX_DEVICE=cpu PYTHONPATH=src:scripts
stamp() { echo "== $(date '+%F %T') $*"; }

stamp "data";                    python scripts/prepare_datasets.py
for dataset in mnist fashion; do
  stamp "train $dataset";        QUIMERAJAX_PRECISION=single python scripts/train_encoder.py --dataset $dataset
  stamp "generate $dataset";     QUIMERAJAX_PRECISION=single python scripts/generate_conditional.py --dataset $dataset
done
stamp "finite temperature";      QUIMERAJAX_PRECISION=single python scripts/run_finite_temperature.py --dataset mnist
stamp "capacity";                QUIMERAJAX_PRECISION=single python scripts/run_capacity.py --w 0 1
for figure in plot_fig1_thumbnails plot_fig2_landscape plot_fig3_scores plot_fig45_galleries plot_fig6_capacity \
              plot_fig7_finite_temperature; do
  stamp "$figure";               python scripts/$figure.py
done
stamp "done"
