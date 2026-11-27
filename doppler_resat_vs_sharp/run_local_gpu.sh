#!/usr/bin/env bash
# Run one notebook end to end on a local GPU (for example an in-house H100) instead of Kaggle.
# Usage:  ./run_local_gpu.sh notebooks/4_sensing_rate.ipynb  [data_dir]  [results_dir]
#   data_dir    folder that contains the doppler_traces session folders (S1a, S1b, ...), searched recursively
#   results_dir where results are written; re-running skips finished runs and resumes unfinished ones
set -euo pipefail

NOTEBOOK=${1:?give a notebook, e.g. notebooks/4_sensing_rate.ipynb}
export INPUT_ROOT=${2:-$HOME/data}
export OUT_DIR=${3:-$HOME/results/$(basename "$NOTEBOOK" .ipynb)}
export SESSION_HOURS=${SESSION_HOURS:-10000}   # no session limit on a local machine

mkdir -p "$OUT_DIR"
python -c "import tensorflow as tf; g = tf.config.list_physical_devices('GPU'); print('TensorFlow', tf.__version__, 'GPUs:', g); assert g, 'TensorFlow sees no GPU'"
[ -n "$(find "$INPUT_ROOT" -name 'S1a_E_stream_0.txt' -print -quit)" ] || { echo "No S1a_E_stream_0.txt under $INPUT_ROOT"; exit 1; }

jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output-dir "$OUT_DIR" --output "$(basename "$NOTEBOOK" .ipynb)_executed" "$NOTEBOOK"
echo "Done. Results in $OUT_DIR"
