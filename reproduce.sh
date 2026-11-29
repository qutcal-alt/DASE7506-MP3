#!/usr/bin/env bash
# Run from a clean, unpacked source export with a provisioned official starter.
set -euo pipefail
agent_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
starter=${1:?Pass the official Starter Code directory}
split=${2:-test}
case "$split" in validation|test) ;; *) exit 2 ;; esac
export MP3_BASE_MODEL=${MP3_BASE_MODEL:?Set the pinned local Qwen3-0.6B directory}
export MP3_ADAPTER_DIR=${MP3_ADAPTER_DIR:?Set the extracted adapter directory}
export MP3_MODEL_DEVICE=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUTF8=1
export PYTHONPATH="$agent_dir:$starter"
out=${REPRO_OUTPUT_DIR:-"$agent_dir/reproduced"}/$split
mkdir -p "$out"
for file in generations.jsonl predictions.json score.json; do test ! -e "$out/$file"; done
export MP3_MODEL_LOG="$out/generations.jsonl"
cd -- "$starter"
python -m mp3_sql.predict --split "$split" --method "$agent_dir/submission.py" \
  --checkpoint "$agent_dir/config.json" --workers 1 --output "$out/predictions.json"
python -m mp3_sql.score --split "$split" --predictions "$out/predictions.json" --workers 4 --output "$out/score.json"
