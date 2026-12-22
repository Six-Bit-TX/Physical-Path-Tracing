#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${FULL30:?set FULL30 to the full30 checkpoint directory}"
: "${INDEX:?set INDEX to the stress inventory directory containing ids.bin}"
results="${RESULTS:-rerun}"
mkdir -p "$results"
if [[ -f "$results/projection.json" || -f work/fixed.bin || -f work/candidates.bin ]]; then
    echo 'Use a fresh copy for a clean projection. Existing data kept.' >&2
    exit 1
fi
flock /tmp/ppt-paper-gpu.lock /usr/bin/time -v work/projection "$FULL30" work "$INDEX" > work/packing.log 2>&1
python3 -B projection_info.py work/packing.log "$results/projection.json"
