#!/usr/bin/env bash
# One independently timed process per small group, isolated from other jobs
# cooperating on the same host. Do not overwrite existing raw records.
set -euo pipefail
cd "$(dirname "$0")"
results="${RESULTS:-results}"
lock=/tmp/ppt-paper-gpu.lock
mkdir -p "$results"
sha256sum -c protocol.sha256
if [[ ! -f work/candidates.bin || ! -f work/fixed.bin ]]; then
  echo 'Missing projection. See README.md.' >&2
  exit 1
fi
if [[ ! -f "$results/hardware.txt" ]]; then
  {
    date -u '+%F %T UTC'
    nvcc --version
    c++ --version | head -1
    grep -m1 'model name' /proc/cpuinfo
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  } > "$results/hardware.txt"
  sha256sum work/{candidates,roads,fixed}.bin > "$results/cache.sha256"
  sha256sum match.cu PROTOCOL.md build.sh prepare.py run.sh > "$results/source.sha256"
fi
sha256sum -c "$results/source.sha256"
if [[ "$#" -eq 0 ]]; then set -- 0 1 2 3 4 5; fi
for i in "$@"; do
  case "$i" in
    0) tag=shore1024; group=10 ;;
    1) tag=shore4096; group=5 ;;
    2) tag=shore; group=5 ;;
    3) tag=scan; group=5 ;;
    4) tag=heldout; group=5 ;;
    5) tag=map; group=1 ;;
    *) echo 'CASE must lie in 0..5' >&2; exit 1 ;;
  esac
  if [[ -e "$results/${tag}_check.csv" ]]; then
    echo "Refusing to overwrite $tag evidence" >&2
    exit 1
  fi
  flock "$lock" work/match work "$results" check "$i" 0 1
  for ((first=0; first<10; first+=group)); do
    flock "$lock" work/match work "$results" time "$i" "$first" "$group"
  done
done
