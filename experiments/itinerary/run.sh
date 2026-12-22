#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out="${1:-rerun}"
mkdir -p "$out"
if [ -e "$out/trials.csv" ]; then
  echo "Refusing to overwrite measurements, choose a new directory" >&2
  exit 1
fi
sha256sum -c protocol.sha256
sha256sum build.py itinerary.cu run.sh > "$out/source.sha256"
flock /tmp/ppt-paper-gpu.lock ./itinerary "$out"
