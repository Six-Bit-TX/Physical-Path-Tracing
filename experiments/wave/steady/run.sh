#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
out="${1:-rerun}"
mkdir -p "$out"
sha256sum -c protocol.sha256
sha256sum build.py steady.cu run.sh ../wave.cu ../../contact/contact.cu > "$out/source.sha256"
for i in 1 2 4 5 0 3; do
  if [ -e "$out/case$i.csv" ]; then
    echo "Refusing to overwrite a trial file, choose a new directory" >&2
    exit 1
  fi
  echo "GPU case $i"
  flock /tmp/ppt-paper-gpu.lock ./steady "$i" "$out"
done
