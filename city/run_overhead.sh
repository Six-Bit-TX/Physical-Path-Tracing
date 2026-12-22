#!/usr/bin/env bash
# Reproduce the city experiment in a new directory under the project.
set -eu
cd -- "$(dirname -- "$0")"
PY="${PPT_PYTHON:-python3}"
pack="${CITY_PACK:-/dev/shm/pptpack}"
dest="${1:-results/overhead-$(date +%Y%m%d-%H%M%S)}"
mkdir -p "$(dirname -- "$dest")"
mkdir "$dest"
make -j3 overhead-all
"$PY" -Bu overhead_roads.py --out "$dest"
build/overhead_cache "$pack" "$dest"
for action in test check_rgb audit paired movie inspect; do
    build/overhead "$dest" "$action" 6
done
"$PY" -Bu overhead_report.py "$dest"
"$PY" -Bu overhead_movie.py "$dest"
"$PY" -Bu overhead_inspector.py "$dest"
for binary in build/overhead_reuse build/overhead_grain; do
    "$binary" "$dest" check
    "$binary" "$dest" time 6
done
build/overhead_grain "$dest" factorial 8
build/overhead_query "$dest" check
build/overhead_query "$dest" time 4
build/overhead_query "$dest" latency 3 2 3
"$PY" -Bu overhead_cameras.py "$dest"
build/overhead_predict "$dest" 3
"$PY" -Bu overhead_predict.py "$dest"
build/overhead_queues "$dest" 4
"$PY" -Bu overhead_queues.py "$dest"
build/overhead_causal "$dest"
"$PY" -Bu overhead_causal_movie.py "$dest"
"$PY" -Bu observer_studio.py "$dest" --standalone "$dest/MatrixCity.html"
printf 'Open %s/studio.html in your browser.\n' "$dest"
