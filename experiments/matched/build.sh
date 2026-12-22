#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -d ../../city ]]; then base=../../city; else base=../../../city; fi
city="${CITY_SRC:-$base}"
optix=("$HOME"/.cache/flashvoro/optix-dev-*/include)
mkdir -p work
python3 -B prepare.py "$city" work
opts=(-std=c++17 -O3 -arch="${ARCH:-sm_120}" -Xcompiler=-fopenmp)
nvcc "${opts[@]}" -I"${OPTIX:-${optix[0]}}" -I"$city" match.cu "$city/stress_optix.cpp" -ldl -o work/match
nvcc "${opts[@]}" work/projection.cu -o work/projection
