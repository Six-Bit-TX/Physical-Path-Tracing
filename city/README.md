# MatrixCity reproduction guide

The original experiment reconstructs a destructible city from a specific fitted VastVoro Big City **full30** export. The optical sites and the mechanical anchors have different counts. The source has 1,440,672,488 sites in 112,428,921 occupied metre bins. A particular district experiment selects 215,014,471 of those sites across 1,024 disjoint crops. The camera figure and the cinematic flight use different observation models.

## Obtain and verify the inputs

1. Review [MatrixCity and the dataset authors’ terms](https://city-super.github.io/matrixcity/) and obtain authorized access to [Big City](https://huggingface.co/datasets/BoDai/MatrixCity).
2. For exact reproduction obtain the corresponding **VastVoro Big City full30** fitted export, the matching VastVoro checkout and its sky generator from the model custodians. The original source images alone do not specify the fitted weights. No public checkpoint URL or public availability is assumed. The repository omits model weights, source imagery, original geometry, packed geometry, OptiX headers and compiled kernels.
3. Set `VASTVORO` to the external checkout root, `FULL30` to the directory containing `xyzr.f32`, `nd.f16`, `affine.f16` and `sky.json`, and `OPTIX` to the directory containing `optix.h`. Verify the matching files against the recorded digests. A different export produces a different experiment.

Run from `city/` with absolute paths set in the shell.

```sh
: "${VASTVORO:?set VASTVORO}" "${FULL30:?set FULL30}" "${OPTIX:?set OPTIX}"
export VASTVORO FULL30 OPTIX
export MATRIX_FULL30="$FULL30"
export CITY_PACK=/dev/shm/pptpack
export PPT_PYTHON="$(command -v python3)"
test -r "$FULL30/sky.json" && test -r "$OPTIX/optix.h"
test -r "$VASTVORO/matrixcity/small_city/sky100.py"
manifest="$PWD/reports/vastvoro.sha256"
(cd "$VASTVORO" && sha256sum -c "$manifest")
roundtrip="$PWD/reports/stress/stress_roundtrip.sha256"
(cd "$FULL30" && head -3 "$roundtrip" | sha256sum -c -)
```

## Prepare storage and build

Use Linux, CUDA 12.8 or compatible, OptiX 9 headers, GNU Make, G++ 13 with OpenMP, OpenSSL development headers, FFmpeg with H.264 and ffprobe, and [the benchmark Python dependencies](../requirements.txt). The external renderer has its own dependencies. CUDA targets default to SM 120. The measurements used shared workstation hardware. The benchmark-specific `city/Makefile` accepts an override of `NVFLAGS` for compatible targets. The architecture and compiler must be documented if changed.

Plan for about 2 GiB for the base inventory, 9.2 GiB for the stress index, 59.1 GiB of packed data, and up to 47 GiB of additional raw frame scratch. District crops use about 3.3 GiB more. The original machine used a large RAM-backed filesystem. Ensure the output locations are empty before building. Scratch and device requirements vary by experiment. The hot city benchmark can require nearly the full 96 GiB GPU.

```sh
make -j2 build/inventory build/stress_inventory build/stress_pack build/test_stress_pack
build/inventory "$FULL30/xyzr.f32" data
(cd data && sha256sum -c ../reports/inventory.sha256)
build/stress_inventory data "$FULL30" data/stress
sha256sum -c reports/stress/stress_inventory.sha256
build/stress_pack data/stress "$FULL30" "$CITY_PACK"
build/test_stress_pack data/stress "$CITY_PACK"
```

Continue after the conversion step in [STRESS.md](STRESS.md). For the original overhead run use `bash run_overhead.sh results/overhead-local` from this directory. For the latest matched comparison follow [the dedicated protocol](../experiments/matched/). Use fresh destinations and preserve the historical `reports/` tables.

## Reading this archive

The individual study notes describe the conditions of the original runs. Mentions of galleries, movies, and raw streams refer to outputs a fresh run can generate. The distribution includes measurements, example stills and software, and omits the large galleries, scratch arrays and movies. Use [the reproduction guide](../REPRODUCE.md) for the independent CPU checks and figure rebuild.

The earlier street pilot supplies a separate free-ball control. It uses additional external dependencies, including the VastVoro checkout above, FlashVoro's compiled OptiX backend, PyTorch 2.9.1, pycolmap 3.12, warp-lang 1.10 and Triton 3.5.1. With that environment active, run `python3 -Bu run.py results/street` for live and reference solves using the refined page survey. The `--baseline-survey` option replays the earlier cache design. The pilot and stress tests have different contact laws and timings.
