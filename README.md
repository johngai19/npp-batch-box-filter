# Batch Image Filtering with NVIDIA Performance Primitives (NPP)

## Overview

This project applies a box filter to a large batch of grayscale images on
the GPU using the NVIDIA Performance Primitives (NPP) library. It is the
independent project for the Johns Hopkins University course
*CUDA at Scale for the Enterprise* (GPU Programming Specialization,
Coursera). The program reads every PGM image from an input directory,
filters it with `nppiFilterBoxBorder_8u_C1R` (replicated borders), writes
the filtered images to an output directory, and reports timing and a
CPU-reference verification of the first image.

## Dataset

The laboratory has no internet access, so the dataset is generated locally
and deterministically with `scripts/generate_dataset.py` (fixed seed
`20261224`). It contains 256 synthetic 256x256 grayscale images (about
16.8 megapixels) that mix smooth gradients, periodic patterns, random
shapes and noise, plus the well-known 512x512 Lena test image shipped with
the lab (`boxFilterNPP/Lena.pgm`) when it is present. To regenerate the
dataset, run:

```sh
python3 scripts/generate_dataset.py --count 256 --size 256 --output-dir data
```

## Build

Requirements: a CUDA toolkit (NPP and the CUDA runtime) and a C++17
compiler. Build with:

```sh
make clean build
```

This produces the `npp_batch_filter` executable.

## Run

The one-command workflow (generate data, build, run) is:

```sh
./run.sh
```

To run the program directly with your own options:

```sh
./npp_batch_filter --input-dir data --output-dir output --radius 2 --repeat 1
```

Command line arguments:

| Argument | Meaning | Default |
| --- | --- | --- |
| `--input-dir <dir>` | Directory with input PGM images | `data` |
| `--output-dir <dir>` | Directory for filtered images | `output` |
| `--radius <int>` | Box filter radius; the mask is `(2*radius+1)` by `(2*radius+1)` | `2` |
| `--repeat <int>` | Extra timed batch passes for benchmarking | `1` |
| `--no-verify` | Skip the CPU reference verification | off |
| `--help` | Show the help message | - |

## Results

`run.log` (produced by `./run.sh`) shows the run on the full dataset:
257 images (256 generated images plus the Lena test image), totalling
17.0 megapixels, filtered on an NVIDIA L4 GPU in 90.696 ms (one pass,
5x5 mask, radius 2), and a verification of the first image against the CPU
reference implementation (maximum absolute pixel difference of 1, with no
pixel differing by more than 1, which is the expected rounding difference
of the integer box filter). The mean absolute pixel change caused by the filter on the
first image was 11.09 grey levels.

## Files

| File | Purpose |
| --- | --- |
| `src/main.cpp` | The batch filtering program (NPP GPU calls, PGM I/O, verification) |
| `scripts/generate_dataset.py` | Deterministic dataset generator |
| `Makefile` | Build rules |
| `run.sh` | One-command workflow: generate data, build, run |
| `data/` | Input images (generated; `lena.pgm` is the lab sample image) |
| `output/` | Filtered images produced by a run |
| `run.log` | Log of a full-dataset run |
