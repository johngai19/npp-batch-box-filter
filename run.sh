#!/usr/bin/env bash
# Generate the dataset, build the program and run it on the full dataset.
set -e
cd "$(dirname "$0")"
python3 scripts/generate_dataset.py --count 256 --size 256 --output-dir data
make clean build
./npp_batch_filter --input-dir data --output-dir output --radius 2 --repeat 1 | tee run.log
