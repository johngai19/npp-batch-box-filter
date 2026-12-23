# Proof of execution

Run performed in the Coursera NPP Box Filter Laboratory on 2026-12-24
(HKT) with `./run.sh` (see `run.log` for the full log).

- GPU: NVIDIA L4
- Dataset: 257 images (256 generated 256x256 images plus the 512x512
  Lena test image shipped with the lab), 17.0 megapixels in total.
- Filter: NPP `nppiFilterBoxBorder_8u_C1R`, 5x5 mask (radius 2),
  replicated borders.
- Time for one full batch pass: 90.696 ms.
- Verification against a CPU reference implementation of the same filter
  (first image): maximum absolute pixel difference 1, zero pixels with a
  difference greater than 1 (expected integer rounding difference).
- Mean absolute pixel change caused by the filter on the first image:
  11.09 grey levels (the output is a visibly smoothed image, not a copy).
- Output: 257 filtered PGM images; samples are included in `samples/`.

Reproduce with: `./run.sh` (generates the dataset, builds, runs).
