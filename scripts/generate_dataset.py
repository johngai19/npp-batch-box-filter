#!/usr/bin/env python3
"""Generate the image dataset for the NPP batch box filter project.

The laboratory has no internet access, so the dataset is generated locally
and deterministically (fixed seed). Each image mixes smooth gradients,
periodic patterns, random shapes and sensor-like noise, which makes the
box filter produce a visible smoothing effect. The well-known Lena test
image shipped with the lab is also copied into the dataset when present.
"""
import argparse
import math
import os
import random
import shutil


def make_image(rng, size):
    pixels = bytearray(size * size)
    base_x = rng.uniform(0.0, 255.0)
    base_y = rng.uniform(0.0, 255.0)
    freq = rng.uniform(0.02, 0.12)
    phase = rng.uniform(0.0, 6.28)
    for y in range(size):
        for x in range(size):
            value = 0.4 * (base_x * x / size + base_y * y / size)
            value += 40.0 * math.sin(freq * x + phase) * math.cos(freq * y)
            value += rng.uniform(-25.0, 25.0)
            pixels[y * size + x] = max(0, min(255, int(value)))
    for _ in range(rng.randint(3, 8)):
        cx = rng.randint(0, size - 1)
        cy = rng.randint(0, size - 1)
        radius = rng.randint(8, 40)
        shade = rng.randint(0, 255)
        for y in range(max(0, cy - radius), min(size, cy + radius + 1)):
            for x in range(max(0, cx - radius), min(size, cx + radius + 1)):
                if (x - cx) ** 2 + (y - cy) ** 2 <= radius * radius:
                    pixels[y * size + x] = shade
    return bytes(pixels)


def write_pgm(path, size, pixels):
    with open(path, "wb") as handle:
        handle.write(("P5\n%d %d\n255\n" % (size, size)).encode("ascii"))
        handle.write(pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--output-dir", default="data")
    parser.add_argument("--seed", type=int, default=20261224)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    for index in range(args.count):
        path = os.path.join(args.output_dir, "image_%04d.pgm" % index)
        write_pgm(path, args.size, make_image(rng, args.size))
    lena = os.path.join(os.path.dirname(__file__), "..", "..", "boxFilterNPP", "Lena.pgm")
    if os.path.exists(lena):
        shutil.copy(lena, os.path.join(args.output_dir, "lena.pgm"))
        print("Copied Lena.pgm (512x512) from the lab sample data.")
    total = args.count * args.size * args.size
    print("Generated %d images of %dx%d in %s (%.1f MPixels)." % (
        args.count, args.size, args.size, args.output_dir, total / 1.0e6))


if __name__ == "__main__":
    main()
