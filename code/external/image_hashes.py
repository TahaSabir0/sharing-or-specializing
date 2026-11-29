#!/usr/bin/env python3
"""Perceptual hashes of a list of images, for the OmniMedVQA-vs-FLARE overlap check.

Two 64-bit hashes per image, from a grayscale copy:
  dhash: 9x8 resize, sign of horizontal differences (robust to resizing / recompression)
  ahash: 8x8 resize, sign vs mean
An OmniMedVQA image counts as a likely duplicate of a FLARE image when both hashes are within
a small Hamming distance (default <= 4 bits each); every such pair is then checked by eye.

  python image_hashes.py --list paths.txt --out hashes.tsv --workers 32
"""
import argparse
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def hashes(path):
    try:
        with Image.open(path) as im:
            im.draft("L", (256, 256))
            g = im.convert("L")
        d = np.asarray(g.resize((9, 8), Image.BILINEAR), dtype=np.int16)
        dh = (d[:, 1:] > d[:, :-1]).flatten()
        a = np.asarray(g.resize((8, 8), Image.BILINEAR), dtype=np.float32)
        ah = (a > a.mean()).flatten()
        pack = lambda bits: int("".join("1" if b else "0" for b in bits), 2)
        return path, f"{pack(dh):016x}", f"{pack(ah):016x}", g.size[0], g.size[1]
    except Exception as e:  # unreadable image: keep a row so it is counted, not silently dropped
        return path, "", "", 0, 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    paths = [l.rstrip("\n") for l in open(a.list) if l.strip()]
    bad = 0
    with Pool(a.workers) as pool, open(a.out, "w") as f:
        for i, (p, dh, ah, w, h) in enumerate(pool.imap(hashes, paths, chunksize=64)):
            bad += dh == ""
            f.write(f"{p}\t{dh}\t{ah}\t{w}\t{h}\n")
            if i % 20000 == 0:
                print(i, len(paths), file=sys.stderr, flush=True)
    print(f"{len(paths)} images, {bad} unreadable", file=sys.stderr)


if __name__ == "__main__":
    main()
