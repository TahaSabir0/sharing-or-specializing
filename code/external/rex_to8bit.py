#!/usr/bin/env python3
"""Convert the ReXGradient deck images from 16-bit to 8-bit PNG and rewrite the decks (fix of 5 Dec 2026).

Why: the ReXGradient PNGs are 16-bit grayscale (PIL mode I;16, 0-65535). Our loaders do
Image.open(p).convert("RGB"), which clips 16-bit values to 255: 99.3% of pixels became pure white, so the
first ReXGradient external test ran blind (LEDGER, 2026-12-05 entry). Training/holdout IU X-ray images are
8-bit (mode L), so the fix goes into the data, not the loader: the eval code stays identical to the holdout's.

Conversion: every image already spans the full range (min 0, max 65534-65535 on all 1,713), i.e. it is
already windowed for display, so a linear rescale round(v / 257) -> uint8, mode L, is the faithful 8-bit view.
Images are written under --img_out with the same path relative to --img_root. Each deck <name>.jsonl is
left untouched (decks are read-only) and a new deck <name>_8bit.jsonl is written next to it.
Also reports images whose border is brighter than their centre (possible inverted MONOCHROME1 X-rays).
  python code/external/rex_to8bit.py --decks data/ext/rex_test.jsonl data/ext/rex_setup.jsonl \
      --img_root .../rexgradient/imgs/deid_png --img_out .../rexgradient/imgs/png8
"""
import argparse
import json
import os

import numpy as np
from PIL import Image


def convert(src, dst):
    a = np.asarray(Image.open(src))
    if a.dtype != np.uint16:
        raise SystemExit(f"expected a 16-bit image, got {a.dtype}: {src}")
    b = np.clip(np.rint(a.astype(np.float64) / 257.0), 0, 255).astype(np.uint8)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    Image.fromarray(b, mode="L").save(dst)
    h, w = b.shape
    bw = max(1, min(h, w) // 10)
    border = np.concatenate([b[:bw].ravel(), b[-bw:].ravel(), b[:, :bw].ravel(), b[:, -bw:].ravel()]).mean()
    centre = b[h // 4:3 * h // 4, w // 4:3 * w // 4].mean()
    return float(border), float(centre)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", nargs="+", required=True)
    ap.add_argument("--img_root", required=True)
    ap.add_argument("--img_out", required=True)
    a = ap.parse_args()
    root = os.path.abspath(a.img_root)
    done, suspicious = {}, []
    for deck in a.decks:
        out_deck = deck[:-len(".jsonl")] + "_8bit.jsonl"
        rows = [json.loads(l) for l in open(deck) if l.strip()]
        for r in rows:
            new = []
            for p in r["images"]:
                ap_ = os.path.abspath(p)
                if not ap_.startswith(root + os.sep):
                    raise SystemExit(f"image outside --img_root: {p}")
                dst = os.path.join(a.img_out, os.path.relpath(ap_, root))
                if ap_ not in done:
                    border, centre = convert(ap_, dst)
                    done[ap_] = dst
                    if border > centre:
                        suspicious.append((dst, round(border, 1), round(centre, 1)))
                new.append(done[ap_])
            r["images"] = new
        with open(out_deck, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"{out_deck}: {len(rows)} rows (from {deck}, unchanged)")
    print(f"{len(done)} images converted to 8-bit under {a.img_out}")
    print(f"border brighter than centre (check by eye; possible inverted): {len(suspicious)}")
    for s in suspicious[:20]:
        print("  ", *s)


if __name__ == "__main__":
    main()
