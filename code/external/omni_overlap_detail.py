#!/usr/bin/env python3
"""Third pass: fine-detail check on the pairs that passed omni_overlap_verify.py.

Whole-image grayscale correlation is fooled by images that share a layout (fundus photos from
one camera: same dark circle, same notch). Here the centre 40% of both images (borders such as the
fundus circle match across different eyes) goes to 128x128 grayscale, a 7x7
box-blur is subtracted (keeps vessels, edges, texture; drops the overall layout), and the
correlation of these high-pass images decides: >= --hmin (default 0.80) = same picture.
Different photos of the same kind score near 0. Writes <dir>/detail_pairs.tsv and
<dir>/detail_by_source.tsv.
"""
import argparse
import collections
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

Image.MAX_IMAGE_PIXELS = None
S = 128


def hp(path):
    try:
        with Image.open(path) as im:
            im.draft("L", (512, 512))
            g = im.convert("L")
            w, h = g.size        # centre 40%: drops borders (a fundus camera's circle and notch match across eyes)
            g = g.crop((int(w * .3), int(h * .3), int(w * .7), int(h * .7))).resize((S, S), Image.BILINEAR)
        a = np.asarray(g, np.float32) - np.asarray(g.filter(ImageFilter.BoxBlur(3)), np.float32)
        a = a.flatten(); a -= a.mean(); sd = a.std()
        return path, (a / sd if sd > 1e-3 else None)
    except Exception:
        return path, None


def src(p):
    q = Path(p).parts; return q[q.index("Images") + 1]


def fds(p):
    q = Path(p).parts; return q[q.index("FLARE-MLLM-2D") + 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--omni_hashes", required=True)
    ap.add_argument("--hmin", type=float, default=0.80)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    d = Path(a.dir)
    pairs = [l.rstrip("\n").split("\t") for l in list(open(d / "verified_pairs.tsv"))[1:]]
    imgs = sorted({p for o, f, _ in pairs for p in (o, f)})
    with Pool(a.workers) as pool:
        th = dict(pool.imap_unordered(hp, imgs, chunksize=64))
    totals = collections.Counter(src(l.split("\t")[0]) for l in open(a.omni_hashes))
    hit = collections.defaultdict(set); ds = collections.defaultdict(collections.Counter)
    with open(d / "detail_pairs.tsv", "w") as fh:
        fh.write("omni_path\tflare_path\tcorr\thighpass_corr\n")
        for o, f, r in pairs:
            if th[o] is None or th[f] is None:
                continue
            h = float(th[o] @ th[f]) / (S * S)
            if h >= a.hmin:
                fh.write(f"{o}\t{f}\t{r}\t{h:.4f}\n"); hit[src(o)].add(o); ds[src(o)][fds(f)] += 1
    with open(d / "detail_by_source.tsv", "w") as fh:
        fh.write("omni_source\timages\timages_matched\tfrac\tflare_datasets_matched\n")
        for s in sorted(totals):
            n, m = totals[s], len(hit[s])
            fh.write(f"{s}\t{n}\t{m}\t{m / n:.4f}\t" + ", ".join(f"{k}:{v}" for k, v in ds[s].most_common()) + "\n")
    print(open(d / "detail_by_source.tsv").read())


if __name__ == "__main__":
    main()
