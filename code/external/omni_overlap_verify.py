#!/usr/bin/env python3
"""Second, strict pass over the candidate pairs from omni_overlap.py.

The 64-bit hashes are coarse: images of one kind (fundus photos, chest films) collide without
being the same picture. Here every candidate pair is compared on 64x64 grayscale thumbnails
(each standardised to mean 0, sd 1): Pearson correlation >= --rmin (default 0.95) and similar
aspect ratio (within 10%) counts as the same image (allowing resizing, cropping borders a little,
recompression). Thumbnails are computed once per image.

Writes <out>/verified_pairs.tsv and <out>/verified_by_source.tsv (same columns as before) and,
for a by-eye check, <out>/examples/<source>/ with side-by-side pairs (up to 6 per source).
"""
import argparse
import collections
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
S = 64


def thumb(path):
    try:
        with Image.open(path) as im:
            im.draft("L", (256, 256))
            w, h = im.size
            g = np.asarray(im.convert("L").resize((S, S), Image.BILINEAR), dtype=np.float32).flatten()
        sd = g.std()
        return path, ((g - g.mean()) / sd if sd > 1e-3 else None), (w / h if h else 0)
    except Exception:
        return path, None, 0


def source_of(p):
    parts = Path(p).parts
    return parts[parts.index("Images") + 1]


def flare_ds(p):
    parts = Path(p).parts
    return parts[parts.index("FLARE-MLLM-2D") + 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="omni_overlap.py --out folder")
    ap.add_argument("--omni_hashes", required=True, help="for per-source totals")
    ap.add_argument("--rmin", type=float, default=0.95)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--omni_root", default="", help="prefix for relative OmniMedVQA paths")
    a = ap.parse_args()
    d = Path(a.dir)
    fix = lambda p: p if p.startswith("/") or not a.omni_root else str(Path(a.omni_root) / p)
    pairs = [(fix(o), f) for o, f in (l.rstrip("\n").split("\t")[:2]
                                      for l in list(open(d / "overlap_pairs.tsv"))[1:])]
    imgs = sorted({p for pr in pairs for p in pr})
    with Pool(a.workers) as pool:
        th = {p: (t, r) for p, t, r in pool.imap_unordered(thumb, imgs, chunksize=64)}
    unread = [p for p, (t, r) in th.items() if not r]
    if unread:                     # a path problem must fail loudly, not read as "no match"
        raise SystemExit(f"{len(unread)} images unreadable, e.g. {unread[:3]}")
    totals = collections.Counter(source_of(l.split("\t")[0]) for l in open(a.omni_hashes))
    hit_imgs = collections.defaultdict(set)
    hit_ds = collections.defaultdict(collections.Counter)
    kept = []
    for o, f in pairs:
        (to, ro), (tf, rf) = th[o], th[f]
        if to is None or tf is None or not ro or not rf or abs(ro / rf - 1) > 0.10:
            continue
        r = float(to @ tf) / (S * S)
        if r >= a.rmin:
            kept.append((o, f, r))
            hit_imgs[source_of(o)].add(o)
            hit_ds[source_of(o)][flare_ds(f)] += 1
    with open(d / "verified_pairs.tsv", "w") as fh:
        fh.write("omni_path\tflare_path\tcorr\n")
        for o, f, r in kept:
            fh.write(f"{o}\t{f}\t{r:.4f}\n")
    with open(d / "verified_by_source.tsv", "w") as fh:
        fh.write("omni_source\timages\timages_matched\tfrac\tflare_datasets_matched\n")
        for src in sorted(totals):
            n, m = totals[src], len(hit_imgs[src])
            ds = ", ".join(f"{k}:{v}" for k, v in hit_ds[src].most_common())
            fh.write(f"{src}\t{n}\t{m}\t{m / n:.4f}\t{ds}\n")
    ex = d / "examples"
    by_src = collections.defaultdict(list)
    for o, f, r in sorted(kept, key=lambda x: x[2]):       # lowest correlations first: the doubtful ones
        by_src[source_of(o)].append((o, f, r))
    for src, lst in by_src.items():
        (ex / src).mkdir(parents=True, exist_ok=True)
        for k, (o, f, r) in enumerate(lst[:6]):
            a_im = Image.open(o).convert("RGB"); a_im.thumbnail((384, 384))
            b_im = Image.open(f).convert("RGB"); b_im.thumbnail((384, 384))
            canvas = Image.new("RGB", (768, 384), "white")
            canvas.paste(a_im, (0, 0)); canvas.paste(b_im, (384, 0))
            canvas.save(ex / src / f"{k}_r{r:.3f}_{flare_ds(f)}.jpg", quality=85)
    print(open(d / "verified_by_source.tsv").read())


if __name__ == "__main__":
    main()
