#!/usr/bin/env python3
"""OmniMedVQA open-access sources vs our FLARE images: which sources share images with FLARE.

Input: two hash tables from image_hashes.py (path, dhash, ahash, w, h). A pair is a candidate
duplicate when dhash Hamming <= --dmax AND ahash Hamming <= --amax. Near-blank / constant images
(dhash 0 or all ones) are skipped: they collide with everything and say nothing about provenance.

Writes:
  <out>/overlap_pairs.tsv        every candidate pair (omni path, flare path, dist_d, dist_a)
  <out>/overlap_by_source.tsv    per OmniMedVQA source: images, images with a FLARE match,
                                 FLARE datasets matched (with counts)
Then look at a sample of pairs per source by eye before deciding the exclusion list.
"""
import argparse
import collections
from pathlib import Path

import numpy as np


def load(path):
    paths, dh, ah = [], [], []
    for line in open(path):
        p, d, a, *_ = line.rstrip("\n").split("\t")
        if not d or d in ("0000000000000000", "ffffffffffffffff"):
            continue
        paths.append(p); dh.append(int(d, 16)); ah.append(int(a, 16))
    return paths, np.array(dh, dtype=np.uint64), np.array(ah, dtype=np.uint64)


def omni_source(path):            # OmniMedVQA/Images/<source dir>/...
    parts = Path(path).parts
    return parts[parts.index("Images") + 1]


def flare_dataset(path):          # .../FLARE-MLLM-2D/<split>/<modality>/<dataset>/...
    parts = Path(path).parts
    i = parts.index("FLARE-MLLM-2D")
    return parts[i + 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omni", required=True)
    ap.add_argument("--flare", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dmax", type=int, default=4)
    ap.add_argument("--amax", type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    op, od, oa = load(a.omni)
    fp, fd, fa = load(a.flare)
    per_src_total = collections.Counter(omni_source(p) for p in op)
    hit_imgs = collections.defaultdict(set)
    hit_ds = collections.defaultdict(collections.Counter)
    with open(out / "overlap_pairs.tsv", "w") as f:
        f.write("omni_path\tflare_path\tdist_dhash\tdist_ahash\n")
        for s in range(0, len(op), 2000):
            dd = np.bitwise_count(od[s:s + 2000, None] ^ fd[None, :])
            da = np.bitwise_count(oa[s:s + 2000, None] ^ fa[None, :])
            ii, jj = np.nonzero((dd <= a.dmax) & (da <= a.amax))
            for i, j in zip(ii, jj):
                o, fl = op[s + i], fp[j]
                f.write(f"{o}\t{fl}\t{dd[i, j]}\t{da[i, j]}\n")
                src = omni_source(o)
                hit_imgs[src].add(o)
                hit_ds[src][flare_dataset(fl)] += 1
    with open(out / "overlap_by_source.tsv", "w") as f:
        f.write("omni_source\timages\timages_matched\tfrac\tflare_datasets_matched\n")
        for src in sorted(per_src_total):
            n, m = per_src_total[src], len(hit_imgs[src])
            ds = ", ".join(f"{k}:{v}" for k, v in hit_ds[src].most_common())
            f.write(f"{src}\t{n}\t{m}\t{m / n:.4f}\t{ds}\n")
    print(open(out / "overlap_by_source.tsv").read())


if __name__ == "__main__":
    main()
