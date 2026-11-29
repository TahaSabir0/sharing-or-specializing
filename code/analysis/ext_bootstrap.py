#!/usr/bin/env python3
"""External test (OmniMedVQA, ReXGradient): results table + TaskLoRA − Shared statistics.

Same statistics as the paper (code/analysis/bootstrap.py `seeds`): two-level paired bootstrap,
resample seeds, then items (identical item resamples for both arms), statistic = mean over the
sampled seeds; p by the shift method; Holm across the external comparisons of one backbone
(the 4 rows below; the Holm over both backbones' 8 rows is written too).

Rows and their item scores (every run must cover exactly the same items, else it stops):
  omni_primary    OmniMedVQA diagnosis + grading: accuracy per source, mean over sources;
                  items resampled within source (stratified, as the holdout's datasets)
  omni_secondary  OmniMedVQA modality / anatomy / other attributes: same
  rex_crimson     ReXGradient CRIMSON: mean over questions; resampled by STUDY (all region
                  questions of a study together: they share images and one report)
  rex_green       ReXGradient GREEN: same
Inputs per eval dir: omni_metrics_items.jsonl (omni_score.py), crimson_per_sample.jsonl
(crimson_box.sh), green_metrics_per_sample.jsonl (score_green.py).

  python code/analysis/ext_bootstrap.py --runs /data/ugrip2026/journal/runs/ext --out results/ext [--B 10000]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ARMS = ["zsbare", "zsprompt", "shared", "taskX", "shared48", "hydraT", "hydraR"]
SEEDS = ["1337", "2026", "42"]
ROWS = ["omni_primary", "omni_secondary", "rex_crimson", "rex_green"]


def load_items(d, row):
    """-> (ids sorted, strata labels, scores) for one eval dir."""
    if row.startswith("omni"):
        g = row.split("_")[1]
        it = [json.loads(l) for l in open(os.path.join(d, "omni_metrics_items.jsonl"))]
        it = sorted((x for x in it if x["group"] == g), key=lambda x: x["id"])
        return [x["id"] for x in it], np.array([x["source"] for x in it]), np.array([x["correct"] for x in it], float)
    fn, key = (("crimson_per_sample.jsonl", "crimson_score") if row == "rex_crimson"
               else ("green_metrics_per_sample.jsonl", "green_score"))
    it = sorted((json.loads(l) for l in open(os.path.join(d, fn))), key=lambda x: x["sample_key"])
    sc = np.array([np.nan if x[key] is None else x[key] for x in it], float)
    if np.isnan(sc).any():
        raise SystemExit(f"{d}/{fn}: {int(np.isnan(sc).sum())} unscored items; score them before the bootstrap")
    ids = [x["sample_key"] for x in it]
    return ids, np.array([i.split("||")[0] for i in ids]), sc


class Design:
    """Resampling design for one row: stratified items (omni) or clustered studies (rex)."""

    def __init__(self, labels, clustered):
        self.clustered = clustered
        self.groups = {g: np.where(labels == g)[0] for g in sorted(set(labels))}
        self.keys = list(self.groups)

    def stat(self, sc, draw=None):
        if self.clustered:                       # mean over questions of the drawn studies
            keys = self.keys if draw is None else draw
            idx = np.concatenate([self.groups[k] for k in keys])
            return float(sc[idx].mean())
        g = self.groups if draw is None else draw  # mean over sources of per-source accuracy
        return float(np.mean([sc[i].mean() for i in g.values()]))

    def draw(self, rng):
        if self.clustered:
            return [self.keys[i] for i in rng.integers(0, len(self.keys), len(self.keys))]
        return {k: rng.choice(i, size=len(i), replace=True) for k, i in self.groups.items()}


def run_dir(root, ds, bb, arm, seed=None):
    task_arm = {"omni": "taskcls", "rex": "taskreport"}[ds]
    a = task_arm if arm == "taskX" else arm
    return Path(root) / (f"ext_{ds}_test_{bb}_{a}" + (f"_s{seed}" if seed else ""))


def holm(p):
    items = sorted(p.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v)); out[k] = run
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261128)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {"B": a.B, "seed": a.seed, "backbones": {}}
    all_p = {}
    for bb in ("q35", "mg15"):
        R = {}
        for row in ROWS:
            ds = row.split("_")[0]
            ref_ids = labels = None
            scores = {}
            for arm in ARMS:
                for s in ([None] if arm.startswith("zs") else SEEDS):
                    ids, lab, sc = load_items(run_dir(a.runs, ds, bb, arm, s), row)
                    if ref_ids is None:
                        ref_ids, labels = ids, lab
                    elif ids != ref_ids:
                        raise SystemExit(f"{bb} {row} {arm} s{s}: item set differs from the first run")
                    scores.setdefault(arm, []).append(sc)
            des = Design(labels, clustered=ds == "rex")
            cell = {arm: {"mean": float(np.mean([des.stat(x) for x in v])),
                          "sd": float(np.std([des.stat(x) for x in v], ddof=1)) if len(v) > 1 else None,
                          "per_seed": [des.stat(x) for x in v]} for arm, v in scores.items()}
            rng = np.random.default_rng(a.seed)
            A, Bv = scores["shared"], scores["taskX"]
            point = cell["taskX"]["mean"] - cell["shared"]["mean"]
            diffs = np.empty(a.B)
            for b in range(a.B):
                sa, sb = rng.integers(0, len(A), len(A)), rng.integers(0, len(Bv), len(Bv))
                d = des.draw(rng)
                diffs[b] = np.mean([des.stat(Bv[i], d) for i in sb]) - np.mean([des.stat(A[i], d) for i in sa])
            cen = diffs - diffs.mean()
            p = float(min(1.0, (np.abs(cen) >= abs(point)).mean() + 1.0 / (a.B + 1)))
            R[row] = {"n_items": len(ref_ids), "n_units": len(des.keys), "arms": cell,
                      "taskX_minus_shared": {"diff": point, "ci95": [float(np.quantile(diffs, .025)),
                                                                      float(np.quantile(diffs, .975))], "p": p}}
            all_p[(bb, row)] = p
        for row, ph in holm({r: R[r]["taskX_minus_shared"]["p"] for r in ROWS}).items():
            R[row]["taskX_minus_shared"]["p_holm_backbone"] = ph
        res["backbones"][bb] = R
    for (bb, row), ph in holm(all_p).items():
        res["backbones"][bb][row]["taskX_minus_shared"]["p_holm_all8"] = ph
    json.dump(res, open(out / "ext_results.json", "w"), indent=1)

    names = {"omni_primary": "OmniMedVQA (diagnosis + grading)", "omni_secondary": "OmniMedVQA (other types)",
             "rex_crimson": "ReXGradient CRIMSON", "rex_green": "ReXGradient GREEN"}
    lines = []
    for bb, R in res["backbones"].items():
        lines += [f"\n### {bb}\n", "| Row | ZS-bare | ZS-prompt | Shared | TaskLoRA | Shared r48 | Hydra-T | Hydra-R | "
                  "TaskLoRA − Shared [95% CI] | p (Holm) |", "|" + "---|" * 10]
        for row in ROWS:
            c = R[row]["arms"]
            f = lambda k: f"{c[k]['mean']:.3f}" + (f" ± {c[k]['sd']:.3f}" if c[k]["sd"] is not None else "")
            t = R[row]["taskX_minus_shared"]
            lines.append(f"| {names[row]} | " + " | ".join(f(k) for k in ARMS) +
                         f" | {t['diff']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] | {t['p_holm_backbone']:.3f} |")
    (out / "ext_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
