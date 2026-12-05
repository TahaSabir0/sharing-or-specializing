#!/usr/bin/env python3
"""External test (OmniMedVQA, ReXGradient): results table + TaskLoRA − Shared statistics.

Same statistics as the paper (code/analysis/bootstrap.py `seeds`): two-level paired bootstrap,
resample seeds, then items (identical item resamples for both arms), statistic = mean over the
sampled seeds; p by the shift method; Holm across the external comparisons of one backbone
(the 4 rows below; the Holm over both backbones' 8 rows is written too).
Added 2 Dec (after the OmniMedVQA test results, before any ReXGradient adapter result): a second
contrast, Shared − ZS-prompt (zero-shot is one deterministic run, so only items are resampled on its
side), with its own Holm family; and --rows, to run the finished rows only (Holm is then over fewer
rows than the final table: rerun with all four rows when every run is scored).
Added 6 Dec (logged deviation, Taha): --drop-unscored. The CRIMSON judge returns unparsable JSON on 12
ReXGradient items, all in zero-shot runs (long Markdown answers; deterministic, a rescore gives the same
None). With the flag, an item unscored in ANY run of a row (either backbone) is dropped from EVERY run of
that row, so all arms and both backbones are compared on the same items; the dropped keys are written to
ext_results.json. Without it, any unscored item stops the script (the previous behaviour).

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
      [--rows omni_primary omni_secondary] [--drop-unscored]
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

ARMS = ["zsbare", "zsprompt", "shared", "taskX", "shared48", "hydraT", "hydraR"]
SEEDS = ["1337", "2026", "42"]
ROWS = ["omni_primary", "omni_secondary", "rex_crimson", "rex_green"]
CONTRASTS = [("taskX", "shared"), ("shared", "zsprompt")]   # (B, A): statistic B − A


def ckey(b, a):
    return f"{b}_minus_{a}"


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
    sc = np.array([np.nan if x[key] is None else x[key] for x in it], float)   # NaN = unscored (checked in main)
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
    ap.add_argument("--rows", nargs="+", choices=ROWS, default=ROWS)
    ap.add_argument("--drop-unscored", action="store_true",
                    help="drop items unscored in any run of a row from every run of that row (logged deviation)")
    a = ap.parse_args()
    rows = [r for r in ROWS if r in a.rows]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {"B": a.B, "seed": a.seed, "rows": rows, "drop_unscored": a.drop_unscored, "dropped": {}, "backbones": {}}
    all_p = {}
    # load every run first: the item set must match across all runs, and unscored items are found per row
    data = {}                                    # (bb, row) -> (ids, labels, {arm: [scores per seed]})
    for row in rows:
        ds = row.split("_")[0]
        ref_ids, unscored = None, {}
        for bb in ("q35", "mg15"):
            labels, scores = None, {}
            for arm in ARMS:
                for s in ([None] if arm.startswith("zs") else SEEDS):
                    d = run_dir(a.runs, ds, bb, arm, s)
                    ids, lab, sc = load_items(d, row)
                    if ref_ids is None:
                        ref_ids = ids
                    elif ids != ref_ids:
                        raise SystemExit(f"{bb} {row} {arm} s{s}: item set differs from the first run")
                    labels = lab
                    for i in np.where(np.isnan(sc))[0]:
                        unscored.setdefault(ids[i], []).append(d.name)
                    scores.setdefault(arm, []).append(sc)
            data[(bb, row)] = (ref_ids, labels, scores)
        if unscored and not a.drop_unscored:
            raise SystemExit(f"{row}: {len(unscored)} unscored items ({sorted({n for v in unscored.values() for n in v})}); "
                             "score them, or pass --drop-unscored (logged deviation)")
        if unscored:
            res["dropped"][row] = unscored
            keep = np.array([i not in unscored for i in ref_ids])
            for bb in ("q35", "mg15"):
                ids, lab, scores = data[(bb, row)]
                data[(bb, row)] = ([i for i, k in zip(ids, keep) if k], lab[keep],
                                   {arm: [x[keep] for x in v] for arm, v in scores.items()})
            print(f"{row}: dropped {len(unscored)} unscored items from every run ({int(keep.sum())} kept)")
    for bb in ("q35", "mg15"):
        R = {}
        for row in rows:
            ds = row.split("_")[0]
            ref_ids, labels, scores = data[(bb, row)]
            des = Design(labels, clustered=ds == "rex")
            cell = {arm: {"mean": float(np.mean([des.stat(x) for x in v])),
                          "sd": float(np.std([des.stat(x) for x in v], ddof=1)) if len(v) > 1 else None,
                          "per_seed": [des.stat(x) for x in v]} for arm, v in scores.items()}
            R[row] = {"n_items": len(ref_ids), "n_dropped": len(res["dropped"].get(row, {})), "n_units": len(des.keys), "arms": cell}
            for cb, ca in CONTRASTS:
                rng = np.random.default_rng(a.seed)
                A, Bv = scores[ca], scores[cb]
                point = cell[cb]["mean"] - cell[ca]["mean"]
                diffs = np.empty(a.B)
                for b in range(a.B):
                    sa, sb = rng.integers(0, len(A), len(A)), rng.integers(0, len(Bv), len(Bv))
                    d = des.draw(rng)
                    diffs[b] = np.mean([des.stat(Bv[i], d) for i in sb]) - np.mean([des.stat(A[i], d) for i in sa])
                cen = diffs - diffs.mean()
                p = float(min(1.0, (np.abs(cen) >= abs(point)).mean() + 1.0 / (a.B + 1)))
                R[row][ckey(cb, ca)] = {"diff": point, "ci95": [float(np.quantile(diffs, .025)),
                                                                 float(np.quantile(diffs, .975))], "p": p}
                all_p.setdefault(ckey(cb, ca), {})[(bb, row)] = p
        for cb, ca in CONTRASTS:
            k = ckey(cb, ca)
            for row, ph in holm({r: R[r][k]["p"] for r in rows}).items():
                R[row][k]["p_holm_backbone"] = ph
        res["backbones"][bb] = R
    for k, ps in all_p.items():
        for (bb, row), ph in holm(ps).items():
            res["backbones"][bb][row][k]["p_holm_all"] = ph
    json.dump(res, open(out / "ext_results.json", "w"), indent=1)

    names = {"omni_primary": "OmniMedVQA (diagnosis + grading)", "omni_secondary": "OmniMedVQA (other types)",
             "rex_crimson": "ReXGradient CRIMSON", "rex_green": "ReXGradient GREEN"}
    lines = []
    for bb, R in res["backbones"].items():
        lines += [f"\n### {bb}\n", "| Row | ZS-bare | ZS-prompt | Shared | TaskLoRA | Shared r48 | Hydra-T | Hydra-R | "
                  "TaskLoRA − Shared [95% CI] | p / Holm | Shared − ZS-prompt [95% CI] | p / Holm |", "|" + "---|" * 12]
        for row in rows:
            c = R[row]["arms"]
            f = lambda k: f"{c[k]['mean']:.3f}" + (f" ± {c[k]['sd']:.3f}" if c[k]["sd"] is not None else "")
            cs = [R[row][ckey(cb, ca)] for cb, ca in CONTRASTS]
            lines.append(f"| {names[row]} | " + " | ".join(f(k) for k in ARMS) + "".join(
                f" | {t['diff']:+.3f} [{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] | {t['p']:.4f} / {t['p_holm_backbone']:.4f}"
                for t in cs) + " |")
    for row, u in res["dropped"].items():
        lines.append(f"\n{names[row]}: {len(u)} items unscored in at least one run were dropped from every run "
                     f"(--drop-unscored; runs: {', '.join(sorted({n for v in u.values() for n in v}))}).")
    (out / "ext_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
