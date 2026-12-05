#!/usr/bin/env python3
"""Why do GREEN and CRIMSON disagree on ReXGradient? (CPU only, reads existing score files.)

Qwen ZS-bare: best GREEN (0.660) but worst CRIMSON (0.554). Hypothesis from the GREEN source
(green_score 29567040, compute_green): score = matched / (matched + significant errors), and
matched == 0 -> 0. A short correct answer ("No acute cardiopulmonary abnormality") against a short
normal reference can get matched = 0 -> GREEN 0, while a long answer listing many normal findings
collects matched findings -> GREEN near 1. So GREEN may reward length; CRIMSON may punish it.

Per run, joins reportgen_pairs.jsonl + green_metrics_per_sample.jsonl + green_metrics_details.csv
+ crimson_per_sample.jsonl on order/sample_key and prints:
  - answer length, mean GREEN / CRIMSON by answer-length bin
  - share of GREEN == 0, and of those, how many have judge "[Matched Findings]: No..." / count 0
  - GREEN on exact-match answers (pred == gt after normalising)
  - per-item paired comparison of two runs: items where the metrics move in opposite directions,
    with examples (gt, both preds, both judge outputs)
Usage (box, from the journal repo):
  python code/analysis/green_crimson_probe.py --root /data/ugrip2026/journal/runs/ext \
      --runs ext_rex_test_q35_zsbare ext_rex_test_q35_taskreport_s42 ext_rex_test_q35_shared_s42 \
             ext_rex_test_mg15_zsbare ext_rex_test_mg15_shared_s42 \
      --pair ext_rex_test_q35_zsbare ext_rex_test_q35_taskreport_s42 --examples 8
"""
import argparse
import csv
import json
import os
import re
import statistics as st
import sys

csv.field_size_limit(sys.maxsize)


def jl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def norm(s):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", (s or "").lower())).strip()


def load(root, run):
    d = os.path.join(root, run)
    pairs = jl(os.path.join(d, "reportgen_pairs.jsonl"))
    g = jl(os.path.join(d, "green_metrics_per_sample.jsonl"))
    c = {r["sample_key"]: r["crimson_score"] for r in jl(os.path.join(d, "crimson_per_sample.jsonl"))}
    det_p = os.path.join(d, "green_metrics_details.csv")
    det = list(csv.DictReader(open(det_p, newline="", encoding="utf-8"))) if os.path.exists(det_p) else []
    assert len(g) == len(pairs), (run, len(g), len(pairs))
    rows = []
    for i, (p, gs) in enumerate(zip(pairs, g)):
        assert p.get("sample_key") == gs["sample_key"], (run, i)
        analysis = ""
        if det:
            dr = det[i]
            analysis = dr.get("green_analysis") or dr.get("analysis") or ""
        rows.append({"key": p.get("sample_key"), "gt": p.get("gt", ""), "pred": p.get("pred", ""),
                     "green": gs["green_score"], "crimson": c.get(p.get("sample_key")),
                     "judge": analysis})
    return rows, (list(det[0].keys()) if det else [])


def mean(xs):
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs), len(xs)) if xs else (float("nan"), 0)


def matched_field(judge):
    m = re.search(r"\[Matched Findings\]:\s*(.*?)(?:\n\s*\n|\Z)", judge, re.DOTALL)
    return m.group(1).strip()[:80] if m else "<missing>"


def report(run, rows, cols):
    print(f"\n=== {run}  (n={len(rows)}) ===")
    if cols:
        print("details.csv columns:", cols)
    L = [len(r["pred"].split()) for r in rows]
    Lg = [len(r["gt"].split()) for r in rows]
    print(f"pred words: median {st.median(L)}, mean {st.mean(L):.1f}, max {max(L)} | gt words median {st.median(Lg)}")
    print(f"mean GREEN {mean([r['green'] for r in rows])[0]:.3f}  mean CRIMSON {mean([r['crimson'] for r in rows])[0]:.3f}")
    bins = [(0, 10), (10, 25), (25, 60), (60, 150), (150, 10**9)]
    print("len bin    n     GREEN  CRIMSON")
    for lo, hi in bins:
        s = [r for r, l in zip(rows, L) if lo <= l < hi]
        if s:
            print(f"{lo:>4}-{hi if hi < 10**9 else 'inf':<5} {len(s):>5}  {mean([r['green'] for r in s])[0]:.3f}  "
                  f"{mean([r['crimson'] for r in s])[0]:.3f}")
    z = [r for r in rows if r["green"] == 0]
    print(f"GREEN == 0: {len(z)} ({len(z)/len(rows):.1%})")
    if z and z[0]["judge"]:
        mf = [matched_field(r["judge"]) for r in z]
        no = sum(m.startswith("No") for m in mf)
        zero = sum(m.startswith("0") for m in mf)
        print(f"  of those, judge Matched Findings starts 'No': {no}, starts '0': {zero}, missing: {mf.count('<missing>')}")
    ex = [r for r in rows if norm(r["pred"]) and norm(r["pred"]) == norm(r["gt"])]
    if ex:
        print(f"exact-match answers: {len(ex)}, GREEN {mean([r['green'] for r in ex])[0]:.3f}, "
              f"CRIMSON {mean([r['crimson'] for r in ex])[0]:.3f}, GREEN==0 among them {sum(r['green']==0 for r in ex)}")


def pair(a_name, a, b_name, b, k):
    print(f"\n=== paired: A={a_name}  B={b_name} ===")
    bk = {r["key"]: r for r in b}
    both = [(r, bk[r["key"]]) for r in a if r["key"] in bk and r["crimson"] is not None and bk[r["key"]]["crimson"] is not None]
    dg = [x["green"] - y["green"] for x, y in both]
    dc = [x["crimson"] - y["crimson"] for x, y in both]
    opp = [(x, y) for (x, y), g_, c_ in zip(both, dg, dc) if g_ * c_ < 0]
    print(f"n={len(both)}  mean dGREEN(A-B) {st.mean(dg):+.3f}  mean dCRIMSON(A-B) {st.mean(dc):+.3f}")
    print(f"items where metrics move in opposite directions: {len(opp)} ({len(opp)/len(both):.1%})")
    gA = [(x, y) for x, y in opp if x["green"] > y["green"]]
    print(f"  of those, A wins GREEN / loses CRIMSON: {len(gA)}")
    for x, y in gA[:k]:
        print("-" * 100)
        print(f"key {x['key']}\nGT: {x['gt']}")
        print(f"A (GREEN {x['green']:.2f} CRIMSON {x['crimson']:.2f}): {x['pred'][:700]}")
        print(f"B (GREEN {y['green']:.2f} CRIMSON {y['crimson']:.2f}): {y['pred'][:700]}")
        print(f"A judge matched: {matched_field(x['judge'])}\nB judge matched: {matched_field(y['judge'])}")
        if y["judge"]:
            print(f"B judge (head): {y['judge'][:900]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--pair", nargs=2)
    ap.add_argument("--examples", type=int, default=8)
    a = ap.parse_args()
    data = {}
    for r in a.runs:
        data[r], cols = load(a.root, r)
        report(r, data[r], cols)
    if a.pair:
        x, y = a.pair
        for n in (x, y):
            if n not in data:
                data[n], _ = load(a.root, n)
        pair(x, data[x], y, data[y], a.examples)


if __name__ == "__main__":
    main()
