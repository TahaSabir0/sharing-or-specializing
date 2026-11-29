#!/usr/bin/env python3
"""GREEN scoring for report generation (external ReXGradient test; Tausifa 28 Nov 2026 asked for
CRIMSON and GREEN). Same input as score_crimson.py: a reportgen_pairs.jsonl with {gt, pred,
sample_key} per line (score_run.py writes it). Writes a metrics json (mean GREEN) and a per-sample
jsonl {sample_key, green_score} for the paired bootstrap.

GREEN (Ostmeier et al., EMNLP Findings 2024), model StanfordAIMI/GREEN-RadLlama2-7b, package
green_score at commit 29567040 (github.com/Stanford-AIMI/GREEN), its own decoding (greedy,
max_length 2048). Runs in its own env (green_score pins transformers 4.40; torch is 2.7.1+cu128
for Blackwell, installed first, green_score with --no-deps):
  CUDA_VISIBLE_DEVICES=1 /data/ugrip2026/journal/people/taha/envs/green/bin/python \
      code/eval/score_green.py --pred <dir>/reportgen_pairs.jsonl --out <dir>/metrics_green.json
An empty prediction is scored as given (GREEN of an empty report), never dropped.
"""
import argparse
import json
import math
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.environ.get(
        "GREEN_MODEL", "/data/ugrip2026/journal/people/taha/ext/green/GREEN-RadLlama2-7b"))
    ap.add_argument("--batch_size", type=int, default=8)
    a = ap.parse_args()
    from green_score import GREEN
    rows = [json.loads(l) for l in open(a.pred) if l.strip()]
    refs = [str(r.get("gt", "") or "") for r in rows]
    hyps = [str(r.get("pred", "") or "") for r in rows]
    work = os.path.join(os.path.dirname(os.path.abspath(a.out)), "green_work")
    os.makedirs(work, exist_ok=True)
    scorer = GREEN(a.model, output_dir=work)
    scorer.batch_size = a.batch_size
    mean, std, scores, summary, df = scorer(refs, hyps)
    scores = [float(s) if s is not None and not (isinstance(s, float) and math.isnan(s)) else None for s in scores]
    if len(scores) != len(rows):
        raise SystemExit(f"GREEN returned {len(scores)} scores for {len(rows)} pairs")
    n_bad = sum(s is None for s in scores)
    with open(a.out, "w") as f:
        json.dump({"metric": "GREEN", "model": a.model, "green_commit": "29567040fba813e1d62503954ec234e056807d05",
                   "n": len(rows), "n_unscored": n_bad, "mean": float(mean), "std": float(std),
                   "pred": a.pred}, f, indent=2)
    with open(a.out.replace(".json", "_per_sample.jsonl"), "w") as f:
        for r, s in zip(rows, scores):
            f.write(json.dumps({"sample_key": r.get("sample_key"), "green_score": s}) + "\n")
    df.to_csv(a.out.replace(".json", "_details.csv"), index=False)
    print(f"GREEN mean {mean:.4f} (n={len(rows)}, unscored {n_bad})")


if __name__ == "__main__":
    main()
