#!/usr/bin/env python3
"""Build the OmniMedVQA external classification decks (Tausifa, 28 Nov 2026). Inference only.

Steps, all with one fixed seed:
  1. Load every open-access source (QA_information/Open-access/*.json).
  2. Drop the sources that share images with our FLARE data (--exclude; from the image-overlap
     check, code/external/omni_overlap*.py: ISIC2019 = our BCN20000 images).
  3. Set aside the setup questions FIRST (--n_setup, default 100; split evenly between the
     primary and secondary groups): used only to settle the prompt format and the parser,
     never scored as a result, never in the test deck.
  4. From what is left, sample up to --per_source questions per source dataset, separately for
     the primary group (Disease Diagnosis, Lesion Grading) and the secondary group (Modality
     Recognition, Anatomy Identification, Other Biological Attributes).

Each question is written in our FLARE classification format: the question, then lettered
options on the same line ("A. opt B. opt ..."), answer = the letter. Options keep OmniMedVQA's
order. Rows follow the journal deck schema (eval_harness.py reads them); task = classification
(task_id 0) so TaskLoRA picks its classification adapter and Hydra its classification head.
modality_id / dataset_id are -1 (not in our label space; only task routing is used here).

Writes <out>/omni_{test,setup}.jsonl and <out>/omni_build_summary.json (exact counts).
"""
import argparse
import collections
import json
import random
from pathlib import Path

PRIMARY = {"Disease Diagnosis", "Lesion Grading"}
SECONDARY = {"Modality Recognition", "Anatomy Identification", "Other Biological Attributes"}
LETTERS = "ABCDEFGH"


def options(q):
    return [q[f"option_{L}"] for L in LETTERS if q.get(f"option_{L}") not in (None, "")]


def to_row(q, root, group):
    opts = options(q)
    if q["gt_answer"] not in opts or len(set(opts)) != len(opts):
        return None                                   # unanswerable / ambiguous item
    letter = LETTERS[opts.index(q["gt_answer"])]
    text = q["question"].strip() + " " + " ".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(opts))
    img = str(Path(root) / q["image_path"])
    return {"id": q["question_id"], "images": [img],
            "conversations": [{"from": "human", "value": f"Image-1: <image>\n{text}"},
                              {"from": "gpt", "value": letter}],
            "question": text, "answer": letter, "options": {LETTERS[i]: o for i, o in enumerate(opts)},
            "task": "classification", "modality": q.get("modality_type", ""), "dataset": q["dataset"],
            "omni_source": q["dataset"], "question_type": q["question_type"], "group": group,
            "task_id": 0, "modality_id": -1, "dataset_id": -1, "n_images_orig": 1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the unzipped OmniMedVQA/ folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", default="ISIC2019")
    ap.add_argument("--per_source", type=int, default=250)
    ap.add_argument("--n_setup", type=int, default=100)
    ap.add_argument("--seed", type=int, default=20261128)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    excl = {x.strip() for x in a.exclude.split(",") if x.strip()}

    pool = {"primary": [], "secondary": []}
    dropped = collections.Counter()
    sources = []
    for f in sorted((root / "QA_information" / "Open-access").glob("*.json")):
        qs = json.load(open(f))
        src = qs[0]["dataset"]
        sources.append(src)
        if src in excl:
            continue
        for q in qs:
            g = "primary" if q["question_type"] in PRIMARY else "secondary" if q["question_type"] in SECONDARY else None
            r = to_row(q, root, g) if g else None
            if r is None:
                dropped[src] += 1
                continue
            if not Path(r["images"][0]).is_file():
                raise SystemExit(f"missing image {r['images'][0]}")
            pool[g].append(r)
    for g in pool:                                    # deterministic order before any draw
        pool[g].sort(key=lambda r: r["id"])

    setup, test = [], []
    for g in ("primary", "secondary"):
        idx = list(range(len(pool[g])))
        rng.shuffle(idx)
        k = a.n_setup // 2
        setup += [pool[g][i] for i in idx[:k]]
        rest = [pool[g][i] for i in sorted(idx[k:])]
        by_src = collections.defaultdict(list)
        for r in rest:
            by_src[r["omni_source"]].append(r)
        for src in sorted(by_src):
            rows = by_src[src]
            rng.shuffle(rows)
            test += rows[:a.per_source]

    for name, rows in (("test", test), ("setup", setup)):
        with open(out / f"omni_{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    cnt = collections.defaultdict(lambda: collections.Counter())
    for r in test:
        cnt[r["group"]][r["omni_source"]] += 1
    summary = {"seed": a.seed, "per_source_cap": a.per_source, "excluded_sources": sorted(excl),
               "open_access_sources": len(sources), "sources_used": len(set(sources) - excl),
               "dropped_unanswerable": dict(dropped), "setup_questions": len(setup),
               "setup_by_group": dict(collections.Counter(r["group"] for r in setup)),
               "test_questions": len(test),
               "test_by_group": {g: sum(c.values()) for g, c in cnt.items()},
               "test_per_source": {g: dict(sorted(c.items())) for g, c in cnt.items()},
               "options_per_question": dict(collections.Counter(len(r["options"]) for r in test))}
    json.dump(summary, open(out / "omni_build_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
