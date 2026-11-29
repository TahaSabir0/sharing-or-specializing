#!/usr/bin/env python3
"""Build the ReXGradient external report decks in the FLARE IU X-ray format (Tausifa, 28 Nov 2026:
"the external test should change only the data source, not the task").

Per selected study (rexgradient_select.py): split the findings into the four FLARE regions
(report_regions.split_findings), and make one question per region present. The question is one of
FLARE's own IU X-ray questions for that region, word for word (IU_QUESTIONS, the 23 used in our
training data), drawn with a fixed seed per (study, region): in training each region's questions are
used about equally often. Images: the study's frontal (+ lateral) view, as for IU X-ray.

Rows follow the journal deck schema; task = report_generation (task_id 5) so TaskLoRA uses its report
adapter and Hydra its report head. modality Xray (modality_id 6); dataset_id -1 (not ours).
Writes <out>/rex_{test,setup}.jsonl and <out>/rex_build_summary.json.
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_regions import split_findings  # noqa: E402

IU_QUESTIONS = {
    "cardiac": [
        "Describe heart size, shape, and any cardiac abnormalities seen on the chest X-ray.",
        "Provide the radiologist's cardiac impressions based on this image.",
        "Describe heart-related findings in the chest radiology report.What are the cardiac findings in this chest X-ray report?",
        "Generate the cardiac findings from this chest X-ray image.",
        "Write the part of the radiology report that describes the heart.",
    ],
    "lung": [
        "Generate the lung findings section of the chest radiology report.",
        "What are the lung-related observations in this chest X-ray?",
        "Write a description of pulmonary findings based on this X-ray image.",
        "What are the radiologic findings in the lungs on this chest X-ray?",
        "Describe pulmonary findings in the report.",
        "Describe the lungs, including any signs of consolidation, effusion, or pneumothorax.",
    ],
    "mediastinum": [
        "Write the part of the report that comments on mediastinal appearance.",
        "Describe the mediastinal contours and structures in this image.",
        "What mediastinal findings are observed on this chest X-ray?",
        "Provide a radiologist-style report focusing on the mediastinum.",
        "Generate the mediastinal findings section of the chest X-ray report.",
        "Include any mediastinal abnormalities or note if contours are preserved.",
    ],
    "bone": [
        "Write bone-related details in the radiology report.",
        "Describe the osseous structures seen in the chest X-ray, including any abnormalities.",
        "From this chest X-ray, write the bone-related observations as a radiologist would.",
        "What are the findings related to skeletal structures in this chest radiograph?",
        "Provide a radiology report of skeletal findings.",
        "Generate the skeletal findings section of the chest X-ray report.",
    ],
}
REGIONS = ["cardiac", "lung", "mediastinum", "bone"]


def build(sel_path, seed):
    rows, no_region = [], 0
    for s in map(json.loads, open(sel_path)):
        parts = split_findings(s["findings"])
        if not parts:
            no_region += 1
            continue
        for reg in REGIONS:
            if reg not in parts:
                continue
            rng = random.Random(f"{seed}|{s['study_id']}|{reg}")
            q = rng.choice(IU_QUESTIONS[reg])
            imgs = s["images"]
            human = "\n".join([f"Image-{i + 1}: <image>" for i in range(len(imgs))] + [q])
            rows.append({"id": f"{s['study_id']}||{reg}", "study_id": s["study_id"], "region": reg,
                         "images": imgs, "views": s["views"],
                         "conversations": [{"from": "human", "value": human},
                                           {"from": "gpt", "value": parts[reg]}],
                         "question": q, "answer": parts[reg], "task": "report_generation",
                         "modality": "Xray", "dataset": "ReXGradient", "task_id": 5, "modality_id": 6,
                         "dataset_id": -1, "n_images_orig": len(imgs)})
    return rows, no_region


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="ext/rexgradient (the *_selected.jsonl files)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=20261128)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summ = {"seed": a.seed}
    for split, name in (("test", "test"), ("valid", "setup")):
        rows, no_region = build(Path(a.root) / f"rexgradient_{split}_selected.jsonl", a.seed)
        with open(out / f"rex_{name}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        summ[name] = {"source_split": split, "studies": len({r["study_id"] for r in rows}),
                      "studies_without_any_region": no_region, "questions": len(rows),
                      "per_region": dict(collections.Counter(r["region"] for r in rows)),
                      "images_per_question": dict(collections.Counter(len(r["images"]) for r in rows))}
    json.dump(summ, open(out / "rex_build_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
