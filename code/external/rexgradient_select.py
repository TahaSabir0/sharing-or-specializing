#!/usr/bin/env python3
"""Pick the ReXGradient-160K studies for the external report-generation test (Tausifa, 28 Nov 2026).

Rules (her spec + IU X-ray image rules from FLARE):
  - split: public test (evaluation) and validation (setup only, never scored as a result)
  - one study per patient, fixed seed
  - images: one frontal (PA preferred, else AP) + one lateral where available; at most 4,
    matching IU X-ray (always frontal + lateral, X=2). A study with no labelled frontal view is
    not eligible (IU X-ray always has a frontal view).
  - findings section present (all ReXGradient studies have one)
  - only patients whose images we fetched. The image archive is one zstd-compressed tar sorted by
    patient ID, so it cannot be read at random; we streamed only its first two parts (of ten) and
    kept the test/valid images there. Patient IDs are random de-identified codes, so this is a
    random subset of patients. Patients cut off at the end of the stream are dropped (a study is
    eligible only if every chosen image file exists and loads).

Writes <out>/rexgradient_{test,valid}_selected.jsonl: one row per study with the chosen images,
view labels and the raw report sections. Conversion into FLARE questions is a separate step.
"""
import argparse
import json
import random
from pathlib import Path

FRONTAL = ["PA", "POSTERO_ANTERIOR", "AP"]          # preference order
LATERAL = ["LATERAL", "LL", "LAT", "RL"]


def pick_images(study, img_root):
    views = study["ImageViewPosition"]
    paths = [p.replace("../deid_png/", "deid_png/", 1) for p in study["ImagePath"]]
    have = [(v or "", p) for v, p in zip(views, paths) if (img_root / p).is_file()]
    if len(have) < len(paths):
        return None                                  # some image of this study not fetched
    front = next((p for want in FRONTAL for v, p in have if v == want), None)
    if front is None:
        return None
    lat = next((p for want in LATERAL for v, p in have if v == want), None)
    chosen = [front] + ([lat] if lat else [])
    view_of = {p: v for v, p in have}
    return chosen, [view_of[p] for p in chosen]


def image_ok(path):
    from PIL import Image
    try:
        with Image.open(path) as im:
            im.load()
        return True
    except Exception:
        return False


def select(meta, img_root, n, seed):
    rng = random.Random(seed)
    by_patient = {}
    for sid, s in meta.items():
        got = pick_images(s, img_root)
        if got is None or not all(image_ok(img_root / p) for p in got[0]):
            continue
        by_patient.setdefault(s["PatientID"], []).append((sid, s, got))
    patients = sorted(by_patient)
    rng.shuffle(patients)
    rows = []
    for pid in patients[:n]:
        sid, s, (imgs, views) = rng.choice(sorted(by_patient[pid], key=lambda x: x[0]))
        rows.append({"study_id": sid, "patient_id": pid, "images": [str(img_root / p) for p in imgs],
                     "views": views, "n_images_study": len(s["ImagePath"]),
                     "institution": s.get("InstitutionName"), "study_description": s.get("StudyDescription"),
                     "indication": s.get("Indication"), "comparison": s.get("Comparison"),
                     "findings": s.get("Findings"), "impression": s.get("Impression")})
    return rows, len(by_patient)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="ext/rexgradient (metadata/ and imgs/)")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--n_valid", type=int, default=100)
    a = ap.parse_args()
    root = Path(a.root)
    img_root = (root / "imgs").resolve()
    summary = {"seed": a.seed}
    for split, n in [("test", a.n_test), ("valid", a.n_valid)]:
        meta = json.load(open(root / "metadata" / f"{split}_metadata_view_position.json"))
        rows, n_elig = select(meta, img_root, n, a.seed)
        with open(root / f"rexgradient_{split}_selected.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        summary[split] = {"studies_in_split": len(meta), "eligible_patients": n_elig, "selected": len(rows),
                          "with_lateral": sum(len(r["images"]) == 2 for r in rows)}
    print(json.dumps(summary, indent=1))
    json.dump(summary, open(root / "rexgradient_selection_summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
