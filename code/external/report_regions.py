#!/usr/bin/env python3
"""Split a chest X-ray findings section into the four FLARE IU X-ray regions, by fixed rules.

FLARE's IU X-ray targets are one short answer per region (cardiac, lung, mediastinum, bone),
written by the organisers from the original findings (sentences re-assigned, split, lightly
reworded, "XXXX" removed; method not published). We cannot reproduce their rewriting, so we use
a transparent rule instead and measure how well it agrees with FLARE on the original IU reports
(numbers below):

  - split the findings into sentences;
  - each sentence goes to every region whose keywords it contains (FLARE also files combined
    statements such as "normal heart size and mediastinal contours" under both regions);
    "pulmonary vascularity/vasculature" goes to mediastinum, as FLARE mostly does;
  - sentences with no region keyword (tubes and lines, abdomen, technique) are dropped;
  - text cleanup: whitespace collapsed; nothing else changed (ReXGradient has no XXXX).
    FLARE also reworded sentences; we keep the radiologist's sentence as written.
A region with no sentence gets no question (FLARE also asks only about regions that are present).

Agreement with FLARE on the original IU X-ray findings (2,248 studies; code/external/iu_agreement.py):
the FLARE region is among ours for 97.9% of the 5,957 sentences FLARE kept verbatim (0.04 extra
regions per sentence); per study, region present/absent agrees for cardiac 98.2%, lung 100%,
mediastinum 94.0%, bone 97.7%.
"""
import re

KEYWORDS = {
    "cardiac": r"\b(heart|cardiac|cardiomegaly|cardio|pericardial)\w*",
    "mediastinum": r"\b(mediastin\w*|cardiomediastinal|hil(a|ar|um)\w*|aort\w*|trachea\w*|paratracheal|"
                   r"thoracic aorta|lymphadenopathy|adenopathy)\b",
    "lung": r"\b(lung\w*|pulmonary|pleura\w*|effusion\w*|pneumothora\w*|consolidat\w*|opacit\w*|atelecta\w*|"
            r"airspace|air space|infiltrat\w*|edema|oedema|nodul\w*|granulom\w*|emphysem\w*|hyperexpan\w*|"
            r"hyperinflat\w*|interstitial|costophrenic|pneumonia|tubercul\w*|scar\w*|fibros\w*|vascular congestion|"
            r"bronch\w*|apical|apex|apices|base[sd]?|basilar|lobe|lobar|perihilar|parenchym\w*|vasculature)\b",
    "bone": r"\b(osseous|osseus|pectus|bon[ey]\w*|skelet\w*|spine|spinal|rib|ribs|clavic\w*|fractur\w*|degenerat\w*|"
            r"spondyl\w*|vertebra\w*|scoliosis|kyphosis|osteo\w*|sternotomy|sternum|shoulder\w*|humer\w*|"
            r"thoracolumbar|thoracic spine|syndesmophyte\w*|enthesophyte\w*)\b",
}
REGION_PRIORITY = ["bone", "lung", "cardiac", "mediastinum"]
_RX = {k: re.compile(v, re.I) for k, v in KEYWORDS.items()}


def sentences(text):
    text = re.sub(r"\s+", " ", text or "").strip()
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text) if s.strip()]


def regions_of(sentence):
    """Every region whose keywords the sentence contains (FLARE also splits combined statements such as
    "normal heart size and mediastinal contours" into both regions). "Pulmonary vascularity /
    vasculature" alone is filed under mediastinum, as FLARE mostly does."""
    s = re.sub(r"pulmonary vascul\w*", "VASC", sentence, flags=re.I)
    hits = [k for k in REGION_PRIORITY if _RX[k].search(s)]
    if "VASC" in s and "mediastinum" not in hits:
        hits.append("mediastinum")
    return hits


def split_findings(text):
    out = {k: [] for k in ("cardiac", "lung", "mediastinum", "bone")}
    for s in sentences(text):
        for r in regions_of(s):
            out[r].append(s)
    return {k: " ".join(v) for k, v in out.items() if v}
