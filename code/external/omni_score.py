#!/usr/bin/env python3
"""Score OmniMedVQA external predictions: accuracy per source dataset, then the mean over sources,
separately for the primary (diagnosis + grading) and secondary (other types) groups.

Answer mapping (Tausifa: "map 'letter + option text' answers to the letter", every arm and ZS):
  1. the repo parser's answer (parse_answer: last line) and the raw output are both tried;
  2. a bare letter ("B", "B.", "(B)", "B)") or a letter followed by text ("B. Glaucoma positive",
     "B: ...", "Answer: B") gives that letter, but only when the letter is one of the options;
  3. otherwise an answer equal to one option's text (case, spaces and end punctuation ignored)
     gives that option's letter;
  4. free text (mostly zero-shot; added after the setup run on 29 Nov, before any test run): the last
     explicit answer statement ("the answer is **C**", "\boxed{C}"), else a single letter written with
     its own option text ("**B. Lungs**"); an output that lists two or more options with their texts
     counts only through an explicit statement (see letter_of);
  5. anything else is unparsed and counts as wrong (reported separately).
No other cleanup. The rule is fixed on the setup questions before the test run.

  python omni_score.py --pred <eval out_dir>/cls.jsonl --deck omni_test.jsonl --out <out_dir>/omni_metrics.json
"""
import argparse
import collections
import json
import re

# a letter alone or with punctuation ("B", "B.", "(B)", "B)", "B: text", "Answer: B")
LEAD = re.compile(r"^\s*(?:answer\s*(?:is)?\s*[:\-]?\s*)?[\(\[]?([A-H])\s*(?:[\)\]\.:,\-]|$)(.*)$", re.I | re.S)
# a letter then a space then text: only counts when the text is that option's text ("B Normal")
LEAD_SPACE = re.compile(r"^\s*([A-H])\s+(.+)$", re.S)


def norm(s):
    return re.sub(r"[\s\.\,;:!]+$", "", re.sub(r"\s+", " ", str(s))).strip().lower()


def to_letter(text, options):
    if text is None:
        return None
    t = str(text).strip()
    if not t:
        return None
    by_text = {norm(v): k for k, v in options.items()}
    m = LEAD.match(t)
    if m and m.group(1).upper() in options and (m.group(1).isupper() or len(t) <= 3):
        return m.group(1).upper()
    m = LEAD_SPACE.match(t)
    if m and m.group(1).upper() in options and by_text.get(norm(m.group(2))) == m.group(1).upper():
        return m.group(1).upper()
    return by_text.get(norm(t))


# Free-text answers (mostly zero-shot), added after the setup run (29 Nov, before any test run):
# an explicit answer statement ("the answer is **C**", "Answer: C. Chest", "\boxed{C}"); the last one wins
STATED = re.compile(r"(?:answer\s*(?:is|:)\s*(?:option\s*)?[\*\(\[\s]*|\\boxed\{\s*)([A-H])(?![A-Za-z])", re.I)


def _stated(raw, options):
    return [m.group(1).upper() for m in STATED.finditer(raw) if m.group(1).upper() in options]


def _with_text(raw, options):
    """Letters written together with their own option text, e.g. "**B. Lungs**"."""
    low = re.sub(r"\s+", " ", raw.lower())
    return {L for L, txt in options.items()
            if norm(txt) and re.search(rf"(?<![a-z]){L.lower()}[\.\):] ?\**\s*{re.escape(norm(txt))}", low)}


def letter_of(pred, options):
    """Order: (0) an output that lists two or more options with their texts (it repeats the question)
    counts only through an explicit answer statement; (1) the rules of to_letter on the parsed answer,
    the raw output and its first line; (2) the last explicit answer statement ("the answer is **C**",
    "\\boxed{C}"); (3) a single letter written with its own option text anywhere ("**B. Lungs**").
    Steps 0, 2 and 3 were added after the setup run (29 Nov), before any test run."""
    raw = pred.get("raw_output") or ""
    stated, listed = _stated(raw, options), _with_text(raw, options)
    if len(listed) >= 2:
        return stated[-1] if stated else None
    for cand in (pred.get("Answer"), raw, raw.strip().splitlines()[0] if raw.strip() else None):
        L = to_letter(cand, options)
        if L:
            return L
    if stated:
        return stated[-1]
    return listed.pop() if len(listed) == 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--deck", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    deck = {r["id"]: r for r in map(json.loads, open(a.deck))}
    preds = {p["id"]: p for p in map(json.loads, open(a.pred))}
    missing = set(deck) - set(preds)
    if missing:
        raise SystemExit(f"{len(missing)} deck questions have no prediction (e.g. {sorted(missing)[:3]})")
    per = collections.defaultdict(lambda: collections.Counter())
    items = []
    for qid, r in deck.items():
        L = letter_of(preds[qid], r["options"])
        ok = int(L == r["answer"])
        key = (r["group"], r["omni_source"])
        per[key]["n"] += 1; per[key]["correct"] += ok; per[key]["unparsed"] += L is None
        items.append({"id": qid, "group": r["group"], "source": r["omni_source"], "pred_letter": L,
                      "gt": r["answer"], "correct": ok})
    res = {}
    for g in ("primary", "secondary"):
        srcs = {s: per[(gg, s)] for gg, s in per if gg == g}
        acc = {s: c["correct"] / c["n"] for s, c in srcs.items()}
        res[g] = {"macro_accuracy_over_sources": sum(acc.values()) / len(acc) if acc else None,
                  "n_sources": len(acc), "n_questions": sum(c["n"] for c in srcs.values()),
                  "unparsed": sum(c["unparsed"] for c in srcs.values()),
                  "per_source": {s: {"accuracy": acc[s], **srcs[s]} for s in sorted(srcs)}}
    json.dump({"metric": "accuracy per source, mean over sources", "pred": a.pred, "deck": a.deck,
               "groups": res}, open(a.out, "w"), indent=1)
    with open(a.out.replace(".json", "_items.jsonl"), "w") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    for g in res:
        print(g, round(res[g]["macro_accuracy_over_sources"] or 0, 4), "sources", res[g]["n_sources"],
              "unparsed", res[g]["unparsed"], "/", res[g]["n_questions"])


if __name__ == "__main__":
    main()
