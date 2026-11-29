#!/usr/bin/env python3
"""Write the eval-chain job files for the external test (OmniMedVQA cls, ReXGradient report).

Every arm x seed + ZS-bare + ZS-prompt, both backbones, eval_harness.py (EVAL_PY=code/eval/eval_harness.py).
Routing: TaskLoRA = its cls adapter on OmniMedVQA, its report adapter on ReXGradient; Hydra-T/-R =
plugin mode (the task id picks the head); Shared / Shared r48 = one adapter.
Batch size 1 for every job (PLAN: one question at a time; Hydra and MedGemma holdout evals used
eval_harness.py --batch_size 1). All arms here use eval_harness.py, so comparisons stay paired.

  python code/eval/jobs/ext/plan_ext.py           -> setup.txt, test_chain{1,2,3}.txt
setup.txt: seed 1337 of every arm + both ZS on the setup decks (format/parser check; not a result).
test chains: everything on the test decks, split over 3 chains (3 jobs at once on GPU 1).
"""
from pathlib import Path

RUNS = "/data/ugrip2026/journal/runs"
DECKS = "/data/ugrip2026/journal/data/ext"
OUT = f"{RUNS}/ext"
BB = {"q35": ("768", 1), "mg15": ("896", 1)}
SEEDS = ["1337", "2026", "42"]
DS = {"omni": ("cls", "taskcls"), "rex": ("report", "taskreport")}


def jobs(split, seeds):
    out = []
    for bb, (res, bs) in BB.items():
        for ds, (task, task_arm) in DS.items():
            deck = f"{DECKS}/{ds}_{split}.jsonl"
            surf = f"ext_{ds}_{split}"
            common = f"--backbone {bb} --batch_size {bs} --tasks {task} --data {deck} --surface {surf}"
            for proto in ("bare", "prompt"):
                name = f"ext_{ds}_{split}_{bb}_zs{proto}"
                out.append((bb, f"{name} --mode zs --protocol {proto} {common} --out_dir {OUT}/{name}"))
            for s in seeds:
                for arm in ("shared", "shared48", task_arm):
                    run = f"{RUNS}/j26_{bb}_{arm}_full_{res}_s{s}"
                    name = f"ext_{ds}_{split}_{bb}_{arm}_s{s}"
                    out.append((bb, f"{name} --mode adapter --adapter {run} {common} --out_dir {OUT}/{name}"))
                for arm in ("hydraT", "hydraR"):
                    run = f"{RUNS}/j26_{bb}_{arm}_full_{res}_s{s}"
                    name = f"ext_{ds}_{split}_{bb}_{arm}_s{s}"
                    out.append((bb, f"{name} --mode plugin --run_dir {run} {common} --out_dir {OUT}/{name}"))
    return out


def main():
    here = Path(__file__).resolve().parent
    hdr = ("# External test (Tausifa 28 Nov). Run with EVAL_PY=code/eval/eval_harness.py "
           "(score_run.py runs after each job).\n")
    setup = jobs("setup", ["1337"])
    (here / "setup.txt").write_text(hdr + "# SETUP decks only: format/parser check, not a result.\n"
                                    + "\n".join(j for _, j in setup) + "\n")
    test = jobs("test", SEEDS)
    chains = [[], [], []]
    for i, (_, j) in enumerate(test):          # round-robin: each chain mixes backbones and arms
        chains[i % 3].append(j)
    for k, c in enumerate(chains, 1):
        (here / f"test_chain{k}.txt").write_text(hdr + f"# TEST decks, chain {k}/3. Run once, after setup is settled.\n"
                                                 + "\n".join(c) + "\n")
    print(f"setup jobs {len(setup)}; test jobs {len(test)} -> chains {[len(c) for c in chains]}")


if __name__ == "__main__":
    main()
