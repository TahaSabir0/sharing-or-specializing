#!/usr/bin/env python3
"""Write the eval-chain job files for the external test (OmniMedVQA cls, ReXGradient report).

Every arm x seed + ZS-bare + ZS-prompt, both backbones, eval_harness.py (EVAL_PY=code/eval/eval_harness.py).
Routing: TaskLoRA = its cls adapter on OmniMedVQA, its report adapter on ReXGradient; Hydra-T/-R =
plugin mode (the task id picks the head); Shared / Shared r48 = one adapter.
Batch size 1 for every job (PLAN: one question at a time; Hydra and MedGemma holdout evals used
eval_harness.py --batch_size 1). All arms here use eval_harness.py, so comparisons stay paired.

  python code/eval/jobs/ext/plan_ext.py           -> setup.txt, test_chain{1,2,3}.txt
  python code/eval/jobs/ext/plan_ext.py --rexfix  -> rexfix_chain{1,2,3}.txt (5 Dec 2026: the 34 ReXGradient test
      jobs again, on rex_test_8bit.jsonl. The first run's images were 16-bit PNGs clipped to white by
      convert("RGB"); code/external/rex_to8bit.py. Same names and out_dirs; the invalid outputs are moved aside first.)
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


def jobs(split, seeds, rex_deck=None):
    out = []
    for bb, (res, bs) in BB.items():
        for ds, (task, task_arm) in DS.items():
            deck = rex_deck if (rex_deck and ds == "rex") else f"{DECKS}/{ds}_{split}.jsonl"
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


def rexfix(here):
    test = [j for _, j in jobs("test", SEEDS, rex_deck=f"{DECKS}/rex_test_8bit.jsonl") if j.startswith("ext_rex_")]
    # Hours per job measured on the first ReXGradient test run (1-2 Dec, 3 jobs at once).
    hours = {("q35", "zsbare"): 6.9, ("mg15", "zsbare"): 5.6, ("q35", "zsprompt"): 1.6, ("mg15", "zsprompt"): 2.3,
             ("q35", "adapter"): 1.75, ("mg15", "adapter"): 1.1}

    def cost(j):
        p = j.split()[0].split("_")
        return hours[(p[3], p[4] if p[4].startswith("zs") else "adapter")]

    chains, load = [[], [], []], [0.0, 0.0, 0.0]
    for j in sorted(test, key=cost, reverse=True):
        k = load.index(min(load))
        chains[k].append(j); load[k] += cost(j)
    hdr = ("# ReXGradient external test RERUN on 8-bit images (5 Dec 2026). EVAL_PY=code/eval/eval_harness.py.\n"
           "# The first run's images were 16-bit PNGs clipped to white (invalid; outputs moved aside).\n")
    for k, c in enumerate(chains, 1):
        (here / f"rexfix_chain{k}.txt").write_text(hdr + f"# chain {k}/3 (expected {load[k - 1]:.0f} h)\n"
                                                   + "\n".join(c) + "\n")
    print(f"rexfix jobs {len(test)} -> chains {[len(c) for c in chains]}, expected hours {[round(x) for x in load]}")


def main():
    here = Path(__file__).resolve().parent
    import sys
    if "--rexfix" in sys.argv:
        return rexfix(here)
    hdr = ("# External test (Tausifa 28 Nov). Run with EVAL_PY=code/eval/eval_harness.py "
           "(score_run.py runs after each job).\n")
    setup = jobs("setup", ["1337"])
    (here / "setup.txt").write_text(hdr + "# SETUP decks only: format/parser check, not a result.\n"
                                    + "\n".join(j for _, j in setup) + "\n")
    test = jobs("test", SEEDS)
    # Balance the 3 chains by expected run time (longest first onto the least-loaded chain).
    # Seconds per question measured on the setup run (29 Nov, 3 jobs at once, model load included).
    spq = {("omni", "q35", "zsbare"): 14.5, ("omni", "mg15", "zsbare"): 7.1, ("rex", "q35", "zsbare"): 8.4,
           ("rex", "mg15", "zsbare"): 4.7, ("omni", "q35", "zsprompt"): 0.65, ("omni", "mg15", "zsprompt"): 0.85,
           ("rex", "q35", "zsprompt"): 1.0, ("rex", "mg15", "zsprompt"): 2.2, ("omni", "q35", "adapter"): 0.65,
           ("omni", "mg15", "adapter"): 0.65, ("rex", "q35", "adapter"): 1.41, ("rex", "mg15", "adapter"): 0.97}
    nq = {"omni": 12971, "rex": 3376}

    def cost(j):
        p = j.split()[0].split("_")            # ext_<ds>_test_<bb>_<arm>[_s<seed>]
        arm = p[4] if p[4].startswith("zs") else "adapter"
        return spq[(p[1], p[3], arm)] * nq[p[1]]

    chains, load = [[], [], []], [0.0, 0.0, 0.0]
    for j in sorted((j for _, j in test), key=cost, reverse=True):
        k = load.index(min(load))
        chains[k].append(j); load[k] += cost(j)
    for k, c in enumerate(chains, 1):
        (here / f"test_chain{k}.txt").write_text(
            hdr + f"# TEST decks, chain {k}/3 (expected {load[k - 1] / 3600:.0f} h). Run once, after setup is settled.\n"
            + "\n".join(c) + "\n")
    print(f"setup jobs {len(setup)}; test jobs {len(test)} -> chains {[len(c) for c in chains]}, "
          f"expected hours {[round(x / 3600) for x in load]}")


if __name__ == "__main__":
    main()
