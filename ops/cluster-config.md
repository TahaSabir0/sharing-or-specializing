# Compute operations guide (journal study)

## Current setup (since 2026-10-14): one card, `mbz-yaqub` GPU 1

Teammates: the step-by-step setup is `KICKSTART.md`; the rules are PLAN.md §7. This page is the
reference for working on the box.

Taha / AI agents: machine-level facts (access, VPN, SSH config, hardware, shared assets, the
password) live in one place, the private workspace guide `MACHINES.md` one level above this repo
(`TahaSabir0/research-ops`). This page keeps only what this project's team needs; if a machine
fact changes, change it there and keep this page consistent.

**Access**
- Box `mbz-yaqub`, `10.67.33.33`, shared account `ugrip2026`, reachable on the MBZUAI VPN.
  Password: from Taha by DM (never in the repo). End date of access: open.
- Connect with SSH agent forwarding (`ForwardAgent yes`, KICKSTART §4.1), so `git` on the box uses
  your own GitHub key; nothing is stored on the shared account.
- **GPU 1 only.** The other 7 cards belong to other people. `ws` is reference only: no jobs
  there; its copies of decks, models and envs are a read-only reference.

**Who runs what on GPU 1**

| Job | Who | How |
|---|---|---|
| Real training runs (3 at a time, days each) | Taha | `code/train/run_chain.sh` from `/data/ugrip2026/journal/repo` |
| Holdout evaluations | Taha | `code/eval/run_eval_chain.sh code/eval/jobs/<file>.txt` |
| Smoke tests (50 steps + tiny eval, one at a time for the whole box) | anyone | `code/train/smoke.sh <name> <config>` from your own clone |

Measured (2026-10-14/16): 3 runs at once give 2.0× the throughput of one; at 3 the card is
~90% busy, so a 4th job mostly slows the others (accepted for a short smoke test). Each Qwen
training run needs ~17–20 GB; `smoke.sh` refuses if < 25 GB are free.

**Layout on the box**

| Path | What | Who writes |
|---|---|---|
| `/data/ugrip2026/journal/repo` | the clone real runs use (`main`) | Taha only |
| `/data/ugrip2026/journal/people/<name>/repo` | your clone | you |
| `/data/ugrip2026/journal/data/` | decks + `dataset_info.json` + tokenized caches | read only |
| `/data/ugrip2026/journal/runs/<run_id>/` | real runs, eval outputs, chain logs | Taha's jobs only |
| `/data/ugrip2026/journal/runs/smoke/` | smoke runs, the smoke lock (`.lock`, `.holder`) | `smoke.sh` |
| `/data/ugrip2026/models/` | `Qwen3.5-9B`, `medgemma-1.5-4b-it`, `CRIMSON-medgemma-4b` (+ challenge `Qwen3-VL-8B-Instruct`) | read only |
| `/data/ugrip2026/LLaMA-Factory-v5` | LF v0.9.5 (`7af9095`) + tf5 patch | frozen |
| envs | `flare-blackwell-v5` (train/eval), `crimson-score` (report judge); challenge-era `flare-blackwell` | frozen: never `pip install` |

**Updating `/data/ugrip2026/journal/repo` (Taha).** Its `origin` is the git bundle
`/data/ugrip2026/relay/journal.bundle`, not GitHub, and `main` has no upstream set, so a bare
`git pull` fails. Push to GitHub, then relay:
```
git bundle create /tmp/journal.bundle main               # local, on main
scp /tmp/journal.bundle blackwell:/data/ugrip2026/relay/journal.bundle
ssh blackwell 'cd /data/ugrip2026/journal/repo && git pull --ff-only origin main && git log --oneline -1'
```
Check the printed commit before launching anything from it. Pull only when no chain is about to
start a run with changed code (STATUS "Things to remember").

**Never:** launch GPU work other than `smoke.sh` (unless you are Taha); use a GPU other than 1;
kill a process you did not start; write outside your folder and `runs/smoke/`; install into
shared envs; store credentials on the box.

**Checks:** `nvidia-smi -i 1` (load), `cat /data/ugrip2026/journal/runs/smoke/.holder` (who holds the
smoke lock), `cat /data/ugrip2026/journal/runs/chain_*.log` (real-run chains).

**Verified 2026-10-14:** `flare-blackwell-v5` package versions identical to ws `flare-ws-v5`
(`code/env/LF_VERSION.md`); LF source byte-identical to ws; decks identical to ws once image paths
are remapped (md5s in `data/DECK_MANIFEST_blackwell.json`). Training is **not** bit-reproducible
across machines (STATUS 2026-10-14), so every compared run is trained and evaluated here.

