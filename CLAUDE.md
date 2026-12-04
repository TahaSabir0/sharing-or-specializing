# sharing-or-specializing (local folder: IEEE) — instructions for agents

Journal study for **IEEE Transactions on Medical Imaging**: "Sharing or Specializing? A
Systematic Study of Parameter-Efficient VLM Adaptation for Heterogeneous Medical Image
Analysis". Mentor: Dr. Tausifa Jan Saleem (PI: Prof. Mohammad Yaqub, MBZUAI). GPU access
(Blackwell GPU 1) was extended past 13 Nov 2026 with no fixed end date; submission target ~15 Nov 2026.

Read **STATUS.md** first, then the parts of **PLAN.md** your task touches. PLAN.md §1 is
the fixed protocol every experiment follows; PLAN.md §7 is who does what and how the team
works. New teammates start with **KICKSTART.md**; method plug-ins follow **code/INTERFACE.md**.
Ask who you are working for (git `user.name`, or ask): rules below about launching GPU work
depend on it.

## Who's who (PLAN.md §7)
- **Taha Sabir:** lead; foundation code, GPU 1 (the only one who launches real runs), eval and
  scoring, records, E0/E1 plain-LoRA arms, paper lead. Explain ML reasoning plainly: Taha is
  comfortable with code but still building depth in ML.
- **Veronika Dmitrenko:** HydraLoRA plug-in, both modes (`hydraT`, `hydraR`), on Qwen and
  MedGemma; the Hydra head-similarity analysis in E7.
- **Alberto Montero Molina:** MedGemma port, E0/E2 on MedGemma (running the MedGemma Hydra arms
  too); supervision scaling (E9).
- **Thinh Quang Ly ("Alex"):** additional experiments: transfer matrix (E3), modality and
  dataset adapters (E4, E5), predicted routing (E6), representations (E7), RQ4 synthesis (E8).
- **Mentors:** Dr. Tausifa Jan Saleem (this paper), Prof. Mohammad Yaqub, Ahmed Aly.

## Folder map

| Path | Contents |
|---|---|
| `KICKSTART.md` | one-time setup for a teammate: access, clone, box, first smoke test |
| `STATUS.md` | current state, active runs, next steps (keep it current) |
| `PLAN.md` | the experiment plan (v2, 2026-10-16); changelog at the top |
| `PLAN_v1_2026-10-11.md` | archived v1 plan (frozen); Tausifa's 12 answers in its Appendix A |
| `paper/` | **frozen at b2fbac7 (12 Nov).** The manuscript now lives in `TahaSabir0/sharing-or-specializing-paper` (Overleaf GitHub sync pending: needs a premium account, asked Tausifa 13 Nov; local clone `C:/Users/tahas/research/IEEE-paper`): edit there, `git pull` first (once Overleaf is linked, mentors edit there too). `paper/hydra_sections_draft.md` stays here as notes |
| `references/papers/` | the 11 method papers + `METHOD_DIGEST.md` |
| `references/challenge_results/` | challenge-era ledgers: read-only, never mixed into new results (see its README) |
| `references/FLARE2026_Hexapus_paper_submitted.pdf` | our challenge paper (cite it) |
| `data/` | split design (`FLARE2026_data_pipeline_v2.md`), dataset census, holdout composition; `subsets/` for the scaling subsets |
| `ops/` | `cluster-config.md`: the box guide for this project (machine facts: `../MACHINES.md`) |
| `code/` | all journal code: env, data, train, methods, eval, analysis, configs (see `code/README.md`) |
| `results/` | `LEDGER.md` (numbers of record), `RUNS.csv` (run registry) and `predictions/` |
| `transcripts/` | meeting transcripts + `SUMMARY.md` |

**Code** lives in `code/` of this repo; `code/README.md` explains what each part is, where
it came from, and who builds what. It was seeded from the challenge code repo
(`TahaSabir0/MICCAI-FLARE-2026-Task-3`, branch `Taha/qwen35-sprint`, commit `bec2d1f`).
Look things up there only for history; don't develop in it. Use one topic branch (and one
worktree) per piece of work, and don't switch a shared checkout's branch.

On Taha's machine, the old challenge workspace `C:/Users/tahas/research/UGRIP/` is history: look things up there only
when a specific question needs it (for example its `PROGRESS.md`). Don't load it by
default.

## Research rules
1. **Follow PLAN.md §1 exactly.** Bare prompts; 768² cap (Qwen); rank 8 / α 16 / dropout
   0.05; per-example loss with batch 1 × grad-accum 8; 3 epochs, lr 2e-4; greedy decoding,
   EOS pinned, `enable_thinking=False`, `max_new_tokens=512`. Any change is a logged
   deviation.
2. **Pin every framework default explicitly.** Our biggest past bugs came from unset
   defaults: sampling leaking in, a thinking-mode default, a missing EOS.
3. **Match before comparing:** same data, resolution, prompt, decoding and scorer. Use the
   existing scorer (`score_single.py`); don't re-implement parsers.
4. **Per-dataset metrics, then the macro within each task.** Never pool across datasets.
   Label every evaluation surface (holdout, dev, validation-public).
5. **Holdout is touched once per finished arm.** Dev is inside the training pool, so v2 makes
   no selection decisions; if one arises, follow PLAN.md §1.7. Smoke tests evaluate on
   dev-select (a format check, not a result).
6. **Challenge numbers are not journal numbers** (`references/challenge_results/README.md`).
7. **Keep what's needed to reproduce a claim:** config, commit, deck md5, adapter, raw
   predictions, metric definition.
8. **Preserve negative results** and uncertainties; don't invent completion.

## Compute and execution
- Since 2026-10-14 all training and evaluation run on `mbz-yaqub` (Blackwell, **GPU 1 only**).
  `ws` is reference only: don't run jobs there. Project guide: `ops/cluster-config.md`;
  machines, access and GPU rules: `../MACHINES.md` (Taha's private workspace guide, single source).
- **Only Taha launches real runs and holdout evals** (`run_chain.sh`, `run_eval_chain.sh`).
  Everyone else launches GPU work only through `code/train/smoke.sh`, from their own clone in
  `/data/ugrip2026/journal/people/<name>/repo`. Never touch `/data/ugrip2026/journal/repo`
  or other people's runs; never kill a process you didn't start. Check `nvidia-smi -i 1` first.
- Delegate remote GPU/data work to the `cluster-executor` agent (shared across projects:
  `../agents/` in Taha's workspace repo, installed by `../setup.sh`)
  with a concrete task, branch/commit, GPU and budget.
- Long jobs: launch durably (nohup + log), report PID, log path, ETA and the collection
  command, then return. Don't poll for minutes.
- Before any full run, a method must pass the smoke gate (PLAN.md §3.3).

## Keeping the record
- After substantial work, update `STATUS.md`. Add new numbers to `results/LEDGER.md`; add
  plan changes to the PLAN.md changelog.
- After each meeting, summarise it into `transcripts/SUMMARY.md` (the `UGRIP-transcript`
  skill).
- Never commit credentials, datasets, weights or large build artifacts. Passwords are not
  stored in this repo.
- Commit focused changes; don't force-push.
