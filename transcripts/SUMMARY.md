# Meeting summaries — journal study

Condensed summaries of the journal-study meetings. Raw transcripts are kept next to this
file as the ground truth; speaker labels in them are unreliable. Append a new block at the
bottom after each meeting (use the `UGRIP-transcript` skill). Challenge-era meetings are in
`C:/Users/tahas/research/UGRIP/transcripts/SUMMARY.md`.

---

### 2026-10-02 — Results celebration + journal kickoff (Tausifa Jan Saleem)

**Decisions:**
- Next paper: Tausifa's "Sharing or Specializing?" study, targeting **IEEE Transactions on
  Medical Imaging**, 15-page limit, submission around **15 November 2026**.
- Compute: the 4× A5000 GPUs on `ws` until **31 October** (approved by Dr. Yaqub). A larger
  GPU can be requested for specific experiments, for example high resolution.
- Two backbones: Qwen and MedGemma.
- Run every experiment by the end of October, then focus on writing.

**Action items:**
- Taha: make the list of experiments and divide it among the team, ideally by the end of
  the next day; a follow-up meeting after a week.
- Taha: upload the FLARE challenge paper to arXiv (requested by Tausifa and Alex).

**Context:**
- Hexapus placed first in FLARE 2026 Task 3. The organizers write the summary paper; the
  team's challenge paper goes through review into the joint 2025/2026 challenge
  proceedings (a book, not a journal).

Raw: `10-02-2026.txt`.

---

### 2026-10-11 — Plan confirmation (Tausifa Jan Saleem, full team)

No transcript saved.
- The experiment plan (`PLAN.md`) was confirmed by Tausifa and the whole team **with no
  changes**, including the trimmed working budget (PLAN.md §8) and the team assignment
  (§7).
- Work starts: Taha on the shared foundation; everyone else codes their study modules
  against the interface doc.

---

### 2026-10-22 — Check-in (Tausifa Jan Saleem, Taha, Veronika)

**Decisions:**
- Working deadline: Tausifa suggests aiming for **end of November 2026** (TMI has no fixed
  deadline). This is later than the ~15 Nov target in CLAUDE.md/PLAN.md.
- Run model confirmed: only Taha launches full runs on the GPU; teammates build their part,
  run smoke tests, and hand a ready run to Taha.

**Results discussed (early, not of record):**
- First E0/E1 numbers (zero-shot, format prompt, shared LoRA, shared rank 48, task LoRA on 2
  seeds; third seed trained, not yet evaluated) are mixed: shared ≈ task LoRA on
  multi-label; the rank-48 shared adapter wins classification, task LoRA second.
- Taha's reading: the challenge-era task-adapter advantage was partly from prompts and
  per-task tuning (e.g. classification rebalancing) the shared adapter didn't get. Bare
  prompts remove that. Tausifa agreed the challenge comparison wasn't fair.
- Tausifa: follow up with the transfer analysis (does one task help another, E3).

**Mentor guidance:**
- Tausifa: put results into the Overleaf TMI manuscript as they come in, so she can track
  them and decide whether more experiments are needed.
- Tausifa to Veronika: keep rank and all other settings identical to Taha's for a fair
  comparison (PLAN.md §1).
- If an experiment later needs one larger GPU or more time, ask Dr. Yaqub for 10–15 extra
  days. For now, keep the current plan.

**Action items:**
- Taha: evaluate the third task-LoRA seed, average across seeds, then share with Tausifa.
- Taha: add Tausifa to the GitHub repo; share next week's UAE schedule (sent in group chat).
- Veronika: HydraLoRA code written and tested on CPU; next, test it on the box and push.
- In-person meetings next week in the UAE: Taha arrives Tue 27 Oct around noon; meeting
  with Dr. Yaqub on Wed 28 Oct (Taha also wants to discuss PhD applications). Veronika is
  already in Abu Dhabi.

**Open questions / blockers:**
- Alex: not travelling to the UAE, hasn't asked for box access, and nobody had heard from
  him recently.

Raw: `10-22-2026.txt`.

### 2026-11-21 — Check-in (Tausifa Jan Saleem, Taha, Veronika)

**Status reported:**
- All runs done except E9 (supervision scaling, remaining seeds), expected done **Tue 24 Nov
  2026**. E6 dropped (Taha: not needed).
- Headline so far: under the shared base recipe (PLAN.md §1), shared vs. specialist adapters
  show no clear winner. The challenge-era specialist edge came from extra per-adapter tuning.

**Decisions:**
- Story: cite the challenge paper's specialist advantage, then show it came from per-task
  tuning; with matched recipes the shared adapter generalises. The paper's aim is to explain
  when and where specialists start to pay off (data amount, E9). Tausifa agreed.
- GPU: Tausifa asked Ahmed to keep access one more week; another week after that is fine if
  needed. Taha suggests giving it up after QA and asking again later if a new question needs
  compute.

**Mentor guidance / technical:**
- Table 4 (zero-shot): add a **ZS-bare** column next to ZS-prompt.
- Transfer matrix (E3): check output format when an adapter is scored on a task it wasn't
  trained for (e.g. a classification adapter on detection). Report how many answers are
  badly formatted, and rerun the full transfer analysis on only the well-formatted answers.
- Tausifa: try **constrained decoding** to force the format for this analysis. It was never
  used in the challenge, because specialists never gave badly formatted output. This
  changes decoding (PLAN.md §1), so it is a logged deviation/side analysis.
- Taha: Qwen's medical ability is not well documented (top challenge teams didn't use Qwen),
  so the paper adds that too.

**Action items:**
- Taha: update Overleaf with the latest manuscript (updated in the repo, not yet pushed to
  Overleaf), as soon as possible.
- Taha: add ZS-bare column; E3 format-error counts + well-formatted-only matrix; scope
  constrained decoding.
- Taha: once experiments finish, propose a meeting time. Likely Fri 27 Nov (US evening /
  Sat morning UAE); Taha travels from Tue night 24 Nov for Thanksgiving.
- Tausifa: start shaping the paper once experiments are done.
- Veronika: nothing new; waiting for results, ready to help with analysis.

**Open questions / blockers:**
- Alberto didn't join; status unknown.
- How to do constrained decoding (method, tooling) is still open.

Raw: `11-21-2026.txt` (from `FLARE work (2).docx`).
