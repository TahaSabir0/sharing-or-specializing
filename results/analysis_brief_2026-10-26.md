# Where we stand: results, theories and the stats to test them

Meeting prep for Prof. Yaqub, 2026-10-26 (Taha).

All numbers come from `results/LEDGER.md` (holdout, mean ± SD over 3 seeds). Nothing has CIs yet.
`code/analysis/bootstrap.py` is written but has never been run, so treat everything as descriptive. The
cross-backbone numbers in §1 were computed from the ledger tables on 2026-10-26.

---

## TL;DR for the meeting

1. **Sharing and specializing are nearly tied.** On both backbones, every TaskLoRA − Shared gap is about 1–1.5
   seed SDs. The one clear exception is MedGemma detection, where TaskLoRA is +0.06 better.
2. **The direction of the small gaps repeats on the second backbone.** In 5 of the 6 tasks, the arm that leads on
   Qwen also leads on MedGemma. Shared leads on counting and classification. TaskLoRA leads on multi-label,
   regression (boneresorption) and reports.
3. **6× more parameters (Shared r48) never helps.** It is worse in 27 of 38 per-dataset cells. However, r48 is
   probably **not a clean capacity control**: with α/r fixed at 2, it trains with a larger effective step size
   (T3 below). We should raise this ourselves before a reviewer does.
4. **The report results are weak evidence.** Every fine-tuned model collapses toward "normal" boilerplate, and
   CRIMSON barely notices. MedGemma omits more abnormal findings yet scores higher.
5. **The stats need reframing.** Our headline is a near-tie, so the right test is an **equivalence test**, not
   "p > 0.05". And 3 seeds alone can never reach significance: the smallest possible two-sided p from a rank test
   on 3 vs 3 is 0.10.

---

## 1. The numbers

### Task macro (mean ± SD, 3 seeds)

| Task | Qwen Shared | Qwen TaskLoRA | Qwen r48 | MG Shared | MG TaskLoRA | MG r48 |
|---|---|---|---|---|---|---|
| Cls, BA ↑ | **0.737** ± .009 | 0.724 ± .010 | **0.737** ± .010 | **0.725** ± .009 | 0.720 ± .013 | 0.699 ± .012 |
| Multi-label, F1 ↑ | 0.610 ± .008 | **0.614** ± .003 | 0.596 ± .008 | 0.569 ± .007 | **0.583** ± .007 | 0.568 ± .009 |
| Detection, F1 ↑ | **0.903** ± .009 | 0.892 ± .021 | 0.882 ± .015 | 0.468 ± .034 | **0.528** ± .028 | 0.442 ± .034 |
| Counting, MAE ↓ | **12.96** ± 1.39 | 15.03 ± 1.77 | 19.68 ± 1.02 | **25.28** ± 2.54 | 29.20 ± 0.80 | 28.35 ± 2.57 |
| Regression, MAE ↓ | 11.35 ± .73 | **10.63** ± .51 | 12.31 ± .84 | 12.16 ± .39 | **11.91** ± .79 | 13.30 ± .46 |
| Report, CRIMSON ↑ | 0.822 ± .008 | **0.829** ± .004 | 0.817 ± .008 | 0.825 ± .003 | **0.832** ± .002 | 0.822 ± .000 |

Zero-shot is far below every fine-tuned arm. Most of that gap is output format: unparseable or cut-off answers.
It is not mainly missing knowledge.

### The specialization effect, TaskLoRA − Shared (positive = TaskLoRA better)

| Task | Qwen | MedGemma | Same sign? |
|---|---|---|---|
| Classification | −0.013 | −0.005 | ✓ Shared |
| Multi-label | +0.004 | +0.014 | ✓ TaskLoRA |
| Detection | −0.011 | **+0.060** (TaskLoRA ahead in 8 of 9 seed pairs) | ✗ |
| Counting (MAE) | −2.07 | −3.92 | ✓ Shared |
| Regression (MAE) | +0.72 | +0.25 | ✓ TaskLoRA |
| Report | +0.007 | +0.007 | ✓ TaskLoRA |

### Per dataset: where the gaps actually come from (Qwen / MedGemma)

- **Shared better on both backbones:**
  - counting (−2.1 / −3.9 MAE);
  - iugc regression (−0.18 / −0.22 MAE);
  - the small classification sets: neojaundice (−0.060 / −0.018), retino (−0.049 / −0.017), BUSI (−0.010 /
    −0.015), dental (−0.014 / −0.007).
- **TaskLoRA better on both:**
  - boneresorption (+1.6 / +0.7 MAE);
  - both multi-label sets;
  - BUS-UCLM classification (+0.045 / +0.015);
  - reports.
- **TaskLoRA better on MedGemma only:** detection on BUS-UCLM (+0.10) and BUSI (+0.065). On iugc detection both
  arms score 0.98–1.0, so there is no room for a gap.
- **Cross-backbone agreement, 19 cells:**
  - the sign agrees in 12 of 19 cells, including all 3 MAE cells;
  - within classification, Spearman ρ = 0.69 between Qwen and MedGemma gaps (n = 10, p ≈ 0.03).
  - This is exploratory: the cells are not independent.
- **r48 vs Shared:** r48 is worse in 27 of 38 cells (binomial p ≈ 0.014, also exploratory). Its single worst cell
  is MedGemma dental classification: 0.431 vs 0.585.

### Reports: omission (223 of 781 gold reports are abnormal)

| | Qwen Shared / TaskLoRA / r48 | MG Shared / TaskLoRA / r48 |
|---|---|---|
| Normal-on-abnormal ↓ | 0.611 / **0.568** / 0.727 | 0.703 / 0.715 / 0.734 |
| CRIMSON | 0.822 / 0.829 / 0.817 | 0.825 / 0.832 / 0.822 |

"Normal-on-abnormal" is the fraction of abnormal cases where the model wrote a normal report.

---

## 2. Overall sentiment (honest version)

- **The good news:**
  - The pipeline is clean: 0 malformed and 0 truncated outputs in every fine-tuned run, and the full protocol ran
    on 2 backbones × 3 seeds.
  - "Specialization buys little for 6× the storage" is a useful finding for a TMI audience, *if* we show it
    statistically and not by eyeballing.
- **The risks:**
  - "No difference" is the hardest result to defend. A reviewer will ask whether we lack power, whether the
    control is broken, and whether the metric is blind.
  - We need answers ready for all three: an equivalence test (power), the r48 effective-step-size issue
    (control), and stratified report scores (metric).
- **The most interesting thread:** where specialization *does* matter, namely MedGemma detection and
  boneresorption, and where sharing helps, namely counting, small datasets and iugc. That pattern is what RQ3 and
  RQ4 are about.

---

## 3. Theories, evidence and the tests that would confirm or refute them

### T1. A shared adapter "routes itself" through the prompt, so specialization adds nothing

**Claim.**
- The bare prompts differ by task and dataset, and the images differ by modality.
- So one shared r8 adapter can learn to behave differently per task without explicit routing.
- Rank 8 is enough capacity for that, so splitting it six ways gains nothing.

**Evidence for:**
- 0 malformed outputs in Shared: it never answers a classification question with a box.
- r48 brings no gain, so capacity does not look like the limit.

**Evidence against:**
- The r48 result is confounded (T3), so "capacity isn't binding" is not proven yet.

**Tests:**
- **Output-format error table** (planned E1 extra; CPU, existing predictions): does Shared ever answer in another
  task's format? Zero errors supports T1.
- **Subspace overlap between the six TaskLoRAs** (CPU, adapters already exist). Compare the column spaces of their
  ΔW matrices with the normalized subspace similarity from the LoRA paper.
  - High overlap: the tasks want the *same* directions, so sharing costs nothing.
  - Near-orthogonal subspaces: a shared r8 adapter *should* struggle, and the tie would need another explanation.
- **Effective rank of the r48 ΔW** (CPU): look at how fast its singular values fall off. If it effectively uses
  about 8 of its 48 directions, the extra capacity goes unused, which supports T1.
- **Gradient conflict** (a few GPU minutes, smoke-sized). On the trained Shared adapter, compute per-task gradients
  on about 50 examples per task and take their pairwise cosines, per layer.
  - Cosines near 0 or above it: little interference, which explains the tie.
  - Negative cosines for specific pairs: the place to look for where specialization should help (see T5).

### T2. The bottleneck is perception, not adaptation, which compresses all arm differences

**Claim.**
- LoRA adapts only the language model. The vision encoder and projector are frozen.
- On datasets where the frozen visual features don't contain the answer, no adapter arrangement can help, so all
  arms land on the same ceiling.
- Candidates: CMMD ~0.47, bcn20000 ~0.55, chestdr ~0.55.

**Evidence for:**
- The hardest cells have the smallest arm gaps on both backbones.
- The visible gaps sit in cells with headroom that are not perception-capped.

**Check first:** how many classes CMMD has. If it is binary, a balanced accuracy of 0.48 is **chance**: the model
learned nothing there, and the cell only adds noise to the macro.

**Tests:**
- **Linear probe on frozen vision features** for the hard datasets: extract features with forward passes only,
  then fit a logistic regression.
  - If the probe matches the fine-tuned balanced accuracy, the ceiling is in the image features, which supports T2.
- **Gap vs headroom**, per cell and backbone: Spearman between |TaskLoRA − Shared| and (1 − Shared score), using a
  permutation test that permutes within backbone. A positive correlation means differences only show up where
  there is room.

### T3. Shared r48 is not a clean capacity control: it trains with a ~6× larger effective step

**Claim.**
- LoRA computes ΔW = (α/r)·B·A. We kept α/r = 2 for r48, so α = 96.
- With Adam, each entry of B moves about one learning-rate step per update, whatever its gradient's size.
- The change in the layer's output is a sum over r such terms. So the size of the functional change per step grows
  roughly with α/r × r = α.
- That gives r48 an effective learning rate about **6× that of r8**. This is the same issue that motivated rsLoRA
  (which scales by α/√r instead).
- r48 therefore differs from Shared in *two* ways at once, capacity and step size, and the step-size change could
  be what hurts it.

**Evidence for:**
- r48 is the most collapsed arm on reports:
  - lowest unique-report ratio (0.09 vs 0.13);
  - highest omission;
  - and its counting is much worse on Qwen (19.7 vs 13.0).
- MedGemma dental classification falls to 0.431. That looks like **prediction collapse onto a few classes**, which
  is typical of steps that are too large.
- All of these are the signature of over-aggressive updates fitting the majority mode.

**Evidence against:**
- This is an approximate argument (it treats early Adam as sign-SGD). It has not been measured.

**Tests (cheap first):**
1. `trainer_log.jsonl`: plot r48 vs Shared loss curves. T3 predicts r48 drops faster early and ends lower, i.e. it
   overfits.
2. ‖ΔW‖_F per layer for the trained adapters (CPU): T3 predicts r48's updates are much larger.
3. Predicted-class distribution for MedGemma dental, r48 vs Shared: entropy, plus a chi-square test on the
   confusion matrix. This checks for collapse.
4. **Decisive test:** one r48 run with α = 16·√6 ≈ 39 (rsLoRA scaling) or lr/6, on MedGemma with one seed. It is
   cheap (~21–25 h wall) and would be a logged deviation.
   - If r48 then matches or beats Shared, our "6× parameters don't help" claim has to change to "capacity is
     confounded with step size".
   - If it is still no better, the capacity claim becomes much stronger.

**Why it matters:** "Is TaskLoRA's gain only from 6× parameters?" is RQ1's control. A reviewer who knows rsLoRA
will spot this.

### T4. Sharing helps low-resource datasets and inputs that carry several tasks

**Claim, part (a): small data.**
- Small tasks and datasets benefit from the mixture. Possible reasons: regularization, more total optimization
  steps, and features learned elsewhere.
- Counting has only 900 training questions. TaskLoRA-count gets about 338 optimizer steps in total (900 × 3 / 8),
  with warmup and decay squeezed into them. Shared gets about 15,000.
- Exposure per example is equal by design; the *optimization trajectory* is not.
- Counting is also microscopy, like bone_marrow classification, so features could transfer.

**Claim, part (b): multi-task images.**
- On **iugc**, the same ultrasound images carry classification, detection and regression questions.
- Shared beats TaskLoRA on iugc regression on *both* backbones.
- One mechanism to check: if the regression target is a geometric quantity (e.g. an angle) defined by the same
  structures the detection boxes mark, then detection supervision teaches exactly the landmarks regression needs.
- This is our "natural experiment" (PLAN E3): modality and dataset held fixed, only the output format varies.

**Evidence against:**
- Boneresorption is also small (70 holdout questions), yet it favours TaskLoRA. So "small → share" isn't
  universal. Possibly it is "small *and* has a related neighbour in the mixture → share".
- Boneresorption's neighbours are the dental X-ray tasks (dental classification, periapical multi-label). They may
  *compete* with it rather than help.

**Tests:**
- **E8 (planned):** per cell, Spearman of the specialization gap vs log training size, with a permutation test.
  Run on both backbones, then check whether the signs agree.
- **E3 transfer matrix:** C(det → reg) and C(cls → reg) on iugc. T4b predicts positive values.
- **Counting:** a Wilcoxon signed-rank test on paired per-image absolute errors, Shared vs TaskLoRA (n = 100). Also
  check whether the MAE is driven by a few dense images (error vs true count). If it is, report median and
  relative error too, because MAE on counts is heteroscedastic (errors grow with the count).
- **Overfitting check for the small classification sets:** compare fit on dev (which is inside the training pool,
  so it measures fit) against holdout, per arm. T4a predicts TaskLoRA fits training better but generalizes worse
  on the small sets.

### T5. Specialization helps where the backbone struggles: MedGemma detection

**Claim.**
- Specialization pays off where the shared adapter is under strain.
- MedGemma struggles with BUS detection, and on BUSI and BUS-UCLM the *same* images carry both classification
  labels and boxes. In a shared adapter those two outputs may pull in different directions.
- TaskLoRA removes that conflict.
- On Qwen, detection is easy (0.90), so there is nothing to win.

**Evidence for:**
- The gain is +0.06 and TaskLoRA leads in 8 of 9 seed pairs. It sits entirely on the BUS sets, not on iugc.

**Evidence against:**
- r48 doesn't help MedGemma detection (0.442). That rules out "more capacity" as the reason, unless T3's confound
  is masking it.

**Tests:**
- **Paired per-image test:** Wilcoxon on IoU over the 72 BUS images, plus a paired bootstrap on F1. Be clear that
  n = 22 for BUS-UCLM, so CIs will be wide.
- **Gradient cosine,** classification vs detection, on BUS images in the MedGemma Shared adapter (same tool as in
  T1). T5 predicts negative cosines on MedGemma and not on Qwen.
- **The separate MedGemma-vs-Qwen detection gap (0.47 vs 0.90).** The ledger's working hypothesis is that wide
  images get squashed to 896², which hurts x-localization (x-correlation 0.2 vs y 0.7). Before believing it, rule
  out **range restriction**:
  - if lesions vary less horizontally (gold box centres spread less in x than in y), correlation in x will be low
    even with decent errors.
  - Compare the SD of gold cx/W vs cy/H, and the mean absolute centre error in normalized x vs y.
  - Then take Spearman of per-image IoU vs aspect ratio within BUSI. All of this is CPU work on existing
    predictions.

### T6. Our report numbers mostly measure "normal boilerplate", and CRIMSON is lenient about it

**Claim.**
- IU-XRay is 71% normal, and every fine-tuned model learns to write the modal normal report.
- CRIMSON rewards that, so arm differences in CRIMSON mostly reflect the normal cases.
- The real clinical question is how often abnormal findings get missed.

**Evidence for:**
- MedGemma omits more (0.70 vs 0.61) and still scores higher on CRIMSON.
- Fine-tuning moves CRIMSON only from 0.797 (zero-shot) to ~0.82.
- Qwen TaskLoRA cuts omission by about 4 points but gains only +0.007 CRIMSON.

**Tests:**
- **CRIMSON stratified by gold normal vs abnormal** (CPU: per-sample scores already exist). T6 predicts a large
  gap, with arm differences concentrated in the abnormal subset.
- **Constant-report baseline:** score the single most common training report for all 781 cases (~45 min of
  CRIMSON on GPU). If it gets close to 0.80, it becomes the floor every arm must be read against. This is the most
  important reviewer defence for the report task.
- **McNemar's test on omission:** TaskLoRA vs Shared, on the same 223 abnormal cases, missed or not.

---

## 4. The statistics plan

### Confirmatory (already in PLAN §1.11; just run `bootstrap.py`)

| Test | What it gives | Notes |
|---|---|---|
| Stratified bootstrap, 10k resamples, macro recomputed | 95% CI per task and arm | resamples questions within each dataset, so small datasets don't vanish |
| Paired bootstrap on the same questions | CI for TaskLoRA − Shared, TaskLoRA − r48 and r48 − Shared | pairing removes question difficulty from the comparison, so the CIs are much tighter |
| Two-level bootstrap (seeds, then questions) | CI that includes seed noise | with 3 seeds, the seed level is coarse: say so |
| Holm across 6 tasks per contrast | multiplicity control | report adjusted and unadjusted p |

### What I would add, and why

1. **Equivalence testing (TOST), the most important addition.**
   - Our claim is "no meaningful difference". p > 0.05 does not show that; a 90% CI lying entirely inside ±δ does.
   - We need a smallest effect size of interest per task. Suggestions to agree with Yaqub: BA 0.02, F1 0.02,
     detection F1 0.03, counting 2 MAE, regression 1 MAE, CRIMSON 0.01. Anchor them to seed-to-seed SD:
     differences smaller than retraining noise are not actionable.
   - We've already seen the point estimates, so state the δ values transparently, and fix them *before* running
     the bootstrap.
2. **Cross-backbone replication, as a secondary result.**
   - Spearman of per-cell gaps (Qwen vs MedGemma), with a permutation test permuting cell labels.
   - Do it within a metric family, or after standardizing each cell by its seed SD. Mixing BA and MAE scales
     inflates ρ: the naive all-19 ρ is 0.60, but over the 15 non-MAE cells it is 0.33.
   - Sign agreement as a supporting statistic.
3. **Per-question paired tests for small cells,** as robustness:
   - McNemar for per-question correctness;
   - Wilcoxon for paired absolute errors (counting, regression) and IoU (detection).
4. **Variance decomposition:**
   - how much of the variance is seed, how much is question sampling, how much is arm.
   - A linear mixed model on per-question outcomes (absolute error, CRIMSON, IoU):
     outcome ~ arm × backbone + (1 | seed) + (1 | question).
   - This turns "gap ≈ 1.5 SD" into a proper statement, and the arm × backbone term formally tests whether
     specialization depends on the backbone.
5. **Label the post-hoc theories as exploratory** (T3–T6 were all formed after seeing the numbers). The paper
   keeps a clear confirmatory set (§1.11) and an exploratory set.

### Pitfalls to mention so it's clear we know them

- With 3 seeds, a rank test across seeds can never give p < 0.05 (minimum two-sided p = 0.10). Power has to come
  from the questions.
- The 19 cells are not independent: the 10 classification cells share one adapter per arm. Cell-level tests are
  descriptive.
- Small cells (BUS-UCLM detection n = 22, boneresorption 70, counting 100) will have wide CIs. Don't build claims
  on them alone.
- Macro over datasets means a 52-question set weighs as much as a 420-question set. That is by design, but it
  amplifies small-set noise.
- A MAE on counts is dominated by dense images, so report a robust error alongside it.

---

## 5. Suggested priorities

**This week, CPU only, existing predictions and adapters:**
1. Run `bootstrap.py`: CIs, paired contrasts, Holm, plus the TOST framing.
2. Stratified CRIMSON, McNemar on omission, and the output-format error table.
3. The T3 checks: loss curves, ‖ΔW‖ per layer, r48 effective rank, dental class distribution.
4. TaskLoRA subspace overlap.
5. MedGemma detection: rule out range restriction, test aspect ratio.

**Small GPU additions** (decide with Yaqub, all logged deviations):
- the constant-report CRIMSON baseline (~45 min);
- gradient-conflict cosines (minutes);
- an rsLoRA-scaled r48 on MedGemma, one seed (~1 day).

**Already planned and directly testing these theories:**
- E3 for T4b and the iugc experiment;
- E8 for T2 and T4a;
- E7 for T1.

---

## 6. Questions to put to Prof. Yaqub

1. Is equivalence testing with pre-stated δ the right framing for a "near-tie" headline at TMI? And who sets δ?
2. T3: should we fix the r48 control (an rsLoRA-scaled arm) or report the confound as a limitation?
3. Is a constant-report CRIMSON baseline enough to defend the report task, or should we add an abnormal-only
   metric as the headline for reports?
4. Hydra (the remaining Phase A arms) hasn't been pushed. Should Phase B GPU work (E3 first, which tests T4b)
   start now, ahead of the PLAN's "Phase A first" rule?
