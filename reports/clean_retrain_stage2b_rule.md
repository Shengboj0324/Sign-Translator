# Clean retrain stage 2b: a fresh clean prior P0 (seed 1) read under recogniser v2's leg rule (DRAFT, not declared)

**Status: draft.** Written 2027-01-02 on branch `clean-retrain-s2b` (from main 5a96367), at the coordinator's
decisions of 2027-01-02: adopt the recogniser leg rule with no tokenizer retrain; a fresh leg 1 with a new seed; RC0
unchanged (an audit table of earlier v2 reads is report only); more clean word data after stage 2b. Nothing here is
declared; no pod runs and nothing trains until the coordinator declares it.

**Stage 2's declared rule applies in full** (`reports/clean_retrain_stage2_rule.md`, declared 2027-01-02 05:25 UTC,
SHA-256 `e94b5d71…`, with its erratum `reports/clean_retrain_stage2_rule_erratum.md`), **except where this file
says otherwise.** The differences are listed in section 2; every limit not named there is stage 2's, unchanged.

Sources: the stage 1c plan (`docs/research/clean_retrain_stage1c_plan.md`), stage 2's result
(`reports/clean_retrain_stage2_result.md`), the pre-test bars (`reports/clean_retrain_s2b_pretest_bars.md`, ec80320,
committed before any stage-2b code or number) and the prep report (`reports/clean_retrain_s2b_prep.md`).

## 0. Disclosures (read first)

1. **The leg rule was chosen after stage 2 failed.** Stage 2 stopped at C1 (0.4333 against 0.64) and C2 (0.4833
   against 0.6267). The diagnosis came afterwards: recogniser v2 feeds its input's raw unit columns, the four leg
   joints included, to a linear layer; legs are observed in 3.8–12.4% of the clean corpora's leg cells; a generator
   decodes every element as valid. Resetting the legs to neutral for v2 raised T-c′'s reconstruction of the 60 words
   0.617 → 0.933 and the stopped leg 1's free runs 0.433 → 0.883 (10k) and 0.483 → 0.850 (20k).
   **The independent reviewer's answer to "legitimate instrument correction or after-the-fact fix?" is in section 12.**
2. **The numbers the new thresholds come from were seen before this rule.** L11c's free runs under the rule (0.9167,
   0.8833) were first read in the stage 1c plan's addendum 4; PT-L5 reproduced them exactly through the declared
   wrapper. The formula that turns them into thresholds is stage 2's, unchanged (0.8 × L11c, floor 0.20).
3. **The stopped run's leg 1 would pass the new thresholds** (0.883 ≥ 0.733 and 0.850 ≥ 0.707, read under the rule).
   So stage 2b **retrains leg 1 with a new seed** (seed 1) and the leg 2 from it, so that C1, C2 and the read judge a run
   no one has seen. The stopped run is never used as C.
4. **Only recogniser v2's readings change.** G2 (spotting) and W1 (word top-5) are read under the rule in **both**
   arms. Back-translator v1 (P, A, G1, G3), the wrists (WA), the copy features (W2) and the face/blink activity (N) read
   the unmodified states; PT-L1 proves their inputs byte-identical with the legs invalid.
5. **G2's −0.02 and W1's −0.05 were not derived from a v2 reading of W.** G2's floor is the project-wide spotting
   floor (W5's precedent, stage-2 plan line 434); W1's is the plan's recognisability margin (stage-2 plan line 439;
   stage 1's rule). Neither moves.
6. **One claim is inferred, not measured:** that v2 "effectively learnt the legs as neutral". Leg observation was
   measured on the clean corpora (3.8–12.4%), not on v2's own training manifest. The module docstring states it more
   firmly; the module is not edited, because the pinned thresholds record its SHA-256 (`32116164…`).
7. **The avatar never sees the rule.** RC0's renderer holds the legs at rest (`retarget_state(drive_legs=False)`,
   `LEG_JOINTS` = the rule's four joints); PT-L4 shows its output byte-identical with the legs invalid, and the same for
   avatar v3. If a future renderer or instrument reads the legs, this rule does not cover it.
8. **Earlier v2 comparisons carry the confound.** The audit table in `reports/clean_retrain_s2b_prep.md` lists every
   declared read that used recogniser v2; report only, nothing is re-read, RC0 is not changed.

## 1. Question

Stage 2's, unchanged: with vocabulary, word choice, timing and composition held fixed, does replacing RC0's generator
(d2 + W14b) with the clean one (T-c′ + P0) still carry meaning above blank, without copying, with both wrists inside the
real-signer span and the face held (adequate), and lose no more than 0.024 nats (parity)?

## 2. What differs from stage 2

| Item | Stage 2 | Stage 2b |
|---|---|---|
| **Recogniser v2's input** | the states as generated | **leg rule `v2-leg-rule-v1`** (`signtranslator/eval/v2_leg_rule.py`): the body channel's `LeftThigh`, `LeftShin`, `RightThigh`, `RightShin` are marked invalid in v2's own input batch (a copy), so v2 reads them at the neutral value. Applied to every v2 reading of the read (G2 in both arms, W1 in both arms) and of C1/C2 (C and the L11c reference alike). Nothing else changes |
| **C** | `tokens-rvq-clean-s2-p0-f12` step 21000 | **`tokens-rvq-clean-s2b-p0-f12` step 21000**, initialised from `tokens-rvq-clean-s2b-p0-l11c` step 20000; **both legs trained with `--seed 1`** (checked in both run.json files). Everything else of the schedule is stage 2's (section 6) |
| **C1 / C2 thresholds** | 0.64 / 0.6267 | **0.7333 / 0.7067** (44 and 43 of 60 words), pinned in `reports/clean_retrain_s2b_c1c2_words.json` (SHA-256 `6dbfb019…`; section 7) |
| **Draws** | S 301–324, W read 325–340 | **S 341–364, W read 365–380** (stage 2's draws are not reused; the W read of stage 2 generated samples at 325–340 before it was stopped). Checked unused over 1,107,992 R2 keys (highest draw below 900: 232) and the repository: `reports/clean_retrain_s2b_draw_check.json` |
| **R2 prefix** | `round20/clean-prior-s2` | `round20/clean-prior-s2b` |
| **Pins (void if any fails)** | stage 2's | stage 2's, plus: every words and sentences output records `leg_rule = v2-leg-rule-v1`; every C1/C2 exposure read carries the leg-rule sidecar naming its payload's SHA-256, recogniser v2, and the module SHA-256, which must equal the one the pinned thresholds were read with (`32116164…`); otherwise the check exits as a setup error, never as a stop; both legs' seed is 1; the pod smoke fails unless its verdict records the leg rule and every pin passes |
| **Budget** | $130 bound | **Planned $100** (upper), see section 10. The owner's update of 2027-01-02: the bound is soft. An overrun is allowed when there is evidence it helps and **needs a recorded reason** in this rule's erratum and the coordinator's sheet; it is **not a stop**. Only the $6/h total Runpod cap is hard. **K = 24 is fixed at declaration:** after declaration an overrun may pay for reruns (infrastructure, a failed leg retry as stage 2's erratum item 2) and the declared read's real cost, never for extra draws; the verdict voids on any other number of draws (`clean_prior_s2_read.decide`) |

**Stage 2's erratum, read for stage 2b:** its code fixes and clarifications apply, with `clean_prior_s2.sh` read as
`clean_prior_s2b.sh`, the prefix `clean-prior-s2` as `clean-prior-s2b`, draws 301–340 as 341–380, and the $130 bound as
this rule's soft budget. The stage-2 read's own error message still names draws 301–324; stage 2b's values are set by
`clean_prior_s2b_read.configure` (the stage-2 file is not edited).

Everything else is stage 2's: S (1,223 captions, `8eb2635c…`), the clean mix (`65484269…`), T-c′ and its refit gains,
r-clean, the clean stage-2 model and `EMPTY_DENSITY` 1.1818, R+P+L / T* / FL0.1 / finger filter, guidance and
temperatures, one sample per entry per draw, K = 24, the canary, every condition's limit and bound, the outcomes.

## 3. Data

Stage 2's section 3, unchanged. The W read's entries are the r-clean entries with a recogniser-v2 label: **1,028** in
stage 2's entries phase (`round20/clean-prior-s2/inputs/entries.json`). Stage 2b's entries phase recomputes the list
from the same inputs, and the verdict voids unless both arms' word outputs cover exactly **that recomputed list**
(stage 2's erratum item B4).

## 4. Conditions (limits unchanged)

Stage 2's section 4 table applies as written. Under the leg rule:
- **G2:** recogniser-v2 own-word spotting recall, C − W, two-way lower bound > −0.02 — both arms read under the rule.
- **W1:** per-entry mean of v2 top-5 over 16 samples, C − W, lower bound > −0.05 — both arms read under the rule.
- P, A, G1, G3, WA, W2, N: unchanged, on unmodified states.

## 5. Void

Stage 2's section 5 and erratum, plus the pins of section 2 above (`clean_prior_s2b_read.py`: `pin_checks.leg_rule`,
`c_run_checks` leg 1 and leg 2 seed 1).

## 6. The schedule

Stage 2's section 6 with `--seed 1` and the stage-2b run names: `runpod/fleet/clean_prior_s2b.sh` (stage 2's leg
script with those three changes only; a test compares their trainer commands line by line). Leg 1: `LEG=l11c`, 20k of
a 60k cosine, ASLLVD and RIT at weight 60. Leg 2: `LEG=f12` from leg 1's step 20000, weight 3, 21,000 steps.
**C is leg 2's step 21000.** Nothing is selected on a judge.

## 7. Checkpoints and outcomes

| # | When | Check | Stop means |
|---|---|---|---|
| C0 | before any pod | PT-L1 to PT-L5 pass; rule reviewed and declared; a smoke passes end to end on the declaring bundle (`runpod/fleet/clean_prior_s2b_smoke.sh`) | no pod |
| C1 | leg 1's step-10k checkpoint, read after leg 1 finishes | free-run top-5 on the pinned 60 words, read by `scripts/clean_prior_s2b_exposure.py` (leg rule), ≥ **0.7333** | stop the chain |
| C2 | leg 1, step 20k | free-run ≥ **0.7067**; no non-finite loss; no run of ≥ 50 consecutive steps with gradient norm > 8 × the running median | stop before leg 2 |
| C3 | after leg 2 | the read (sections 4 and 5) | the outcomes |

**Thresholds (stage 2's formula, read under the rule in both arms).** C_k ≥ max(0.20, 0.8 × L11c's free-run top-5 at
step k). L11c through the declared wrapper under the rule: 55 of 60 at 10k (0.9167) and 53 of 60 at 20k (0.8833)
(PT-L5; `round20/clean-prior-s2b/pretests/ptl5/exposure-l11c-*.json`). So C1 ≥ 0.8 × 55/60 = 0.7333 (44 words) and
C2 ≥ 0.8 × 53/60 = 0.7067 (43 words).

**Report only (never a bar):** the tokenizer ceilings under the fixed rule, `recon_full` top-5: d2 0.9333 (L11c 20k),
T-c′ 0.9333 (the stopped leg 1's 20k); ratio 1.00 (capped at 1).

**Outcomes:** stage 2's (GO-PARITY, GO-ADEQUATE, STOP; no "direction only" tier). A STOP is reported as failed; P0 is
not retrained, reselected or re-read to pass.

## 8. Power at 24 draws under the rule (PT-L3): **FAILS its bar (0.524 < 0.80). This draft cannot be declared as is.**

**Inputs (PT-L2, `reports/clean_retrain_s2b_ptl2.json`):** W14b one sample per entry, development draws 911–914,
593 captions with v2-label words in 220 videos; 1,028 W-read entries.

| v2 reading of W | Rule off | Rule on |
|---|---:|---:|
| G2 own-word recall, mean | 0.395 | 0.518 |
| per-draw means (911 / 912 / 913 / 914) | 0.375 / 0.406 / 0.423 / 0.377 | 0.504 / 0.487 / 0.551 / 0.528 |
| σ_e (within caption, across draws) / σ_g (draw-common) / σ_c (caption) | 0.157 / 0.022 / 0.190 | 0.152 / 0.027 / 0.199 |
| W1 top-5, mean over entries (4 samples each) | 0.588 | 0.793 |
| W1 pooled per-sample variance | 0.135 | 0.093 |

**Power (`reports/clean_retrain_s2b_ptl3.json`; 4,000 simulated reads, seed 0):**

| K | G2 (bar's model: interaction 0.199) | G2 (no interaction) | W1 | A · G1 · G3 · WA (stage 2) | **Joint (bar)** | Joint × W2 at ρ 0.5 / 0.3 | Cost (upper) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 0.426 | 0.539 | 1.00 | 0.968 | 0.412 | 0.397 / 0.365 | $73.6 |
| **24** | **0.535** | 0.707 | 1.00 | 0.979 | **0.524** | 0.505 / 0.464 | $93.9 |
| 32 | 0.600 | 0.818 | 1.00 | 0.985 | 0.591 | 0.569 / 0.524 | $114.3 |
| 40 | 0.657 | 0.900 | 1.00 | — | — | — | $134.6 |

**What fails, and why (diagnosis after the bar; report only).**
- G2 is the only weak factor. W1 is 1.00 in every case (its 1,028 entries × 16 samples make its SE small).
- The main cause is **W's draw-common spotting variance with one sample per entry**: σ_g ≈ 0.027 under the rule (0.022
  without). Every caption of a draw shares that draw's word samples, so a draw with weak samples lowers every caption.
  Paired, √2 × 0.027 / √24 ≈ 0.008 of SE from draws alone, against a 0.02 margin. It is estimated from only 4 draws
  (90% interval for the draw-mean SD about 0.017–0.082).
- The bar's interaction term (the larger of stage 2's 0.051 and the arm's caption SD, 0.199) is very conservative: it
  treats C's and W's caption profiles as unrelated. With stage 2's own interaction estimate (0.051), G2 at K = 24 is
  0.695 (K = 32: 0.799; 40: 0.880; 48: 0.924). None of these is the bar; they are reported so the coordinator can
  choose.
- **Stage 2's declared G2 power (0.987 at 24) was optimistic too.** With W's measured one-sample components and no
  rule, G2 is 0.647 (bar's interaction) to 0.844 (none) at K = 24. Stage 2's inputs were the OpenASL read's
  best-of-16 arms, whose draw-common SD (0.020) is lower, and were measured on own − mismatched recall, while both
  rules' G2 reads own recall only. So this is not an effect of the leg rule; the rule moves G2 at K = 24 from 0.844
  to 0.707 (no interaction) by raising σ_g slightly.
- **More draws** help G2 but slowly (σ_g shrinks as 1/√K): with stage 2's interaction, about K = 32 for G2 ≈ 0.80 and
  K = 40 ($134.6) for 0.88. **More draws do not help W2**, a word-level condition (1,028 entries × 16 samples; stage
  2's paired model gives P(W2) 0.985 at ρ 0.3 with the real 1,028 entries, against 0.886 at the 600 it assumed).

**Consequence:** by the pre-committed bar this draft is not declarable at K = 24. Redesign options are in the prep
report (section 4); none is chosen here.

## 9. Pre-tests (C0)

| PT | Bar | Result |
|---|---|---|
| PT-L1 | module exact; non-v2 inputs byte-identical; both arms wired; mutants killed; stage 2 and RC0 untouched | **PASS** (23 tests, 20/20 mutants) |
| PT-L2 | measurement | G2 recall 0.395 → 0.518, W1 top-5 0.588 → 0.793 under the rule (section 8) |
| PT-L3 | P(≥ GO-ADEQUATE \| C = W) ≥ 0.80 at K = 24 | **FAIL: 0.524** (G2 0.535; section 8) |
| PT-L4 | RC0's (and v3's) retarget byte-identical with the legs invalid | **PASS** |
| PT-L5 | L11c under the rule within one word of 0.9167 / 0.8833; controls | **PASS:** 0.9167 / 0.8833 exactly (controls: prep report) |

## 10. Compute and cost (upper end, L40S secure at $1.09/h)

| Step | L40S hours | $ |
|---|---:|---:|
| Smoke (chain at 300 steps, every read phase on 3 items) | 1.0–1.5 | 1.6 |
| Leg 1 (20k) | 2.1–2.6 | 2.8 |
| Leg 2 (21k) | about 3.2 | 3.5 |
| Word read W (both arms, 1,028 entries × 16) | 7–8 | 8.7 |
| Sentence read S at 24 draws (cache ≈ 13.6 h, reads ≈ 42.4 h, canary 2 h) | ≈ 58 | 63.2 |
| Stage 2's conservative allowances (leg 2 at its 60k planning value, rc1-c) as in `stage2_cost(1223, 24, entries=821)` | | to $93.9 |

- **Planned budget: $100** (stage 2's $93.9 upper estimate plus the smoke). Stage 2 itself spent about $4.6.
- The owner's soft bound: an overrun needs a recorded reason (erratum and sheet), not a stop. Total Runpod spend
  ≤ $6/h is hard, checked before each launch.
- Pods are deleted after their outputs are verified in R2; none idles more than 20 minutes.

## 11. Scripts (in the frozen bundle at declaration)

- `signtranslator/eval/v2_leg_rule.py`: the rule (module, recogniser wrapper, `leg_rule_v2()` context).
- `scripts/clean_prior_s2b_exposure.py`: C1/C2's exposure read under the rule, with the sidecar.
- `scripts/clean_prior_s2b_checks.py`: C1/C2 against the pinned file (requires the sidecar) and leg 1's health.
- `scripts/clean_prior_s2b_read.py`: stage 2's read (`clean_prior_s2_read.py`, not edited) with stage 2b's values,
  every phase under the rule; outputs record `leg_rule`.
- `runpod/fleet/clean_prior_s2b.sh`, `clean_prior_s2b_chain.sh`, `clean_prior_s2b_read.sh` (refuses a full run
  without `S2B_DECLARED` equal to this file's SHA-256 and a declaration line), `clean_prior_s2b_smoke.sh`.
- Tests: `tests/test_clean_s2b_leg_rule.py`; mutants `scripts/clean_s2b_mutants.py` →
  `reports/clean_retrain_s2b_mutants.json`.

At declaration: the declaration line replaces this draft status; the draw check is repeated; the ledger
(`scripts/build_declared_reads.py`) gets a "running" row.

## 12. Independent review (2027-01-02, before declaration): GO after fixes, no blockers

One reviewer, given only the code and this draft (section 8 still pending then). It ran the stage-2b tests (23 of 23
under `-W error`).

**Asked: is the leg rule a legitimate instrument correction or an after-the-fact fix? "Legitimate."**
- The four joints were not picked after the failure: RC0's renderer has held exactly these four at rest since
  2026-10-22 (`avatar_render/retarget.py:88`), and `exposure_diagnostic.py`'s docstring named valid legs before round 1.
- The rule is symmetric: it wraps whatever loads v2, so both arms and the L11c reference behind the thresholds go
  through it; the formula is stage 2's.
- The rule moves the old generator's reference too (L11c 0.80 → 0.9167; no word lost), so it is a v2 property, not
  something special to the clean generator.
- The stopped run is never reused; both legs are retrained with seed 1, and the seed reaches the trainer.
- It would be illegitimate if a v2 reading of the new C were taken before declaring, a limit moved, the joint list
  were tuned, or the rule applied to one arm only. None is present.
- Residual weakness: "v2 learnt the legs as neutral" is inferred, not measured on v2's own corpora (disclosure 6).

**Asked: could neutralising the legs hide a real generator defect anywhere a viewer would see it? "No."**
- v1's keypoint skeleton has no legs; the arms' chain is Pelvis → Chest → arm, never the legs; RC0's renderer and
  avatar v3 skip the leg drivers and are byte-identical with the legs invalid; the copy, wrist and face/blink readings
  are byte-identical; the rule never touches a state.
- v2 still reads Pelvis, Chest, arms, hands and face, so a defect there still costs C; a defect only in the leg
  columns is by definition not rendered. Under the rule T-c′'s reconstruction ceiling equals d2's (0.9333 each).

**Implementation and reach:** correct (only the leg validity changes, on a clone; every v2 site looks the loader up at
call time, in both arms; no bypass found). **Override approach and pod scripts:** sound (every overridden name is read
at call time; the trainer command differs from stage 2's only in the intended lines).

**Should-fix, all applied:**
- S1: K = 24 fixed at declaration; the soft budget never pays for extra draws (section 2).
- S2: the sidecar names the exposure payload's SHA-256 and recogniser run, and its module SHA-256 must equal the one
  the pinned thresholds were read with (`clean_prior_s2b_checks.leg_rule_ok`, with tests and mutants).
- S3: the prep report, mutants, draw check and PT-L5 control are committed.
- S4: the pod smoke exits 1 unless its verdict records the leg rule and every pin passes.
- S5 (recommended): not measured; disclosed instead (disclosure 6), and the module is not edited because the pinned
  thresholds record its SHA-256.
- Nits: section 3 now says the verdict compares against stage 2b's recomputed list (erratum B4); section 2 maps stage
  2's erratum to stage 2b; the stage-2 read's error text naming 301–324 is noted (the file is not edited).
