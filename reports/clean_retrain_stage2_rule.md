# Clean retrain stage 2: the clean prior P0 and its stop/go read (declared rule)

Declared 2027-01-02 05:25 UTC

**Status: declared** on main (merge b18ce81), at the coordinator's go (2027-01-02 04:06 UTC), after one independent review
of the pre-declaration text and before any stage-2 pod ran. The bundle is frozen at the declaring commit (section 11).
The rule was written on branch `clean-retrain-s2-rule` from main a7c8f86.

The sources it builds on:
- the plan: `docs/research/clean_retrain_stage2_plan.md`;
- round 1 of the pre-tests: `reports/clean_retrain_s2_prep.md`, bars e72a41f;
- round 2 of the pre-tests: `reports/clean_retrain_s2_rule_bars.md`, bars d2aa3fb, round-3 addendum 15ba171.

**Owner decisions, confirmed 2027-01-01 at about 22:35 UTC:**
- **D1:** adequacy, with the gap reported, is release-eligible. GO-PARITY is reported as well.
- **Evidence rule:** the comparison is against not training.
- **D2:** train at risk under CC BY-NC-SA, with gaze kept. The lawyer question is queued.
- **D3:** no Sem-Lex. **D4:** no PopSign bulk.
- **D5:** fresh OpenASL captions, at most 2 per video.
- **D6:** P1 only after GO.

## 0. Disclosures (read first)

1. **This rule was redesigned after round 1's pre-tests were seen.** In round 1, PT1 came out void, PT5's bar 2 failed and
   PT6 failed. The redesign:
   - replaces G4, the paired wrist margin, with WA, a per-arm wrist condition that is the release bar's own term;
   - fixes S at the 1,223 captions D5 allows;
   - takes W's margin and wrist levels from a measurement on the stage-2 form (PT9) instead of D20's a0;
   - corrects W2's pass-probability model to the plan's paired definition (round 3).

   No quality margin was loosened: P, A, G1, G2, G3, W1, W2 and N, the wrist span and the leak checks are unchanged.
   Two things did change:
   - **The wrist condition.** WA is stricter on the absolute level (C must sit inside the span itself, at raw and at
     3 Hz). It no longer tests the paired difference C − W.
   - **PT1's validity limit.** It is now relative to chance (item 2), and a tightening condition was added.
2. **PT1's original validity bar was an absolute drop of 0.10 under permuted labels, and it came out void at 0.0847.**
   It was replaced, knowing that number, by a check relative to chance (round 2, section 9). The comparison bar is
   unchanged, and a stricter above-chance condition was added.
3. **PT6 round 2 failed its own bar (0.737 at best).** That bar had fixed W2's factor at 0.75, a value that ignored
   the pairing by entry. The correction (round 3) was committed before it was computed.
   - **Independent reviewer, asked whether the 0.75 → 1.00 change is a genuine correction or a relaxation after round
     2 failed: "CORRECTION, BUT OPTIMISTIC."**
     - The plan's W2 is the paired per-entry difference with entries resampled jointly (plan lines 438 and 447), so
       the pairing is right. 0.75 came from an independent-arm model, not from the plan's definition.
     - But 1.00 comes from same-lineage siblings (L11c / F12 / W14b, one decoder and one set of thresholds, per-entry
       correlation about 0.9). C uses T-c′'s own thresholds and different training data.
     - The pass holds while the C/W per-entry correlation of copy share is at least 0.30 at 16 draws (0.17 at 24, 0.14
       at 32).
     - It is fragile to a mean shift: at the largest sibling gap (+0.036), P(W2) is about 0.58.
     - The round-3 bar came after round 2's failure was known, and only the failing factor was re-examined.
   - **This rule therefore reports the joint at a correlation of 0.5 and 0.30** (section 8, PT10). W2 = 1.00 is an
     upper limit.
4. **W's inputs to the power analysis are measured (PT10)** on a spent development set: W's stage-2 form with the
   read's own one-sample sampling, 4 draws. This replaces the earlier estimates (section 8a). They are not a read of S.
5. **PT9's W-clean timing used `EMPTY_DENSITY` 1.2824.** That is `timed_vocabulary`'s module constant, used only when
   a caption's official selection is empty. This rule sets 1.1818 (PT4's clean re-derivation) for both arms. The
   difference touches only captions with an empty official selection: 4 of the 600 development captions had an empty
   clean R+P+L, and PT4 counts 408 of 18,289 How2Sign train captions. It is not re-measured.
6. **The instruments favour different arms.** Instrument v1's parent is YouTube-trained, which probably favours W.
   Recogniser v2 shares ASLLVD signers with P0's data, which favours C on W1 and G2. Both were disclosed in the plan;
   neither is a reason to move a margin.

## 1. Question

With vocabulary, word choice, timing and composition held fixed, does replacing RC0's generator (d2 + W14b) with the
clean one (T-c′ + P0):
- **(adequate)** still carry meaning above blank, without copying, with both wrists inside the real-signer span and the
  face held?
- **(parity)** lose no more than 0.024 nats?

## 2. Arms

| Arm | Generator | Decoder gains |
|---|---|---|
| **C** | P0's last checkpoint (the declared schedule, section 6) over T-c′ (`1e0b9e6b…`, embedded) | T-c′'s refit: body 1.1431, left hand 1.1536, right hand 1.127 (`configs/clean_s2/refits_v1.json`; PT3) |
| **W** | W14b step 30000 (`0a689471…`) over d2 (`021ee00a…`) | d2's `1437b965…` |

**Shared by both arms:**
- **Vocabulary:** r-clean, 2,100 entries (SHA-256 `770286ea…`).
- **Word selection:** R+P+L with no gate-admitted words (gate v1's 17 are Sem-Lex only). Lever L is re-pointed over
  r-clean; the modality mapping is on; the fix targets are gate v1 ∪ v2's union.
- **Timing:** T* (cap 1.75, floor 0.365) under the clean bundle:
  - stage-2 model `31d7e8fb…` (refit with no ASL Citizen map and no ASL-LEX);
  - core fractions from the clean mix;
  - `EMPTY_DENSITY` 1.1818.
- **Composition and post-processing:** FL0.1, finger filter at 5 Hz order 4, meaning guard on.
- **Generation settings:** guidance 1.5; temperatures body and hands 1.1, face 1.0. These were tuned on W14b, a
  disclosed handicap for C.
- **Word choice:** one sample per entry per draw. v3d is not clean and would favour W.
- **Draw seeds:** `round20_lib.draw_seed`. **K = 24 draws** (coordinator, 2027-01-02 04:06 UTC: accuracy over cost;
  0.967 against 0.902 at 16 draws). S uses draws 301–324; the W read's sample j uses draw 325 + j (325–340).
  - Both ranges are unused. This was checked on 2027-01-02 over 1,107,854 R2 keys under `round20/`, `derived/` and
    `training-runs/` (the highest draw found is 232), and by a repository grep: `reports/clean_retrain_s2_draw_check.json`. Draws 333–340
    are above 232 and appear in no script either.
  - The check is repeated at declaration.

## 3. Data

- **Training mix `clean-prior-core-v1`:** stored in R2 at `acquisition/2026-10-17-v1/derived/clean-retrain-s2/clean-prior-core-v1/manifest.json`.
  - Manifest SHA-256 `6548426986dfaf644a6d9c2fb138230a9cb03e9757526af77aaa62d90b294584`; provenance `ebe8abe9…`.
  - 30,047 train records: How2Sign c02 17,945, ASLLVD 5,155, RIT 5,295, ASLLRP plans 1,652.
  - No val partition. Zero leak failures (PT7).
- **The trainer's release guard:** `--release-clean --require-listed-tokenizer`. T-c′ must be added to
  `RELEASE_CLEAN_TOKENIZERS` at declaration (section 11).
- **S:** the 1,223 OpenASL captions that the unread pool supplies at ≤ 2 per video, from 633 videos.
  - Drawn in SHA-256(`clean-prior-s2|` + clip id) order, after excluding every earlier read's texts, clips and videos,
    the L-confirm set and any clean-mix text.
  - The list's SHA-256 is `8eb2635c…`. It is kept off the repository and reproduced by `scripts/clean_s2_pt5.py`.
  - Text only: no real signing is read.
  - **S uses every unread OpenASL video** (all 633). No fresh OpenASL set remains for stage 3 or gate R. Those need
    new evaluation material under their own rules.
- **The W read's entries:** the r-clean entries that have a recogniser-v2 label, with each entry's own ASLLVD and RIT
  train clips as copy references. The count is pinned at declaration; the plan expects about 600.

## 4. Primary and conditions (limits fixed now; none changes after data)

All paired conditions compare C − W per draw and caption.
- **Bounds.** Every bound is one-sided at 97.5%, the end of a two-sided 95% interval. The power simulation uses the
  same level (1.96, and t at 0.975).
  - Two-way: the 2.5th or 97.5th percentile of a percentile bootstrap that resamples draws and videos with replacement
    (10,000 resamples, seed 0).
  - t: mean ± t(0.975, K − 1) × SD of the K draw means / √K.
  - "Both lower bounds" means both of these.
  - WA's interval is the two-way 2.5th to 97.5th percentiles.
- **Word conditions** (W1, W2) use the **per-entry paired difference** C_e − W_e on the same entries and references.
  Entries are resampled jointly, with both arms together (10,000 resamples, seed 0).
  - W1's bound is the 2.5th percentile.
  - W2's "upper bound" is the **97.5th percentile**.
  - N's ratio intervals are the 2.5th and 97.5th percentiles of the entry bootstrap.
- **Missing and empty readings.**
  - A caption whose shared R+P+L selection is empty (its form is the blank in both arms) is left out of every
    sentence condition. This is decided from the text before any draw: PT5 counts 18 of S's 1,223 for the clean
    R+P+L.
  - A reading missing in one caption-draw (for example a cache word missing after a shard rerun) is
    left out of that caption-draw for both arms, never counted as 0.
  - **The read is void** if more than 1% of the non-empty caption-draws are missing in either arm, or more than 5% in
    any single draw.

| | Measure | Passes if | Tier |
|---|---|---|---|
| **P** | v1 likelihood margin over blank at predicted timing, C − W | both lower bounds > −0.024 nats | parity |
| **A** | C's own margin over blank | both lower bounds > 0 | both |
| **G1** | BLEU, C − W | two-way lower bound ≥ −0.50 | both |
| **G2** | recogniser-v2 spotting, C − W | two-way lower bound > −0.02 | both |
| **G3 own** | C's sentence-specific margin (own − deranged) | both lower bounds > 0 | both |
| **G3 paired** | C − W sentence-specific margin | both lower bounds > −0.024 | parity (report-only under ADEQUATE) |
| **WA** | C's raw and 3 Hz wrist speed, pooled, left and right; level = mean over draws of the mean over captions | each of the six two-way 95% intervals inside W5's span (raw: pooled 0.85933–1.54568, left 0.90985–1.61506, right 0.79564–1.60822; 3 Hz: 0.72822–1.36361, 0.77157–1.39871, 0.67013–1.28867). W's levels reported | both |
| **W1** | per-entry mean of v2 top-5 over 16 samples, C − W | lower bound > −0.05 | both |
| **W2** | copy share on pre-gain decoded states, C − W (`signtranslator/eval/copy_share.py`: hands and arms, DTW, per-corpus 5th-percentile thresholds from each arm's own round trips; one-clip entries against the pooled threshold) | upper 95% bound ≤ +0.05 | both |
| **N** | face velocity RMS ratio and blink-event rate ratio, C over W (`signtranslator/eval/nonmanual_activity.py`; blink = up-crossings of 0.5 by the two-eye mean) | each 95% interval inside [1/1.4, 1.4] (PT8) | both |

**Report-only:**
- W's own margin over blank and its wrist levels;
- C − W on every measure with both intervals;
- PMI and selector-E choices on the W read's samples;
- C's and W's activity against the real train performers.

## 5. Void (each computable)

- A pod's canary fails. W's generator must regenerate the first stored W14b sample of `stacked-read/caches/draw217`
  within a relative L2 of 1e-3 on body and hands (PT10's control: 5 of 5 at about 2e-4 on a Mac CPU).
  - This replaces the plan's "reproduce one stored a0 D20 read exactly". Exact equality fails across devices by 5e-6 to
    5e-5 relative (round 20 amendment 2).
- Missing readings exceed section 4's thresholds: 1% of non-empty caption-draws in either arm, or 5% in any draw.
- A pin fails. The pins are:
  - P0's `run.json` release block (release-clean, tokenizer T-c′, manifest `65484269…`);
  - T-c′'s SHA-256, the gains, the stage-2 model, r-clean, S's SHA-256 and the code digest.
- For some caption, the arms' blank frames or predicted frame counts differ.
- Fewer than the declared K draws finish.

## 6. The schedule (fixed before training; plan 3.2; PT2)

**Leg 1, the L11c leg:**
- `runpod/fleet/clean_prior_s2.sh` with `LEG=l11c`, from scratch;
- learning rate 3e-4, warm-up 1,000, ASLLVD and RIT at weight 60;
- `--steps 20000 --schedule-steps 60000`.

**Leg 2, the F12 leg (epoch-matched):**
- `LEG=f12` from leg 1's step 20000 (`INIT_SHA` is that checkpoint's);
- ASLLVD and RIT at weight 3, **21,000 steps**.

PT2's slope was stable only without L11c (+0.045), so the rule keeps the epoch-matched default. **C is the last
checkpoint, step 21000.** Nothing is selected on a judge.

## 7. Checkpoints and outcomes

| # | When | Check | Stop means |
|---|---|---|---|
| C0 | before any pod | pre-tests pass (section 9); rule reviewed and declared; a smoke passes end to end on the declaring bundle | no pod |
| C1 | leg 1's step-10k checkpoint, read after leg 1 finishes (the chain script; a stop still prevents leg 2) | free-run hit rate on the pinned word list (see below) ≥ 0.20 and ≥ 0.8 × L11c's step-10k value | stop the chain |
| C2 | leg 1, step 20k | free-run ≥ 0.8 × L11c's step-20k value; no non-finite loss; no run of ≥ 50 consecutive steps with gradient norm > 8 × the running median | stop before leg 2 |
| C3 | after leg 2 | the read (sections 4 and 5) | the outcomes below |

C1 and C2 use a fixed list, **pinned** in `reports/clean_retrain_s2_c1c2_words.json` (SHA-256 `92ca49ce…`).
- All 60 of round 11's frequent words are r-clean entries, so the clean subset is all 60.
- They are read with `exposure_diagnostic.py --word-list` and recogniser v2.
- L11c's stored free-run top-5 rates on this list (round 11's exposure reads, SHA-pinned in the file) are 0.80 at step
  10k and 0.7833 at step 20k.
- **Thresholds:** C1 ≥ max(0.20, 0.8 × 0.80) = **0.64**; C2 ≥ 0.8 × 0.7833 = **0.6267**.

**Outcomes** (pre-declared; none is decided after data):
- **GO-PARITY:** P, A, G1, G2, G3 (own and paired), WA, W1, W2 and N all pass.
- **GO-ADEQUATE:** A, G1, G2, G3 own, WA, W1, W2 and N pass, but P or G3 paired fails. By D1 (confirmed), GO-ADEQUATE
  opens stage 3. The gap C − W is reported with both intervals.
- **STOP:** A or any guard of the tier fails. P0 is not retrained, reselected or re-read to pass.
- **There is no "direction only" tier.**

## 8. Power simulation: PT10, W14b's one-sample margin measured (`reports/clean_retrain_s2_pt10.json`; bar 6cf97c6)

**What PT10 measured.** Instead of choosing between the additive and proportional estimates, PT10 read W14b's stage-2 W
form with exactly the read's sampling: one sample per entry per draw.
- **Material:** PT9's spent development set, 596 non-empty captions in 220 videos, draws 911–914.
- **Words:** 623 entries per draw, generated with d2's accepted gains.
- **Control:** 5 of 5 stored W14b samples regenerated within a relative L2 of about 2e-4.

**W14b's measured one-sample margin over blank is +0.0658**, two-way 95% interval [0.0282, 0.1010]. It falls between
the two estimates (additive +0.0905, proportional about +0.036) and replaces both. The other measured levels:

| Measure | Level | Interval |
|---|---|---|
| Specific margin | +0.479 | [0.416, 0.547] |
| Wrist, raw (pooled / left / right) | 1.345 / 1.332 / 1.357 | [1.30, 1.39] / [1.28, 1.38] / [1.31, 1.40] |
| Wrist, 3 Hz | 1.078 / 1.095 / 1.060 | all inside the span |

**Simulation setup:**
- 1,223 captions, simulated as 611 videos × 2; 4,000 reads, seed 0.
- The OpenASL L-confirm read's spreads, video-clustered; a8 − a0's interaction.
- W2 = 1.00 (round 3, paired), N = 1.00 (PT8).

**Results by number of draws:**

| Draws K | P(≥ GO-ADEQUATE \| C = W) | A | G1 | G2 | G3 own | WA | W1 | P(parity) | Cost (upper) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **16** | **0.902** | 1.00 | 0.968 | 0.932 | 1.00 | 1.00 | 1.00 | 0.982 | $73.56 |
| 24 | 0.967 | 1.00 | 0.980 | 0.987 | 1.00 | 1.00 | 1.00 | 0.997 | $93.91 |
| 32 | 0.982 | 1.00 | 0.986 | 0.997 | 1.00 | 1.00 | 1.00 | 1.00 | $114.27 |

**PT10's decision: PROCEED at K = 16** (0.902 ≥ 0.80). **The coordinator then chose K = 24 (0.967), and this rule declares 24 draws.**

**P(A passes | C = W − 0.025)**, reported beside the decision: with C's own margin at the plan's forecast median, 0.0658 −
0.025 = 0.0408, A passes with probability **0.923** at 16 draws (0.928 at 24, 0.929 at 32).

**W2 sensitivity** (the reviewer's answer, section 0 item 3):

| C/W per-entry correlation of copy share | P(W2) | Joint at 16 / 24 / 32 draws |
|---|---:|---|
| 0.5 | 0.963 | 0.869 / 0.931 / 0.946 |
| 0.30 (break-even) | 0.886 | **0.800** / 0.857 / 0.870 |

At a true C − W copy-share shift equal to the largest sibling gap (+0.036), P(W2) is about 0.58, and the joint falls
below 0.80 at every K. **So W2 is the factor to watch.**

**At the declared 24 draws** (PT10's measured means; `scripts/clean_s2_rule_power.py --pt10 … --draws 24` →
`reports/clean_retrain_s2_rule_power_k24.json`):

| True C − W | 0 | −0.005 | −0.010 | −0.015 | −0.020 | −0.024 (false GO) |
|---|---|---|---|---|---|---|
| P(parity passes) | 0.997 | 0.958 | 0.775 | 0.398 | 0.098 | 0.022 |

| C's true own margin | 0 (false pass) | 0.02 | 0.03 | 0.04 | 0.05 | 0.0658 (= W) |
|---|---|---|---|---|---|---|
| P(A passes) | 0.026 | 0.383 | 0.698 | 0.913 | 0.989 | 1.00 |

- WA by C's raw pooled level: 1.00 up to 1.45; 0.80 at 1.50; 0.15 at 1.53; 0.024 at the span's top (1.545).
- G3 own by the true specific margin: 0.026 at 0; 0.79 at 0.10.
- At 24 draws: P(at least GO-ADEQUATE | C = W) = **0.967**; P(A | C = W − 0.025) = 0.928; W2 sensitivity: joint 0.931
  at a correlation of 0.5, 0.857 at 0.30.

**Reading.**
- Under C = W the rule reaches at least GO-ADEQUATE with probability 0.967 at the declared 24 draws (0.90 at 16).
- At the plan's forecast median (C 0.025 nats below W) condition A still passes about 92% of the time. Parity P passes
  rarely there: the true difference −0.025 lies beyond the −0.024 margin.
- The weakest factors are G2 (0.93) and, under a low C/W correlation or a shift in copying, W2.
- Under the owner's D1, GO-ADEQUATE is the realistic aim.

## 8a. W's inputs: the estimates and the measurement

- **PT9** measured +0.1385 [0.0967, 0.1745] with best-of-16 words.
- **The estimates:** +0.0905 (additive, the round-2 bars' form) and about +0.036 (proportional, D20's ratio of 0.26).
  The first gave a joint of 0.90; the second would have given about 0.75.
- **PT10 measured one sample directly: +0.0658.** This supersedes both estimates. The joint is 0.902.
- **W's wrist:**
  - one-sample W-clean, raw: 1.345 / 1.332 / 1.357;
  - best-of-16 W-clean, raw: 1.341 / 1.347 / 1.335;
  - RC0 v6's control: 1.522 / 1.526 / 1.518.

  So WA has about 0.2 of headroom on pooled raw.
- **Caveats:**
  - The material is a spent development set of the same register as S, not S itself.
  - 4 draws were read, against the read's 16.
  - The spreads used in the simulation are still the L-confirm read's best-of-16 ones. PT10's own draw SD of the margin,
    0.0151, is close to the 0.0127 used.

## 9. Pre-test status (C0)

| PT | Round | Result |
|---|---|---|
| PT1 | 2 | PASS: valid (d2 at 103.8 × chance, binomial p ≈ 0); T-c′ − d2 = −0.0038 (≥ −0.05); T-c′'s above-chance accuracy is 0.957 of d2's (≥ 0.5). Round 1's numbers were reproduced exactly |
| PT2 | 1 | epoch-matched (measurement) |
| PT3 | 1 | PASS 1.0013 |
| PT4 | 1 | PASS; both controls reproduced |
| PT5 | 2 | PASS: S is the 1,223 captions (`8eb2635c…`); cost at K = 16 is $73.56 (upper) |
| PT6 | 3 | PASS: 0.9025 at K = 16 (round 2 failed at 0.737 with W2 fixed at 0.75; section 0 item 3). Superseded for W's margin by PT10's measurement |
| PT7 | 2 | PASS: the mix is in R2, `65484269…`, read back |
| PT8 | 1 | PASS: L = 1.4, power 1.00 (computed with PT2's per-eye blink values; the rule uses the two-eye mean, section 0) |
| PT9 | 2 | control reproduced (1.5217 / 1.5256 / 1.5177 against 1.522 / 1.526 / 1.518 within 0.002) |
| PT10 | bar 6cf97c6 | **PROCEED at K = 16:** W14b's measured one-sample margin +0.0658 [0.0282, 0.1010]; P(≥ GO-ADEQUATE \| C = W) = 0.902; P(A \| C = W − 0.025) = 0.923; control 5 of 5 |

## 10. Compute and cost (upper end, L40S secure at $1.09/h)

From `clean_s2_pt6.stage2_cost(1223, 16, entries = 821)` (PT5's measured cache entries):

| Step | L40S hours |
|---|---:|
| Smoke | 1.0–1.5 |
| Leg 1 | 2.1–2.6 |
| Leg 2 (21k) | about 3.2 |
| rc1-c (on a second pod, with a CPU pod for the T-c′ copies) | 3–5 |
| Word read W | 7–8 |
| Sentence read S at 24 draws: cache 821 × 48 ÷ 2,892 ≈ 13.6 h; reads 2 × 1,223 × 24 × 2.6 s ≈ 42.4 h; canary 2 h | ≈ 58 |

- **Total about $93.9 at 24 draws** (upper end, `clean_s2_pt6.stage2_cost(1223, 24, entries=821)`). It is conservative:
  it counts leg 2 at the 60k planning value (9.2 h), and rc1-c.
- **rc1-c is not run under this rule.** It is not read by any condition here and is trained for stage 3's gate S.
- Before every launch, total `currentSpendPerHr` must stay ≤ $6/h; the total stays within the $130 bound.
- **Declared bound: $130**, leaving room for one infrastructure rerun of a leg and one read shard.
- At most 4 L40S at once, under the $6/h total cap. Check `currentSpendPerHr` before each launch.
- Delete every pod after its log is verified in R2.

## 11. Declaration, scripts and what runs

Done on this branch (2027-01-02):
1. **The read is built.** `scripts/clean_prior_s2_read.py` has the phases entries, references, words, sentences and
   verdict, and computes every section-4 condition and section-5 void check.
   - `decide` is tested in `tests/test_clean_prior_s2_read.py` at every limit.
   - Mutants: 19 of 19 killed (`scripts/clean_prior_s2_mutants.py` → `reports/clean_prior_s2_read_mutants.json`).
   - Pod script: `runpod/fleet/clean_prior_s2_read.sh`. A full run is refused unless `S2_DECLARED` equals the rule
     file's SHA-256 and the file carries a declaration line.
   - A local smoke (CPU, a stand-in C) is reported in `reports/clean_retrain_s2_rule_prep.md`. A smoke on the
     declaring bundle is still needed (C0).
2. **The C1 and C2 word list is pinned** (section 7).
3. **T-c′ is listed in `RELEASE_CLEAN_TOKENIZERS`**, by key, with its SHA-256 in `RELEASE_CLEAN_TOKENIZER_SHA256`.
4. **The draw ranges are checked** (section 2).

At declaration:
- **Scripts that run under this rule** (in the frozen bundle):
  - `runpod/fleet/clean_prior_s2_chain.sh`: leg 1, then C1, C2 and health (`scripts/clean_prior_s2_checks.py`), then
    leg 2. It refuses to run without `S2_DECLARED`.
  - `runpod/fleet/clean_prior_s2_smoke.sh`: the pod smoke (C0).
  - `runpod/fleet/clean_prior_s2_read.sh`: the read.
- **C1 and C2 are read with T-c′'s refitted gains** (`scripts/clean_prior_s2_exposure.py --gains`, a wrapper; `exposure_diagnostic.py` is unchanged), as C composes. L11c's
  reference rates were read with d2's gains.
- **Money:** total Runpod spend ≤ $6/h (checked before each launch) and the $130 bound. There is no balance gate:
  the owner confirmed that billing is settled and auto top-up is on.
- **Recorded in `scripts/build_declared_reads.py`:** while running, as outcome "running"; at the verdict, from the
  verdict.
