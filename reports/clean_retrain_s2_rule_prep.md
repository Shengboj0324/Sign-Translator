# Clean retrain stage 2: rule redesign, pre-test rounds 2–3, and the draft rule

Branch `clean-retrain-s2-rule` (from main a7c8f86). Mac only: $0, no pod, nothing trained, nothing declared. All times
are UTC, 2027-01-02.

The draft rule is `reports/clean_retrain_stage2_rule.md`. The bars are `reports/clean_retrain_s2_rule_bars.md`:
round 2 committed as d2aa3fb (02:17), round 3 added as 15ba171 (02:33). Each was committed before the results it
governs.

## What changed (and why)

- **Wrist: G4 → WA.**
  - The paired δ guard is replaced by a per-arm condition: C's raw and 3 Hz wrist speed must lie inside W5's
    real-signer span on pooled, left and right. This is the release bar's own term.
  - **Why:** round 1's PT6 showed that two independently sampled priors share no draw noise. So G4 passed under
    C = W with probability only 0.24–0.49 at any size.
- **The set S.** It is the 1,223 OpenASL captions that the unread pool supplies at ≤ 2 per video (D5), from 633
  videos (`8eb2635c…`).
  - DM70 dev and test are spent by the wrist-freeze read.
  - FLEURS devtest is held for gate R.
  - S uses every unread OpenASL video.
- **PT1 validity is now relative to chance.** The rule discloses that the original bar (an absolute drop of 0.10) was
  void at 0.0847. A tightening above-chance condition was added.
- **W's inputs come from PT9,** a measurement on a spent development set, instead of D20's a0.
- **Guard N has one implementation:** `nonmanual_activity`, with the two-eye-mean blink definition. The per-eye
  variant in `copy_share` is deleted, and a test checks this.
- **The clean prior mix is in R2:** `clean-prior-core-v1`, manifest `6548426986df…`, read back identically; provenance
  `ebe8abe9…`.

## Results

| PT | Result |
|---|---|
| PT1 (round 2) | **PASS.** Valid: d2 is 103.8 × chance, binomial p ≈ 0. T-c′ − d2 = −0.0038; T-c′'s above-chance share is 0.957. Round 1's numbers reproduced exactly |
| PT5 (round 2) | **PASS.** S = the 1,223 captions (`8eb2635c…`); 821 cache entries; cost $73.56 at K = 16 (upper end) |
| PT6 (round 2) | **FAIL.** 0.677 / 0.725 / 0.737 at K = 16 / 24 / 32, with W2 fixed at 0.75 |
| PT6 (round 3) | **PASS: 0.9025 at 1,223 × 16.** W2's factor is computed as the plan defines W2 (paired by entry): 1.00 |
| PT7 (round 2) | **PASS.** The mix is in R2 with the expected SHA-256 |
| PT9 | **Control reproduced:** 1.5217 / 1.5256 / 1.5177 against 1.522 / 1.526 / 1.518. **W-clean:** raw wrist 1.341 / 1.347 / 1.335 (inside the span by about 0.2); 3 Hz 1.070 / 1.099 / 1.041; v1 margin +0.1385 [0.0967, 0.1745] with best-of-16 words; one-sample estimate +0.0905 |

## The largest open risk

PT6's pass depends on how the best-of-16 gain is removed from W's margin:
- **Subtractive** (declared in the bars): W's one-sample margin is +0.0905, and the joint is 0.90.
- **Proportional** (as D20's ratio of 0.26 would suggest): W's margin is about +0.036, and the joint is about 0.75.

If the clean prior sits at the plan's forecast median (0.025 nats below W), P(A) is about 0.99 under the subtractive
form and about 0.14 under the proportional form. This must go to the owner with the pre-test numbers (plan 5.4).

## Review

One independent reviewer checked the code and the rule.
- **First pass:** FIX BLOCKERS. All three were text fixes:
  - **B1:** disclose the margin sensitivity;
  - **B2:** pin the bound levels and W2's pairing;
  - **B3:** define empty and missing readings, and when they void the read.
- The fixes are in 7c954c4. **Re-review: VERDICT: READY FOR THE COORDINATOR (draft).** B1–B3 are resolved with no contradiction. Three optional wording nits were applied after that.
- The reviewer found the bars-before-results order clean, every PASS/FAIL supported by the JSONs, no code errors, the
  power false-pass rates nominal (0.021–0.030 at the margins), and that WA loosens nothing relative to G4 or the
  release bar.

## Before the coordinator declares (rule section 11)

1. **The read itself, `scripts/clean_prior_s2_read.py`** (every condition, `decide`, mutants, pod script, smoke), is
   **not built**.
2. The C1 and C2 word list is not pinned.
3. T-c′ is not yet in `RELEASE_CLEAN_TOKENIZERS`. The pod script requires it, except in a smoke.
4. The draw ranges must be checked against R2.
5. The declaration line, the rule's SHA-256, and a frozen bundle.

The training legs (`runpod/fleet/clean_prior_s2.sh`) can run once items 2, 3 and 5 are done. The reads cannot run
until item 1 is done.
