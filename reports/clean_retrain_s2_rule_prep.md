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

## Round 4 (coordinator, 2027-01-02): W14b's one-sample margin measured, and the pieces missing before declaration

**PT10.** The bar was committed as 6cf97c6 at 02:59 UTC, before computing
(`reports/clean_retrain_s2_pt10_bars.md`).
- **Method:**
  - W14b read with the stage-2 read's own sampling: one sample per entry per draw, d2's accepted gains;
  - the W-clean form, with `EMPTY_DENSITY` 1.1818;
  - PT9's spent development set: 596 non-empty captions, 220 videos;
  - draws 911–914, 623 entries per draw, Mac CPU, about 51 min per two draws.
- **Control:** 5 of 5 stored W14b samples were regenerated at a relative L2 of about 2e-4 (limit 1e-3).
- **Measured one-sample margin over blank: +0.0658**, two-way 95% interval [0.0282, 0.1010]. It falls between the
  additive (+0.0905) and proportional (about +0.036) estimates, and replaces both.
  - Specific margin: +0.479.
  - Raw wrist: 1.345 / 1.332 / 1.357. 3 Hz: 1.078 / 1.095 / 1.060. All inside the span.
- **P(at least GO-ADEQUATE | C = W): 0.902 at 16 draws, so PROCEED at K = 16** ($73.56 upper end). At 24 draws it is
  0.967, at 32 draws 0.982.
- **P(A | C = W − 0.025) = 0.923** at 16 draws.
- **W2 sensitivity:** the joint is 0.869 at a C/W per-entry correlation of 0.5, and 0.800 at 0.30 (exactly the bar).

**The reviewer's answer on round 3's W2 change:** "CORRECTION, BUT OPTIMISTIC." The pairing is the plan's definition.
But 1.00 comes from same-lineage siblings (per-entry correlation about 0.9). The pass holds while the correlation is
≥ 0.30 at 16 draws, and it is fragile to a shift in copying (P(W2) is about 0.58 at +0.036). The answer is recorded
in rule section 0, item 3, and section 8.

**Built:**
- **`scripts/clean_prior_s2_read.py`:** the phases entries, references, words, sentences and verdict; `decide` with
  every condition and void check.
  - Its tests: `tests/test_clean_prior_s2_read.py`.
  - Mutants: 19 of 19 killed.
  - Pod script: `runpod/fleet/clean_prior_s2_read.sh`, which refuses a full run without a declared rule SHA-256.
- **Local smoke:** CPU, 3 items, stamp 20270102T0357, C stood in by F12, draw 999, R2 prefix
  `round20/clean-prior-s2/smoke/…`. Every phase ran end to end: canary passed (2.0e-4), pins true, verdict computed.
  It decides nothing: one draw, 3 captions.
- **The C1 and C2 word list is pinned:** `reports/clean_retrain_s2_c1c2_words.json`, all 60 words clean. Thresholds:
  0.64 at step 10k, 0.6267 at step 20k.
- **T-c′ is listed in `RELEASE_CLEAN_TOKENIZERS`,** by key, with its SHA-256 map.
- **Draws 301–332 (and 900–914) are unused** in R2 (1.1M keys scanned; highest draw 232) and in the repository.

**Still before declaration:**
- the declaration line and rule SHA-256;
- a bundle frozen at the declaring commit;
- a smoke on that bundle on a pod;
- the independent review of the declared text.
