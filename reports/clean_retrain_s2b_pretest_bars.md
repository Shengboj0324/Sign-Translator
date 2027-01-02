# Clean retrain stage 2b: pre-test bars PT-L1 to PT-L5 (written before any of them is computed)

Written 2027-01-02 09:00 UTC on branch `clean-retrain-s2b` (from main 5a96367), before any stage-2b code exists and
before any stage-2b number is computed. Source: `docs/research/clean_retrain_stage1c_plan.md` section 4 and the
coordinator's decisions of 2027-01-02 (leg rule adopted, no tokenizer retrain; fresh leg 1 with a new seed; RC0 not
changed, audit table of earlier v2 reads is report only; more clean word data after stage 2b).

Mac only, $0. No pod, no training, no declaration. Every pre-test except PT-L2 is a hard stop: a failed bar stops
stage 2b's declaration until the cause is understood, and the failure is reported as a failure.

**The leg rule (what is tested).** `signtranslator/eval/v2_leg_rule.py`, rule id `v2-leg-rule-v1`: wherever recogniser
v2 (`sign-recognizer-v2`) reads a state, the body channel's four leg elements `LeftThigh`, `LeftShin`, `RightThigh`,
`RightShin` are marked invalid in v2's input batch (a copy), so v2's `diffusion_targets` reads them at the neutral value.
No other element, channel, frame or tensor changes, and the state itself (what every other instrument and the renderer
read) is never modified. It is applied through a context manager that wraps `validate_sign_recognizer.load_model` for
the run `sign-recognizer-v2` only; the stage-2b exposure wrapper, the stage-2b read's word phase (W1) and sentence
phase (G2 spotting) run inside it, for both arms.

## PT-L1: the module, its wiring and its invariance (code; hard stop)

Passes iff all of the following hold, under `pytest -W error`:
1. **The rule is exactly the rule.** On a batch of generator-layout states with every element valid and arbitrary leg
   values, v2's input (`diffusion_targets`) with the rule differs from the input without it **only** in the unit columns
   of the four leg elements, and those columns equal the neutral value (`diffusion_targets` of an all-invalid batch);
   `frame_valid`, every other channel's tensors and the input states are unchanged (byte-identical before and after).
   The list is exactly the four names above, equal to the renderer's `LEG_JOINTS`; a batch whose body channel lacks
   any of them is refused.
2. **Invariance of every non-v2 reading** (the plan's byte-identical test): on the same states, with the leg elements
   set invalid in the state itself (the strongest form; the stage-2b code never does this), these are byte-identical
   to the unruled state's: back-translator v1's input features (`keypoints2d.from_state` → `normalise` → `features`,
   the `keypoints` path of `score_back_translation`), the copy features W2 reads (`copy_share.copy_features`), the
   wrist span readings WA reads (`round15_compose_eval.span_readings`), and the face/blink activity N reads
   (`nonmanual_activity.state_activity`).
3. **Both arms are wired.** Inside the stage-2b read's `words` phase for arm C and for arm W, inside its `sentences`
   phase (one recogniser for both arms) and inside the stage-2b exposure wrapper, `load_model("sign-recognizer-v2")`
   returns the leg-rule recogniser; outside them, and for any other recogniser run, the original loader's model.
   The stage-2b read's constants (prefix, rule file, C's run names, draws, code files) are the stage-2b values and every
   overridden name exists in the stage-2 read module.
4. **Mutation:** each of these mutants fails at least one test: a wrong or missing leg element; the rule applied to a
   non-body channel; the rule mutating the caller's batch in place; the wrapper not applied in one phase or one arm;
   the wrapper applied to a non-v2 recogniser; `frame_valid` changed.
5. RC0 pins (`configs/rc0`, candidate v4 177 files, v5 185, v6 8) and the avatar digest 5ea19db3 are untouched; the
   stage-2 read and its pod scripts are byte-identical to main 5a96367.

## PT-L2: W's v2 readings with and without the rule (measurement; no bar)

W14b (`0a689471…`, d2's accepted gains, guidance 1.5, temperatures body/hands 1.1, face 1.0), one sample per entry
per draw, draws 911, 912, 913, 914 (PT10's spent development draws; W only), seed `draw_seed(entry, draw)`, r-clean
seconds, the stage-2 read's own `word_sample`:
- **G2 input:** PT10's development set (`devset.subset(n=600)`, 596 non-empty captions under the clean bundle), PT9's
  W-clean composition (R+P+L over r-clean, T* with `EMPTY_DENSITY` 1.1818, FL0.1, finger filter), v2 own-word spotting
  recall (`sentence_word_spotting`, the read's windows, hop and top-k), rule off and rule on. Reported: per-arm
  components (`clean_s2_pt6.components`: mean, sigma_e, sigma_g, sigma_c, video ICC).
- **W1 input:** the stage-2 read's W entries (the 1,028 r-clean entries with a v2 label), the same four draws, v2 top-5
  of each sample, rule off and rule on. Reported: mean top-5, the pooled per-sample binomial variance (unbiased,
  `p(1 - p) n / (n - 1)` per entry, averaged) and the per-entry SD.

## PT-L3: power at 24 draws under the rule (hard stop)

**Bar:** P(at least GO-ADEQUATE | C = W) >= 0.80 at K = 24 draws.

Computed as stage 2's product of independent factors (`clean_s2_pt6.joint2`), with:
- A, G1, G3 own, WA: stage 2's PT10 values at K = 24 (their instruments do not read the legs; PT-L1 item 2), i.e.
  A 0.9998, G1 0.9795, G3 own 1.0, WA 1.0; W2 = 1.0 and N = 1.0 as stage 2.
- **G2** re-simulated (`simulate_reads`, 1,222 simulated captions, 4,000 reads, seed 0, two-way lower bound > -0.02)
  with PT-L2's **rule-on** arm components through `clean_s2_pt6.paired`, the interaction SD taken as the larger of
  stage 2's G2 interaction SD (0.05103) and PT-L2's rule-on arm sigma_c (conservative), and stage 2's G2 video ICC
  (0.02775); both stage-2 values from `reports/clean_retrain_s2_pt6_round2.json` `inputs.G2`.
- **W1** by the normal form of the read's entry bootstrap: per-entry SD of C_e - W_e = sqrt(2 v / 16 + s^2) with v
  PT-L2's rule-on pooled per-sample variance and s = 0.1565 (PT6 round 3's largest sibling-pair per-entry SD, a
  conservative interaction), over the 1,028 W entries; P = Phi(0.05 / SE - 1.96).
- Also reported (not the bar): K = 16 and 32, and G2/W1 with no interaction (pure C = W).

## PT-L4: the avatar never sees the rule (code; hard stop)

Passes iff, for RC0's renderer (`signtranslator.avatar_render.retarget.retarget_state`, the pinned MakeHuman rig,
`drive_legs=False`, as RC0 renders) and, where its package is present, avatar v3 (`signtranslator.avatar_v3.retarget`),
the local rotations and target globals (and v3's shape weights) are byte-identical for a generator-layout state and the
same state with the four leg elements set invalid. If the v3 package is absent the v3 half is skipped and reported so.

## PT-L5: the C1/C2 reference under the rule (hard stop)

Through the stage-2b exposure wrapper (the exact C1/C2 instrument: `exposure_diagnostic.py` unchanged, d2's accepted
gains for L11c, the pinned 60 words, seeds as stage 2, CPU), on L11c step 10000 and step 20000
(`tokens-rvq-d0b-prior-r11-l11c`):
1. **Bar:** the free-run top-5 under the rule is within 1/60 (one word) of addendum 4's 0.9167 (10k) and 0.8833 (20k).
2. **Bar (control):** in the same free runs, read directly (the module applied to the generated states): rule off equals
   stage 2's stored L11c reads (0.80 and 0.7833) exactly; addendum 4's re-encode round trip **without** the reset reads
   within 1/60 of rule off; the module's rule-on read equals the wrapper's exactly.
3. **Thresholds (fixed formula, stage 2's):** C1 = max(0.20, 0.8 x the wrapper's L11c 10k read), C2 = max(0.20, 0.8 x
   the wrapper's L11c 20k read), written to `reports/clean_retrain_s2b_c1c2_words.json` with the same 60 words. If the
   reads reproduce addendum 4 exactly these are 0.7333 (44 of 60 words) and 0.7067 (43 of 60).
4. **Report only (never a bar):** the tokenizer ceilings under the fixed rule, `recon_full` top-5 through the wrapper
   for d2 (L11c 20k) and T-c′ (the STOPped clean leg 1 step 20000, `tokens-rvq-clean-s2-p0-l11c`, T-c′'s refit gains),
   their ratio capped at 1, and that run's free run under the rule (disclosed: addendum 4 read it at 0.85).
