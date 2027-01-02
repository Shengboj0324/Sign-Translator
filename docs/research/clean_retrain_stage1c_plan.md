# Clean retrain stage 1c: why stage 2 stopped, the correction, and the redesigned checkpoint bars (plan)

Written 2027-01-02 on branch `clean-retrain-s1c-plan` (from main d615ccb). Revised after one independent review
(section 7).

**Plan only.** Nothing was trained and no pod ran. All measurements are Mac CPU reads of stored checkpoints, with
recogniser v2 as the reader.
- The test bars (`reports/clean_retrain_s1c_test_bars.md`) were committed before each round was computed.
- The results are in `reports/clean_retrain_s1c/*.json`, made by `scripts/clean_s1c_*_test.py`.
- The declared stage-2 STOP (`reports/clean_retrain_stage2_result.md`, verdict `4474e9bc…`) stands; nothing here
  changes it.

## 0. Headline

1. **Stage 2's C1/C2 failure was an artefact of the instrument, recogniser v2, not a weakness in the clean generator's
   signing.**
   - v2 feeds its input's raw unit-vector columns, the **leg joints** included, straight into a linear layer
     (`signtranslator/generation/sign_recognizer.py:228-230`).
   - Legs are almost never observed in the clean mix's corpora. The share of leg cells observed
     (`reports/clean_retrain_s1c/leg_observation.json`, 20 clips each) is ASLLVD 3.8%, How2Sign 4.2%, ASLLRP plans 6.0%
     and RIT 12.4%.
   - v2 was also trained on other word corpora, so "v2 saw the legs neutral nearly always" is **inferred**, not measured
     on v2's own training manifest.
   - Generation and the C1/C2 read decode every element as valid. So v2 receives decoded leg values it never saw, and
     its logits shift arbitrarily.
   - T-c′'s decoded legs happen to shift them much more than d2's, although d2's legs are **further** from neutral
     (RMS 5.7 against 2.7 on LeftThigh). That is an arbitrary response of the instrument, not a difference in quality.
   - **Nothing a viewer or the other instruments see uses the legs:**
     - the skeleton used for keypoints has no legs (`canonical_skeleton.py:30-75`);
     - back-translator v1, the copy measure W2 and the wrist measure WA read only shoulders, arms and hands;
     - the avatar holds the legs at rest (`avatar_render/retarget.py:610,630`; `avatar_v3/retarget.py:438,455`).
2. **Measured effect.** Let v2 read the never-observed elements as neutral (set them to neutral after decoding, as the
   exposure read's "masked" form did implicitly).
   - T-c′'s reconstruction of the 60 C1/C2 words reads **0.617 → 0.933**; d2's reads 0.917 → 0.933. These are the
     per-clip oracle F7, which resets every element the clip never observes; the fixed four-joint rule's ceiling is
     PT-L5.
   - The clean leg-1 prior's free runs read **0.433 → 0.883** (step 10k) and **0.483 → 0.850** (step 20k).
   - L11c's free runs read 0.800 → 0.917 and 0.783 → 0.883.
3. **Correction: a v2 input rule ("leg rule"), no retrain and no GPU.**
   - v2, wherever it reads a generated or decoded state, sees the four leg joints (LeftThigh, LeftShin, RightThigh,
     RightShin) at their neutral value.
   - It is declared once, in both arms of any comparison. It changes no motion anyone renders. It costs $0.
   - **A tokenizer retrain (stage 1c proper) is not needed.**
4. **Redesigned C1/C2: the stage-2 formula unchanged** (free run ≥ max(0.20, 0.8 × L11c's free run at the same step)),
   read with the leg rule in both arms: **C1 ≥ 0.733, C2 ≥ 0.707**. The tokenizer-ceiling variant is reported, capped
   (section 3).
5. **Every earlier v2 comparison across tokenizers or generators carries this confound,** RC0's included (d2
   reconstruction on R300 0.570 → 0.703 under the rule). Back-translator v1 is unaffected. RC0 is not touched here.
6. **Next: stage 2b.** It is stage 2's rule plus the leg rule for v2 in both arms, a fresh leg 1 (new seed) and then a
   new leg 2.
   - Pre-tests re-measure the v2-based conditions (G2 and W1) under the rule.
   - Cost: about $90–103 upper (leg 1 and leg 2 about $7, read about $80–94, smoke about $2). Bound: $130.

## 1. The measurements (four rounds, three hypotheses)

**Material:**
- **W60:** the 60 C1/C2 words, one clip each.
- **R300:** 300 hash-pinned ASLLVD and RIT train clips.
- **Tokenizers:** T-c′ and d2, as embedded in the stage-2 leg-1 and L11c checkpoints, each with its gains.
- **Reader:** recogniser v2 top-5.
- **Controls:** the plain reconstruction F0 reproduced the stored exposure reads (T-c′ 0.6167 against the stored 0.6333,
  one word; d2 0.9167 exactly). The "validity from the real clip" form V_all reproduced the stored "masked" 0.9333 for
  both tokenizers.

| Round (bar commit) | Hypothesis / form | W60 T-c′ (d2) | R300 T-c′ (d2) | Verdict |
|---|---|---|---|---|
| 1 (336eb13) | F0 plain reconstruction | 0.617 (0.917) | 0.363 (0.570) | control |
| 1 | F1 unobserved hand/body frames interpolated after decoding (oracle mask) | 0.600 (0.883) | 0.380 (0.600) | not confirmed |
| 1 | F2 the same frames interpolated before encoding | 0.550 (0.883) | 0.380 (0.580) | not confirmed |
| 1 | F3 frames whose decoded hand sits at neutral, interpolated (no oracle) | 0.617 (0.917) | 0.363 (0.570) | the detector hardly fires: 1.5–2.4% of generated frames |
| add. 1 (8ce6ca0) | F4 whole channels the clip never observes (root and head translation, gaze) reset to neutral | 0.617 (0.917) | 0.363 (0.570) | not confirmed |
| add. 2 (63e5e56) | which channel group's real validity restores 0.933 | the body group carries all of it; hands 0; never-observed channels 0 | body 0.707 (0.730) | points at elements inside `body` |
| add. 3 (30c41ac) | **F7: every element the clip never observes reset to neutral after decoding** | **0.933 (0.933)** | **0.663 (0.703)** | **confirmed** |

**Which elements:**
- The shins are never observed in 60 of 60 W60 clips and 300 and 299 of 300 R300 clips. The thighs in 58 of 60 W60 clips
  and 208 and 188 of 300 R300 clips (63–69%).
- F7 also reset one hand element in 1 W60 clip and one forearm element in 1 R300 clip (at most one word).
- Decoded RMS from neutral (unit vectors):

| | LeftThigh | LeftShin | RightThigh | RightShin |
|---|---:|---:|---:|---:|
| T-c′ | 2.7 | 4.0 | 2.2 | 2.1 |
| d2 | 5.7 | 3.5 | 3.6 | 3.3 |

**Unobserved hand frames** are not the cause:
- about 19–21% of hand frames in R300 are unobserved, with median spans of 3–4 frames and a 90th percentile of 10;
- filling them moves the reading by at most 0.02–0.05.

**Addendum 4, free runs with v2 reading the legs as neutral** (report only; the same 60 words, seeds and reader). The
plain runs reproduce the stored reads exactly.

| Checkpoint | Free run | With the leg rule | F7 ceiling | Ratio |
|---|---:|---:|---:|---:|
| Clean leg 1, 10k | 0.433 | **0.883** | 0.933 | 0.946 |
| Clean leg 1, 20k | 0.483 | **0.850** | 0.933 | 0.911 |
| L11c 10k | 0.800 | 0.917 | 0.933 | 0.982 |
| L11c 20k | 0.783 | 0.883 | 0.933 | 0.946 |

**Disclosures:**
- **Forking paths.** Two pre-registered hypotheses failed before the third was confirmed. Each addendum's bar was
  committed before its result.
- **Chance.** The confirmation is not plausibly chance: +19 of 60 on W60, repeated on R300 (T-c′ +90 of 300, d2 +40 of
  300) and on four free-run checkpoints.
- **Specific to v2.** The confirmation holds for recogniser v2 only, which is the point: the effect is v2's.
- **The legs were named before round 1.** `exposure_diagnostic.py`'s docstring (line 11) already named "valid legs it
  never saw" as a possible misreading. This plan's author did not use it until addendum 2 pointed there.
- **Scripts were committed after they ran.** Each test script was committed after it ran, and the column test together
  with its results (43d8034). The proof that bars came first is the commit order and the numbers printed inside each
  addendum.
- **Timestamps.** Three addendum timestamps were first written ahead of the clock and corrected to the commit times.
- **Addendum 3's stated route was wrong.** It said the legs displace the arms "through forward kinematics". The
  measurement stands; the route is the one stated in section 0.

## 2. Fixes compared

| Option | What | Evidence | Cost | Risk |
|---|---|---|---|---|
| **(b) v2 leg rule (recommended)** | Wherever recogniser v2 reads a generated or decoded state (exposure/C1/C2, the stage-2 read's G2 spotting and W1 top-5), the four leg joints are set to neutral first. A fixed four-joint list, declared | Closes the whole reconstruction gap (W60 106%, R300 145% against d2's plain F0). Free runs 0.43–0.48 become 0.85–0.88 | $0, Mac. A small module plus tests | None for the motion: no rendered or other-instrument input changes. It changes v2's numbers for every generator, so it must be declared and applied to both arms of any comparison |
| (a) Retrain T-c′ with the legs removed or filled | Tokenizer stage 1c | Not needed: the legs are not part of what anyone sees | ≈ $3–8, a new unseen judge, the unstable stage-B recipe | A second tokenizer selection on the same judges |
| (c) Mask token or validity channel | A new architecture | None | ≈ $10–20 | Highest, with no benefit shown |

**A lesson for every future tokenizer judge.** Read round trips decoded the way generation decodes them, every element
valid, **with** the declared leg rule for v2. Do not read them only on observed frames. Stage 1b's G2/G4 read only
observed frames, and that was the blind spot.

## 3. C1/C2 for stage 2b

**Formula, as stage 2 pre-registered it:**

> C_k passes iff free-run top-5(C, k) ≥ max(0.20, 0.8 × free-run top-5(L11c, k)), k ∈ {10k, 20k}

Both sides are read by the exposure read with the leg rule, so v2 reads the legs as neutral for both.

**Values, from addendum 4:**
- L11c reads 0.917 and 0.883;
- **C1 ≥ 0.733**, **C2 ≥ 0.707**.

**Ceiling variant (report only, not a bar).** Each tokenizer's ceiling is its reconstruction top-5 on the same words,
under the fixed four-joint rule. This is a pre-test, PT-L5: the addendum-3 figure, 0.933, is the per-clip oracle F7.
The ratio ceiling(C) / ceiling(d2) is reported next to C1/C2.
- It is not used to lower the bar.
- If a ceiling term were ever used, it would be capped at 1. Otherwise a worse tokenizer ceiling would loosen the bar
  after the fact (review, item 4).

**Disclosure.**
- The STOPped run's leg 1 reads 0.883 and 0.850 under the rule (addendum 4).
- The formula is stage 2's, not chosen after seeing those numbers. Still, stage 2b **retrains leg 1 with a new seed**
  (about $3), and therefore a new leg 2 as well, so that C1/C2 judge a run nobody has seen.

**Odds.**
- At the observed ratio (clean / L11c about 0.96 at both steps), a fresh leg 1 is expected near 0.85–0.88.
- Seed variance was measured by neither run, and a drop of 0.12 at 60 words is about 2.5 SE. So P(C1 and C2 pass) is
  judged **≥ 0.9**. This is a judgement, not a simulation.

**The remaining learning gap** (free run over the F7 ceiling: clean 0.91–0.95, L11c 0.95–0.98) is small. Permissible
options to close it:
1. **Other ASLLVD camera views** (only camera 1 is converted: 8,748 states). The citation zips in R2 may hold more views
   under the same permission. Pre-test: list the zips' contents.
2. **ASLLRP continuous sign segments** (`asllrp-continuous/asllrp-sign-videos__batch_signs_video_*`, rung 2).
3. **RIT sentence sign segments** (`rit-sentences/rit-sentences-sign-videos__*`).
4. **±10% tempo augmentation**: no new signers, weak.
5. **Not recommended: left–right mirroring.** The mirror work was withdrawn in round 14, and v2 is mirror-biased.

Excluded: WLASL, Sem-Lex (D3), PopSign (D4), ASL Citizen, YouTube. None of these options is needed for stage 2b's
checkpoints.

## 4. Stage 2b (what would run, after its own declaration)

**The rule:** stage 2's declared rule (with its erratum) with these changes:
1. **The leg rule for v2 in both arms.** It changes C1/C2, G2 (sentence spotting) and W1 (word top-5).
2. **Unchanged by the rule:** P, A, G1 and G3 (back-translator v1), WA (wrists), W2 (copy features: shoulders, arms and
   hands), N (face and blink). An invariance test checks this: those inputs must be byte-identical with the rule on and
   off.
3. **C1/C2** as in section 3.
4. **A fresh leg 1** (seed 1) and the leg 2 from it.

Every other limit is unchanged. If G2's −0.02 or W1's −0.05 was derived from a leg-affected v2 read, the rule says so.
Both came from plan-level choices (stage-2 plan §4.4), not from a v2 measurement of W, but this is to be rechecked in
PT-L3.

**Pre-tests** (Mac, $0; each bar committed first, together with its script):

| # | Pre-test | Decides |
|---|---|---|
| PT-L1 | `signtranslator/eval/v2_leg_rule.py`: the fixed four-joint list and a function applied to a state before v2 reads it. Wired into the exposure read (through a wrapper; `exposure_diagnostic.py` is pinned as sampling code), and into the stage-2b read's G2 and W1. Tests:
a byte-identical invariance test for the v1, copy, wrist and N inputs, and a test that the stage-2b read applies the same wrapper to both arms (C and W). RC0 untouched | code |
| PT-L2 | W's G2 (sentence spotting) and W1 (word top-5) levels and variance under the rule: the spent dev set of PT9/PT10 for G2, and stored W14b word samples for W1 | W's inputs |
| PT-L3 | PT6's power simulation again with PT-L2's v2 components; P and A unchanged from PT10. Bar: P(at least GO-ADEQUATE \| C = W) ≥ 0.80 at 24 draws | size and cost |
| PT-L4 | A retarget-identity unit test: the avatar retarget output is identical with the leg rule applied to the state or not (the renderer holds the legs at rest) | avatar |
| PT-L5 | C1/C2 reference: L11c read through the wrapper with the rule reproduces 0.917 and 0.883. Both tokenizers' ceilings under the fixed rule (not F7). The free-run re-encode round trip without the reset reproduces the plain reads | bar |

**Cost:**
- leg 1 (about 2.6 h) plus leg 2 at 21k (about 3.2 h) on an L40S: ≈ $7;
- the read at 24 draws: ≈ $80–94;
- smoke: ≈ $2.
- **Total about $90–103 upper. Bound: $130.**

## 5. Decisions for the owner

| # | Decision | Default |
|---|---|---|
| E1 | Treat stage 2's C1/C2 failure as a v2 artefact and correct v2's reading (leg rule) instead of retraining the tokenizer | yes |
| E2 | A fresh leg 1 (new seed), or reuse the STOPped run's leg 1 with its numbers disclosed | fresh leg 1 (about $3, plus leg 2) |
| E3 | Revisit earlier v2-based comparisons across generators (RC0's v2 numbers) in light of the confound | note only; a separate question |
| E4 | Convert more clean word data (ASLLVD other views, ASLLRP and RIT sign segments) before the full clean build | after stage 2b |

## 6. Sources

- Test bars: `reports/clean_retrain_s1c_test_bars.md`, commits 336eb13, 8ce6ca0, 63e5e56, 30c41ac and 43d8034.
- Scripts: `scripts/clean_s1c_fill_test.py`, `scripts/clean_s1c_channel_test.py`, `scripts/clean_s1c_validity_test.py`,
  `scripts/clean_s1c_column_test.py`, `scripts/clean_s1c_freerun_test.py` and `scripts/clean_s1c_leg_observation.py`.
- Results: `reports/clean_retrain_s1c/*.json`.
- Stage 2: `reports/clean_retrain_stage2_rule.md`, its erratum, and `reports/clean_retrain_stage2_result.md`, which now
  carries an addendum pointing here.
- Recogniser v2's input: `signtranslator/generation/sign_recognizer.py:228-230`.

## 7. Independent review (2027-01-02): FIX BLOCKERS → applied

**Blocking, both applied:**
1. **The mechanism was wrong.** v2 reads raw unit columns, legs included; it does not read keypoints or forward
   kinematics. The leg rule is a v2 instrument correction, not a generator fix. Reframed throughout.
2. **PT-L2 and PT-L3 targeted v1.** v1 is unaffected. They now re-measure the v2-based conditions G2 and W1, with an
   invariance test for the rest.

**Non-blocking, applied:**
- the per-corpus leg shares are now recorded in a committed JSON;
- the thigh shares are corrected to 63–69% of R300, and "every W60 clip" to 58 of 60;
- F7 is a per-clip oracle: the ceiling under the fixed rule is a pre-test;
- a free-run round-trip control is added (PT-L5);
- the C1/C2 formula is kept as stage 2 pre-registered it, and the ceiling variant is report-only and capped;
- PT-L4 is now a retarget-identity test;
- the costs are aligned;
- the disclosures are added (the docstring that named the legs first, scripts committed after running, timestamps, the
  confound in earlier v2 comparisons).

**Still open:** tests for `never_columns`, `reset_columns` and `leg_columns` are added to the test file below. The
stage-2 result addendum is in `reports/clean_retrain_stage2_result.md`.

**Re-review: RESOLVED.** Four nits were applied:
- the leg-observation claim is labelled inferred;
- the line citations are corrected;
- the F7 versus fixed-rule distinction is stated in the headline;
- the both-arms wiring test is added to PT-L1.
