# Clean retrain stage 1c: the cause of the stage-2 STOP, the fix, and the redesigned checkpoint bars (plan)

Written 2027-01-02 on branch `clean-retrain-s1c-plan` (from main d615ccb). **Plan only.** Nothing was trained and no
pod ran. All measurements are Mac CPU reads of stored checkpoints, with recogniser v2 as the reader. The test bars
(`reports/clean_retrain_s1c_test_bars.md`) were committed before each round was computed. The results are in
`reports/clean_retrain_s1c/*.json`, made by `scripts/clean_s1c_*_test.py`. The declared stage-2 STOP
(`reports/clean_retrain_stage2_result.md`, verdict `4474e9bc…`) stands; nothing here changes it.

## 0. Headline

1. **Cause, measured.** T-c′ decodes the **leg joints** (body elements LeftThigh, LeftShin, RightThigh, RightShin) into
   poses that recogniser v2 reads badly.
   - The legs are almost never observed in training data. The share of leg cells observed (20-clip samples per corpus):
     ASLLVD 4%, How2Sign 4%, ASLLRP plans 6%, RIT 12%. So no tokenizer loss constrains them.
   - Generation and the C1/C2 read decode every element as valid.
   - Resetting the never-observed elements to neutral after decoding:
     - lifts T-c′'s reconstruction ceiling on the 60 C1/C2 words from **0.617 to 0.933** (d2: 0.917 to 0.933);
     - lifts the clean leg-1 prior's free runs from **0.433 to 0.883** (step 10k) and **0.483 to 0.850** (step 20k);
     - L11c under the same rule reads 0.917 and 0.883.
   - Two earlier pre-registered hypotheses were tested and **not** confirmed: unobserved hand frames (rounds 1–2) and
     whole never-observed channels such as root translation and gaze (addendum 1). Section 1 gives all four rounds.
2. **Fix: an inference-time rule, no retrain and no GPU.** After decoding, set the elements the training corpora do not
   observe (the four leg joints) to their neutral value.
   - It closes 106% of the W60 gap and 145% of the R300 gap (measured against d2's plain reconstruction).
   - It costs $0. **A tokenizer retrain (stage 1c proper) is not needed for this defect.**
3. **Redesigned C1/C2 bars** are stated relative to each tokenizer's own reconstruction ceiling, with the same decode
   rule in both arms (section 3):
   - C_k: free-run top-5(C, k) ≥ max(0.20, 0.8 × [free-run(L11c, k) / ceiling(d2)] × ceiling(C));
   - with the leg rule this gives **C1 ≥ 0.733** and **C2 ≥ 0.707**.
4. **The prior's learning ratio is nearly closed under the rule.** Free run over ceiling: clean 0.946 / 0.911, L11c 0.982
   / 0.946. The raw gap (0.68–0.76 against 0.85–0.87) was mostly the same leg artefact.
5. **Next: stage 2b**, a new declared read. It is stage 2's rule plus the leg rule in both arms and the redesigned
   C1/C2.
   - Pre-tests: re-measure W's one-sample margin (PT10) and the power under the leg rule.
   - Cost: about $94 upper plus a leg-1 rerun (about $3) and a smoke (about $2).
6. **A caveat that matters beyond the clean build.** The leg rule also raises d2/W14b's reads (L11c free run 0.80 to
   0.917; d2 R300 reconstruction 0.570 to 0.703).
   - So part of what the instruments score as "word quality" is a reaction to decoded legs, not to the signing.
   - Whether RC0 should adopt the rule is a separate question for its own read. This plan does not touch RC0.

## 1. The measurements

**Material:**
- **W60:** the 60 C1/C2 words, one clip each.
- **R300:** 300 hash-pinned ASLLVD and RIT train clips.
- **Tokenizers:** T-c′ and d2, as embedded in the stage-2 leg-1 and L11c checkpoints, each with its gains.
- **Reader:** recogniser v2 top-5.
- **Control:** the plain reconstruction F0 reproduced the stored exposure reads (T-c′ 0.6167 against 0.6333, d2 0.9167),
  and the exposure read's "masked" form reproduced 0.9333.

| Round (bar commit) | Hypothesis / form | W60 T-c′ (d2) | R300 T-c′ (d2) | Verdict |
|---|---|---|---|---|
| 1 (336eb13) | F0 plain reconstruction | 0.617 (0.917) | 0.363 (0.570) | control |
| 1 | F1 unobserved hand/body frames interpolated after decoding (oracle mask) | 0.600 (0.883) | 0.380 (0.600) | not confirmed |
| 1 | F2 the same frames interpolated before encoding | 0.550 (0.883) | 0.380 (0.580) | not confirmed |
| 1 | F3 frames whose decoded hand sits at neutral, interpolated (no oracle) | 0.617 (0.917) | 0.363 (0.570) | detector hardly fires: 1.5–2.4% of generated frames |
| add. 1 (8ce6ca0) | F4 whole channels the clip never observes (root and head translation, gaze) reset to neutral | 0.617 (0.917) | 0.363 (0.570) | not confirmed |
| add. 2 (63e5e56) | validity attribution: which channel group's real validity restores 0.933 | body group carries the whole gap; hands 0; never-observed channels 0 | body 0.707 (0.730) | the body channel's never-observed elements |
| add. 3 (30c41ac) | **F7 every element the clip never observes reset to neutral after decoding** | **0.933 (0.933)** | **0.663 (0.703)** | **confirmed; inference fix sufficient** |

**Which elements:** body elements 6–9, the legs, are never observed in every W60 clip and in 208–300 of R300's clips.
Decoded RMS from neutral (unit vectors):

| | LeftThigh | LeftShin | RightThigh | RightShin |
|---|---:|---:|---:|---:|
| T-c′ | 2.7 | 4.0 | 2.2 | 2.1 |
| d2 | 5.7 | 3.5 | 3.6 | 3.3 |

Both tokenizers decode the legs far from neutral. T-c′'s leg poses move v2's reading much more. The likely route is
through the body keypoints v2 normalises with; it is not traced further here.

**Unobserved hand frames** (report):
- About 19–21% of hand frames in R300 are unobserved; spans have a median of 3–4 frames and a 90th percentile of 10.
- Filling them, before or after decoding, changes the reading by at most 0.02–0.05. They are not the cause.

**Addendum 4, free runs with the leg rule** (report only; same 60 words, seeds and reader). The plain free runs
reproduce the stored reads exactly.

| Checkpoint | Free run | With the leg rule | Ceiling with the rule | Ratio |
|---|---:|---:|---:|---:|
| Clean leg 1, 10k | 0.433 | **0.883** | 0.933 | 0.946 |
| Clean leg 1, 20k | 0.483 | **0.850** | 0.933 | 0.911 |
| L11c 10k | 0.800 | 0.917 | 0.933 | 0.982 |
| L11c 20k | 0.783 | 0.883 | 0.933 | 0.946 |

## 2. Fixes compared

| Option | What | Evidence | Cost | Risk |
|---|---|---|---|---|
| **(b) Inference rule (recommended)** | After decoding, set the body elements the training corpora do not observe (LeftThigh, LeftShin, RightThigh, RightShin) to neutral. A fixed list, not data-dependent at run time | Closes 106% (W60) and 145% (R300) of the reconstruction gap. Free runs 0.43–0.48 become 0.85–0.88 | $0, Mac. A small module with tests; the stage-2b read applies it in both arms | Legs are not signing content. The avatar's legs become neutral; the renderer should be checked. It changes what the instruments read for every generator, so it must be declared, and RC0 is a separate question |
| (a) Retrain T-c′ with fill | Train with the leg elements removed from the trained channels, or with targets filled on unobserved cells | None needed: (b) already recovers the ceiling. A retrain would also need a new unseen judge (stage 1b used plans val once) | ≈ $3–8 plus review; the stage-B recipe is unstable (stage 1b §5.1) | A second tokenizer selection on the same judges (false-GO risk), and an unstable recipe |
| (c) Mask token or validity channel | A learned "unobserved" embedding, or a validity input and output per element | None | a new architecture: tokenizer and prior retrains, ≈ $10–20 | Highest, and no benefit shown over (b) |

**Unobserved hand frames need no fix** (round 1). The stage-1b lesson stands, though: the tokenizer judge should read
round trips decoded the way generation decodes them (every element valid, with the declared rule), not only on observed
frames.

## 3. Redesigned C1/C2 bars for stage 2b

**Formula.** For checkpoint step k ∈ {10k, 20k}, every read decoded with the leg rule:

> C_k passes iff free-run top-5(C, k) ≥ max(0.20, 0.8 × r_L11c(k) × ceiling(C)),
> where r_L11c(k) = free-run(L11c, k) / ceiling(d2), and ceiling(T) is the tokenizer's reconstruction top-5 on the same
> 60 words (F7).

**Why:**
- The old bar, 0.8 × L11c's free-run rate, mixed two things: how well the prior learns, and how readable the tokenizer's
  decode is. With T-c′'s ceiling at 0.617 under the old decode, no prior over T-c′ could reach 0.64.
- Stating the bar as "at least 80% of L11c's learning ratio, times this tokenizer's own ceiling" judges the prior alone.
  The tokenizer is judged by its own stage, as stage 1b's G2/G4 did.
- The 0.20 floor is round 11's "learnable" gate, kept.

**Values:**
- ceiling(C) = ceiling(d2) = 0.9333;
- C1 ≥ 0.8 × (0.917 / 0.933) × 0.933 = **0.733**;
- C2 ≥ 0.8 × (0.883 / 0.933) × 0.933 = **0.707**.

**Disclosure.** The already trained clean leg 1 reads 0.883 and 0.850 under this rule (addendum 4), so these bars are
set **after** seeing those numbers. Stage 2b should therefore **retrain leg 1 with a new seed** (about $3) and judge
only the fresh run. The bar's formula and its constants (0.8 and the 0.20 floor) are the stage-2 rule's own, unchanged.

**Odds under the fix.**
- At the observed ratio (clean / L11c ≈ 0.96 at both steps), a fresh leg 1 is expected near 0.85–0.88, against bars of
  0.73 and 0.71.
- Seed variance was measured by neither run. A drop of 0.12 at 60 words is about 2.5 SE. So P(C1 and C2 pass) is judged
  **≥ 0.9**. This is a judgement, not a simulation.

**What could close the remaining learning gap** (clean 0.91–0.95 against L11c 0.95–0.98). All options are permissible
under the clean rules; WLASL, Sem-Lex (D3), PopSign (D4), ASL Citizen and YouTube are excluded:
1. **Other ASLLVD camera views.** Only camera 1 is converted (8,748 states). The ASLLVD citation zips in R2
   (`asllrp-dai2-v1/asllvd-citation/`) may hold more views of the same signs, under the same permission. Pre-test:
   list the zip contents, then convert a sample.
2. **ASLLRP continuous sign segments.** `asllrp-continuous/asllrp-sign-videos__batch_signs_video_*` are per-sign clips
   cut from continuous utterances: "rung 2", in-context signs (clean plan §3.2).
3. **RIT sentence sign segments** (`rit-sentences/rit-sentences-sign-videos__*`).
4. **Mild tempo augmentation** (±10%) of word clips. It adds no new signers; weak, but free.
5. **Left–right mirroring: not recommended.** The project's mirror work was withdrawn (round 14, 2026-10-29), and
   recogniser v2 is mirror-biased.

The gap is small under the fix. None of these is needed for stage 2b's checkpoints; they matter for the full clean
build's vocabulary and quality.

## 4. Stage 2b (what would run, after its own declaration)

**The rule:** stage 2's declared rule (`reports/clean_retrain_stage2_rule.md`, with its erratum) with three changes:
1. The leg rule in the decode of **both** arms, everywhere the read decodes: word samples, sentences, copy features, face
   and blink.
2. The redesigned C1/C2 (section 3).
3. Leg 1 retrained with seed 1.

Every other limit is unchanged.

**Pre-tests** (Mac, $0; each bar committed first):

| # | Pre-test | Decides |
|---|---|---|
| PT-L1 | The leg-rule module (`signtranslator/generation/leg_rule.py`): the element list from the corpora's observation counts, tests, the stage-2 read and exposure wiring; RC0 untouched | code |
| PT-L2 | PT10 again with the leg rule: W14b's one-sample margin, specific margin and wrist on the spent dev set. v1 reads 2D keypoints that include the legs, so the margin may move | W's inputs |
| PT-L3 | PT6 round 3 again with PT-L2's means. Bar: P(≥ GO-ADEQUATE \| C = W) ≥ 0.80 at 24 draws | size and cost |
| PT-L4 | Render check: one composed sentence through the avatar with the rule on and off. The legs must be neutral and the arms identical | avatar |
| PT-L5 | C1/C2 on L11c with the leg rule reproduces 0.917 / 0.883 (stored, addendum 4). This is the bar's reference | bar |

**Cost:**
- L40S (leg 1 rerun, about 2.6 h, plus leg 2 at 21k, about 3.2 h): ≈ $7;
- the read at 24 draws: ≈ $80–94;
- smoke: ≈ $2.
- **Total about $90–103 upper. Bound: $130.**

## 5. Decisions for the owner

| # | Decision | Default |
|---|---|---|
| E1 | Adopt the inference leg rule instead of a tokenizer retrain (stage 1c proper) | yes: the evidence closes the gap at $0 |
| E2 | Retrain leg 1 with a new seed for a fresh C1/C2, or reuse the STOPped run's leg 1 with its numbers disclosed | retrain (about $3) |
| E3 | RC0 and the leg rule: a separate no-harm read for RC0, or leave RC0 as is | separate, later; not part of the clean path |
| E4 | Convert more clean word data (ASLLVD other views, ASLLRP and RIT sign segments) before the full clean build | after stage 2b |

## 6. Sources

- Test bars: `reports/clean_retrain_s1c_test_bars.md`, commits 336eb13, 8ce6ca0, 63e5e56, 30c41ac and 43d8034.
- Scripts: `scripts/clean_s1c_fill_test.py`, `scripts/clean_s1c_channel_test.py`, `scripts/clean_s1c_validity_test.py`,
  `scripts/clean_s1c_column_test.py` and `scripts/clean_s1c_freerun_test.py`.
- Results: `reports/clean_retrain_s1c/*.json`.
- Stage 2: `reports/clean_retrain_stage2_rule.md`, `reports/clean_retrain_stage2_rule_erratum.md` and
  `reports/clean_retrain_stage2_result.md`.
