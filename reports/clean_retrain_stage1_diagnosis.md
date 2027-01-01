# Clean retrain stage 1: why T-c failed G4 (report-only diagnosis)

Branch `clean-retrain-s1-diag` (from main c2b8903). Written 2027-01-01, 15:09–16:30 UTC. All times UTC.

**Scope.** Report only. No declared read, no training, no decision: the declared STOP (verdict `968eaec8…`, rule `da87ae32…`) stands, T-c is not re-read and no checkpoint replaces it. This file measures existing checkpoints on the Mac (CPU, 1 thread per process, niced, at most 3 processes) to find the cause of G4's failure and recommends a stage 1b design. No GPU was used ($0).

## 1. Answer

**Most likely cause (confidence high, about 90%): a training instability in stage B (d2c), not missing YouTube-ASL faces.**
d2c went through repeated commitment-loss explosions before its selected step 6,000 (9 steps above 10⁶, peak 1.7 × 10⁹ at step 4,872). They wrote huge vectors into the **left-hand** RVQ codebooks (largest entry norm 721,839 against d2's 55) and left T-c's left-hand encoder emitting latents of norm 5 × 10⁷–4 × 10⁹ on all-zero frames, which is what batch padding feeds it. On real frames its latents are normal (max 75, as d2). In the read, G4's channel errors were computed in padded batches of 16, and:

1. every clip with **exactly one frame of padding** in its batch (6 of the 411 ASLLVD words, 2 of the 141 RIT words) gets a last-frame error of about 46 units in face and 46–63 in blink, and large errors in the hands and body too (a normal face frame is about 0.015); these 8 clips alone take T-c's face ratio from about 1.3 to 2.5;
2. on the other clips, the 10⁹-scale padded activations next to real frames make T-c's float32 output depend on the batch shape (the same clip alone in a batch or padded by hand: blink 0.019; inside its batch of 16: 0.088), which inflates T-c's batched face and blink errors by about a further 20–50%.

Measured **without padding** (each clip alone, batch 1), T-c / d2 on ASLLVD is **face 1.09, blink 1.02** (RIT 1.09 / 1.17; D20-free 1.12 / 1.03), well inside 1.4 and inside the accepted-peer range. Under the read's own batching, the healthy clean stage-A tokenizer s8c scores face 0.89, blink 0.85 against d2, and d2c's step 2,000 (clean data, stage B, before the explosions) 1.07 / 1.14: **a clean tokenizer without the instability would have passed G4.**

**Missing YouTube-ASL faces is a real but small effect on the ASLLRP domain** (clean / YouTube-trained tokenizer at batch 1: 0.93–1.21 on face and blink across the ASLLRP sets, at stage A and at stage B alike) and a **larger one on YouTube's own faces** (1.44–1.59), which matters for monocular web video (DailyMoth-like) later, not for this G4 failure. Coverage, untracked-frame filling, normalisation statistics and channel weighting are excluded (section 3).

The STOP was still right: T-c is a defective tokenizer (poisoned codebook, unstable encoder on padding) and must not tokenize a prior's training data. But the reason is stage B's instability, and the G4 measurement was itself padding- and platform-sensitive for such a tokenizer.

## 2. Evidence

All error values are `tokenizer_domain_check.channel_errors`'s quantity (mean absolute reconstruction error in the diffusion unit space over each channel's valid frames, full 8-stage round trip, no gains), recomputed per clip by `scripts/clean_tok_diag.py`. "b16" = in batches of 16 in the read's order (the read's padding); "b1" = each clip alone (no padding).

### 2.1 Reproducing the read (canary)

| | ASLLVD face / blink | RIT face / blink | D20-free face / blink |
|---|---|---|---|
| d2, pod (read.json) | 0.013576 / 0.016703 | 0.014138 / 0.020979 | 0.020248 / 0.020953 |
| d2, Mac b16 | 0.013576 / 0.016705 | 0.014138 / 0.020979 | 0.020248 / 0.020953 |
| T-c, pod (read.json) | 0.031861 / 0.042019 | 0.028840 / 0.044817 | 0.023227 / 0.022275 |
| T-c, Mac b16 | 0.033969 / 0.048178 | 0.030802 / 0.047472 | 0.024653 / 0.025719 |

d2 reproduces to 5–6 digits on every channel. T-c does not (same checkpoint, SHA `1f67e6ea…` checked; torch 2.13.0 on both; deterministic across 1 and 4 threads on the Mac): its batched errors depend on the platform's float arithmetic. This was the first sign that something in T-c is numerically chaotic. The G4 ratios on the Mac are face 2.50, blink 2.88 (pod 2.35, 2.52): same conclusion, different digits.

### 2.2 The failure sits in the clips with one frame of padding

Per clip (b16), T-c's face error is heavy-tailed: on RIT the 10% worst clips carry 50% of T-c's face error; two clips have face 0.64 and 0.73 (d2: 0.013, 0.015) and right hand 15.9 and 15.2 (d2: 1.8, 2.1). Each has one frame with error ≈ 46 units in the face channel. On ASLLVD six clips behave the same way (single-frame face error 45.7–46.4 units, blink 61.8–62.8).

These are **exactly** the clips whose length is one frame short of the longest clip in their read batch (ASLLVD 6 of 6, RIT 2 of 2; D20-free's sentence batches have none, which is why G3 passed). It is not specific to ASLLRP: batched the same way, 4 of 200 ASLLVD train clips, 2 of 200 RIT train clips and 1 of 150 How2Sign c02 train sentences explode too. Split by the padding each clip received in the read:

| ASLLVD words | clips | T-c face b16 / b1 | d2 face b16 / b1 | T-c blink b16 / b1 | d2 blink b16 / b1 |
|---|---:|---|---|---|---|
| no padding | 30 | 0.0151 / 0.0151 | 0.0140 / 0.0140 | 0.0191 / 0.0191 | 0.0178 / 0.0178 |
| 1 frame | 6 | **0.9262** / 0.0142 | 0.0132 / 0.0135 | **1.2502** / 0.0159 | 0.0166 / 0.0176 |
| 2–5 frames | 38 | 0.0167 / 0.0151 | 0.0129 / 0.0137 | 0.0239 / 0.0187 | 0.0158 / 0.0184 |
| more than 5 | 337 | 0.0181 / 0.0159 | 0.0136 / 0.0146 | 0.0273 / 0.0201 | 0.0167 / 0.0197 |

**Padding probe** (62 word clips, each alone, zero frames appended by hand as the batch does; pooled error by padding length):

| Padding (frames) | 0 | **1** | 2 | 3–32 |
|---|---:|---:|---:|---:|
| d2 face | 0.0146 | 0.0140 | 0.0137 | 0.0137 |
| **T-c face** | 0.0158 | **1.0541** | 0.0156 | 0.0156 |
| T-c blink | 0.0233 | **1.4278** | 0.0228 | 0.0228 |
| T-c right hand | 1.380 | **18.80** | 1.363 | 1.363 |
| s8c face | 0.0127 | 0.0120 | 0.0120 | 0.0120 |
| d2c step 2,000 face | 0.0157 | 0.0150 | 0.0150 | 0.0147 |

Only T-c explodes, and only at one frame of padding (the same pattern at 64, 128 and 256 frames as at 3–32).

**Batch-shape dependence** (the second effect). ASLLVD clip 315 (37 frames, 18 frames of padding in its batch): T-c's blink error is 0.0187 with the clip alone, 0.0187 with the same 18 zero frames appended by hand, and **0.0882** (one frame 0.63) inside its batch of 16, with byte-identical input rows. The padded positions carry left-hand latents of norm 3.8 × 10⁹, so float32 rounding near them depends on how the batch is laid out. 137 of the 411 ASLLVD clips (the 6 one-frame clips included) are worse by more than 0.005 in blink under b16 than alone for T-c; healthy tokenizers are *better* under b16 than alone (b16 / b1: d2 face 0.94, blink 0.86; s8 0.94 / 0.81; s8c 0.95 / 0.80; d2c step 2,000 0.94 / 0.86; **T-c 2.16 / 2.43**).

### 2.3 The mechanism: a poisoned left-hand codebook and encoder

Largest codebook entry norm per part (stage 1 / 2 / 3; medians in brackets):

| Tokenizer | body | left hand | right hand | face |
|---|---|---|---|---|
| d2 | 267 / 173 / 65 | 55 / 21 / 14 (19 / 7 / 5) | 54 / 19 / 12 | 211 / 270 / 164 |
| **T-c** | 183 / 107 / 115 | **721,839 / 447,778 / 397,250** (12 / 5 / 3) | 49 / 20 / 15 | 230 / 390 / 103 |
| s8 | 322 / 115 / 51 | 75 / 25 / 18 | 75 / 23 / 15 | 72 / 24 / 16 |
| s8c | 195 / 109 / 38 | 43 / 25 / 13 | 54 / 24 / 15 | 51 / 18 / 35 |
| d2c step 2,000 | 189 / 99 / 50 | 43 / 47 / 56 (stage 5: 1,421) | 52 / 22 / 73 | 123 / 132 / 108 |

T-c has 3–18 left-hand entries per stage (93 in all) above 50 × their stage median; d2 has none. d2c's checkpoints show the growth: largest left-hand entry 1.6 × 10⁶ at step 4,000, 4.9 × 10⁷ at step 5,000, 7.2 × 10⁵ at step 6,000 (T-c).

Encoder output norm, largest over tokens (all 411 ASLLVD words alone / a 40-frame all-zero input):

| | body | left hand | right hand | face |
|---|---|---|---|---|
| d2 | 280 / 39 | 76 / 349 | 71 / 96 | 130 / 8 |
| **T-c** | 204 / 19 | 75 / **53,961,444** | 72 / 24 | 171 / 18 |
| s8c | 219 / 14 | 71 / 70 | 75 / 63 | 80 / 19 |
| d2c step 2,000 | 220 / 24 | 73 / 1,900 | 76 / 1,355 | 173 / 21 |

So on real frames T-c's encoders are normal; on zero frames its left-hand encoder is off the scale, and its codebook holds entries large enough to quantise those latents. The decoder takes all parts' latents together, so the blow-up shows in face, blink, hands and body alike.

**Where it came from (training logs).** Commitment loss on training batches, steps up to each run's selected checkpoint:

| Run (selected step) | steps > 100 | steps > 10⁴ | steps > 10⁶ | largest | median |
|---|---:|---:|---:|---:|---:|
| **d2c (6,000) = T-c** | 18 | 12 | 9 | 1.72 × 10⁹ (step 4,872) | 0.135 |
| d2 (5,000) | 2 | 1 | 0 | 1.07 × 10⁴ (step 3,047) | 0.155 |
| s8c (22,000) | 0 | 0 | 0 | 2.44 | |
| s8 (34,000) | 0 | 0 | 0 | 3.65 | |

d2's recipe is unstable for both runs (d2's own run had large events from step 6,862 and its validation loss was 77.8 at step 8,000), but d2's selected checkpoint predates its large events; T-c's follows about 3,000 steps of them (first event step 2,747; d2c's val loss spiked to 5.77 at step 3,000 and 2.06 at 8,000, and diverged for good from 11,000). **Checkpoint selection could not see it:** d2c's validation face loss on c04 moved only from 0.0339 (step 2,000) to 0.0357 (step 6,000), because validation batches rarely pair the poisoned codes with real frames.

Why the recipe's guards did not help: `velocity_cap` and `--skip-grad-spikes` were off (as declared, d2's arguments); and even with `--skip-grad-spikes`, `MotionRVQ.forward` updates the EMA codebooks *before* the trainer checks the gradient (`scripts/train_motion_tokens.py` around line 640; `signtranslator/generation/motion_rvq.py` `forward`), so a skipped step would still have written a spike batch's latents into the codebooks.

### 2.4 Counterfactual: T-c with the outlier codes disabled (CPU, in memory only)

`scripts/clean_tok_diag_surgery.py` moves every codebook entry above 50 × its stage median (T-c: 93 left-hand entries, 1 face entry; d2: none) out of reach and re-measures:

| ASLLVD words, T-c(disabled) / d2 | face | blink | head rot. | left hand | right hand | body |
|---|---:|---:|---:|---:|---:|---:|
| b16 (the read's batching) | 1.29 | **1.55** | 0.86 | 0.68 | 0.69 | 0.63 |
| b1 (alone) | 1.09 | 1.02 | 0.88 | 0.70 | 0.71 | 0.65 |

(RIT: b16 1.29 / 1.45, b1 1.09 / 1.17.) Disabling the codes removes the single-frame explosions (largest frame error 0.22 face), but the batched blink ratio stays above 1.4: the encoder's own 10⁹-scale activations on padded frames still corrupt the latents of nearby real frames. **The defect is in the weights, not only the codebook**; no post-hoc surgery on T-c would be sound, and none is proposed.

### 2.5 Healthy tokenizers under the read's exact batching (ASLLVD's 411 words, b16, against d2)

| Tokenizer | face | blink | head rot. | left hand | right hand | body | largest ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **T-c** (the read) | 2.50 | 2.88 | 0.90 | 0.80 | 0.83 | 0.66 | 2.88 |
| s8c (clean, stage A, best) | 0.89 | 0.85 | 0.40 | 0.86 | 0.83 | 0.69 | 0.89 |
| d2c step 2,000 (clean, stage B, before the explosions) | 1.07 | 1.14 | 0.85 | 0.72 | 0.69 | 0.64 | 1.14 |
| s8 (reference) | 0.79 | 0.75 | 0.39 | 1.06 | 1.07 | 1.01 | 1.07 |

Neither s8c nor d2c step 2,000 is the declared candidate and neither is proposed as one (rule 7.4); they show what the clean data gives when training is stable. The G4 limit 1.4 would have been met by both with margin.

### 2.6 Stage 1 or stage 2? Intrinsic ratios (b1, each clip alone)

| Set (clips) | T-c / d2 face, blink | s8c / s8 face, blink | d2c 2k / d2 face, blink | d2 / s8 face, blink (reference) |
|---|---|---|---|---|
| ASLLVD val words (411) | 1.09, 1.02 | 1.10, 1.14 | 1.07, 1.14 | 1.26, 1.25 |
| RIT val words (141) | 1.09, 1.17 | 1.11, 1.07 | 1.09, 1.15 | 1.28, 1.34 |
| D20-free, How2Sign (240) | 1.12, 1.03 | 1.04, 1.03 | — | 1.06, 1.12 |
| ASLLVD train signers (200, both trained on) | 1.00, 1.01 | 1.00, 1.05 | 0.98, 1.04 | 1.27, 1.30 |
| RIT train signers (200, clean only) | 0.94, 1.05 | 0.93, 0.94 | 0.93, 1.00 | 1.25, 1.33 |
| ASLLRP plan utterances (100, both) | 1.19, 1.19 | 1.19, 1.16 | 1.17, 1.21 | 1.26, 1.39 |
| How2Sign c02 train (150, both) | 0.92, 0.92 | 0.90, 0.93 | — | 1.16, 1.24 |
| **YouTube-ASL train (200, d2 only)** | **1.44, 1.48** | **1.53, 1.59** | 1.42, 1.49 | 1.28, 1.37 |

- The clean data's face/blink deficit on the ASLLRP domain is **0.93–1.21 at both stages**: it exists already at stage A (s8c vs s8) and stage B does not add to it (T-c ≈ d2c step 2,000). So the small data effect is a stage-1 property; **the catastrophic part appears only in stage B**, with the instability.
- On YouTube's own faces the clean tokenizers are 1.42–1.59× worse: without YouTube, the face encoder generalises less to many-signer monocular webcam faces. That is the real cost of dropping YouTube, and it matters for DailyMoth-like evaluation later; it is not what failed G4.
- Without padding, **every** T-c/d2 channel on ASLLVD is ≤ 1.09, and the plan's T(b) (a tokenizer's own ASLLRP blink error over its How2Sign blink error, within [0.8, 1.25]) reads for T-c 0.0198 / 0.0225 = 0.88 at b1 (d2: 0.0194 / 0.0218 = 0.89), against 1.89 in the stage-1 report's batched figure.
- The floor (decoder on unquantised latents, b1) gives the same picture (ASLLVD face 1.17, blink 1.06; YouTube 1.49, 1.60): the data effect lives in the encoder/decoder, not in the codebook.
- d2 against s8 is itself 1.25–1.39 on face/blink everywhere (d2's head-velocity loss trades face detail): T-c against d2 at b1 differs less than d2 differs from s8.

## 3. The other hypotheses

| Hypothesis | Verdict | Evidence |
|---|---|---|
| (a) missing YouTube-ASL monocular faces | **minor contributor to G4; real on YouTube faces** | b1 face/blink ratios on ASLLRP 0.93–1.21 (stage A and B alike); on YouTube 1.42–1.59; healthy clean tokenizers pass G4 under the read's batching (0.89 / 0.85 and 1.07 / 1.14) |
| (b) d2c's loss spike / second-stage divergence | **the cause** | poisoned left-hand codebook (721,839 vs 55), encoder 5.4 × 10⁷ on zero frames, explosions exactly at one frame of padding (8 of 8 clips), batch-shape chaos; 9 commitment events > 10⁶ before the selected step (d2: 0); absent in s8c and d2c step 2,000 |
| (c) face-tracking coverage / filled untracked frames | **excluded** | face and blink valid on 99.1–100% of frames in every source (ASLLVD words 99.9%, RIT words 99.7%, ASLLVD train 100%, RIT train 99.5%, plans 99.1%, YouTube 99.6%, How2Sign D20-free 100%, How2Sign c02 train 99.9%); confidence 1.0 and the same "inferred, not observed" flag in every source; errors count valid frames only, filled frames carry no error |
| (d) normalisation statistics computed on the clean mix | **excluded by construction** | the tokenizer has no data-dependent normaliser: `diffusion_targets` maps face coefficients by the fixed `coefficient_norm` 0.5, blink by 2x − 1, translations by a fixed constant (`signtranslator/generation/text_to_motion.py` `_native_to_unit`); the only data-fitted buffers are the EMA codebooks and non-persistent velocity scales; T-c's config SHA-256 equals d2's |
| (e) blink/face channel weighting | **excluded as a recipe difference** | identical config (same SHA) and loss; each channel's loss is a mean over its supported frames in the batch, so the mix decides which corpus dominates a channel (that is (a)) |

### 3.1 Coverage and value statistics by source (face and blink, valid frames)

| Source (clips) | face valid | blink valid | left / right hand valid | face mean of dims | face sd (mean over dims) | face speed | blink mean | blink sd |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| ASLLVD val words (411) | 0.999 | 0.999 | 0.84 / 0.99 | 0.067 | 0.064 | 0.0118 | 0.205 | 0.172 |
| RIT val words (141) | 0.997 | 0.997 | 0.60 / 0.66 | 0.085 | 0.049 | 0.0111 | 0.417 | 0.185 |
| ASLLVD train (200) | 1.000 | 1.000 | 0.90 / 0.98 | 0.066 | 0.063 | 0.0104 | 0.213 | 0.171 |
| RIT train (200) | 0.995 | 0.995 | 0.70 / 0.63 | 0.088 | 0.068 | 0.0100 | 0.400 | 0.193 |
| ASLLRP plans train (100) | 0.991 | 0.991 | 0.79 / 0.72 | 0.106 | 0.110 | 0.0184 | 0.371 | 0.189 |
| YouTube-ASL train (200) | 0.996 | 0.996 | 0.72 / 0.86 | 0.099 | 0.119 | 0.0164 | 0.267 | 0.214 |
| How2Sign D20-free (240) | 1.000 | 1.000 | 0.89 / 0.91 | 0.090 | 0.108 | 0.0139 | 0.170 | 0.163 |
| How2Sign c02 train (150) | 0.999 | 0.999 | 0.88 / 0.96 | 0.079 | 0.090 | 0.0147 | 0.152 | 0.148 |

Distance of the ASLLVD val words' per-dimension face means from each training source (standardised mean difference, mean over 52 dimensions; blink over 2): ASLLVD train 0.28 (blink 0.14), RIT train 0.56 (1.07), plans 0.45 (0.92), YouTube 0.38 (0.32), How2Sign c02 0.38 (0.34). The ASLLVD val signer's faces are closest to ASLLVD's own training signers, which both tokenizers trained on (d2 at 3.6% of draws, T-c at 10.7%); nothing about them is out of the clean mix's reach.

## 4. What this changes

- **The STOP stands** and was right: T-c must not tokenize the prior's training data, since any padded batch with a one-frame gap can turn a clip's boundary into garbage codes, and platform arithmetic decides the rest.
- **The stage-1 report's "likely cause" (section 5.3) is not supported**: the G4 failure is not a missing-monocular-face effect. The report's own fallback ("not yet excluded: d2c's loss spike at step 3,000") is the cause.
- **The word/channel path of the read was padding- and platform-sensitive** for an unstable tokenizer: G3 passed only because D20-free's batches happened to contain no one-frame gap. Audit finding 6 (no canary on that path) was the right worry.
- **The real cost of dropping YouTube** is on many-signer monocular webcam faces (1.42–1.59× at b1), which no gate of stage 1 reads. A stage 1b gate should read it on a clean or eval-only monocular set, not on YouTube (T-c's judges must stay non-YouTube for the clean claim) — see 5.3.
- **d2 is fine** (no outlier codes, zero-frame left-hand latent 349, b16 better than b1), but its recipe is fragile: any future use of d2's recipe inherits this risk.

## 5. Recommended stage 1b: a stability fix, same clean data

### 5.1 Design (to be written as a declared rule with its own review; nothing here is declared)

1. **Keep stage A.** s8c's best checkpoint (`86bb44d3…`) is healthy by every measure here (no commitment event above 2.44, no codebook outlier, zero-frame latents ≤ 70, b16 face/blink 0.89 / 0.85 against d2 on ASLLVD) and is already release-clean. Stage 1b starts d2c′ from it. This is a new candidate, not a substitute for T-c; the rule must say so and record that s8c was measured here.
2. **Stabilise stage B (code, opt-in flags, reviewed and mutation-tested before any pod):**
   - update the EMA codebooks only after the step is accepted: move `update_codebooks` out of `forward` into the trainer, after the gradient check, and skip it (and the optimizer step) on a spike step;
   - turn on `--skip-grad-spikes 8` (d4's value, `training-runs/tokens-rvq-d0b-r3d-d4/run.json`) and add a commitment spike guard (skip the step when commitment exceeds, e.g., 20 × its running median);
   - clamp codebook inputs: refuse to write any latent whose norm exceeds a multiple (e.g., 10×) of the largest valid-frame latent norm seen so far;
   - keep every other argument of d2's stage B.
3. **A checkpoint health check, declared as a void condition:** a selected checkpoint is void (the next best healthy one is taken, which the rule must state in advance) if any codebook entry exceeds 50 × its stage median, if the encoder's output on an all-zero clip exceeds 10 × its largest latent on real validation clips, or if the log shows a commitment event above 10⁴ before the selected step.
4. **A padding-robust read:** compute G3/G4 channel errors both per clip (batch 1) and in the read's batches of 16, and require T-c′ to pass 1.4 under both. Add a padding-health condition: T-c′'s own b16 / b1 error ratio must be ≤ 1.10 on every channel (healthy tokenizers here: 0.80–0.95; T-c: face 2.16, blink 2.43). Add the canary audit finding 6 asked for: d2's ASLLVD per-channel b16 errors must reproduce the stored read (face 0.013576, blink 0.016703; the Mac reproduces them to 5–6 digits).
5. **Same judges, same limits:** P, G1–G4 as declared for stage 1 (1.4 on every channel).

### 5.2 Expected effect

- If stage B stays stable, T-c′ should sit near d2c step 2,000 or better (it trains further from the same start): on ASLLVD b16 around face 1.0–1.1 and blink 1.1–1.2, largest channel ratio ≈ 1.15 against the 1.4 limit; on How2Sign near T-c's b1 values (face 1.12, blink 1.03); manual channels 0.65–0.85 of d2's error. P, G1 and G2 passed for T-c already and are not expected to move much.
- Probability of GO: **about 0.75** (the largest risk is that the fixed recipe still diverges early and the healthy best checkpoint is an under-trained one; the next is P's noise at a true difference near 0, 0.93–1.00 by the stage-1 power simulation).
- It does **not** close the YouTube-face gap (1.4–1.6 on YouTube clips). That needs data, and it matters for the release bar's monocular domain, not for G4.

### 5.3 Cost

- Code and review: about half a day on the Mac (trainer change, health check, read change, tests with mutants).
- Pod: no new stage A; smoke on the declaring bundle (≈ $0.5) + stage B d2c′ (≈ 1 h on one L40S secure, ≈ $1.1; d2c ran 16,000 steps in 62 minutes) + read (≈ 10 min, ≈ $0.2) + prefetch. **≈ $2–3 in all**, at $1.09/h (well under the $6/h cap).

### 5.4 PopSign and the plan

The recommended design adds no data, so it **respects the plan**: no selfie data enters the tokenizer (PopSign would need a passed T+ gate first), and PopSign never trains a reader (none is trained here). PopSign is **not** recommended for stage 1b: the G4 failure is not a data gap, and a face-only fine-tune would confound the stability fix. If a later gate shows the YouTube-face gap matters on the release domain (e.g., DailyMoth-like monocular faces, read on DailyMoth's owner-approved train-filtered episodes or another clean monocular set), PopSign through our MediaPipe Tasks extractor with face/blink/head-masked loss is the candidate then, behind the plan's T+ gate, and the owner's O3-style approval for extraction at that scale still applies.

## 6. The GPU ablation: not run

The CPU measurements isolate the cause (exact clip match, padding probe, encoder and codebook norms, training log, healthy tokenizers under the read's batching), so no GPU run was needed. A stable d2c′ rerun would have been the natural ablation, but it is stage 1b itself, and reading it on ASLLVD/RIT val words now would spend stage 1b's judges on design work. Cost of this diagnosis: **$0** of pod time.

## 7. Hygiene and disclosure

- Read: existing checkpoints only (d2, T-c, s8, s8c, s8c step 6,000, d2c step 2,000), on the stage-1 read's 411 ASLLVD and 141 RIT val words and D20-free's 240 clips, and on seeded samples of training records (ASLLVD 200, RIT 200, ASLLRP plans 100, How2Sign c02 150, YouTube-ASL 200). **Stage 1b's judges (ASLLVD's and RIT's val words) have now been read by this diagnosis with existing checkpoints**, as the stage-1 report's recommendation asked; no new candidate was read on them, and the stage 1b limits above are the stage-1 limits, unchanged. The stage 1b rule should disclose this.
- No How2Sign c00, test, c04 (gate), reserve or rater-draw clip was read. c01/c03/c05 were read only as D20-free, as in the declared read. No caption or text is printed here.
- Nothing trained; no instrument output fed any training, reranking or selection; no checkpoint was written (the surgery model lived in memory only).
- RC0 pins untouched: only two new scripts and this report.

## 8. Files and keys

- `scripts/clean_tok_diag.py` — per-clip coverage, value statistics, b1 and b16 channel errors (full and floor) for one group of clips.
- `scripts/clean_tok_diag_surgery.py` — the outlier-code counterfactual (in memory only).
- `scripts/clean_tok_diag_probes/` — the ad-hoc probes behind sections 2.2–2.4 as run (padding probe `padprobe2.py`, one-frame probe `pad1.py`, codebook and zero-frame norms `codebook.py` / `b16check.py`, batch bisection `batchprobe.py`) and `analyse.py`, which builds every table here from the per-clip files. They take the state cache and output paths as arguments.
- Per-clip outputs (private R2, write-once, SHA-256 checked after upload), prefix `acquisition/2026-10-17-v1/derived/clean-retrain-s1/diagnosis/`:

| File | SHA-256 |
|---|---|
| words-asllvd.json | `ac39e0f65237d29cc09a29a42126e9adc441d27de0ce0c0b294b900230f52da9` |
| words-rit.json | `3172b9e7a22f429b09de8cb7f1a3ff9de7cbe2d15d9a25a4e74051c669701920` |
| d20.json | `32cabe7bfdd8e09028488fee74a0907cdea202ba2512a8c93503740851c59bc2` |
| tr-asllvd.json | `9cc5725d9af2d6319a3ab516e99a3003310346cdf6dc4a1dee89ff1210498fd8` |
| tr-rit.json | `9a74008c5576839aa1eee295b8b05baff85a39ac89e8e1564b176828f560ac05` |
| tr-plan.json | `f598746ac2702d8eb10e37a114ba81e3a6d96ae6831d1399357bd2a8566d0c39` |
| tr-h2s.json | `7359fe55a9fda003261fb74191de51af11dfc5a3bb045953c078d2906612aee8` |
| tr-yt.json | `a3b50df4c6504d86a0985d36b7b063450f25b7c3d02e6fdb224314a3c26d2017` |
| words-asllvd-b16healthy.json | `63abcaaf117b0109981dba7880b5c2b351db89788d513479cd7d5ef3a05cb678` |
| surgery.json | `e6d68f4d96b3b0f867c56a94198f625d65ae619d3628c890e01475fbed11d264` |
| padprobe.json / padprobe2.json | `7c79d21f…af64` / `98f7015cb54f945cfe5708dc459615271e1c927af8002308428a6fd4fa4fa075` |
| codebook.json | `0352e2e632517e0d2eb5036f1a9da0b36f3050474da93603037b04da35a368e6` |
| analysis.json | `37cb60f2ec3a2fe3dfcd360fdc43c68ac0ab68794a66bf9ac484eaebfb936aa7` |
- Pod cost: $0. Mac: about 1 CPU-hour per lane, three lanes, 15:23–16:25 UTC.
