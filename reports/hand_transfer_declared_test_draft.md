# Hand-transfer ADOPTION test: rule DRAFT (2026-12-28; not declared; for independent review)

**Question.** Is the frozen fix V4 better than today's hand transfer, with no confident harm to any letter, on people
no part of this work has read?
- **What it is:** an adoption test.
- **What it is not:** a test of perfect transfer. The distance to an ideal transfer is reported, not decided (T4).

**Launch condition.** The test starts only after:
1. the FSboard hold-out fetch has completed;
2. its `MANIFEST.json` has been verified (1,727 videos, every extraction present, list SHA matching
   `reports/fsboard_holdout_v1_list.json`);
3. this rule is declared.

## Frozen fix

No further development rounds (coordinator's decision).

| Item | Value |
|---|---|
| Code | `signtranslator/avatar_render/hand_transfer.py`, SHA-256 `bffaf867d7617bc80aeb6a56aa52755a7da82f85c7a7a0040c55d27c2520f088` |
| Variant | **V4**: `compensate_hand(thumb="chain", knuckles="yz")`, applied to the right hand, then the left (mirrored model) |
| Palm model | `reports/hand_transfer_palm_model.json`, file SHA-256 `25a81f03f8e45e61636cff7c486a929a33643d5784ea8a6e952bd93d1214b4d9`, model SHA-256 `ffb871dbba0e2bd6fa6e4382448ebcd936d26bf03affe81e7f396aae492ffcc1` |
| Bone ratios | `reports/hand_transfer_bone_ratios.json`, SHA-256 `f0955e15b35dc7dbbb9300a04813517724e9359781b7e65ec069eb213cc90527` |
| Unchanged | fill, FILTER_V1, retarget, collision correction, the pinned selfie camera (`c4743e42…`), the clean extractor, frozen v3 (`6ff25828…`), frozen v2 for alignment |

## Data (unread by any reader)

- **A: 300 clips of the 11 Route A test persons** (competition data, CC BY 4.0 under the competition rules; private).
  - Ranked by SHA-256 of `"hand-transfer-test-v1:" + video name + ":" + clip`.
  - rt-v2's eligibility rule: spelling hand present on at least 85% of frames, at least 3 letters, 1.5–8 s.
  - The reader never trained on these persons. v3's declared G1 read them once, at source level.
- **B: 150 clips of the FSboard hold-out**: e2ca and fa10, FSboard train signers absent from the competition data
  (CC BY 4.0, Google; attribution in the manifest).
  - The same ranking and eligibility as A.
  - Our extraction at `acquisition/2026-10-17-v1/fsboard-holdout-v1/`.
- **Persons:** 13 in all. Every bootstrap resamples these 13 persons, so its intervals are wide by construction.

## Procedure

1. Write a once-only start marker, then render.
2. Render each clip twice, today and fix, through the pinned selfie camera (render_pool, `--workers 4`), and
   re-extract it cleanly.
3. **Crops:** every letter token at its v2-aligned span on the SOURCE.
   - Margins of 3–10 frames, seed 20261231.
   - Kept only where the source window has the hand on at least 85% of frames.
   - The same window is cut from the source, today's render and the fix render, and all three are read by frozen v3.
4. Write the result once.

**Cost:** about 900 renders, roughly 6–7 hours on the Mac with 4 workers. $0.

## Decision rules

Pooled over A and B. Bootstraps over the 13 persons, 2,000 draws, seed 0. **Adopt V4 only if T1, T2 and T3 all
pass.**

| Code | Measure | Bound |
|---|---|---|
| **T1** accuracy gain | render-crop accuracy, fix − today | 97.5% lower bound ≥ **+0.02** |
| **T2** thumb merges | (S→A + E→N + M→N + O→N + T→A) under the fix ÷ under today | 97.5% upper bound of the ratio ≤ **0.65** |
| **T3** no harm (power-aware) | per letter: accuracy difference, fix − today | see below |

**T3 in detail:**
- **Letters with ≥ 100 crops:** the 97.5% lower bound must be **≥ −0.05**. The fix must show it costs at most 0.05.
- **Letters with 20–99 crops:** the letter fails **only on confident harm**, that is, when the 97.5% upper bound of the
  change is below −0.05.
- **Letters with fewer than 20 crops:** report only.
- **Every letter** is reported with its counts and both bounds.

**Why power-aware.**
- On development data a single lower-bound rule failed letters whose estimated change was exactly zero:
  - D, 0.00 on 97 crops, lower bound −0.09;
  - F, 0.00 on 58 crops;
  - V, 0.00 on 41 crops.
- Such a test measures sample size, not harm.
- With at least 100 crops the bound is narrow enough to demand proof of no harm. Below that, only confident harm can
  be detected fairly.

## Report-only

**T4: distance to an ideal transfer (release-quality target, not an adoption criterion).**
- For A, N, O, M, L and I: render-path precision under today and under the fix, and the source landmarks' precision
  on the same crops.
- The per-letter **gap to the source** (source − fix) is reported prominently.
- Within 0.05 of the source is the release-quality target. It does not decide adoption.

**Generated signing (no reader).**
- A fresh salted sample of 100 RC0 v4 word states (salt `"hand-transfer-test-v1-generated:"`), excluding the 100
  development words.
- The right hand's thumb-tip displacement against the hand the state describes (palm model, MediaPipe proportions),
  today against the fix: median and 90th percentile (`hand_transfer_diag.intended_vs_rig`).

## Disclosure

- **Bounds set after development results.** T3's power-aware form and T4 were set after the development results were
  seen: 6 variant runs on the same 60 development persons plus the 14 fit persons. T1 and T2 were proposed before the
  last two rounds.
- **The draw itself is unread.** No reader has seen the Route A test persons' transfer crops or the FSboard hold-out.
- **The fix was chosen on development data.** V4 was selected among about 15 variants on the 60 development persons.
  That selection is why the declared draw must decide.

## Forecast on development data (for information)

For V4, with exactly these rules (`reports/hand_transfer_forecast_dev_adoption.json`):

| | Non-fit (60 persons, 2,891 crops) | Fit (12 persons, 1,198 crops) |
|---|---|---|
| T1 | pass: +0.053, lower bound +0.039 | pass: +0.063, lower bound +0.040 |
| T2 | pass: ratio 0.12, upper bound 0.21 | **fails**: ratio 0.37, upper bound 0.71 |
| T3 | **fails on T** (227 crops: −0.035, lower bound −0.073); every other letter passes | **fails on A** (101 crops: 0.00, lower bound −0.051) **and O** (110 crops: +0.155, lower bound −0.085, with only 12 persons) |

**T4 gap to the source** (report-only), as fix / source:

| Letter | Non-fit | Fit |
|---|---|---|
| A | 0.94 / 0.96 | 0.97 / 1.00 |
| N | 0.94 / 0.98 | 0.89 / 1.00 |
| O | 0.80 / 0.95 | 0.68 / 0.89 |
| M | 0.82 / 0.97 | 0.92 / 1.00 |
| L | 0.79 / 0.99 | 0.72 / 0.94 |
| I | 0.88 / 0.94 | 0.80 / 0.89 |

**The declared draw has 13 persons.** With so few, the person bootstrap is coarse, and a letter of 100 or more crops
can fail T3 on interval width alone, as O did on the 12 fit persons. **Adoption may fail without any real harm.**
That risk is accepted, not tuned away.
