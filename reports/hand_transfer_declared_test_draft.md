# Hand-transfer declared test: rule DRAFT (2026-12-28; not declared; for independent review)

**Question.** Does the frozen hand-transfer fix make the render path add less handshape confusion than today's
transfer does, on people no part of this work has read? The goal is a render path that adds no confusion beyond the
source.

## Frozen fix

| Item | Value |
|---|---|
| Code | `signtranslator/avatar_render/hand_transfer.py`, SHA-256 `bffaf867…088` (pinned at declaration) |
| Variant | **V4**: `compensate_hand(thumb="chain", knuckles="yz")`, applied to the right hand and then the left |
| Palm model | `reports/hand_transfer_palm_model.json`, file SHA-256 `25a81f03…4d9`, model SHA-256 `ffb871db…cc1` (ridge on the 14 diagnostic persons) |
| Bone ratios | `reports/hand_transfer_bone_ratios.json`, SHA-256 `f0955e15…527` (MediaPipe medians, the same 14 persons) |
| Everything else | today's production path: fill, FILTER_V1, retarget, collision correction, the pinned selfie camera, the clean extractor, frozen v3 (`6ff25828…`) |

**Why V4.** It had the highest non-fit development accuracy (0.834 against 0.781 today), only 7 thumb merges against
56, and no spread regression.
- The contact-aware variants (V12, V13) did not reduce E→O and were not better. They are dropped.
- Two development rounds were allowed, and one was used. The second was not used: every remaining failure (see the
  forecast) is far from its bound.

## Data (never read by any reader)

- **A: 300 clips of the 11 Route A test persons.**
  - Ranked by SHA-256 of `"hand-transfer-test-v1:" + video name + clip`.
  - rt-v2's eligibility rule: spelling hand present on at least 85% of frames, at least 3 letters, 1.5–8 s.
  - The reader never trained on these persons. v3's declared G1 read them once, at source level only.
- **B: 150 clips of FSboard e2ca and fa10.**
  - FSboard train signers absent from the competition data, never used.
  - Our extraction: `acquisition/2026-10-17-v1/fsboard-holdout-v1/`, unread; its MANIFEST must exist.
  - The same ranking and eligibility as A.

## Procedure

1. A once-only start marker is written before any render.
2. Each clip is rendered twice, today and fix, through the pinned selfie camera (render_pool, `--workers 4`), and
   re-extracted cleanly.
3. **Crops:** every letter token at its v2-aligned span on the SOURCE.
   - Margins of 3–10 frames, seeded.
   - Kept only where the source window has the hand on at least 85% of frames.
   - The same window is cut from the source, today's render and the fix render.
4. All three are read by frozen v3, and the result is written once.

**Cost:** about 900 renders at about 25 s each with 4 workers, roughly 6–7 hours on the Mac. $0.

## Bounds

All four must pass. Bootstraps resample persons, 2,000 draws.

| Code | Measure | Bound |
|---|---|---|
| **T1** | render-crop accuracy gain, fix − today | 97.5% lower bound ≥ **+0.02** |
| **T2** | thumb merges (S→A, E→N, M→N, O→N, T→A), fix / today | ratio ≤ **0.5** and its 97.5% upper bound ≤ **0.65** |
| **T3** | per letter with ≥ 20 crops: accuracy difference, fix − today | 97.5% lower bound ≥ **−0.05** |
| **T4** | for A, N, O, M, L and I: render-path precision of the fix | ≥ the SOURCE landmarks' precision on the same crops − **0.05** |

**Reasoning for T3 and T4.** The coordinator proposed both and asked for them to be checked on principle.
- **T3: no harm.** A point estimate on a few crops cannot show harm or its absence; 3 crops decided K earlier. The test
  must instead show that the fix does not cost a letter more than 0.05 with 97.5% confidence, which puts the burden of
  proof on the fix.
- **T4: no confusion beyond the source.** The reader's own errors are not the render path's fault. The fix's
  precision is therefore compared with the precision the reader achieves on the source landmarks of the very same
  crops.
  - **Letters:** A, N, O, M, L and I, the letters the confirmatory read found absorbing others (N, A, L, I).
  - **O and M** are the letters that still fail precision on development data.

**Disclosure.**
- **T3 and T4 were set after the development results were seen.** Their thresholds were not tuned to make V4 pass,
  and on development data V4 fails both (below).
- **The test population is unread,** so whether V4 passes these bounds there is still open.

## Forecast on development data

For V4, with these exact definitions (`scripts/hand_transfer_diag.py forecast`):

| | Non-fit (60 persons, 2,891 crops) | Fit (12 persons, 1,198 crops) |
|---|---|---|
| T1 | **pass**: gain +0.053, lower bound +0.039 | **pass**: +0.063, lower bound +0.040 |
| T2 | **pass**: 7 / 56 | fails: 7 / 19 = 0.37, but the upper bound exceeds 0.65 |
| T3 | **fails**: B, D, F, K, M, P, T, U, V, Y | **fails**: A, H, L, M, N, O, S, T, W, Y |
| T4 | **fails**: O 0.80 against source 0.95; M 0.82 against 0.97; L 0.79 against 0.99; I 0.88 against 0.94 | **fails**: N, O, M, L, I |

**T3 is underpowered at these sizes.** It fails for letters whose point estimate is zero or positive:
- D, difference 0.00 on 97 crops, lower bound −0.09;
- F, 0.00 on 58 crops, lower bound −0.05;
- V, 0.00 on 41 crops, lower bound −0.07.

The declared draw gives about 2–3 times the development crops per letter. That narrows the bounds but probably not
enough for letters under about 100 crops.

**Two options for review:**
- **(a)** Keep T3 as written, and accept that it can fail for lack of power.
- **(b)** Apply T3's per-letter lower bound only to letters with at least 100 crops. Below that, fail a letter only
  when its 97.5% UPPER bound is below −0.05, meaning confident harm.

**Not changed here,** because the threshold is the reviewer's to set.

**T4 is the substantive failure.** The fix still adds confusion beyond the source:
- E is read as O (32 non-fit crops);
- D is read as L;
- the I/Y pair is still confused.

On development data, the declared test would fail.

## Recommendation

**Do not run the declared test with V4 yet.** By the T4 forecast it would very likely fail.

**Two ways on:**
- **(i)** A further development round aimed at E→O and D→L, beyond the two-round limit, so it needs the reviewer's
  approval.
- **(ii)** Declare the test as a measurement of today's state and accept a FAIL on the record.

The development set is now heavily used: 6 variant runs on the same 60 persons.
