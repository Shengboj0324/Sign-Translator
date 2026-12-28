# L1 v3-R: closing the last two gaps. Pre-registered before any selection, render or read (2026-12-28)

Code: `scripts/fingerspelling_v3r_gaps.py` (`GI2`, `FROZEN`, `graded_letters`, `freeze_holds`, `cmd_gi2`,
`cmd_frozen`).
- Both reads use frozen v3, `--workers 4`, the pinned selfie camera and the production render path.
- Each writes a once-only start marker before any render, and its result is write-once in R2 under
  `training-runs/fingerspelling-l1-v3/render-transfer/{gi-r2,frozen-hold}/`.

## B. GI-R2: render-path evidence for the low-evidence letters

**Targeted letters:** every kept letter with fewer than 8 GI-R crops (`reports/fingerspelling_v3r_gi_r_kept_letters.json`):
B, F, G, H, J, K, M, P, Q, U, V, W, X, Y, Z.

**Persons:** Route A train persons **never used** in v3-R:
- none of rt-v1's gate and calibration persons;
- none of rt-v2's persons (who are GI-R's);
- none of the 14 diagnostic persons.

**Clip eligibility** is the same as rt-v2:
- train split;
- at least 3 letters;
- 1.5 to 8 s;
- the spelling hand present on at least 85% of frames.

**Selection:** the `select-gi2` command lists every eligible clip of these persons across all 121 cache shards
(`scan`) that contains a targeted letter. All of them are taken, because the pool is small. They are ranked by a
salted hash, `l1v3r-gi-r2-v1:`.

**Crops** are made exactly as in GI-R:
1. Align the frozen v2 checkpoint to the clip's source landmarks. A clip whose v2 reading has CER above 0.2 is
   skipped.
2. For each targeted letter in the clip, take **one** crop: an occurrence picked with seed 20261229, with 3–10 frames
   of margin, seeded, inside the neighbour-safe limits.
3. Cut the same time window from the source and from the render's clean extraction, and read both with v3.

Only targeted letters are cropped.

**Rule (fixed now, mechanical in `graded_letters`):**
- A kept letter is **graded** only if its pooled GI-R + GI-R2 render accuracy is **at least 0.70 on at least 8
  crops**.
  - For a targeted letter, the pool is GI-R plus GI-R2.
  - For an untargeted letter, the pool is GI-R alone. Each untargeted letter already has 8 or more GI-R crops.
- Otherwise the letter is **NO GRADE (render-path evidence insufficient)**: report-only, treated like D, E, O and R.
  This includes letters the data cannot supply 8 crops for.
- **D, E, O and R stay NO GRADE** (render path, GI-R).
- **What the result fixes:** the final list of graded letters is written to `reports/fingerspelling_v3r_graded_letters.json`
  and into the rule before any authored read. Words that contain any ungraded letter become report-only.

## A. Frozen-hold control

**Why:** authored holds are perfectly still. The hold step is 0.000 for authored holds against 0.077 for real hands,
and smoothness-v2 could not test that.

**Sources:** the 60 smoothness-v2 clips, from rt-v2's persons.
- Each is stretched to the authored rate exactly as in smoothness-v2.
- **Why not a fresh draw:** only 8 never-used persons with 75 eligible clips exist in the whole cache. They are
  reserved for GI-R2, which requires fresh persons.

**Freezing:**
1. **Hold window:** for each letter token, the window is its v2-aligned emission frames (first to last), mapped onto
   the stretched clip by the stretch factor.
2. **Replacement:** each window becomes its **middle frame, held exactly still** (hand shape and wrist) for the
   authored hold duration.
   - 0.09 s for a letter inside a word;
   - plus 0.10 s for the first letter of a word;
   - plus 0.20 s for the last letter of a word.

   This is `fingerspelling.HOLD_SECONDS`, `FIRST_EXTRA_SECONDS` and `LAST_EXTRA_SECONDS`.
3. **Kept as they are:** the frames between holds, which are the real transitions.
4. **J and Z are not frozen.** Their letter is a movement, and authored J and Z keep theirs.
5. **Unaligned clips** are left out and counted.

**Comparison:** the same clips' stretched, **unfrozen** readings (smoothness-v2 arm A, already read once and stored in
`reports/fingerspelling_v3r_smoothness_v2.json`).

**Bounds** (as smoothness):

| Measure | Bound |
|---|---|
| paired gap, frozen CER − unfrozen CER, 97.5% upper bound of a bootstrap over persons | ≤ 0.10 |
| empty frozen readings | ≤ 5% |

**If it FAILS, v3-R is not declared for authored letters.** The result is reported and the work stops.
