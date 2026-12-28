# L1 v3-R supplementary reads: pre-registered before any read (2026-12-28)

Both reads use the frozen v3 checkpoint (`6ff25828…`) on the rt-v2 material only. That material is training-clip
renders of the 28 rt-v2 persons through the pinned selfie camera. No authored render is read. The bounds are `BOUNDS`
in `scripts/fingerspelling_v3r_supplementary.py`, equal to this file.

## GI-R: isolated letters on the renders (no new renders)

**Procedure:**
1. For each of the 200 rt-v2 clips, align the frozen v2 checkpoint to the clip's **source** landmarks. Clips whose v2
   reading has CER above 0.2 are skipped, as in GI.
2. Pick one letter per clip, seeded with 20261228.
3. Crop it with 3–10 frames of margin inside the letter's neighbour-safe limits, as GI does.
4. Cut the **same** time window from the render's clean extraction and from the source landmarks, and read both with
   v3.

| Measure | Bound |
|---|---|
| crops read | ≥ 150 |
| render-crop accuracy: Student-t lower bound over persons (as GI) | ≥ 0.70 |
| paired gap (source-crop accuracy − render-crop accuracy): 97.5% upper bound of a bootstrap over persons | ≤ 0.15 |

## Smoothness control (new renders of rt-v2 sources)

**Why:** authored keyframes (minimum-jerk transitions, exact holds) are smoother than real, tracked hands. If the reader
depended on real-hand jitter, smooth authored letters would be misread.

**Procedure:**
1. **Smoothing, fixed by rule before any read:** the source hand of the first 60 rt-v2 clips, in selection order, is
   low-passed with a Gaussian. Its sigma (frames at 30 fps) is the smallest on the grid 0, 0.5, 1, 1.5, 2, 2.5, 3, 4,
   5, 6, 8 whose smoothed median shape-step (wrist-relative, in units of wrist to middle MCP) is at or below the
   authored alphabet's median shape-step, measured over the 24 grading words. This is the `sigma` command, and its
   output is committed before `smooth` reads.
2. Render through the pinned camera with the production path, re-extract with the clean extractor, and read with v3.
3. Compare with the **same clips' rt-v2 render readings**.

| Measure | Bound |
|---|---|
| paired gap (smoothed-render CER − rt-v2 render CER): 97.5% upper bound of a bootstrap over persons | ≤ 0.10 |
| empty smoothed readings | ≤ 5% |

**If either read fails:** no bound moves, and the result is reported with the v3-R rule.
