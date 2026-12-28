# L1 v3-R smoothness control v2: pre-registered before any render (2026-12-28)

**Why a second control.** smoothness-v1 **FAILED** (gap upper bound 0.483 against 0.10), and the failure stays on the
record (`reports/fingerspelling_v3r_smoothness.json`, rule §2.2b).
- **What went wrong:** v1 matched a per-frame step at the source's own rate, 2.7 letters/s. Its 5-frame width is about
  one letter at that rate, so it blurred neighbouring letters together. Smoothing the source alone gave CER 0.298.
- **What v2 changes:**
  1. It first **stretches** each source to the authored letter rate.
  2. It then smooths to a **measured** smoothness statistic of the authored motion: a jerk ratio, not a per-frame step.
  3. It **separates** stretching from smoothing with two arms.

All definitions are code in `scripts/fingerspelling_v3r_supplementary.py` (`SV2`, `velocity_bandwidth`,
`authored_reference`, `stretched_hand`, `spelled_span`, `cmd_sigma_v2`, `cmd_smooth_v2`). The code and this file are
committed before the sigma is computed and before any render.

## Clips
The first 60 rt-v2 gate clips, in selection order: the same clips as v1, from 19 persons. Each is paired with its
rt-v2 render reading.

## Authored reference (measured, no render)
Over the 36 grading words at default timing, using each word's core (first letter to last letter):
- **authored letter rate:** the median of the spec's `letters_per_second`;
- **authored smoothness:** the median, over words, of the **jerk ratio**. The authored timeline is sampled directly at
  30 fps, with no resampling.

**The jerk ratio** (the registered statistic) is sqrt(mean |third difference|² / mean |first difference|²) of the hand
shape at 30 fps.
- **Hand shape:** wrist-relative points, in units of the median wrist-to-middle-MCP length.
- **Scale:** it has no units. White jitter gives sqrt(10) = 3.16; slow smooth motion approaches 0.
- **Recorded before this file:** the authored value was measured while choosing the statistic, with no source and no
  render. It came out near 1.5.
- **Statistic dropped while drafting:** a 95% velocity-power bandwidth was drafted first. On the authored motion alone
  it came out at 10.6 Hz, because quick transitions between exact holds are broadband. It does not measure the
  smoothness in question, so it was replaced before any source value was computed.

**Information only:** the velocity bandwidth, and the **hold step** (the median frame-to-frame shape change over the
slowest quarter of frames, which measures jitter while holding).

## Stretching
1. **The spelled span** of each source is measured with the frozen v2 forced alignment: from the first letter's first
   frame to the last letter's last frame. A clip v2 cannot align uses the whole clip.
2. **The source spelling hand,** as the render-transfer gate builds it, is resampled uniformly so that the span runs at
   the authored letter rate.
3. **The stretch factor** is clipped to 0.5–4. It may speed a clip up or slow it down.

## Smoothing
- **Filter:** a Gaussian along time, on the stretched hand shape and the wrist displacement.
- **Sigma rule:** the smallest sigma on the grid below whose stretched-source median jerk ratio is at or below the
  authored median jerk ratio. Sigma is in frames at 30 fps.
  - Grid: 0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8.
- **If no grid value reaches it,** the control runs at 8 and this is disclosed.
- **If the rule gives sigma 0,** arm B is arm A: it is not rendered again. The result then says that stretched real
  hands already match the authored smoothness on the registered statistic.
- **Commit order:** the `sigma-v2` output (`reports/fingerspelling_v3r_smoothness_v2_sigma.json`) is committed before
  any render.

## Arms (each rendered through the pinned selfie camera with the production path, re-extracted cleanly, read once by frozen v3)

| Arm | What it is |
|---|---|
| **A** | stretched, not smoothed |
| **B** | stretched, then smoothed |
| reference | the same clips' rt-v2 renders (not stretched, not smoothed) |

The rig-oracle readings of A and B are reported as information.

## Bounds (unchanged from smoothness-v1)

| Measure | Bound |
|---|---|
| **primary:** paired gap, B render CER − rt-v2 render CER, 97.5% upper bound of a bootstrap over persons | ≤ 0.10 |
| empty readings of B | ≤ 5% |

**Information only:**
- A − rt-v2: the effect of stretching;
- B − A: the effect of smoothing;
- the oracle readings.

## Once only
- **Start marker:** `training-runs/fingerspelling-l1-v3/render-transfer/smoothness-v2/render-started.json` is written
  before any render. It carries the SHA of this file and of the sigma file.
- **Second start:** a second start is refused. `--resume` only continues a run interrupted before its result.
- **Result:** `…/smoothness-v2/result.json`, write-once.

## Consequence
- **If v2 fails** (either bound), v3-R is **not declared** for authored letters. The work is reported and stops: v4, or
  a different grading route, comes next.
- **If v2 passes,** everything goes to the reviewer for an independent re-review before any declaration.
