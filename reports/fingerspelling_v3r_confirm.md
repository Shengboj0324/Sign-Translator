# L1 v3-R confirmatory read on rt-v1's renders: pre-registered before any read (2026-12-28)

**Why.** On the render path the reader emits N, I, G, A and T for other letters.
- **Seen in GI-R and GI-R2:**
  - N was correct for only 12 of 29 crops labelled N: the true letters were M 8 times, E 3, K 3 and O 2.
  - I was correct for 7 of 17: the true letter was Y 5 times.
  - G was correct for 13 of 19: the true letter was P 6 times.
  - A was correct for 15 of 22, and T for 15 of 20.
- **Why those reads cannot settle it:** the 15 graded letters were chosen on GI-R and GI-R2's own data, and GI-R
  failed its gate.
- **What this read does:** it confirms or removes them on crops never read before.

**Material:** the existing rt-v1 renders, read with frozen v3. Nothing new is rendered.
- 200 gate clips from 44 persons. These persons are not in rt-v2, GI-R, GI-R2 or the diagnostic set.
- The renders were read once whole, by the RT gate, but have **never been crop-read**.

**Crops** (code: `cmd_confirm` in `scripts/fingerspelling_v3r_gaps.py`, `CONFIRM`):
- **Clips:** v2 forced alignment on each clip's source, as GI-R does. A clip whose v2 reading has CER above 0.2 is
  skipped.
- **Every letter token** of every clip is cropped, not one per clip as in GI-R. This gives enough crops to measure
  precision.
- **Each crop:**
  - the token's neighbour-safe limits with 3–10 frames of margin, seeded with 20261230;
  - the same window cut from the source and from the render's clean extraction;
  - both read with v3; the letters-only reading is compared with the letter.
- **Scope filter, the same as rt-v2's:** a crop is skipped when its source window has the spelling hand on fewer than
  85% of its frames. rt-v1's sources were drawn at presence ≥ 0.5, so their gaps were interpolated before rendering.
  This filter keeps such gaps from being charged to the render path. It is fixed before the read.

**Measures per letter, over ALL crops including ungraded letters:**

| Measure | Definition |
|---|---|
| crops | crops of that letter |
| render accuracy | share of those crops whose render reading is exactly that letter |
| Wilson lower bound | the 95% Wilson lower bound (z = 1.96) on render accuracy |
| render-path precision | of all crops whose render reading is exactly that one letter, the share truly that letter |

The person count is reported as well.

**Final graded-letter rule (fixed now):** each of the 15 currently graded letters (A B C F G H I L N S T V W Y Z)
stays graded only if, on these confirmatory crops, all four hold:
- at least **8 crops**;
- render accuracy **at least 0.70**;
- a **Wilson lower bound of at least 0.60**;
- render-path precision **at least 0.80**.

Otherwise it becomes **NO GRADE (low accuracy / low specificity, confirmatory read)** and is report-only.

**After the read:**
- **No reinstatement:** ungraded letters stay ungraded whatever they score.
- **Earlier reads:** precision and Wilson bounds from GI-R and GI-R2 are reported as well. The confirmatory read
  decides.
- **Stop condition:** if fewer than **8** letters stay graded, the work is reported and stops.
- **Once only:** a once-only start marker
  (`training-runs/fingerspelling-l1-v3/render-transfer/confirm-rt-v1/read-started.json`) is written before the read.
  The result is write-once.
