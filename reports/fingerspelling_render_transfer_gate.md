# Render-transfer gate (RT) for instrument L1 v3-R: thresholds fixed before any gate read

**Written:** 2026-12-27, before any of the gate's clips was rendered or read. These thresholds are `GATE` in
`scripts/fingerspelling_render_transfer.py`, equal to this file. The selection rule and the 200 gate clips
(`reports/fingerspelling_render_transfer_selection.json`) were committed first. The camera
(`reports/fingerspelling_selfie_camera.json`) is calibrated on 8 separate calibration clips only, and is committed
before the gate is rendered.

## What is read

**Clips:** 200 Route A TRAIN-split competition clips, 44 persons. They are chosen by a fixed hash rank among:
- clips of cache shards 00000–00019;
- with at least 3 letters;
- lasting 1.5–8 s;
- with spelling-hand presence ≥ 0.5.

**Render path for each clip:**
1. The spelling hand drives the avatar's right hand. This carries:
   - its shape;
   - its orientation relative to the camera;
   - its wrist's small displacement.

   Missing frames are interpolated, and a left hand is mirrored.
2. The arm uses the authored fingerspelling placement, so the hand sits where graded words put it.
3. The production render path runs: fill, filter, retarget, collision correction.
4. EEVEE renders through the **phone-selfie camera** at 720×1280.
5. The video is encoded and re-extracted with the **clean** extractor.

**Three readings by the frozen v3 checkpoint** (`l1v3-a`, epoch 106):

| Reading | Input | What it isolates |
|---|---|---|
| L0, source | the clip's own landmarks | reference |
| L1, rig oracle | the rig's posed hand joints projected through the camera | retargeting loss |
| L2, render | the re-extracted render | the grading path; L1 to L2 is the render-and-extraction loss |

## Gate (all must hold; `cmd_read` applies them mechanically)

| Code | Measure | Bound |
|---|---|---|
| RT-n | clips rendered, extracted and read | ≥ 180 of 200 |
| RT-abs | L2 letters-only CER: 97.5% upper bound of a bootstrap over persons | ≤ 0.25 (G1's in-domain bound) |
| RT-gap | paired gap L2 − L0 (same clips): 97.5% upper bound of a bootstrap over persons | ≤ 0.15 |
| RT-silence | share of clips with an empty L2 reading | ≤ 0.05 |

**Report only, no verdict:**
- L1 (rig oracle) CER and its gap;
- the per-joint hand-shape error (canonical shapes, hand units), source against render and source against oracle;
- the render's hand presence;
- v2's three readings;
- per-person CERs.

## Disclosures

- **The clips are training clips:** v3 learned them, so L0 is near zero. The gap measures what the avatar path loses,
  not reading of unseen people. This is chosen on purpose, because the gate isolates the render domain. Unseen-person
  reading is G1 and GI's job.
- **The speed is the source's own** (about 5–7 letters/s), faster than the authored scope (2.4–4.5). This is the
  harder case for the motion filter.
- **The interpolation over the source's missing hand frames** (about 40% missing in the swapped style) can invent
  in-between shapes. This loss is in L1 as well as L2.
