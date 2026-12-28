# Render-transfer gate rt-v2: a fresh draw, thresholds unchanged, fixed before any rt-v2 render or read

**Written:** 2026-12-28, before any rt-v2 clip was rendered or read.

**What changed from rt-v1** (`reports/fingerspelling_render_transfer_gate.md`; rt-v1 failed RT-gap with an upper
bound of 0.1526 against 0.15), and only this:
- **A new draw:**
  - salt `l1v3r-transfer-v2:`;
  - competition cache shards 00020–00059;
  - **only the 36 persons the committed split leaves to rt-v2:** `reports/fingerspelling_render_transfer_persons_v2.json`,
    commit 791f012. None are rt-v1's 44 persons, and none are the 14 diagnostic persons.
- **Source-quality rule:** the spelling hand must be present on **at least 85% of frames** (rt-v1: 50%).
  - **Why, from the decomposition on the 14 diagnostic persons only** (`reports/fingerspelling_render_transfer_diag.json`;
    rig oracle without rendering, same face and wrist, 150 clips):
    - Rig-oracle CER is 0.70 for clips with presence below 0.6, 0.37 for presence 0.6–0.8, and 0.17 at 0.8 or more.
    - With the hand masked on the source's missing frames, the same groups read at 0.31, 0.22 and 0.15.
    - So filling the swapped style's missing frames carries most of the loss.
  - **Filling them by nearest frame instead of linearly does not help** (80 diagnostic clips: 0.403 against 0.407).
  - **Graded renders have no missing frames,** so this rule matches the grading use.
- **Selected:** 200 clips from 28 persons (`reports/fingerspelling_render_transfer_selection_v2.json`).

**Unchanged:**
- **The camera:** commit e372bea, `reports/fingerspelling_selfie_camera.json`.
- **The render path:** production fill, filter, retarget, correction; the real hand on the authored spelling placement;
  linear gap fill.
- **The frozen v3 checkpoint** (SHA `6ff25828…`) and the clean extractor.
- **The three readings.**
- **The thresholds:**

| Code | Measure | Bound |
|---|---|---|
| RT-n | clips rendered, extracted and read | ≥ 180 of 200 |
| RT-abs | L2 letters-only CER: 97.5% upper bound of a bootstrap over persons | ≤ 0.25 |
| RT-gap | paired gap L2 − L0: 97.5% upper bound of a bootstrap over persons | ≤ 0.15 |
| RT-silence | share of clips with an empty L2 reading | ≤ 0.05 |

**Read once.** If rt-v2 fails, no threshold moves.

**Remaining known loss on clean clips:**
- Source to proportion-only (the avatar's bone proportions): +0.03.
- Swing IK and rig, with the hand masked: up to +0.11 on the diagnostic persons.
- Removing it needs a rig-direct hand fit, which is not done.
