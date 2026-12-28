# Avatar hand transfer: which step merges the handshapes (development, 2026-12-28)

**Data:** development only.
- **Crops:** 2,891 isolated-letter crops from 200 rt-v1 and rt-v2 gate clips (60 persons).
- **Crop method:** every letter token, cut at its v2-aligned span, kept only where the source window has the hand on
  at least 85% of frames.
- **Reading:** frozen v3, on hand shapes placed at the source's own wrist and size. Nothing was rendered. The rig
  oracle tracks the render closely (RT: 0.095 against 0.099).
- **Code:** `scripts/hand_transfer_diag.py`, `signtranslator/avatar_render/hand_transfer.py`.
- **Results:** `reports/hand_transfer_diag_*.json`.

## Steps, and where each merge appears

| Stage | Letter accuracy | S→A | E→N | E→O | T→A | D→L | R→U | Y→I |
|---|---|---|---|---|---|---|---|---|
| S0 source | 0.935 | 3 | 0 | 3 | 1 | 0 | 4 | 7 |
| S1 rig proportions, source directions | 0.888 | 4 | 8 | 21 | 1 | 4 | 9 | 15 |
| S2 canonical skeleton (state FK; not used for rendering) | 0.773 | 11 | 1 | 18 | 17 | 49 | 21 | 9 |
| **S3 rig, production** | **0.781** | **24** | **23** | **83** | 5 | 17 | 29 | 14 |
| S3 without collision correction | 0.781 | identical | | | | | | |
| S1's directions on the RIG palm | 0.793 | 18 | 21 | 73 | 4 | 14 | 38 | 12 |
| S3's directions on the SOURCE palm (2D graft) | 0.868 | 5 | 9 | 35 | 1 | 6 | 8 | 12 |
| S3 with only the source thumb base (point 1) | 0.824 | 4 | 3 | 37 | 2 | 19 | 20 | 20 |

**The retarget transfers bone directions exactly.**
- The swing IK's directions reproduce on the rig to 3e-15 (`features_from_canonical` against the landmarks).
- The collision correction changes nothing.
- The retarget applies no finger joint limits.
- The MediaPipe-to-rig joint mapping is right: CMC, MCP, IP/PIP and DIP map to bone heads. Only the tip is a fixed
  0.2 dm along the last bone.

**The merges come from the rigid palm.**
- The rig hangs correct directions on fixed base points.
- MediaPipe's base points move with the handshape:
  - the thumb base (point 1) sits lower and shifts as the thumb opposes: palm-frame y is 0.10 for the sources against
    0.28 on the rig;
  - the knuckle line is wider and arches.
- **The thumb base alone causes S→A, E→N, M/O→N, T→A and half of E→O.** Grafting only the source's point 1 removes
  them.
- **The finger knuckles (5, 13, 17) cause D→L and R→U.**
- **Proportions:** the rig's bone lengths cost about 0.05 and cause Y→I and part of E→O (S1).

## Candidate fix: palm-offset compensation (option; off by default; no pinned file touched)

**How it works:**
- A ridge model predicts the palm-frame offsets of points 1, 5, 13 and 17 from what a state carries: the palm-frame
  directions of the thumb's three bones and each finger's first bone.
  - **Fitted on:** the 14 diagnostic persons only, 24,586 frames.
  - **Held-out-person R²:** 0.40.
- On the rig, `compensate_palm` then rotates:
  - the thumb metacarpal (from the anatomical CMC), so the thumb MCP lands at the predicted base plus the metacarpal
    along 1→2;
  - and/or the finger metacarpals, so the knuckles land where predicted.
- **Every finger bone keeps its world rotation**, so the transferred directions are untouched (tested).

| Variant | Accuracy | S→A | E→N | E→O | T→A | D→L | R→U | Y→I |
|---|---|---|---|---|---|---|---|---|
| production | 0.781 | 24 | 23 | 83 | 5 | 17 | 29 | 14 |
| **thumb base only (best)** | **0.829** | 1 | 1 | 39 | 1 | 15 | 23 | 23 |
| thumb + knuckles | 0.796 | 0 | 1 | 27 | 1 | 3 | 10 | 29 |
| thumb + knuckles, source's true offsets (upper bound) | 0.805 | 1 | 0 | 30 | 1 | 4 | 14 | 21 |

**Effect of the thumb-only fix, per letter (accuracy / precision):**

| Letter | Production | Thumb fix |
|---|---|---|
| E | 0.47 / 0.96 | **0.77** / 0.95 |
| S | 0.79 / 0.90 | **0.92** / 0.88 |
| A | 0.96 / 0.81 | 0.86 / **0.96** |
| N | 0.90 / 0.80 | 0.89 / **0.94** |
| M | 0.82 / 0.52 | 0.80 / **0.83** |
| O | 0.82 / 0.66 | 0.86 / 0.77 |
| D | 0.31 | 0.44 |
| T | 0.88 | **0.81** |
| Y | 0.67 | **0.58** |
| K | 0.85 | **0.76** |

- **It costs** T, Y and K, and A loses 0.10 accuracy while gaining precision.
- **The knuckle part** fixes D→L and R→U but spreads U into V/W: U drops to 0.29, and V/W precision to 0.3–0.5.
  It stays off.

**Open:**
- Y→I (proportions: the pinky and thumb lengths).
- D: 0.44 even after the fix.
- A, T and Y regress.
- A thumb-tip-aware variant, aiming the thumb chain at predicted positions rather than only its base, is the next
  thing to try.

## Generated signing (RC0 v4, the 10 demo states)

**Measure:** the 3D distance from each rig fingertip to where the state's rotations put it on a MediaPipe-like palm
(the palm model's offsets with rig bone lengths), in wrist-to-middle-MCP units. No reading is involved.

| Group | Thumb tip, production (median / p90) | Thumb tip, thumb fix |
|---|---|---|
| RC0 v4 generated | 0.178 / 0.228 | 0.054 |
| real development clips (rt-v2, 40) | 0.184 / 0.223 | 0.038 |

The generated states carry the same thumb displacement as the real clips, where it produces S→A and E/M/O→N. Viewers
of generated words very likely see the same merges.

## Held-out population for a later declared transfer test (not read)

`reports/hand_transfer_test_population.json`:

| Population | Persons | Clips | Status | Licence |
|---|---|---|---|---|
| **Route A test persons** | 11 | 10,304 (6,495 with ≥ 3 letters and 1.5–8 s) | never trained on by v3 or used in transfer work; read once at source level by v3's G1 | Kaggle competition data, CC BY 4.0 under the competition rules (private, no raw redistribution, attribute Google) |
| **FSboard train signers absent from the competition** | 2 usable (e2ca, fa10); b16e has 9 clips | 1,736 fingerspelling clips | never used; need video download and our extraction, as in G0 | FSboard, CC BY 4.0 |

**Not usable:**
- The competition's supplemental set: already in our cache, and its participants are among the 117.
- The 94 Route A train persons: all now used.
- The Route A dev persons: used for v3 model selection.
- The 5 excluded persons: mapped to FSboard validation/test or parity.

## Proposed declared transfer test

Bounds to be committed before any read.

- **Data:**
  - 300 clips from the 11 Route A test persons, salted, with the rt-v2 eligibility rule (hand present on at least 85%
    of frames, at least 3 letters, 1.5–8 s);
  - optionally 150 more from e2ca and fa10.
- **Arms:** production against the frozen candidate (thumb-base compensation, model SHA pinned). Both are rendered
  through the pinned selfie camera with `--workers 4`.
- **Reading:** isolated-letter crops, as in the confirmatory read, read by frozen v3.

**Bounds:**

| Code | Measure | Bound |
|---|---|---|
| T1 | paired render-crop accuracy gain, fix − production; bootstrap over persons | 97.5% lower bound ≥ +0.02 |
| T2 | thumb merges (S→A + E→N + M→N + O→N + T→A), fix / production | ratio ≤ 0.5; bootstrap upper bound ≤ 0.65 |
| T3 | no harm: every letter with ≥ 20 crops | fix accuracy ≥ production − 0.05 |
| T4 | render-path precision of A, N, O and M under the fix | ≥ 0.85 |

**On development data, the current candidate passes T1 and T2 but would fail T3 for A, T, Y and K.** It should be
improved first.

**Cost:** Mac only, $0. Two arms of 300 clips at about 25 s per clip with 4 workers is about 4–5 hours. The FSboard
add-on needs about 1,700 videos fetched (about 15 GB, streamed to private R2) and extracted, roughly 3 more hours.
