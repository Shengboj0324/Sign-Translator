# Extractor-match search: which MediaPipe configuration made the 2023 competition's landmarks?

**Status:** data only. No model is trained or read. 2026-12-27 (UTC).

**Scripts:**
- `scripts/fingerspelling_extractor_match_search.py`: subset, extract, compare, report.
- `scripts/fingerspelling_extractor_variants.py`: a runner for any installed mediapipe, run in an isolated venv.
- `scripts/fingerspelling_l1_v2_parity.py`: refactored. `pair_row` and `summarise` are now functions; the output is unchanged.

**Figures:** `reports/fingerspelling_extractor_match_search.json`. It holds every configuration's summary, the floors, the 109-clip confirmation and the best configuration's rows per clip.

## Answer

**The competition's landmarks are reproduced by legacy MediaPipe Holistic with its frames' red and blue channels swapped.**
- Settings: `model_complexity=1`, video mode, smoothing on, confidences 0.5/0.5, the display rotation applied.
- The swap is the usual mistake of feeding OpenCV's BGR frame as RGB.
- Every other setting we tried keeps our extractor's behaviour. Swapping R and B alone reproduces all three things the parity diagnosis called "structural":

| Measure (40 clips, the same frame pairs) | Ours (RGB) | **Ours, BGR** | Competition copy |
|---|---|---|---|
| Spelling-hand presence (pooled) | 0.98 | **0.49** | 0.53 |
| Agreement on whether the hand is present | 0.53 | **0.78** | |
| Jitter: frame-to-frame hand-shape change | 0.030 | **0.082** | 0.083 |
| High-frequency share of hand speed | 0.24 | **0.44** | 0.45 |
| Per-joint error, wrist-relative (parity script) | 0.128 | **0.078** | |
| Wrist error, pixels | 80 | **37** | |
| Pose face points, pixels | 38 | **18** | |

**Confirmation on all 109 aligned pairs:**
- Presence 0.50 against 0.53. Agreement 0.77. Step 0.078 against 0.079.
- Per-joint 0.071 (parity) against 0.117 for the stored RGB extraction.
- On the parity script's own feature gap, the hand gap falls from 0.61 to 0.40. The parity script aligns 86 of the 109 under BGR: it needs 30 frames with the hand in both.

**Against the stop bar:**
- **Detection** within ±0.05 of the copy: **met**.
- **Jitter** similar: **met**.
- **Per-joint ≤ 0.04:** met only centroid-centred (0.031). **Not met** wrist-relative (0.078; 0.071 on 109).

**Why the per-joint bar cannot be met:** this residual is the run-to-run floor of the BGR pipeline itself.
- Two of **our own** BGR runs that differ only in build (0.10.14 or 0.10.21), input resolution (full, 1080, 720, 480) or confidence thresholds disagree with each other by:
  - per-joint 0.067–0.082;
  - 15–18 px;
  - presence agreement 0.78–0.82;
  - pose face 15–18 px.
- The copy against those same runs: 0.062–0.080, 17–20 px, agreement 0.78–0.79, pose face 16–20 px.
- The copy behaves like one more member of that family, at its edge.
- By contrast, the RGB pipeline across builds agrees to 0.009 per joint, 2.3 px and 0.98 agreement.
- The BGR input puts Holistic's hand tracking on a detection threshold. It drops and re-acquires the hand, and the tracked crop drifts, so any numerical change (build, scale, threshold) gives a different trajectory.
- Nothing can match the copy closer than about 0.07 wrist-relative. The ≤ 0.04 bar came from the agreement of two **stable** (RGB) extractions; it does not apply to an unstable one.

**Is it plausibly the competition pipeline?** Yes, up to its build.
- **What we cannot identify:**
  - **The exact 2022–23 runtime.** MediaPipe 0.9.x, 0.10.0 and 0.10.9 are no longer installable: PyPI lists 0.10.15 onwards. The model files of that time are shown to give the same output (below).
  - **The input resolution:** full, 1080, 720 and 480 are all inside the floor.
- **The face mesh:** the competition's published schema (543 landmarks, 468 of them face points) points to `refine_face_landmarks=False`. Not re-checked here: the cache keeps no face. That setting has no effect on pose or hands (bit-identical).

## Material and method

**Person:** only FSboard dev signer `0ba8`, which is competition participant 241, the diagnostic-only person. No other FSboard signer, FLEURS, G5 or held-out person was opened.

**Pairing:** as `fingerspelling_l1_v2.parity_pairs`, which gives the same counts:
- 243 candidates;
- 160 same-clip pairs;
- 109 aligned pairs.

**Search subset:** 40 of the 109, evenly spaced in name order.

**Fixed frame pairs:**
- The parity script's best offset on the stored extraction maps each competition frame to a decoded clip frame.
- The mapping is a constant offset: a nearest-frame fit gives slope 1.00. The competition's sequences are the same 30 fps frames; they start later than the annotation window.
- So every configuration is compared on the same frame pairs.
- Re-checked on the pose face points with the BGR run: the best offset is 0 on 24 of 40 clips and within ±4 on 37. On the other 3 (+21, −37, −14) the copy is probably another cut or a pose failure; they are kept, so they count against every configuration alike.

**Each configuration:**
- It re-extracts the 40 whole clips, as the stored extraction did.
- It is compared with the copies on these measures:
  - **Fixed frame pairs:**
    - presence, on the copy's slot;
    - agreement;
    - per-joint error: wrist-relative, centroid-centred, and after a similarity fit;
    - raw image error in pixels of the 1836 × 3264 portrait frame;
    - the wrist's error;
    - pose face-point and shoulder error;
    - jitter: the frame-to-frame step of the hand shape, and the share of hand speed above 5 Hz.
  - **Free offset:** the parity script's own diagnosis (`pair_row`).

**Floors:**
- `compare --as-source B` puts our run B in the copy's place, on the same frames.
- That measures how far two of our own runs are from each other.

**Sanity check:** our re-run reproduces the stored extraction to float16 precision: agreement 1.000, 0.4 px.

**Videos:** 3264 × 1836 H.264 (`yuvj420p`) at 30 fps, with a 90° display rotation. Both decoders (PyAV, `cv2`) give identical frames.

## Every configuration (40 clips; quantile medians over clips; presence pooled over frames)

Per-joint wrist-relative is `per_joint_mean_of_joint_medians` from the parity script, in features_v2 hand units. The centred, pixel and step columns are fixed-pair medians.

| Config | What changes (from ours) | Hand presence ours / copy | Agreement | Per-joint, wrist-rel. | Per-joint, centred | Image error px | Wrist px | Pose face px | Step ours / copy | HF ours / copy |
|---|---|---|---|---|---|---|---|---|---|---|
| `stored` | Stored extraction (reference) | 0.98 / 0.53 | 0.53 | 0.128 | 0.040 | 25.7 | 80.3 | 37.5 | 0.030 / 0.083 | 0.24 / 0.45 |
| `v01014_c1_base` | Ours re-run (0.10.14, c1, video, RGB) | 0.98 / 0.53 | 0.53 | 0.128 | 0.040 | 25.7 | 80.0 | 37.6 | 0.030 / 0.083 | 0.24 / 0.45 |
| `v01014_c1_static` | static_image_mode on | 0.96 / 0.53 | 0.53 | 0.122 | 0.043 | 26.1 | 72.1 | 40.2 | 0.038 / 0.083 | 0.32 / 0.45 |
| `v01014_c1_nosmooth` | smooth_landmarks off | 0.98 / 0.53 | 0.53 | 0.128 | 0.039 | 25.7 | 82.4 | 38.8 | 0.030 / 0.083 | 0.25 / 0.45 |
| `v01014_c1_norefine` | refine_face_landmarks off | 0.98 / 0.53 | 0.53 | 0.128 | 0.040 | 25.7 | 80.0 | 37.6 | 0.030 / 0.083 | 0.24 / 0.45 |
| `v01014_c0` | model_complexity 0 | 0.95 / 0.53 | 0.54 | 0.128 | 0.040 | 25.9 | 77.7 | 45.0 | 0.031 / 0.083 | 0.25 / 0.45 |
| `v01014_c2` | model_complexity 2 | 0.98 / 0.53 | 0.53 | 0.130 | 0.040 | 25.8 | 79.4 | 40.0 | 0.028 / 0.083 | 0.23 / 0.45 |
| `v01014_c1_s720` | short side 720 | 0.98 / 0.53 | 0.53 | 0.129 | 0.039 | 25.4 | 81.0 | 39.0 | 0.029 / 0.083 | 0.25 / 0.45 |
| `v01014_c1_s480` | short side 480 | 0.99 / 0.53 | 0.53 | 0.126 | 0.038 | 25.5 | 80.1 | 37.7 | 0.029 / 0.083 | 0.24 / 0.45 |
| `v01014_c1_landscape` | landscape frame, landmarks rotated back | 0.98 / 0.53 | 0.53 | 0.128 | 0.039 | 25.7 | 82.9 | 37.4 | 0.031 / 0.083 | 0.24 / 0.45 |
| `v01021_c1_rgb` | mediapipe 0.10.21 | 0.98 / 0.53 | 0.54 | 0.130 | 0.039 | 26.0 | 81.0 | 37.3 | 0.029 / 0.083 | 0.23 / 0.45 |
| `v01014_hands_c1_rgb` | Hands solution only (pose from the re-run) | 1.00 / 0.53 | 0.53 | 0.131 | 0.040 | 26.2 | 81.3 | 37.6 | 0.029 / 0.083 | 0.24 / 0.45 |
| `v150_tasks_hand_rgb` | Tasks HandLandmarker 1.5.0 | 1.00 / 0.53 | 0.53 | 0.130 | 0.040 | 26.2 | 81.0 | 37.6 | 0.027 / 0.083 | 0.23 / 0.45 |
| `v150_tasks_holistic_rgb` | Tasks HolisticLandmarker 1.5.0 | 0.96 / 0.53 | 0.54 | 0.124 | 0.040 | 25.5 | 77.8 | 45.1 | 0.032 / 0.083 | 0.27 / 0.45 |
| `v01014_c1_bgr` | **BGR** (R and B swapped) | 0.49 / 0.53 | 0.78 | 0.078 | 0.031 | 17.9 | 37.5 | 17.7 | 0.082 / 0.083 | 0.43 / 0.45 |
| `v01014_c1_bgr_cv2` | BGR, cv2.VideoCapture decoding | 0.49 / 0.53 | 0.78 | 0.078 | 0.031 | 17.9 | 37.5 | 17.7 | 0.082 / 0.083 | 0.43 / 0.45 |
| `v01014m091_c1_bgr` | BGR, v0.9.1-pinned model files | 0.49 / 0.53 | 0.78 | 0.078 | 0.031 | 17.9 | 37.5 | 17.7 | 0.082 / 0.083 | 0.43 / 0.45 |
| `v01015_c1_bgr` | BGR, mediapipe 0.10.15 | 0.49 / 0.53 | 0.78 | 0.078 | 0.031 | 17.9 | 37.5 | 17.7 | 0.082 / 0.083 | 0.43 / 0.45 |
| `v01021_c1_bgr` | BGR, mediapipe 0.10.21 | 0.51 / 0.53 | 0.78 | 0.077 | 0.032 | 19.5 | 41.3 | 16.6 | 0.087 / 0.083 | 0.46 / 0.45 |
| `v01014_c1_bgr_s1080` | BGR, short side 1080 | 0.53 / 0.53 | 0.79 | 0.080 | 0.033 | 18.2 | 42.6 | 18.5 | 0.082 / 0.083 | 0.42 / 0.45 |
| `v01014_c1_bgr_s720` | BGR, short side 720 | 0.52 / 0.53 | 0.79 | 0.074 | 0.035 | 19.3 | 42.1 | 17.8 | 0.078 / 0.083 | 0.42 / 0.45 |
| `v01014_c1_bgr_s480` | BGR, short side 480 | 0.54 / 0.53 | 0.78 | 0.075 | 0.029 | 17.0 | 37.5 | 19.7 | 0.074 / 0.083 | 0.44 / 0.45 |
| `v01014_c1_bgr_conf03` | BGR, confidences 0.3/0.3 | 0.48 / 0.53 | 0.78 | 0.070 | 0.030 | 16.9 | 34.9 | 15.8 | 0.084 / 0.083 | 0.44 / 0.45 |
| `v01014_c1_bgr_conf07` | BGR, confidences 0.7/0.7 | 0.45 / 0.53 | 0.78 | 0.062 | 0.030 | 17.2 | 35.6 | 18.0 | 0.081 / 0.083 | 0.46 / 0.45 |
| `v01014_c1_bgr_nosmooth` | BGR, smoothing off | 0.49 / 0.53 | 0.78 | 0.081 | 0.035 | 19.9 | 42.6 | 24.0 | 0.092 / 0.083 | 0.42 / 0.45 |
| `v01014_c0_bgr` | BGR, complexity 0 | 0.21 / 0.53 | 0.58 | 0.113 | 0.050 | 25.6 | 55.6 | 52.3 | 0.087 / 0.083 | 0.51 / 0.45 |
| `v01014_c2_bgr` | BGR, complexity 2 | 0.54 / 0.53 | 0.69 | 0.098 | 0.037 | 21.4 | 53.7 | 46.6 | 0.053 / 0.083 | 0.41 / 0.45 |
| `v01014_c1_bgr_static` | BGR, static_image_mode on | 0.10 / 0.53 | 0.51 | 0.152 | 0.075 | 32.4 | 112.0 | 50.1 | 0.124 / 0.083 | 0.50 / 0.45 |
| `v01014_c1_bgr_startcomp` | BGR, graph started on the copy's first frame | 0.25 / 0.53 | 0.62 | 0.073 | 0.041 | 24.0 | 55.5 | 48.7 | 0.110 / 0.083 | 0.39 / 0.45 |
| `v01014_hands_c1_bgr` | BGR, Hands solution only | 0.26 / 0.53 | 0.60 | 0.066 | 0.013 | 9.5 | 18.4 | 37.6 | 0.031 / 0.083 | 0.29 / 0.45 |
| `v150_tasks_hand_bgr` | BGR, Tasks HandLandmarker | 0.26 / 0.53 | 0.60 | 0.067 | 0.013 | 9.6 | 21.0 | 37.6 | 0.033 / 0.083 | 0.28 / 0.45 |
| `v150_tasks_holistic_bgr` | BGR, Tasks HolisticLandmarker | 0.19 / 0.53 | 0.57 | 0.112 | 0.055 | 26.7 | 59.5 | 55.3 | 0.090 / 0.083 | 0.50 / 0.45 |

## Floors: our own runs against each other (40 clips, the same frame pairs)

| Our run A, with our run B in the copy's place | Presence A / B | Agreement | Per-joint, wrist-rel. | Per-joint, centred | Image error px | Wrist px | Pose face px |
|---|---|---|---|---|---|---|---|
| `v01014_c1_base` against `stored` | 0.98 / 0.98 | 1.00 | 0.005 | 0.001 | 0.4 | 0.4 | 0.3 |
| `v01014_c1_base` against `v01014_c1_bgr` | 0.98 / 0.49 | 0.50 | 0.126 | 0.038 | 25.6 | 77.5 | 36.4 |
| `v01014_c1_bgr_conf03` against `v01014_c1_bgr` | 0.48 / 0.49 | 0.80 | 0.071 | 0.032 | 18.2 | 37.3 | 17.3 |
| `v01014_c1_bgr_conf07` against `v01014_c1_bgr` | 0.45 / 0.49 | 0.79 | 0.067 | 0.027 | 15.1 | 36.5 | 17.0 |
| `v01014_c1_bgr_s1080` against `v01014_c1_bgr` | 0.53 / 0.49 | 0.80 | 0.077 | 0.030 | 16.6 | 41.2 | 16.2 |
| `v01014_c1_bgr_s480` against `v01014_c1_bgr` | 0.54 / 0.49 | 0.80 | 0.078 | 0.029 | 16.9 | 41.0 | 17.8 |
| `v01014_c1_bgr_s480` against `v01014_c1_bgr_s720` | 0.54 / 0.52 | 0.81 | 0.072 | 0.027 | 15.9 | 35.0 | 16.3 |
| `v01014_c1_bgr_s720` against `v01014_c1_bgr` | 0.52 / 0.49 | 0.80 | 0.082 | 0.029 | 18.0 | 39.5 | 17.1 |
| `v01014_c1_bgr_s720` against `v01014_c1_bgr_s1080` | 0.52 / 0.53 | 0.82 | 0.073 | 0.029 | 17.7 | 41.4 | 16.5 |
| `v01021_c1_bgr` against `v01014_c1_bgr` | 0.51 / 0.49 | 0.82 | 0.072 | 0.030 | 17.0 | 36.8 | 15.3 |
| `v01021_c1_bgr` against `v01014_c1_bgr_s1080` | 0.50 / 0.53 | 0.79 | 0.077 | 0.033 | 18.3 | 38.7 | 17.5 |
| `v01021_c1_bgr` against `v01014_c1_bgr_s720` | 0.51 / 0.52 | 0.78 | 0.075 | 0.032 | 17.9 | 40.6 | 16.4 |
| `v01021_c1_rgb` against `v01014_c1_base` | 0.98 / 0.98 | 0.98 | 0.009 | 0.003 | 2.3 | 2.4 | 10.9 |

**Members against members:** the 10 BGR pairs above. **Copy against members:** the 7 BGR c1 rows of the main table (BGR; confidences 0.3 and 0.7; 1080, 720, 480; 0.10.21):

| Measure | Members against members | Copy against members | RGB across builds |
|---|---|---|---|
| Presence agreement | 0.78–0.82 | 0.78–0.79 | 0.98 |
| Per-joint, wrist-relative | 0.067–0.082 | 0.062–0.080 | 0.009 |
| Per-joint, centred | 0.027–0.033 | 0.029–0.035 | 0.003 |
| Image error, px | 15.1–18.3 | 16.9–19.5 | 2.3 |
| Wrist, px | 35–41 | 35–43 | 2.4 |
| Pose face points, px | 15.3–17.8 | 15.8–19.7 | 10.9 |

## What was ruled out, and how

**Model files of 2022 to early 2023:**
- `third_party/external_files.bzl` at tags v0.8.11 to v0.10.21 pins byte-identical `hand_landmark_full`, `hand_recrop` and `pose_landmark_full`.
- `pose_detection`, `pose_landmark_lite` and the face models changed in v0.9.3.0 (March 2023).
- We fetched the v0.9.1-pinned files from `storage.googleapis.com/mediapipe-assets` (SHA-256 checked against the pins) and swapped them into the 0.10.14 runtime.
- The runtime loads them: removing a file makes the graph fail. Yet the output is **bit-identical** on 9,970 frames.
- 0.10.15 is also bit-identical to 0.10.14. 0.10.21 differs slightly: 1,493 frames change presence under BGR. RGB stays near-identical.

**RGB settings:**
- Tried: complexity 0, 1, 2; static or video mode; smoothing; refinement; 720 or 480 short side; the landscape frame with landmarks rotated back; 0.10.21; Hands only; the Tasks HandLandmarker and HolisticLandmarker (1.5.0).
- All keep presence 0.95–1.00, agreement about 0.53, per-joint 0.12–0.13, the wrist 72–83 px off and step 0.03.
- **None explains the copy.**

**BGR with other settings:**

| Setting | Detection | Other measures |
|---|---|---|
| Static mode | 0.10 | 112 px wrist |
| Complexity 0 | 0.21 | |
| Complexity 2 | 0.54 | Agreement 0.69, pose face 47 px |
| No smoothing | Unchanged | Pose face 24 px |
| Graph started fresh on the copy's first frame | 0.25 | Agreement 0.62 |

So the copy's graph ran from earlier in the recording, not from the copy's first frame.

**Hands only, legacy or Tasks, BGR:**
- Wrong presence: the hand is found on 0.26 of frames, against the copy's 0.53.
- No pose, and the competition schema is Holistic's.
- On the frames all pipelines hold the hand, its shape is closer (10.0 px against 12.8 for Holistic BGR), but that is mostly selection of easy frames.

**What the BGR finding explains in the earlier diagnosis** (`reports/fingerspelling_l1_v2_parity_diagnosis.md`):
- Detection sparsity 0.55 against 0.90.
- The copy's extra jitter.
- The displaced wrist: in the copy it sits about 0.1 wrist-to-MCP9 lengths up the palm. "Anchoring" doubled the per-joint error because of it.
- All three are one cause: the colour order of the copy's input.

**What predicts where the copy misses the hand** (RGB reference): the hand close to the left image edge (presence 0.33 in the lowest quintile of the hand's left edge against 0.76 in the highest). Hand speed predicts nothing.

## Consequences (for the coordinator; nothing adopted here)

**Matching the extractor is now possible.** Running our read path with R and B swapped (0.10.14, c1, video) reproduces the training source's detection rate, jitter and wrist placement, to within its own floor.
- This turns the G0 question from "transfer from a sparser, noisier source" into a like-for-like read.
- But it is a deliberately degraded extraction. Whether L1 v2 should read through it, and what it does to renders, is a design decision. It needs the usual declaration and review.

**The per-joint bar (≤ 0.04) should not be used as stated for this source.**
- The copy's own pipeline cannot reproduce itself below about 0.07 wrist-relative.
- Centroid-centred (0.03) or presence and jitter are the reproducible measures.

**Limits:**
- 0ba8 only, 40 clips, with 109 for the best configuration.
- The 2022–23 runtime build itself is untested: not installable.
- GPU inference (on-device or server) is untested.

## Reproduce

```
WORK=<scratch>/w
fingerspelling_extractor_match_search.py subset --config configs/fingerspelling/l1_v2_draft.json --work $WORK --clips 40
fingerspelling_extractor_match_search.py extract --work $WORK --name v01014_c1_bgr \
    --python <venv with mediapipe 0.10.14>/bin/python --variant '{"colour": "bgr"}' --workers 4
fingerspelling_extractor_match_search.py compare --work $WORK --name v01014_c1_bgr
fingerspelling_extractor_match_search.py compare --work $WORK --name v01021_c1_bgr --as-source v01014_c1_bgr --tag floor-v01014_c1_bgr
fingerspelling_extractor_match_search.py report --work $WORK --out FILE.json
```

**Venvs:** separate, under the scratchpad. 0.10.14 is a copy of `~/.venvs/semlex-legacy-mp`. 0.10.15, 0.10.21 and 1.5.0 are from PyPI. Complexity 0 and 2 and the Tasks models were downloaded from Google's model storage into the scratch venvs only.

**Mac limits:** nice; 1 BLAS/OMP thread; 4 workers (≤ 6 processes); about 0.5 GB per worker (measured peak); ≥ 43 GB free. The local video copies were deleted after use.
