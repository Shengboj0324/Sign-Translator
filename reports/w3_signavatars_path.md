# W3 preparation: a third hand path from SignAvatars' SMPL-X hands (2026-12-20, 09:48 UTC)

Build and test only. No instrument read ran, no rule is declared, nothing trains, and no target moves. It ran on the Mac only: no pod, nothing written to R2, nothing pushed or merged. Processes ran under `nice` with one BLAS thread, at most 4 at a time. No How2Sign test-partition file was read, no c00 file and nothing of C20. The repo was at `78d8af4`.

**Licences.** SignAvatars is CC BY-NC-SA 4.0, research only. The SMPL-X v1.1 model is non-commercial, with no redistribution. Both were read from the project's private R2 copies into local scratch only. No SignAvatars array, no SMPL-X array and no converted state is in the repo. The tests use a toy model with SMPL-X's tree. One test reads the real files, and it runs only where two environment variables name local copies.

**Scratch:** `/private/tmp/claude-501/s/211360666117/scratchpad/w3/`.
- `raw/sa/`: 500 SignAvatars pickles, 269 MB, as bytes with their SHA-256 in `index.json`. Never unpickled.
- `raw/mono/` and `raw/tv/`: the 500 monocular and two-view states, each hash-checked against its pinned record.
- `smplx/`: the SMPL-X v1.1 NPZ files. Neutral is sha256 `376021446ddc…`.
- `states/{fingers,fingers_unsmoothed,fingers_wrist}/`: the converted D20 states, 135 MB per form.
- `out/`: per-clip rows, `summary.json` (sha `d53016234f30…`, after the second review), `perjoint.json` (`da1f230bf2c1…`), `wristlag.json` (`f2b71ea0b5e2…`), and plots.

The aggregate numbers are also in `reports/w3_signavatars_summary.json`. Scripts are in `scripts/w3/`.

## Answer in short

- **Safe reader.** `signtranslator/data_engineering/safe_pickle.py` reads SignAvatars' pickles without executing them. It walks the opcodes symbolically, accepts only an explicit list of opcodes and globals, never imports a global, and builds every array itself from raw bytes. It decodes all 500 D20 files. On the one clip W1 decoded independently, its arrays are bit-identical to W1's. Pickles that would run `os.system` are refused and nothing runs, including when the command is hidden inside a torch storage's bytes. **It still needs the independent review the plan asks for before any read rests on it.**
- **Conventions, verified on all 500 clips.**
  - Columns 66–110 are the **left** hand and 111–155 the **right**.
  - Values are full axis-angle (45 per hand, not PCA) and **relative to the SMPL-X hand mean** (`flat_hand_mean=False`).
  - With these, our SMPL-X v1.1 forward kinematics of the unsmoothed fit lands on SignAvatars' own projected hand keypoints at **0.66 px (left) and 0.69 px (right)**, median of clip medians. Swapping the hands gives 6.0–6.6 px (fingertips 23–24 px), and dropping the mean gives 10.2–10.6 px (fingertips 34 px). The verified reading wins on **1000 of 1000** clip-hands against each alternative.
- **Coverage.**
  - SignAvatars' flags mark the hand valid on **97.0% (left) and 98.8% (right)** of D20's 74,646 frames. Monocular's whole-hand rates are 96.2% and 94.6%.
  - Every clip's frame count equals the monocular state's, and every index is contiguous. No frame is missing, so none had to be marked invalid for that reason.
  - 7 clips have a hand flagged on fewer than half their frames. The other paths lose those hands too: they are out of view.
- **Agreement with two-view finger flexion** (per-joint bend, 983 clip-hands, bootstrap 95% CI). **Frame sets:** the headline paired comparison uses one frame set, the 128,747 hand-frames (frames × hands) where all three paths have the whole hand. Each row of the table below uses, per clip-hand, the frames where both paths of that pair have it. The null pairs clip *i* with clip *i*+1 on their first min(T) frames.

  | Same frames for all three paths (128,747 hand-frames) | r over time with two-view |
  |---|---|
  | SignAvatars | **0.406** [0.397, 0.415] |
  | Monocular | 0.335 [0.325, 0.344] |
  | Paired difference, bootstrap by clip-hand (983) | **+0.071** [0.063, 0.078] |
  | Paired difference, bootstrap by YouTube video (187) | +0.071 [0.063, 0.080] |

  Each pair on its own shared frames:

  | | r over time | Mean abs difference | Clip-average handshape r |
  |---|---|---|---|
  | SignAvatars vs two-view | **0.402** [0.392, 0.411] | **18.2°** | 0.560 |
  | Monocular vs two-view | 0.335 [0.325, 0.345] | 20.6° | **0.703** |
  | SignAvatars vs monocular | 0.373 | 17.3° | 0.669 |
  | Mismatched-clip null (SignAvatars vs two-view; monocular vs two-view) | 0.002; −0.000 | 25.7°; 27.4° | 0.404; 0.591 |

  - **Over time,** SignAvatars follows two-view better than monocular does: **+0.071 [0.063, 0.079]** on the common frames. On each pair's own frames the paired difference is +0.067 [0.059, 0.075] in r and −2.3° in difference. The gain is larger on the left hand (+0.099) than the right (+0.035), each pair on its own frames.
  - **On clip-average handshape,** monocular sits closer to two-view: 0.70 against 0.56. Above each pair's own null, though, the two are similar: SignAvatars +0.16, monocular +0.11.
- **Two surprises the instrument read must allow for.**
  - **SignAvatars' thumb barely moves.** It moves about 1.5° over a clip, against 13–22° for the fingers, in both streams. Its thumb joints' bend varies by 0.7–1.2° (SD), against 9.5–12.6° on two-view. A converter option takes the thumb from the monocular state, so the read can separate the fingers from the thumb's absence.
  - **SignAvatars' fingers are much calmer.** Median finger speed is 53°/s per joint, against 111 on two-view and 190 on monocular. The unsmoothed stream runs at 73°/s.
- **Time.**
  - SignAvatars row *i* is video frame *i*, and so monocular frame *i*. Finger flexion peaks at lag 0 against monocular, about −0.06 frame sub-frame.
  - The monocular **body** trails SignAvatars by about **0.34 frame** on forearm-direction velocity, consistent with W1's half frame. That offset is kept and not corrected: no value is shifted or interpolated.

## 1. The safe reader

`safe_pickle.load(raw)` never calls `pickle.load`, `torch.load`, `find_class` or any constructor named by the file.

**How it reads.** `pickletools.genops`, a parser that executes nothing, yields the opcodes. A symbolic stack machine applies them.
- **Opcodes.** Only 39 are accepted: protocol 2–5 framing, memo, marks, small ints, floats, strings, bytes, tuples, lists, dicts, `STACK_GLOBAL`/`GLOBAL`, `REDUCE` and `BUILD`. `BINPERSID` is accepted only inside a torch storage record. Everything else refuses: `INST`, `OBJ`, `NEWOBJ`, the extension registry and text persistent ids among them.
- **Globals.** A global is a name on the stack and is never imported. The outer stream accepts exactly seven:
  - numpy's `_reconstruct`, under both module names;
  - `numpy.ndarray`;
  - `numpy.dtype`;
  - `torch._utils._rebuild_tensor_v2`;
  - `torch.storage._load_from_bytes`;
  - `collections.OrderedDict`.

  A torch record accepts six storage classes (Bool, Byte, Float, Double, Int, Long).
- **`REDUCE` and `BUILD`** record a call and never perform it. Afterwards, a recorded call becomes a value only in the exact shapes of a numpy array or a legacy torch tensor:
  - **Numpy array:** `_reconstruct(ndarray, (0,), b'b')` built with `(1, shape, dtype, fortran, raw)`. The dtype must be `f4`, `f8`, `i4`, `i8`, `u1` or `b1`, little-endian or byte-order free, unstructured. The byte count must equal the stated shape exactly.
  - **Legacy torch tensor:** `_rebuild_tensor_v2(_load_from_bytes(raw), offset, size, contiguous stride, flag, OrderedDict())`. The embedded legacy `torch.save` stream is walked the same way:
    - magic number 0x1950a86a20f9469cfc6c;
    - protocol 1001;
    - little-endian system info;
    - one storage persistent id;
    - exactly that storage's key;
    - then an int64 element count and the raw elements, which must end the stream.
  - **Empty `OrderedDict`:** the only other shape accepted.
- **Limits.** The memo is capped and the input is capped at 256 MB. Element counts use Python integers, so no overflow can make a wrong count match. Boolean data must be 0 or 1, and any error while building is a refusal.

**Tests** (`tests/test_de_safe_pickle.py`, 18):
- **Exact round trips:**
  - every accepted dtype, including Fortran-ordered, empty and 0-d arrays, under protocols 3 and 4;
  - legacy torch bool, float32, float64 and int64 tensors;
  - plain values.
- **No loader runs:** with `pickle.load`, `pickle.loads`, `pickle.Unpickler`, `torch.load`, `numpy.load` and `torch.storage._load_from_bytes` all patched to fail, a valid file still loads.
- **The command payload:**
  - A pickle whose `__reduce__` runs `os.system("touch …")` is refused under protocols 0–5, and the file is never created.
  - The same payload hidden as a torch storage's bytes is refused.
  - A control shows the payload is live: `pickle.loads` does create the file.
- **Accepted globals in other shapes are refused:** an object dtype, a non-empty `OrderedDict`, a bare `numpy.dtype` call, big-endian data, a structured dtype.
- **Also refused:** persistent ids outside a torch record, garbage, truncation, oversize input, a shape that disagrees with its bytes, a self-referencing object, and boolean bytes other than 0 and 1.

**On real data.** All 500 D20 pickles parse. On `1mrUTikYY-c_0-11`, all eight arrays equal W1's independent decode bit for bit.
- Fields: `left_valid` and `right_valid` (bool, legacy torch); `total_valid_index`; `2d` (T, 106, 3); `pred_2d` (T, 106, 2); `smplx` (T, 182); `unsmooth_smplx` (T, 169); `bb2img_trans`; `focal`; `princpt`; `height`; `width`.
- `read_clip` checks every shape and dtype and refuses on any difference.
- Protocol 2 numpy pickles, which go through `_codecs.encode`, and protocol 5, which goes through `_frombuffer`, are refused. Neither appears in SignAvatars.

This supersedes `scripts/third_path.py`'s 2026-11-02 stop, which found that the restricted unpickler refuses these files.

## 2. Conventions: what was verified, and how

**Model.** SMPL-X v1.1 NPZ, read with `allow_pickle=False`. Two keys are object arrays (`part2num`, `joint2num`) and are never read. The kinematic tree (`kintree_table`) is checked against SMPL-X's 55-joint parents.

**Joint order.**
- In the template, joint 20 sits at x = +0.67 m and joint 21 at −0.67 m. Joint 20 is therefore the anatomical left wrist (SMPL-X's body faces +z, so its left is +x).
- In the image, joint 20 projects onto SignAvatars' own left shoulder, elbow and wrist keypoints (layout indices 5, 7 and 64).
- Within a hand, the knuckles run across the palm in this order of z: index (−0.041), middle (−0.065), ring (−0.088), pinky (−0.104). This gives SMPL-X's order within a hand: **index, middle, pinky, ring, thumb**, three joints each from MCP to DIP. The thumb's three are CMC, MCP and IP.
- These map onto MediaPipe's 21 points (wrist; thumb CMC, MCP, IP, tip; then index, middle, ring and pinky).

**Fingertips.** These are vertices, the `smplx` package's ids (left 5361/4933/5058/5169/5286, right 8079/7669/7794/7905/8022).
- Derived independently as the vertex skinned mostly to each distal joint and farthest along its bone, 9 of the 10 match.
- The right thumb's derived vertex is 8095, 4.4 mm from 8079. Against SignAvatars' projection, 8079 lands at 0.43–0.85 px and 8095 at 1.9–2.4 px on three clips. 8079 is kept.

**Camera.** OpenCV axes: x right, y down, z forward. A joint projects as `focal * (X, Y) / Z + princpt`, directly in image pixels; `bb2img_trans` isn't needed. The pelvis lands 0.3 px from `pred_2d`. Translation is `smplx[:, 179:182]`.

**Layout and hand convention: the decisive check.** `pred_2d` is SignAvatars' projection of its **unsmoothed** fit; its hand points are 64–84 (left) and 85–105 (right). Our forward kinematics of `unsmooth_smplx`, with translation, must land on it.

| Reading of the hand columns | Left, px (fingertips) | Right, px (fingertips) |
|---|---|---|
| **66–110 left, 111–155 right, + hand mean, full axis-angle** | **0.66 (0.67)** | **0.69 (0.70)** |
| Blocks swapped | 6.05 (22.9) | 6.59 (24.2) |
| No hand mean (`flat_hand_mean=True`) | 10.21 (34.0) | 10.56 (34.7) |
| PCA coefficients, + mean (one clip) | 4.48 (14.4) | 5.84 (20.2) |

Figures are medians of clip medians over 500 clips; the PCA row is from `1mrUTikYY-c_0-11`, where the verified reading gives 0.47 and 0.97. The verified reading wins on 1000 of 1000 clip-hands against both the swap and the no-mean reading. At the 90th percentile of clips it is at 1.17 and 1.24 px, and its worst clip is 2.9 px.

`unsmooth_smplx` (169 columns) shares columns 0–158 with `smplx`. The smoothed `smplx` stream projects 1.7 and 5.5 px from `pred_2d` on the first clip, which is the smoothing.

**The same convention against our two-view states.** All 500 clips, per-joint bend over time, r with two-view on the same hand:
- **As verified:** 0.402.
- **Blocks swapped,** so a left-hand vector drives the right hand: **−0.059**.
- **Verified SignAvatars hand against two-view's other hand:** 0.193.
- **No hand mean:** 0.168, and the mean bend falls to 25.6°, against 35.4° on two-view. With the mean it is 36.6°.
- **Mismatched clips:** 0.002.

**Units.**
- SMPL-X axis-angle is in radians. Model positions are in metres, but only directions enter the finger channels, so neither scale nor shape changes them.
- The output channels are the project's 6D rotations: unitless, swing-only, zero twist.
- Each finger joint is local to its parent. A finger's first joint is local to the palm frame: x from the little-finger knuckle to the index knuckle, y toward the middle knuckle.

**Frame rate and alignment.**
- SignAvatars is at each clip's native rate: 489 clips at 24 fps, 9 at 30 and 2 at 60.
- `total_valid_index` is contiguous from 0 in 500 of 500 clips. Its length equals the monocular state's frame count in 500 of 500, and every two-view timestamp falls exactly on a monocular timestamp.
- So row *i* is video frame *i*, and monocular frame *i*, whose clock is the video's timestamps. The hands join the body by frame index.
- **Measured offsets**, as the lag of peak correlation; positive means the second trails the first:

  | Signals | Peak | Sub-frame | Clip-hands peaking at 0 |
  |---|---|---|---|
  | Finger bend: SignAvatars, monocular | 0 | −0.06 | 812 of 988 |
  | Finger bend: SignAvatars, two-view | 0 | −0.14 | |
  | Forearm-direction velocity: SignAvatars, monocular body (125 clips) | 0 | **+0.34** | |

- So the monocular body trails the video by about a third of a frame, as W1's review found, while its fingers don't trail.
- The converter shifts nothing. With the wrist option, SignAvatars' palm frame is set against a forearm that runs about a third of a frame late.

## 3. The converter

`signtranslator/data_engineering/signavatars.py`, `signavatars_state(monocular, clip, model, *, stream="smplx", wrist=False, thumb="signavatars")`. Its steps:
1. SMPL-X forward kinematics of the 55 joints and the 10 fingertip vertices. The fingertips use full skinning with pose correctives, shape and expression; betas are 0 in the default-shape zip.
2. Each hand's 21 points in MediaPipe order, mapped to the monocular path's y-up axes with `(x, y, z) → (x, −y, −z)`.
3. **The monocular path's own hand step.** `finger_rotations` is the palm frame plus `solve_chain` with `finger_joints(side)`, and a test shows it bit-identical to `video_landmarks.solve_rotations`.

So all three paths share one parameterisation and differ only in the source of the hand points.

**What the state keeps and replaces.**
- **Replaced:** `left_hand` and `right_hand`, with the same labels; frame `signavatars-smplx-camera-y-up`, convention `signavatars-smplx-fk-swing-ik-y-up-v1`, source `signavatars_how2sign_smplx` with the pickle's SHA-256.
- **Kept bit for bit:** every other channel, the clock, the timestamps and the sample id with `:signavatars` appended. That includes `body` with its wrist.
- **Values:** `observed=False` and confidence 1 where valid, as on the other video paths.

**Validity.**
- A finger joint is valid only where all three hold:
  - SignAvatars' own flag for that hand is true;
  - the frame has a SignAvatars row;
  - the swing IK is defined.
- Anything else is invalid, with zero values and zero confidence, and never guessed.
- A clip refuses rather than being aligned by guesswork when it has fewer contiguous rows than video frames, or names a frame past the end.

**Options.**
- `stream="unsmooth_smplx"`: the per-frame fit.
- `thumb="monocular"`: keeps the monocular state's three thumb joints, values and validity.
- `wrist=True`: replaces `body`'s `LeftHand`/`RightHand` with SignAvatars' palm frame relative to the monocular forearm's world frame. The forearm frame is recomposed from the stored Pelvis, Chest, upper arm and forearm. This assumes both frames are camera-aligned, as the monocular path already does. Measured on 125 clips:

  | Wrist pair | Median geodesic angle |
  |---|---|
  | SignAvatars wrist vs monocular wrist | 21.2° |
  | SignAvatars wrist vs two-view wrist | 38.2° |
  | Monocular wrist vs two-view wrist | 39.4° |

**Tests** (`tests/test_de_signavatars.py`, 27, one of them conditional):
- **Format:** reading, refusals and hash checks.
- **Pose layout:** the block layout and the hand mean.
- **Rotations:** Rodrigues against `torch.linalg.matrix_exp`.
- **Forward kinematics** of joints and fingertip vertices, against the project's independent `pose.body_model`, on a toy model with SMPL-X's tree (1e-10).
- **Point order:** MediaPipe order.
- **The hand step:** bit-identity with `solve_rotations`; and the channel equals the swing IK of the forward kinematics.
- **The state:**
  - only the finger channels change;
  - the flag marks invalid frames;
  - frames without a row are invalid, and the others carry their own row;
  - mismatched clips refuse;
  - each option does only what it states;
  - the forearm recomposition matches the solver's;
  - the archive round trip.
- **The NPZ reader:** reads only the subset it needs, and checks the tree and the hash.
- **On the real files,** where `W3_SMPLX_NPZ` and `W3_SIGNAVATARS_PKL` are set: reprojection within 2 px, and above 4 px when the blocks are swapped or the mean is dropped. It passed locally.

**The conversion run.**
- All 500 D20 clips converted, none refused. Groups: c01 177, c03 265, c05 58.
- Three forms were written to scratch: fingers, fingers unsmoothed, and fingers with the wrist.
- It takes about 0.5 s per clip for all three forms plus every measure, and 2 minutes on four processes.

## 4. Coverage

74,646 frames.

| | Left | Right |
|---|---|---|
| SignAvatars flag, share of frames | **0.970** | **0.988** |
| Converted whole hand (all 15 joints valid) | 0.970 | 0.988 |
| Monocular whole hand | 0.962 | 0.946 |
| Two-view whole hand, of its own frames | 0.921 | 0.942 |
| SignAvatars per clip: mean, p10, min | 0.971, 0.937, 0.0 | 0.989, 1.000, 0.067 |
| Clips below 0.9: SignAvatars, monocular | 41, 48 | 14, 77 |

The low clips are hands out of view. For example, `bRkUI98OdoQ_8-1` has 0 and 3 SignAvatars hand frames, 1 and 2 monocular and 0 and 0 two-view, over 45 frames. On `1mrUTikYY-c_0-11`, SignAvatars flags the left hand on 24 of 122 frames, and the fit's left hand sits about 20 px from its own detector points there. The flag marks exactly those frames.

## 5. Agreement in detail

**Per hand:**

| r over time | Left | Right |
|---|---|---|
| SignAvatars vs two-view | 0.416 | 0.387 |
| Monocular vs two-view | 0.318 | 0.352 |
| Paired difference | +0.099 [0.086, 0.111] | +0.035 [0.026, 0.044] |
| SignAvatars vs monocular | 0.343 | 0.404 |

**By signer group** (SignAvatars vs two-view, then monocular vs two-view):

| Group | SignAvatars | Monocular |
|---|---|---|
| c01 | 0.378 | 0.311 |
| c03 | 0.416 | 0.351 |
| c05 | 0.406 | 0.335 |

**The unsmoothed stream** agrees the same: r 0.402 with two-view and 0.382 with monocular.

**Per joint**, r with two-view and the within-clip SD of bend:

| Joint | SignAvatars r | Monocular r | SD: SignAvatars, monocular, two-view |
|---|---|---|---|
| Thumb1 / 2 / 3 | 0.32 / 0.07 / 0.00 | 0.18 / 0.12 / 0.10 | **1.2 / 0.7 / 0.8°**; 10–11°; 9.5–12.6° |
| Index1 / 2 / 3 | 0.42 / **0.56** / 0.35 | 0.40 / 0.36 / 0.22 | 15–20°; 13–23°; 14–26° |
| Middle1 / 2 / 3 | 0.54 / **0.67** / 0.36 | 0.48 / 0.52 / 0.20 | |
| Ring1 / 2 / 3 | 0.60 / **0.64** / 0.32 | 0.53 / 0.47 / 0.22 | |
| Pinky1 / 2 / 3 | 0.44 / 0.45 / 0.29 | 0.48 / 0.49 / 0.27 | |

SignAvatars' gain is in the middle (PIP) and end (DIP) joints of the index, middle and ring fingers. Its thumb is almost still: the raw thumb parameters move about 1.5° (smoothed) or 1.8° (unsmoothed) from their clip mean, against 13–22° for the fingers. That is SignAvatars' fit, not the conversion, because the parameters themselves don't move. On the little finger it is level with monocular.

**Speed and level.**
- **Median finger speed** per joint: SignAvatars 53°/s (unsmoothed 73), two-view 111, monocular 190. W2(a) found most video-path finger velocity unconfirmed by a second camera; SignAvatars' hands carry far less of it.
- **Mean bend:** SignAvatars 36.6°, two-view 35.4°, monocular 42.1°.

**Plots** (scratch `out/`):
- `plot_timeseries.png`: index MCP and PIP and thumb CMC on one clip for the three paths.
- `plot_agreement.png`: per-clip r and difference histograms.

## 6. What this says, and what it doesn't

- **More like two-view, by this measure.** On finger flexion over time, SignAvatars' hands agree with two-view's somewhat better than monocular's do (+0.071 r on the frames all three share), with lower differences and far less fast motion. On clip-average handshape they agree less in raw terms, though about equally above each pair's null.
- **It can't say which hand is right.** None of these paths is ground truth: two-view rests on Sapiens keypoints, SignAvatars on its own 2D detector plus an SMPL-X prior. Two paths agreeing doesn't make either correct, and W4's glove benchmark is the independent check.
- **The thumb is effectively absent from SignAvatars.** A read that finds SignAvatars hands reading like two-view must not credit thumb content. The `thumb="monocular"` form exists to separate the two.
- **Smoothness is confounded with accuracy.** SignAvatars' hands are smooth, so an instrument that rewards calm fingers could prefer them for that alone. The unsmoothed stream is the control, though it is still about 2.6× calmer than monocular.

## 7. What the instrument read will need (not done here)

**Before any read:**
1. **An independent review** of `safe_pickle.py` and of the conventions above, as the plan requires.
2. **A declared rule,** written with the clock time and committed before the read: forms, thresholds, controls.
3. **A layout declaration.** Add `("signavatars-smplx-camera-y-up", "signavatars-smplx-fk-swing-ik-y-up-v1")` to `signtranslator/data/layout_adapter.EQUIVALENT` under the two-view key, and update `tests/test_path_read.py`, which pins the monocular pair as the only one. This was deliberately not done here, because it changes the instruments' input code and digest.

**Forms**, each on the monocular body, for v1, the parent and the mirror, with the existing anchors as controls:

| Form | Hands | Purpose |
|---|---|---|
| `real_signavatars` | SignAvatars fingers, smoothed | Main form |
| `real_signavatars_monocular_thumb` | SignAvatars fingers, monocular thumb | Thumb control |
| `real_signavatars_unsmoothed` | SignAvatars fingers, unsmoothed | Smoothness control |
| `nearest_signavatars` | As `real_signavatars` | Marks-free form, paired with the stored marks-free two-view and monocular forms (path read: 4.621 and 2.653 BLEU on v1) |
| Optional, `real_signavatars_wrist` | SignAvatars fingers, SignAvatars wrist | Wrist form |

**Where the forms go:**
- **v1:** `scripts/path_read.py` (`read --forms …`). The new forms need a lookup by exact member: `how2sign_pkls_cropTrue_shapeFalse/<sign>.pkl` in `acquisition/2026-10-30-v1/signavatars/files/asl-language-default/how2sign_pkls_default_shape.zip`, plus the NPZ member `models/smplx/SMPLX_NEUTRAL.npz` of `acquisition/2026-10-30-v1/smplx-v1.1/files/models_smplx_v1_1.zip`. Each is pinned by SHA-256 (`raw/sa/index.json` holds all 500; the neutral NPZ is `376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992`).
- **Parent and mirror:** the same forms through `scripts/parent_controls.py`, or the mirror read's job.

**Data:**
- **Inputs, read-only from R2:** SignAvatars 500 members, 269 MB, read by ranges from the 14.85 GB zip; the SMPL-X NPZ, 109 MB, from the 870 MB zip; the monocular states, 133 MB; and two-view's, 131 MB.
- **Converted states:** about 135 MB per form. Convert them in the job, or upload them only to a private derived prefix: SignAvatars is NC-SA and must not be redistributed.
- **Conversion time:** about 2 minutes of CPU for all 500, so it can run on the pod's CPU or locally.

**GPU, an estimate, not measured:**
- **Basis:** the v1 path read ran about seven forms on 500 clips for about $0.65; the parent and mirror reads together took 3 h 4 min on an L40S for about $3.40, over many more forms and draws.
- **This read:** four or five forms × three instruments, plus their controls, needs about **1–2 GPU-hours on an L40S, $1–3**. That is within W3's $1–5.

**Commands used here** (local; R2 read only):

    scripts/w3/run.sh scripts/w3/fetch.py smplx     # SMPL-X NPZ members to scratch
    scripts/w3/run.sh scripts/w3/fetch.py sa 500    # D20 SignAvatars members by exact name, hashed
    scripts/w3/run.sh scripts/w3/fetch.py states 500   # monocular via the pinned report shards, two-view via d20.json
    scripts/w3/run_convert.sh                       # 4 shards: states and per-clip rows
    python scripts/w3/summarise.py; python scripts/w3/perjoint.py; python scripts/w3/wristlag.py 125; python scripts/w3/plots.py
    python scripts/w3/conventions.py [sign]         # the pred_2d convention table for one clip

## Corrections after independent review (2026-12-20)

A reviewer who didn't write this code tried 115 hostile pickles and found no way to run code. Verdict: go, with fixes. All are applied on the same branch:

- **Amplification.** The reader rebuilt a memo-shared node once per reference: a 1.05 MB file allocated about 200 MB, and a 251-byte doubling chain took 2.3 s and 531 MB. Each node is now built once and shared. Nesting is capped at 32, self-reference refuses, and the arrays built may total at most 512 MB.
- **Refusal messages.** These printed and hashed untrusted values; a 574-byte file hung to the CPU limit. Values are now type-checked before any hash and described by a bounded formatter.
- **Stream framing.** Data after `STOP` now refuses, and a stream must start with `PROTO` (protocols 2–5). The docstring no longer claims refusal comes before anything is built.
- **Tests added for checks no test reached:** contiguity, trailing storage bytes, torch magic and version, little-endian, storage keys, a malformed stack at `STOP`, tensor offsets, the memo cap, booleans as a shape, array reconstruction arguments, amplification and huge messages.
- **The paired comparison is now restated on one frame set,** the 128,747 hand-frames valid in all three paths: +0.071 [0.063, 0.078] by clip-hand.
- **Second review:** the by-video bootstrap first grouped by the clip name without its last part, which kept the clip number (493 groups). It now groups by the YouTube id, the first 11 characters (187 videos): +0.071 [0.063, 0.080]; the reviewer found [0.0624, 0.0792]. The hostile-input tests now run in a child process under a CPU limit, a wall-clock limit and a 2 GiB resident-memory limit. On macOS, which refuses an address-space rlimit, the parent polls the child's memory and kills it. A reader regression now fails the test instead of exhausting the machine: one with the repr bound removed was killed at 2.7 GB after 14 s. The section above says which frames each number uses.
- **Tests now fail** if the y-up mapping is dropped, if the wrist option ignores the forearm's validity, or if a fingertip id changes (8095 for the right thumb fails).
- **The unsmoothed stream** is posed with the smoothed fit's betas, expression and translation. Its columns 159–168 are not betas and are never read.
- **One alignment rule:** SignAvatars' last row must be the video's last frame. A short index with gaps now refuses like a short contiguous one. All 500 D20 clips still pass, since their indices are contiguous and complete.
