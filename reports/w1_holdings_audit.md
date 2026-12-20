# W1 holdings audit (read-only), 2026-12-20, 08:47 UTC

Scope: what the R2 store holds for the hand checks W2–W4 (docs/NEXT_PHASE_PLAN.md, "Work while raters are recruited" and "Road to May 2027", phase 1). Read-only: no pod, no training, nothing written to R2, nothing committed. Bucket listings and zip central directories were read with ranged GETs; a few small members were streamed for headers. No pickle was unpickled: SignAvatars pickles were read with `pickletools.genops` only, and their numpy and torch blobs decoded from raw bytes. No How2Sign test-partition file and no c00 file was opened (test keys were only counted by name where a listing contained them). Scratch scripts and indexes: `/private/tmp/claude-501/s/211360666117/scratchpad/w1/` (`scripts/`, `data/`). The video samples used for checks were deleted afterwards.

`A` below means `acquisition/2026-10-17-v1`, and `A30` means `acquisition/2026-10-30-v1`.

## 1. 3D-LEX v1.0 ASL

**Raw holdings** (`A/3d-lex-v1.0-asl/`, 7 zips, 11.84 GB, CC BY 4.0, each with a `.provenance.json` holding the publisher SHA-256 and an R2 re-read). Member counts come from the central directories (scratch `data/zl/*.jsonl`):

| Zip | Members | Content | Clock |
|---|---:|---|---|
| `Animation/ASL_ANIM_GLB.zip` (392.7 MB) | 938 `.glb`, one per sign (`ANIM_GLB/<sign>.glb`) | Solved 68-joint skeleton with fingers (FBX2glTF) | 24 fps. Every one of 907 trimmed-frame timestamps in the conversion report has frame/time = 24.000 |
| `Animation/ASL_ANIM_FBX.zip` (438.9 MB) | 938 `.fbx` | The same solves | not adapted |
| `BodyPose/ASL_Vicon_MarkerData.zip` (370.6 MB) | 990 CSV (`ASL/<sign>_V3D_MarkerData.csv`) | 53 raw optical markers | 120 Hz, recovered in 606 of 611 validated takes (`recovered_rates_hz`: 120 ×606, 100 ×2, 60 ×2, 150 ×1) |
| `FacePose/ASL_LLF.zip` (14.5 MB) | 997 CSV | Live Link Face: 52 ARKit coefficients, eye yaw/pitch | 60 fps device timecode, not synchronised with the skeleton |
| `Handshape/Handshape Data Part 1–3.zip` (10.62 GB) | 3,376 + 2,556 + 2,540 entries; 999 sign folders (400 + 300 + 300) | StretchSense gloves per hand: CSV (32 capacitances plus per-joint Euler angles), FBX, `Meta.json`, calibration JSON | 120 Hz device timecode |

**Channels.** Body, head and both hands with full fingers (15 joints per hand) come from the solved skeleton. Hands are also covered by the glove CSVs. The face comes from LLF on its own clock. The GLB face, gaze, blink, head translation and contact are unavailable (`unavailable_channels` in every conversion record).

**Takes per sign: one.** Every modality has exactly one file per sign, with no duplicate names (GLB 938/938 unique, FBX 938, Vicon 990, LLF 997, glove folders 999). In the glove folders, 272 signs have one hand CSV, 724 have two (L and R), and 3 (`discuss`, `example`, `suspect`) carry two takes per hand (`_05` and `_Default`). Take IDs across CSVs: `04` ×1,059, `05` ×357, `01` ×308, `Default` ×8. So 3D-LEX gives one performance per sign. Within-sign variability can't be measured from it.

**Why 611 of about 1,000 signs are converted.** The release names 1,003 signs across modalities (union of names, including two `null_*` junk names). Only 938 have a GLB. Source: `A/derived/3d-lex-canonical-v4/conversion-report.json` (`summary` and 938 `records`). The converter is `scripts/w4_convert_3dlex.py` with `signtranslator/data_engineering/gltf_motion.py` and `marker_validation.py`. The method is in `docs/SOURCE_ADAPTERS.md` §3–§6.

| Step | Signs |
|---|---:|
| Names in the release (union) | 1,003 |
| No GLB file at all (only other modalities) | 65 |
| GLB files | 938 |
| GLB has no animation (`the file contains no animation`) | 203 |
| Converted, then refused by marker validation: no rate/offset aligns the take | 106 |
| Refused by marker validation: elbow thresholds (centred error ≤ 10°, r ≥ 0.90) | 17 |
| Refused: no Vicon marker file | 1 |
| **Validated skeleton states** | **611** (426 full; 185 salvaged with root unavailable) |

By performer (salted hash; `performer_groups`):
- A: 426 validated, 117 without animation, 49 failed.
- B: 185 salvaged, 2 without animation, 2 failed.
- C: 72 animated and all 72 failed (69 of them on clock alignment), plus 84 without animation.

**Hands within the 611.** The glove check admits each hand separately (`A/derived/3d-lex-corpus-manifest-v2/manifest.json`, 1,001 records): right 541, left 362, both 339, at least one 564. The other 390 records have no skeleton.

**3D-LEX glosses in our WLASL and Sem-Lex video holdings.** This is an exact, lower-cased English label match. A shared English label doesn't prove the same sign: the 3D-LEX gloss candidates still need review (`docs/SOURCE_ADAPTERS.md` §11). Sources:
- WLASL: the converted states of `A/derived/wlasl-v0.3/manifest-v1/manifest.json` (6,381 clips over 1,985 glosses, from the 7 site zips in `A/wlasl-v0.3/zips/`; videos downloaded 8,272 per `download-report.jsonl`).
- Sem-Lex: train and val rows of `A/sem-lex-mirror-v1/data/semlex_metadata.csv`. These are the splits whose `.webm` videos we hold in `train.tar.gz` and `val.tar.gz`: 75,037 clips over 9,247 labels. The test split holds poses only.

| 3D-LEX subset | Glosses | in WLASL (clips) | in Sem-Lex train+val (clips) | in both |
|---|---:|---:|---:|---:|
| All manifest records | 1,001 | 993 (3,588) | 1,000 (40,510) | 993 |
| Validated skeleton | 611 | 608 (2,192) | 611 (24,975) | 608 |
| Right hand glove-validated | 541 | 538 (1,930) | 541 (21,953) | 538 |
| Left hand glove-validated | 362 | 359 (1,307) | 362 (15,005) | 359 |
| **At least one hand validated (the W4 set)** | **564** | **561 (2,017)** | **564 (22,690)** | **561** |

- **Per gloss in the W4 set:** WLASL has a median of 3 clips (at most 10; 441 glosses have at least 3), and 1,373 of the 2,017 clips are WLASL-train. Sem-Lex has a median of 28 clips (at most 317; 523 glosses have at least 10). Sem-Lex label types: `asllex` 21,024 and `freetext` 1,666.
- **Not in WLASL:** `stir`, `sunrise` and `turn`.
- **Which hands among the 561:** both validated 336, right only 202, left only 23.
- **The full list of 561 glosses:** `data/appendix_glosses.txt` in scratch, with per-gloss counts in `data/overlap.json`.

## 2. ASLLRP / DAI 2: synchronised side or multi-camera views

The holdings are `A/asllrp-dai2-v1/`: 122 data objects plus provenance files, 200.75 GB. Every source-video zip's central directory was listed (scratch `data/dai/zl/`), and the four annotation CSVs were read.

| Collection | Source videos held | Views |
|---|---|---|
| ASLLVD citation (`asllvd-citation/`) | 954 files, 134.7 GB | `camera1` ×952 and `camera4` ×2 (`scene5-camera4.mov`, `scene112-camera4.mov`, both without a session date). No row of `asllvd_signs_2024_06_27.csv` (9,745 rows) references `camera4`. The 8,748 extracted sign clips are all camera 1. **No usable synchronised second view.** |
| ASLLRP continuous (`asllrp-continuous/`) | 47 files, 4.13 GB | 37 masters are `*-cam1-for-ss3.mp4`, and 10 are lecture `.mov` files. 1,788 utterances are on cam1 masters and 342 on the others. **No second camera held.** |
| RIT citation (`rit-citation/`) | 63 files, 17.08 GB | **4 front/side pairs:** `RIT-sb1-A-camera1_{front,side}_mirrored.mov`, `RIT-sb1-B-…`, `take1_{front,side}.mov` and `take2_{front,side}.mov`. The CSV annotates both views with **identical** frame ranges and labels: 50, 51, 50 and 48 = **199 sign tokens per view, 48 glosses**. **None of these 398 rows' sign clips is in our sign-video zips**: they would have to be cut from the source videos. The pairs differ in length (take1 front 29,911 against side 30,479 frames; sb1-A 30,401 against 30,739; 60 fps, 930×930, from mov headers). Four sampled frames of take1 at sign midpoints show matching gross poses but not visibly identical frames, so **exact synchronisation is unverified**. |
| RIT sentences (`rit-sentences/`) | 8 files, 0.45 GB | **4 front/side master pairs:** `P02_slice2`, `P02_slice3`, `P03_slice1` and `RIT-P02-new`. Checked pairs have **identical frame counts and durations**: P03_slice1 28,620/28,620 (477.0 s), RIT-P02-new 24,600/24,600 (410.0 s); 60 fps. The CSV (`rit_sentence_signs_2025_11_01.csv`, 3,056 sign rows, 194 hidden) and the 280 utterance clips reference only the front masters: 42 + 60 + 70 + 108 = **280 utterances, 2 signers**. Side clips would be cut from the side masters with the front frame ranges. |

**Count.** Synchronised (or annotated as such) front/side material exists only in the RIT subsets:
- 280 sentence utterances on 4 master pairs, with equal frame counts.
- 199 citation sign tokens on 4 pairs, with unequal lengths and synchronisation unverified.

There are no multi-view ASLLVD or ASLLRP-continuous utterances in our holdings.

## 3. SignAvatars (`A30/signavatars/`, INDEX.json, 28.29 GB)

**Licence as stored (INDEX.json):** "CC BY-NC-SA 4.0, non-commercial research (SignAvatars); How2Sign-derived". Obtained through the team's Google Drive links after the owner filled in the non-commercial form (email 2026-10-30 01:17 UTC). The note reads: "zips of pickles: never load without a restricted unpickler".

| Zip | Pickles | Uncompressed | What |
|---|---:|---:|---|
| `asl-language-default/how2sign_pkls_default_shape.zip` (14.85 GB) | 30,997 (`how2sign_pkls_cropTrue_shapeFalse/<clip>-rgb_front.pkl`) | 18.15 GB | How2Sign sentence clips |
| `asl-language-optimized/how2sign_pkls_cropTrue_shapeTrue.zip` (13.26 GB) | 30,596 | 15.91 GB | The same clips with fitted body shape |
| `asl-word/Word/wlasl_pkls_cropFalse_defult_shape.zip` (0.18 GB) | 1,000 (`<wlasl video_id>.pkl`) | 0.22 GB | WLASL: only 124 glosses (WLASL splits: train 670, val 190, test 140). 46 of the glosses are in 3D-LEX and 27 are glove-validated. We hold the video as a WLASL state for 356 of these pickles, and downloaded 459. |

**How2Sign coverage.** Every pickle name is a How2Sign **train-partition, front-view** clip:
- The default zip covers 30,997 of the 31,048 front clips in `A/how2sign-public/train_rgb_front_clips.zip` (manifest JSON).
- The optimized zip covers 30,596.
- Neither has any How2Sign val clip, test clip or side view (0 names contain `side`).
- **D20 (500 sentences, `A/youtube-asl-v1/round20/d20.json`):** 500/500 in default and 489/500 in optimized (11 missing, listed in scratch output).

**Contents (no pickle executed).** The keys are `left_valid`, `right_valid`, `total_valid_index`, `2d`, `pred_2d`, `smplx`, `unsmooth_smplx`, `bb2img_trans`, `focal`, `princpt`, `height` and `width`. Decoded on D20 clip `1mrUTikYY-c_0-11` (122 frames):
- `smplx` is (T, 182) float32, and `unsmooth_smplx` is (T, 169).
- `2d` is (T, 106, 3) with a confidence column (mean 0.949). `pred_2d` is (T, 106, 2) and is absent in the optimized file.
- `bb2img_trans` is (T, 2, 3). `focal` and `princpt` are (T, 2) float64 (focal ≈ 15,770 px).
- `left_valid` and `right_valid` are per-frame booleans stored as legacy torch storages (`cuda:0`). Their raw data is readable as the trailing `numel` bytes.

**Inferred layout of `smplx` (from the data, not from documentation):**
- Columns 159–168 are exactly 0 and constant in every frame of the *default-shape* file, and constant but non-zero (std 0.0009) in the *shape-optimized* file. So these are the 10 shape coefficients (betas).
- Columns 169–178 vary over time (std 0.067): expression.
- Columns 179–181 are translation (z ≈ 20.7).
- That gives 0–2 global orient, 3–65 body (21×3), 66–110 and 111–155 two 45-value hand poses, and 156–158 jaw. 3 + 63 + 45 + 45 + 3 + 10 + 10 + 3 = 182.
- The 111–155 block moves about 3.5× more over time than 66–110 (std 0.130 against 0.037), consistent with it being the right (dominant) hand.
- **Still unverified:** the hand order, whether hand pose is relative to the SMPL-X hand mean (`flat_hand_mean`), and the axis conventions. We hold SMPL-X v1.1 (`A30/smplx-v1.1/files/models_smplx_v1_1.zip`, 870 MB: NPZ and PKL for neutral, male and female; non-commercial, no redistribution) to settle these.

**Frame alignment with our clips** (seeded sample of 40 D20 clips, scratch `data/d20_sample.json`; 20 c03, 17 c01, 3 c05; 5,749 frames):
- SignAvatars' frame count equals our monocular state's and our Sapiens front keypoints' frame count in 40/40 clips.
- `total_valid_index` is contiguous from 0 in 40/40, so there is one pose per video frame at the clip's native rate: 24 fps in 39 clips, 30 fps in 1.
- On `1mrUTikYY-c_0-11`, the SignAvatars 2D points sit in the same pixel frame as Sapiens: a SignAvatars point lies a median 8.3 px from the Sapiens right wrist. Body-centroid motion correlates best at lag 0 (r 0.77, against 0.64 at ±1).
- Valid flags, mean over clips: left 0.971 (min 0.683) and right 0.986 (min 0.751). One clip outside the sample has left valid on only 19.7% of frames.

**Earlier finding still stands** (`scripts/third_path.py`, 2026-11-02): the project's restricted unpickler refuses these pickles, because `torch.storage._load_from_bytes` would run `torch.load`. This audit shows the arrays can be recovered **without** unpickling: parse the opcodes, read numpy buffers by their declared shape, and read the torch legacy storage tail. That route has not been reviewed.

## 4. How2Sign front and side views for D20

D20 is the project's validation pool (signer groups c01, c03 and c05), drawn from **How2Sign's official train partition**. So its clips sit in the train zips, not the val zips:
- `A/how2sign-public/train_rgb_front_clips.zip` (33.0 GB, 31,048 members): **500/500**.
- `train_rgb_side_clips.zip` (23.3 GB, 31,165 members): **500/500** (`rgb_side` names).
- `val_*` zips: 0/500.
- Raw full-length videos of both views are also held: `A/how2sign-raw/train_raw_videos` (293.8 GB) and `train_side_raw_videos` (312.9 GB).

What the pipeline holds per view for D20 (listing of the prefixes; MB is for the 500 D20 objects):

| View | Holding (prefix under `A/derived/`) | Objects | D20 | D20 MB |
|---|---|---:|---:|---:|
| Front | MediaPipe monocular states, `how2sign-video-estimate-v1/states` | 35,129 | 500 | 138.6 |
| Front | MediaPipe raw landmarks, `how2sign-video-estimate-v1/landmarks` (legacy format: pose only, no hand image points) | 35,129 | 500 | 41.5 |
| Front | Sapiens-1B Goliath keypoints, `full-v1/how2sign-sapiens-front-v1/keypoints` (308 points, pixel coordinates, confidence) | 35,129 | 500 | 155.7 |
| Front | SignAvatars SMPL-X (§3) | 30,997 | 500 | n/a |
| Side | Sapiens keypoints, `full-v1/how2sign-sapiens-side-v1/keypoints` | 35,182 | 500 | 140.2 |
| Side | Sapiens side re-cut, `full-v1/how2sign-sapiens-side-recut-v1/keypoints` | 11,766 | 0 | 0 |
| Both | Two-view triangulated states, `full-v1/how2sign-two-view-v1/states` | 24,496 | 500 | 136.1 |

There is no side-view MediaPipe state and no side-view SignAvatars fit. On the one clip checked, the two-view state has 120 frames against 122 for the front clip.

## 5. Hand presence and hand box size

**D20 (How2Sign front, 1280×720, 24 fps).** From stored data, on the same 40 clips (5,749 frames):

| Measure | Left | Right |
|---|---:|---:|
| MediaPipe monocular state, share of frames with any hand joint valid (mean over clips; p10) | 0.966 (0.895) | 0.956 (0.897) |
| Sapiens front, share of frames with all 21 hand points at confidence ≥ 0.3 (the `to_hand21` rule) | 0.986 (0.932) | 0.986 (0.973) |
| SignAvatars valid flag | 0.971 (0.905) | 0.986 (0.992) |
| Sapiens hand box (larger side, px): median of clip medians; p10 within clip | 99.3; 83 | 93.2; 75 |

The median shoulder width is 214 px. A light cross-check ran MediaPipe HandLandmarker alone (pinned model sha256 `fbc2a30080c3c557…`, CPU) on 6 of the same clips: box medians of 82–106 px, and frames with at least one hand 0.75–1.00.

**Word clips: ASLLVD train.** 6,277 train records of `A/derived/asllrp-dai2-v1/asllvd-sign-manifest-v1/manifest.json`, joined to the 20 extraction reports in `…/asllvd-sign-videos/reports/`:
- **Format:** 640×480 at 60 fps; median 137 frames per clip.
- **Presence (MediaPipe, pooled):** left hand on 0.916 of frames and right on 0.973. Per clip: left median 0.970 (p10 0.754), right median 1.000 (p10 0.932). 240 clips have the left hand on less than half their frames, and 19 have the right.
- **Box size:** stored ASLLVD landmarks are pose-only (`pose_world`, no image coordinates), so it came from a light run of MediaPipe HandLandmarker alone on 12 train clips (3 per signer group, seeded; 1,673 frames). The median box is **43–61 px per clip (median of medians ≈ 54 px)** and the p10 is 31–51 px. At least one hand is found on 72–100% of frames, and both hands on 2–99% (one-handed signs).
- **Context, WLASL word states** (`quality` in the WLASL manifest): hands on only 0.388 (left) and 0.557 (right) of frames, pooled over 6,381 clips. For the 2,017 clips of 3D-LEX glosses: 0.405 and 0.560.

So ASLLVD hands are about 54 px against 85–99 px on How2Sign. A 256-px hand crop, as WiLoR-type models use, means about 4.7× upsampling on ASLLVD against about 2.6× on How2Sign.

## Implications (for the W3 and W4 rules, not decisions)

- **W3:**
  - SignAvatars holds per-frame SMPL-X hands for all 500 D20 clips, frame-aligned with our monocular clips at native rate, in the same pixel frame, with per-hand validity.
  - The fit starts from its own 2D keypoints, not from MediaPipe (`2d` has 106 points), though how far its detector overlaps ours is unknown.
  - The labels look usable without WiLoR, provided three things hold first: the parsing route is reviewed; the hand-block order and the hand-mean convention are confirmed against SMPL-X v1.1 (held); and the 11 D20 clips missing from the optimized zip are handled by using the default zip.
  - A WiLoR route stays the fallback, and it needs MANO registration.
- **W4:**
  - 561 glove-validated 3D-LEX glosses have both WLASL (2,017 clips) and Sem-Lex train+val (22,690 clips) videos. Sem-Lex gives far more clips per gloss.
  - Two caveats: each gloss has one 3D-LEX take from essentially one of two performers, and gloss identity is by English label only.
  - For signer-independent handshape checks, 3D-LEX glove angles (120 Hz) are an alternative reference to the 24 fps solved skeleton.

## Surprises

- D20 is How2Sign *train*-partition data (the project's validation pool), so its videos are in the train zips, and SignAvatars covers it fully. SignAvatars has no How2Sign val or test clips at all.
- The GLB skeleton is 24 fps, though capture was 120 Hz.
- Each 3D-LEX sign is a single take, and one performer (C) contributes nothing validated.
- The only synchronised side views in DAI are the RIT pairs. The RIT citation pairs differ in length by 338–568 frames while sharing frame annotations. The 398 multi-view sign clips are missing from the sign-clip zips.
- WLASL word states show hands on only 39–56% of frames, against more than 90% for ASLLVD and How2Sign.
- SignAvatars' `smplx` vector puts shape before expression: columns 159–168 are betas and 169–178 are expression. `third_path.py`'s arithmetic had left that order open.

## Corrections after independent review (2026-12-20)
A reviewer who didn't write this report confirmed its main counts: SignAvatars 30,997 files, 500 of 500 D20 sentences in the default zip, 489 in the shape-optimized one, 3D-LEX 611.

Corrections:
- **SignAvatars time alignment:** the 1:1 claim rested on one clip. The reviewer checked 12 more: SignAvatars wrists against Sapiens wrists peak at lag 0 in 24 of 24 clip-wrists (r 0.911 at lag 0, 0.74 at ±1). Alignment now holds on 13 clips. Frame counts also match on 12 further clips, from file sizes.
- **MediaPipe front landmarks trail the video by about half a frame** (against Sapiens: r 0.818 at lag 0, 0.781 at −1, 0.593 at +1), likely from video-mode smoothing. W3 must allow for this in any frame-by-frame comparison with SignAvatars.
- **RIT sentence front/side pairs are not proven in sync.** Equal frame counts don't establish it: W2(a) found How2Sign pairs with identical timestamps offset by −17 to +26 frames. RIT sentence sync is as unverified as RIT citation sync.
- **3D-LEX: 611 signs pass validation; it doesn't mean "611 usable".** The conversion report's summary has `phase_exit_approved: false`, and 185 of the 611 are salvaged with no root.
- **The hand-size comparison mixed estimators:** Sapiens boxes for How2Sign, MediaPipe for ASLLVD. On MediaPipe for both, How2Sign hands are about 1.5–2× larger than ASLLVD hands.
