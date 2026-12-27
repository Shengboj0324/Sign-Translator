# Instrument L1 v1: why it fails cross-domain, and the L1 v2 design

**Status:** diagnosis and DRAFT design, 2026-12-26 20:20 UTC. Nothing trained, nothing declared. The owner reviews
this before any v2 rule or run.

**Branch:** `fingerspelling-l1-v2-diagnosis`, from the L1 code at 63ae920.

**What was read, and what was not:**
- FSboard **train and dev** only. FSboard test was not read: no landmark, video or index.
- **G5 was used for pooled landmark statistics only.** No model was run on G5, and no CER was computed on it.
- FSboard's `validation` split exists in R2 (20 cached shards). It was not opened.

**Tools:**
- `scripts/fingerspelling_l1_diagnose.py`: stats, probes, extractor-compare and noise-calibrate.
- Result files, which hold pooled figures only:
  - `reports/fingerspelling_l1_v1_extractor_check.json`
  - `reports/fingerspelling_l1_v1_dev_probes.json`
  - `reports/fingerspelling_l1_distribution_stats.json`
  - `reports/fingerspelling_l1_noise_calibration.json`

FSboard (Georg et al., arXiv 2407.15806) is © 2025 Google, CC BY 4.0. ASLLRP is research use only; no word, gloss or
clip appears here.

**Erratum** to the declared v1 rule: `reports/fingerspelling_instrument_rule_erratum.md` (every claim the defect voids).
**Draft v2 rule:** `reports/fingerspelling_instrument_rule_v2.md` (not declared).

## 0. Verdict

1. **Root cause of G5 = chance: FSboard's released landmarks are laid out wrongly, and L1 v1 learned that layout.**
   - In every released frame, the `x_*`, `y_*` and `z_*` lists are three overlapping windows of one interleaved row
     F = [x0, y0, z0, x1, …]: x = F[0:n], y = F[1:n+1], z = F[2:n+2].
   - So released "point" j is (F[j], F[j+1], F[j+2]).
   - Only the first n+2 values survive:
     - **pose points 0–8**: nose, eyes and ears; no shoulder, elbow or wrist;
     - **hand joints 0–6**: the wrist, the thumb, and the index MCP and PIP;
     - the x and y of joint 7.
   - **Middle, ring and pinky fingers are not in the release at all.**
   - Our extractor writes the true layout. On G5 and on FSboard's own videos, v1 therefore sees inputs it never saw in
     training.
2. **The extractor check (rule 5(e)) shows this causally**, on 281 FSboard dev-signer videos (one dev signer):

   | L1 v1 input | CER |
   |---|---|
   | Released landmarks | 0.117 |
   | Our extraction, true layout | **0.925** (gap +0.81, the check fails) |
   | Our extraction, cut into the release's layout | **0.043** |

   The domain does not cause the failure. The layout does.
3. **Root cause of G3a (2.5 letters with no hand): v1 never saw a clip without a hand.**
   - Training dropped clips whose hand is on fewer than 25% of frames, and hid the hand on at most 6 frames at a time.
   - With hands removed and **every pose value removed too**, so the input is constant, v1 still emits 1.85 letters per
     clip. These are frequent characters ("e", "o", "t", "s", space): a position-driven prior.
   - Pose motion adds about 0.6 letters on top.
4. **Two residual gaps matter once the layout is right.** Both were measured on FSboard dev, never on G5:
   - G5 is spelled **2–3× faster**.
   - G5 spans are **tight word cuts**. A G5-like cut alone raises dev CER from 0.032 to 0.19.
   - **Resolution does not matter.** Shrinking FSboard hands to G5's 81 px changes our extractor's joints by 0.02 hand
     units and leaves detection unchanged.
5. **v2 needs correctly laid-out landmarks.**
   - Route A (recommended): the 2023 Kaggle competition landmarks of the same corpus. The owner must accept that
     competition's rules and confirm its licence (§5.1).
   - Route B (fallback): the release, recovered to hand joints 0–6, with a hard limit on what it can grade.
   - **The new primary cross-domain gate is FLEURS-ASL-FS.** It is CC BY-SA 4.0, has 5 interpreters unseen by any of
     our sources, and has 2,818 multi-letter fingerspelled terms (§6).

## 1. The released-layout defect

### 1.1 Evidence

- **Raw source shard.** `daun_v3-train-00090`, clip 356, frame 60, decoded straight from the Arrow file with protobuf
  (not through our cache):
  - `y_pose[i] == x_pose[i+1]` and `z_pose[i] == x_pose[i+2]`;
  - the same holds for the hands.

  FSboard's own `convert_arrow_to_parquet.py` reads each list as one coordinate per landmark, so the defect is in the
  released data, not in our reader.
- **All train cache files.** All 180 files, both studies:
  - the relation holds on **100% of present frames**: 24.0M pose frames and 21.6M hand frames
    (`daun_v3` 100/100 shards, `dmk_v3` 80/80);
  - it holds on **0%** of G5's frames (our extractor).
- **The release is our extraction, cut.**
  - We ran legacy Holistic 0.10.14 on the 281 dev videos, with the display rotation applied (§2.1), and cut its rows
    into the same windows.
  - This reproduces the released numbers: median |difference| **0.0029** in normalised units, on the right slot, with
    no mirroring.
  - The uncut rows do not match.
- **Where the time bases meet.** Released frame times are relative to `annotationStartTimeS`. Video times are relative
  to `clipStartTimeS` (from FSboard's metadata JSON). After that conversion the offset is 0.

The defect is mechanical and reversible only for what survives. `fsboard.recover_released()` rebuilds pose 0–8 and hand
joints 0–6. Released hand "points" 0, 3, 6, 9, 12, 15 and 18 are the true joints 0–6, unchanged.

### 1.2 What L1 v1 actually learned

v1's in-domain CER of 0.065 on test signers is real, but it was earned on this input:
- **Hand shape:** a mixture of the thumb and the index finger's first two joints, plus their z values.
- **"Arm":** v1's "shoulders", "elbow" and "wrist" are pose points 11–16 of the release, which are F[11..18]: eye and
  ear coordinates. In the released frame the median "elbow" sits 1.7 "shoulder widths" *above* the shoulders, and the
  "shoulders" are outside the image on 100% of frames. Both are artefacts.
- **Normalisation:**
  - "Shoulder width" is a distance between two face-coordinate mixtures.
  - "Hand scale" (released point 9) is the wrist to **thumb IP** distance, not the wrist to middle-finger MCP.

v1 cannot read correctly laid-out landmarks. That includes G5, renders and anything our extractor makes.

### 1.3 Findings in the record that are void

All of these were measured on the defective layout:
- **Rule §2.3.**
  - Side labels: "right slot sits on chain 11-13-15".
  - Mirroring counts: 1,472/1,474 unmirrored.
  - "263 slot-label flips".
  - Thumb-midline: 1,449/1,449.
  - **The z-sign/chirality conclusion** ("the two Holistic builds' hand z signs differ").
- **FSboard's median hand of 509 px** (rule §2.1, §5(d)), used as the degrade target. It is wrist to thumb IP. FSboard's
  true wrist to middle-MCP size is **684 px**, median over the 281 dev clips (one signer).
- The FSboard side of `reports/fsboard_dry_run.json`: hand pixels, chirality, canonical decisions.

The G5 builder, the render extraction and the degrade code are unaffected, because they never read the release. Only
their FSboard comparisons are void.

### 1.4 Corrected conventions (281 dev clips, our extractor)

- **Slots.** The released right slot is our right slot, on the unmirrored, display-rotated image. Measured offset 0;
  mirroring does not match (0.019 against 0.005 on the first clip; 0.0029 over all 281 without mirroring). The spelling
  hand of this signer is in the right slot on 100% of clips.
- **z.** The two builds' z cannot be compared on joints 0–6 alone, because chirality needs joint 17. The 2D choice
  stays.
- **Agreement between builds on joints 1–6.** Released (recovered) against ours, after wrist-relative alignment:
  median per-joint error **0.021–0.039 hand units**; wrist **20 px** on a 684 px hand.
- **Detection.** Ours finds the hand on 0.897 of aligned frames, released on 0.826. Ours finds more.

## 2. Extractor check (rule section 5(e)), as the rule defines it

### 2.1 Fetch and rotation

- **Videos.** Kaggle `googleai/fsboard` releases videos for only **3 train-split signers** (1,726 clips) and the test
  split (12,529 clips, not touched).
- **Dev signer.** One of those signers, `daun_v3:0ba8` (281 clips, 2.74 GB), is a dev signer under L1's hash. All 281
  were fetched one at a time.
  - Each file's MD5 and size match FSboard's metadata (0 mismatches).
  - They were written once to R2 (§9).
- **The rotation defect in our extractor.** FSboard videos are stored 3264×1836 with a 90° display matrix, so
  `legacy_holistic_arrays.py` saw the signer on their side.
  - **Fix:** an opt-in `rotation: "auto"`, which applies the display matrix (one counter-clockwise quarter turn
    displays them upright).
  - Earlier extractions do not pass it and are unchanged.
  - **Any future phone video must use it.**

### 2.2 Result (`reports/fingerspelling_l1_v1_extractor_check.json`)

| | Value |
|---|---|
| Clips | 281 (one signer) |
| Aligned frames per clip, median | 185 |
| L1 v1 CER, released | 0.117 |
| L1 v1 CER, ours (true layout) | 0.925 |
| Gap | **+0.808** (limit 0.05): **fails** |
| Letters per clip: reference / released / ours / ours in the release layout | 14.8 / 14.4 / 9.9 / 14.8 |
| CER, ours in the release layout | 0.043 |

**Consequence under the declared rule (§6.1):** `extractor_check` fails, so **L1 v1 may not grade**. That was
already the case through G3a and G5.

**Not stored:** I did **not** write `prerequisites/extractor-check.json` under `runs/l1-v1/`, because it is write-once
and the owner reviews first. The same figures are in R2 under `diagnosis/` (§9).

A bug-compatible v1 (our extraction cut into the release's layout) reads FSboard dev at 0.043. Two reasons it is not
recommended:
- It still cannot see three fingers.
- Reading G5 with it would be a variant pipeline on a gate already seen.

## 3. Distribution comparison (task 2)

Source: `reports/fingerspelling_l1_distribution_stats.json`. Per clip, [p10, p50, p90]. "Ours" means FSboard dev
videos through our extractor (true layout, one signer). The released rows are valid only for time and image size.

| Measure | FSboard released (train) | FSboard dev, ours | G5 |
|---|---|---|---|
| Image | 1836×3264 portrait (aspect 1.78) | same | 1280×960 / 720 (0.75) |
| fps | 29.97 | 29.92 | 29.97 |
| Clip length, frames | 108 / 184 / 291 | 129 / 187 / 310 | **13 / 18 / 33** |
| Signed characters per clip | 12 / 21 / 29 | 10 / 13 / 21 | 3 / 4 / 7 |
| Rate, characters per hand-present s | 2.4 / **3.6** / 5.7 | 2.0 / 2.4 / 3.1 | 5.3 / **7.1** / 10.0 |
| Frames per character | 6.1 / 9.4 / 14.3 | 11.4 / 14.3 / 16.6 | 3.3 / **4.3** / 6.0 |
| Lead-out without the hand, frames | 0 / 11 / 21 | 12 / 15 / 19 | 0 / 0 / 0 |
| Spelling hand present | 0.75 / 0.91 / 1.0 | 0.83 / 0.89 / 0.94 | 0.87 / 1.0 / 1.0 |
| **Other hand present** | 0 / 0 / 0.14 | 0 / 0 / 0.01 | **0.70 / 1.0 / 1.0** |
| Hand size, px (wrist to middle MCP) | (void) | 573 / **685** / 868 | 58 / **81** / 98 |
| Hand / shoulder width | (void) | 0.44 / **0.50** / 0.56 | 0.25 / **0.28** / 0.30 |
| Shoulders inside the image | (void) | 0.21 / 1.0 / 1.0 | 1.0 |
| Wrist below the nose, shoulder widths | (void) | 0.62 / 0.79 / 1.00 | 0.44 / 0.59 / 0.77 |
| Hand second difference (noise and speed), hand units | (void) | 0.022 / 0.037 / 0.094 | 0.074 / **0.145** / 0.244 |
| Mirrored by the canonical frame | (void) | 0% | 5.6% |

**Feature shift, mean |z| under the reference set's standardisation:**

| Comparison | arm | wrist | hand | hand velocity |
|---|---|---|---|---|
| G5 vs released train (v1's normaliser) | 12.1 | 2.9 | 1.5 | 1.0 |
| FSboard dev, ours vs released train | **13.0** | 2.6 | 1.4 | 0.4 |
| G5 vs FSboard dev, ours | 0.8 | 1.4 | 1.1 | 1.3 |

Our extraction of FSboard's own videos is as foreign to v1 as G5 is. Against correctly extracted FSboard, G5's gap is
moderate, and it is mostly speed.

### 3.1 Concrete mismatches, ranked

| # | Mismatch | Verdict | Evidence |
|---|---|---|---|
| 1 | **Layout** | Decisive | §1 and §2 |
| 2 | **Rate** | Real; moderate for v1 | G5 is about 2× FSboard's median (3× this dev signer). Probe on dev: CER 0.032 → 0.040 at 1.5× speed, 0.064 at 2× (stretch 0.65 and 0.5). Training augmentation covered only 0.8–1.25×. |
| 3 | **Context and cut** | Real; large | Median G5 span is 18 frames, about 0.6 s, with 3 frames of margin and no lead-in. FSboard clips are about 6 s with lead-in and lead-out. G5-like word cuts of FSboard dev clips (one word ≥ 2 letters, 3 frames beyond its first and last letter's CTC peak, 1,500 words): **CER 0.19, word accuracy 0.44**, against 0.032 on whole clips. |
| 4 | **Second hand in view** | Real; untested | 94% of G5 frames hold both hands; FSboard almost never does. `dominant_slot` falls back to "the higher wrist" on ties. G5's 5.6% mirrored spans may be tie-break flips or real left-handed spans; this was not checked span by span. |
| 5 | **Framing** | Real for any arm or body feature | The phone hand is 0.50 shoulder widths (close to the lens); G5's is 0.28. Shoulders are cut off on some FSboard clips (p10 0.21 in frame). |
| 6 | **Resolution** | **Ruled out** | Noise calibration: 30 dev videos re-encoded with the hand at 81–85 px. Our extractor moves joints by a median 0.020 hand units, detection 0.79 → 0.80, second difference unchanged (0.035). G5's larger second difference comes from speed, not pixels. |
| 7 | **Frame rate** | Ruled out | 29.97 against 30 |
| 8 | **Image-width normalisation** | Ruled out | Pixel-proportional coordinates and shoulder or hand units make aspect irrelevant (tests G7) |
| 9 | **Missing-hand handling** | Minor for G5 | G5 has the hand on 100% (median). See §4 for no-hand clips. |

## 4. G3a: letters from the arm alone (task 3)

Source: `reports/fingerspelling_l1_v1_dev_probes.json`. 1,482 dev clips; baseline dev CER 0.032.

| Input to v1 | Letters per clip | CER |
|---|---|---|
| Both hands removed (G3a; test gave 2.48) | **2.42** | 0.907 |
| Hands removed, pose frozen at its median | 1.68 | 0.941 |
| Hands removed, **pose removed** (constant input) | **1.85** | 0.956 |
| Hands removed, pose frames shuffled | 2.07 | 0.923 |

**What v1 emits with no hand:** space 1,626; e 1,224; o 665; t 654; s 524; h 204; a 183. This is English character
frequency.

**Causes:**
- **No negatives in training.**
  - Every training clip had the hand on at least 25% of frames, and 3,822 hand-scarce clips were dropped.
  - Augmentation removed the hand on at most 2 × 6 frames.
  - A whole clip of `present = 0` is out of distribution, and CTC fills it with its prior.
- **Absolute sinusoidal positions** let a constant input still vary its output by position.
- **"Arm" motion adds about 0.6 letters.** v1's "arm" is face landmarks (§1.2), so this is head motion.
- **Missing hands inside training clips are rare.** The median gap share inside the hand-present span is 0.6% (p90
  16%). Lead-out is a median 6 frames.

## 5. L1 v2 design (DRAFT; code on this branch, untrained)

### 5.1 Data

**Route A, recommended: correctly laid-out landmarks of the same corpus.**
- **Source.** Kaggle "Google – American Sign Language Fingerspelling Recognition" (`asl-fingerspelling`, 2023).
  FSboard's page calls it the same data's landmarks.
  - 67k train and 53k supplemental sequences.
  - Parquet with one column per landmark coordinate; 190 GB with the face.
- **Owner actions:**
  - **Accept the competition rules.** Our account gets "accept its rules first"; I did not accept them.
  - **Confirm its licence.** I could not read the rules page; a search found no licence statement; the plan's
    "reported as CC BY" is unverified.
- **Checks before any training:**
  - `fsboard.release_layout_share` must be about 0.
  - Clips spelled by `0ba8` (matched by phrase) must agree with our extraction of the 281 dev videos.
  - Map the competition's `participant_id` to FSboard signers by phrase, so dev and test stay signer-disjoint.
  - Competition signers may include FSboard *test* signers. FSboard test is retired by the owner's rule, so this costs
    nothing, but it means FSboard test can never return as an in-domain test for v2.
- **Conversion.** Stream one parquet file at a time to a compact cache (pose 33, hands, nose/ears; no face mesh) and
  write it to R2.

**Route B, fallback, no new data: the release, recovered.**
- **What it reads.** `release_layout: "recover"` with `joints: 7`: wrist, thumb, index MCP and PIP, plus face points
  0–8, in every source alike.
- **Consistency.** Recovered release and our extraction produce identical 7-joint features. This is tested; the two
  builds agree to 0.02–0.04 hand units on these joints.
- **Limit.** v1 shows these joints carry enough for 0.065 CER in domain, through correlates. But **an avatar with wrong
  middle, ring or pinky fingers would pass**: an anti-favourability hole.
  - If used at all, a Route B instrument may grade only letters whose contrast is visible on the thumb and index
    finger.
  - Its letter list must be declared before reading.
  - I recommend it only as an interim, clearly labelled instrument.

**Route C: ask Google.** Report the defect to the FSboard authors (Kaggle discussion or the paper's contact) and ask
for a corrected release. This is an owner decision: sending a message.

**Not usable for training:** FSboard's 1,726 released train-split videos cover only 2 train signers plus the dev signer.
Test videos are forbidden.

### 5.2 Features (`fingerspelling_features.features_v2`)

- **Guard.** `fsboard.require_true_layout` refuses the released layout. `release_policy` recovers it only when the
  config says so.
- **Face as body reference.**
  - Nose (pose 0) and ear-to-ear width (pose 7–8; outer eyes × 1.6 as fallback). These survive in every source,
    including phone close-ups with shoulders cut and Route B.
  - No shoulder, elbow or arm features. This is the arm-features policy: a letter must come from the hand (G3a), and
    arms are framed differently by phone and studio (§3.1 #5).
- **Canonical mirror, label-free.**
  - The spelling hand is the slot detected clearly more often, else the higher one.
  - It is mirrored so that its median wrist is on the image left of the nose.
  - Tested: invariant to a mirror with or without label swap, to a left-handed signer, and to canvas, scale and shift.
- **Hand shape.** Wrist-relative, scaled by wrist to index MCP (joint 5), which is present in both routes. In-plane
  rotation is kept (H/U, P/K, G/Q).
- **Wrist.** Face-relative, clipped to ±4 face widths.
- **Also:** `present`, and first differences.
- **Every feature is 0 when the hand is absent**, so a no-hand clip is a constant input.
- **Dimensions:** 89 (21 joints), 33 (7 joints). 2D only. z is re-examined on Route A data before any use, because the
  §2.3 z finding is void.

### 5.3 Training changes (in `fingerspelling_l1.py`, behind config keys; v1 configs unchanged)

- **No-hand negatives.** `no_hand_negative_p` (draft 0.05): the clip with both hands removed, and an empty CTC target.
- **Speed.** Stretch range 0.45–1.3 (v1: 0.8–1.25), so up to about 2.2× faster reaches G5-like rates.
- **Hand noise.** `hand_noise` (draft: sd drawn up to 0.05 hand units per clip). Calibrated by §3.1 #6, which showed
  that resolution costs only about 0.02.
- **Word-crop curriculum.** This is **not coded yet**; it needs alignments.
  - Stage 1 is trained on whole clips.
  - Its CTC peaks on train clips then cut single-word and multi-word crops: 0–5 frames of margin, no lead-in.
  - Crops are about 30% of stage-2 items.
  - This targets the 0.19 word-cut CER.
- **Second hand.** Add the other hand at a low share as a synthetic distractor (a copy of the hand's own trajectory,
  mirrored and lowered). Also move the tie-break to the hand whose wrist moves more. To build and test with the crop
  stage.
- **Kept from v1:** CTC with greedy decoding and no language model, the conformer, and checkpoint choice on dev.

### 5.4 Gates and controls for v2

**Before training:**
- The data layout check (Route A).
- The extractor check on the 281 dev videos must already hold for v2's *features*. Compare features of the recovered
  or competition landmarks against ours, frame-aligned, with a per-feature error bar fixed in the rule.

**After training:**
- The 5(e) CER gap ≤ 0.05 on the same 281 clips. They must not be in v2's training data: hold out signer 0ba8 by name
  in Route A.
- **G3a on dev before declaring.** Expected below 0.5 letters per clip once negatives are in.
- **New controls:**
  - a no-hand-plus-pose-removed control (a constant input);
  - a second-hand distractor control.

**In-domain test.** FSboard test is retired. v2's in-domain held-out set must be new:
- Route A: a hashed set of competition participants never used for checkpoint choice.
- Route B: FSboard's untouched `validation` split, with the owner's permission, since it has not been opened.

## 6. A new, independent cross-domain gate

**Is G5 still independent?** G5's single read was of a model fed the wrong layout, so its CER says almost nothing about
G5's content. But this diagnosis used G5's distribution: speed, cut, two hands. Recommendation: keep G5 as a
**secondary, disclosed** gate, read once, and make the primary gate new.

| Candidate | What | Licence | Fit |
|---|---|---|---|
| **FLEURS-ASL-FS** (`googleai/fleurs-asl`, Kaggle; Tanzer 2024, arXiv 2408.13585 and 2408.07065) | 1,749 sentence videos by 5 Certified Deaf Interpreters. `fs_terms`: 2,843 fingerspelled terms (2,818 of 2+ letters, 19,330 letters) in 1,273 sentences. Sentence start and end times, no letter or span times. 26.6 GB. | **CC BY-SA 4.0**, confirmed on the dataset page; responsible-use requests | **Primary.** Signers unseen by FSboard, ASLLRP and our renders. Accessible now with the existing Kaggle sign-in (metadata fetched). |
| ChicagoFSWild / ChicagoFSWild+ (TTIC) | 7,304 / 55,232 in-the-wild sequences, 160 / 260 signers, letter labels, train/dev/test partitions | **Not stated** on the official page; videos are referenced by URL (YouTube, deafvideo.tv) | Best in-the-wild gate, but the licence is unresolved. Needs a written OK from TTIC (an owner message). |
| 2M-Flores-ASL (held) | 236 hyphen-spelled words, essentially 1 signer, sentence-level gloss, no span times | CC BY-SA 4.0 | Small, secondary; same scoring as FLEURS |
| ASLLVD letters (held) | 72 isolated citation clips | Research only | Report only (already planned) |
| Fresh ASLLRP partition | None: G5 already took every `fs-` span of all 4 signers and all partitions | — | Not available |
| How2Sign | No fingerspelling marks | BY-NC | Unusable without annotation |

**FLEURS-ASL-FS scoring.** There is no span timing, so the read is sentence-level, declared before reading:
- **Read.** v2 reads each sentence window with fs terms (from `start_time_sec` to `end_time_sec`), through our
  extractor at native fps.
- **Term CER.** For each term (letters only), the best-matching substring of the reading's letters by edit distance.
  Pooled, resampling sentences and reporting signers.
- **Chance.** The same term CER against readings of *other* sentences (a fixed derangement). Substring matching is
  generous, so the gate is relative to chance.
- **False alarms.** Letters per second on the 476 sentences without fs terms, which are lexical signing.
- **Sequence CER.** The concatenated terms against all letters of the reading, reported as the strict figure.
- **Proposed gate:** term CER upper bound ≤ G1-equivalent + 0.15, **and** ≤ chance − 0.40, **and** false alarms below a
  bound fixed from FSboard dev no-hand and lexical controls. Thresholds are to be set in the v2 rule before any FLEURS
  read.
- **Training implication.** The read is meaningful only if v2 stays blank on lexical signing. Add lexical-sign
  negatives with empty targets, from isolated-sign sources licensed for recognition (ASL Citizen's recognition licence,
  WLASL C-UDA, Sem-Lex terms), or report false alarms only.
- **Licence.** BY-SA attaches to adaptations of the data. Extracted landmarks stay private in R2, the instrument's
  weights do not contain the data, and published figures carry attribution. Read the BY-SA scope once before
  publishing any derived landmark.

## 7. Cost (one L40S at $1.09/h; Mac work is free)

| Item | Route A | Route B |
|---|---|---|
| Convert competition landmarks (≈190 GB, streamed) | Mac about 4–5 h, or a CPU pod about $1 | — |
| Train stage 1 (≤ 5 h budget, as v1: 105k steps in 3.5 h) | about $4–5.5 | about $4–5.5 |
| Stage 2, word crops (about 2 h) | about $2.2 | about $2.2 |
| Validate plus controls | about $1 | about $1 |
| FLEURS-ASL gate extraction (26.6 GB, about 7 h of video, about 3 h with 4 workers) | Mac | Mac |
| **Total GPU** | **about $8–10** | **about $7–9** |

**This diagnosis cost $0:**
- no pod;
- R2 storage added 2.9 GB (about $0.04 a month);
- Mac CPU about 3 h.

## 8. Decisions for the owner

1. **Route:**
   - A: accept the Kaggle `asl-fingerspelling` rules and confirm the licence;
   - B: interim, with the letter restriction;
   - or both.
2. **Report the defect to the FSboard authors?** This is a message on the owner's behalf; it needs the owner's yes.
3. **FLEURS-ASL-FS as the primary new gate, with G5 secondary and disclosed?**
4. **ChicagoFSWild:** write to TTIC for a licence statement?
5. **FSboard `validation` split:** use it as Route B's new in-domain test (unopened so far)?
6. **Store `prerequisites/extractor-check.json` (failed) under `runs/l1-v1/`?** The rule's record would then show the
   failure explicitly. It is write-once.
7. **The rule's void findings (§1.3).** They need an erratum in `fingerspelling_instrument_rule.md`. I did not edit the
   declared file, because its SHA is the validate key.

## 9. Files, commits and R2

**Commits on `fingerspelling-l1-v2-diagnosis`:** aa54969 (tools and v2 draft), then this report.

**Code:**
- `scripts/fingerspelling_l1_diagnose.py` (new).
- `signtranslator/data_engineering/fsboard.py`: `released_windows`, `release_layout_share`, `recover_released`,
  `require_true_layout`.
- `signtranslator/data_engineering/fingerspelling_features.py`: `features_v2`, `canonical_v2`, `face_reference`,
  `hand_noise`.
- `scripts/fingerspelling_l1.py`: v2 config keys `features`, `joints`, `release_layout`, `hand_noise`,
  `no_hand_negative_p`.
- `scripts/legacy_holistic_arrays.py` and `scripts/fingerspelling_landmarks.py`: `rotation="auto"`.
- `configs/fingerspelling/l1_v2_draft.json`.

**Tests:** `tests/test_fingerspelling_l1_diagnose.py`, 23 tests. The existing L1 and FSboard suites pass with
`-W error`.

**R2, all written once:**
- `acquisition/2026-10-17-v1/fsboard-v1-devvideo/daun_v3-train/*.mp4`: 281 dev-signer videos, 2.74 GB, MD5-verified.
- `acquisition/2026-10-17-v1/fsboard-v1-devvideo/MANIFEST.json`: SHA-256 per file, attribution.
- `acquisition/2026-10-17-v1/derived/fsboard-v1-devvideo-holistic-v1/*.npz`: 281 extractions, plus
  `holistic_versions.json` and `README.json`.
- `training-runs/fingerspelling-l1-v1/diagnosis/2026-12-26/`:
  - `extractor-check-dev-0ba8.json`
  - `dev-probes.json`
  - `distribution-stats.json`
  - `noise-calibration.json`

## 10. Coordinator decisions (2026-12-26) and follow-up

The coordinator confirmed the defect independently on `cache-v1/daun_v3/train` shard 00000 (maximum difference 0.0).

| # | Decision | What was done |
|---|---|---|
| 6 | **Yes**: store the failed extractor check | Written once to `training-runs/fingerspelling-l1-v1/runs/l1-v1/prerequisites/extractor-check.json`: `passed` false, `cer.within_0_05` false, pointers to this report. `grade` now lists it as `failed`. Its `written_utc` field says 20:40Z; the actual write was 20:24 UTC (the value was typed before the clock was read). |
| 7 | **Yes**, as a separate erratum | `reports/fingerspelling_instrument_rule_erratum.md`. The declared rule file is unchanged. `HAND_Z_SIGN` is marked void in the code (no behaviour change). |
| 3 | **Yes**: FLEURS-ASL-FS is the primary gate, evaluation only | Built by `scripts/fingerspelling_fleurs_gate.py`. No model is run on it. |
| 5 | **Yes**: the FSboard validation split becomes v2's in-domain test | Kept unopened. Route A cannot read it, because it exists only in the released layout (see the v2 rule §1). |
| — | G5 stays a secondary gate, with the disclosure | — |
| — | Draft v2 rule written | `reports/fingerspelling_instrument_rule_v2.md` (not declared). It includes Route B's restricted letter list: A C G H K L P Q X Z, plus D conditionally. |
| — | v2 code finished | `dominant_slot_v2` (articulation), `second_hand_distractor`, word-crop stage (`crop_window`, `crop_features`, the `align` command), no-hand empty-target clips |

## 11. Follow-up on 2026-12-27 (UTC): FLEURS gate built, Route A data, identity

**FLEURS-ASL-FS gate set** (`scripts/fingerspelling_fleurs_gate.py`; counts in
`reports/fingerspelling_fleurs_gate_summary.json`; no model run):
- **Content:**
  - 1,749 sentences: 1,273 with fingerspelling, 476 without.
  - 2,843 terms (2,818 of 2+ letters), 19,322 letters.
  - 5 interpreters, 7.3 h, 746,610 frames at 30 fps.
- **Extraction:** documents come at 60, 30 or 24 fps. A first pass read the 30 and 24 fps documents every second
  frame (15 and 12 fps). Those 134 extractions were deleted and redone at full rate (`target_fps` 30).
- **R2:** 495 videos (26.6 GB, write-once, ETag-verified), 495 extractions, and the gate set, all under
  `acquisition/2026-10-17-v1/fleurs-asl-v1/`.

**Route A data** (`scripts/asl_fingerspelling_2023.py`):
- All 121 competition files converted: 120,165 sequences and 19.85M frames into a 3.77 GB private cache. **Every file
  passed the true-layout guard.**
- The raw metadata (CSV and JSON) is in R2.
- The raw 189 GB parquet mirror is **not** made: the uplink is about 1.6 MB/s, which means about 33 h.

**Identity and exclusions:**
- 114 of 117 participants map one-to-one to FSboard train/dev persons.
- No participant is an FSboard validation or test person.
- 3 participants are unmapped and excluded.
- 164 sequences that spell validation-or-test-only phrases are excluded by prompt hash.
- The parity person 0ba8 is excluded.
- Full counts are in the v2 rule draft §1.2.

**New finding** (erratum, "signer identity across studies"):
- FSboard signer ids are global: 147 ids = 147 signers.
- 6 of v1's 12 dev keys trained under the other study.
- The extractor-check signer 0ba8 was a v1 training signer.
- v1's test split is unaffected.

## 12. Review fixes (2026-12-27)

All blockers and should-fix items are addressed on the branch. Details are in the v2 rule draft.

**Blockers:**
- **B1:** the distractor is detected only when the spelling hand is, and slot choice is articulation-first. Tested at
  presence 0.5, 0.7 and 0.79.
- **B2:** v2 has its own rule, run prefix and command (`scripts/fingerspelling_l1_v2.py`):
  - a code-digest pin;
  - Route A test persons read from the training cache;
  - Route B reads FSboard validation;
  - a FLEURS windowed reader and scorer covering all 1,749 sentences;
  - `gates_v2` with every gate.
- **B3:** a separate job, `runpod/fleet/fingerspelling_l1_v2.sh`, that checks split SHAs and the rule SHA plus code pin.

**Should-fix items:**
1. Dev and test phrases are excluded from training. This leaves 37,826 training sequences.
2. Two never-trained controls are added: rest hand and frozen shape.
3. Route A protections are asserted on the entries, with mutation tests.
4. Fixed-split gate corpora skip the training rules.
5. FLEURS thresholds are fixed.
6. Route B's letters are re-derived as A, G, H, K, L, P, Q, Z, plus D conditionally; a mixed layout is refused.
7. The word-crop stage is removed.
8. The layout guard is inside `features_v2`.

**New finding:** Route A's G0 parity preview fails (0.144 hand units against 0.06). The competition landmarks differ
from our extractor more than FSboard's release does (rule §6). A decision is needed before declaration.

**G0 redefined** (coordinator's decision, 2026-12-27):
- **The new G0** is a downstream extractor-transfer gate, read by `validate`. On the parity person's clips, the model
  reads our extraction and the training source's copy of the same recordings at clip level.
- **Gate:** paired-bootstrap upper bound of CER(ours) − CER(source) ≤ 0.05, upper bound of CER(ours) ≤ 0.30, and at
  least 50 clips.
- **The raw landmark comparison** (0.144 / 0.41) is report only. `start` no longer consults it.
- **Route C** (our extraction of FSboard train videos) is documented as the fallback if G0 fails, with its cost.
  FSboard's public release lacks those videos for 144 of 147 signers.

## 13. Coordinator decisions after the parity diagnosis (2026-12-27)

1. **Hand shape is centred on the joint centroid** (translation only). The unit is the clip's median centroid size.
   Rotation is not normalised.
2. **One fixed temporal low-pass, 12 Hz (−3 dB, Gaussian).**
   - Derived from Route A training clip rates only: p99 7.94 signed characters/s, × 1.5 margin.
   - It is applied identically by every v2 reader.
   - At 30 fps it is nearly the identity, so jitter is left to G0.
   - Gaps of ≤ 2 frames are bridged for the filter's input only; missing hands stay missing.
3. **The G0 signer is now `fsboard:0bea`** (participant 112), chosen by a fixed rule: the most same-clip competition
   copies among the train-split signers with public videos, other than 0ba8.
   - Counts: 760 of 768, against 03ad's 473 of 677.
   - 0ba8 is diagnostic only.
   - Both are excluded from train, dev and test.
   - The split files were rewritten write-once as `v2-split-v2` (`exclude_signers.json` SHA
     `7af939f6…6e312e`).
   - `g0-prepare` fetches and extracts 0bea's videos only after declaration.
4. **Route A training size:** 36,672 sequences from 75 persons; dev 6,264 (7); test 8,557 (11).

## 14. Phrase rule reversed (coordinator, 2026-12-27)

**The rule:**
- Training keeps every phrase.
- Dev and test, and therefore G1 and checkpoint choice, hold only sequences whose phrase never occurs in training (by
  hash).

**Route A** (`reports/asl_fingerspelling_2023_route_a_counts_v4.json`):

| Split | Sequences | Persons |
|---|---|---|
| Train | 74,117 | 94 |
| Dev | 1,845 | 6 |
| Test | 2,393 | 9 |

**G0's absolute bound** uses only 0bea clips with a phrase unseen in training when ≥ 50 exist. By metadata: 434 of the
760 same-clip pairs. The paired difference uses all clips.

## 15. Re-review fixes on 1e429bb (2026-12-27)

**Blockers:**
- **B1, G4:** the rate is computed over the whole clip, the stretch is capped at 2.0, and clips are read windowed with
  no truncation.
- **B2, G0:** both bounds are computed on the phrase-unseen clips (428 by metadata), with one paired bootstrap.

**Should-fix:**
1. Student-t person bound for G1.
2. Letters-only phrase key everywhere.
3. The distractor slot is decided first.
4. An authored rest hand.
5. Unpaired FLEURS sentences fail reconciliation.
6. `validate` reads once, writes a start marker and checks the manifest against the declaration.
7. The extraction code is pinned, and G0 checks its extraction manifest.
8. v1 `train` refuses v2 configs.
9. Mutations N5, N12 and N20 are now caught.

**Nits:**
- The counts are reproducible with `scripts/fingerspelling_l1_v2_counts.py`.
- One copy pairs once.
- Route B uses the split file's held-out persons, never the test index.
- Two disclosures added: FLEURS clustering, and G4b's forced deletions.

**Route A now:**

| Split | Sequences | Persons |
|---|---|---|
| Train | 74,117 | 94 |
| Dev | 1,796 | 6 |
| Test | 2,351 | 9 |

**Low-pass:** p99 7.95 on the final training set gives a 12 Hz cutoff (unchanged).

## 16. Third-review fixes on 450dd7d (2026-12-27)

1. **Preflight before the once-only validation marker.** It checks the checkpoint, the FLEURS and G5 pins, the FLEURS
   id parse, chance partners and counts, the complete G0 manifest, and (Route B) the validation cache. The job runs
   preflight before validate. Short inputs are read in batches, identical to one-at-a-time reads (tested).
2. **Route B rest hand:** authored with 21 joints and sliced to the route's joints. Tested on both routes.
3. **Mutations** P3, P13, P14, P16, P18, P19 and P20 are now caught, and so are the new ones (preflight order,
   batching, rest-hand slice, manifest completeness).
4. **g0-prepare:** it reads the pinned list of 768 videos. It is resumable, and its single manifest is written only
   when every video is extracted. It refuses to run once the manifest exists.
