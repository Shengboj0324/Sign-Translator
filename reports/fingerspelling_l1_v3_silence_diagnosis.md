# Instrument L1 v3: why it is silent outside phone-selfie video (diagnosis, 2026-12-27)

**Scope of this note.**
- v3's declared read (`training-runs/fingerspelling-l1-v3/runs/l1v3-a/validation/validation.json`, SHA-256 `df36f7c0…`)
  passed 17 of 18 gates.
- It **failed GX**: 0 of 93 citation letters read; all 93 readings empty, ASLLVD and WLASL alike.
- It is **silent on every studio set it reported**:
  - FLEURS term CER 0.98, with zero emissions on all 1,749 sentences;
  - 2M-Flores, CER 0.99.

  G5 (0.71) is the exception; it matches v2's 0.69.
- **What this note does not do:**
  - No declaration and no pod.
  - **No new model reading of GX, FLEURS, G5, 2M-Flores or any render.**
  - Model readings here use only training-side material:
    - competition train-split clips, transformed;
    - FSboard training person 03ad;
    - How2Sign c02 sentences from the training-side signers.
  - Everything else is landmark statistics.
- **Evidence:** `reports/fingerspelling_l1_v3_silence_diagnosis.json`.
- **Scripts:** `scripts/fingerspelling_l1_v3_silence/`.

## 1. Answer in one paragraph

v3 learned that **hands captured in studio or webcam video mean "no letters"**.
- **The confound:** every positive it saw came from phone selfie video, and every studio or webcam clip it saw (ASL
  Citizen, How2Sign) was an empty-target negative.
- **The cue:** the per-frame hand shape. In MediaPipe's output, capture domain is visible in the hand shape itself. A
  linear probe on the 42 hand-shape numbers separates v3's phone positives from its studio and webcam negatives on 86%
  of held-out frames.
- **The result:** GX, FLEURS and 2M-Flores frames land on the negative side, while phone video stays on the positive
  side even when shrunk to 20-pixel hands.
- **Same features without negatives:** v2 used the same features but had no studio negatives. It emits on studio video
  and reads names there above chance. v3 is silent on the same clips.
- **Ruled out by training-side readings:** resolution, framing, frame rate, wrist height and the rest envelope.
- **The renders are a GX-like input.** The avatar renders, measured from landmarks, look like GX: full body, both hands
  always visible, about 30-pixel hands. **v3 cannot grade them, and should not be used to.**

## 2. Evidence

### 2.1 What the sets look like (landmarks only; `landmark_stats`, `capture_probe`, `slot_choice`)

| Set | Capture | Hand size (centroid, px) | Spelling-hand presence | Other hand visible (frames) | Hand / face width | Wrist below nose (face widths) | Probe: P(negative), hand shape only |
|---|---|---|---|---|---|---|---|
| Training positives (competition, swapped) | phone selfie | 138 | 0.62 | 0.9% | 0.46 | 1.80 | **0.21** |
| G0 (FSboard, our clean extraction; reads at CER 0.037) | phone selfie | 292 | 0.88 | — | 0.49 | 1.33 | **0.27** |
| Training person 03ad, our clean extraction shrunk to 7% | phone, 20 px hands | 20 | 0.82 | — | — | — | **0.40** |
| Training negatives, ASL Citizen | webcam | 45 | 0.25 | — | 0.41 | 1.69 | **0.77** |
| Training negatives, How2Sign c02 | studio | 32 | 0.68 | — | 0.36 | 2.04 | **0.80** |
| **GX** (ASLLVD + WLASL citation letters) | studio | **20** | 0.98 | 58% | 0.32 | 3.18 | **0.73** |
| **FLEURS** | studio | 73 | 0.93 | 77% | 0.42 | 1.86 | **0.75** |
| **2M-Flores** | studio | 94 | 0.97 | 93% | 0.38 | 1.83 | **0.76** |
| G5 (tight fingerspelling spans) | studio | 39 | 1.00 | 87% | 0.35 | 1.52 | 0.59 |
| **Our avatar renders** (10 authored words, `fingerspelling-authored-v3`) | render, 768×768 full body | **32** | 1.00 | **100%** | 0.33 | 1.75 | **0.59** |

**The probe** (`capture_probe`):
- **What it is:** a logistic regression trained only on v3's training material (training positives against ASL Citizen
  and How2Sign negatives), per frame, on the v2 features.
- **Hand shape alone:** 86% held-out accuracy.
- **All 89 features:** 88%.
- **Wrist position alone:** 63%.
- **Velocities alone:** 51% (chance).
- **What separates the domains is the per-frame hand shape.** Part of this is content: lexical handshapes against
  letters.
- **But capture carries it too:**
  - **Studio fingerspelling scores negative-like:** G5's spans are pure fingerspelling (0.59), and GX's citation
    letters too (0.73).
  - **Phone fingerspelling stays positive-like at any resolution:** 03ad scores 0.35 at 87 px and 0.40 at 20 px.

**Feature ranges are not the problem.**
- No set has more than 2.5% of its frames' hand-shape features beyond 4 SD of v3's normaliser.
- None has more than 0.1% of its wrist features there.
- The mean wrist z-scores overlap.

### 2.2 v2 against v3 on studio fingerspelling, training-side signers only (`how2sign_c02_named_vs_plain_v2_vs_v3`)

**The data:** 120 How2Sign c02 sentences whose English holds a capitalised name (likely fingerspelled; unlabelled), and
120 without, drawn from the c02 signers. Neither set overlaps v3's training negatives. The names themselves are not
published.

| | Named sentences: letters/s | Named: share emitting | Plain sentences: letters/s | Name-term CER (chance) |
|---|---|---|---|---|
| **v2** | **0.96** | 0.85 | 0.58 | **0.742** (0.848) |
| **v3** | **0.028** | 0.025 | 0.000 | 0.988 (0.996) |

**v2 emits more where names occur, and reads them above chance.**
- v2's reading is weak and noisy (it emits on plain sentences too), but it is reading.
- **v3 is silent on both.** It erased studio fingerspelling together with studio false alarms.
- The only difference between the two in data is v3's negatives and its crops and holds. The crops and holds are all
  phone-domain.

### 2.3 Hypotheses tested by reading transformed TRAINING positives with v3 (`training_positive_transforms_v3`, `training_person_03ad_resolution_framing`)

**Positives (200 competition train-split clips):**

| Transform of training positives | CER | Clips with an empty reading |
|---|---|---|
| As trained | 0.008 | 0% |
| (c) Wrist moved down 1.4 face widths (GX's median height) | 0.010 | 0% |
| (d) Resampled to 24 fps | 0.016 | 0% |
| (b) Rest envelope: hand visible, rising from 3.5 face widths below the nose and returning | 0.014 | 0% |
| (b) Rest envelope with the hand absent | 0.012 | 0% |
| Every missing hand frame filled (clean-like presence) | 0.066 | 0% |
| **Embedded in How2Sign c02 signing (2 s before and after, face-aligned)** | **0.282** | **20%** |
| **Between two ASL Citizen lexical clips** | **0.160** | **14%** |

**Training person 03ad (60 FSboard clips re-encoded, our clean extraction; v3 and v2 give the same results):**

| Variant | Hand (px) | v3 CER | v2 CER |
|---|---|---|---|
| 30% scale | 88 | 0.008 | 0.010 |
| 15% scale | 43 | 0.026 | 0.025 |
| **7% scale (GX's hand size)** | **20** | **0.069** | 0.059 |
| 30% scale padded into a 16:9 landscape canvas | 87 | 0.008 | 0.008 |
| 15% scale padded into a 16:9 landscape canvas | 43 | 0.010 | 0.007 |

**Verdicts:**
- **(a) A learned shortcut from the negatives: supported, refined.**
  - The cue is the capture domain of the hand shapes, not presence or framing as such.
  - Studio signing **context** adds to it: a phone positive inside studio signing goes fully silent 14–20% of the
    time.
  - GX and FLEURS have both studio hands **and** studio context: 100% silent.
- **(b) GX read whole, with non-letter parts: ruled out as the cause.** The rest envelope does nothing to training
  positives. GX's long rest frames are still studio-captured.
- **(c) Scale and position normalisation: ruled out for the features.** Hand size down to 20 px, landscape framing and
  wrist height all read fine.
  - **Secondary risk, the slot choice in full-body framing:** in GX, the hand chosen as the spelling hand is the
    **lower** hand on 22 of the 61 clips where both hands are visible.
  - In phone video the other hand is almost never visible (0.9% of frames), so this was never exercised in training.
- **(d) Frame rate: ruled out** (24 fps reads at 0.016).

## 3. What this means for grading our renders

**v3 must not grade the avatar.**
- The authored-fingerspelling renders have the landmark profile of GX, measured from landmarks only:
  - full body;
  - spelling hand and other hand visible on 100% of frames;
  - hands of about 30 px;
  - hand-to-face 0.33;
  - about 2 s per word.
- Their hand shapes sit midway on the capture probe (0.59, like G5).
- GX, the closest real analogue, read **0 of 93**. A v3 grade of a render would very likely be "nothing emitted",
  which grades the reader, not the avatar.

**Can a landmark CTC trained on phone-selfie fingerspelling ever grade full-body renders?**
- **Not as trained.**
  - Capture domain is visible in the hand landmarks themselves.
  - Its only real fingerspelling is phone-selfie.
  - Every negative from another capture domain teaches it to treat that domain as silence.
  - Without such negatives (v2) it reads other domains weakly, and with false alarms: FLEURS term CER 0.46, G5 0.69.
- Renders are a **third** capture domain: CG hands, no motion blur, the model's own ideal geometry. Nothing yet
  measures transfer to it.

**Two realistic routes for grading:**
1. **Render for the reader: preferred, cheapest, testable.**
   - Grade the avatar with a **phone-selfie camera**: portrait, close-up, the signing hand large in frame at the
     training positives' height, the other hand out of frame.
   - This matches the domain where the reader is known to work. G0: our clean extraction of FSboard video reads at
     0.037. 03ad reads at any resolution or padding.
   - **It needs a render-transfer gate with known labels before any grade:**
     - drive the avatar's hand with **real training-side fingerspelling** (FSboard or competition landmarks retargeted
       to the rig);
     - render it with the grading camera;
     - re-extract it;
     - read it.

     The gap to the same clips' real readings is the render-domain error. This is the render analogue of G0, and costs
     only Mac time.
   - **Full-body renders stay ungraded by L1.** Their fingerspelling quality "inside the signing" stays with the human
     raters, as v3's scope already says.
2. **Train the reader across capture domains** (the v4 below). This is only worth it if full-body grading by a machine
   is required.

## 4. v4 proposal (not started; for decision)

**Principle: no capture domain may predict the label.** Every capture domain present in training must hold both
positives and negatives, or be absent.

1. **Negatives from the positives' own capture domain.**
   - **Source:** Kaggle `asl-signs` (Google ISLR 2023: PopSign phone recordings, 250 isolated signs, about 94k
     landmark sequences, 21 participants), as the main negative source.
   - **Owner action:** accept the competition rules, then read and record the licence.
   - Drop the ASL Citizen and How2Sign training negatives. Keep them as **reports** of studio and webcam false alarms.
   - Keep v3's crops and holds, which fixed in-domain holds (G3b′ 0.886, GI 0.894).
   - The no-hand and visible-rest negatives would come from the phone domain: competition clips' own lead-in and
     return, and asl-signs rest.
2. **Studio-domain positives, only if full-body machine grading is wanted.**
   - **The need:** labelled studio fingerspelling.
   - **Candidates and limits:**
     - ASLLRP spans outside G5 (research-only; G5 is already report-only);
     - 2M-Flores (glosses without timing; one interpreter; would need alignment);
     - How2Sign names (no letter labels).

     None is clean. A small labelled studio set is the real bottleneck.
   - **Rule if adopted:** studio negatives may return only in a share matched to the studio positives.
3. **Slot choice for full-body framing.** When both hands are visible, choose the spelling hand per span (the higher,
   more articulated hand near the face plane), not per clip. Add a two-hand full-body control to the gates.
4. **Gates.**
   - **The grading-camera render-transfer gate (§3 route 1) becomes the primary cross-domain gate.**
   - **GX, FLEURS and G5 are now seen,** so they are report only, disclosed.
   - **A fresh studio letter gate**, if route 2 is taken, needs a new source, for example newly recorded citation
     letters with consent.
5. **Cost:** one L40S run of about $5–8, as v3. The asl-signs data is free once the rules are accepted. The render-transfer
   gate is Blender time on the Mac.

**Recommendation:**
- Take **§3 route 1**: grade renders through a phone-selfie grading camera, after a render-transfer gate.
- Build **v4 step 1** (phone-domain negatives) only to remove the remaining false-alarm risk in that camera.
- Do **not** promise machine grading of full-body renders. That stays with the human raters unless labelled studio
  fingerspelling is obtained.

## 5. Disclosures

**Data reads:**
- **Model readings in this note** were made on training-side material only:
  - 200 competition train-split clips (transformed);
  - 60 FSboard clips of training person 03ad, downloaded from Kaggle for this note, re-encoded at lower resolution,
    and deleted after extraction;
  - 240 How2Sign c02 sentences of the training-side signers (extracted clean; not v3's training items).
- **Landmark statistics only:** GX, FLEURS, G5, 2M-Flores, the ASL Citizen gate signers and the 10 avatar renders.

**Caveats:**
- **The probe confounds content with capture.** FLEURS and 2M-Flores frames are mostly lexical signing. The studio
  fingerspelling evidence is G5 and GX against phone fingerspelling at matched resolution (03ad).
- **The How2Sign names are unlabelled.** "Named" means likely fingerspelling, not verified. v2's name-term CER of 0.742
  against 0.848 chance is weak evidence on its own. It is used here only for the v2-against-v3 contrast.
- **The c02 signers are the same people as v3's How2Sign negatives** (other sentences). Their silence could partly be
  signer-specific. GX's and FLEURS' signers were never negatives, and they are silent too.
