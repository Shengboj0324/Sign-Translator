# Instrument L1 v4: design draft (not declared; nothing trained)

**Status:**
- Draft, 2026-12-27.
- No training until the coordinator reviews it.
- v2's and v3's rules, code and runs stay frozen.
- v4 would get its own rule file, prefix (`training-runs/fingerspelling-l1-v4/`), command and job, as v3 did.

**Why:** `reports/fingerspelling_l1_v3_silence_diagnosis.md`.
- Every positive v3 saw came from phone-selfie video, and every studio or webcam clip it saw was an empty-target
  negative.
- Capture domain shows in the per-frame hand shape, so v3 learned that studio or webcam hands mean no letters.
- It read 0 of 93 GX letters and was silent on FLEURS and 2M-Flores.

**v4's principle:** no capture domain may predict the label.

## 1. Data

**Positives:** as v3.
- v2's Route A competition corpus (the same split files and test persons).
- v3's crops and held letters: the frozen v2 checkpoint's forced alignment of training clips, with holds at most 1 frame
  from peak + 1 and on a frame where the hand is visible.

**Main negatives: Kaggle `asl-signs`** (Google Isolated Sign Language Recognition 2023).
- **Licence:** CC BY 4.0; the competition rules were accepted by the owner on 2026-12-27; no redistribution of raw
  data, so it is kept in private R2.
- **Size:** 94,477 sequences of 250 isolated signs from 21 participants.
- **Capture:** phone recordings (PopSign) with Google's landmark pipeline, the same family as the positives.
- **How close the style is:** close, from landmarks only (§4). Hand presence (0.70) is in the swapped-detection range of the positives (0.58), not the clean range (about 0.9). The other hand is never visible, as in the positives. Hand size against the face is 0.456, against the positives' 0.463.
- **Shares** (by item, as v3's mix):

  | Share | Kind |
  |---|---|
  | 55% | full positives |
  | 15% | crops |
  | 10% | held letters |
  | **14%** | **asl-signs lexical sequences** |
  | **3%** | asl-signs lead-in and return segments with the hand visible |
  | 3% | no-hand |

**Demoted to report only:** ASL Citizen and How2Sign (webcam and studio).
- They are kept as false-alarm reports in both extraction styles, as in v3.
- **They are never trained on.** Training on them with no studio or webcam positives is exactly v3's shortcut.

**Spelling-hand choice per span.**
- v2 and v3 choose one hand per clip.
- In full-body framing the other hand is visible on 58–93% of frames. In GX, the chosen hand is the lower one in 22 of
  the 61 clips where both hands are visible.
- v4 chooses per window (about 1 s, with hysteresis): the hand that is higher and more articulated.
- It is checked on the positives (it must equal the per-clip choice there) and on a synthetic two-hand control.

## 2. Gates

**Fixed before any read, as for v3.**

| Gate | Set | Status |
|---|---|---|
| G1, G2, G4, G4b, GI, G3b′ | Route A test persons (v2's and v3's) | **not fresh**, disclosed. The bounds are v3's |
| G0 | 0bea clean FSboard video | as v2 |
| G3a, G3a′, G3c, G3e, G3f, G3g′ | as v3 | G3f, G3g′ and G3b′ motivated v3 and v4 (disclosed) |
| **GF-phone (fresh)** | asl-signs **held-out participants** (4 of 21 by a hashed split; never trained): lexical sequences, and lead-in and return segments with the hand visible | lexical ≤ 0.3, rest ≤ 0.1 letters per item (v3's bounds) |
| **RT (render transfer)** | the 200 training clips of `reports/fingerspelling_render_transfer_gate.md`, through the grading camera | **v3's thresholds, unchanged.** The clips are training clips for every version, so RT measures the render path, not new people |
| GX | ASLLVD + WLASL citation letters (full-body studio) | **report only, disclosed as seen** (v3 read them once). A large rise from v3's 0/93 would show the shortcut is gone; it is not a gate |
| GF-studio, GF-webcam | v3's How2Sign c04 and ASL Citizen gate sets | report only |
| FLEURS, G5, 2M-Flores | — | report only, seen |

**A fresh full-body or studio fingerspelling reading gate: there is none.**
- **ASLLRP:** G5 used every `fs-` span of every partition of the gloss manifest.
- **FLEURS and 2M-Flores** are seen.
- **How2Sign** has no letter labels, and its c02 named sentences were read by v2 and v3 in the diagnosis.
- **WLASL and ASLLVD letters** are GX.
- Before v4 is declared, one could check whether the ASLLRP sentence-sign table (`asllrp_sentence_signs_2025_06_28`)
  holds fingerspelled spans outside `gloss-manifest-v1`, which G5 drew from. **No candidate is assumed.**
- The only clean option is new recordings (citation letters and short words, full body, with consent), which is the
  owner's call.
- **Until one exists, v4 can be declared only for the selfie-camera grading path** (as v3-R), not for full-body renders.

## 3. Cost

- One L40S run of about $5–8 (as v3).
- asl-signs ingest and conversion: Mac and network, free.
- The asl-signs negatives replace about 11,000 ASL Citizen and How2Sign items. Items per epoch stay about the same.

## 4. Data facts (filled from `reports/asl_signs_2023_characterisation.json` and `reports/asl_signs_2023_identity.json`)

**Ingest** (`scripts/asl_signs_2023.py`; private R2 `acquisition/2026-10-17-v1/asl-signs-2023-v1/`):
- 94,477 sequences; raw parquet 56.42 GB. Each upload is checked by MD5 against the ETag and by length against the
  archive.
- 48 cache shards (0.69 GB); every array passed the true-layout guard.
- 48 ledgers.
- The archive was read in place over HTTP range requests; nothing large was kept on the Mac.

**Assumptions, disclosed:**
- **30 fps:** the files carry frame numbers only.
- **Image 480 × 640 (portrait 3:4):** face-mesh proportions against our own FSboard extraction give a width/height of
  0.757; the 21 participants range from 0.64 to 0.80.

**Landmark statistics, medians** (`reports/asl_signs_2023_characterisation.json`; asl-signs is 1,200 sequences from all
21 participants):

| | asl-signs | Positives (competition, swapped) | ASL Citizen (swapped) | How2Sign (swapped) |
|---|---|---|---|---|
| Duration (s) | 0.70 | 5.30 | 2.63 | 5.36 |
| Spelling-hand presence | 0.70 | 0.58 | 0.24 | 0.80 |
| Other hand visible | 0.00 | 0.00 | 0.11 | 0.82 |
| Jitter step | 0.070 | 0.090 | 0.085 | 0.119 |
| High-frequency share | 0.357 | 0.245 | 0.307 | 0.274 |
| Hand / face | 0.456 | 0.463 | 0.415 | 0.352 |
| Wrist below nose (face widths) | 1.44 | 1.76 | 1.59 | 2.00 |

**Probes** (linear, hand shape only):
- **Content dominates the hand-shape separation:**
  - positives against v3's negatives: 85% held-out accuracy;
  - positives against asl-signs: 84%.

  Letters and lexical signs differ in shape.
- **Capture, with content matched, barely separates:** lexical phone (asl-signs) against lexical webcam and studio
  (ASL Citizen, How2Sign) reaches only **61%**, and the positives sit in the middle (0.47).
- **This revises the silence diagnosis.** Most of its 86% "capture" separation was letters against lexical content.
  - Capture still matters for letters: G5 and GX against phone letters, and 03ad shrunk to 20 px stays phone-like.
  - **But v4 cannot assume that asl-signs negatives cure the silence.** If v3 learned "lexical-looking hands mean no
    letters", lexical phone negatives teach the same.
  - v4 therefore needs a mitigation in the data: letter-like lexical signs flagged, with a share cap on initialized and
    letter-handshape asl-signs signs.
  - **v4 must also be checked on GX (report) and on the render-transfer gate before any claim.**

**Identity** (`reports/asl_signs_2023_identity.json`):
- **Participant ids:** no overlap with the fingerspelling competition, which uses a different numbering (0–254 against
  4–5 digits).
- **Landmark heuristic:** 2D hand-bone proportions and pose-face ratios; 114 competition persons, 13 of them held out
  (FSboard validation and test persons, 0ba8, 0bea, and Route A test persons present in the competition data).
  - same person, split in halves: p50 1.99, p95 3.34;
  - different persons: p5 3.88.
  - Every asl-signs participant's nearest held-out person is at **5.14 or more**, and nearest any-person at 3.71 or
    more.
  - **No participant is flagged.** It is a weak biometric, disclosed; no exclusion is needed on this evidence.

**Held-out split for GF-phone:** 4 of the 21 participants by SHA-256(`l1v4-aslsigns-v1:` + participant), fixed at
declaration.
