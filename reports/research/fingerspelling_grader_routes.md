# Fingerspelling grader: data, transfer and model routes

Research only: no code, no downloads beyond web pages. Sources were read on 2026-12-26/27 (UTC).

How to read this:
- **"Stated"** means the source says it, and the source is named.
- **"Inferred"** means my reasoning; it is marked as such.
- A licence is reported only as the official page states it. "Not stated" means I found no licence on the official
  page. It never means "free".

Internal facts used below come from `reports/fingerspelling_instrument_rule_v2.md` §6–7 and
`reports/fingerspelling_l1_v2_diagnosis.md` §5, §11–12.

---

## 0. Summary

1. **Our extractor gap is mostly framing and detection, not handshape.**
   - Our parity diagnosis found the competition copies hold a hand on 55% of frames, against our 90%.
   - Per-frame jitter accounts for some of the gap; DTW reduces it by 40%.
   - Wrist anchoring accounts for some more.
   - After a per-frame similarity fit, handshapes agree to **0.038 per joint**.
   - So the cheapest high-value step needs no new data or permission: search extractor configurations on the
     paired clips we hold, and make features and augmentation robust to those three gaps (§3).
2. **Nothing public gives a better ready-made grader.**
   - No RGB fingerspelling recogniser with released weights and a clear licence was found (§4).
   - The Kaggle 2023 solutions use landmarks only (that data was only landmarks), so they share the competition
     extractor's shift.
   - **OpenFS** (CVPR 2026) is the closest independent second opinion. Its pipeline is **legacy MediaPipe Holistic
     0.10.9, `model_complexity=2`**, the same family as our 0.10.14. Its checkpoints are public. But it is under the
     **OpenFS Non-Commercial Research License**.
3. **A static per-letter classifier is a sound grader for the 24 static letters** if three conditions hold:
   - It is trained on real people's images that we extract ourselves.
   - Its features keep orientation (H/U, K/P, G/Q).
   - It is never trained on our own renders.
   - The best-licensed source found is **ASL-HG** (Mendeley, **CC BY 4.0**, 10 signers, 36,000 images, A–Z plus
     digits; J and Z are photographed as static frames).
   - Literature puts signer-independent static-letter accuracy from landmarks at roughly **82–92%**, which is not yet
     good enough to grade alone.
4. **Ask Google first for corrected FSboard landmarks.** FSboard's released extractor matched ours to 0.02–0.04 hand
   units on the joints that survive. A corrected release would probably close the transfer problem better than
   anything else. OpenFS's README independently reports the same FSboard layout defect.

---

## 1. Datasets we could extract ourselves (raw video or images)

**Video, continuous fingerspelling**

| Dataset | Size / signers / letters | Media | Licence (as stated) | Access | Fit |
|---|---|---|---|---|---|
| **ChicagoFSWild / ChicagoFSWild+** (arXiv 1810.11438, 1908.10546; [TTIC page](http://home.ttic.edu/~klivescu/ChicagoFSWild.htm)) | 7,304 seqs / 160 signers; 55,232 seqs / 260 signers; A–Z plus a few special characters; letter sequence, no letter timing; train/dev/test partitions; hand boxes with signing/non-signing labels | JPG frames (`ChicagoFSWild-Frames.tgz`) + source URLs (YouTube, deafvideo.tv); 14 GB / 82 GB | **Not stated.** The page says only that the data sets "are being released publicly in the interest of improving digital interfaces for signers" and that people who find their own videos may contact the PIs. | Direct download, no sign-in or agreement mentioned | Best in-the-wild sequence data. Frames let us run **our** extractor. **Blocker:** no licence, and the content is third-party web video. Needs a written statement from TTIC (Livescu) before any training. Sequence recogniser only. |
| **FSboard** (arXiv 2407.15806; Kaggle `googleai/fsboard`) | 147 signers; train/val/test = 117/15/15 signers (paper) | Kaggle API lists videos plus MediaPipe Holistic landmarks; the description says the release "now includes the underlying RGB videos and val/test sets" | **CC BY 4.0** (Kaggle API licence field; paper) | Kaggle sign-in (held) | Our 2026-12-26 listing found videos only for the test split (retired) and 3 train signers (1,726 clips, 14 GB; one is parity person 0ba8). Those 3 signers are the only paired data (our extraction against the competition copy). |
| **Kaggle 2023 `asl-fingerspelling`** | 67k train + 53k supplemental seqs; 114 of 117 participants mapped to FSboard persons | Landmarks only | Our rule doc records **CC BY 4.0** after the owner accepted the rules. **I could not verify this from a public page:** the rules page needs sign-in, and the TF blog gives no licence. | Kaggle sign-in + rules (done) | Route A source. Different extractor: 0.144 median gap. |
| **FLEURS-ASL** (arXiv 2408.13585, 2408.07065) | 1,749 sentences, 5 interpreters; 2,843 fingerspelled terms; no span timing | Studio video, 26.6 GB | **CC BY-SA 4.0** (Kaggle API licence field, verified today) | Kaggle sign-in (held) | **Keep as the gate. Do not train on it**, or it stops being an unseen test. |
| **How2Sign** (arXiv 2008.08143; [site](https://how2sign.github.io/)) | ~80 h, 11 signers | Video (frontal, side), keypoints | **CC BY-NC 4.0** ("publicly available for research purposes only") | Google Drive links, no form | No fingerspelling span annotation is described. Letters would need our own span finding plus text alignment: weak labels, non-commercial. Low value. |
| **OpenFS FSNeo / processed data** (arXiv 2602.22949; [repo](https://github.com/AIRC-KETI/OpenFS)) | 8,175 synthetic sequences; also their own MediaPipe extraction of ChicagoFSWild(+) and FSboard videos | Keypoints (`.npz`), generated hand poses | The repo LICENSE ("OpenFS Non-Commercial Research License") covers "source code and released model checkpoints". It says the checkpoints give "no rights to the underlying datasets". It does not clearly cover the processed data, so treat that data as under the source datasets' terms. | Google Drive via `gdown`, no sign-in in the script | Processed keypoints come from their extractor, not ours. Synthetic poses are not real people. Comparison only. |

**Isolated signs (no letters, or nearly none)**

| Dataset | Licence | Letters? | Use |
|---|---|---|---|
| **ASL Citizen** | Microsoft Research License Terms: "non-commercial, non-revenue generating, research purposes"; no distribution | 0 letter glosses (our audit) | Negatives only (non-fingerspelling hand motion) |
| **PopSign v1.0** ([GT page](https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/)) | **CC BY 4.0** | None: 250 CDI word signs; fingerspelled takes are "atypical variants", outside the labels | Negatives only; 1.1 TB is not worth fetching for this |
| **NVIDIA "Signs" dataset** ([gated page](https://www.nvidia.com/en-us/gated-resources/trustworthy-ai-american-sign-language/dataset)) | NVIDIA Data License: use only "to advance access to technology for the Deaf community"; no redistribution; no open-source-licence contamination; approval by use case | Not shown to contain alphabet clips | Needs an application with name and email (owner action). Unclear value; not recommended now. |

**Static letter images (for a per-letter handshape classifier)**

| Dataset | Size / signers / letters | Licence (as stated) | Access | Fit |
|---|---|---|---|---|
| **ASL-HG** (Data in Brief 2026, [PMC12877850](https://pmc.ncbi.nlm.nih.gov/articles/PMC12877850/); [Mendeley j4y5w2c8w9](https://data.mendeley.com/datasets/j4y5w2c8w9/1)) | 36,000 JPG photos; **10 signers** (Dhaka, smartphone, indoor and outdoor); A–Z (J and Z as static positions) + 0–9; raw and MediaPipe-processed versions | **CC BY 4.0** (Mendeley page) | Public Mendeley page; no sign-in shown | **Best candidate.** 10 signers allow leave-one-signer-out (LOSO). Skip its processed copy and extract raw with our own pipeline. |
| **Cabana "ASL Image Dataset"** ([Mendeley 97yd3b5f5h](https://data.mendeley.com/datasets/97yd3b5f5h/1)) | Static letters only; signer count not stated; 192×192; includes keypoints (extractor not named) | **CC BY 4.0** | Public Mendeley page | Secondary; small crops, signer count unknown |
| **ASL Finger Spelling A/B** (Pugeault & Bowden 2011, "Spelling it out"; [page](http://empslocal.ex.ac.uk/people/staff/np331/index.php?section=FingerSpellingDataset)) | A: 5 users, 24 static letters, RGB + depth, ~131k samples (third-party count); B: 9 users, depth only | **Not stated** (the page has no terms) | Direct `cvssp.org` tarballs | Standard LOSO benchmark. Use only after the authors confirm terms. Depth-only B is useless for us. |
| **Kaggle "ASL Alphabet"** (`grassknoted/asl-alphabet`) | 87,000 images 200×200, 29 classes (A–Z, SPACE, DELETE, NOTHING); signer count not stated | **GPL 2** (Kaggle licence field) | Kaggle sign-in | Copyleft on data with unclear effect on models; likely very few signers (inferred from its uniform look; not stated). Not recommended. |
| **Kaggle "ASL Alphabet" (debashishsau)** | 4.6 GB, 29 classes, "pooled" from unnamed open datasets | CC0 claimed | Kaggle | **Unknown provenance.** It may re-license GPL or unlicensed images. Do not use. |
| **Sign Language MNIST** (`datamunge`) | 24 letters (no J/Z), 28×28 greyscale, made from 1,704 source photos plus 50+ augmentations each | **CC0** (Kaggle licence field) | Kaggle | 28×28 greyscale is too small for MediaPipe (inferred). Not usable for a landmark grader. |
| **Lexset "Synthetic ASL Alphabet"** | Rendered hands, 27 folders | "Data files © Original Authors": no licence granted | Kaggle | Do not use. |
| Massey 2D static ASL (Barczak 2011) | 2,425 images, 5 people | Not found | Massey repository | Too small; licence unknown |

**Not found:** a public, licensed, multi-signer video set of isolated alphabet letters (all 26, with J and Z motion).

---

## 2. Static vs dynamic grading

**Is a per-letter classifier a sound single-letter grader?** Yes for 24 letters, with conditions (reasoning, backed
where cited):

1. **Orientation must survive the features.**
   - H/U, K/P and G/Q differ mainly in hand orientation relative to the body.
   - Wrist-relative coordinates with in-plane rotation kept (as in `features_v2`) are right.
   - A per-frame similarity normalisation removes rotation. If one is used to fight extractor jitter, orientation must
     come back as a separate feature.
2. **Same extractor on both sides.**
   - ASL-HG photos are hand-centred, and MediaPipe **Holistic** needs a detected body to find hands.
   - So the image side will probably need MediaPipe **Hands** (inferred).
   - To avoid a new extractor gap, run **Hands** on the render's hand crop too. It is the same frame, read the same way
     on both sides.
   - Measure the Hands-vs-Holistic hand gap on our renders before trusting either.
3. **Never train on our own renders.** A grader that learns the avatar's version of each letter would pass a wrongly
   authored handshape. That is an anti-favourability hole. Renders are test inputs only.
4. **J and Z** need a trajectory check: the sequence recogniser, or a declared rule on the fingertip path.
5. **Words.** Real fingerspelling coarticulates: letters reduce and blend. A static classifier at hold frames is
   stricter than a human reader. That is acceptable as a grader, but word readability needs the sequence recogniser
   (and FLEURS as its gate).

**Reported accuracy (landmarks, signer-independent):**
- **ASL Fingerspelling A (Surrey), LOSO:** mean top-1 accuracy of **82.2–87.4%** across four model families (GCN,
  XGBoost on landmarks; ResNet-18 and ViT on images). The abstract does not say which model scored which. Source: a
  HamNoSys handshape benchmark, arXiv 2608.10588. The same abstract reports a "substantial reduction" from
  subject-dependent to LOSO on its own 15-person, 160-class set.
- **Unreviewed GitHub reports:**
  - 92.2% LOSO on the same 5-person Surrey set (folds 87.5–95.4%);
  - 63–84% across held-out sources;
  - MediaPipe misses the hand in ~3–5% of clean photos.
  - Treat these as anecdotes.
- **Inference:** about 85–90% per-letter accuracy on unseen real signers is the realistic ceiling for a small-data
  landmark classifier. Errors concentrate in the closed-fist group (A/E/M/N/S/T) and in C/O.
  - The avatar's citation-form holds are the easy case.
  - But a grader at ~88% cannot certify a letter alone.
  - Use it with declared per-letter confusion bounds, and report per-letter reliability (the instrument-skepticism
    rule).

**Synthetic-to-real evidence (avatar or render as input):**
- **NGT200** (arXiv 2409.15284):
  - Setup: a Ready Player Me avatar driven by 3D-LEX mocap, with **MediaPipe Holistic** on the avatar video.
  - Detection rate: 97.8% for the avatar against 97.6% for real video.
  - Adding avatar poses to training raised human-test accuracy (front view 0.14 → 0.43).
  - So MediaPipe landmarks from avatar renders sit close enough to human landmarks to help a recogniser.
  - This is the reverse of our direction (we train on real and test on the avatar), but it is evidence that the
    landmark bridge works.
- **Zhao et al., CVPR 2025** (arXiv 2503.19307):
  - The synthetic-to-real gap for hands is "large", unlike faces and bodies.
  - It is driven by **forearm**, **image frequency statistics**, **hand pose** and **occlusion**.
  - Practical consequence for us (inferred): render a realistic forearm and sleeve, avoid over-smooth shading, and keep
    renders at a realistic resolution. This matters more for an RGB grader than for landmarks, but it also affects
    MediaPipe's detection.
- Kim & O'Neill-Brown 2019 (W19-6615) is image augmentation of real video, not rendering. Not relevant.

---

## 3. Domain adaptation for the competition-trained model

**What is known:**
- No paper was found that trains a sign recogniser on one MediaPipe version or config and tests on another.
- Cross-estimator work compares estimators but does not test transfer:
  - Moryossef et al., CVPRW 2021, arXiv 2104.10166, compares OpenPose and Holistic.
  - arXiv 2604.24609 compares 8 estimators for SLT. It finds that estimators which miss hand keypoints more often
    score lower.
- Generic tools exist: keypoint-noise augmentation, skeleton UDA (e.g. arXiv 2207.08095) and test-time adaptation
  (TENT, arXiv 2006.10726).
- So the evidence is our own paired measurement. That measurement says the gap is detection sparsity, jitter and wrist
  anchoring; the handshape agrees to 0.038.

Options, ranked:

1. **Extractor matching** (no new data, $0, Mac CPU, about 1 day).
   - On the paired clips (competition copy against FSboard video), grid-search our extractor:
     - MediaPipe 0.8.x / 0.9.x / 0.10.x legacy Holistic;
     - Tasks `HolisticLandmarker`;
     - `model_complexity` 0/1/2;
     - `static_image_mode`;
     - smoothing on or off;
     - input downscale (e.g. 1920 → 960/640/480);
     - rotation handling.
   - Score each config on hand-presence rate (target ~55%) and per-joint error after time alignment.
   - If one config reproduces the competition copy (≤ 0.06 median), extract the renders with it.
   - **Inferred hint:** a 55% against 90% hand-presence gap is the signature of a lighter or lower-resolution hand
     path, or no tracking. That is testable.
   - **Risk:** Google may have used an internal build that no public wheel matches. Old wheels may not install on
     macOS arm64 or current Python; use a Linux CPU pod if so.
   - **Rule hygiene:** use only the parity person or the other two signers. Choose the config before any gate is read.
2. **Robust features and augmentation** (in the planned Route A run; no extra cost).
   - **Detection sparsity.** Either train and read only hand-present frames (drop missing frames, as many Kaggle
     solutions did), or randomly drop hand frames to the 40–60% range during training.
   - **Jitter.** Add per-joint temporal noise matched to the measured jitter spectrum, or apply the same light temporal
     smoothing to every source at read time.
   - **Wrist anchoring.** Use hand-internal normalisation (centroid or palm plane) for shape, plus a separate,
     coarse orientation and location channel. Our diagnosis listed "centroid centring" as an undecided option.
   - G0 remains the judge.
3. **Small paired fine-tuning or consistency.**
   - Use the 2 non-parity train signers' clips: our extraction against the competition copy of the same recording.
   - Add a consistency loss (same CTC target, matched encoder features) or a short fine-tune on our extraction.
   - **Size:** about 1,000+ clips (inferred from 1,726 across 3 signers).
   - **Risk:** 2 signers, phone video. It may teach invariance to their extraction quirks rather than to renders. G0 on
     0ba8 stays the test.
4. **Learned landmark translator** (ours → theirs). **Not recommended.** A learned mapping with enough capacity can
   "correct" a wrong handshape toward a typical one: a favourability hole. If ever used, limit it to per-joint affine.
5. **Test-time adaptation on renders** (TENT/AdaBN). **Reject for a grader.** Adapting on the generator's output lets
   the grader drift toward reading it favourably.

---

## 4. Video (RGB) recogniser on renders

| Candidate | Input | Weights | Licence | Verdict |
|---|---|---|---|---|
| Kaggle 2023 **1st place** (Henkel/Hanley; [repo](https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution)) | MediaPipe landmarks (130: hands + arms) | **Not released** (you train it yourself; only out-of-fold predictions are shipped) | Code **Apache-2.0** | Landmark-only, the same competition extractor shift. Useful only for its recipe (Squeezeformer, FingerDropout, TimeStretch, CutMix). All competition solutions are landmark-only, because the competition gave only landmarks (inferred from the data format). |
| **OpenFS** (Cha, Kim, Park; CVPR 2026; arXiv 2602.22949) | **Hand keypoints** from legacy `mp.solutions.holistic`, **mediapipe==0.10.9**, `model_complexity=2`, `static_image_mode=False`, conf 0.5, x/y in pixels; YOLO person crop for multi-person; keeps a hand only when the wrist is above the elbow | **Released** (`recognizer`, `recognizer_plus`, `recognizer_fsboard`, Google Drive) | **OpenFS Non-Commercial Research License**: "solely for non-commercial research and educational purposes"; commercial use needs written permission | **Best independent second opinion.** We can run **their own** preprocessing on renders, so it has no extractor shift by construction. Letter accuracy with synthetic data: 77.7% ChicagoFSWild, 74.6% ChicagoFSWild+ (in the wild). Instrument only, never shipped. Needs the owner's acceptance of the NC terms. |
| Shi et al. ICCV 2019 iterative attention ([repo](https://github.com/chevalierNoir/asl-iter-attn)) | RGB + optical flow | None found | No LICENSE file | Not usable |
| SHuBERT (ACL 2025, arXiv 2411.16765; [repo](https://github.com/ShesterG/SHuBERT)) | MediaPipe crops → DINOv2 hand/face features + pose | Google Drive | Code "primarily MIT"; **weights' licence not stated**; trained on ~1,000 h of web ASL | Reports fingerspelling *detection*, not recognition; would need fine-tuning on fingerspelling data. Not a ready grader. |
| SignGemma (Google) | Video | **No public weights found** (preview or interest form only) | — | Not available |

**Inferred conclusion:**
- An RGB grader would face the larger appearance gap (Zhao et al.). There is also no licensed fingerspelling RGB
  checkpoint.
- Landmarks remain the right bridge.
- OpenFS is the one external model worth running.

---

## 5. Ranked recommendation

| Rank | Build | Data / permission | Cost and time | Key risk |
|---|---|---|---|---|
| **1** | **Extractor-matching grid** on paired FSboard clips (§3.1); then lock features (§3.2) before training Route A | None new; held data; choose before any gate read | $0; Mac or 1 CPU pod; ~1 day | No public config reproduces Google's extractor |
| **2** | **Route A run with robust features and augmentation** (§3.2), optional paired consistency on the 2 non-parity signers (§3.3); **G0 decides** | Held | One GPU run as already planned (~hours, <$10 inferred) | G0 still fails: the gap is beyond augmentation |
| **3** | **Static handshape classifier** for the 24 static letters: ASL-HG (CC BY 4.0) extracted with our pipeline (Hands on crops); LOSO over 10 signers; per-letter reliability; used as a second grader for single letters and for the hold frames of words | ASL-HG download (public Mendeley; no sign-in shown; CC BY 4.0 means attribution). Optional: Surrey A **after** written terms from Pugeault/Bowden | $0–2; Mac CPU; 1–2 days | ~85–90% ceiling on unseen people; photo-to-render gap; Hands vs Holistic gap; J/Z not covered |
| **4** | **OpenFS second opinion**: run its preprocessing and `recognizer_plus` on renders; report letter accuracy beside ours | **Owner:** accept the OpenFS Non-Commercial Research License for evaluation only. Google Drive download, no sign-in. ChicagoFSWild itself is not needed for inference. | $0; CPU or 1 small GPU; ~1 day | NC licence; trained on licence-unstated web data; pixel-unit inputs depend on render resolution; the wrist-above-elbow gate may drop low-held letters |
| **5** | **Ask Google** (below), and **ask TTIC** for ChicagoFSWild terms | Owner messages | $0; weeks | No reply, or the answer is "consent forbids" |
| Not now | RGB grader; test-time adaptation; training on our renders; a learned translator; Sign Language MNIST, Lexset, the GPL or pooled Kaggle sets, How2Sign, NVIDIA Signs | — | — | Favourability, licence or provenance, as above |

**What to ask Google** (FSboard authors: Georg et al., or the Kaggle dataset discussion). Order by value:

1. **Corrected FSboard landmark files for all train and validation signers.**
   - Why: on the joints that survive the defect, the FSboard release matched our extractor to **0.02–0.04** hand units,
     against 0.144 for the competition copy.
   - A corrected release is therefore probably extractor-matched training data for 117 signers under CC BY 4.0. That
     would remove the transfer problem rather than patch it.
   - Cite the defect precisely: x/y/z are shifted slices of one row, and pose shows 25 points.
   - OpenFS's README independently reports "pose tracks with 25 landmarks instead of the expected 33" and a "possible
     … interleaved layout", citing a Kaggle discussion. So the defect is public.
2. **The exact extraction configuration of the 2023 competition landmarks.**
   - Ask for the MediaPipe version or build, the Holistic options (`model_complexity`, `static_image_mode`, smoothing,
     refine), input resolution or downscale, rotation handling, frame sampling and the hand-ROI path.
   - Why: with it we can extract renders with their pipeline, and Route A's model transfers by construction. It is
     also cheap for them to answer.
3. **FSboard train-split videos** (144 of 147 signers are missing).
   - Why: Route C, training on our own extraction.
   - Ask only if 1 fails. It is the largest request and may be blocked by consent.
4. **Optional: the FSboard ByT5 baseline weights** (11.1% CER, landmarks), as a third opinion.
   - Lower value: they carry the same extractor question as the competition data.

**Also ask TTIC (Karen Livescu):**
- the terms for ChicagoFSWild(+) frames (training a private evaluation instrument, never redistributed);
- and, if allowed, use of OpenFS's FSWild-trained checkpoint by extension.

---

## 6. Sources

**Datasets:**
- TTIC ChicagoFSWild page: http://home.ttic.edu/~klivescu/ChicagoFSWild.htm
- FSboard paper: arXiv 2407.15806 (https://arxiv.org/html/2407.15806v1)
- FSboard Kaggle metadata: https://www.kaggle.com/api/v1/datasets/view/googleai/fsboard
- FLEURS-ASL Kaggle metadata: https://www.kaggle.com/api/v1/datasets/view/googleai/fleurs-asl
- TF blog on the 2023 competition (no licence stated):
  https://blog.tensorflow.org/2023/05/american-sign-language-fingerspelling-recognition.html
- How2Sign: https://how2sign.github.io/
- ASL Citizen licence: https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/
- PopSign v1.0: https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/
- NVIDIA data licence (PDF):
  https://www.nvidia.com/content/dam/en-zz/Solutions/events/NVIDIA-Data-License-for-ASL-Project-(4Feb2025).pdf
- ASL-HG: https://pmc.ncbi.nlm.nih.gov/articles/PMC12877850/ and https://data.mendeley.com/datasets/j4y5w2c8w9/1
- Cabana dataset: https://data.mendeley.com/datasets/97yd3b5f5h/1
- Pugeault & Bowden: http://empslocal.ex.ac.uk/people/staff/np331/index.php?section=FingerSpellingDataset
- Kaggle licence fields:
  - `datamunge/sign-language-mnist`
  - `grassknoted/asl-alphabet`
  - `lexset/synthetic-asl-alphabet`
  - `debashishsau/aslamerican-sign-language-aplhabet-dataset`
  - `ayuraj/asl-dataset`

**Models:**
- OpenFS:
  - https://github.com/AIRC-KETI/OpenFS
  - its `LICENSE`, `requirements.txt` (mediapipe==0.10.9), `preprocessing.py`, `preprocessing_fsboard.py` and
    `scripts/download/download_data_train.sh`
  - arXiv 2602.22949
- Kaggle 1st place: https://github.com/ChristofHenkel/kaggle-asl-fingerspelling-1st-place-solution
- SHuBERT: https://shubert.pals.ttic.edu/ and https://github.com/ShesterG/SHuBERT
- Shi et al. 2019: https://github.com/chevalierNoir/asl-iter-attn
- SignGemma availability thread: https://discuss.ai.google.dev/t/signgemma-availability/111432

**Transfer and accuracy:**
- NGT200: arXiv 2409.15284
- Zhao et al. CVPR 2025: arXiv 2503.19307
- HamNoSys handshape benchmark: arXiv 2608.10588
- Moryossef et al. 2021: arXiv 2104.10166
- Pose estimators for SLT: arXiv 2604.24609
- Skeleton UDA: arXiv 2207.08095
- TENT: arXiv 2006.10726
- Kim & O'Neill-Brown 2019: ACL W19-6615
