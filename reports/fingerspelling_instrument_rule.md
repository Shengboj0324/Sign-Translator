# Instrument L1 (fingerspelling recogniser): rule and read sketch

**Status: DRAFT, revised 2026-12-26 after an independent review (go with fixes 1–9, all applied).** Nothing has trained
or been read. The thresholds below are proposals for review. To declare the rule, the status line is changed to the
declared form with the time and reviewers, and the job's `FSL1_DECLARED` is set to this file's SHA-256.
`scripts/fingerspelling_l1.py validate` refuses to read any FSboard test signer while this file is a draft or its
SHA-256 differs.

**Order of work.** Training may start once fixes 1–3 hold and the FSboard source set is complete in R2 (section 2.2).
Grading the authored alphabet may start only when every stored result of section 6.1, "Required before grading", exists
and holds. `fingerspelling_l1.py grade` checks them and refuses otherwise. There is no waiver.

Code:
- `signtranslator/data_engineering/fsboard.py`: reader, splits, cache.
- `signtranslator/data_engineering/fingerspelling_features.py`: features.
- `signtranslator/models/fingerspelling_ctc.py`: model, decoding, CER, per-letter alignment, schedule.
- `scripts/fingerspelling_l1.py`: sources, cache, smoke, train, validate.
- `scripts/fingerspelling_g5.py`: the cross-domain set.
- `scripts/fingerspelling_landmarks.py`: the render-side extractor, degradation and the extractor check.
- `scripts/fingerspelling_render.py --variant forearm180`: the palm-orientation control.
- `runpod/fleet/fingerspelling_l1.sh`: the job.

Config: `configs/fingerspelling/l1_v1.json`. Tests: `tests/test_fsboard_loader.py` and
`tests/test_fingerspelling_l1.py`. Plan: `docs/research/fingerspelling_plan.md` §4 and week 2.

## 1. What the instrument is

**Model.** A conformer-style CTC recogniser with 12.3M parameters (8 blocks, width 256, 4 heads, depthwise kernel 17).
- It reads per-frame landmark features and outputs characters: a–z, 0–9, space and FSboard's punctuation.
- Decoding is greedy best-path CTC with **no language model and no autoregressive decoder**, so it cannot complete a
  name from spelling knowledge. Section 5(c) checks for spelling-prior leakage through the encoder.
- Sources: Conformer (Gulati et al. 2020, arXiv 2005.08100), Squeezeformer (Kim et al. 2022, arXiv 2206.00888), CTC
  (Graves et al. 2006), and the 2023 Kaggle ASL Fingerspelling competition's winning designs, which added a decoder.

**Training data.**
- FSboard (Georg et al., arXiv 2407.15806), Copyright 2025 Google, CC BY 4.0. MediaPipe Holistic landmarks, **train
  signers only**.
- The attribution travels in every manifest, checkpoint, start marker and validation file.
- Dev, used for checkpoint choice, is a fixed hashed 8% of train signers: SHA-256 of `fsboard-dev-v1:` plus the signer
  key.
- A signer key is `<study>:<signer_id>`. The two studies (`daun_v3`, `dmk_v3`) are separate collections, so their
  4-hex-digit ids are not assumed to name the same people. This is to be confirmed against the metadata when it
  arrives.
- L1 never sees renders, synthetic poses, ASLLRP, ASLLVD or 2M-Flores.

**Data access by command.**
- `cache` decodes every source shard, test included, for **format conversion only**: it writes cache files and logs
  counts, and computes no statistic or reading.
- `train`, `smoke` and `dry-run` read train shards only.
- `train` checks that train and dev signers are disjoint from test signers using the test cache files' JSON index
  alone; no test landmark is decompressed (tested with deliberately broken test arrays).
- Only `validate` reads test landmarks, and only under the declared rule.

**Features** are the same for real and rendered video:
- Rendered video goes through legacy MediaPipe Holistic 0.10.14 (`model_complexity=1`, refined face), then the same
  feature code FSboard uses.
- The canonical frame is label-free:
  1. The spelling hand is the hand slot detected on clearly more frames; on a tie, the one held higher.
  2. The spelling arm is the pose chain whose wrist is nearest that hand.
  3. The frame is mirrored so the spelling arm's shoulder is on the image left.
- Coordinates are made pixel-proportional, then normalised by shoulder width and hand size.
- Resampling to 30 fps follows the clip's own timestamps (microseconds in FSboard). A clip whose timestamps do not
  strictly increase, or whose span is more than 25% off the nominal rate, falls back to the nominal rate.
- Features are **2D only** (x, y; 97 per frame). Section 2.3 explains why.

**Determinism.** CUDA's CTC backward is not deterministic (atomic adds), so a rerun of training is not bit-identical.
The declared checkpoint is the stored one; `validate` is inference only and repeatable.

## 2. Data facts (dry run on train shards only)

`reports/fsboard_dry_run.json` covers shards `daun_v3-train-00000` and `-00001`, decoded in 5.1 s without TensorFlow.
It holds counts only (no prompt text) and no test-split statistic: the dry run refuses test shards.

### 2.1 Format

- Each shard is an Arrow IPC file with one `serialized` column; each row is a `tf.train.SequenceExample`.
- Context: `video_name`, `signer_id`, `prompt`, `num_frames`, `image/width`, `image/height`, `image/frame_rate`.
- Per frame: `{x,y,z,presence,visibility}` × `{pose, left_hand, right_hand, face}`, plus `timestamp` in microseconds.
  - Pose has **25 points** (MediaPipe's upper-body indices 0–24); hands have 21; face has 478.
  - A hand entry is empty on frames where it was not detected.
- Frame rate: median 30 fps (some 23.9).
  - 84 of 1,474 clips step irregularly or disagree with the nominal rate, hence the timestamp resampling.
- Portrait phone video: 1836×3264, 1512×2688 and 1080×1920.
- Clip length: median 171 frames.
- The spelling hand spans a median **509 px** from wrist to middle-finger MCP (p10 342, p90 653).
- Cache size: compressed, about 0.1 kB per frame, against about 4.7 kB per frame in the source shards.

### 2.2 Clips, signers and splits (train shards)

| | train | dev (hashed 8% of train signers) |
|---|---|---|
| clips | 1,383 | 91 |
| signers | 84 | 6 |
| letters | 15,126 | 857 |
| digits / spaces / symbols | 6,080 / 1,242 / 2,300 | 462 / 72 / 165 |

- Train and dev are signer-disjoint.
- Prompts are almost all unique: 1,463 unique in 1,474 clips, 11 spelled by more than one signer.
  - So "real signers on the same strings" cannot come from FSboard (section 6).
- No character falls outside the charset.
- **R2 at 2026-12-26 06:17 UTC:** `daun_v3` test 20/20 and train 36/100 shards; `dmk_v3` none; no `metadata/`.
  - The job checks that every (study, split) source set is complete **before caching**, and `train` checks it again on
    the train cache. `FSL1_ALLOW_PARTIAL=1` overrides both and is not the declared run.

### 2.3 Conventions measured, and why features are 2D

**Side labels.** FSboard's pose and hand labels disagree with legacy Holistic's labels on our renders, so the
canonical frame does not use labels.
- In FSboard, the "right" hand slot sits on the pose chain whose shoulder is on the image left (11-13-15). Renders use
  12-14-16.
- In the canonical frame, 1,472 of 1,474 clips need no mirroring; **2 are mirrored**.
  - These two are left-handed signing in the image's geometry.
  - The tests cover the mirrored path (`test_left_handed_signer_is_mirrored_to_the_canonical_frame`).
- 263 clips hold the spelling hand in the "left" slot without being mirrored. These are **slot-label flips** of the
  same image-left hand, not left-handed signers.

**Image-plane shape.** This agrees with the renders, judged without z. In the canonical frame, with fingers up, the
thumb tip lies toward the body midline in 1,449 of 1,449 FSboard train clips (median share 1.00). It does in every
render too.

**z sign.** The 3D intrinsic chirality is opposite:
- The measure is the palm normal (from the index and pinky MCPs) dotted with the fingertips' offset on flexed frames.
- It reads left-handed in all 171 FSboard train clips with enough flexed frames, and right-handed in every render.
- A mirror cannot put a left-chirality hand on the image left of real video. So the two Holistic builds' hand z signs
  differ.
- **Independent confirmation on real video:** our extractor reads the ASLLRP G5 spans (studio video of 4 real signers)
  as right-handed in 508 of 509 spans with enough flexed frames, like the renders. The odd one is FSboard's build, not
  the renders.

L1 therefore reads x and y only. The extractor check (section 5(e)) measures the rest of the difference between the
builds.

## 3. Gates before L1 may grade anything

**How the figures are computed:**
- `validate` computes every figure once, on the declared checkpoint: the dev-best epoch of the single declared
  training run.
- Error rates are corpus CERs (total edit distance over total reference length).
- Intervals are 95% percentile intervals from 2,000 bootstrap draws. FSboard resamples **signers**; G5 resamples
  **spans** and also reports signers.
- "Letters-only" strips every character except a–z from both reference and reading.

| Gate | Measure (FSboard test signers unless stated) | Threshold (proposal) |
|---|---|---|
| G1 in domain | letters-only CER, upper bound | ≤ 0.25 |
| G1b | all-character CER, upper bound | ≤ 0.30 (report; not a stop on its own) |
| G2 per-letter reliability | per letter: count, recall, precision (alignment `per_char`) | a letter is **graded** only with count ≥ 50, recall ≥ 0.80 and precision ≥ 0.80; L1 may grade the alphabet only if ≥ 20 of 26 letters are graded |
| G3a control: no hand | both hand slots removed, arm kept | letters per clip ≤ 0.5 and CER ≥ 0.95 |
| G3b control: still | every frame = the clip's middle hand frame | CER ≥ 0.85 |
| G3c control: shuffled | frames in random order | CER ≥ 0.80 **and** ≥ chance − 0.10 |
| G3d control: reversed | frames reversed | report only |
| G4 slow rate | rate = signed characters (all but spaces, digits included) over **hand-present** time (lead-in and lead-out without the hand do not count); only clips slowed by ≥ 1.25× to reach 2.4 letters/s, and ≥ 100 such clips | CER(slowed) ≤ CER(same clips unslowed) + 0.10 |
| G5 cross domain | ASLLRP `fs-` word spans of 2+ letters (studio video; research use only, internal, never published); ≥ 300 letters | letters-only CER upper bound (resampling spans) ≤ G1's upper bound + 0.15; word accuracy and per-signer figures reported |
| G6 extractor parity | every rendered clip the read uses, clean and degraded (5(d)) | spelling hand found on ≥ 95% of its frames, else the clip is excluded and counted; more than 10% excluded voids the read |
| G7 invariance | unit tests: mirrored input, label swap, left-handed signer, aspect, scale | features identical (tests pass) |

**Definitions:**
- **Chance (G3c):** the CER of the real readings scored against another clip's reference (a fixed derangement).
- **Letters per clip (G3a):** the count of a–z in each reading.

**Mechanical application.** `fingerspelling_l1.gates` applies G1–G5 to `validation.json` with the thresholds in
`GATES`, which must equal this table when the rule is declared. Its summary `g1_to_g5_passed` is false when G5 is
missing or has fewer than 300 letters.

**Rules:**
- If any of G1–G7 fails, L1 does not grade the alphabet. The fix goes into the instrument (a new version, a new
  declaration), never into thresholds read after the fact.
- No retraining or reselection on test signers.

**G5 set (built, 2026-12-26).** `scripts/fingerspelling_g5.py`:
- **Size:** 935 of 944 planned spans, **4,488 letters**, 4 signers. 9 spans were dropped because frames were missing
  in the decoded window.
- **By partition** (letters): test 1,499, train 2,348, val 690. L1 never trains on ASLLRP, so all are used.
- **Rate:** a median 4.3 frames per letter at 29.97 fps (about 7 letters/s, native speed).
- **Detection:** the hand is present on a median 100% of frames; 65 spans are under 95%.
- **Canonical frame:** 52 spans are mirrored (left-handed signing).
- **Spans:** every ASLLRP continuous `fs-` gloss of two or more letters with sign frames, cut with 3 frames of
  margin.
- **Holistic window:** 15 more frames each side for tracking warm-up, through the same extractor.
- **Storage:** the private R2 key `…/derived/asllrp-dai2-v1/fingerspelling-g5-v1/spans.npz`, written once. Counts are in
  `reports/fingerspelling_g5_summary.json` (no words).
- **Signers:** all 4 ASLLRP signers. This is why G5 resamples spans rather than relying on signers alone.
- **Built with** `legacy_holistic_arrays.py`'s new optional frame window, which also records each row's decoded frame
  index.

**Isolated letters, cross domain (report).** ASLLVD's 72 citation letter clips (research use only), read one clip at a
time. Accuracy means the reading equals the letter. Not built yet.

## 4. Training run (declared before it starts)

**Run:** one run of `configs/fingerspelling/l1_v1.json` on one L40S (`runpod/fleet/fingerspelling_l1.sh`). Order:
- source completeness, then cache (write-once);
- a smoke on train cache files, CPU then GPU;
- the start marker;
- training.

**Optimiser:** AdamW at 1e-3, weight decay 0.05, batches of 32,768 frames, and 2,000 warm-up steps.

**Schedule:** a cosine **on progress = max(steps done / planned steps, elapsed / time budget)**. The run ends at 0.02 ×
the peak rate whether it stops on 120 epochs or on its 5 h budget.

**Augmentation:**
- a similarity transform in pixel space (scale 0.85–1.15, rotation ±12°, shift ±5% of the width);
- 0.8–1.25× time stretch;
- hand jitter;
- up to 2 dropped spans of ≤ 6 frames.

**Evaluation:** the dev CER every 2 epochs; its best epoch is the checkpoint.

**Clip filters:** a clip is dropped (and counted) if:
- it is over 768 frames at the longest stretch;
- CTC cannot align it at the shortest stretch (0.8×);
- the spelling hand appears on fewer than 25% of frames.

Items CTC still cannot align after augmentation are counted per run (`ctc_impossible_items`); the loss scores them 0.

**Cost (estimate, $1.09/L40S-h):**
- Cache, first run only: 0.3–0.5 h.
- Smoke: ~5 min.
- Training: ≤ 5 h.
- Validate: ~0.5 h.
- **Total ≤ 6.5 h, about $7.**

The estimate assumes about 28.7M frames and ~80 MFLOP per frame for a forward and backward pass. That is 1–3 min per
epoch in bf16 (the loaders are the likely limit). The log carries counts only.

## 5. Anti-favourability controls (built before grading; declared with the read)

These keep L1 from flattering the avatar.

**(a) Palm orientation.**
- `fingerspelling_render.py stills --variant forearm180` renders the 26 letters with each hand turned 180° about its
  own forearm axis: palm and back swapped, with the handshape and wrist kept.
- A letter that L1 reads the same in the authored and the turned render is **orientation-blind**.
- Such a letter is graded on handshape only, never on orientation. This matters for H/U, P/K, G/Q, I/J and similar
  pairs.

**(b) Near-miss sets.** For M/N, A/S/T/E, U/V/R and K/V, the read reports how often each member of the authored
renders is read as another member (`near_miss_report`). The same report is made on FSboard test.

**(c) Spelling-prior leakage.** On FSboard test, `validate` reports letters-only CER on words seen in the train prompts
against words never seen there (`seen_unseen`). The read compares names with length-matched pseudo-words.
- A gap over 0.10 in favour of seen words, or names, is flagged.
- A flagged gap on the read voids the name comparison.

**(d) FSboard-like rendering.**
- Every rendered clip is also graded after `fingerspelling_landmarks.py degrade`:
  - the frame is scaled so the spelling hand matches FSboard's median of 509 px, with the longer side capped at 4096
    (renders reach about 340–355 px from about 66 px);
  - a Gaussian blur of 1 px;
  - H.264 at CRF 28.
- **The grade is the degraded one**, with the clean–degraded change reported.
- Detection on BOB, ZOE and JAZZ was unchanged by degradation (100%, 100%, 98.9%):
  `reports/fingerspelling_render_degraded.json`.

**(e) Extractor version.**
- `fingerspelling_landmarks.py extractor-check` runs our legacy Holistic 0.10.14 on FSboard **dev-signer** videos (a
  few hundred clips) and compares the result with FSboard's shipped landmarks.
- It reports detection, hand-shape distance and chirality.
- With the checkpoint, it reports L1's CER on both versions. **The required gap is ≤ 0.05.**
- Not run yet: FSboard's videos are not in R2 (landmarks only). A small dev-signer subset must be fetched from Kaggle.
- **If those videos cannot be fetched, L1 does not grade.** There is no waiver (section 6.1).

## 6. Read sketch: grading the authored alphabet (DRAFT; declared separately, after section 3 and 5 pass)

### 6.1 Required before grading

Each item is a stored result file under `training-runs/fingerspelling-l1-v1/runs/<run>/`. Each file must exist and
meet its condition. `fingerspelling_l1.GRADE_REQUIREMENTS` encodes them; `fingerspelling_l1.py grade` refuses unless
all hold. A missing file is a refusal, not a waiver.

| Prerequisite | Stored file | Condition |
|---|---|---|
| G1–G5 passed | `validation/validation.json` | `gates.g1_to_g5_passed` is true |
| G6 extractor parity on renders | `prerequisites/g6.json` | `passed` is true |
| Forearm-180 renders read (5(a)) | `prerequisites/forearm180-read.json` | readings for all 26 letters |
| Degraded renders read (5(d)) | `prerequisites/degraded-read.json` | at least one clip read |
| Extractor check on FSboard dev-signer videos (5(e)) | `prerequisites/extractor-check.json` | at least 200 clips and an L1 CER gap of at most 0.05 (`cer.within_0_05`) |
| ASLLVD isolated-letter report | `prerequisites/asllvd-isolated.json` | at least one clip read |

The `grade` command is a stub today. Even with every prerequisite met, it refuses, because the declared read is not
built yet.

The forearm-180 render checks its own turn on the motion Blender receives (after retargeting and collision
correction): every letter must stay turned by at least 170°. The measured turn is 180.0° for all 26 letters.

### 6.2 The read

**Forms.** All rendered avatar forms use the same Blender settings, the same extractor, and the clean plus degraded
versions (5(d)).

| Form | What |
|---|---|
| K | the authored alphabet (`fingerspelling.py`, v2 spec), rendered by `render_avatar.py` |
| K180 | the forearm-180° control (5(a)), isolated letters only |
| B | blank: the avatar at rest for the same duration |
| P | the prior's letters (RC0's own lexical letters), report only |
| R | real signers: FSboard test signers, string-matched (below), and ASLLRP `fs-` spans of the same names where held (internal) |

**Strings.**
1. The 26 letters in isolation: lead-in from rest, the hold, and return.
2. The double letters.
3. A pinned list of names from the meaning guard's gazetteer hits on How2Sign c02/c04 train captions.
4. **Pseudo-words** matched to the names in length and letter frequency, with a fixed seed.

**Rates:** 2.4 letters/s (primary); 3.5 and 4.5 reported.

**Real reference.** FSboard prompts are almost never repeated, so:
- **R-strings:** FSboard test-signer clips whose letters-only prompt contains a pinned string as a whole token.
- **R-matched:** per K string, the test clips matched on letters-only length (±1) and the letters' reliability class.

ASLLRP spans give same-name real signing where held.

**Pass (proposal):**
1. K's letters-only CER upper bound (degraded renders) ≤ R-matched CER + 0.10.
2. B's CER ≥ 0.95, and K's lower bound < B's.
3. Every **graded** letter (G2) that is not orientation-blind reads correctly in isolation at ≥ 2 of the 3 rates.
   Orientation-blind letters are reported on handshape only.
4. No lexical gap (5(c)).
5. The near-miss confusions (5(b)) are reported per set.

Letters L1 cannot grade are reported as "not graded by L1". They are left to the human layer: Deaf raters,
Leannah-style transcription.

**This read replaces the copy test for K only** (plan §4). Changing the letter rule is the owner's decision.

## 7. Doubts

- **Unknown Holistic build.** FSboard's Holistic build and model complexity are not stated in the data seen. The z
  sign differs. 5(e) measures the gap once dev videos are fetched; until then the 2D choice is the only protection.
- **Domain.**
  - Renders are orthographic, clean and studio-lit; FSboard is close-up phone video with hands about 7× larger in
    pixels.
  - Degradation (5(d)) and G5 (studio video of real signers) narrow the domain gap but do not close it.
  - Only the human layer can show that a person reads the avatar as L1 does.
- **Short holds.** At 2.4 letters/s the v2 words hold some letters for only 2–3 frames at 24 fps (A in JAZZ: 2; O in
  BOB: 3). G4 tests slow *real* spelling, not short holds.
- **Signer identity across studies** is assumed distinct until the metadata is read.
- **Thresholds** are informed guesses from the Kaggle competition's reported levels (about 0.2 normalised edit-distance
  error with a language-model decoder). L1 has no decoder, so G1 may be strict.
