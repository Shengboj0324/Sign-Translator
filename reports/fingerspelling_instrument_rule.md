# Instrument L1 (fingerspelling recogniser): rule and read sketch

**Status: DRAFT, 2026-12-26 05:30 UTC.** Nothing has trained or been read. The thresholds below are proposals for
review. To declare the rule, the status line is changed to the declared form with the time and reviewers, and the job's
`FSL1_DECLARED` is set to this file's SHA-256. `scripts/fingerspelling_l1.py validate` refuses to read any FSboard test
signer while this file is a draft or its SHA-256 differs.

Code: `signtranslator/data_engineering/fsboard.py` (reader, splits, cache),
`signtranslator/data_engineering/fingerspelling_features.py` (features), `signtranslator/models/fingerspelling_ctc.py`
(model, decoding, CER, per-letter alignment), `scripts/fingerspelling_l1.py` (cache, smoke, train, validate),
`scripts/fingerspelling_landmarks.py` (the render-side extractor), `runpod/fleet/fingerspelling_l1.sh` (the job),
config `configs/fingerspelling/l1_v1.json`, tests `tests/test_fsboard_loader.py`, `tests/test_fingerspelling_l1.py`.
Plan: `docs/research/fingerspelling_plan.md` §4 and week 2.

## 1. What the instrument is

**Model.** A conformer-style CTC recogniser, 12.3M parameters (8 blocks, width 256, 4 heads, depthwise kernel 17).
It reads per-frame landmark features and outputs characters: a–z, 0–9, space and FSboard's punctuation. Decoding is
greedy best-path CTC with **no language model and no autoregressive decoder**, so it cannot complete a name from
spelling knowledge. Sources: Conformer (Gulati et al. 2020, arXiv 2005.08100), Squeezeformer (Kim et al. 2022,
arXiv 2206.00888), CTC (Graves et al. 2006), and the 2023 Kaggle ASL Fingerspelling competition's winning designs.
Those designs added a transformer decoder; L1 leaves it out on purpose.

**Training data.** FSboard (Georg et al., arXiv 2407.15806; CC BY 4.0), MediaPipe Holistic landmarks, **train signers
only**. Dev, used for checkpoint choice, is a fixed hashed 8% of train signers: SHA-256 of `fsboard-dev-v1:` plus the
signer id. FSboard test signers are never seen in training or model choice. L1 never sees renders, synthetic poses,
ASLLRP, ASLLVD or 2M-Flores.

**Features** are the same for real and rendered video:
- Rendered video goes through legacy MediaPipe Holistic 0.10.14 (`model_complexity=1`, refined face) via
  `scripts/legacy_holistic_arrays.py`, then the same feature code FSboard uses.
- The canonical frame is label-free:
  1. The spelling hand is the hand slot detected on clearly more frames; on a tie, the one held higher.
  2. The spelling arm is the pose chain whose wrist is nearest that hand.
  3. The frame is mirrored so the spelling arm's shoulder is on the image left.
- Coordinates are made pixel-proportional, then normalised by shoulder width and hand size, and resampled to 30 fps.
- Features are **2D only** (x, y; 97 per frame). Section 2.3 explains why.

## 2. Data facts (dry run on two local shards, 2026-12-26)

From `reports/fsboard_dry_run.json`: shards `daun_v3-test-00000` and `daun_v3-train-00000`, decoded in 4.4 s without
TensorFlow. The file holds counts only, no prompt text.

### 2.1 Format

- Each shard is an Arrow IPC file with one `serialized` column; each row is a `tf.train.SequenceExample`.
- Context: `video_name`, `signer_id`, `prompt`, `num_frames`, `image/width`, `image/height`, `image/frame_rate`.
- Per frame: `{x,y,z,presence,visibility}` × `{pose, left_hand, right_hand, face}`, plus `timestamp`.
  - Pose has **25 points** (MediaPipe's upper-body indices 0–24); hands have 21; face has 478.
  - A hand entry is empty on frames where it was not detected.
- Frame rate: median 30 fps (1st percentile 23.9).
- Video sizes are portrait phone video: 1836×3264, 1512×2688 and 1080×1920.
- Clip length: median 173 frames (1st–99th percentile 67–422).

### 2.2 Clips, signers and splits

| | test (dataset) | train (dataset) → train | → dev |
|---|---|---|---|
| clips | 614 | 655 | 84 |
| signers | 15 | 80 | 10 |
| letters | 6,540 | 6,935 | 924 |

- Signers are disjoint across the three splits; the dry run checks this.
- Prompts mix letters with many digits and symbols. Over both shards: 14,399 letters, 5,975 digits, 1,209 spaces and
  2,169 symbols (`-` 1,083, `.` 486, `/` 362, `+` 163 …). No character falls outside the charset.
- **Prompts are almost all unique.** There are 1,339 unique prompts in 1,353 clips, 13 spelled by more than one
  signer, and none shared between train and test. So "real signers on the same strings" cannot come from FSboard
  (section 5).
- R2 held, at 2026-12-26 05:05 UTC: `daun_v3` test 20 of 20 and train 7 of 100 shards, uploaded about every 2.3 min;
  `dmk_v3` none; no `metadata/`. **Training waits for the complete set:** the job refuses an incomplete cache unless
  `FSL1_ALLOW_PARTIAL=1`.

### 2.3 Conventions measured, and why features are 2D

**Side labels.** FSboard's pose labels do not agree with its hand labels the way legacy Holistic's do on our renders.
On FSboard, the pose's "left" shoulder (11) lies to the image left on every frame, and the "right" hand slot sits on
that chain's wrist. On renders, the "right" chain (12) lies to the image left. The label-free frame resolves this. In
FSboard, 1,351 of 1,353 clips need no mirroring; the spelling hand is the right slot in 1,207 clips and the left slot
in 145.

**Image-plane shape.** This agrees between the two sources, judged without z. In the canonical frame, with fingers up,
the thumb tip lies toward the body midline:
- in every FSboard clip checked (1,296 of 1,296 clips, median share 1.00);
- in every render (BOB, ZOE and JAZZ at 1.00, and all 22 fingers-up stills).

**z sign.** The 3D intrinsic chirality is opposite:
- The measure is the palm normal (from the index and pinky MCPs) dotted with the fingertips' offset on flexed frames.
- It reads right-handed on every render and left-handed in 182 of 182 FSboard clips.
- A mirror cannot put a left-chirality hand on the image left of real video. So the two Holistic builds' hand z signs
  differ.

L1 therefore reads x and y only. A z variant would need the per-source sign (`HAND_Z_SIGN`) and its own declaration.

## 3. Gates before L1 may grade anything

Every figure is computed by `validate` once, on the declared checkpoint: the dev-best epoch of the single declared
training run. Error rates are corpus CERs (total edit distance over total reference length). Intervals are 95%
percentile intervals from 2,000 bootstrap draws that resample **signers**. "Letters-only" strips every character
except a–z from both reference and reading.

| Gate | Measure (FSboard test signers unless stated) | Threshold (proposal) |
|---|---|---|
| G1 in domain | letters-only CER, upper bound | ≤ 0.25 |
| G1b | all-character CER, upper bound | ≤ 0.30 (report; not a stop on its own) |
| G2 per-letter reliability | per letter: count, recall, precision (alignment `per_char`) | a letter is **graded** only with count ≥ 50, recall ≥ 0.80 and precision ≥ 0.80; L1 may grade the alphabet only if ≥ 20 of 26 letters are graded |
| G3a control: no hand | both hand slots removed, arm kept | letters per clip ≤ 0.5 and CER ≥ 0.95 |
| G3b control: still | every frame = the clip's middle hand frame | CER ≥ 0.85 |
| G3c control: shuffled | frames in random order | CER ≥ 0.80 and ≥ chance − 0.10 |
| G3d control: reversed | frames reversed | report only |
| G4 slow rate | test clips slowed to ≤ 2.4 letters/s (our build's rate), same clips unslowed as the reference | CER(slowed) ≤ CER(unslowed) + 0.10 |
| G5 cross domain | ASLLRP `fs-` word spans (studio, 4 signers; research use only, internal, never published), extracted by `fingerspelling_landmarks.py extract` | letters-only CER upper bound ≤ G1's upper bound + 0.15; word accuracy reported |
| G6 extractor parity | every rendered clip the read uses | spelling hand found on ≥ 95% of its frames, else the clip is excluded and counted; more than 10% excluded voids the read |
| G7 invariance | unit tests: mirrored input, label swap, aspect and scale | features identical (tests pass) |

`fingerspelling_l1.gates` applies G1–G4 to `validation.json` mechanically, with the thresholds in `GATES`, which must
equal this table when the rule is declared.

**Definitions:**
- **Chance (G3c):** the CER of the real readings scored against another clip's reference (a fixed derangement).
- **Letters per clip (G3a):** the count of a–z in each reading.

**Rules:**
- If G1, G2, G3 (a–c), G4 or G5 fails, L1 does not grade the alphabet. The fix goes into the instrument (a new
  version, a new declaration), never into thresholds read after the fact.
- No retraining or reselection on test signers.

**Isolated letters, cross domain (report, then a gate when declared).**
- ASLLVD's 72 citation letter clips (research use only) are read one clip at a time.
- Accuracy means the reading equals the letter.
- Proposal: L1 may grade an isolated authored letter only where it reads ASLLVD's real clips of that letter correctly
  in ≥ 2 of 3 (or 2 of 2) clips.

**Not built yet:** the ASLLRP `fs-` span and ASLLVD letter extraction for G5. Both need the DAI video, the span table
in `gloss-manifest-v1`, and a Holistic pass with `fingerspelling_landmarks.py extract`. That is Mac CPU work of about
1,200 short clips.

## 4. Training run (declared before it starts)

- **Run:** one run of `configs/fingerspelling/l1_v1.json` on one L40S (`runpod/fleet/fingerspelling_l1.sh`, a smoke
  first, then the start marker).
- **Optimiser:** AdamW at 1e-3, weight decay 0.05, 2,000 warm-up steps, cosine decay, and batches of 32,768 frames.
- **Augmentation:**
  - a similarity transform in pixel space (scale 0.85–1.15, rotation ±12°, shift ±5% of the width);
  - 0.8–1.25× time stretch;
  - hand jitter;
  - up to 2 dropped spans of ≤ 6 frames.
- **Length:** at most 120 epochs or 5 h of training. The dev CER is computed every 2 epochs, and its best epoch is the
  checkpoint.
- **Clip filters:** clips are dropped (and counted) if:
  - they are over 768 frames at the longest stretch;
  - CTC cannot align them;
  - the spelling hand appears on fewer than 25% of frames.

**Cost (estimate, $1.09/L40S-h):**
- Cache, first run only: 0.3–0.5 h.
- Smoke: ~5 min.
- Training: ≤ 5 h, plus the last eval.
- Validate: ~0.5 h.
- **Total ≤ 6.5 h, about $7.**

The estimate assumes about 28.7M frames (266 h at 30 fps) and the 12.3M-parameter model at ~80 MFLOP per frame for a
forward and backward pass. That is ~2.3 PFLOP per epoch, or 1–3 min per epoch on an L40S in bf16 (the data loaders
are the likely limit). The 5 h cap ends training whatever the speed. The log carries counts only; losses and dev CER
go to `metrics.jsonl` and the checkpoints.

## 5. Read sketch: grading the authored alphabet (DRAFT; declared separately, after G1–G7 pass)

**Forms.** All rendered avatar forms use the same Blender settings, the same extractor and the same features.

| Form | What |
|---|---|
| K | the authored alphabet (`fingerspelling.py`, v2 spec), rendered by `render_avatar.py` |
| B | blank: the avatar at rest for the same duration (no spelling) |
| P | the prior's letters (RC0's own lexical letters), where a comparison is wanted (report) |
| R | real signers: FSboard test signers, string-matched (below), and ASLLRP `fs-` spans of the same names where held (internal) |

**Strings.**
1. The 26 letters in isolation: lead-in from rest, the hold, and return.
2. The double letters (`LL`, `SS`, `EE`, `OO`, `TT`…).
3. A pinned list of names from the meaning guard's gazetteer hits on How2Sign c02/c04 train captions.
4. **Pseudo-words** matched to the names in length and letter frequency, with a fixed seed, so a lexicon cannot help.

**Rates:** 2.4 letters/s (the build's rate, the primary); 3.5 and 4.5 reported.

**Real reference.** FSboard prompts are almost never repeated (section 2.2), so "the same strings" is approximated
two ways:
- **R-strings:** FSboard test-signer clips whose letters-only prompt contains a pinned string as a whole token. Expect
  few for names.
- **R-matched:** for each K string, the test clips matched on letters-only length (±1) and on the letters' recall
  reliability class. Their per-string CER is the reference.

The ASLLRP spans give same-name real signing for the names they hold (internal, research only).

**Measures:**
- letters-only CER and word accuracy per form;
- per-letter recall, in isolation and inside words.

The interval resamples strings (and signers for R).

**Pass (proposal):**
1. K's letters-only CER upper bound ≤ R-matched CER + 0.10.
2. B's CER ≥ 0.95, and K's lower bound < B's.
3. Every **graded** letter (G2) reads correctly in isolation at ≥ 2 of the 3 rates.
4. No lexical gap: K's CER on names may not beat its CER on pseudo-words by more than 0.10 unless R shows the same gap.

Letters L1 cannot grade (G2) are reported as "not graded by L1". They are left to the human layer: Deaf raters,
Leannah-style transcription.

**This read replaces the copy test for K only** (plan §4). Changing the letter rule is the owner's decision.

## 6. Doubts

- **FSboard's Holistic build and model complexity are not stated** in the data seen. The z-sign mismatch shows the
  builds differ. 2D features avoid z, but finger landmark noise may still differ between builds. G5 (another real
  source through our extractor) is the check for that.
- **Renders are orthographic, clean and studio-lit; FSboard is phone selfie video.** G5 covers studio video of real
  signers, not avatars. No gate can show that L1 reads an avatar the way a person does. Only the human layer can.
- **Hold length at 2.4 letters/s.** The v2 words hold some letters for only 2–3 frames at 24 fps (A in JAZZ: 2 frames;
  O in BOB: 3), so L1 may miss them. G4 tests slow *real* spelling, not short holds.
- **Coverage of the dominant-hand choice.** In 2% of FSboard clips (26 of 1,353) the rule picks a different slot than a
  plain presence count would, through the height tie-break. Left-handed signers (about 11% of clips) are mirrored into the canonical frame.
- **Data completeness.** At draft time `dmk_v3` and the metadata are not in R2. Their arrival is needed before training,
  and the participant metadata (if it has more than the context's `signer_id`) has not been read.
- **Thresholds** are informed guesses from the Kaggle competition's reported levels (about 0.2 normalised
  edit-distance error with a language-model decoder). L1 has no decoder, so G1 may be strict. That is the point of a
  draft.
