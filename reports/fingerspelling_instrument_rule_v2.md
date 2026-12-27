# Instrument L1 v2 (fingerspelling recogniser): rule and read sketch

**Status: DRAFT, not declared.** Written 2026-12-26; Route A added 2026-12-27 00:29 UTC. It is written after the v1 diagnosis
(`reports/fingerspelling_l1_v2_diagnosis.md`) and the erratum (`reports/fingerspelling_instrument_rule_erratum.md`).

**Order of work:**
1. Nothing trains until this rule is reviewed independently, its route is chosen (§1), its thresholds are fixed, and it
   is declared with `date -u` and a SHA-256 that the job checks.
2. No v2 model reads FLEURS-ASL-FS, G5 or the FSboard validation split before the declared `validate`.

**Code (draft, on branch `fingerspelling-l1-v2-diagnosis`):**
- `fingerspelling_features.features_v2`, `dominant_slot_v2`, `second_hand_distractor`, `hand_noise`.
- `fsboard.require_true_layout` and `recover_released`.
- `fingerspelling_l1.py`: config keys `features`, `joints`, `release_layout`, `no_hand_negative_p`, `hand_noise`,
  `second_hand_p`, `crop_p` and `crop_margin`, and `data.alignments`; plus the `align` command.
- `scripts/fingerspelling_fleurs_gate.py`.

**Draft config:** `configs/fingerspelling/l1_v2_draft.json`.

## 1. Route: **A is the intended route**; B is a documented fallback

**Route A is available** (2026-12-26). The owner accepted the Kaggle `asl-fingerspelling` competition rules.
- **Licence:** the competition data is CC BY 4.0. The rules forbid redistributing the raw data, so it stays private in
  R2 and is never published. Google is attributed.
- **Data:** all 121 files (68 `train_landmarks` and 53 `supplemental_landmarks`, 189 GB of parquet).
  - Converted on the Mac by `scripts/asl_fingerspelling_2023.py convert` to **120,165 sequences and 19.85M frames**,
    in a 3.77 GB private cache:
    `acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/cache-v1/aslfs2023/train/` (121 files).
  - **Every file passed the true-layout guard** (`require_true_layout` refuses FSboard's shifted layout).
- **Canvas:** the data has no image size or timestamps. Nominal 1080×1920 at 30 fps (FSboard's 9:16 capture; v2's
  features depend only on aspect).

| | Route A: correctly laid-out landmarks (intended) | Route B: FSboard release, recovered (fallback only) |
|---|---|---|
| Training data | Competition landmarks, `features: v2`, `joints: 21`, `release_layout: refuse`, `person_keys: global`, the split files of §1.2 | FSboard train signers' released landmarks, recovered to hand joints 0–6 and pose 0–8 (`release_layout: recover`, `joints: 7`) |
| Joints read | 21 | 7 in **every** source |
| In-domain test | **A person-disjoint hashed 10% of mapped persons** (`test_salt` `aslfs2023-test-v1:`): 11 persons, 10,293 sequences (§1.2). | **FSboard `validation` split** (unopened to date) |
| FSboard validation split | **Not readable by Route A.** It exists only in the defective layout, FSboard ships no validation videos, and **no competition participant is a validation or test person** (§1.2). The coordinator's choice (validation as v2's in-domain test) therefore holds for Route B only. **Open decision for the coordinator.** | In-domain test |
| Letters it may grade | All 26, subject to G2 | Only the restricted list of §1.1, subject to G2 |

**The FSboard `test` split is retired.** It is never read again, by either route.

### 1.2 Route A identity, exclusions and splits (measured; `reports/asl_fingerspelling_2023_identity.json`, `reports/asl_fingerspelling_2023_route_a_split.json`)

**Signer ids are global.** FSboard's metadata holds 147 distinct signer ids across both studies, which equals the
paper's 147 signers. A person is therefore keyed `fsboard:<id>` (see the erratum).

**Identity method.**
- **Phrase plus span from metadata fails.** FSboard reuses phrases across signers; every participant "matched" dozens
  of signers.
- **What works:** the same phrase **and** near-identical hand landmarks.
  - Landmarks used: wrist, thumb tip and index MCP x/y, which survive FSboard's defect.
  - Quantisation: 0.01, on two shifted grids.
  - Compared against every FSboard **train-file** recording (126,203). No exact value matches: the two releases differ
    slightly.
- **A participant is mapped** when one FSboard id holds ≥ 10 matched sequences and ≥ 5× the runner-up.
- **Result:** **114 of 117 participants map one-to-one to 114 distinct FSboard train/dev persons** (118,580
  sequences). No two participants share a person.

**No validation or test person is in the competition data.**
- FSboard validation and test ids never occur in either study's train split (0 overlap), so a mapped participant cannot
  be one.
- The 3 unmapped participants (47: 860 sequences, 92: 716, 159: 9) are **excluded** conservatively.
  - Their unique-phrase evidence points to train persons (92 → e2ca, 159 → b16e).
  - For 47 there is no evidence anywhere, including validation and test metadata.

**Phrase leakage.**
- FSboard's validation and test phrases (18,549 distinct) never occur in its train split.
- But **164 competition sequences** spell a validation-or-test-only phrase. They come from train persons, never from a
  held-out person.
- Their prompts are excluded by hash (`exclude_prompt_hashes`) so the seen/unseen check (5(c)) stays clean.

**Parity person.** `fsboard:0ba8` (competition participant 241), the signer of the 281 extractor-check videos, is
excluded from training, so G0 and the 5(e) check read an unseen person.

**Split counts (sequences / persons):**

| Split | Sequences | Persons | Note |
|---|---|---|---|
| Train | 98,339 | 95 | |
| Dev | 8,613 | 7 | L1's dev hash, on the person |
| **Test** | **10,293** | **11** | |
| Excluded, signer | 2,769 | 4 | 3 unmapped plus 0ba8 |
| Excluded, prompt | 151 | — | |

**Split files** (written once): `acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/v2-split-v1/`, holding
`signer_map.json`, `exclude_signers.json`, `exclude_prompt_hashes.json`, `heldout_persons.json` (30 FSboard
validation and test persons, checked disjoint from the map) and `identity.json`.

**`train` refuses to start** if any training person is in `heldout_persons`. The check reuses the existing
`check_signer_disjoint`.

### 1.1 Route B's restricted letter list (declared; derivation)

**What Route B sees.** From joints 0–6 (plus index DIP x, y), Route B sees four things:
- the thumb's whole chain;
- the index finger's MCP and PIP, which give its proximal segment's direction and flexion; the DIP gives an
  approximate middle-segment position;
- in-plane hand orientation (wrist to index MCP);
- wrist and index motion over time.

It never sees the middle, ring or pinky finger.

**The rule for the list.** A letter is **eligible** only if its ASL manual-alphabet form is told apart from **every**
other letter by those four cues.

**What the list cannot do.** Route B cannot detect errors in the middle, ring or little finger of any letter. Its grade
for an eligible letter covers thumb, index, orientation and motion only. Those three fingers are left to the human
layer for all letters.

| Letter | Thumb / index / orientation / motion (unique?) | Nearest letter that differs only in unseen fingers | Eligible |
|---|---|---|---|
| A | Thumb up along the side of the curled index; index curled | S (thumb across the front), T and E: differ by thumb position, which is seen | **yes** |
| C | Index curved and open; thumb opposed with a gap | O (index–thumb touch; gap seen) | **yes** |
| G | Index pointing sideways; thumb extended parallel | H (thumb folded: seen) | **yes** |
| H | Index sideways; thumb folded | U (same shape, pointing up: orientation seen); G (thumb seen) | **yes** |
| K | Index up; thumb tip raised between index and middle, at the index PIP | V (thumb folded; seen) | **yes** |
| L | Index up; thumb abducted out | none | **yes** |
| P | K's shape pointing down/forward (orientation seen) | Q (thumb parallel to the index; seen) | **yes** |
| Q | G's shape pointing down | P (seen) | **yes** |
| X | Index hooked (MCP extended, PIP and DIP flexed) | none (unique index state) | **yes** |
| Z | Index extended, tracing a Z (wrist and index motion) | D (static); motion seen | **yes** |
| D | Index up; thumb tip meets the curled middle finger in front of the palm | B, U, V, W, R: index up and thumb folded across. The difference is the thumb tip's depth and position, which is small. | **conditional**: graded only if G2 holds **and** D–{B, U, V, W} confusions on the in-domain test are ≤ 0.05 |
| B, U, V, W, R | Index up, thumb folded across the palm | Each other: they differ only in middle, ring and pinky (R: middle crossed over index) | no |
| I, S | Fist, thumb across the fingers | Each other: pinky up or not | no |
| J | I plus motion | S plus the same motion, if the pinky is wrong | no |
| Y | Index curled, thumb abducted | Defined by the pinky; an A-like fist with the thumb out would pass | no |
| E, M, N, T | Index curled; thumb tucked under or between fingers | Each other: the thumb tip's position relative to the **middle and ring** fingers, which are not seen | no |
| F, O | Index and thumb touch in a circle | Each other: the other three fingers extended (F) or curved (O) | no |

**Route B's list: A, C, G, H, K, L, P, Q, X, Z, plus D conditionally.** That is 10 or 11 letters.
- Route B's G2 requires at least 8 of the 10 to be graded.
- Route B reports every other letter as "not graded by L1 v2-B".
- Near-miss sets are restricted to pairs inside the list: G/Q, P/K, H/G, A/X, C/X.

## 2. Gates before L1 v2 may grade

**How figures are computed:** corpus CER; 95% percentile intervals from 2,000 bootstrap draws. In-domain tests
resample signers; FLEURS resamples sentences and reports signers.

| Gate | Measure | Threshold (proposal) |
|---|---|---|
| **G0 data layout and parity** (before training) | (i) Training landmarks: `release_layout_share`. Route A: passed on all 121 files. (ii) Feature parity on the 281 videos of person `fsboard:0ba8`, excluded from Route A training: training-source landmarks (Route A: participant 241's sequences of the same recordings, matched as in §1.2; Route B: recovered release) against our extraction, frame-aligned, per-joint 2D median error in hand units. | (i) ≤ 0.01 (Route A) or recovered (Route B). (ii) Median ≤ 0.06 and p90 ≤ 0.15. Measured for joints 1–6 against the release: 0.021–0.039. Route A's 21-joint parity is still to be measured. |
| G1 in domain | Letters-only CER, upper bound, on the route's in-domain test (§1) | ≤ 0.25 |
| G1b | All-character CER, upper bound | ≤ 0.30 (report) |
| G2 per-letter reliability | Count ≥ 50, recall ≥ 0.80, precision ≥ 0.80 | Route A: ≥ 20 of 26 graded. Route B: ≥ 8 of its 10 listed letters. |
| **G3a no hand** | Both hand slots removed | Letters per clip ≤ 0.5 and CER ≥ 0.95 |
| **G3a′ constant input** (new) | Hands **and** pose removed | Letters per clip ≤ 0.2. v1 gave 1.85 on dev. |
| G3b still | Every frame = the middle hand frame | CER ≥ 0.85 |
| G3c shuffled | Random frame order | CER ≥ 0.80 and ≥ chance − 0.10 |
| **G3e second hand** (new) | `second_hand_distractor` added to clips with one hand; also raised above the spelling hand | CER rise ≤ 0.05; slot choice correct on ≥ 0.98 of clips |
| G4 slow rate | As v1 (2.4 letters/s, stretch ≥ 1.25, ≥ 100 clips) | Rise ≤ 0.10 |
| **G4b fast rate** (new) | Stretch 0.5 (2× faster, about G5 and FLEURS speed) | Rise ≤ 0.10. v1 rose 0.032 → 0.064 on dev. |
| **G4c word cuts** (new; report) | Single-word crops cut at the model's own CTC peaks + 3 frames | Report. v1 gave 0.19 on dev. Circular as a gate, so report only. |
| **G5F FLEURS-ASL-FS** (primary cross-domain, §3) | Term CER upper bound (sentences resampled); chance term CER; false-alarm letters/s | Term CER hi ≤ G1 hi + 0.20 **and** ≤ chance − 0.40; false alarms ≤ 0.5 letters/s. All pooled over 5 interpreters, and no interpreter's term CER above 0.60. |
| G5 ASLLRP (secondary, disclosed) | As v1: letters-only CER, spans resampled | Hi ≤ G1 hi + 0.15 (report and gate). **Disclosure:** read once by v1 (on the defective layout); its pooled landmark statistics shaped v2's speed, cut and second-hand measures. |
| 5(e) extractor check | v2 CER on the 281 clips of `fsboard:0ba8` (excluded from training): training-source landmarks against our extraction | Gap ≤ 0.05. Route A: the competition copies of those recordings, if present (participant 241, matched by phrase and landmarks), else our extraction against itself is not a check, and G0 (ii) carries it. Route B: the recovered release. |
| G6 render parity | As v1 | As v1 |
| G7 invariance | Unit tests: mirror with and without label swap, left-handed signer, canvas, scale, recovered release = true points on the 7 joints, distractor | Pass |

**Rules:**
- If any gate fails, L1 v2 does not grade. The fix is a new version and a new declaration, never a changed threshold.
- Nothing is reselected on FLEURS, G5 or the in-domain test.

## 3. G5F: FLEURS-ASL-FS gate set

**Source.** Kaggle `googleai/fleurs-asl`: CC BY-SA 4.0, **evaluation only**, never trained on or used to choose a
checkpoint. It has 1,749 sentence videos by 5 Certified Deaf Interpreters. `fs_terms` lists the fingerspelled terms in
order, with no times.

**Built by** `scripts/fingerspelling_fleurs_gate.py`:
- Holistic runs on each whole document video at 30 fps (stride 2 of 60), through our extractor.
- Each sentence is cut from its start to its end time.
- The set is written once to the private key `acquisition/2026-10-17-v1/fleurs-asl-v1/derived/fingerspelling-gate-v1/sentences.npz`.
- Counts are in `reports/fingerspelling_fleurs_gate_summary.json`.

**The read**, once, after declaration:
- v2 reads every sentence whole. The canonical frame applies as usual, with the spelling hand chosen per sentence.
- **Term CER:** for each term of 2+ letters (letters only), the minimum edit distance to any substring of the reading's
  letters, summed over terms and divided by the terms' letters.
- **Chance:** the same, with each sentence's terms scored against the reading of another sentence (a fixed
  derangement) of the **same interpreter**.
- **Sequence CER** (report): the concatenated terms against all of the reading's letters.
- **False alarms:** letters per second on the 476 sentences without fs terms (lexical signing).
- **Per interpreter:** term CER and false alarms.

**Training implication** (declared with the route): v2 adds no-hand negatives. Whether lexical-sign negatives
(isolated-sign clips with an empty target, from sources licensed for recognition) are added is decided **before** the
FLEURS read and declared. They are never chosen after seeing it.

## 4. Training run (declared before it starts; draft values)

**Stage 1:** the draft config.
- Features v2; 21 joints (A) or 7 (B).
- Stretch 0.45–1.3; hand noise up to 0.05 hand units (calibrated: resolution costs about 0.02).
- No-hand negatives 0.05; second-hand distractor 0.1.
- Conformer and CTC as v1; dev = hashed 8% of persons (L1's dev salt on `fsboard:<id>`), in both routes.

**Stage 2:**
- `align` writes CTC peaks of the stage-1 best checkpoint on **train-split** clips read exactly.
- Training continues from stage 1 with `crop_p` 0.3 and `crop_margin` 5: word-length crops between neighbouring
  peaks.
- The checkpoint is the stage-2 dev-best.

**Cost** (one L40S at $1.09/h):

| Item | Cost |
|---|---|
| Stage 1, ≤ 5 h | ≤ $5.5 |
| Align | about 0.3 h |
| Stage 2, about 2 h | about $2.2 |
| Validate plus all controls plus FLEURS and G5 reads | about 1 h, $1.1 |
| Route A conversion | Done on the Mac, $0 |
| **Total** | **about $8–10** |

## 5. Anti-favourability controls

As v1 §5, with these corrections:
- **5(d):** the degrade target is FSboard's true hand size, measured on the route's own training landmarks (Route A).
  Route B uses 684 px from the dev videos, one signer; that limit is disclosed.
- **5(e):** see G0 and the extractor check above.
- **Route B also adds a control:** a render with each excluded finger (middle, ring, pinky) set to a wrong
  articulation must read **the same** as the authored render. This documents the blindness rather than hiding it.

## 6. Doubts

- **Route A's canvas is nominal.** It is 1080×1920 at 30 fps; FSboard clips at 23.9 fps exist, and speed augmentation
  covers that. The raw parquet mirror in R2 is not made: 189 GB over a ~1.6 MB/s uplink is about 33 h (coordinator's
  call). The private cache plus the raw metadata CSV/JSON are in R2.
- **Route B hides three fingers by design.** Its grade is partial by construction.
- **FLEURS scoring is sentence-level** with substring matching. Chance is generous, hence the chance-relative bound.
  Its interpreters' signing is natural-speed (about G5's rate).
- **One dev signer** carries the extractor check and parity (the only dev signer with released videos).
