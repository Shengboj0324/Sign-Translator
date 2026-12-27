# Instrument L1 v3 (fingerspelling letter reader): rule and read

**Status: DECLARED 2026-12-27 12:57 UTC** (after an independent review and two re-checks; nothing trained or read under it before this line).
- Written 2026-12-27, after v2's declared read failed (`training-runs/fingerspelling-l1-v2/runs/l1v2-a/validation/validation.json`,
  SHA-256 `897320ac3b0c44ccf45c6ed6f751bb8aba225a9c51e5ada47c6e14139c333435`).
- **Design:** `reports/fingerspelling_l1_v3_design.md`. The scope was approved by the coordinator on 2026-12-27.

**Declaration.** The rule is declared by:
1. changing the status line to `Status: DECLARED <date -u>`;
2. filling the code pin below with `python scripts/fingerspelling_l1_v3.py code-digest`.

The rule's SHA-256 is then passed to the job as `FSL3_DECLARED`. Every v3 command that starts, aligns, trains or reads
checks three things:
- the rule is declared;
- its SHA-256 equals `--declared-sha`;
- its code pin equals the digest of the files that run.

`CODE_FILES` in `fingerspelling_l1_v3.py` covers:
- the v3, v2 and v1 commands;
- the v3 library, features, FSboard reader and model;
- the v3 set builder and extractor;
- the G0 video list;
- the **set pins file** `reports/fingerspelling_l1_v3_sets.json`;
- the **GX selection**;
- the v3 and v2 configs.

The pin therefore also fixes every negative and gate shard by SHA-256.

**Separate from v1 and v2:**
- Rule file `reports/fingerspelling_instrument_rule_v3.md`.
- Prefix `training-runs/fingerspelling-l1-v3/`.
- Command `scripts/fingerspelling_l1_v3.py`.
- Job `runpod/fleet/fingerspelling_l1_v3.sh`.

v2's rule, code and run stay frozen:
- v3 imports v2's module for its shared readers and gates, and pins its bytes.
- v2's declared rule cannot unlock a v3 command, because it pins other code. This is tested.

Code digest: `87044e09c5671e3ef582e66c97ceae96460d5040f16d53e306e4b0ab892925a5`

## 0. Scope: what v3 certifies, and what it cannot

**Scope: a known-span letter reader for isolated and slow fingerspelling.** A v3 grade says:
- a reader trained on real signers reads these letters off a span whose start and end are known (we render it);
- it reads one letter on a hold;
- it reads strings at 2.4–4.5 letters/s;
- it emits nothing from the rest pose and the transitions at the span edges.

**What v3 cannot claim:**
- **Understanding inside running signing stays with the human raters.** v3 does not say that the avatar's
  fingerspelling would be understood inside running signing.
- It does not say that a span would be noticed as fingerspelling among lexical signs.
- It does not say that natural-speed spelling (G5's median of about 10 letters/s) is read.
- Open-signing false alarms (How2Sign c04) and natural-speed cross-domain reading (FLEURS, G5, 2M-Flores) are
  **reported, never claimed**.

## 1. Data and licences

| Source | Use | Licence and house-rule basis | Where |
|---|---|---|---|
| 2023 competition landmarks (FSboard participants; Route A, v2's split files `v2-split-v2`, SHA-pinned) | Positives (full clips, crops, held letters); G1, G2, GI, G3, G4 test persons (the same as v2's) | CC BY 4.0, attribute Google; competition rules accepted; private R2 only, never published | `asl-fingerspelling-2023-v1/` |
| **ASL Citizen** (Microsoft Research) | Training negatives from the **80% train-side signers**: 10,000 lexical clips plus their start and end rest segments, of which training keeps only the rest segments with the hand visible in the swapped extraction (counts in section 2). Gates GF-rest and GF-lex use the **20% held-out signers** | Licence: "non-commercial, non-revenue generating, research purposes". **House rule: allowed for recognition and instrument use: research-only, internal, private R2, weights never published.** The release audit already marks the instrument's weights as not publicly releasable | zip `asl-citizen-v1/ASL_Citizen.zip`; sets under `derived/l1v3-sets-v1/` |
| How2Sign (CC BY-NC 4.0) | **c02:** 3,000 filtered sentences, training negatives. **c04:** 340 filtered sentences, **report only** (GF-open) | House rule (round-14 hygiene): train reads of components c02 and c04 only; never c00 or the validation/test signers | `how2sign-public/train_rgb_front_clips.zip` |
| ASLLVD citation letters (inside ASLLRP DAI 2) | **GX** gate only (72 clips, 4 signers) | ASLLRP terms: research use only, no redistribution; no clip or word is ever published | `asllrp-dai2-v1/asllvd-citation/` |
| WLASL v0.3 letter glosses | **GX** gate only (21 clips, 1 signer) | C-UDA 1.0, computational use only; private store | `wlasl-v0.3/zips/` |
| FLEURS-ASL (CC BY-SA 4.0), G5 (ASLLRP) | **Report only.** Both were read by v2: disclosed | As v2 | v2's pins |
| 2M-Flores-ASL (CC BY-SA 4.0) | **Report only:** 112 sentences with 236 spelled words plus 112 without, one interpreter | CC BY-SA 4.0; private store | `derived/l1v3-sets-v1/flores2m/` |

**Kaggle `asl-signs` hook (not used in v3).** Google ISLR 2023 (PopSign recordings) would be the best-matched negatives:
phone selfie capture, probably the competition's own swapped landmark style. v3 is built **without** it. To add it later:
1. the owner accepts the competition's rules;
2. the licence is read and recorded;
3. the style is verified by the extractor-match method on the held PopSign game videos;
4. the landmarks are packed as a set `asl_signs_train/swap` (names `<id>:whole:swap`) and pinned in the sets file;
5. `asl_signs_train/swap` is added to `v3.negatives.train_sets` and a `neg_sign_*` share to `v3.mix`.

That is a new config, digest and rule version (v3.1). It is not a change to a declared v3.

### 1.1 Set selection (metadata only; `scripts/fingerspelling_l1_v3_sets.py select`)

**Counts and SHAs:** `reports/fingerspelling_l1_v3_sets_selection.json`.
**Lists:** private in R2 at `derived/l1v3-sets-v1/selection/`. They name research-only items.

**ASL Citizen signers:**
- Split 80/20 by SHA-256(`l1v3-aslc-signers-v1:` + participant).
- **42 train-side and 10 gate signers.** No signer is on both sides (tested).

**A clip is a lexical negative unless any of these holds** (`lexical_class`):
- its ASL-LEX 2.0 record is a fingerspelled loan sign;
- its base gloss (variant digit removed):
  - is a single letter;
  - holds `#`;
  - starts with `FS`;
  - is a number word;
  - holds a digit;
- it has no ASL-LEX record.

**Letter-handshape report subset:** initialized signs and lexical class Name, from gate signers only, flagged and never
trained on.

**Draws:**
- Training: 10,000 clips, at most 300 per signer.
- Gate: 1,944 lexical clips (at most 250 per signer) and 400 letter-handshape clips.

**Rest segments:**
- The first and last 15 frames of each ASL Citizen clip (`rest-start`, `rest-end`).
- Halved for clips under 30 frames; none under 4.

**How2Sign:**
- Sentences of the frozen fold plan's component that are in the realigned train csv.
- Their English must pass `no_name_or_number`:
  - no digit;
  - no capitalised word after the first, except "I";
  - no acronym;
  - no title.
- **c02:** 3,000 drawn from 23,456 candidates.
- **c04:** all 340.

### 1.2 Extraction styles (the tracking-style trap)

The positives were made by legacy Holistic with **red and blue swapped**
(`reports/fingerspelling_extractor_match_search.md`).

**Swapped extraction:**
- Every **training** negative is extracted with the same pipeline:
  - `scripts/legacy_holistic_v3.py`, `swap_rb`;
  - byte-identical to the match-search BGR runner on a real clip, all 553 points;
  - `reports/fingerspelling_l1_v3_extractor_equivalence.json`, tested.
- Tracking style therefore carries no class information.

**Both styles:**
- Every **gate** set (ASL Citizen gate signers, letter-handshape, How2Sign c04) is extracted **both** clean and swapped.
- The style-pair gate bounds how much worse the clean style is.

**Clean only:**
- GX and 2M-Flores are clean, the grader's style.

**Pins as built (`reports/fingerspelling_l1_v3_sets.json`, version `l1v3-sets-pins-v1`):**
- **SHA-256:** `0dd3f38310d7837abc5645b0a607b5722e1caa9d57e741180a57978f4dd8def9`.
- **R2 copy:** byte-identical, write-once at `derived/l1v3-sets-v1/pins/l1v3-sets-pins-v1.json`.

| Set | Videos | Items |
|---|---|---|
| ASL Citizen training, swapped | 10,000 | 29,998 (one clip too short for rest segments) |
| How2Sign c02, swapped | **2,988 of 3,000** | 2,988 (11 sentences are absent from the public clip zip; 1 clip is a 20 KB file with fewer than 2 frames) |
| ASL Citizen gate, both styles | 1,944 | 5,832 each style |
| Letter-shaped signs, both styles | 400 | 1,200 each style |
| How2Sign c04, both styles | 340 | 340 each style |
| Train-side clean check set (data check only, never read by a model) | 400 | 1,198 |
| GX | | 93 |
| 2M-Flores | | 224 (112 with 236 spelled words) |

**Negative dev:** `aslc:P16`, `P21`, `P38`, `P51`, `P7`, `P9`.

**Training negatives after the split:**
- 8,405 ASL Citizen lexical clips;
- 2,988 How2Sign sentences;
- 4,195 visible-hand rest segments (14,940 hand-less rest segments are not used);
- negative dev: 1,595 lexical clips and 863 visible-hand rest segments.

**Pinning:** every shard is pinned in `reports/fingerspelling_l1_v3_sets.json`. Each is checked by SHA-256 when it is
loaded (`load_set`) and in preflight.

## 2. Training (declared values; `configs/fingerspelling/l1_v3_draft.json`)

**Model, features, optimiser, augmentation:** as v2.
- **Model:** a conformer of dim 256 with 8 layers, under CTC.
- **Features:** v2's features with the 12 Hz low-pass.
- **Run:** 120 epochs, 5 h budget, seed 20261227.
- **No-hand share:** v2's per-item no-hand probability (0.05) is replaced by the mix's no-hand share.

**Forced alignment (`align`):**
- **Checkpoint:** the frozen v2 checkpoint, l1v2-a epoch 116, SHA-256
  `516d83b39456fe7c9f21021847af7d58cd803ce57d9c7a9fc5d98acba069b777`.
- **What it aligns:** the known prompts of the **training** clips only, as the CTC Viterbi path (`forced_align`, tested
  against brute force).
- **Spans:** per token, its emission frames, its peak, and its neighbour-safe limits (midpoints between neighbouring
  emissions).
- **Filter:** only clips whose v2 greedy reading has CER ≤ 0.2 against the prompt are used for crops and holds.
- **Storage:** written once to `training-runs/fingerspelling-l1-v3/alignment/<run>.json.gz`, bound to the cache by a
  digest. Its SHA goes in the run manifest.
- **Evidence that it locates letters** (`reports/fingerspelling_l1_v3_alignment_probe.json`; training clips only):
  - A 26-way nearest-centroid classifier on the hand shape at the aligned peak reaches 0.70 (chance about 0.05).
  - At peak + 1 frame it reaches **0.755**: the best offset. It falls to 0.15 at ±6 frames.
  - So holds (and G3b′) use **peak + 1** (`HOLD_OFFSET_FRAMES`).
- **v2 itself reads excerpts almost not at all,** although it reads the same whole training phrases with a median CER
  of 0:
  - single-letter crops 0.10;
  - word crops, CER 0.79–0.96 at any offset;
  - held letters, 2.9 letters per item.
  - Its reading depends on phrase context. That is what v3's crops and holds train.

**Items per epoch** (`epoch_plan`). The total is training clips / 0.55.

| Share | Kind | Target |
|---|---|---|
| 55% | every full training clip once (augmented, v2's positive check) | its prompt |
| 15% | crop: 1–6 letters of one word (single letter with p = 0.4), 3–10 frames of natural margin, never past a neighbour's limit | those letters |
| 10% | held letter: the letter's segment with one frame held 0.4–1.2 s. The held frame is the frame **with the spelling hand present** nearest its aligned peak + 1, inside the letter's limits, and **at most 1 frame from peak + 1** (`HOLD_MAX_DISTANCE_FRAMES`); otherwise the hold is dropped (label dropped). The label is the letter whose limits hold that frame (tested). Then: per-frame hand noise of 0.005–0.03 hand units; hands dropped at the clip's own missing rate (keeps the tracking style) | that one letter |
| 9% | ASL Citizen lexical clip (train-side signers, swapped) | empty |
| 3% | How2Sign c02 sentence (swapped; a random 768-frame window when longer) | empty |
| 5% | ASL Citizen rest segment **with the spelling hand visible on at least one frame of its swapped (training) extraction** (hand-less segments only repeat the no-hand share; their count is recorded) | empty |
| 3% | a training clip with both hands removed | empty |

**Loss:** CTC summed over the batch, divided by (target tokens + empty-target items).

**Hold outcomes are reported.** `align` records, over every letter of the usable training clips, how many holds
are kept at offsets −1, 0 and +1 frames from peak + 1, and how many are dropped as `too_far` or `no_hand`. G3b′
records the same outcomes on the test clips.

**Negative dev:** the **6** train-side ASL Citizen participants with the lowest SHA-256(`l1v3-negdev-v2:` +
participant).
- The list is computed by the pin step and pinned in the sets file (`negdev.participants`).
- Their items leave training: about 1,600 lexical clips and their rest segments.
- The extracted shards are unchanged: the split is applied when the shards are loaded.

**Checkpoint selection:**
- Every 2 epochs the run records:
  - dev CER (v2's dev persons);
  - **dev lexical false alarms** (letters per negative-dev **lexical** clip);
  - separately, dev false alarms on the negative-dev rest segments with a visible hand (tracked, not used).
- The selected epoch has the lowest dev CER among epochs with dev lexical false alarms **≤ 0.3** (the GF-lex bound).
- **If no epoch qualifies, the run FAILS.**
  - `best.json` records `best_epoch: null` and the failure, and train exits with an alert.
  - Preflight refuses such a run.
  - There is no fallback epoch (`select_checkpoint`, tested).

## 3. Gates (all applied by `fingerspelling_l1_v3.gates_v3`; thresholds in `GATES_V3`, equal to this table)

| Gate | Set | Measure | Bound |
|---|---|---|---|
| G1 | Route A test persons (as v2; **not fresh**: v2 read them), letters only | Student-t upper bound over per-person CER | ≤ 0.25 |
| G2 | As v2 | letters with ≥ 50 occurrences and recall and precision ≥ 0.80 | ≥ 20 letters |
| G0 | 0bea extractor transfer (as v2) | clips ≥ 50; gap upper bound ≤ 0.05; ours upper bound ≤ 0.30 | as v2 |
| G3a / G3a′ | no hand / constant (as v2) | letters per clip | ≤ 0.5 (and CER ≥ 0.95) / ≤ 0.2 |
| **G3b′ held letter** | each usable test clip: every frame replaced by the frame **with the hand present** nearest the v2-aligned peak + 1 of its middle letter, inside that letter's limits and at most 1 frame from peak + 1 (other clips are counted by outcome, not scored) | per person: letters per clip and share reading exactly that letter | **Student-t over persons:** upper bound of letters per clip ≤ 1.2 and lower bound of the correct share ≥ 0.70; ≥ 200 clips; **usable share ≥ 70% of test clips**. The pooled shares are **point estimates by design** (report) |
| G3c | shuffled (as v2) | CER | ≥ 0.80 and ≥ chance − 0.10 |
| G3e | distractor, raised distractor (as v2) | CER rise | ≤ 0.05 |
| G3f | authored rest hand (as v2; never trained) | letters per clip | ≤ 0.5 |
| **G3g′ frozen shape** | as v2 | **letters per clip** | **≤ 1.2** (a frozen shape is at most one letter) |
| G4 / G4b | slow (≥ 1.25×, capped at 2×) / 2× fast (as v2) | CER rise | ≤ 0.10 (G4 on ≥ 100 clips) |
| **GI isolated letters, in domain** | one letter per usable test clip (seeded), cropped with 3–10 frames of margin inside its limits (crops with no frame of the spelling hand are counted, not scored) | per person: share read exactly as that letter | **Student-t lower bound over persons ≥ 0.80** (as G1); ≥ 200 crops; **usable share ≥ 70% of test clips**. The Wilson bound is reported. **Also reported:** GI on every alignable test clip (no reading filter) |
| **GX isolated letters, cross domain (fresh)** | ASLLVD 72 + WLASL 21 (`reports/fingerspelling_l1_v3_gx_selection.md`; selection committed before any GX video was opened); clean extraction; read whole | exactly that letter; exactly one letter emitted | **all 93 read**; Wilson lower bound ≥ 0.60 (66 of 93 or more); exactly one ≥ 0.85 (a **point estimate by design**); **each source's accuracy ≥ 0.5** (ASLLVD 72, WLASL 21). **Reported:** per-signer accuracy, and a signer-clustered Student-t interval over the 5 signers |
| **GF-rest (fresh)** | rest segments (first and last 15 frames) of the 10 held-out ASL Citizen signers' lexical gate clips **with the spelling hand visible on at least one frame of the clean extraction** (1,323 of 3,888 segments; the same segments in the swapped style), read **clean** | letters per segment | ≤ 0.1, on ≥ 1,000 segments |
| **GF-lex (fresh)** | the 1,944 lexical gate clips, **clean** | letters per clip | ≤ 0.3, on ≥ 1,000 clips |
| **GF-lex-visible (fresh)** | the lexical gate clips whose spelling hand, in the **clean** extraction, is present on ≥ 80% of the frames between its first and last visible frame **and** on ≥ 15 frames (1,529 of 1,944, counted from landmarks only, before any read), read **clean** | letters per clip | ≤ 0.3, on ≥ 1,500 clips |
| **Style pair** | GF-rest and GF-lex, clean minus swapped | letters per item | ≤ 0.1 for each |
| Report | all 3,888 rest segments (both styles); letter-handshape signs (both styles); How2Sign c04 (both styles: letters/s, share emitting); FLEURS and G5 (**seen by v2**); 2M-Flores (fresh, report); v2's `still` control | — | no verdict |

**Why GF-rest keeps visible segments only:** most ASL Citizen rest segments show no hand at all, so ungated they
would mostly repeat G3a (no hand).
- **Evidence from the 42 train-side signers** (`reports/fingerspelling_l1_v3_style_check_trainside.json`; 400
  train-side clips extracted clean for this check only, paired with their swapped training extraction):

  - **Clean:** the spelling hand is present on 4.4% of rest-end frames and 19.9% of rest-start frames. Only 13.5% of
    rest-end and 51.6% of rest-start segments show the hand on any frame.
  - **Swapped:** 8.8% and 41.6% of segments.
  - **Lexical clips:** presence is 0.38 clean against 0.26 swapped (paired ratio 0.71). Jitter is 0.096 clean against
    0.089 swapped; the positives are at 0.57 presence and 0.088 jitter.
  - **Visible span:** 70.8% of clips pass the GF-lex-visible span rule clean (gate signers: 78.7%).
- **Disclosed:** the definition was first drawn up from the gate signers' landmark presence (3% of rest-end and 18% of
  rest-start frames, clean). The train-side figures above replace that as its basis, and the definition is unchanged.
- No model read either set.

**GF-lex-visible: why the presence is measured within the visible span.**
- The coordinator's "clean presence ≥ 0.8" over the **whole clip** keeps only **5** of the 1,944 gate clips. ASL
  Citizen's webcam framing loses the hands at rest at both ends of every clip: whole-clip presence is ≥ 0.5 for 524
  clips, ≥ 0.7 for 18 and ≥ 0.8 for 5.
- So the 0.8 is applied between the first and last visible frame, with at least 15 visible frames: 1,529 clips.
- These counts come from landmarks only; no model read them.

**"Usable" test clips:** test clips whose v2 forced alignment exists and whose v2 reading has CER ≤ 0.2.
- **Precondition: usable clips must be at least 70% of the test clips.** Otherwise GI and G3b′ fail.
- This is a **localisation filter**: it biases GI and G3b′ towards clips v2 reads well, and is disclosed.
- GI on every alignable clip is reported for that reason.
- The frozen v2 checkpoint only **locates** letters. It never reads a gate.

**Fixed before any read:** every bound, minimum count and set. A missing input fails its gate.

## 4. Order and once-only discipline

**Train phase** (`runpod/fleet/fingerspelling_l1_v3.sh`), each step stopping the job on failure:
1. rule declared and SHA equal, code digest equal;
2. `fetch-split` (v2's split files, SHA-pinned);
3. smoke on CPU and GPU: every item kind built, loss falls;
4. start marker (write-once);
5. `align` (write-once);
6. `train` (write-once run prefix; manifest with rule SHA, code digest, split SHAs, alignment SHA, negative shards).

**Validate phase:**
1. `preflight` runs every metadata and SHA check:
   - run checkpoint;
   - frozen v2 checkpoint;
   - every gate set's shards and item counts;
   - GX against its committed selection (counts per study and letter);
   - 2M-Flores;
   - FLEURS and G5 pins and FLEURS reconciliation;
   - the G0 manifest.
2. Only then is the **once-only** `validation/started.json` written.
3. The read follows.

A second validate refuses.

## 5. Cost

One L40S at $1.09/h:
- smoke 10 min;
- align about 20 min;
- train at most 5 h;
- validate about 2 h.

That is at most 8 h, or about **$8.7 at most** (expected $5–7). The set extraction ran on the Mac (free).

## 6. Disclosures and doubts

**Seen sets and data limits:**
- **Test persons are v2's.** G1, G2 and G4 are not fresh. GI and G3b′ are new measures on the same persons.
- **v3 was motivated by these persons' controls.** v2's G3f (rest hand), G3g (frozen shape) and still-frame results on
  these same test persons motivated v3's negatives, holds and the G3b′/G3g′ redefinitions. G3f, G3g′ and G3b′ are
  therefore not blind on these persons.
- **G3b′ and GX's exactly-one share are point estimates by design.** G3b′ is gated on person-level bounds; GX's
  exactly-one share has no interval.
- **FLEURS and G5 were read by v2,** and v3 was designed knowing their failure modes. They are report only.
- **GX is small** (93 clips, 5 signers, WLASL one signer with 21 letters). Its lower bound is wide: it confirms the
  scope; it is not a precision estimate.

**Unknown or risky data:**
- **Signer overlap** across ASL Citizen, How2Sign, FLEURS, ASLLRP and the competition is unknown, except as stated
  below.
- **GX's ASLLVD signers are not G5's ASLLRP signers (from metadata).**
  - GX's ASLLVD letters come from Brady, Liz, Naomi and Tyler (performer hashes `6a70f7ca…`, `250f4c11…`,
    `298fb55a…`, `949476e1…`).
  - G5's spans come from Ben, Jonathan, Cory and Rachel (`scripts/fingerspelling_g5.py`; signer hashes `80ab3a58…`,
    `dd80cca3…`, `dffed90b…`, `fc9f013d…`).
  - The two sets are disjoint by name and hash.
- **How2Sign c02 and c04 are signer-disjoint by How2Sign's own signer ids** (frozen fold plan: c02 = signers 5 and 8,
  c04 = signer 4). Whether those ids are unique persons across How2Sign recording sessions is How2Sign's claim, not
  checked by us. Overlap of either with the other corpora is unknown.
- **How2Sign c02 negatives may contain unmarked fingerspelling,** despite the text filter. They make up a 3% share, and
  c04 is report only.
- **ASL Citizen rest segments** (15 frames at each end) may include sign onset or offset. They are still not
  fingerspelling.

**Implementation choices:**
- **Held letters and crops come from v2's alignment.** Where v2 misaligns, a crop can hold part of a neighbouring
  letter's handshape. The neighbour-safe limits keep every other token's *emission* out.
- **GX's ASLLVD window** was amended before any video was opened: the held videos are per-sign clips, so each is read
  whole.
- **GF-lex-visible's definition was chosen from gate-clip landmark counts (no model readings).** Whole-clip clean
  presence ≥ 0.8 left only 5 of the 1,944 gate clips. So the coordinator confirmed (2026-12-27) the span definition:
  presence ≥ 0.8 between the first and last visible frame, with at least 15 visible frames (1,529 clips).
- **GX's signer-clustered Student-t interval is report only** (coordinator, 2026-12-27). Over 5 signers it is wide by
  construction. The per-source floor is gated.
