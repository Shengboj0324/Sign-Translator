# Instrument L1 v2 (fingerspelling recogniser): rule and read

**Status: DECLARED 2026-12-27 02:01 UTC** (after three independent reviews; nothing trained or read before this line).
- Written 2026-12-26.
- Route A added 2026-12-27 00:29 UTC.
- Revised after the independent review (blockers B1–B3, should-fix 1–8) on 2026-12-27.

**Background:** the v1 diagnosis (`reports/fingerspelling_l1_v2_diagnosis.md`) and the erratum
(`reports/fingerspelling_instrument_rule_erratum.md`).

**Declaration.** The rule is declared by:
1. changing the status line to `Status: DECLARED <date -u>`;
2. filling the code pin below with `python scripts/fingerspelling_l1_v2.py code-digest`.

The rule's SHA-256 is then passed to the job as `FSL2_DECLARED`. Every v2 command that starts, trains or reads checks
three things:
- the rule is declared;
- its SHA-256 equals `--declared-sha`;
- its code pin equals the digest of the files that run (`CODE_FILES` in `fingerspelling_l1_v2.py`: v2 and v1 scripts,
  features, FSboard reader, model, both v2 configs).

**Separate from v1:**
- Rule file `reports/fingerspelling_instrument_rule_v2.md`.
- Run prefix `training-runs/fingerspelling-l1-v2/`.
- Command `scripts/fingerspelling_l1_v2.py`.
- Job `runpod/fleet/fingerspelling_l1_v2.sh`.

v1's declared rule can never unlock a v2 command. This is tested.

Code digest: `bce292a7cfd5d778b9e9374e6ee26853c0a2c6fc4054660c8ca8e05768bd3bcb`

**Pinned data (SHA-256):**

| Data | SHA-256 | R2 key or location |
|---|---|---|
| Route A split file `signer_map.json` | `c1d624b8d31ccced58c4bc948c3c9166ec893f6bd56bef9c4314922956bb4fb7` | `acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/v2-split-v2/` |
| `exclude_signers.json` (v2: adds the G0 signer `fsboard:0bea` and participant 112) | `7af939f683a063a73ff93ed52b6b7ad7d60ea7c60f11b968e89dd7bdcc6e312e` | same |
| `exclude_prompt_hashes.json` | `bbc87d8e28b468747ec638536b42d3afcee9460d719f23cef81730b06ef194d1` | same |
| `heldout_persons.json` | `2c2de3a0597e1642efcc004a6b56ed065dd0271ea96dc6ea606e83baa4fe9522` | same |
| `identity.json` (the R2 copy) | `cbf99016eddb182987d015d15fab66f2f0a4a761b1dec013096813f672e7c964` | same |
| FLEURS gate set | `614156047dea674391a3c58b72a94b93e3c82d8814bd2c0c8ea8e172e7cd0162` | `acquisition/2026-10-17-v1/fleurs-asl-v1/derived/fingerspelling-gate-v1/sentences.npz` |
| G5 set | `85c311eb92d33ca2479bc25f5a3739a33382a864f1ed38b93f5a04ff37d677dd` | the v1 key |

The job fetches the split files and checks each SHA before anything reads them (`fetch-split`). `validate` checks the
two gate sets' SHAs before reading them.

**Order of work (job `runpod/fleet/fingerspelling_l1_v2.sh`):**
1. The rule SHA and code pin are checked.
2. Split files are fetched and checked.
3. Smoke on two `aslfs2023` cache files, CPU then GPU.
4. The start marker (write-once; rule SHA, code digest, config SHA).
5. Training, which records the split SHAs, rule SHA and code digest in the manifest.
6. On the Mac, after declaration: `g0-prepare`.
   - It extracts the G0 signer's **pinned** 768 public videos (`reports/fsboard_g0_signer_videos.json`, SHA-256
     `434c60536486ec39ce6ad7c4196501d049f84daa0296a5070dddaeab8e79eb93`; sizes checked).
   - It is resumable: stored extractions are kept (write-once) and re-hashed.
   - It writes its single `MANIFEST.json` (`complete: true`, every extraction's SHA-256) **only when all 768 are
     extracted**. A partial run writes no manifest.
   - It refuses to run once the manifest exists.
7. Separately, once: `validate`. The job first runs `preflight` and refuses to start if it fails.
   - It refuses if the run was already validated or a validation started.
   - **Preflight before the once-only marker** (metadata and SHA checks only, no model reading):
     - the trained best checkpoint exists;
     - the FLEURS and G5 SHA pins hold;
     - every FLEURS example id parses, every sentence with terms has a cross-document chance partner, and the exact
       counts reconcile (all from the gate set's index);
     - the G0 manifest exists, is complete and matches the stored extractions one to one;
     - (Route B) the FSboard validation cache is complete.
     None of these can fail after the marker.
   - It then writes `validation/started.json` once before any held-out read.
   - **Reading:** inputs of at most 600 frames are read several per forward pass. Padding is masked throughout the
     model, and the batched readings equal the one-at-a-time readings (tested). Longer inputs are read windowed. No
     read is truncated.
   - It refuses unless the run's manifest carries this declaration's rule SHA, this code's digest and the pinned split
     SHAs.

**More guards:**
- v1's `fingerspelling_l1.py train` refuses v2 configs.
- v2 training needs `heldout_persons` from the pinned split files, in both routes. The retired FSboard test index is
  never read.
- `CODE_FILES` include `fingerspelling_landmarks.py` and `legacy_holistic_arrays.py` (the G0 extraction code).

**What stays unread until `validate`:** FLEURS-ASL-FS, G5, the FSboard validation split (Route B) and Route A's test
persons. Nothing is reselected after any read.

## 1. Route: **A is the intended route**; B is a documented fallback

**Route A data.**
- **Source:** the Kaggle `asl-fingerspelling` competition landmarks. The owner accepted its rules. Its data is CC BY
  4.0; the raw data is not redistributed; Google is attributed.
- **Conversion:** all 121 files (189 GB) → 120,165 sequences, 19.85M frames, in a private cache under
  `acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/cache-v1/aslfs2023/train/`.
- **Layout:** every file passed the true-layout guard.
- **Canvas:** nominal 1080×1920 at 30 fps. The basis:
  - FSboard's capture sizes (1836×3264, 1512×2688, 1080×1920) are all 9:16.
  - The competition coordinates are image-normalised.
  - v2's features depend only on aspect.
  - FSboard clips at 23.9 fps exist; speed augmentation (0.45–1.3) covers them.

| | Route A (intended): `configs/fingerspelling/l1_v2_draft.json` | Route B (fallback only): `configs/fingerspelling/l1_v2b_draft.json` |
|---|---|---|
| Training data | Competition landmarks, 21 joints, `release_layout: refuse`, `person_keys: global`, the split files (§1.2) | FSboard train persons' release, recovered to hand joints 0–6 and pose 0–8 (`release_layout: recover`, `joints: 7`); a mixed layout (0.01 < shifted share ≤ 0.99) is refused |
| Joints read | 21 | 7 in **every** source |
| In-domain test | The hashed test persons inside the competition cache (`test_salt` `aslfs2023-test-v1:`, fraction 0.10), read by `validate` from the training cache | FSboard `validation` split (unopened; first read by `validate`) |
| FSboard validation split | Not readable: it exists only in the defective layout, there are no validation videos, and no competition participant is a validation or test person (§1.2) | In-domain test |
| Letters it may grade | All 26, subject to G2 | Only §1.1's list, subject to G2 |

**The FSboard `test` split is retired**, for both routes.

### 1.1 Route B's restricted letter list (derived from the joints the code reads: 0–6)

**What Route B reads.**
- Joints 0–6: the wrist; thumb CMC, MCP, IP and tip; index MCP and PIP.
- From these it sees:
  - the whole thumb;
  - the direction of the index finger's **proximal segment** only;
  - in-plane hand orientation (wrist to index MCP);
  - wrist motion.
- It does **not** see the index DIP or tip, or the middle, ring or little fingers.

**The rule for the list.** A letter is eligible only if its manual-alphabet form differs from **every** other letter in
those cues. Route B can never catch an error in an unseen finger, so its grade covers the thumb, index proximal segment,
orientation and motion only.

| Letter | Seen cues (unique?) | Eligible |
|---|---|---|
| A | Thumb up along the side of a curled index | **yes** |
| G | Index proximal segment sideways; thumb extended parallel | **yes** |
| H | Index sideways; thumb folded (vs G: thumb; vs U: orientation) | **yes** |
| K | Index up; thumb tip raised to the index PIP (vs V and U: thumb folded) | **yes** |
| L | Index up; thumb abducted | **yes** |
| P | K's thumb, pointing down (vs Q: thumb) | **yes** |
| Q | G's thumb, pointing down | **yes** |
| Z | Index extended, tracing a Z with the wrist (vs D: motion) | **yes** |
| D | Index up; thumb tip in front of the palm (vs B, U, V, W: thumb depth only, small) | **conditional**: graded only if G2 holds **and** its confusions with B, U, V and W on the in-domain test are ≤ 0.05 |
| **X** | Hooked index: needs PIP and DIP flexion, and DIP and tip are not read | **no** (removed in this revision) |
| **C, O** | Index–thumb gap: needs the index tip, which is not read | **no** (removed in this revision) |
| B, U, V, W, R; I, S, J, Y; E, M, N, T; F | Differ only in unseen fingers (see the derivation in the diagnosis) | no |

**Route B's list is A, G, H, K, L, P, Q, Z, plus D conditionally.** G2 needs ≥ 6 of the 8. Near-miss sets are G/Q,
P/K, H/G and A/Z.

### 1.2 Route A identity, exclusions and splits (`reports/asl_fingerspelling_2023_identity.json`, `…_route_a_split.json`, `…_route_a_counts_v2.json`)

**Persons.** FSboard signer ids are global: 147 ids = 147 signers. A person is keyed `fsboard:<id>`.

**Identity.**
- **Method:** phrase **and** near-identical hand landmarks (wrist, thumb tip, index MCP; 0.01 grid, two shifted grids),
  compared against all 126,203 FSboard train-file recordings.
- **Mapped:** 114 of 117 participants, one-to-one, to train/dev persons.
- **No participant is an FSboard validation or test person.** Those ids never occur in FSboard's training splits.

**Exclusions** (by the split files, mechanically, and asserted on the entries in `Corpus`):
- The 3 unmapped participants (47, 92, 159).
- **Two reference persons, who never train, dev or test:**
  - `fsboard:0ba8` (participant 241). Its 281 videos were used for diagnosis and for the feature decisions, so it is
    **diagnostic only** and is not the gate.
  - **`fsboard:0bea` (participant 112), the declared G0 signer.**
    - **How chosen** (the coordinator's rule, fixed 2026-12-27): of the FSboard train-split signers with public videos
      other than 0ba8, take the one with the most same-clip competition copies. Counted from FSboard's metadata and
      the competition index only: no landmark or video of either signer was opened.
    - **Result:** 0bea, 760 of 768 videos, against 03ad (participant 223), 473 of 677.
    - **Mapping verified:** 112 → 0bea, 1,760 of 1,939 sequences matched, no runner-up.
    - **Access:** its videos are fetched and extracted only by `g0-prepare` after declaration, for the declared G0
      read.
- Prompts that FSboard uses only in validation or test (by hash; 151 sequences).
- **Dev and test hold only phrases never seen in training** (the coordinator's revised decision, 2026-12-27).
  - Training keeps every phrase.
  - **One phrase identity everywhere** (dev/test rule, G1, G0): `fsboard.phrase_key`, the hash of the **letters-only**
    phrase. Near-copies that differ only in digits, spaces or punctuation are the same phrase (88 of 89 near-copies
    found differ only in digits). A phrase without letters falls back to the normalised prompt.
  - A dev or test sequence whose phrase key occurs among the training source's train-split candidates (before the clip
    filters, the conservative side) is dropped from dev and test entirely. It is not reported as primary.
  - The same key set is stored by `train` (`train_prompt_hashes.json`) and used by `validate` and G0.
  - So **G1, checkpoint choice and the in-domain test** read only phrase-unseen sequences. That is the same protection
    against memorised phrases, with about 2× more training data than excluding the phrases from training.
  - Before any phrase rule, 68.7% of dev and 73.0% of test sequences shared a phrase with training.

**Route A requirements.** Route A **requires** `test_salt` and `test_fraction`, the split files, both reference persons (0ba8, 0bea) in
the exclusions, `person_keys: global` and `heldout_phrase_unseen: true`. A missing one is a hard error.
`Corpus` asserts that no train or dev entry belongs to:
- a test person;
- an excluded or reference person (0ba8, 0bea);
- an unmapped participant.

Mutation tests M2 (no test hash), M3 (no prompt exclusion), M9 (a reference person not excluded), and the phrase-unseen dev/test and
fixed-split mutations, all fail the suite.

**Gate sets.** Corpora with a fixed split (FLEURS, G5) apply neither the exclusions nor the test hash; those govern the
training source only.

**Usable counts after every exclusion and the clip filters** (empty; > 768 frames at the longest stretch;
CTC-infeasible at the clip's own speed; hand on < 25% of frames):

| Split | Sequences | Persons |
|---|---|---|
| Train | **74,117** | 94 |
| Dev (phrase-unseen only) | 1,796 | 6 |
| Test (phrase-unseen only) | 2,351 | 9 |

Two test persons and one dev person have no phrase-unseen sequence left.

**Dropped** (`reports/asl_fingerspelling_2023_route_a_counts_v5.json`, reproduced by
`scripts/fingerspelling_l1_v2_counts.py` from the cache indexes and v2-split-v2):

| Reason | Sequences |
|---|---|
| Hand-scarce | 19,149 |
| Test phrase seen in training | 7,554 |
| Dev phrase seen in training | 6,005 |
| Excluded signers | 4,708 (incl. both reference persons) |
| CTC-infeasible | 3,381 |
| Hand frames below the target | 927 |
| FSboard held-out prompts | 150 |
| Too long | 27 |

**Training is about 2× larger** than under the earlier rule (36,672). Dev and test are smaller and phrase-unseen
throughout.

## 2. Gates before L1 v2 may grade (all applied by `fingerspelling_l1_v2.gates_v2`; thresholds in `GATES_V2`, equal to this table)

**How figures are computed:**
- Corpus CER.
- **G1 and any person-level bound:** a **Student-t** upper bound over per-person CERs (97.5% quantile, df = persons − 1;
  9 test persons in Route A). The person bootstrap is reported only: with 6–9 persons its percentile bound misses 7–9%
  of the time, against 2.5%.
- FLEURS resamples sentences (2,000 draws). G0 resamples clips, paired (2,000 draws).
- Inputs longer than 768 frames are read **windowed** (§3).

| Gate | Measure | Threshold |
|---|---|---|
| G0a data layout (before training) | Training-source layout: `release_layout_share` | Route A ≤ 0.01 (passed on all 121 files); Route B recovered, a mixed layout refused |
| **G0 extractor transfer** (after training, read by `validate`; it replaces and contains v1's 5(e)) | **Set:** the declared G0 signer `fsboard:0bea` (§1.2), excluded from training, dev and test in both routes (0ba8 is diagnostic only). Its 768 public videos are fetched and extracted by `g0-prepare` after declaration (legacy Holistic, display rotation; private R2 `…/fsboard-v1-g0video-holistic-v1/`). Every clip whose recording also exists in the training source is read **both ways at clip level**: our extraction (cut to the annotation window) against the training source's copy (Route A: participant 112's sequence with the same phrase, unique within 112; expected about 760 same-clip pairs by metadata; Route B: the recovered FSboard release of the same clip). Clip level, so frame offsets and re-cuts do not matter. **Same clip:** a copy under half our clip's length is another cut or take; it is not read and is counted. **Measures:** letters-only CER of each side; **paired** bootstrap over clips (2,000 draws, seed 0, 95% percentile). Counts are reported (candidates, not-same-clip, read). | **Both bounds are computed on the clips whose phrase (letters-only key) is unseen in training** when ≥ 50 exist, else on all clips (`bounds_on` says which), with ONE paired bootstrap over those clips: **CER(ours) − CER(source), upper bound ≤ 0.05**, **and CER(ours), upper bound ≤ 0.30** (G1's bound 0.25 + 0.05); **and ≥ 50 clips in the bounds**. Clips with seen phrases are read and reported only, because memorised reads would pull the gap toward 0. One source copy pairs once. **Counts from metadata only** (`…_route_a_counts_v5.json`): 760 same-clip pairs expected, 0 duplicates, **428 phrase-unseen**, so the bounds will use those 428. **Extraction record:** `g0-prepare` writes `MANIFEST.json` (SHA-256 of every extraction, rule SHA, code digest) write-once, and `validate` refuses any extraction that is not the recorded one. A fail fails the instrument (`gates_v2`). |
| G0r landmark comparison (report only) | Per-joint 2D median between the source copy and our extraction of the same clips (`landmark-report`) | **Report only.** Preview on the diagnostic person 0ba8, Route A (`reports/fingerspelling_l1_v2_g0_parity_preview.json`): median 0.144 hand units, p90 0.41, on 109 aligned clips of 243 candidates. `start` does **not** consult it. |
| G1 in domain | Letters-only CER on the route's in-domain test; **Student-t upper bound over per-person CERs** | ≤ 0.25. The in-domain test holds only phrase-unseen sequences (§1.2), so G1 is phrase-unseen by construction. The subset is reported again from the run's stored train prompt hashes as a check. |
| G1b | All-character CER, upper bound | ≤ 0.30 (report) |
| G2 per-letter reliability | Count ≥ 50, recall ≥ 0.80, precision ≥ 0.80 | Route A: ≥ 20 of 26 graded. Route B: ≥ 6 of its 8. |
| G3a no hand (structural) | Both hand slots removed | Letters per clip ≤ 0.5 and CER ≥ 0.95 |
| G3a′ constant input (structural) | Hands **and** pose removed | Letters per clip ≤ 0.2 |
| G3b still | Every frame = the middle hand frame | CER ≥ 0.85 |
| G3c shuffled | Random frame order | CER ≥ 0.80 and ≥ chance − 0.10 |
| G3e second hand | `distractor` and `distractor_raised`: a still hand in the other slot, detected when the spelling hand is; raised means held above it. The spelling slot is decided **before** the distractor is added, so a left-slot spelling hand is never the one moved (tested). | CER ≤ in-domain CER + 0.05 for both |
| **G3f rest hand (never trained)** | An **authored relaxed rest hand** (`relaxed_rest_hand`: fingers hanging down, loosely curled about 25° per joint, thumb alongside; not a manual-alphabet shape), at the clip's hand size, held low and still in the spelling slot. It is authored with 21 joints and cut to the route's joints (Route B: 0–6). Tested on both routes. | Letters per clip ≤ 0.5 |
| **G3g frozen shape (never trained)** | The clip's real wrist path with the handshape frozen to its median | Letters emitted ≤ 0.25 × reference letters |
| G4 slow rate | Clips whose rate over the **whole clip duration** (signed characters ÷ clip seconds) exceeds 2.4/s by ≥ 1.25×, slowed to 2.4/s with the stretch **capped at 2.0** (near the trained 0.45–1.3; the number capped is reported), read whole through the windowed reader (no 768-frame truncation); ≥ 100 clips | Rise ≤ 0.10 |
| G4b fast rate | Stretch 0.5 (2× faster). **Disclosure:** on short clips this can leave fewer frames than CTC needs, which forces deletions; their number is reported (`clips_too_short_for_ctc_at_2x`). | CER ≤ in-domain CER + 0.10 |
| G4c word cuts | Single words cut at the model's own CTC peaks + 3 frames | Report only |
| **G5F FLEURS-ASL-FS** (primary; §3) | Term CER (letters only), sentences resampled; chance; false alarms; per interpreter | Upper bound ≤ G1 hi + 0.20 **and** ≤ chance − 0.40. False alarms ≤ 0.10 letters/s on the 476 sentences without fingerspelling, **and** ≤ 25% of them with any letter. Every interpreter's term CER ≤ that interpreter's chance − 0.30. ≥ 5,000 letters scored. |
| G5 ASLLRP (secondary, disclosed) | Letters-only CER, spans resampled | Upper bound ≤ G1 hi + 0.15. **Disclosure:** v1 read it once on the defective layout; its pooled statistics shaped v2's speed, cut and second-hand design. |
| 5(e) extractor check | Contained in G0 (the same comparison as v1's 5(e), on the training source's own copies of the clips) | As G0 |
| G6 render parity, G7 invariance | As v1; G7 includes the v2 tests (mirror, label swap, left-handed, canvas, recovered = true on 7 joints, second hand at 0.5/0.7/0.79 presence) | Pass |

**About G3a and G3a′.** Both are byte-identical to the no-hand negatives v2 trains on. They are kept as declared
structural checks. G3f and G3g are the controls the model never trains on.

**If any gate fails, L1 v2 does not grade.** Thresholds are never changed after a read.

## 3. G5F: FLEURS-ASL-FS (evaluation only; never trained on, never used for selection)

**Set:** Kaggle `googleai/fleurs-asl`, CC BY-SA 4.0. Built by `scripts/fingerspelling_fleurs_gate.py`; counts in
`reports/fingerspelling_fleurs_gate_summary.json`.
- 1,749 sentences: 1,273 with fingerspelling, 476 without.
- 2,818 terms of 2+ letters, 19,322 letters.
- 5 interpreters, 7.3 h, read at 30 fps.

**Read:** every sentence, whole, including the 476 without fingerspelling. Nothing is filtered (`keep_all`), and
neither the training exclusions nor the test hash apply.

**Windowed read for inputs over 768 frames:**
- Windows of **600 frames every 450**.
- Each frame's log-probabilities come from the window whose centre is nearest, so each 150-frame overlap is cut at its
  middle.
- One greedy CTC path over the stitched frames.
- A per-frame model gives exactly the one-pass result (tested).

**Scoring:**
- **Letters only.** Digits, spaces and punctuation are dropped from both references and readings.
- **Term CER, an ordered non-overlapping alignment** (owner-approved, replacing independent substring matching):
  - The sentence's terms of 2+ letters, **in order**, are aligned to the letters-only reading by one DP.
  - Each term consumes its own disjoint span; spans are in order; gaps between spans and the start and end are free.
  - Per-term errors come from the alignment. A reading credits a term once: "anna" against [anna, anna] scores 4 of 8.
  - A swapped order is penalised.
  - Long junk readings score no better than chance computed by the same scorer (tested).
- **Chance**, by the same ordered scorer: the same terms scored against the reading of another sentence by the **same
  interpreter** from a **different document**. The pairing is deterministic: the next such sentence in (interpreter, document, id) order.
- **Sequence CER** (report): the concatenated terms against all of the reading's letters.
- **False alarms:** letters per second over the 476 sentences without fingerspelling, and the share of them with any
  letter.

**Exact reconciliation.** `validate` gives a FLEURS verdict only if the read reconciles exactly to the gate set's
pinned counts:
- 1,749 sentences, each read once;
- 476 without fingerspelling;
- 2,818 terms of 2+ letters.

The counts come from `reports/fingerspelling_fleurs_gate_summary.json`, SHA-256
`0128ebcdf3822ebb4dc21820aab035915a81dd31514e4dc0b599c4cb7fe4adb5`. Any shortfall or excess fails G5F; there is no
partial verdict.

**Unpaired sentences.** A sentence with terms but no cross-document partner of its interpreter would get chance 1.0.
Any such sentence fails reconciliation. Document ids are parsed from the example id's own format
(`<dev|devtest>_document_<n>_sentence_<m>_signer_<s>`); anything else is refused.

**Disclosure:** the FLEURS bootstrap resamples sentences and **ignores the clustering by 5 interpreters**. The
per-interpreter bound (each interpreter's term CER ≤ that interpreter's chance − 0.30) mitigates this.

**Disclosure:** whether FLEURS's 5 interpreters overlap FSboard or competition signers is **unknown**. The datasets
publish no identities, and none is inferred.

## 4. Training run (one stage; declared values)

**Configuration:**
- Route A config (Route B: its config).
- **Features v2:**
  - Face-referenced, no arm features, every feature 0 without the hand.
  - **Hand shape is centred on the joints' centroid** (translation only; the coordinator's decision after the parity
    diagnosis), so a wrist-point error no longer spreads to every joint.
  - The unit is the clip's median **centroid size**: the RMS distance of the joints from their centroid, using every
    joint.
  - **In-plane rotation is not normalised** (H/U, P/K, G/Q).
  - Slot choice is **articulation first** when both hands are present on ≥ 10% of frames, then presence, then height.
- **One fixed temporal low-pass** (`data.lowpass_hz` 12.0): a zero-phase Gaussian, −3 dB at 12 Hz (σ = 0.331 frames at
  30 fps). It acts on the hand-shape and wrist features before the velocities, inside `features_v2`. It is applied
  **identically** by every v2 reader: training, dev, the in-domain test, FLEURS, G5, G0, and the render reads, which
  must pass the config's `lowpass_hz`.
  - **Derivation, from Route A training statistics only** (not from any gap measured on 0ba8 or 0bea):
    - The rate is signed characters per second over whole clip durations, for training-split clips passing the
      corpus filters, on the **final training set** (74,117 clips; `scripts/fingerspelling_l1_v2_counts.py`): p50 3.50,
      p90 5.47, **p99 7.95**, p99.9 13.3. (An earlier figure of 74,214 clips came from the rules before the phrase rule
      and the hand-frame filter; p99 was 7.94.) (The rate over hand-present time is
      inflated by the competition copies' detection gaps, p99 36.7, so it is not used.)
    - Each character is one handshape transition, so the fastest alternation is r/2 Hz.
    - Keep twice that: r99 = 7.95 Hz.
    - Multiply by a safety margin of 1.5, because clip durations include lead-in and lead-out, so they underestimate
      the signing rate, and because natural signing is faster (G5's median is 7.1/s).
    - Result: 1.5 × 7.95 = 11.93 → **12 Hz**.
  - **Consequence, stated plainly:** at 30 fps (Nyquist 15 Hz) this filter is nearly the identity (about 1% weight on
    each neighbour). The copies' extra jitter lies inside the band letters need, so it cannot be filtered out without
    risking letters. G0 judges it.
  - **Missing hands stay missing:**
    - A gap of at most 2 frames inside a run is bridged by linear interpolation **for the filter's input only** (the
      frames stay missing, with features 0).
    - Longer gaps split runs, and nothing is carried across them.
    - At run edges the kernel is renormalised.
- Augmentation:
  - stretch 0.45–1.3; a speed-up too fast for CTC falls back to the clip's own speed;
  - hand noise ≤ 0.05 hand units (calibrated: resolution costs about 0.02);
  - no-hand negatives 0.05 with empty targets;
  - a second-hand distractor at 0.1 (detected exactly when the spelling hand is);
  - v1's similarity transform and hand-drop spans.
- Conformer and CTC as v1.
- Dev: L1's dev hash on the person. Checkpoint: the dev-best epoch.

**Post-augmentation positive check** (owner-approved):
- **The check:** after every augmentation (similarity transform, hand-drop spans, noise, speed, distractor), a labelled
  example must still hold the spelling hand on:
  - ≥ the training presence floor, `min_present_share` 0.25 (the clip filter's own floor), of its frames; **and**
  - ≥ `ctc_min_frames(target)` frames. CTC needs one frame per emitted token plus a blank between equal neighbours,
    and a letter cannot be read without the hand, so N = 1 hand frame per token.
- **Otherwise** the clean example is used. If even that fails, the label is dropped and the hands removed: no label
  ever sits on a hand-free input.
- **Counting:** reverts and dropped labels are counted per batch and stored in the run's `best.json`
  (`positive_check`).
- **Pre-filter:** v2 drops clips whose index shows fewer hand frames than the target needs
  (`hand_frames_below_target`).
- **Test:** a stress test (hand on ~30% of frames, 8 drop spans of up to 20 frames, 2× speed, noise, distractor)
  asserts zero labelled examples with all-zero hand features.

**The word-crop stage is dropped from v2** (decision on should-fix 7). Its code is out of the training path; word cuts
are G4c, report only.

**Cost** (one L40S at $1.09/h):

| Item | Cost |
|---|---|
| Train, ≤ 5 h | ≤ $5.5 |
| Validate, about 1.5 h (FLEURS windowed) | about $1.6 |
| Conversion, identity and FLEURS build | done on the Mac, $0 |
| **Total** | **≤ about $7.6** |

## 5. Anti-favourability controls

As v1 §5, with these corrections:
- **5(d):** the degrade target is the true hand size, measured on Route A's training landmarks before declaration (or
  684 px, one signer, for Route B; disclosed).
- **5(e):** contained in G0 (computed by `validate`).
- **Route B:** a render with each unseen finger (middle, ring, little) set wrong must read **the same** as the authored
  render. This documents its blindness.

## 6. Doubts

- **Parity on the input features** (`reports/fingerspelling_l1_v2_parity_diagnosis.md`, data only).
  - The feature gap is not small: about 45% of the letter-to-letter scale at the best offset.
  - It is structural, with three sources:
    - **detection sparsity:** the competition copies hold the hand on 55% of frames against our 90%;
    - **per-frame jitter**, which DTW reduces by 40%;
    - **wrist anchoring.**
  - After a per-frame similarity fit, the handshapes agree to 0.038 per joint.
  - G0 decides. Options (centroid centring) are listed there for a decision before declaration; none is adopted.
- **The raw landmark comparison is report only.** On the same recordings, the competition landmarks differ from our
  extraction by a median 0.144 hand units (p90 0.41). Neither mirroring, a fixed canvas transform nor frame timing
  explains it.
  - By the coordinator's decision (2026-12-27), the question is answered **downstream**: G0 reads the same recordings
    both ways with the trained model.
  - `start` does not consult the landmark bound.
  - If G0 fails, the instrument fails, and the fallback is Route C (§7).
- **Smaller dev and test.** 1,796 and 2,351 phrase-unseen sequences (6 and 9 persons). G2's count ≥ 50 per letter
  may leave rare letters (q, x, z) ungraded. Training: 74,117 sequences from 94 persons, against v1's 112,937.
- **FLEURS scoring** is sentence-level with an ordered alignment and free gaps, so chance is generous. Hence the chance-relative bounds
  and the cross-document chance.
- **One G0 signer** (0bea) carries G0: about 760 same-clip pairs expected from metadata. 0ba8 informed the feature
  decisions and is therefore not used as a gate.
- **Route B is partial by construction.**

## 7. Route C: fallback if G0 fails (documented, not started)

**What it is.** Train on **our** extraction of FSboard videos, so training and every read use one extractor (legacy
Holistic 0.10.14 with display rotation).

**Availability (Kaggle listing, 2026-12-26).** The public FSboard release contains videos for:
- the **test split** (12,529 clips, 118 GB): retired, never usable;
- **3 train-split signers** (1,726 clips, 14 GB): 0ba8 (diagnostic), 0bea (the G0 signer) and 03ad.

No video exists for the other 144 train signers or for the validation split. The 1.42 TB dataset is mostly landmark
shards with face meshes. So Route C needs **FSboard's train videos from Google**: an owner request, and a message on
the owner's behalf. The owner is considering that request (2026-12-27); nothing has been sent. With the public videos alone, it has 2 usable training signers, which is too few.

**Cost if the train videos were obtained** (estimates):
- **Size:** about 151k clips and 266 h. About 1.4 TB of video at the measured ~9.7 MB per clip.
- **Extraction:** 28.7M frames at 30 fps. Measured: about 18 frames/s per worker on 1836×3264 phone video (20 s for 361
  frames), so about 440 worker-hours.
  - On one 32-vCPU CPU pod (28 workers): about 16 h of extraction, plus about 4 h of download at ~100 MB/s and the
    upload of about 25 GB of landmarks.
  - About 20 h in all, at an estimated $0.5–1.0/h for a 32-vCPU CPU pod (to be confirmed from the catalogue before
    launch): **about $10–20**.
  - Two pods in parallel halve the time at the same cost. Both stay within the $6/h total.
- **Then:** the v2 training run as in §4 (≤ $5.5), with G0 becoming a check of a single extractor.

The identity map, person keys, exclusions and test hashing carry over unchanged, keyed by FSboard ids.
