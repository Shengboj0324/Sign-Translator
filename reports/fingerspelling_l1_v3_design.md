# Instrument L1 v3: design (DRAFT, not declared, nothing trained)

**Status:** design only, 2026-12-27.
- Branch `fingerspelling-l1-v3-design`, from `fingerspelling-l1-v2-diagnosis` at 37e0a91.
- v2's rule and code stay frozen.
- v3 gets its own rule file (`reports/fingerspelling_instrument_rule_v3.md`, not written yet), its own prefix
  (`training-runs/fingerspelling-l1-v3/`) and its own command (`scripts/fingerspelling_l1_v3.py`), as v2 did for v1.

## 0. Recommendation in one paragraph

**Build v3 as a known-span letter reader, not an open-signing reader.** The grader needs exactly three things:
- letters read off a fingerspelled span **whose start and end we know** (we render it);
- no letters invented by the rest pose, the lead-in or the return;
- one letter, not several, for a held handshape.

v2 failed on the second and third of these:
- **Held frame:** 3.5 letters per clip on a single held frame.
- **Frozen handshape:** 2.3 letters per clip on a frozen handshape moving with the real wrist.
- **Rest:** 0.60 letters per clip on an authored rest hand.

**Training additions:**
- ordinary-signing and real-rest **negatives**, extracted with the **same red/blue-swapped pipeline as the positives**;
- synthetic **held-letter positives**;
- isolated-letter and word **crops**.

**Gates:**
- **The fresh cross-domain gate** is the one that matches the grader's use: isolated citation letters from ASLLVD and
  WLASL, never read by any L1.
- **Gated in scope:** false alarms at rest and at the span edges.
- **Report only:** false alarms in open signing (out of scope).
- **Report only, disclosed:** FLEURS and G5, already read by v2 and slanted towards natural fast signing.
- **Not built:** a second-stage span detector. The grader does not need one, and no clean detector training data
  exists.

## 1. What v2 measured (validation.json SHA-256 `897320ac3b0c44ccf45c6ed6f751bb8aba225a9c51e5ada47c6e14139c333435`)

| Gate | v2 result | Bound | Verdict | What it says |
|---|---|---|---|---|
| G1 letters-only (9 test persons) | 0.140; t upper bound 0.205 (bootstrap upper bound 0.184) | ≤ 0.25 | pass | In-domain reading is good |
| G2 | 22 letters graded; p, q, x, y not | ≥ 20 | pass | q and x are rare (18 and 36 occurrences); p (recall 0.79) and y (0.78) fall just short |
| G0 extractor transfer (0bea, 223 phrase-unseen clips) | ours 0.033, competition copy 0.094; gap upper bound −0.035 | gap ≤ 0.05, ours ≤ 0.30 | pass | **The reader reads our clean RGB extraction better than its own red/blue-swapped training style.** The style difference does not hurt positives |
| G3a no hand / G3a′ constant | 0.0 / 0.0 letters per clip | ≤ 0.5 / ≤ 0.2 | pass | Trained-on negatives work |
| G3b still (the middle hand frame held) | CER 0.94, **3.54 letters per clip** | CER ≥ 0.85 | pass (as declared) | **It invents several letters on a held frame**; bad for isolated letters |
| G3e distractor | 0.1156 / 0.1158 vs 0.1156 | rise ≤ 0.05 | pass | |
| **G3f rest hand (never trained)** | **0.60 letters per clip** | ≤ 0.5 | **fail** | It emits letters on a resting hand |
| **G3g frozen shape (never trained)** | **2.34 letters per clip**, share 0.38 | share ≤ 0.25 | **fail** | It emits letters whenever the hand moves |
| G4 slow (786 clips, median stretch 1.52) | 0.187 vs 0.171 | rise ≤ 0.10 | pass | |
| G4b 2× fast | 0.142 vs 0.116 | rise ≤ 0.10 | pass | |
| **G5 ASLLRP spans** | **0.688** (upper bound 0.714) | ≤ G1 + 0.15 | **fail** | Natural fast spans: median **10.0 letters/s** without margins; only 13 of 935 spans are ≤ 4.5/s |
| **G5F FLEURS** | term CER 0.464 (upper bound 0.480) vs chance 0.847; **false alarms 0.177 letters/s; 71% of the 476 sentences without fingerspelling emit something** | term ≤ chance − 0.40 and ≤ G1 + 0.20; false alarms ≤ 0.10/s and ≤ 25% | **fail** | Reading of terms is far above chance; the failure is false alarms (out of scope for a known-span grader) and the G1 + 0.20 margin |
| Word cuts (report) | CER 0.162, word accuracy 0.52 | report | | |

**Root cause, from the controls:**
- The model emits letters at a roughly constant rate whenever a hand is present and moving or held: still 3.5,
  frozen 2.3, rest 0.6.
- It never trained on such an input with an empty target. Its only negatives were no-hand and constant inputs, and
  those it learned perfectly (0.0).
- **So negatives work for the input types they cover.** v3 must cover rest, holds and ordinary signing, without
  teaching the model to suppress a genuinely held letter.

## 2. Negatives, and the tracking-style trap (item 1)

### 2.1 The trap

The positives are competition landmarks. `reports/fingerspelling_extractor_match_search.md` (branch
`fingerspelling-extractor-match-search`) found how they were made:
- the pipeline: legacy Holistic, complexity 1, video mode, smoothing on, **red and blue swapped** (BGR fed as RGB);
- the effect: hand presence about 0.50 against 0.98 for ours; frame-to-frame jitter 0.082 against 0.030; a
  high-frequency share of 0.44 against 0.24.

**Tracking style alone separates the two pipelines almost perfectly.** If negatives are extracted with correct colours
while every positive is swapped, then "clean, dense tracking ⇒ no letters" becomes a perfect shortcut. Every
evaluation input (FLEURS, G0, renders, isolated letters) is clean. The shortcut would erase the very reading that G0
showed works: ours 0.033.

### 2.2 Options

| Option | Effect on the shortcut | Cost | Verdict |
|---|---|---|---|
| (A) Extract every training negative with the **same swapped pipeline** (a v3 `--swap-rb` extractor flag; the search showed the BGR runs of 0.10.14 and 0.10.21 agree) | Style carries no class information: both classes are swapped | One extra decode per clip | **Recommended** |
| (B) Mix styles in both classes (add clean positives) | Clean positives exist only for 03ad (677 clips, one person; 0ba8 and 0bea are reference persons). Clean must have the same share in both classes (≈ 0.9%), else style predicts class | Small | Too few clean positives; only as a 1:1 matched add-on |
| (C) Clean negatives only | Creates the shortcut | — | **Rejected** |
| (D) Style-randomising augmentation (random hand-frame dropout at about 50%, jitter matched to the BGR spectra) on all inputs | Weakens style cues; cannot create clean positives | Small | Optional extra on top of (A) |

**Recommendation: (A), plus a style-paired control.**
- Every false-alarm gate set is extracted **both** ways.
- Its false-alarm rate on the clean (evaluation-style) extraction must not exceed the swapped one by more than a fixed
  margin.
- G0 keeps the positive-side transfer check.

(D) may be added at a low rate. It is not relied on.

**Check before training (data only):** on 200 negative clips, compare presence and jitter of the swapped extraction
with the positives' distribution (about 0.50 and 0.08). They must match within the search's own run-to-run floor.

### 2.3 Sources (licences, house rules, signer overlap)

| Source | What | Licence and house rule | Use in v3 |
|---|---|---|---|
| **ASL Citizen** (held: 45.9 GB zip; 52 signers, 2,731 lexical signs, about 83k clips) | Isolated lexical signs with a natural rest → sign → rest | Microsoft Research licence: "non-commercial, non-revenue generating, research purposes" (licence page in R2). Instrument use is internal, the weights are not published, consistent with the release audit | **Main negative source.** Train on a hashed 80% of signers; hold 20% of signers out for the false-alarm gate. Exclude lexicalised fingerspelled glosses (`#…`, single letters) and number signs by gloss list |
| **How2Sign** train, `signer_component` c02 and c04 only (never c00, test or validation signers) (held: raw video 692 GB) | Continuous instructional signing | BY-NC; house rule (round14 hygiene) allows train reads of c02 and c04 only | **c02 → training negatives**, **c04 → false-alarm gate**. **Risk:** How2Sign contains unmarked fingerspelling (names, numbers). Drop sentences whose English has capitalised non-initial words, digits or acronyms; the residual risk is disclosed |
| **Real rest segments** | Frames before the first and after the last hand motion in ASL Citizen clips (hands down or still) | As above | Rest negatives (empty target). They teach "rest ⇒ nothing" **without** using the authored rest shape of G3f |
| Kaggle `asl-signs` (Google ISLR 2023, PopSign recordings: 21 participants, 250 signs, about 94k landmark sequences) | Isolated signs, **phone selfie capture, Google's landmark pipeline**, probably the same swapped style as the positives | Needs **the owner to accept the competition rules** (download refused today). Licence to be read then (likely CC BY 4.0) | **Best style match if confirmed:** verify with the extractor-match method on the PopSign game videos we hold (0.2 GB). Owner action |
| WLASL v0.3 (C-UDA 1.0, computational use), Sem-Lex, MS-ASL | Isolated signs | WLASL is computational use only; MS-ASL's videos are not held | WLASL's **21 letter clips → cross-domain letter gate**. No other use |
| ASLLVD letters (inside ASLLRP DAI 2) | 72 isolated citation letters, 4 signers | Research only | **Cross-domain letter gate** (never read by any L1) |

**Overlap with gates.**
- FSboard, competition and FLEURS identities are not published.
- Overlap between ASL Citizen or How2Sign signers and FLEURS interpreters or ASLLRP signers is **unknown**, and is
  disclosed.
- It matters only for a negative used in training and also appearing in a gate: the false-alarm gates use held-out
  signers of the same corpora, so no training negative's signer is in them.

### 2.4 Positives that teach "a held shape is ONE letter"

- **Held-letter positives.**
  - Take a forced-alignment peak frame of a letter in a TRAIN clip. Forced alignment uses the known text, done by the
    frozen v2 checkpoint on training data only.
  - Hold it 0.4–1.2 s with tracking jitter, between short real lead-in and return segments from the same clip.
  - Target: that one letter.
- **Isolated-letter and short-word crops** (2–6 letters, with 3–10 frames of natural margin) from forced alignment.
  This is v2's dropped "stage 2", now essential to the grader's use.
- **Tension to manage:** rest and frozen negatives must not suppress real held letters.
  - Rest negatives come from *real non-letter rest* (hands down, ASL Citizen).
  - Never from frozen letter shapes.
  - The G3g frozen-shape control is redefined (§4): a frozen handshape is at most **one** letter.

**Mix (draft):**

| Share | Items |
|---|---|
| 55% | full positive clips |
| 15% | crops |
| 10% | held letters |
| 12% | ordinary-signing negatives |
| 5% | real-rest negatives |
| 3% | no-hand |

## 3. Two-stage (span detector + reader) or one CTC with negatives (item 2)

| | One CTC with negatives (recommended) | Detector + reader |
|---|---|---|
| Evidence | v2's CTC learned blank perfectly for every negative type it saw (no hand 0.0, constant 0.0), and failed only on unseen types | — |
| Training data | Exists (§2.3) | A detector needs fingerspelled spans **in context**. Our only such spans are G5 (ASLLRP, a gate) and FLEURS (a gate, no spans). ChicagoFSWild has no stated licence. Synthetic splicing (negative + positive + negative) would teach the camera and signer *change* at the splice |
| Grader need | Known spans: no detection needed | Detection is unused by the grader |
| Gates and code | One model | Two models, two sets of gates, compounding errors |
| Cost | One run | About 2× |

**Recommendation: one CTC.**
- Splicing (positives embedded between negatives of the **same** style) is optional, at a low share, for robustness at
  span edges.
- It is never the basis of a gate.

## 4. Gates for v3 (item 3)

**Honest statement.** No fresh cross-domain **word-level** reading gate exists.
- G5 and FLEURS have been read by v2, and v3 is designed knowing their failure modes.
- ASLLRP partitions are all used.
- 2M-Flores (held, CC BY-SA, about 236 spelled words, essentially one signer) has no span timing: as a sentence-level
  read it would test false alarms again, not known-span reading. It is a fresh **report**.

**A fresh cross-domain gate does exist for the grader's actual use:** isolated letters.

| Gate | Set | Measure | Bound (proposal, fixed before any read) |
|---|---|---|---|
| G1 in domain | Route A test persons, phrase-unseen; same persons as v2, disclosed | Letters-only, t upper bound | ≤ 0.25 |
| G2 | As v2 | | ≥ 20 graded |
| **GI isolated letters, in domain** | Single-letter crops of test persons (forced alignment), with natural margins | top-1 accuracy (exactly one letter, correct) | Wilson lower bound ≥ 0.80 |
| **GX isolated letters, cross domain (fresh)** | ASLLVD 72 + WLASL 21 citation letters, our clean extraction, one clip per read | top-1 accuracy; per-letter table; "exactly one letter emitted" rate | Accuracy Wilson LB ≥ 0.60 (needs ≥ 66 of 93 correct, point accuracy ≥ 0.71); exactly one letter on ≥ 85%. Small set, so the per-letter table is report |
| **G3b′ held frame** (redefined) | The middle hand frame held, test persons | Letters per clip | ≤ 1.2, and the emitted letter equals the reference letter at that frame on ≥ 70% |
| G3f rest (authored, never trained) | As v2 | Letters per clip | ≤ 0.5 |
| **G3g′ frozen shape** (redefined) | As v2 | Letters per clip | ≤ 1.2 (a held shape is at most one letter) |
| **GF-rest false alarms, fresh** | Rest and transition segments of **held-out ASL Citizen signers** (start and end of clips) | Letters per segment | ≤ 0.1 |
| **GF-lex false alarms, fresh** (in scope for span edges) | Held-out ASL Citizen signers' lexical signs (letter-shaped signs flagged) | Letters per clip | ≤ 0.3 overall; report letter-handshape signs separately |
| GF-open false alarms, fresh (report) | How2Sign c04 filtered sentences | Letters/s; share emitting | Report (out of scope; residual fingerspelling disclosed) |
| **Style pair** | GF-lex and GF-rest extracted clean and swapped | Clean false alarms − swapped false alarms | ≤ 0.1 letters per clip |
| G0 | 0bea, as v2 | | As v2 |
| G4, G4b | As v2 | | As v2 |
| G5, G5F (disclosed secondary) | As read by v2 | | **Report only.** G5's speed (median 10 letters/s) is outside the grader's 2.4–4.5/s, and both were seen. Not used to tune |

## 5. What grading the authored alphabet actually requires (item 4)

- **Inputs:** clean renders through our extractor (clean RGB style, the style G0 shows reads best):
  - 26 isolated letters (lead-in from rest, hold, return);
  - double letters;
  - short words and names at 2.4, 3.5 and 4.5 letters/s.
- **Known span:** we render it.
- **Needed:**
  - (i) the correct single letter on a hold;
  - (ii) correct letter strings at 2.4–4.5/s;
  - (iii) nothing from the rest and transitions at the span edges;
  - (iv) near-miss discrimination and the orientation controls (v1 §5).
- **Not needed:** detecting fingerspelling inside open signing, or staying silent through minutes of lexical signing.
- **So the honest scope is "known-span letter reader for isolated and slow fingerspelling".**
  - Its gates are GI, GX, G3b′, G3f, G3g′, GF-rest, GF-lex, the style pair, G0, G1 and G2.
  - Open-signing false alarms and natural-speed cross-domain reading (G5, FLEURS) are reported, not claimed.
- **This narrows what L1 v3 can certify.** A grade from v3 says "a reader trained on real signers reads these letters
  off a known span". It does not say the avatar would be understood inside running signing. That remains for the
  human layer.

## 6. Cost and steps (one L40S at $1.09/h; Mac work free)

| Step | Where | Time | Cost |
|---|---|---|---|
| v3 extractor flag `--swap-rb` (new file; v2 frozen) + tests | Mac | 0.5 day | 0 |
| Style check on 200 negative clips | Mac | 1 h | 0 |
| ASL Citizen extraction, swapped (about 20k training clips ≈ 1.2M frames) + gate signers both ways (about 4k clips) | Mac 4 workers ≈ 4–6 h, or a 32-vCPU CPU pod ≈ 2 h | | 0 or about $2 |
| How2Sign c02 (training) and c04 (gate) subsets, about 3k + 1k filtered sentences | Mac | 2–3 h | 0 |
| ASLLVD 72 + WLASL 21 letters (clean) | Mac | minutes | 0 |
| Forced alignment of training clips with the frozen v2 checkpoint (train data only) | L40S | 0.3 h | $0.3 |
| Training (v2: 66,120 steps, 2.1 h; v3 about +30% items) | L40S | about 3 h | $3.3 |
| Validate (as v2, plus GI, GX and the false-alarm sets) | L40S | about 1.5 h | $1.6 |
| **Total** | | | **≈ $5–8** |

**Owner decisions:**
- (a) Accept the Kaggle `asl-signs` rules, for the best style-matched negatives (optional, not blocking).
- (b) Confirm the narrowed scope (§5).
- (c) Confirm ASL Citizen's research-only use for an internal instrument.

## 7. Risks

- **Negatives may suppress real held letters.** This is mitigated by held-letter positives, by rest negatives taken
  from real non-letter rest, and by G3b′ and GI.
- **Style shortcut through the negatives:** mitigated by (A) and the style-pair gate.
- **How2Sign negatives contain hidden fingerspelling:** filtered by text, used only at a small share, and gated only
  through the report.
- **GX is small (93 clips).** Its lower bound is wide; it confirms the scope, it is not a precision estimate.
- **Unknown signer overlap** across corpora (disclosed).
