# Clean retrain, stage 2: plan for the clean prior and the rest of a clean RC0

Written 2027-01-01, 21:01 UTC, on branch `clean-retrain-s2-plan` (from main 6ea70f0). Revised at 21:40 UTC after an
independent review (section 8).

**Plan only.** Nothing here was trained, no pod ran, and no instrument read anything.
- **New numbers:** only arithmetic and simulation on recorded figures (`scripts/clean_retrain_s2_plan_calc.py` →
  `reports/clean_retrain_stage2_plan_calc.json`; numpy and scipy, seed 0), plus counts from the stage-1 clean mix
  manifest (`clean-tok-core-v1`, SHA-256 `22a79baa…`; the script's `--clean-manifest`).
- **R2 reads:** small JSON and logs only: the `run.json` of W14b, F12, L11c, d2, s8c and d2c′, and the stage-prior
  logs of F12 and W14b.
- **Not a declared rule.** Each stage below needs its own rule, power simulation and independent review before it
  runs.

---

## 0. Headline

1. **What to run next:** Mac only, about 1.5–2 days, $0.
   - The code of section 5.1 and pre-tests PT1–PT7 (section 5.2).
   - Three pre-tests decide the design:
     - **PT1:** are T-c′'s codes as learnable as d2's?
     - **PT2:** how fast does copying grow with the number of times a word clip is seen?
     - **PT6:** the variance of a prior-against-prior read, which sets the caption and draw counts (24 draws expected).
   - Then declare the stage-2 rule (section 4.4), review it, and smoke it on the declaring bundle.
2. **Stage 2 itself:**
   - the clean prior **P0** on T-c′: W14b's chain recipe (the L11c leg, then the F12 leg) on How2Sign c02 plus ASLLVD,
     RIT and the ASLLRP plans;
   - a $3 first leg with a stop/go check;
   - then one declared read against RC0's generator, with vocabulary, word choice, timing and composition held fixed;
   - alongside: the CPU refits (decoder gains, vocabulary, stage-2 timing model, empty-sentence density), and training
     the release-clean selector rc1-c.
3. **Cost of stage 2:** about **55–81 L40S-hours, ≈ $60–89** at 16 draws, plus a CPU pod (≈ $2). If PT6 raises the
   read to 24 draws, as expected, it is about **74–106 L40S-hours, ≈ $80–116**.
   - **Declared bound: $130**, with at most 4 L40S at once (≈ $4.4/h).
   - **The whole path to a releasable build** (stages 1 and 1b's ≈ $7.3, then this, then gate S, gate-clean, the
     release read on a fresh set and gate M; `reports/research/clean_retrain_plan.md` §6) is about **$340–460**.
4. **Forecast** (section 3.4; a planning estimate with stated assumptions, not a measurement):
   - **The generator alone (T-c′ + P0 against d2 + W14b):** v1 likelihood margin over blank **−0.025 nats** (median;
     80% range −0.042 to −0.008). That sits right at the −0.024 non-inferiority margin.
   - **Chance of "parity"** (the non-inferiority primary) at 1,600 captions × 16 draws: **0.13–0.20**, depending on
     the variance model.
   - **Chance of "adequate"** (the clean generator carries meaning above blank, without copying): judged at roughly
     0.4–0.6. PT6 refines it.
   - **A full clean build against RC0 v6** (with a clean selector and the clean vocabulary with recovery rungs 0–3):
     **−0.067** (80% range −0.093 to −0.042). Non-inferiority at −0.024 against RC0 v6 is **not a realistic target**:
     P(true difference above the margin) ≈ 0.01.
   - **Plainly:** a clean build is expected to be measurably worse than RC0 v6 on the instruments. The selector, the
     vocabulary and the tokenizer each cost something, and YouTube's effect on words is the largest unknown.
5. **The stage-2 rule** has two pre-declared tiers (section 4.4):
   - **GO-PARITY:** non-inferior to W14b at −0.024.
   - **GO-ADEQUATE:** the clean arm's own margin and own sentence-specific margin above blank (lower bounds above 0),
     BLEU, spotting, wrist, word recognisability, copying and face guards held (G1, G2, G4, W1, W2, N), and the gap to
     W14b reported with its interval.
   - **STOP:** anything else.

   GO-ADEQUATE opens stage 3 only under the owner's D1(b), which is my default.
6. **Tokenizer: do not fix the recipe first** (section 2).
   - T-c′ is frozen: the prior never retrains it, and T-c′ is healthy under padding.
   - Its face margin is a data gap, which a stability fix does not close. Stage 2 adds a face guard instead.
   - A recipe fix becomes necessary if the lawyer rules out share-alike (a gaze-free retrain), or if PopSign face data
     is approved.
7. **Licence conflict, stated:** the coordinator's brief names CC BY-NC-SA as the intended weights licence, while the
   master plan's default is CC BY-NC (section 6, D2). Until the lawyer answers, **P0 is trained at risk**: a "no
   share-alike" answer voids T-c′, P0 and the whole stage-2 spend (≈ $60–89, reads included).
8. **Open decisions for the owner** (section 6):
   - **D1:** which bar the clean weights must meet;
   - **D2:** the licence and gaze question, early;
   - **D3–D6:** Sem-Lex under NC-SA, PopSign, the stage-2 sentence set, and P1's timing.

---

## 1. What stage 2 trains: every RC0 component, its data licence, and its clean fate

RC0 = candidate v6 (`configs/rc0/candidate_v6.json`; code pins `candidate_v6_code_pins.json`; model card
`docs/MODEL_CARD.md`).

Licence statuses:
- **clean:** How2Sign c02/c04 (CC BY-NC 4.0); ASLLRP / DAI 2 (Neidle's written non-commercial weights permission of
  2026-10-23, confirmed for the clean build on 2026-12-29: `docs/NEXT_PHASE_PLAN.md` "ASLLRP permission confirmed");
  rules and code.
- **not clean:** YouTube-ASL, Sem-Lex, WLASL, ASL Citizen.

Rows come from `reports/release_licence_audit.md` §2 unless another source is named. The clip counts for clean entries
come from `clean_entries` in `plan_calc.json`: ASLLVD and RIT train records of `clean-tok-core-v1`, the same clips as
round10's.

### 1.1 On the inference path (ships)

| # | Component (pin) | Trained or built on | Licence of that data | Clean release needs | When |
|---|---|---|---|---|---|
| 1 | Text normalisation, stop words, inflection fallback (`compositional.py`) | hand-written rules | — | nothing | — |
| 2 | Meaning guard `meaning-trace-v1` | rules | — | nothing | — |
| 3 | Timed vocabulary fixes: *n't* → NOT, digits → number signs, 17 gate-admitted words (gate v1 `cbbde609…`); gate v2's fix-target union (`1c28a9ea…`) in the meaning pack | rules; the 17 were admitted by gate v1 (v3d + v2), and **all 17 are Sem-Lex-only** (`reports/clean_retrain_vocab.json` → `admitted_by_support`) | Sem-Lex (NC-SA, research) for the 17 | The rules stay. NOT (4 train clips), ONE–TEN (5–9 each), HUNDRED (4), THOUSAND (4) and ZERO (5) are clean entries. The 17 drop, and the fix-target union pin changes with r-clean. gate-clean may admit new words later | S2-0; stage 3 |
| 4 | Timing: `timed_frames` (`EMPTY_DENSITY` 1.2824) and T* (cap 1.75, floor 0.365) | constants. `EMPTY_DENSITY` is the official selection's median density on How2Sign c02/c04 train text (`timed_vocabulary.py`) | How2Sign (clean) | Re-derive `EMPTY_DENSITY` under r-clean (CPU, text only). The T* constants stay | S2-0 |
| 5 | Modality mapping (FUTURE, MUST, MAYBE, SHOULD, CANNOT) | rules | — | nothing: all five are clean entries (11, 5, 2, 4 and 5 train clips) | — |
| 6 | Lever L: `IRREGULAR` plus concept map v2.1 (`15e91012…`) | hand-written table; the map is justified against ASL-LEX 2.0 and ASL Signbank ECV glosses (audit §2a) | ASL-LEX 2.0: CC BY-NC (site footer) or BY (download page). Signbank: CC BY-NC-SA | Re-point the targets to clean entries: 493 of 529 L-closed tokens survive (`clean_retrain_plan.md` §3.3). The map is compatible with NC-SA weights; the lawyer checks it (O2f) | S2-0 |
| 7 | Vocabulary r10 (2,378 entries) and their typical seconds. The config's `vocabulary.mix_key` is round10 (`ccfd10b8…`), and `vocabulary.corpora` lists `wlasl-text-r6` and `semlex-text-v1` | ASLLVD, RIT and WLASL train records | 278 entries are WLASL-only, and WLASL shapes 457 entries' seconds | **Rebuild r-clean** (2,100 entries) from the clean mix's ASLLVD and RIT records only, with seconds recomputed (CPU), under a new vocabulary pin | S2-0 |
| 8 | Stage-2 timing model `42389ca4…` | ASLLRP utterances and spans, r10 seconds, **the ASL Citizen gloss map**, **ASL-LEX 2.0** | mixed | **Refit** without the citizen map and ASL-LEX (CPU minutes). The hash changes | S2-0 |
| 9 | Sentence-length model (intercept −0.083, slope 0.3691, 18,289 records) | How2Sign train of round10 (c02 17,945 + c04 344) | clean | nothing | — |
| 10 | **Word generator prior W14b** step 30000 (`0a689471…`) with its byte-level text encoder; `words.guidance` 1.5 and the part temperatures (body and hands 1.1, face 1.0) were tuned on it | `round14b-mixed-v1` (`710a3941…`): YouTube-ASL 151.2 of 202.7 h, Sem-Lex 26,698, WLASL 1,045; warm-started from F12 ← L11c (both hold YouTube) | not clean | **Retrain from scratch: P0** (stage 2's core). The guidance and temperatures are held fixed; that is a disclosed handicap for P0 | **stage 2** |
| 11 | Tokenizer d2 step 5000 (`021ee00a…`; inside W14b as `tokenizer_state`) | `round3c-mixed-v1`: YouTube-ASL 151.2 of 190.3 h | not clean | **Done: T-c′** (`tokens-rvq-clean-s1b-d2c` step 2000, `1e0b9e6b…`; stage 1b GO, verdict `b7d77018…`) | stage 1b |
| 12 | Decoder gains for d2 (`1437b965…`) | d2 round trips of How2Sign train clips | How2Sign, but d2's numbers | **Refit for T-c′** on c02 train (`fit_tokenizer_gains.py`, CPU) | S2-0 |
| 13 | Word caches (`cache-w14b-r10`, `cache-w14b-gains-val1000-n16`) | W14b samples | follow the prior | regenerate | reads |
| 14 | **Best-of-16 selector, recogniser v3d** (`0c6c10e2…`) | ASL Citizen 39,253, Sem-Lex 17,562, WLASL 2,297, ASLLVD 2,447, RIT 3,924 clips; ASL Citizen labels; half its views are d2 copies | 90.3% not clean | **Replace** with rc1-c (the built `--release-clean` recogniser on T-c′ copies), the exemplar selector E, or the prior's own PMI. Chosen in stage 3's gate S | train rc1-c in stage 2 |
| 15 | PMI fallback (`rerank.word_pmi`) | the prior | follows it | follows P0 | stage 2 |
| 16 | Composition: `core_crossfade`, margin 0.1, FL0.1, the 5 Hz finger filter, grammar and locus constants | code and constants chosen on development reads | clean | Nothing to retrain. FL0.1 and the filter were **adopted on W14b's words**, so gate R re-tests them | stage 4 |
| 17 | Avatar (MakeHuman CC0; digest `5ea19db3`). Its face is driven by the generated face and blink channels (`avatar_render/retarget.py` line 561) | — | CC0 | Nothing. Avatar v3 (the owner's package) is not RC0 | — |
| 18 | Data baked into the states T-c′ and P0 learn | Sapiens-1B keypoints (CC BY-NC); MediaPipe Tasks models (licence untraced); **gaze calibrated on MPIIFaceGaze (CC BY-NC-SA)** (audit §2 row 10) | NC, NC-SA and unknown | Fits **CC BY-NC-SA** weights. Under **CC BY-NC**, the gaze channels must go, so T-c′ and P0 are retrained gaze-free (section 2.3). Lawyer items O2d and O2g | lawyer (D2) |

### 1.2 Evaluation-only instruments (never ship, never retrained for release)

**Instruments.** They are never a training loss, a reranker or a best-of-N chooser.
- **Back-translator v1** (`back-translator-kp2d-uwb-ft-v1`): UWB YouTube-ASL keypoints, fine-tuned on How2Sign text.
  Bias: its parent is YouTube-trained, so it probably **favours the d2/W14b arm** (`clean_retrain_plan.md` §1).
- **Recogniser v2:** ASL Citizen plus ASLLVD. Bias: it **shares ASLLVD signers with P0's training data**, so it
  favours the clean arm on words.
- **The parent and mirror readers.**
- **The fingerspelling grader and the render-transfer letter test.** RC0 v6 fingerspells nothing
  (`vocabulary_gate.options.spelling: false`; the model card says "no fingerspelled names"), so no fingerspelling model
  ships.

**Not instruments.** Gate v1, gate v2 and gate-clean are selection steps: their admitted lists ship, the instruments
inside them do not.

**In short, a clean RC0 must:**
- retrain rows 10 and 14;
- refit rows 4, 7, 8 and 12;
- regenerate row 13;
- rebuild row 3's lists and pins.

Row 11 is done, and rows 6 and 18 go to the lawyer. No instrument is retrained.

---

## 2. Fix the tokenizer recipe (and the face margin) first? No

### 2.1 Evidence

- **The prior freezes the tokenizer.**
  - The prior stage loads `--tokenizer-key` and encodes its training clips with it on the fly, in padded batches
    (`runpod/fleet/round5_prior.sh`; `clean_retrain_stage1b.md` §1). RC0's generation only decodes.
  - The stage-B recipe's instability (192 skipped steps, divergence at step 2,557; `clean_retrain_stage1b.md` §5.1)
    touches **no weight of T-c′**. It matters only if a tokenizer is trained again.
- **T-c′ is healthy exactly where the prior uses it.**
  - Padding and batch ratios are ≤ 1.011 on every set, against T-c's 28.4 and 1.55 (§5.2, H). The padding pathology
    poisoned T-c, and on-the-fly padded encoding is exactly what the prior does.
  - The manual channels (body and hands) are at 0.64–0.72 of d2's error on every set. Root translation on D20-free is
    1.18 (G3).
  - T-c′ is a 2,000-step stage-B checkpoint, as stage 1's T-c effectively was; d2 is 5,000. The read judged this very
    checkpoint, so "under-trained" is already priced into its GO.
- **The face margin is a data gap, not instability.**
  - Face and blink on the unseen monocular signer read 1.378 and 1.382, against a 1.4 limit (§5.2, G4′).
  - The diagnosis attributes d2's advantage on monocular webcam faces (1.41–1.59× at batch 1 on d2's YouTube training
    clips) to YouTube's many faces (`clean_retrain_stage1_diagnosis.md` §4). It says a stability fix "does not close
    the YouTube-face gap" (§5.2).
- **The face still matters, so stage 2 reads it.**
  - No instrument reads face or blink (`clean_retrain_stage1.md` §5.3), yet the avatar renders them.
  - Stage 1b (§5.3) and the diagnosis (§4) asked the prior's gate to read the non-manual channels. Stage 2 therefore
    adds **guard N** (section 4.4): the face and blink activity of generated words, C against W, within 1.4× either
    way (the stage-1 channel limit).
  - A tokenizer fix would not move that guard's expected value, because the gap is data.
- **A third tokenizer candidate would face spent judges.**
  - Stage 1b was the second attempt on P, G1 and G2's clips (false-GO risk about 2 × 0.019; §5.3 caveat 3).
  - Plans val, the only clean unseen monocular judge, has been read once. A T-c″ would need a new one, and none is
    held.

### 2.2 Options and cost

| Option | What | Cost | Benefit for stage 2 | Necessary when |
|---|---|---|---|---|
| **A (recommended)** | Use T-c′; register it in `RELEASE_CLEAN_TOKENIZERS` after review | $0 | — | — |
| B: recipe fix (stage 1c) | Half the stage-B learning rate (7.5e-5 against d2's 1.5e-4) and a longer warm-up, with the 1b guards kept; a new rule; a new unseen judge | ≈ $3–8 of pod time plus a day (stage 1b cost $3.0, §6) | none measurable: the gap is data, and the manual channels already beat d2 | a **gaze-free retrain** is forced (D2 answers "no share-alike"); or a later tokenizer retrain on more data (C) |
| C: face data (T+) | PopSign through our MediaPipe Tasks extraction, with the loss masked to face, blink and head (diagnosis §5.4) | ≈ $4–8 of pod time plus CPU extraction of about 525 GB of training tars (`NEXT_PHASE_PLAN.md` line 1681); the owner's O3 | closes the monocular-face gap (the release domain is DailyMoth-like) | guard N fails, raters flag the faces, or the owner wants it before release. Runs on B's recipe |
| D: tier-B data | Sem-Lex (monocular webcam faces) under CC BY-NC-SA | a stage-1 style read, ≈ $5–10 | face and +13.4 points of coverage (`clean_retrain_plan.md` §0.3) | owner O5/O6 |

### 2.3 Hedge

Stage 2's code work writes the stage-1c rule as a **draft** only, declared on a trigger above. The likeliest trigger
is a lawyer's "no share-alike" on MPIIFaceGaze, which would void T-c′ and P0 together. That is why D2 should be asked
now.

---

## 3. The clean prior: data, expected gap to W14b, forecast

### 3.1 Clean text–motion pairs available

**The mix `clean-prior-core-v1`** (new builder, section 5.1).
- **Source:** round10's own records (`ccfd10b8…`), the trimmed word clips and cleaned sentences F12 and W14b trained
  on, restricted to clean corpora and to the train partitions.
- **Validation:** none if the trainer accepts an empty val partition (F12 and W14b ran with `--patience 0`, so val
  loss selected nothing); the builder code adds that option. Fallback, disclosed: How2Sign c04 (344 clips) for loss
  monitoring only. c04 is project-wide gate-only and already T-c′'s selection set (stage 1 audit finding 8), so any
  later gate that reads c04 on a P0-based model carries this. The last checkpoint is the candidate either way.
- **Excluded:** ASLLVD val, RIT val and plans val. They are rc1-c's gate halves and the spent unseen-signer judge.
  c01, c03, c05, c00 and test are never read.

| Corpus | Train records | Hours | Signers | Pairs |
|---|---:|---:|---|---|
| How2Sign two-view, c02 | 17,945 | ≈ 33.4 (stage-1 records) | 2 (signers 5, 8) | sentence ↔ English caption |
| ASLLVD citation (ASLLRP) | 5,155 | 2.5 | 4 | sign ↔ entry text (Sign Bank label) |
| RIT citation (ASLLRP) | 5,295 | 2.7 | 10 | sign ↔ entry text |
| ASLLRP plans (continuous utterances, RIT sentences) | 1,652 | 1.9 | about 4 | utterance ↔ English |
| **Total** | **30,047** | **≈ 40.5** | **2 How2Sign + 16 distinct ASLLRP** | |

**The 2,100 clean entries:**
- clips per entry: median 5 (10th–90th percentile 2–9); 131 entries have 1 clip and 500 have at most 2;
- performers per entry: median 4, and 140 entries have 1. Hashes are salted per corpus, so these are upper bounds.

**Also clean, later:**
- **P1:** alternate labels (rung 1) and ASLLRP continuous segments (rung 2), about +3 points of coverage.
- **PopSign and asl-signs:** O3 and gate A0.
- **3D-LEX:** reference only.
- **DailyMoth train-filtered:** no states yet.

**What is lost against W14b's mix:**
- YouTube-ASL's 99,918 sentence clips (151.2 h; 48% of W14b's training draws under its weights);
- Sem-Lex's 26,698 word clips;
- WLASL's 1,045;
- How2Sign c04's 344.

Every clean word clip W14b used is kept. Words become **61.5%** of training draws, against 22.3% for F12
(`plan_calc.json` → `exposure`).

### 3.2 The recipe and the exposure decision

**P0 copies the chain's architecture, conditioning and optimiser arguments** from each `run.json`:
- architecture: d_model 384, feed-forward 1536, 6 temporal layers, depth 2, 4 text layers, byte-level text encoder;
- conditioning and loss: locus conditioning, history dropout 0.5, history stages 1, part-valid loss, prior stages 4;
- training: batch 64, 24 fps, conform to How2Sign.

The legs:
1. **L11c leg:** from scratch, learning rate 3e-4, warm-up 1,000, ASLLVD and RIT at weight 60, a **60,000-step
   cosine schedule stopped at step 20,000**. L11c ran with `--steps 60000` and F12 started from its step 20,000
   (`run.json`s), so a plain `--steps 20000` would decay the rate to zero and is *not* the recipe.
2. **F12 leg:** from the L11c leg's step 20,000, ASLLVD and RIT at weight 3, a fresh cosine schedule of `--steps` S.
   - Recipe-matched: S = 60,000.
   - Epoch-matched: S = 21,000, the cosine over 21,000.

**W14b's third leg is dropped.** It existed to add Sem-Lex (plan, "Round 14b declared"). On clean data it adds only
passes over the same clips.

**Exposure** (expected views of each ASLLVD clip; the sampler draws in proportion to corpus weight,
`train_motion_tokens.py` lines 542–545):

| Chain | Views | Against W14b's chain |
|---|---:|---:|
| W14b chain (L11c 20k → F12 60k → W14b 30k) | **197** | 1.00 |
| Clean, recipe-matched (L11c 20k → F12 60k) | 345 | 1.75 |
| Clean, with a third leg | 458 | 2.32 |
| **Clean, epoch-matched (L11c 20k → F12 21k)** | **198** | 1.00 |

**Decision, fixed before training.**
- **Default:** the **epoch-matched** schedule. It keeps each word clip's exposure at W14b's, with few signers per
  entry.
- **Recipe-matched instead** only if PT2 shows that copying does not grow with exposure: the fitted slope's upper 95%
  bound is at most +0.02 copy share per 100 views, with a stable fit.
- PT2 only brackets 95–197 views, on checkpoints that differ in data and learning rate. It cannot justify
  extrapolating beyond that range, which is why the default is epoch-matched.
- **One candidate:** the last checkpoint of the declared schedule. Nothing is selected on judges.

### 3.3 Expected gap to W14b, from past ablations

| Source of difference | Measured analogue | Value | Reference |
|---|---|---|---|
| Tokenizer T-c′ against d2 (real round trips, D20-free) | stage 1b P and G1 | margin −0.0026 [−0.0144, +0.0087], but **−0.013 on c03**, the 107 clips v1 never trained on; BLEU −0.235 [−0.837, +0.327] | `clean_retrain_stage1b.md` §5.2; stage 1 audit finding 1 |
| Prior-to-prior, one sample | R16 against W14b words, D20, one draw | margin +0.015 [−0.011, +0.037] | plan, "Round 20 A5 sentence read" |
| Prior-to-prior, best of 16 | R16 against W14b at best of 16 | margin **−0.022 [−0.044, −0.001]** (an interaction of about −0.037 with selection) | plan, "R16 at best of 16" |
| One data lever | W14b (Sem-Lex added, 30k more steps) against F12, 1,000 sentences | BLEU +0.19 [−0.07, +0.48] | plan, "Round 15 amendment 5 result" |
| YouTube-ASL removed | **never ablated** | — | audit §3 |
| Word level | real-word oracle against generated words, D20 | oracle 2.219 / +0.032; a0 1.943 / +0.017; best of 16 2.328 / +0.065 | plan, "Round 20 A1", "a0 under r10", "A4 complete" |
| Selector | v3d best of 16 against one sample | +0.048 [+0.026, +0.072] nats; +0.385 [+0.014, +0.791] BLEU | plan, "A4 complete" |
| Vocabulary | coverage −6.3 to −6.9 points (natural) | lever L: +8.5 points gave +0.0478 (own likelihood +0.0306); the r14b oracle gained nothing from doubled coverage | `clean_retrain_plan.md` §0; `MODEL_CARD.md`; plan "A1" |

**Reading.** Composition generates word by word, and every clean entry's clips are kept. That argues for a small
prior gap.

Against it:
- YouTube also shaped the shared encoder and the text encoder;
- T-c′'s hand codes may be harder to model: stage-1 T-c's hand perplexity was 264 / 310 against d2's 74 / 120
  (`clean_retrain_stage1.md` §5.2), and T-c′'s is unreported;
- R16 shows that priors which tie at one sample can separate by 0.02 under best-of-16.

PT1 tests the codes.

### 3.4 Quantitative forecast, with uncertainty

**Method.** A Monte Carlo sum (200,000 draws) of triangular component deltas, assumed independent and additive
(`reports/clean_retrain_stage2_plan_calc.json` → `forecast`). The spreads are judgement bounded by the cited reads,
not fitted. The R16 case shows additivity can fail, and the interaction row prices that in.

| Component (Δ v1 margin over blank, nats) | low / mode / high | Basis |
|---|---|---|
| Tokenizer T-c′ | −0.030 / −0.013 / +0.009 | stage 1b: c03 (unseen by v1) as the mode, the overall interval as the upper end |
| Prior data loss | −0.040 / −0.010 / +0.010 | the analogues. Low end = a0's whole margin over blank (+0.017) plus the A5-R16 read's half-width (0.024) |
| Selector v3d replaced (build only) | −0.048 / −0.024 / 0 | v3d's gain; a clean selector keeps 0–100% of it |
| Prior × selector interaction (build only) | −0.037 / −0.010 / +0.010 | R16: +0.015 at one sample, −0.022 at best of 16 |
| Vocabulary, no recovery (build only) | −0.039 / −0.020 / 0 | 0.0036–0.0056 nats per point × 6.9 points; 0 from the oracle |
| Vocabulary with rungs 0–3 (build only) | −0.020 / −0.005 / +0.005 | +4.7 points back (`clean_retrain_plan.md` §3.2) |

| Scenario | Median | 80% range | P(true Δ > −0.024) |
|---|---:|---|---:|
| **Stage-2 read: the generator only** (T-c′ + P0 against d2 + W14b, same vocabulary and one-sample choice) | **−0.025** | −0.042 to −0.008 | 0.49 |
| Clean build against RC0 v6, no vocabulary recovery | −0.081 | −0.107 to −0.054 | 0.002 |
| Clean build against RC0 v6, rungs 0–3 | **−0.067** | −0.093 to −0.042 | 0.01 |

**P(the stage-2 parity primary passes)** (`forecast.p_stage2_primary_passes_under_forecast`) is **0.13–0.20** at
1,600 captions × 16 draws, and 0.10–0.14 at 800 × 16. Both the t interval over draws and a two-way bound (draw plus
caption variance) must clear −0.024, under the optimistic and conservative variance models of section 4.4.

**That is a primary probability, not P(GO).** GO-PARITY also needs every guard. G1's BLEU bound (−0.50) is at risk
from the tokenizer's −0.235.

**What this means for the rule.** A parity-only rule would very likely STOP a generator that may be entirely usable.
Hence the two tiers in section 4.4:
- **GO-ADEQUATE:** the clean generator's own margin over blank has its lower bound above 0. W's one-sample margin on
  this form is not known; a0 on D20 read +0.017 [−0.014, +0.047], and RC0 v6's levers add +0.054 in paired reads on
  other sets. P(adequate) is judged at roughly 0.4–0.6 and must be simulated in PT6 before declaring.
- **GO-PARITY:** reported and claimed only if it passes.

**Forecast of RC0's key metrics on a clean build** (full clean build with a clean selector and rungs 0–3):

| Metric | RC0 v6 | Clean build (forecast) | Notes |
|---|---|---|---|
| v1 margin over blank, predicted timing | no direct read. The official form read +0.047 on FLORES dev (stacked read, `MODEL_CARD.md` §5); the five adopted levers add +0.054 in paired reads on OpenASL and DailyMoth. Their unweighted sum, about +0.10, has no interval and crosses sets | about 0.067 below RC0 v6 (80%: 0.042–0.093 below) | **Whether it stays above blank cannot be forecast from that sum.** The release read decides |
| v1 BLEU, predicted timing (D20: official 2.03, real one-camera 2.85, blank ≈ 1.7) | 2.03 (the official form; RC0's own form unread on D20) | ≈ 1.5–1.9, with a floor near blank | the tokenizer's −0.235 and v3d's +0.385 dominate; the draw SD is 0.175. Not a release-bar measure |
| v2 word spotting (D20: a0 0.328, best of 16 0.393) | 0.393 (official) | −0.02 to −0.065 | v2 favours the clean prior (shared ASLLVD signers) |
| Raw pooled wrist speed, DM70 test (span top 1.546) | 1.420 (left 1.400, right 1.440) | ≈ 1.42–1.50; P(inside) judged ≈ 0.8 | stage-1 T-c moved round-trip wrists by +3.9% (0.856 against 0.824, §5.2). PT3 measures T-c′ with refitted gains. On OpenASL, RC0 is already projected above the span (1.557) |
| Content-word coverage, natural set | 61.6% | 54.7%; **59.4%** with rungs 0–3; ceiling 62.3% | `clean_retrain_plan.md` §0, §3.2 |
| Negation (*n't* → NOT), modality, numbers | as RC0 | unchanged: all are clean entries | L loses 36 of 529 mapped tokens |
| Face and blink (no instrument) | d2 | T-c′ at 1.38× d2's error on an unseen monocular signer | guard N reads the generated activity |
| Comprehension (the release bar) | unmeasured | no forecast possible | raters only |

---

## 4. Compute plan, pod layout, checkpoints, stop/go rule sketch

### 4.1 Stages and cost (L40S secure at $1.09/h)

| Step | Work | L40S h | $ |
|---|---|---:|---:|
| S2-0 | Mac: code (5.1), PT1–PT7, rule, power, review | 0 | 0 |
| S2-1 | Smoke on the declaring bundle: 300 prior steps, the word read, a 16-caption read, the canary | 1.0–1.5 | 1.1–1.6 |
| S2-2 | **L11c leg**, 20k steps (L11c: 7,570 s for 20k), with the C1 and C2 exposure reads on the pod | 2.1–2.6 | 2.3–2.8 |
| S2-3 | **F12 leg**: 21k steps (default) or 60k (F12: 33,031 s for 60k). In parallel, rc1-c: T-c′ copies on a CPU pod, then 3–5 h of training | 3.2–9.2 + 3–5 | 7–16 + CPU ≈ 2 |
| S2-4 | **Word read W**: about 600 labelled clean entries × 16 samples × 2 arms ÷ 2,892 per hour, plus v2 reads; copy check and face activity on CPU | 7–8 | 8–9 |
| S2-5 | **Sentence read S**: 1,600 captions × 16 draws × 2 arms. Cache: 1,100–1,400 entries × 1 sample × 32 arm-draws ÷ 2,892 ≈ 12–15.5 h. Reads: 51,200 caption-forms × 1.8–2.6 s ≈ 25.6–37 h. Canary about 1–2 h | 39–55 | 42–60 |
| **Stage 2** | | **≈ 55–81** | **≈ $60–89**, plus ≈ $2 CPU; with 24 draws (expected after PT6): S = 57–80 h, total ≈ 74–106 h, ≈ $80–116; **bound $130** (one infrastructure rerun of a leg and one read shard) |

Rates come from `release_licence_audit.md` §3 and `reports/wrist_freeze_rule.md` §8. The entry count for S is PT5's
to measure.

**After a GO** (costs as `clean_retrain_plan.md` §6):
- optional P1 (≈ $18 plus a read arm);
- gate S (≈ $50–70; it reuses S2-4's 16-sample caches for its report-only pre-look);
- gate-clean (≈ $10);
- gate R on a fresh set (≈ $200);
- gate M (≈ $3).

### 4.2 Pod layout under the $6/h cap

- **S2-2 and S2-3:** one L40S runs the chain, about 5.5–12 h. A second L40S trains rc1-c once C2 passes, with a CPU
  pod for the copies. Peak ≈ **$2.2/h plus the CPU pod**.
- **S2-4 and S2-5:** four L40S, **$4.36/h**, about 12–16 h of wall time.
- **Before each launch:** check `currentSpendPerHr`. With another track running, drop to three pods: longer, not
  costlier.
- **After each job:** delete the pod once its log is verified in R2. Never leave one idle.
- **Wall clock:** about 5–6 days from the go (Mac 1.5–2 days, rule and review 0.5 day, pods about 2 days), roughly
  01-02 to 01-08.

### 4.3 Stop/go checkpoints (each in the declared rule)

| # | When | Check | Stop means | Spent |
|---|---|---|---|---|
| C0 | before any pod | PT1: T-c′'s leave-one-out entry accuracy ≥ d2's − 0.05. PT7: leak checks pass. PT6: P(at least GO-ADEQUATE \| C = W), i.e. P(A, G1, G2, G3 own, G4, W1, W2 and N all pass \| C = W), ≥ 0.8 at the declared size. Rule declared after review. Smoke passes end to end on the declaring bundle | no pod. PT1 failing opens option B or C with evidence; PT6 failing raises the caption count or stops | $0 |
| C1 | L11c leg, step 10k | On a **fixed, hash-pinned list**, the clean subset of round 11's 60 frequent words (`exposure_diagnostic.py --word-list`, recogniser v2), using L11c's stored per-word hits on that same subset: free-run hit rate ≥ 0.20 (round 11's "learnable" gate) **and** ≥ 0.8 × L11c's at step 10k | stop the chain | ≈ $1.5–3 |
| C2 | L11c leg, step 20k | Free run on the same list ≥ 0.8 × L11c's step-20k value. Health: no non-finite loss, and no run of ≥ 50 consecutive steps with gradient norm > 8 × the running median | stop before the F12 leg | ≈ $3–4.5 |
| C3 | after the F12 leg | the stage-2 read (4.4) | see outcomes | ≈ $60–89 |

**Caveats on C1 and C2.** They read training words, so memorisation passes them. The clean leg is also tilted toward
passing: 97% of its draws are words, against 85%, and it sees each word clip 1.25× as often per step. They catch
"cannot learn" and nothing more.

### 4.4 Stage-2 stop/go rule sketch (limits fixed before any P0 checkpoint exists)

**Question.** With vocabulary, word choice, timing and composition held fixed, does RC0's generator's replacement by
the clean one (T-c′ + P0):
- **(adequate)** still carry meaning above blank, without copying and with the wrist and face held?
- **(parity)** lose no more than 0.024 nats against d2 + W14b?

**Arms.**

| Arm | Generator | Gains |
|---|---|---|
| **C** | P0's last checkpoint + T-c′ | refitted |
| **W** | W14b step 30000 + d2, as pinned | d2's |

Both arms share the rest:
- **vocabulary:** r-clean, with RC0 v6's R+P+L form restricted to it (L re-pointed, gate v1's 17 words removed);
- **word choice:** **one sample per entry per draw**. v3d is not clean and would favour W, and selection is stage 3's
  question;
- **timing and composition:** T* with the refitted stage-2 model in both arms, the finger filter, FL0.1, and the
  meaning guard on;
- **generation settings:** `words.guidance` 1.5 and the part temperatures, as tuned on W14b (a disclosed handicap for
  C).

**Sets.**
- **S:** **1,600** fresh OpenASL captions, at most 2 per video.
  - Chosen by a hash-pinned rule from about 14,500 unread eligible captions (`fresh_eval_set_plan.md` §0), excluding
    any caption whose text appears in the clean mix.
  - Text only: no real signing is read (as `reports/lexical_miss_rule.md` says).
  - The size is fixed before PT5 looks at coverage.
  - DM70 dev and test are spent, and FLEURS devtest stays for gate R.
- **W:** the r-clean entries with a v2 label.
- **Copy references:** each entry's own train clips.

**Draws.** S uses word draws 301–316 and W uses 317–332. No rule, runpod script or plan section uses either range
(the review's grep). At declaration, list R2's `round20/*` cache prefixes to confirm. Pass explicit draw seeds:
`round20_word_cache.py`'s default `entry_seed` would reproduce RC0's stored W14b samples.

**Primary P (parity).** The paired C − W v1 likelihood margin over blank at predicted timing, as a **video-clustered**
two-way bootstrap (draws × videos, 10,000 resamples, seed 0) and a t interval over the 16 draw means. Both lower
bounds must be above **−0.024 nats**: the clean plan's margin, half of v3d's best-of-16 gain.

**Condition A (adequate).** C's own margin over blank. Both its two-way and t lower bounds must be **above 0**. This
closes the reviewer's hole: C near blank can no longer pass.

**Guards (paired C − W):**

| Guard | Measure | Passes if |
|---|---|---|
| G1 | BLEU, two-way lower bound | ≥ −0.50 |
| G2 | v2 spotting, lower bound | > −0.02 |
| G3 | sentence-specific margin (own minus deranged, `lexical_miss_rule.md` line 161) | **own:** C's own sentence-specific margin has a lower bound > 0 (both tiers). **Paired:** C − W lower bound > −0.024 for GO-PARITY only; report-only under GO-ADEQUATE, because the paired version tracks P and would collapse the lower tier into parity (review 2) |
| G4 | the project-wide side-dependent wrist guard: δ = 2.5% of the width of **W5's pinned How2Sign real-signer span** (`w5_variant_verdict.SPAN`; `lexical_miss_confirm_rule.md` lines 156 and 256) | passes |

**Word and face conditions** (S2-4 samples; a bootstrap over entries, 10,000 resamples):
- **W1, recognisability.** The per-entry mean of v2's top-5 over 16 samples, paired C − W. Lower bound > −0.05.
  Report-only: C's median against 0.9 × W's (W14b official 0.961); and, on the same 16 samples with no new
  generation, the sample each arm's own PMI (`rerank.word_pmi`) and the exemplar selector E would choose, with W1
  recomputed on those choices (a pre-look at gate S and at the prior × selector interaction).
- **W2, copying.** Defined on **pre-gain decoded states**, hands and arms, DTW, per corpus (ASLLVD and RIT apart):
  - **Threshold:** for each arm, the 5th percentile, pooled per corpus, of each train clip's distance from its own
    round trip through *that arm's tokenizer* to the nearest *other* train clip of the same entry. This calibrates out
    the tokenizers' different reconstruction error and d2's gains.
  - **Copy:** a sample nearer than its arm's threshold to any own-entry train clip.
  - **Condition:** the upper 95% bound of (C's copy share − W's) ≤ **+0.05**.
  - **One-clip entries** (131) have no leave-one-out distance. They are scored against the pooled threshold and also
    reported apart. An entry with clips in both corpora is compared clip by clip, each against its own corpus's
    threshold.
  - **Disclosed bias:** the references are ASLLVD and RIT clips only, so W copying its WLASL or Sem-Lex clips is not
    detected; this leans against C.
  - **The same definition serves the clean plan's P(b) and gate M**, so it is fixed once.
- **N, non-manual.** The pooled ratio, C over W, of face-channel velocity RMS and of blink events per second (an
  event = an upward crossing of 0.5 by the blink channel). Each 95% interval must lie inside a limit **calibrated
  before declaring** (PT8): the ratios between sibling generators and tokenizers already stored (R16 against W14b
  samples; T-c′ against d2 round trips of the same clips), with 1.4 (the stage-1 channel limit) as the upper cap on that
  limit, and N's power simulated at 600 entries × 16 samples. Report-only: both against the real ASLLVD and RIT clips of
  the same entries' train performers.

**Void if** (each can be computed):
- each pod's canary fails: it must reproduce one stored W14b read, an `a0-w14b-r10` D20 clip, exactly;
- any pin fails: P0's `run.json` release block, the manifest SHA, T-c′'s SHA, the gains SHA, the stage-2 model SHA,
  or the code digest;
- for a caption, the arms' blank frames or predicted frame counts differ;
- fewer than the declared draws finish.

**Outcomes** (pre-declared; none is decided after seeing data):
- **GO-PARITY:** P, A, G1, G2, G3 (own and paired), G4, W1, W2 and N all pass.
- **GO-ADEQUATE:** A, G1, G2, G3 (own), G4, W1, W2 and N pass, but P (or G3's paired bound) fails. G1 and G2 stay as
  loose non-inferiority guards in this tier: their margins (−0.50 BLEU, −0.02 spotting) are wide next to P's. The gap
  C − W is reported with both intervals, and so is **W's own margin over blank**, so that a STOP caused by the form or
  the set can be told apart from one caused by P0. GO-ADEQUATE opens stage 3 **only under D1(b)**, frozen in the rule
  at declaration: an owner answer that arrives after the declaration applies only to later stages.
- **STOP:** A or any guard fails. P0 is not retrained, reselected or re-read to pass.
- **No "direction only" tier.**

**Power** (`plan_calc.json` → `power`; t and two-way bounds both required; video clustering is left to PT6).

*Variance models.* No multi-draw prior-against-prior read exists, so two models bracket the variance:
- **optimistic:** draw SD 0.0245 at 500 sentences (A5), scaling with 1/√N, and a caption SD of 0.19;
- **conservative:** the draw SD does not shrink with N, and the caption SD is 0.27, the one-draw R16-against-W14b
  read's per-sentence SD.

| True Δ | 800 × 16, optimistic / conservative | **1,600 × 16** | 2,400 × 16 |
|---:|---|---|---|
| 0 | 0.82 / 0.56 | **0.98 / 0.75** | 1.00 / 0.83 |
| −0.010 | 0.39 / 0.24 | **0.67 / 0.34** | 0.83 / 0.41 |
| −0.015 | 0.20 / 0.13 | 0.34 / 0.17 | 0.47 / 0.20 |
| −0.024 (the margin: false GO) | 0.025 / 0.026 | **0.027 / 0.026** | 0.028 / 0.030 |

- **1,600 × 16 is chosen** for cost against power: 2,400 adds about $20 of reads for +0.07–0.16 power at −0.010.
- **PT6** estimates the actual variance components from stored per-sentence, per-draw rows: W5's 24 draws on D20 for
  the draw part, and the R16/W14b one-draw rows for the caption part. It then re-simulates with video clustering.
- **If P(pass | 0) < 0.8** under PT6's measured components, the rule raises **K or N** before declaring. The draw
  component is likely to dominate, so more draws help more than more captions (1,600 × 24 beats 2,400 × 16; review 2).
  The conservative model already reads 0.75 at 1,600 × 16, so a raise to 24 draws (about +$25 of reads) is the
  expected outcome unless PT6 measures a smaller draw component.
- **The optimistic model overstates power.** Scaling all of A5's draw SD by 1/√N is inconsistent with the R16 caption
  figure; with a consistent split, power at 1,600 × 16 is 0.88–0.98 at Δ = 0 and 0.46–0.65 at −0.010 (review 2).
- **W1 power:** 600 entries × 16 samples, binomial SE ≈ 0.01.
- **W2 power:** set from PT2's baseline copy share.
- **Multiplicity:** one candidate, one read, and tiers fixed in advance. False parity at the margin ≈ 0.03.

---

## 5. Risks, and cheaper pre-tests before spending

### 5.1 Code to write (Mac; each off by default, tested with mutants, independently reviewed)

1. **`scripts/build_clean_prior_mix.py`**, giving `clean-prior-core-v1`.
   - Round10's records of the clean corpora, train only, plus How2Sign c04 as val.
   - Stage 1's six leak checks: content hashes against every non-clean manifest, and no evaluation state.
   - A `license` field that names every corpus.
2. **`train_motion_tokens.py --release-clean` for the prior stage.**
   - Accept `--stage prior` (today it refuses: line 157).
   - Require `--tokenizer-key` to be a release-clean run, checked through T-c′'s `run.json` release block.
   - Refuse a non-clean `--init-key`.
   - Keep today's partition rule unchanged: How2Sign c02 train / c04 val, the other corpora train only.
3. **A `--schedule-steps` option.** The cosine length, separate from the stop step, so the L11c leg can run a 60k
   schedule and stop at 20k.
4. **A new pod script, `runpod/fleet/clean_prior_s2.sh`.** `round5_prior.sh` cannot be reused:
   - it hard-codes `TMSHA=004bf659…` (round3c), which T-c′'s manifest (`22a79baa…`) fails at
     `train_motion_tokens.py` line 407;
   - its WLASL weight (passed through `EXTRA_WEIGHTS`) exits on the clean mix (`train_motion_tokens.py` lines 106–109); and
     the cosine length is `lr_at(..., total=args.steps)` (line 664), hence item 3.
5. **T-c′ in `RELEASE_CLEAN_TOKENIZERS`** (`recognizer_corpora.py` line 63), after review.
6. **CPU refits**, each behind a new config name; the RC0 pins and the avatar digest stay byte-identical:
   - the gains;
   - r-clean from the clean manifest;
   - the stage-2 model without the citizen map and ASL-LEX;
   - `EMPTY_DENSITY`;
   - L re-pointed;
   - the gate-v2 union pin recomputed.
7. **The stage-2 read:** `scripts/clean_prior_s2_read.py` with `decide` and mutants. It reuses `round20_word_cache.py`
   (explicit draw seeds), the L-confirm and wrist-freeze read code (video-clustered two-way bootstrap, t interval, the
   wrist guard), and a copy and face module with tests.

### 5.2 Pre-tests (Mac CPU, 1 BLAS thread, ≤ 6 processes, niced; no instrument reads an evaluation set)

| # | Pre-test | Decides | Time |
|---|---|---|---|
| **PT1** | Encode the ASLLVD and RIT train clips of the 2,100 clean entries with T-c′ and d2. Measure per-part code perplexity, bigram conditional entropy, and **leave-one-out nearest-neighbour entry accuracy** on stage-1 codes (edit distance) | C0. Below d2's − 0.05, the prior component of the forecast moves down, and option B or C is weighed before any pod | ≈ 3–5 h |
| **PT2** | Generate 16 samples on CPU (30–40 s per entry; `MODEL_CARD.md` §7) for 100 clean training entries (hash-pinned random choice) from L11c 20k, F12 60k and W14b 30k (about 95, 170 and 197 views). Measure the W2 copy share at each, and on the stored W14b caches | the schedule (3.2); W2's baseline and power. Weak evidence by design | ≈ 4–6 h (4 processes) |
| PT3 | Refit the gains for T-c′. Measure round-trip wrist speed with gains against d2's, on c02 train | G4 risk (flag above +5%) | ≈ 1 h |
| PT4 | Refit the stage-2 model and compare its tables with `42389ca4`. Re-derive `EMPTY_DENSITY` | pins | < 1 h |
| PT5 | Build r-clean and re-point L. Measure coverage and meaning-guard counts on S's captions (text only, after the size is fixed) | the S entry count and cost; the vocabulary component | < 1 h |
| **PT6** | Variance components from W5's 24-draw rows and the R16/W14b one-draw rows (D20, a development set). A video-clustered re-simulation of P and A. W's one-sample margin estimated from stored a0 rows. **Weak evidence for A:** those rows are D20 How2Sign text, r10 and the old timing, not the read's OpenASL R+P+L / r-clean / T* form; a stored OpenASL one-sample W14b read is used instead if one exists | N and K; P(at least GO-ADEQUATE \| C = W), i.e. P(A, G1, G2, G3 own, G4, W1, W2 and N all pass \| C = W), ≥ 0.8 (C0) | ≈ 2 h |
| PT7 | Leak checks and a dry run of `clean-prior-core-v1`; tests of the `--release-clean` refusals | C0 | ≈ 2 h |
| PT8 | Guard N's calibration: face velocity RMS and blink-event ratios between stored R16 and W14b samples of the same entries, and between T-c′ and d2 round trips of the same clips; N's power at 600 × 16 | N's limit (capped at 1.4) and power (C0) | ≈ 1–2 h |

No local test can measure YouTube's effect on generated words. The $3 L11c leg (C1, C2) is the cheapest measurement of
it.

### 5.3 What would make stage 2 fail

1. **YouTube mattered for words** (the largest uncertainty). The low end of −0.040 fails P, and possibly A.
2. **Memorisation.** Only 16 ASLLRP performers, and 131 entries with a single clip. W2 and later gate M catch it; the
   epoch-matched default limits it.
3. **T-c′'s codes are harder to model.** PT1.
4. **The wrist.** The gains refit and faster clean words against G4. DM70 has headroom (1.420 against 1.546); OpenASL
   has none. PT3.
5. **The face.** T-c′ at 1.38× on monocular faces can fail N. Option C is then the remedy.
6. **Instrument bias.**
   - v1's YouTube-trained parent can fail P against a truly equal clean arm. That is disclosed, and it is not a reason
     to relax the margin.
   - v2 leans toward C on W1 and G2, so a pass there is weak evidence.
7. **Code and infrastructure defects.** Stage 1b's first declaration died on a shell-quoting defect that was not
   smoked. Always smoke on the declaring bundle.
8. **Licence.** A lawyer's "no share-alike" voids T-c′ and P0 (D2).
9. **Shared spend cap.** Reads take longer, at the same cost.
10. **Success can still disappoint.** Even GO-PARITY leaves the full clean build forecast about 0.067 below RC0 v6,
    because of the selector and the vocabulary. D1 decides what the clean weights must meet.

### 5.4 Evidence before training (owner rule, 2026-10-30)

**The rule** asks for research plus a local simulation or mathematics showing a higher chance than the previous
round. Stage 2 differs from a quality lever. Without a clean prior, a clean-weights release has probability zero; with
it, the forecast gives about 0.4–0.6 for GO-ADEQUATE (judgement) and 0.13–0.20 for parity.

**Both are below stage 1b's simulated P(GO) of 0.73–0.87.** Read literally, against stage 1b, the rule could never be
met by any clean prior, since no pre-test can raise a data-limited forecast to 0.73. **The reading this plan uses,
stated and flagged to the owner:** for a licence-required component, the previous round is the alternative of not
training, under which P(a clean-weights release) = 0. Against that, any stage with a pre-tested, positive chance of
GO-ADEQUATE is a higher chance, and the rule's purpose (no training without evidence it can work) is served by the
conditions below. This reading is mine, not the owner's; the owner is notified of it with the pre-test results and can
overrule it.

Conditions (each a hard stop; none is waived by notification):
1. PT1, PT6, PT7 and PT8 pass their stated criteria on the Mac at $0 (PT1: entry accuracy ≥ d2's − 0.05; PT6:
   P(at least GO-ADEQUATE | C = W) ≥ 0.8 at the declared size; PT7: every leak check; PT8: N's limit calibrated).
   PT2 has no pass criterion: it sets the schedule (3.2) and W2's baseline.
2. The owner is notified of the method, the reading above and the pre-test numbers.
3. Only then the $3 L11c leg, itself the first measurement of YouTube's effect, with its own stops (C1, C2).
4. The F12 leg and the reads follow only after C2.

If any condition in 1 fails, no pod runs, and the plan returns to options B–D with those numbers.

---

## 6. Decisions for the owner

By default I decide and document; each row gives my default.

| # | Decision | Default if unanswered | Why it matters |
|---|---|---|---|
| **D1** | The bar for clean weights: (a) parity with RC0 v6 at −0.024 (forecast P ≈ 0.01); (b) adequacy: above blank with a lower bound > 0, no copying, wrist and face held, the gap to RC0 reported, and the raters' read on the clean build; (c) release the clean weights as a separate, labelled lower-quality research artefact beside RC0's code | **(b)**, written into the stage-2 and gate R rules at declaration. Nothing is released before the lawyer | whether GO-ADEQUATE opens stage 3's $250–350 |
| **D2** | Ask the lawyer now whether MPIIFaceGaze's share-alike binds the weights, and confirm the licence target. The coordinator's brief says CC BY-NC-SA is intended; `clean_retrain_plan.md` (line 348) and the audit default to CC BY-NC, and §4.1 drops gaze unless O2 clears it | **Train P0 at risk** on gaze-included T-c′; up to ≈ $20 of training (P0's legs and rc1-c) is lost if the answer is "no share-alike" | a "no" voids T-c′ and P0 and forces a gaze-free retrain on an unstable recipe (option B first) |
| D3 | Sem-Lex under NC-SA (+13.4 points of coverage, monocular faces) once provenance is confirmed (O6) | not used | the largest single recovery |
| D4 | PopSign bulk download and extraction (O3) | not now | the only clean fix for the face gap |
| D5 | Stage 2's set: 1,600 fresh OpenASL captions (recommended), keeping FLEURS devtest and any DM70 remainder for gate R | OpenASL | freshness of the release read |
| D6 | P1 (alternates plus continuous segments) in parallel, or only after GO | after GO | about +$18 and a read arm; about +3 points of coverage |

---

## 7. Sources

- **Stage reports:** `reports/clean_retrain_stage1.md`, `…_stage1_rule.md`, `…_stage1_diagnosis.md`,
  `…_stage1b.md`, `…_stage1b_rule.md`.
  - Commits: stage 1 declared at 0bac86d; stage 1b re-declared at 1cb9d0b and merged at 8e7f626; ledger at 6ea70f0.
  - Verdicts: stage 1 `968eaec8…`; stage 1b `b7d77018…`.
- **Plans and audits:** `reports/research/clean_retrain_plan.md`, `reports/release_licence_audit.md`,
  `reports/clean_retrain_vocab.json`, `reports/research/fresh_eval_set_plan.md`, `reports/wrist_freeze_rule.md`,
  `reports/lexical_miss_rule.md`, `reports/lexical_miss_confirm_rule.md`.
- **`docs/NEXT_PHASE_PLAN.md` sections:** "Road to May 2027", "Release licence audit", "ASLLRP permission confirmed",
  "Round 11 reads", "Round 14b declared", "Round 15 amendment 5 result", "Round 20 A1 / a0 / A4 / A5", and "R16 at best
  of 16".
- **Model card and config:** `docs/MODEL_CARD.md`; `configs/rc0/candidate_v6.json`.
- **R2 training records** (SHA-256 prefixes of the copies read on 01-01):
  - `training-runs/tokens-rvq-d0b-prior-r14b-w14b/run.json` (`c0e0fa46…`) and its `stage-prior.log` (`db2c01f0…`; val
    loss flat at 4.852–4.856 over 30k steps);
  - `…-r12-f12/run.json` (`3ed79d8d…`) and its log (`63ffce5e…`; 33,031 s for 60k);
  - `…-r11-l11c/run.json` (`d7a1f1b2…`; `--steps 60000`, used at step 20000);
  - `tokens-rvq-d0b-r3d-d2/run.json` (`6bceb2c2…`; init s8 step 34000, learning rate 1.5e-4, How2Sign weight 2);
  - `tokens-rvq-clean-s1-s8c/run.json` (`607444f3…`);
  - `tokens-rvq-clean-s1b-d2c/run.json` (`3b1fdef2…`).
- **Pod scripts:** `runpod/fleet/round5_prior.sh` (every prior; W14b with `PLR=1e-4 PWARMUP=200
  PSTEPS_FULL=30000`), `runpod/fleet/round3d_tokenizer_d2.sh`, `runpod/fleet/clean_tok_s1b.sh`.
- **Computed here:** `scripts/clean_retrain_s2_plan_calc.py` → `reports/clean_retrain_stage2_plan_calc.json`.
- **Record counts:** the audit's per-corpus counts sum 594 above the `run.json` totals (130,760 and 157,458), so the
  exposure arithmetic is good to about 0.5%.

---

## 8. Independent review (2027-01-01, of c6efa40): SOUND WITH CORRECTIONS; all findings applied

**The reviewer reproduced:**
- the calculation script, byte for byte;
- the exposure, cost, power and forecast figures;
- the +0.054 lever sum;
- every cited A1, a0, A4, A5, round 11, stage 1 and stage 1b number, and the coverage arithmetic;
- that seeds 301–316 are unused.

**Blocking findings** (applied):
1. **A near-blank C could pass the −0.024 margin**, because W's one-sample margin on D20 is only +0.017. **Fix:** the
   binding condition A (C's own margin lower bound > 0), and the same for G3.
2. **"v1 separates real from blank" cannot be computed on text-only OpenASL captions**, and the span is W5's How2Sign
   span, not OpenASL's. **Fix:** computable void conditions, and the span named correctly.
3. **Power and P(GO) were overstated:** only the t interval was simulated, with no caption variance, and "P(GO)"
   meant "P(primary)". **Fix:** both bounds are simulated under two variance models. N was raised to 1,600, with PT6
   to estimate the components, and every figure was relabelled.
4. **The licence default drifted:** the master plan defaults to CC BY-NC. **Fix:** the conflict is stated, and P0 is
   "trained at risk" (D2).
5. **W2 was ill-defined and biased by gains and reconstruction error.** **Fix:** per-arm calibrated pre-gain
   thresholds, an upper bound, one-clip handling, and one definition shared with P(b) and gate M.
6. **"Direction only" was a back door.** **Fix:** removed. The two tiers are fixed in advance, and D1's default is in
   the rule.
7. **No compliance argument for evidence before training.** **Fix:** section 5.4.

**Non-blocking findings** (applied):
8. The tokenizer mode moved to c03's −0.013.
9. A prior × selector interaction component (R16), and PMI and E report-only on S2-4's samples.
10. RC0 v6's +0.10 is labelled an uncertain, cross-set sum, not a forecast base.
11. The face became guard N; the "plans val clips of the same entries" wording was dropped.
12. Recipe mechanics: the 60k schedule stopped at 20k, the TMSHA pin, the WLASL weight, and the 21k schedule length.
13. PT2 is weak, so the default is epoch-matched.
14. C1 and C2 use a fixed word list and a defined spike run; their tilt toward passing is stated.
15. Video clustering (at most 2 per video, bootstrap by video), the set size fixed before PT5, and captions from the
    clean mix excluded.
16. Seeds are checked against R2 cache prefixes; W uses 317–332; explicit seeds rather than the default `entry_seed`.
17. Inventory additions: guidance and temperatures, the `vocabulary.corpora` and mix pin, the gate-v2 union pin, and
    root translation 1.18.
18. ASLLRP val partitions dropped from the prior mix; `--release-clean`'s partition rule unchanged.
19. Wording fixed: the half-width, the draw counts simulated, the Mac time, and the entry counts added to the calc
    JSON.

**Confirmation review (two passes on 50c8833, 2027-01-01): 16 FIXED, 3 PARTLY; all remaining items applied.**
- **Blocking, applied:**
  - C0's "P(GO-ADEQUATE | C = W) ≥ 0.8" could never hold (GO-ADEQUATE requires P to fail). It is now P(at least
    GO-ADEQUATE | C = W).
  - G3's paired bound tracked P and collapsed GO-ADEQUATE into parity. Under GO-ADEQUATE only C's own
    sentence-specific bound counts; the paired bound is parity-only. G1 and G2 are stated to be loose guards.
  - §5.4 contradicted itself. It now states its reading of the evidence rule (against not training) and flags that
    reading to the owner, and every pre-test condition is a hard stop.
- **Partly fixed, now done:**
  - PMI and E report-only choices are in §4.4's W1.
  - c04: the prior mix has no val partition if the trainer allows it; otherwise c04 is disclosed as read by P0.
  - The script's docstring and the "half-width" source text are fixed.
- **Non-blocking, applied:**
  - the optimistic model's inconsistency is stated, and the remedy is "raise K or N" (24 draws expected);
  - W's own margin is reported;
  - D1 is frozen at declaration;
  - the headline tier definition is complete;
  - N is calibrated (PT8) with a blink-event definition;
  - PT6's weakness is stated;
  - the at-risk spend is the whole stage;
  - W2's WLASL blind spot and its both-corpora rule are stated;
  - the `EXTRA_WEIGHTS` and `lr_at` citation is corrected.
