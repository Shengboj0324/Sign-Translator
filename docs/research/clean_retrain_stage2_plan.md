# Clean retrain, stage 2: plan for the clean prior and the rest of a clean RC0

Written 2027-01-01, 21:01 UTC, on branch `clean-retrain-s2-plan` (from main 6ea70f0). **Plan only.** Nothing here was
trained, no pod ran, and no instrument read anything. The only new numbers are arithmetic and simulation on recorded
figures (`scripts/clean_retrain_s2_plan_calc.py` → `reports/clean_retrain_stage2_plan_calc.json`, numpy/scipy only,
seed 0) and counts from the stage-1 clean mix manifest (`clean-tok-core-v1`, SHA-256 `22a79baa…`). R2 was read only
for small JSON and logs: the `run.json` of W14b, F12, L11c, d2, s8c and d2c′, and the stage-prior logs of F12 and W14b.
This plan is not a declared rule. Each stage below needs its own rule, power simulation and independent review
before it runs.

---

## 0. Headline

1. **What to run next (Mac only, about 1–1.5 days, $0):** pre-tests PT1–PT7 (section 5.2). The two that decide the
   design are PT1 and PT2:
   - **PT1:** are T-c′'s codes as learnable as d2's?
   - **PT2:** how fast does copying grow with the number of times a word clip is seen?

   Then declare the stage-2 rule (section 4.4), review it, and smoke it on the declaring bundle.
2. **Stage 2 itself:**
   - the clean prior **P0** on T-c′: the W14b chain's recipe on How2Sign c02 plus ASLLVD, RIT and the ASLLRP plans;
   - a $3 first leg with a stop/go check;
   - then one declared read against RC0's generator with everything else held fixed.

   Alongside it run the CPU refits (decoder gains, vocabulary, stage-2 timing model, empty-sentence density) and the
   release-clean selector rc1-c's training.
3. **Cost of stage 2:** about **42–58 L40S-hours, ≈ $46–64**; **declared bound $100**; at most 4 L40S at once
   (≈ $4.4/h). The rest of the path to a releasable build (gate S selector read, gate-clean, release-decision read on
   a fresh set, gate M) stays as `reports/research/clean_retrain_plan.md` §6 costs it. The whole path, with stages 1
   and 1b's actual ≈ $7.3, is about **$330–420**, unchanged from that plan's range.
4. **Forecast** (section 3.4; a planning estimate, not a measurement):
   - **The generator alone (T-c′ + P0 against d2 + W14b):** v1 likelihood margin over blank **−0.015 nats** (median;
     80% range −0.031 to −0.001). **P(stage-2 GO) ≈ 0.45** at 16 draws. The main unknown is YouTube-ASL's effect on
     words, and no ablation has ever measured it.
   - **A full clean build against RC0 v6** (clean generator, clean selector, clean vocabulary with recovery rungs 0–3):
     **−0.046** (80% range −0.067 to −0.026). Against a −0.024 non-inferiority bar its **P(pass) ≈ 0.08**. It is
     still forecast above blank: RC0 v6 is about +0.10 by extrapolation, so the clean build would be about +0.05.
   - **Plainly:** a clean build is expected to be measurably worse than RC0 v6 on the instruments. Most of the loss
     is the selector and the vocabulary, which no prior retrain can win back.
5. **Tokenizer: do not fix the recipe first** (section 2). T-c′ is frozen; the prior never retrains it. Its face
   margin is a data gap, which a stability fix does not close. A recipe fix becomes necessary only if:
   - the lawyer rules out share-alike, which forces a gaze-free tokenizer retrain; or
   - PopSign face data is approved (O3).
6. **Open decisions for the owner** (section 6). The most important:
   - **D1:** what bar the clean weights must meet against RC0 v6. Non-inferiority at −0.024 is forecast to fail.
   - **D2:** an early lawyer answer on MPIIFaceGaze share-alike. A "no" voids T-c′ and P0.

---

## 1. What stage 2 trains: every RC0 component, its data licence, and its clean fate

RC0 = candidate v6 (`configs/rc0/candidate_v6.json`; code pins `candidate_v6_code_pins.json`; model card
`docs/MODEL_CARD.md`).

Licence statuses:
- **clean:** How2Sign c02/c04 (CC BY-NC 4.0); ASLLRP / DAI 2 (Neidle's written non-commercial weights permission of
  2026-10-23, confirmed for the clean build on 2026-12-29: `docs/NEXT_PHASE_PLAN.md` "ASLLRP permission confirmed");
  rules and code.
- **not clean:** YouTube-ASL, Sem-Lex, WLASL, ASL Citizen.

Rows come from `reports/release_licence_audit.md` §2 (the 12-20 audit, which read each `run.json` and scanned each mix)
unless another source is named.

### 1.1 On the inference path (ships)

| # | Component (pin) | Trained or built on | Licence of that data | Clean release needs | When |
|---|---|---|---|---|---|
| 1 | Text normalisation, stop words, inflection fallback (`compositional.py`) | hand-written rules | — | nothing | — |
| 2 | Meaning guard `meaning-trace-v1` (`planning/meaning_trace.py`) | rules | — | nothing | — |
| 3 | Timed vocabulary fixes: *n't* → NOT, digits → number signs, 17 gate-admitted words (gate v1 `cbbde609…`) | rules; the 17 words were admitted by gate v1 (v3d + v2) and **all 17 are Sem-Lex-only** (`reports/clean_retrain_vocab.json` → `admitted_by_support`) | Sem-Lex (NC-SA, research) for the 17 | the rules stay. NOT and the number signs are clean entries: NOT 4 clips, ONE–TEN 5–9 clips each, HUNDRED 4, THOUSAND 4, ZERO 5 (ASLLVD+RIT train in `clean-tok-core-v1`). The 17 drop; a clean gate (gate-clean) may admit new ones later | stage 3 |
| 4 | Timing: `timed_frames` with `EMPTY_DENSITY` 1.2824, and T* floor/cap (cap 1.75, floor 0.365) | constants; `EMPTY_DENSITY` is the official selection's median density on How2Sign c02/c04 train text (`timed_vocabulary.py` docstring) | How2Sign (clean) | re-derive `EMPTY_DENSITY` under the clean vocabulary (CPU, text only). The T* constants stay | S2-0 |
| 5 | Modality mapping `meaning_pack` (FUTURE, MUST, MAYBE, SHOULD, CANNOT) | rules | — | nothing: all five targets are clean entries (11, 5, 2, 4 and 5 train clips) | — |
| 6 | Lever L: `IRREGULAR` table plus concept map v2.1 (`15e91012…`) | hand-written table; the map is justified against ASL-LEX 2.0 and ASL Signbank ECV glosses (audit §2a) | ASL-LEX 2.0: CC BY-NC per the site footer, CC BY per the download page. Signbank: CC BY-NC-SA | the table stays. The map is **compatible with CC BY-NC-SA weights**. Its targets are re-pointed to clean entries: 493 of 529 L-closed tokens survive (`clean_retrain_plan.md` §3.3). A lawyer checks it (O2f) | S2-0 (code), stage 3 (read) |
| 7 | Vocabulary r10 (2,378 entries) and each entry's typical seconds | ASLLVD, RIT and WLASL train records of round10 (`ccfd10b8…`) | 278 entries are WLASL-only, and WLASL clips shape 457 other entries' seconds | **rebuild r-clean**: 2,100 entries, with seconds recomputed from ASLLVD and RIT only (CPU) | S2-0 |
| 8 | Stage-2 timing model `42389ca4…` | ASLLRP utterances and spans, r10 seconds, **the ASL Citizen gloss map**, **ASL-LEX 2.0** | mixed | **refit** without the citizen map and ASL-LEX (CPU minutes). The hash changes | S2-0 |
| 9 | Sentence-length model (intercept −0.083, slope 0.3691, 18,289 records) | How2Sign train of round10 = c02 17,945 + c04 344 | How2Sign (clean) | nothing | — |
| 10 | **Word generator prior W14b** step 30000 (`0a689471…`), with its byte-level text encoder | `round14b-mixed-v1` (`710a3941…`), 157,458 train records: YouTube-ASL 151.2 of 202.7 h, Sem-Lex 26,698, WLASL 1,045; warm-started from F12 ← L11c, which also hold YouTube | not clean | **retrain from scratch: P0 (stage 2's core)** | **stage 2** |
| 11 | Tokenizer d2 step 5000 (`021ee00a…`; carried inside W14b as `tokenizer_state`) | `round3c-mixed-v1`: YouTube-ASL 151.2 of 190.3 h | not clean | **done: T-c′** (`tokens-rvq-clean-s1b-d2c` step 2000, `1e0b9e6b…`, stage 1b GO, verdict `b7d77018…`) | stage 1b |
| 12 | Decoder gains for d2 (`1437b965…`) | d2 round trips of How2Sign train clips | How2Sign, but the numbers belong to d2 | **refit for T-c′** on c02 train (CPU, `fit_tokenizer_gains.py`) | S2-0 |
| 13 | Word caches (`cache-w14b-r10`, `cache-w14b-gains-val1000-n16`) | W14b samples | follow the prior | regenerate (derived output) | stage 2/3 reads |
| 14 | **Best-of-16 selector, recogniser v3d** step 12000 (`0c6c10e2…`) | ASL Citizen 39,253, Sem-Lex 17,562, WLASL 2,297, ASLLVD 2,447, RIT 3,924 clips; ASL Citizen label space; half its views are d2 copies | 90.3% not clean | **replace**. Candidates: **rc1-c** (the built `--release-clean` recogniser, retrained on T-c′ copies), the **exemplar selector E** (training-free), or the **prior's PMI** (follows P0). Chosen in stage 3's gate S | train rc1-c in stage 2; decide in stage 3 |
| 15 | PMI fallback for entries without a v3d label (`rerank.word_pmi`) | W14b | follows the prior | follows P0 | stage 2 |
| 16 | Composition: `core_crossfade`, margin 0.1, the FL0.1 freeze, the 5 Hz finger filter, grammar features and locus constants | code, constants chosen on development reads; locus directions measured on two-view How2Sign | clean | nothing to retrain. FL0.1 and the filter were **adopted on W14b's words**, so the clean build's release read re-tests them | stage 4 (gate R) |
| 17 | Avatar (MakeHuman CC0 assets, our retarget and filter code, digest `5ea19db3`) | — | CC0 | nothing. Avatar v3, built from the owner's package, is not RC0 | — |
| 18 | Data baked into every state T-c′ and P0 learn | Sapiens-1B keypoints (CC BY-NC); MediaPipe Tasks models (licence untraced); **gaze calibrated on MPIIFaceGaze (CC BY-NC-SA)** (audit §2 row 10) | NC / NC-SA / unknown | fits the intended **CC BY-NC-SA** weights licence. Under **CC BY-NC without SA**, the gaze channels must be dropped, so T-c′ and P0 are retrained gaze-free (section 2.3). Lawyer items O2d and O2g | lawyer |

### 1.2 Evaluation-only instruments (never ship, never retrained for release)

**Instruments.** Project rule: they are never a training loss, a reranker or a best-of-N chooser.
- **Back-translator v1** (`back-translator-kp2d-uwb-ft-v1`): UWB YouTube-ASL keypoints, fine-tuned on How2Sign text.
  Bias: its parent is YouTube-trained, so it probably **favours the d2/W14b arm** and is conservative against the
  clean arm (`clean_retrain_plan.md` §1).
- **Recogniser v2** (spotting guard and word reads): ASL Citizen plus ASLLVD. Bias: it **shares ASLLVD signers with
  P0's training data**, so it favours the clean arm on words.
- **The parent and mirror readers.**
- **The fingerspelling grader and the render-transfer letter test** (FSboard and others): RC0 v6 fingerspells
  nothing (`vocabulary_gate.options.spelling: false`; the model card says "no fingerspelled names"). No fingerspelling
  model ships, so none is retrained.

**Not instruments.** Gate v1/v2 and gate-clean are selection steps: their output (an admitted list) ships, but the
instruments inside them do not.

**Conclusion.** A clean RC0 must replace or refit these ship rows:
- retrain rows 10 and 14;
- refit rows 4, 7, 8 and 12;
- regenerate row 13;
- rebuild row 3's admitted list.

Row 11 is done, and rows 6 and 18 go to the lawyer. Nothing on the instrument list is retrained.

---

## 2. Fix the tokenizer recipe (and the face margin) first? No

### 2.1 Evidence

- **The prior freezes the tokenizer.** The prior stage loads `--tokenizer-key` and only encodes and decodes with it
  (`runpod/fleet/round5_prior.sh`). RC0's generation only decodes (`reports/clean_retrain_stage1b.md` §1). The
  stage-B recipe's instability (192 skipped steps, divergence at step 2,557; `clean_retrain_stage1b.md` §5.1)
  touches **no weight of T-c′**. It matters only if a tokenizer is trained again.
- **T-c′ is healthy where the prior needs it.**
  - Padding and batch ratios are ≤ 1.011 on every set, against T-c's 28.4 and 1.55 (§5.2, H). The prior encodes its
    training clips in padded batches, which is what poisoned T-c.
  - Manual channels sit at 0.64–0.72 of d2's error everywhere (G3, G4, G4′).
- **The face margin is a data gap, not instability.**
  - Face and blink on the unseen monocular signer read 1.378 / 1.382 against a 1.4 limit (§5.2, G4′).
  - The diagnosis puts d2's advantage on monocular webcam faces (1.41–1.59× at batch 1 on d2's YouTube training
    clips) down to YouTube's many faces (`reports/clean_retrain_stage1_diagnosis.md` §4).
  - The diagnosis itself says a stability fix "does not close the YouTube-face gap" (§5.2).
  - A recipe fix would therefore be expected to leave 1.38 about where it is.
- **No stage-2 gate reads the face.**
  - v1 reads 48 projected points (`docs/MODEL_CARD.md` §4). Stage 1 found that no instrument reads the face and
    blink channels (`clean_retrain_stage1.md` §5.3).
  - The face matters to the avatar, whose retarget drives the eyelids from the generated blink channel
    (`avatar_render/retarget.py` line 561), and to naturalness. Only raters can judge that.
  - So a face fix cannot raise stage 2's chance of GO. It can only cost time.
- **A third tokenizer candidate would be judged on spent judges.**
  - Stage 1b was already the second attempt on P, G1 and G2's clips: false-GO risk about 2 × 0.019 (§5.3, caveat 3).
  - The unseen-signer judge (plans val) has now been read once.
  - A T-c″ would need a new unseen monocular judge, and no clean one is held.

### 2.2 Options and cost

| Option | What | Cost | Benefit for stage 2 | When it becomes necessary |
|---|---|---|---|---|
| **A (recommended)** | Use T-c′ as declared; register it in `RELEASE_CLEAN_TOKENIZERS` after review | $0 | — | — |
| B: recipe fix (stage 1c) | A lower stage-B learning rate (7.5e-5, half of d2's 1.5e-4) and a longer warm-up, with the 1b guards kept; a new rule; a new unseen judge needed | ≈ $3–8 pod, about 1 day of code and review (stage 1b cost $3.0; `clean_retrain_stage1b.md` §6) | none measurable: the face gap is data, and the manual channels are already better than d2 | the lawyer rules out share-alike, so a **gaze-free retrain** is forced (row 18); or a future tokenizer retrain on more data (option C) |
| C: face data (T+) | PopSign, our MediaPipe Tasks extraction, with the loss masked to face, blink and head (diagnosis §5.4) | about $4–8 pod plus CPU extraction of about 525 GB of training tars (`docs/NEXT_PHASE_PLAN.md` line 1681); needs the owner's O3 approval | closes the real gap on monocular faces (release domain: DailyMoth-like video) | raters flag the faces, or the owner wants the face fixed before release. It would run on B's stabilised recipe |
| D: tier-B data | Sem-Lex (monocular webcam faces) under CC BY-NC-SA | a new stage-1 style read, about $5–10 | face and vocabulary (+13.4 points of coverage; `clean_retrain_plan.md` §0.3) | owner O5/O6: share-alike weights and confirmed provenance of our HF mirror |

### 2.3 Hedge

Keep the recipe fix ready but unspent. Stage 2's code work writes the stage-1c rule as a **draft only**, and it is
declared only on one of the triggers in the table. If the lawyer's answer on MPIIFaceGaze (O2d) comes back "no
share-alike", that is the trigger: T-c′ and P0 would both be retrained gaze-free. This is why **D2** (section 6) asks
for that answer before stage 2's pods.

---

## 3. The clean prior: data, expected gap to W14b, forecast

### 3.1 Clean text–motion pairs available

**The mix `clean-prior-core-v1`** (new builder; section 5.1).
- **Source:** round10's own records (`ccfd10b8…`), the trimmed word clips and cleaned sentences F12 and W14b trained
  on, restricted to clean corpora.
- **Records:** the same per-corpus record counts W14b used (`release_licence_audit.md` §2 row 5).

| Corpus | Partition use | Train records | Hours | Signers | Pairs |
|---|---|---:|---:|---|---|
| How2Sign two-view, c02 | train | 17,945 | ≈ 33.4 | 2 (signers 5, 8) | sentence ↔ English caption |
| ASLLVD citation (ASLLRP) | train; val = its val performer (judge, not training) | 5,155 | 2.5 | 4 train performers | sign ↔ entry text (Sign Bank label) |
| RIT citation (ASLLRP) | train; val performers judge | 5,295 | 2.7 | 10 train performers | sign ↔ entry text |
| ASLLRP plans (continuous utterances, RIT sentences) | train; val = plans val performer (judge) | 1,652 | 1.9 | about 4 | utterance ↔ English |
| **Total train** | | **30,047** | **≈ 40.5** | **2 How2Sign + 16 distinct ASLLRP performers** | |

Notes on the table:
- **How2Sign c04** (344) is excluded: project hygiene says c04 is for gates only, and the clean tokenizer used it for
  selection. c01, c03, c05, c00 and test are never read.
- **Hours** for How2Sign c02 come from `clean_retrain_stage1.md` §1. The ASLLRP hours come from the audit.
- **Vocabulary (from the stage-1 manifest).**
  - The clean words cover **2,100 distinct entries**. The median entry has **5** train clips (10th–90th percentile
    2–9): **131** entries have one clip and **500** have at most two.
  - The median entry has 4 performers, and 140 entries have one.
  - Performer hashes are salted per corpus, so these counts are upper bounds.
- **Also clean but not in P0:**
  - ASLLVD and RIT alternate labels (rung 1, no new motion) and ASLLRP continuous segments (rung 2). These make mix
    P1, about +3 points of coverage (`clean_retrain_plan.md` §3.2).
  - PopSign and asl-signs (O3 and gate A0). 3D-LEX (one take, reference only). DailyMoth train-filtered (no states
    yet).
  - P1 is **not** in stage 2 (section 4.1). It follows if P0 passes.

**What the prior loses against W14b's mix:**
- YouTube-ASL's 99,918 sentence clips (151.2 h; 48% of W14b's training draws under its weights);
- Sem-Lex's 26,698 word clips (3,772 Sem-Lex-only entries);
- WLASL's 1,045 clips (278 entries);
- How2Sign c04's 344 clips.

**Every clean word clip W14b used is kept.** Under W14b's weights (ASLLVD and RIT at 3), isolated words become
**61.5% of training draws**, against 22.3% for F12 (`plan_calc.json` → `exposure`).

### 3.2 The recipe, and one design question: exposure

**P0 reproduces the W14b chain's arguments exactly** (from each `run.json`; `round5_prior.sh`):
- architecture: d_model 384, feed-forward 1536, 6 temporal layers, depth 2, 4 text layers, byte-level text encoder;
- conditioning and loss: locus conditioning, history dropout 0.5, history stages 1, part-valid loss, prior stages 4;
- training: batch 64, 24 fps, conform to How2Sign.

The legs:
1. **L11c leg:** 20,000 steps from scratch, learning rate 3e-4, word corpora at weight 60.
2. **F12 leg:** from the L11c leg's step 20,000, word corpora at weight 3, cosine schedule over 60,000 steps.

Only the data and the tokenizer change.

**W14b's third leg is dropped.** It existed to add Sem-Lex at learning rate 1e-4 (plan, "Round 14b declared"). On
the clean mix it adds no data, only more passes over the same clips.

**Exposure.** The sampler draws records in proportion to corpus weight (`train_motion_tokens.py` lines 542–545).

| Chain | Expected views of each ASLLVD clip | Against the W14b chain |
|---|---:|---:|
| W14b chain (L11c 20k → F12 60k → W14b 30k) | **197** | 1.00 |
| Clean, recipe-matched (L11c 20k → F12 60k) | **345** | 1.75 |
| Clean, with a W14b-style third leg | 458 | 2.32 |
| Clean, epoch-matched (L11c 20k → F12 leg 21k) | 198 | 1.00 |

**Why it matters.** Each word clip is seen about 1.75× as often, by a prior with few signers per entry (median 4, and
140 entries with one performer). That raises the risk of memorisation and copying, which the plan's gate P(b) exists
for.

**Decision rule, fixed before any training:**
- PT2 measures copying against exposure on the *existing* chain's checkpoints.
- If PT2's slope predicts that the recipe-matched chain exceeds the copy guard (section 4.4, W2), stage 2 declares
  the **epoch-matched** schedule (F12 leg 21k steps).
- Otherwise it declares the **recipe-matched** one.
- Either way there is **one candidate**: the last checkpoint of the declared schedule. Nothing is selected on judges.

### 3.3 Expected gap to W14b, from past ablations

| Source of difference | Measured analogue | Value | Reference |
|---|---|---|---|
| Tokenizer T-c′ vs d2 (real round trips, D20-free) | stage 1b P and G1 | margin −0.0026 [−0.0144, +0.0087]; BLEU −0.235 [−0.837, +0.327] | `clean_retrain_stage1b.md` §5.2 |
| Prior-to-prior differences seen so far | A5: R16 vs W14b words, D20, 8 draws | margin +0.015 [−0.011, +0.037]; BLEU +0.044 [−0.315, +0.391] | plan, "Round 20 A5 sentence read" |
| One data lever (Sem-Lex added, with 30k more steps) | W14b vs F12, 1,000 sentences | BLEU +0.19 [−0.07, +0.48] | plan, "Round 15 amendment 5 result" |
| YouTube-ASL removed | **never ablated** | — | `release_licence_audit.md` §3 |
| Word level is not the bottleneck | real-word oracle vs generated words, D20 | oracle 2.219 / +0.032 against a0 1.943 / +0.017 and best-of-16 2.328 / +0.065 | plan, "Round 20 A1 result", "a0 under r10", "A4 complete" |
| Selector (clean build only) | v3d best-of-16 vs one sample | +0.048 [+0.026, +0.072] nats; +0.385 [+0.014, +0.791] BLEU | plan, "A4 complete" |
| Vocabulary (clean build only) | coverage −6.3 to −6.9 points (natural); −4.3 points of kept tokens on D20-free | lever L: +8.5 points gave +0.0478 margin (+0.0306 own likelihood); but the r14b oracle gained nothing from doubled coverage | `clean_retrain_plan.md` §0; `docs/MODEL_CARD.md`; plan "A1 result" |

**Reading.** Composition generates word by word. Every clean entry's training clips are kept, and YouTube's
sentences mostly taught sentence context, which composition does not use. That is the case for a small gap.

The case against:
- YouTube also shaped the shared encoder and the text encoder;
- the clean prior sees each word clip 1.75× as often, from few signers;
- T-c′'s codes may be harder to model: stage-1 T-c used hand codes at perplexity 264 / 310 against d2's 74 / 120
  (`clean_retrain_stage1.md` §5.2), and T-c′'s perplexity was not reported.

PT1 measures the last point before any pod.

### 3.4 Quantitative forecast, with uncertainty

**Method.** The component deltas in the table below are summed by Monte Carlo (200,000 draws, triangular
low / mode / high, independence and additivity assumed; `reports/clean_retrain_stage2_plan_calc.json` → `forecast`).
The spreads are judgement bounded by the cited reads, not fitted distributions.

| Component (Δ v1 margin over blank, nats) | low / mode / high | Basis |
|---|---|---|
| Tokenizer T-c′ | −0.014 / −0.0026 / +0.009 | stage 1b P |
| Prior data loss (YouTube, Sem-Lex, WLASL motion) | −0.040 / −0.010 / +0.010 | analogues above. Low end is about a0's whole margin over blank plus A5's interval width |
| Selector v3d replaced | −0.048 / −0.024 / 0 | v3d's gain; a clean selector keeps 0–100% of it |
| Vocabulary, no recovery | −0.039 / −0.020 / 0 | 0.0036–0.0056 nats per coverage point × 6.9 points; 0 from the oracle |
| Vocabulary with rungs 0–3 (+4.7 points back) | −0.020 / −0.005 / +0.005 | `clean_retrain_plan.md` §3.2 |

| Scenario | Median | 80% range | P(Δ > −0.024) |
|---|---:|---|---:|
| **Stage-2 read: the generator only** (T-c′ + P0 against d2 + W14b, same vocabulary, same one-sample selection) | **−0.015** | −0.031 to −0.001 | 0.76 |
| Clean build against RC0 v6, no vocabulary recovery | −0.059 | −0.082 to −0.038 | 0.02 |
| Clean build against RC0 v6, with rungs 0–3 | **−0.046** | −0.067 to −0.026 | 0.08 |

**P(stage-2 primary passes)** combines the forecast with the read's noise. At 800 captions it is **0.31** with 8
draws, **0.40** with 12 and **0.45** with 16 (`forecast.p_stage2_primary_passes_under_forecast`). That is below
stage 1b's simulated P(GO) of 0.73–0.87.

The pre-tests (section 5.2) exist to move this number, or to show it is lower, before money is spent. The $3 first
leg (section 4.2) is the first real measurement.

**Forecast of RC0's key metrics on a clean build.** The clean column is the full clean build with a clean selector and
rungs 0–3.

| Metric | RC0 v6 | Clean build (forecast) | Notes |
|---|---|---|---|
| v1 margin over blank, predicted timing | about **+0.10**, an extrapolation: the official form read +0.047 on FLORES dev (stacked read, `MODEL_CARD.md` §5), and the five adopted levers add +0.054 in paired reads on other fresh sets | about **+0.05** (80% +0.03 to +0.07) | probably still above blank. About 0.046 below RC0 v6 |
| v1 BLEU, predicted timing (D20, official form 2.03; real one-camera 2.85; blank ≈ 1.7) | 2.03 (official; RC0's own form not read on D20) | **≈ 1.5–1.9**, with a floor near blank | BLEU is noisy (the draw SD of 0.175 on 500 sentences); the tokenizer −0.235 and v3d's +0.385 dominate. Not a release-bar measure |
| v2 word spotting | a0 0.328 against best-of-16 0.393 (D20) | −0.02 to −0.065 against RC0 | v2 shares ASLLVD signers with the clean prior, so the read favours it |
| Raw pooled wrist speed, DM70 test (span top 1.546) | 1.420 (left 1.400, right 1.440) | ≈ 1.42–1.50; P(inside the span) ≈ 0.8 (judgement) | stage-1 T-c's round trip moved wrists +3.9% (0.856 against 0.824, `clean_retrain_stage1.md` §5.2). The gains refit sets the rest; PT3 measures it. On OpenASL, RC0 is already projected above the span (1.557) |
| Content-word coverage, natural set (800 captions) | 61.6% (R+P+L) | 54.7%; **59.4%** with rungs 0–3; ceiling 62.3% | `clean_retrain_plan.md` §0, §3.2 |
| Negation (*n't* → NOT) and modality | as RC0 | **unchanged**: NOT, FUTURE, MUST, MAYBE, SHOULD, CANNOT and the number signs are clean entries | lever L loses 36 of 529 mapped tokens |
| Face and blink fidelity (no instrument) | d2 | T-c′ at 1.38× d2's error on an unseen monocular signer | a risk to naturalness that only raters can judge |
| Comprehension, the release bar's main condition | unmeasured | **no forecast possible** | raters only |

---

## 4. Compute plan, pod layout, checkpoints and the stop/go rule sketch

### 4.1 Stages

| Step | Work | Where | L40S h | $ (at $1.09/h) |
|---|---|---|---:|---:|
| S2-0 | Code (section 5.1), PT1–PT7, rule, power, review | Mac | 0 | 0 |
| S2-1 | Smoke on the declaring bundle: 300 prior steps, the word-read path, a 16-caption read, the canary | 1 L40S | 1.0–1.5 | 1.1–1.6 |
| S2-2 | **First leg (L11c leg, 20k steps)**. Exposure reads at 10k and 20k: 60 frequent words, v2, `exposure_diagnostic.py`, on the same pod | 1 L40S | 2.1–2.6 (L11c: 7,570 s for 20k) | 2.3–2.8 |
| S2-3 | F12 leg: 60k steps (recipe) or 21k (epoch-matched). In parallel, rc1-c (T-c′ copies on a CPU pod, then training) | 2 L40S + CPU pod | 3.2–9.2 (F12: 33,031 s for 60k) + 3–5 | 7–16 + ≈ 2 CPU |
| S2-4 | Word read W: about 600 labelled clean entries × 16 samples × 2 arms ÷ 2,892 per h; v2 reads; the copy check (CPU) | 2 L40S | ≈ 7 | ≈ 8 |
| S2-5 | Sentence read S: 800 fresh captions × 16 draws × 2 arms. Cache ≈ 900 entries × 1 sample × 32 arm-draws ÷ 2,892 ≈ 10 h; reads 25,600 caption-forms × 1.8–2.6 s ≈ 13–18.5 h; canary ≈ 1 h | 4 L40S | 24–30 | 26–33 |
| **Stage 2** | | | **≈ 42–58** | **≈ $46–64**; declared bound **$100**, covering one rerun of a read shard and one infrastructure rerun of a leg |

Rates come from `release_licence_audit.md` §3 (steps and caches) and `reports/wrist_freeze_rule.md` §8 (1.8–2.6 s
per caption-form read).

**After stage 2, if GO** (costs from `clean_retrain_plan.md` §6, unchanged):
- optional P1 (≈ $18 plus one read arm);
- gate S, the selector read (≈ $50–70);
- gate-clean (≈ $10);
- the D dev read (≈ $50), or fold it into gate S;
- gate R, the release decision on a fresh set (≈ $200);
- gate M (≈ $3).

**Total to a releasable build:** about **$330–420** (stage 1 and 1b ≈ $7.3 + stage 2 ≈ $46–64 + the items above).

### 4.2 Pod layout under the $6/h cap

- **S2-2 and S2-3:** one L40S secure runs the chain in sequence, about 5–12 h of wall time. A second L40S trains
  rc1-c once the first leg passes, with a CPU pod for the copies. Peak ≈ **$2.2/h plus the CPU pod**.
- **S2-4 and S2-5:** four L40S in parallel, **$4.36/h**, about 8–10 h of wall time. The busiest pod carries 4 draws.
- **Before each launch:** check the account's `currentSpendPerHr` (common rules). If another track is running, cut to
  three pods; the wall time grows, not the cost.
- **After each job:** delete the pod once its log is verified in R2. Never leave a pod idle.
- **Wall clock:**
  - Mac work about 1.5–2 days, rule and review about 0.5 day;
  - pods about 1.5 days;
  - **about 4–5 days from the go** (target 01-02 → 01-07). That leaves 02-28 for the clean RC candidate, as the clean
    plan's timeline has it.

### 4.3 Stop/go checkpoints (each written into the declared rule)

| # | When | Check | Stop means | Spent by then |
|---|---|---|---|---|
| C0 | before any pod | PT1: T-c′ codes learnable (≥ d2's entry-retrieval accuracy − 0.05). PT7: leak checks. Rule declared after independent review. Smoke passes end to end on the declaring bundle | no pod. A failing PT1 opens option B or C (section 2.2) with evidence | $0 |
| C1 | first leg, step 10k | **Learnable:** free-run hits on the clean subset of the 60 frequent words ≥ 0.20 (round 11's gate), **and** ≥ 0.8 × L11c's value on the same words at step 10k (L11c: 0.80 on all 60) | stop the chain: the clean data or codes cannot carry words. Report; no relaxation | ≈ $1.5–3 |
| C2 | first leg, step 20k | training health: finite losses, no run of gradient spikes; free run ≥ 0.8 × L11c's step-20k value (0.783) | stop before the F12 leg | ≈ $3–4.5 |
| C3 | after the F12 leg | the stage-2 read (4.4) | see outcomes | ≈ $46–64 |

**Caveat on C1 and C2.** They read **training** words, so memorisation passes them. They catch "cannot learn" and
nothing more.

### 4.4 Stage-2 stop/go rule sketch (to be declared; limits fixed before any clean-prior checkpoint exists)

**Question.** With vocabulary, word selection, timing and composition held fixed, is RC0's generator replaced by the
clean one (T-c′ + P0) without a loss beyond the margin on v1, and without copying?

**Arms.**

| Arm | Generator | Gains |
|---|---|---|
| **C** | P0's declared final checkpoint + T-c′ | refitted |
| **W** | W14b step 30000 + d2 (as pinned) | d2's |

Both arms share the rest:
- **vocabulary:** r-clean (2,100 entries), so the arms differ only in generation;
- **selection:** RC0 v6's R+P+L form restricted to r-clean, with lever L re-pointed and gate v1's 17 Sem-Lex words
  removed;
- **word choice:** **one sample per entry per draw** (the a0 style), because v3d is not clean and would favour W;
- **timing and composition:** T* timing with the refitted stage-2 model in both arms, the finger filter, FL0.1, and
  the meaning guard on.

**Sets.**
- **S:** 800 fresh OpenASL captions, chosen by a hash-pinned rule from the about 14,500 unread eligible captions
  (`reports/research/fresh_eval_set_plan.md` §0: fresh captions, seen videos). DM70 dev and test are spent by the
  wrist freeze read, and FLEURS devtest is kept for the release read.
- **W:** the r-clean entries with a v2 label.
- **Copy references:** the entries' own train clips.

**Draws.** 16 fresh word draws on seeds 301–316, which no earlier read used (A5 1–8, W5 9–32, selector 101–124,
stacked 201–232, wrist 201–228). Check this against `reports/declared_reads.json` when declaring.

**Primary P.** The paired C − W v1 likelihood margin over blank at predicted timing. Both the two-way bootstrap
(draws × captions, 10,000 resamples, seed 0) and the t interval over the 16 draw means must have a lower bound above
**−0.024 nats**. That is the clean plan's non-inferiority margin: half of v3d's best-of-16 gain, and the same margin
as stage 1 and the planned gate R.

**Guards** (each a lower bound, paired C − W):

| Guard | Measure | Passes if |
|---|---|---|
| G1 | BLEU | ≥ −0.50 |
| G2 | v2 spotting | > −0.02 |
| G3 | sentence-specific margin | > −0.024 |
| G4 | the project-wide side-dependent wrist guard (δ = 2.5% of the span's width, OpenASL real span) | passes |

**Word conditions:**
- **W1 (recognisability).** The per-entry mean of v2's top-5 over 16 samples, paired C − W. A bootstrap over entries
  must give a lower bound **> −0.05** (stage 1's v2 margin). Report-only: C's median against 0.9 × W's (the clean
  plan's P(a); W14b's median 0.961).
- **W2 (copying).** A sample counts as a copy when its nearest own-entry training clip is nearer than the 5th
  percentile of the real clips' leave-one-out nearest distances (hands and arms, DTW). C's share of copies must be
  **≤ W's share + 0.05**. Entries with one clip are reported apart.

**Report only** (decides nothing):
- generated face and blink activity (velocity RMS, blink rate) against the real ASLLVD and plans val performers'
  clips of the same entries, flagged beyond 1.4× either way;
- the margin split into the output's own likelihood and the blank;
- per-draw values;
- the P0 learning curve;
- coverage.

**Void if:**
- the canary fails: each pod must reproduce one stored W14b read (an `a0-w14b-r10` D20 clip) exactly;
- any pin fails: P0's `run.json` release block, the manifest SHA, T-c′'s SHA, the gains SHA, the stage-2 model SHA,
  or the code digest;
- v1 does not separate real from blank on S's captions;
- fewer than the declared draws finish.

**Outcomes:**
- **GO:** P, G1–G4, W1 and W2 all pass. Stage 3 follows (gate S on P0, gate-clean, optional P1).
- **DIRECTION ONLY:** every point estimate ≥ −0.024 but a lower bound misses. Reported; the owner's D1 decides.
- **STOP:** anything else. No second chance: P0 is not retrained, reselected or re-read to pass.

**Power** (`plan_calc.json` → `power`; A5's prior-against-prior draw SD of 0.0245 nats at 500 sentences, scaled to
800):

| True Δ | P(pass), 8 draws | 12 draws | 16 draws |
|---:|---:|---:|---:|
| 0 | 0.85 | 0.98 | **1.00** |
| −0.010 | 0.43 | 0.63 | **0.77** |
| −0.015 | 0.20 | 0.32 | **0.41** |
| −0.024 (the margin: false GO) | 0.025 | 0.026 | **0.024** |

- **16 draws** is the smallest count with P(pass | 0) ≥ 0.95 and P(pass | −0.010) ≥ 0.75. It is chosen for that
  reason.
- **W1 is well powered:** 600 entries × 16 samples, binomial SE ≈ 0.01.
- **W2's power** is set when PT2 gives a baseline copy rate.
- The rule must simulate the two-way bootstrap too (the t interval is usually the binding one; audit §4.2).

**Multiplicity.** One candidate and one read, with no checkpoint choice. False GO at the margin ≈ 0.024.

---

## 5. Risks, and cheaper pre-tests that raise confidence before spending

### 5.1 Code to write (Mac; each off by default, tested with mutants, independently reviewed)

1. **`scripts/build_clean_prior_mix.py`**, giving `clean-prior-core-v1`.
   - It draws round10's records of the clean corpora. How2Sign is c02 train only. ASLLVD, RIT and plans keep their
     round10 val partitions for monitoring only, with no early stopping (`--patience 0`).
   - It runs stage 1's six leak checks (content hashes against every non-clean manifest; no evaluation state).
   - Its `license` field names every corpus, How2Sign included.
2. **`train_motion_tokens.py --release-clean` for the prior stage.** Today it refuses anything but the tokenizer stage
   (line 157). The change must:
   - accept `--stage prior`;
   - require `--tokenizer-key` to be a release-clean run (T-c′'s `run.json` release block);
   - allow val partitions of the ASLLRP corpora;
   - refuse any non-clean `--init-key`.
3. **T-c′ in `RELEASE_CLEAN_TOKENIZERS`** (`signtranslator/generation/recognizer_corpora.py` line 63), after review.
4. **CPU refits:**
   - decoder gains for T-c′ on c02;
   - r-clean with seconds recomputed without WLASL;
   - the stage-2 model without the citizen map and ASL-LEX;
   - `EMPTY_DENSITY` under r-clean;
   - L's concept-map targets re-pointed to clean entries.

   Each is new behind a new config name. The RC0 pins and the avatar digest stay byte-identical.
5. **The stage-2 read:** `scripts/clean_prior_s2_read.py` and `runpod/fleet/clean_prior_s2.sh`, reusing
   `round20_word_cache.py` and the L-confirm and wrist-freeze read code (two-way bootstrap, t interval, the wrist
   guard). Also `decide`, with mutants.
6. **The copy check** (DTW nearest-clip distances, leave-one-out baseline), as a module with tests.

### 5.2 Pre-tests (Mac CPU, 1 BLAS thread, ≤ 6 processes, niced; no instrument reads any evaluation set)

| # | Pre-test | What it decides | Time |
|---|---|---|---|
| **PT1** | **Code learnability.** Encode the ASLLVD and RIT train clips of the 2,100 clean entries with T-c′ and with d2. Report per-part code perplexity and bigram conditional entropy, and the **leave-one-out nearest-neighbour entry accuracy** on stage-1 codes (edit distance): can a clip's codes find another clip of the same entry? | C0. If T-c′'s accuracy is more than 0.05 below d2's, the prior's task is harder than W14b's, and the forecast's prior component moves down before any pod | ≈ 3–5 h |
| **PT2** | **Exposure against copying.** Generate 16 samples on CPU (about 30–40 s per entry; `MODEL_CARD.md` §7) for 100 clean training entries from the stored L11c step 20000, F12 step 60000 and W14b step 30000 (expected word-clip views 95, 170 and 197). Measure W2's copy share at each, and on the stored W14b caches | the schedule (3.2) and W2's baseline and power | ≈ 4–6 h (4 processes) |
| PT3 | Gains refit for T-c′. Wrist speed of round trips with gains against d2 with gains, on c02 train clips | G4 risk. Above +5%, declare the wrist guard with that known | ≈ 1 h |
| PT4 | Stage-2 model refit. Compare its tables with `42389ca4`, and re-derive `EMPTY_DENSITY` | pins for both arms | < 1 h |
| PT5 | r-clean and lever L re-pointing. Coverage and meaning-guard counts on S's captions (text only) | the forecast's vocabulary component; the caption set's size | < 1 h |
| PT6 | Power of the two-way bootstrap at 800 × 16, by resampling A5's stored per-sentence paired rows (`phase-a` reads, D20, a dev set) | the rule's power section | ≈ 1 h |
| PT7 | Leak checks and the builder dry run on `clean-prior-core-v1`; `--release-clean` refusal tests | C0 | ≈ 2 h |

**What no local test can give:** YouTube's effect on generated words. The **$3 first leg** (C1, C2) is the cheapest
measurement of it. That leg is 85% words in the W14b chain too, so it isolates data and codes from sentence context.

### 5.3 What would make stage 2 fail

1. **YouTube mattered for words** (the largest uncertainty). The prior component's low end, −0.040, fails P outright.
   C1 and C2 catch "cannot learn", but not a milder loss.
2. **Memorisation:** 1.75–2.3× exposure on 16 performers, with 131 one-clip entries. It fails W2, and later gate M.
   PT2 sets the schedule before training.
3. **T-c′'s codes are harder to model** (higher hand perplexity). PT1 tests this.
4. **The wrist:** a larger gains refit plus faster clean words could break G4. DM70 has headroom (1.420 against
   1.546); OpenASL has none, since RC0 is already above its span. PT3 tests this.
5. **Instrument bias:** v1's YouTube-trained parent can fail P against a clean arm that is in fact equal, and that
   bias is not a reason to relax the margin. v2 leans toward C on W1 and G2, so passing them is weaker evidence than
   failing.
6. **Infrastructure and code defects:** stage 1b's first declaration failed on a shell-quoting defect that was not
   smoked. Smoke on the declaring bundle, as 1b's re-declaration did.
7. **Licence:** a "no share-alike" answer on MPIIFaceGaze voids T-c′ and P0 (row 18), so D2 comes first.
8. **Spend overlap:** other tracks share the $6/h cap. Reads then take longer, but cost no more.
9. **Success can still disappoint.** A GO says the generator is within 0.024 of RC0's. The full clean build is still
   forecast about 0.046 below RC0 v6, because of the selector and the vocabulary (3.4). Stage 2 cannot fix that, and
   the owner's D1 decides what it means.

---

## 6. Decisions for the owner

I decide and document by default; the default for each is stated.

| # | Decision | Default if not answered | Why it matters |
|---|---|---|---|
| **D1** | The bar for releasing clean weights: (a) non-inferiority to RC0 v6 at −0.024 (forecast P ≈ 0.08); (b) absolute bars: margin over blank with its lower bound > 0, the wrist inside the span, the meaning guard's counts no worse, with the raters' read on the clean build; (c) release the clean weights as a separate, labelled lower-quality research artefact beside RC0's code | (b) for gate R's rule, with the RC0 comparison reported. Nothing is released before the lawyer | decides whether the clean path is worth stage 3's $250–350 |
| **D2** | Ask the lawyer now whether MPIIFaceGaze's share-alike binds the weights, and confirm CC BY-NC-SA as the target (O2d, O5) | proceed on CC BY-NC-SA as intended | a "no" voids T-c′ and P0 (gaze-free retrain, section 2.3) |
| D3 | Tier B under NC-SA: Sem-Lex (+13.4 points of coverage, monocular faces), once provenance is confirmed (O6) | not used | the largest single recovery of coverage and faces |
| D4 | PopSign bulk download and extraction for face T+ and rung 4 (O3) | not now | the only clean fix for the face margin |
| D5 | Stage 2's sentence set: fresh OpenASL captions (recommended), keeping FLEURS devtest and any DM70 remainder for gate R | OpenASL | freshness of the release read |
| D6 | P1 (alternates plus continuous segments) in parallel with P0, or only after GO | after GO | +≈ $18 and a read arm. Recovers about 3 points of coverage |

---

## 7. Sources

- Rules and results: `reports/clean_retrain_stage1.md`, `…_stage1_rule.md`, `…_stage1_diagnosis.md`,
  `…_stage1b.md`, `…_stage1b_rule.md`.
- Commits:
  - stage 1 declared at 0bac86d;
  - stage 1b re-declared at 1cb9d0b, merged at 8e7f626;
  - ledger at 6ea70f0.
- Verdicts: stage 1 `968eaec8…`, stage 1b `b7d77018…`.
- Plan and audit: `reports/research/clean_retrain_plan.md` (12-29), `reports/release_licence_audit.md` (12-20),
  `reports/clean_retrain_vocab.json`, `reports/research/fresh_eval_set_plan.md`.
- `docs/NEXT_PHASE_PLAN.md` sections: "Road to May 2027", "Release licence audit", "ASLLRP permission confirmed",
  "Round 11 reads", "Round 12 pilot", "Round 14b declared", "Round 15 amendment 5 result", and "Round 20 A1 / a0 / A4
  / A5".
- Model card and configs: `docs/MODEL_CARD.md` (RC0 v6 numbers); `configs/rc0/candidate_v6.json`.
- Training records (R2; SHA-256 prefixes of the copies read on 01-01):
  - `training-runs/tokens-rvq-d0b-prior-r14b-w14b/run.json` (`c0e0fa46…`), plus its `stage-prior.log` (`db2c01f0…`;
    val loss flat at 4.852–4.856 over 30k steps);
  - `…-r12-f12/run.json` (`3ed79d8d…`), plus its `stage-prior.log` (`63ffce5e…`; 33,031 s to 60k);
  - `…-r11-l11c/run.json` (`d7a1f1b2…`);
  - `tokens-rvq-d0b-r3d-d2/run.json` (`6bceb2c2…`; init s8 step 34000, learning rate 1.5e-4, How2Sign weight 2);
  - `tokens-rvq-clean-s1-s8c/run.json` (`607444f3…`);
  - `tokens-rvq-clean-s1b-d2c/run.json` (`3b1fdef2…`).
- Pod scripts: `runpod/fleet/round5_prior.sh` (all priors; W14b with `PLR=1e-4 PWARMUP=200 PSTEPS_FULL=30000`),
  `runpod/fleet/round3d_tokenizer_d2.sh`, `runpod/fleet/clean_tok_s1b.sh`.
- Numbers computed here: `scripts/clean_retrain_s2_plan_calc.py` → `reports/clean_retrain_stage2_plan_calc.json`.
  The clean-entry counts come from `clean-tok-core-v1`'s manifest (`22a79baa…`), ASLLVD and RIT train records.
- **Record counts:** `run.json` gives 130,760 train records for round10 and 157,458 for round14b. The audit's
  per-corpus counts sum 594 higher; the exposure arithmetic uses the audit's per-corpus counts, so it is good to about
  0.5%.
