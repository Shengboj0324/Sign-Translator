# Candidate v7 read (v6 + the DailyMoth news word bank): rule (two stages)

**Declared: PENDING.** Revision 3 (2026-12-31), after the second review (of revision 2 at `03c5681`); revision 2 followed the review of
revision 1 (`0eb2cc4`). It is not declarable
until four things exist: the signer audit and its addendum (section 9), the GPU reproduction measurement and the criteria it sets
(section 10), the dev dry run (section 10), and independent review. Every job is then given this file's SHA-256 as `DM_DECLARED` and
runs from a bundle frozen at the declaring commit (`make_bundle_at.sh`, launched with `BUNDLE=`, never `POD=`, with `GPU_STRICT=1`).

This is an evaluation only; nothing trains.
- Code: `scripts/dm_v7_read.py` (both stages) and `runpod/fleet/dm_v7_read.sh` (the job).
- Power: `scripts/dm_v7_power.py`, with results in `reports/dm_v7_power.json` and `reports/dm_v7_power_calibration.json`.
- Tests: `tests/test_dm_v7_read.py` and `tests/test_dm_v7_power.py`.
- The pattern is the left-margin freeze read's (`reports/wrist_freeze_rule.md`, declared 2026-12-30 00:40 UTC, `8eb6f61f…`).
- What was built and checked is in `reports/dm_news_bank_build.md`.

## 1. Question and what the read can show

On the DailyMoth news captions, is RC0 candidate v6 with the news bank fill (candidate v7) **non-inferior** to candidate v6 on
instrument v1's likelihood margin over each form's own blank, with every guard kept, while signing more of the captions' content
words?

If so, the bank joins RC0 as candidate v7 (`configs/rc0/candidate_v7_dm.json`; RC0 v6's pinned files stay untouched). It is switched
on only by the stage-B verdict, whose SHA-256 is then pinned in code (`DM_VERDICT_SHA256`, next to `DM_INDEX_SHA256` = the audited
index and `DM_RULE_SHA256`). It is licensed non-commercial only (DailyMoth-70h, CC BY-NC 4.0).

**Stated before any read:**
- **Adoption means no harm plus a coverage gain.** The gain is a text-level precondition (section 5): v7 signs more content words and
  unsigns none. The decision itself is non-inferiority on the primary margin, with the guards.
- **The deciding reader cannot show the benefit.**
  - Instrument v1 is a How2Sign-text reader. It can write only 56.6% of the words the bank adds on the development text (112 of 198;
    `reports/dm_bank_dev_coverage.json`).
  - At the failure taxonomy's read-back rate (11.2% of signed words), those words are worth about +0.30 content-recall points. That
    is arithmetic, not a measurement.
  - **A news-capable reader would be needed to show the benefit.** None is used here. A read that shows no superiority says nothing
    about whether the added signs carry meaning; the signer audit (section 9) is the human check of the signs themselves.
- **The changed-subset guards are the operative no-harm test.** v7 − v6 is exactly 0 on every sentence the fill does not change
  (about 80% of the set), so the whole-set primary is diluted. On the simulation, at a true harm of −0.04 on the changed sentences,
  the whole-set primary still passes 0.70 (section 11). The changed-subset guards are what refuses that harm.
- **Host-exposure bias runs toward adoption.**
  - DailyMoth is a single host, and the bank's exemplars are that host's own signing.
  - v1 (pretrained on YouTube-ASL keypoints, fine-tuned on How2Sign text) and recogniser v2 (ASL Citizen plus ASLLVD) both saw the host
    in pretraining material. Neither is trained on DailyMoth-70h, and no DailyMoth-trained reader is used at all.
  - Host-matched motion may still read better than the generator's on these captions for reasons other than meaning. A pass is
    therefore weaker evidence than its numbers suggest, and a fail is stronger.
  - **Real-reference similarity is report only.** It is the keypoint DTW of v7's and v6's changed sentences to the stored real clips,
    inflated by construction because the exemplars come from the same signer.

## 2. The lever and the forms

**B, the bank fill** (`dm_bank.bank_fill`, applied by `scripts/rc_dm_bank.py`):
- It runs after candidate v6's R+P+L selection, as `popsign_vocab.fill_popsign(rows, text, table, via="dm-bank", prefix="dm:")`.
- It touches only single tokens that v6 leaves unmatched, under L's guards (names, modal spans, L's fixed phrases, passive spans,
  ambiguous forms).
- A token inside one of `dm_bank.FILL_PHRASES` is left unfilled.
- It never changes or unsigns a v6 sign (refused otherwise).
- A filled word is composed like an admitted entry (the entry's typical seconds in the vocabulary, the medoid's own core fraction) at
  T*'s frames by `engine.compose_variant` with FL0.1, then the finger filter: candidate v6's composition, unchanged.
- **The medoid joins the generator's clips in the generator's channel layout** (`rc_dm_bank.conform_exemplars`, the same in the read
  and in `rc_translate`, against the fixed template `rc_dm_bank.GENERATOR_LAYOUT`; the read refuses a generator state off it):
  - `data.layout_adapter.conform` (the declared MediaPipe-to-two-view bridge) turns the monocular state's unavailable channels (root
    and head translation, gaze, contact) into the absent payload, and renames the body and hand rotations' frame and convention;
  - `hold_fill` starts the clip's clock at 0 and holds a joint lost for some frames by the tracker at its nearest tracked frame
    (valid, not observed, the inference method named);
  - without the conform, 174 of 180 dev compositions failed the layout check; without the hold, 4 failed FL0.1's freeze (a copied
    untracked frame is not a rotation). With both, all 180 compose (`reports/dm_v7_compose_check_draw221.json`).
- **A sentence whose v6 has no word** is v6's blank at its frames, exactly as the freeze read composed and stored it (no finger filter);
  2 of the 180 changed dev sentences are such. Revision 3's code composed them through the engine and failed: the measurement pod at
  `03c5681` stopped there, and `93e580a` had the same fault.
- **v7 composes the audited medoid in every draw** (`dm_v7_read.MEDOID` = 0, each entry's draw-0 exemplar). That is the exemplar the
  signer audit judged and the one the shipped configuration composes. Every v6 word keeps v6's own draw-k state (the stored caches of
  FL0.1's read), so the draws vary the generator's words only. No exemplar rotation is on v7's read path; v7's frames are therefore the
  same in every draw.

| Form | Stage A (dev, draws 221–228) | Stage B (test, draws 201–215) |
|---|---|---|
| v6 = R+P+L+FL0.1, the base | FL0.1's stored stage-A readings | FL0.1's stored stage-B readings |
| v7 = v6 + B | read on changed sentences; copied from v6 elsewhere | read on changed sentences; copied from v6 elsewhere |
| v5, v4, official, real, blank | — | stored (FL0.1's read and the fresh baseline), reported beside |

**The base and its verdicts.**
- The base is candidate v6 as adopted by the left-margin freeze read: rule `8eb6f61f…`; stage-A verdict `4d04f895…` (go); stage-B
  verdict `788e74034ef8d37578b848442bfede0953bb4f51641a3251735adc25a32814a2` (adopted, non-inferior).
- The plan refuses unless the stored verdict of its stage is that one, under that rule, not void.
- **No per-sentence v6 reading of the test set has been inspected** by anyone working on the bank. Only the published stage-B
  summaries are known.

## 3. Frozen before stage A

Nothing below changes after stage A starts. Each item is pinned in code and checked by the plan.
- `dm_bank.FILL_PHRASES` and `dm_bank.FILL_HOMOGRAPHS` (`fill_digest` = `69d39f21…`, `dm_v7_read.FILL_SHA256`).
  - The phrase list removes 12 of the bare fill's 210 development uses.
  - **Disclosure:** it was written after looking at the development text's fills, so stage A's coverage is not independent of it.
- The audit list: the 100 bank words candidate v7 fills on the development text, codes W001–W100 (R2
  `renders/dm-bank-audit-2026-12-31/INDEX.json`).
- The bank index `8e8a7c0f…` and the **audited index** made from it (`AUDITED_INDEX_SHA256`, pinned by the addendum of section 9).
- The rule's bars and constants (sections 7–8, 10–11): code constants, never read from a stored file.
- **Stage A's coverage is not evidence** for adoption. The development text was used to choose the audit list and the phrase list.

## 4. Sets, draws and the store guard

| Stage | Set | Captions | Clusters | Changed by B | Draws | Pods |
|---|---|---:|---:|---:|---|---|
| A | `dm70-fresh-v1-dev` `40af85a6…` | 927 | 48 episodes | 180 before the audit (19.4%) | 221–228 (8) | 2 L40S |
| B | `dm70-fresh-v1-test` `e637ff87…` | 2,000 | 230 episodes | counted by the plan at stage B; **refused below 350** | 201–215 (15) | 3 L40S |

**FLEURS is not read for v7.** Its sentences sit in the base's stored rows, and v7's rows there are v6's, copied: the plan computes no v7
words for them and no pod reads them.

The store guard is `dm_v7_read.allowed` (tested):
- **This read's own prefix:** each stage writes only its own, write-once.
- **The left-margin freeze read's prefix:** only the stage's stored inputs, draws, controls, caches and verdict. Stage A never opens
  any stage-B key; stage B opens none of them before this read's stage A says go.
- **The fresh baseline read's prefix** (`round20/fresh-baseline-read/`: the test set's plan with its captions and the per-sentence test
  readings): never in stage A, and in stage B not before stage A's go. Revision 2's guard let it through the fresh baseline's own rule;
  closed and tested in revision 3.
- **The bank's prefix:** `s3/` only.
- **The fresh sets:** stage A opens the dev set's pinned file only; stage B opens the test file (and FLEURS, for the base's stored row
  order) only after stage A's go.
- **No DailyMoth bytes at all:** no mirror, and not the filtered prefix.
- **Everything else** as the fresh baseline's guard allows (with the overrides above): its engine inputs, caches and checkpoints. That
  refuses the protected sets, How2Sign c00/test and every reserve.

**The bank's exemplars come only from training-safe episodes.** Their episodes and broadcast days lie outside the 278 frozen evaluation
episodes, and their captions passed the guarded leak check (`af785489…`, 0 blocked).

**Second use of the test set.** The test set's captions were read once, for FL0.1's decision. That read's v6 numbers are public, but
v7 has never been read. Nothing from that read informed the bank.

## 5. Preconditions (text only; the plan refuses before any reading if one fails)

- **Coverage:** v7 signs more of the reference's content words than v6 on the stage's set, unsigns none in any sentence, and changes
  no planned v6 sign. On dev before the audit: 54.5% → 59.2%.
- **Meaning guard v2:** no sentence loses a critical item v6 carries, misses more, or gains a conflict.
- **T\* timing,** on every changed sentence and every draw:
  - v7's frames are T*'s rule (`meaning_pack_read.form_frames`) on its words under the draw's bank views;
  - v6's words under the same views give v6's stored frames;
  - v7 is not shorter than the official form, and every core meets T*'s floor (`floor_holds`);
  - `timing_floor_cap_read.check_bundle` holds;
  - the plan reports the frames added (mean and maximum) and the length change.
- **v6 reproduced as text:** v6's words and frames recomputed equal the stored base's, sentence by sentence and in order.
- **Pins:** the audited index, `FILL_SHA256`, the base's stored verdict, and RC0 v4, v5 and v6's code-pin sets (177, 185 and 8 files:
  `rc_translate` refuses a changed pin).
- **Stage B only:** at least **350** changed natural sentences (`MIN_CHANGED_B`), otherwise refused.

## 6. Instruments, measures and the reproduction check

**Instruments and measures:**
- **Instrument v1** (`back-translator-kp2d-uwb-ft-v1`): the per-token likelihood of the own caption, of the deranged partner (seed 0,
  within stratum) and of the blank at each form's own length; beam-4 hypotheses for BLEU and content-word recall.
- **Recogniser v2:** own-word and next-caption recall.
- **The six wrist readings.**
- **Differences:** v7 − v6, paired per draw and caption, the mean over draws of the mean over captions. Unchanged captions contribute
  exactly 0.
- **Intervals:** the two-way percentile bootstrap over draws and episodes (`modality_read.resamples` and `twoway`; seed 0; 10,000
  resamples).
- **The changed subset** is the captions whose v7 words are not v6's: text only, fixed by the plan.

**No reading before declaration.** `plan`, `preflight` and `run-draw` refuse unless the rule file is the declared one
(`check_declared` on `DM_DECLARED`) and carries its `Declared YYYY-MM-DD HH:MM UTC` line. The GPU measurement (section 10) is exempt and
reads v6 only: its reader (`read_forms`) refuses any v7 form. Both `plan` and `run-draw` also check RC0 v4's, v5's and v6's code pins
(`mpack_code_misses`, `lmiss_code_misses`, `wfreeze_code_misses`) and the avatar's code digest `5ea19db3…`.

**Preflight** (each pod, before any draw; `DM_PHASE=preflight`, also the first step of `draws`): the declared rule, the pins, the stored
plan made by this code under the declared rule, and the pod's environment equal to the stored base run's for each of its draws.

**The reproduction check** (every draw, both stages, before any v7 reading; tested):
1. **State digests on every changed sentence.** v6 is re-composed on CPU from the stored caches with the stored plan's margin and
   finger filter, and its pre-filter digest must equal the stored one exactly.
2. **A sample of 32 changed sentences per draw.**
   - The sample is chosen by keyed hash, one episode at a time across episodes (`repro_sample`).
   - v6 is re-read on it by v7's own code path and batch size (`timed_vocab_read.read_subsets`, blocks of 32 of the subset).
   - **Likelihoods** (own, deranged, blank) must lie within **1e-3 nats** of the stored readings. That bounds a reproduction error
     reaching the whole-set difference at about 1e-3 × (changed share ≈ 0.2) ≈ **0.0002 nats**, far inside every bar.
   - **Recogniser v2's recalls, the tokens, the frames and the wrist readings** must be identical.
   - **The beam-4 hypotheses** must meet the criteria of section 10. Until the measurement sets them they must be identical
     (`REPRO_MAX_FLIP_SHARE = 0`, no BLEU tolerance).
3. **Environment.**
   - python, torch (with its CUDA build), transformers, tokenizers and the GPU must equal the stored run's.
   - The CUDA and cuDNN versions are recorded beside them; FL0.1's run did not record cuDNN.

**A preflight, reproduction or environment miss refuses that pod** (status 5). The refusal is recorded under the stage's `refused/`
prefix. No v7 reading has been taken, and the draw is re-run on another pod. A draw without a stored control is missing, and the verdict
waits for it. **Void** is reserved for a control miss after v7's readings exist (`control_rows`: another plan by SHA-256, a copied v7 on
a changed sentence, a read v7 on an unchanged one, v7's state equal to v6's, words or frames off the plan).

## 7. Stage A: go or no-go

The thresholds below apply to point estimates of v7 − v6 on the 927 dev captions. Intervals are reported beside them.
- margin ≥ −0.015 nats; sentence-specific margin ≥ −0.015;
- changed subset: margin ≥ −0.05, sentence-specific margin ≥ −0.05;
- spotting ≥ −0.02; BLEU ≥ −0.50;
- each raw wrist difference (pooled, left, right) ≤ +delta (0.01716 / 0.01763 / 0.02031).

**Go** if all of them hold with the preconditions and the reproduction check.
- **No-go** otherwise: stage B does not run, and the bank is closed under this rule.
- **Void** (a control miss after v7's readings): written with no figure, counts as no-go, not retried. A reproduction miss refuses a
  pod and is not void.
- Nothing is adopted at stage A.

## 8. Stage B: the decision

On the 2,000 natural captions, v7 − v6:
- **Primary:** likelihood margin over each form's own blank. Its one-sided 97.5% lower bound must be above **−0.015** nats
  (non-inferiority). A bound above 0 is reported as superiority and decides nothing more.
- **Guards:**
  - sentence-specific margin: lower bound above −0.015;
  - **changed subset, margin: lower bound above −0.05**;
  - **changed subset, sentence-specific margin: lower bound above −0.05**;
  - BLEU: lower bound above −0.50;
  - spotting: `ci95[0]` above −0.02;
  - the **project-wide wrist guard** (`wrist_guard_history.side_rule`, delta = 2.5% of the span's width, raw readings decide).
- **Adopted** if the preconditions, the reproduction check, the primary and every guard hold. The verdict carries the checks, the
  estimand label "seen host, single signer, the host's own exemplars; no DailyMoth-trained reader decides", and the pins.
- **Refused, nothing written:** another rule or code in a draw's control, a draw missing, or stage A not go.
- **Void, written, no figure, not retried:** a control miss after v7's readings.

**Why −0.05 on the changed subset, chosen before any v7 reading** (coordinator, 2026-12-31, on this simulation's first results).
- At −0.04 the two changed guards passed together only 0.64 at truth 0 under the L-confirm calibration (σ 0.24, within-episode share
  0.2, about 390 changed).
- At −0.05 they pass 0.83, and a true harm of −0.04 passes 0.03.
- **In whole-set terms:** −0.05 × about 19.5% changed ≈ **−0.0098** nats, still tighter than L's −0.03 × 944 / 2,216 ≈ −0.0128.

**Report only:**
- content-word recall of v1's output, on all captions and on the bank-signed words, split by whether v1 can write the word;
- each measure on the changed subset;
- official, v4 and v5 beside;
- real-reference similarity;
- the flagged homographs and names;
- the frames v7 adds.

## 9. The signer audit (before stage A)

- **What the auditor sees.** For each of the 100 words of the audit list, a side-by-side clip: the medoid exemplar on the RC0 avatar
  (code digest `5ea19db3…`, Blender 5.3.0, RC0's finger filter) and the source span of the real recording, then the recording with
  one second of context and the span framed.
  - The package is `reviewer_package/bank_audit/`; the renders are in R2 under `renders/dm-bank-audit-2026-12-31/` with `INDEX.json`.
  - **The auditor sees no reader output, score or ranking.**
  - The renders show the medoids before the layout conform and the hold (section 2). Q2 describes those renders, not v7's composed
    form, and decides nothing. The hold changes 29 of the 100 audited medoids, mostly the non-dominant hand's fingers; of the four
    words whose avatar renders failed the arm check, only W046 is among them.
  - Codes follow a keyed hash of the word.
- **Question 1 decides:** is the recording's span the sign for the English word in its caption sense? (yes / no / unsure)
  - **'No' and 'unsure' are removed.**
  - **The engaged auditors are committed before any sheet is returned:** `dm_bank_audit.ENGAGED_AUDITORS = ("R01",)`, the project's
    existing pilot rater. `apply` refuses any auditor list other than the committed one. Adding an auditor needs a commit made
    before that auditor's sheet is returned, and the addendum must list exactly the committed codes.
  - **Every sheet from every engaged auditor is applied.** `dm_bank_audit.py apply
    --auditors <codes>` refuses a missing or extra sheet, a sheet carrying two auditor codes, a sheet that does not answer exactly
    W001–W100, or a code whose word differs from the pinned selection (`selection.json` `54a27a88…`). Answers are keyed by code, not by
    English word. A word is kept only if every auditor answers yes.
  - `names.json` (`371391a8…`) and `selection.json` are read at their pinned SHA-256.
  - W035, W046, W093 and W096, whose avatar renders failed the renderer's arm check, are marked on the sheet "judge Q1 on the recording
    only". The current package zip is `fcd5b08c…`; zips `f9e56466…` and `3800de8a…` are superseded.
- **Names.** A bank word written with a capital in at least half of its mid-caption uses in the training-safe captions is a name or
  an acronym (`dm_bank_audit.name_lemmas`).
  - That is 172 of the 533 words (R2 `renders/dm-bank-audit-2026-12-31/names.json`), and 21 of them are on the audit list, flagged.
  - A name the audit has not confirmed is removed from the index, never filled silently. That removes the other 151.
  - **Its coverage cost.** The flag also catches common words that the captions capitalise as titles or proper uses: *president*,
    *national*, *news*, *minister*, *secretary*, *senator*, *republican*, *house*, *supreme*, *university*, the months and weekdays,
    *navy*, *ocean*, *coast* and others (90 of the 172 are in the content-word lexicon).
    - On the development text the cost is 0, because every dev-used name is on the audit list (198 uses either way).
    - Had none of them been audited, v7 would lose 40 of its 198 dev uses (158; 147 sentences changed instead of 180), about 1.0
      content-word point. That is the proxy for the test set, whose unaudited flagged words are not filled.
- **The 20% rule.** If more than 20% of the audited words are no or unsure, **the read does not run**: that share estimates the error
  rate of the 433 unaudited words.
- **The addendum.** The audited index is `dm_bank_audit.audited_index` applied to the answers. Its SHA-256 is pinned by an addendum to
  this rule that changes nothing else (`AUDITED_INDEX_SHA256`). Both stages read that one index.

## 10. Before declaration: the dry runs

1. **Dev dry run (Mac, text only, counts only):** `dm_v7_read.py --stage A dry-run`. It runs the plan's preconditions with the audited
   index and gives the changed count and the reads per draw. It never opens the test set.
2. **GPU reproduction measurement (one L40S, dev draw 221 only, never the test set):** `DM_STAGE=A DM_PHASE=measure`, about $1–2.
   - It re-composes v6 on every changed dev sentence (digests).
   - It re-reads the draw's 32-sentence sample by v7's subset-block path.
   - It sets those readings against the stored whole-set-block reads: likelihood differences, the beam-hypothesis flip rate,
     per-sentence and corpus BLEU change, recogniser v2 and wrist identity, and the environment.
   - It measures only. **From it, before declaration, this rule states the beam criteria:**
     - with no flips, identical hypotheses stay required;
     - if flips occur, 'identical' is replaced by a maximum flip share and a tolerance on the sample's corpus-BLEU difference, both
       written here (`REPRO_MAX_FLIP_SHARE`, `REPRO_BLEU_TOLERANCE`);
     - the likelihood tolerance stays 1e-3.

## 11. Power (`reports/dm_v7_power.json`; ≥ 2,000 replicates × 2,000 resamples per scenario, 200 × 10,000 to confirm)

**Calibration** (`reports/dm_v7_power_calibration.json`): the stored L-confirm read, R+P+L − R+P on its 944 changed sentences, 32 draws.
L also adds signs to unmatched tokens.

| Quantity | Value |
|---|---|
| Draw-averaged sigma, margin / specific | 0.2215 / 0.242 |
| Within-sentence variance across draws | 0.033 |
| Draw-mean spread | 0.0107 |
| Video share | about 0 (specific 0.11) |
| Correlations, sentence / within / draw | 0.53 / 0.67 / 0.77 |
| Two-way SE, stored | 0.00762 |
| Two-way SE, the model at L-confirm's structure | 0.00754 |

**Stage B at about 390 changed captions, within-episode share 0.2** (joint = both changed guards pass):

| True change on changed captions | sigma 0.24: primary | changed margin | changed specific | joint | sigma 0.36: joint |
|---:|---:|---:|---:|---:|---:|
| +0.11 (L's effect) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| +0.02 | 1.00 | 1.00 | 0.99 | 0.99 | 0.77 |
| 0 | 1.00 | 0.92 | 0.88 | **0.83** | 0.42 |
| −0.01 | 0.99 | 0.78 | 0.69 | 0.61 | 0.26 |
| −0.02 | 0.97 | 0.54 | 0.48 | 0.35 | 0.12 |
| −0.03 | 0.88 | 0.28 | 0.22 | 0.13 | 0.05 |
| −0.04 | 0.70 | 0.10 | 0.08 | **0.03** | 0.02 |
| −0.05 (the bar) | 0.45 | 0.025 | 0.03 | 0.007 | 0.006 |

**Minimum changed count.** The joint pass at truth 0 (sigma 0.24, share 0.2) is:

| Changed sentences | 200 | 250 | 300 | **350** | 400 | 450 | 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint pass | 0.58 | 0.65 | 0.75 | **0.81** | 0.85 | 0.87 | 0.90 |

350 is the smallest count that reaches 0.80. With share 0.5, or sigma 0.36, no count up to 500 does: 0.78 and 0.54 at 500.

**Stage A's go at truth 0:** 0.96 (sigma 0.24, share 0.2), 0.84 (sigma 0.36). It falls to 0.82 / 0.66 / 0.51 at −0.02 / −0.03 / −0.04.

**Through both stages** (400 changed, share 0.2):

| Truth | sigma 0.24 | sigma 0.36 |
|---|---:|---:|
| 0 | 0.82 | 0.37 |
| −0.02 | 0.29 | — |
| −0.04 | 0.018 | — |

**Not modelled:** BLEU, spotting and the wrist guard. On every earlier word-changing read they passed with probability ≥ 0.89 at
truth 0.

**No exemplar-rotation term.** v7 composes the medoid in every draw, so the only draw-to-draw variation is the generator's on v6's words,
as in L-confirm's calibration, whose added signs were also fixed per draw by their caches. The model needs no extra term for it.

**The most likely failure mode is "not adopted under high episode clustering".** At a within-episode share of 0.5 the joint changed
guards pass 0.70 at truth 0 (400 changed, sigma 0.24); at sigma 0.36, 0.31 (share 0.5) to 0.42 (share 0.2). A harmless bank then fails
on width, not on harm. L-confirm's analogue showed a video share of about 0 (specific 0.11), which is why the operating point above is
quoted at 0.2.

## 12. Compute and cost (L40S $1.09/h; 1.8–2.6 s per caption-form read)

| Step | Work | Pods | Cost |
|---|---|---|---:|
| GPU reproduction measurement | 1 draw, about 210 composes, 32 reads | 1 L40S, < 1 h | $1–2 |
| Stage A | 180 changed × 8 draws plus 32 × 8 reproduction reads | 2 L40S, about 1.2 h | $2.5–3.5 |
| Stage B | ≥ 350 (about 390) changed × 15 draws plus 32 × 15 reproduction reads (FLEURS not read) | 3 L40S, about 2.5 h, $3.27/h | $5–8 |
| Plans and verdicts | CPU | — | < $0.5 |
| **Total** | | | **about $9–14** |

Re-reading every form as FL0.1 did would cost about $130–170 and adds nothing the reproduction check does not secure.

## 13. Launch (after the declaration only)

```
bash make_bundle_at.sh <c> code-dm7-<c>.tgz
# the measurement (before declaration, section 10): BUNDLE=... GPU_STRICT=1 GPU="NVIDIA L40S" bash run_job_pod.sh dm7-measure "DM_STAGE=A DM_PHASE=measure bash runpod/fleet/dm_v7_read.sh"
BUNDLE=code-dm7-<c>.tgz CPU=8 DISK=50 bash run_job_pod.sh dm7a-plan "DM_STAGE=A DM_PHASE=plan DM_DECLARED=<sha256> bash runpod/fleet/dm_v7_read.sh"
# each draws pod runs its preflight first (DM_PHASE=preflight runs it alone); status 5 = refused on that pod: re-run its draws on another pod
for p in 0 1; do BUNDLE=code-dm7-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=100 DCS="SECURE:" bash run_job_pod.sh dm7a-p$p "DM_STAGE=A DM_PHASE=draws DM_POD=$p DM_DECLARED=<sha256> bash runpod/fleet/dm_v7_read.sh" & done; wait
BUNDLE=code-dm7-<c>.tgz CPU=8 DISK=50 bash run_job_pod.sh dm7a-verdict "DM_STAGE=A DM_PHASE=verdict DM_DECLARED=<sha256> bash runpod/fleet/dm_v7_read.sh"
BUNDLE=code-dm7-<c>.tgz CPU=8 DISK=50 bash run_job_pod.sh dm7b-plan "DM_STAGE=B DM_PHASE=plan DM_DECLARED=<sha256> bash runpod/fleet/dm_v7_read.sh"
for p in 0 1 2; do BUNDLE=code-dm7-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=100 DCS="SECURE:" bash run_job_pod.sh dm7b-p$p "DM_STAGE=B DM_PHASE=draws DM_POD=$p DM_DECLARED=<sha256> bash runpod/fleet/dm_v7_read.sh" & done; wait
BUNDLE=code-dm7-<c>.tgz CPU=8 DISK=50 bash run_job_pod.sh dm7b-verdict "DM_STAGE=B DM_PHASE=verdict DM_DECLARED=<sha256> bash runpod/fleet/dm_v7_read.sh"
```

**Keys:** `acquisition/2026-10-17-v1/youtube-asl-v1/round20/dm-v7-read/stage-a/` and `/stage-b/` (`inputs/plan.json`,
`draws/draw<k>/`, `refused/`, `dry-run/`, `logs/`, `verdict.json`).

**The frozen code** is `provenance.code_digest` over every `scripts/*.py` and `signtranslator/**/*.py` file, plus these files:
- the left-margin freeze read's extra files (the fresh baseline's job and rule, the v4/v5 configurations, the concept map, the ledger,
  `scripts/dm70_fresh_set.py`, the wrist job and rule, `scripts/wrist_comp/engine.py` and `stage_guard.py`, `fresh_baseline_read.py`,
  `fresh_baseline.sh`);
- this job and this rule;
- `configs/rc0/candidate_v6.json` and its code pins, the v5 and v4 code pins, and `candidate_v7_dm.json`.

That digest covers:
- the reader-loading code (`score_back_translation`, `validate_sign_recognizer`, `sentence_word_spotting`, `stacked_read`,
  `timed_vocab_read`);
- the bootstrap (`modality_read`, `w5_variant_verdict`) and the seed (0);
- the wrist-freeze engine.

## 14. Selection history and limits (stated before any read)

- **What was seen of the development set:** text only. That is the coverage, the audit list and the fills that led to `FILL_PHRASES`.
  No instrument has read v7 anywhere.
- **What chose the bank's words:** training-safe captions and motion only. That is Tier B's declared rule (`1231d0f2…`), its bank-dev
  verdict, the gate and the leak check.
  - The spotter's ASLLRP precision is low (0.18 at IoU 0.5).
  - The audit covers the words used on dev, and the 20% rule bounds the rest.
- **The test set is read for a second decision** (section 4).
- **One host.** No unseen signer is read for v7 (FLEURS is not read); the bank's words are this host's forms.
- **Automatic readers only,** and they cannot show the benefit (section 1).
