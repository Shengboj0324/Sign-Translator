# Clean retrain stage 1: the stop/go rule for the release-clean tokenizer

Declared 2027-01-01 11:26 UTC, after three independent reviews (section 9; the third, of 0c6d6ae: GO to declare). Written at 6bf51ce (10:29 UTC); revised at 5d21df4 (11:12) and 0c6d6ae (11:24) after the first two reviews, and at declaration (times from the commits and the clock; reviewers' own time stamps are not used).

**What it decides.** Whether a motion tokenizer trained only on release-clean data (no YouTube-ASL, which is 151.2 of d2's 190.3 training hours) keeps real signing as readable as d2 does. GO means stage 2 (the clean prior) may be planned on it. STOP means the clean path does not continue as planned. Release of any weights still waits on the lawyer review; this rule decides nothing about release.

Code: `scripts/clean_tok_check.py` (`decide` is the rule; its constants are the limits below), `runpod/fleet/clean_tok_s1.sh` (the job), `scripts/build_clean_tok_mix.py` (the data), `scripts/clean_tok_power.py` (section 5). Report: `reports/clean_retrain_stage1.md`.

## 1. Arms

| | d2 (comparator) | T-c (candidate) |
|---|---|---|
| Checkpoint | `training-runs/tokens-rvq-d0b-r3d-d2/checkpoints/step-00005000.pt`, SHA-256 `021ee00a…08de` (pinned in `s2_lib`) | the best checkpoint (`best.json`) of run `tokens-rvq-clean-s1-d2c`, SHA recorded by the job |
| Stage A | s8: `round3c-mixed-v1`, from scratch, 40,000 steps, lr 3e-4, warmup 1,000, patience 5 | s8c: same arguments on `clean-tok-core-v1` |
| Stage B | d2: init s8 step 34000, lr 1.5e-4 cosine over 60,000, warmup 500, patience 10, codebooks follow lr, head velocity 0.3, How2Sign ×2 | d2c: same arguments, init s8c's best checkpoint |
| Data | `round3c-mixed-v1` (`004bf659…`): YouTube-ASL 151.2 h, How2Sign c02+c04 33.9 h, ASLLVD 3.29 h, ASLLRP plans 1.91 h | `clean-tok-core-v1` (`22a79baa…`): How2Sign c02 33.37 h, ASLLVD 3.29 h, RIT 2.74 h, ASLLRP plans 1.91 h (41.31 h, 30,048 records) |
| Checkpoint selection | validation loss on 2,048 How2Sign val clips (c01/c03/c05) | validation loss on How2Sign c04 (344 clips, signer 4) |
| Config SHA-256 | s8 `504361cc…`, d2 `26315a1b…` | must equal s8's and d2's (checked on the Mac before launch: equal) |

**Only the data changes.** The architecture, losses and every optimiser argument are d2's and s8's (the config hashes are equal). Three deliberate differences, all data:
1. YouTube-ASL is removed (the point of the exercise).
2. RIT citation signs (ASLLRP / DAI 2, 10 train signers) are added: clean data the plan's clean core includes.
3. How2Sign c04 moves from training to checkpoint selection, and c01/c03/c05 are not read at all during training. The house rule is c02 train-only, c04 for gates and selection only; d2 predates that rule.

What else necessarily differs, disclosed:
- **Sampling mix.** With How2Sign at weight 2 (d2's argument), T-c's draws are about 75% How2Sign, 11% RIT, 11% ASLLVD and 3% ASLLRP plans. The same weight meant about 25% How2Sign in d2's mix.
- **Epochs.** s8c's 40,000 steps are about 85 passes over the 30,048 training clips; s8's were about 21 over 124,421.
- **Signers.** How2Sign training is two signers (5 and 8); the ASLLRP corpora add 18 distinct performers.
- **Selection set.** 344 clips of one signer (c04) select T-c's checkpoints, so early stopping may come at a different step than s8's 34,000 and d2's 5,000.
- **Code.** The trainer is a newer revision than the one that trained d2. Every change since then on the tokenizer path is opt-in or off by default, and the config hashes are equal.
- **Workers.** DataLoader workers are 10 in both stages (s8 used 6); this changes no argument of the model or the loss.
- **Gaze.** T-c trains the `left_gaze` / `right_gaze` channels, as d2 does. They come from a calibration on MPIIFaceGaze (CC BY-NC-SA 4.0), so T-c is release-clean only under the intended CC BY-NC-SA weights licence. Under the CC BY-NC fallback, the gaze channels would have to be dropped, which needs a retrain.

The read checks the recorded arguments of both stages against this table (`clean_tok_check.S8C_ARGS`, `D2C_ARGS`), and that d2c started from s8c's best checkpoint with that checkpoint's SHA-256.

## 2. Sets and instruments

- **Sentences:** D20-free, `acquisition/2026-10-17-v1/youtube-asl-v1/round20/release-audit/d20-free.json`, SHA-256 `44bdb083…8b50`, 240 How2Sign val clips (c01 105, c03 107, c05 28), loaded through `round20_lib.load_sentence_set` against `round10-mixed-v1` (`ccfd10b8…`). No training of either arm read them. d2's checkpoint selection read 159 of them (section 6).
- **Forms:** `real` (as stored), `blank` (`evaluate_text_to_motion.blanked`), `rt_d2` and `rt_clean`. Both round trips take the same input: the clip with each joint's untracked frames holding its nearest tracked value (`tok_v1.nearest_input`, built once with d2's config), through the encoder, all 8 residual stages and the decoder, with no decoder gains (`tok_probes.decoded_form("round_trip", …)`: `tok_v1`'s `rt_nearest`).
- **Instrument v1:** `back-translator-kp2d-uwb-ft-v1`, SHA-256 `2e3ded3f…`, beam 4, and the teacher-forced token-mean NLL of each clip's own reference (`s2_lib.Reader`).
- **Words:** `round10-mixed-v1`'s ASLLVD val and RIT val clips whose Sign Bank gloss maps to exactly one class of recogniser v2 through the exact entries of `asl-citizen-gloss-map.json` (`db98b591…`): 411 ASLLVD + 141 RIT = 552 clips, one held-out signer per corpus. Forms `real`, `rt_d2`, `rt_clean` by `tokenizer_recognisability_check.round_trip` (reconstruction on observed frames, neutral fill elsewhere, no gains).
- **Instrument v2:** `sign-recognizer-v2` step 27000, SHA-256 `a126bf42…82fb` (checked by the read), top-5.
- **Channels:** `tokenizer_domain_check.channel_errors` per trained channel, for each tokenizer, on D20-free's stored states and on the 552 word clips' real states (the ASLLRP domain).

## 3. Void conditions (the read says nothing; section 7)

1. **Canary:** `real`, `blank` and `rt_d2` on the 240 clips must reproduce the stored tok-probes-v1 reads (`form-real.json` `498dcb55…`, `form-blank.json` `12aeebc3…`, `form-rt_nearest.json` `4577be5a…`): identical hypotheses on ≥ 98% of clips and mean |ΔNLL| ≤ 0.001 nats, each.
2. **Pins:** T-c's run and its init run are `--release-clean` runs on `clean-tok-core-v1`; T-c's config hash is d2's and its parent's is s8's; both runs recorded exactly the arguments of section 1; d2c's init checkpoint is s8c's `best.json` checkpoint with its SHA-256; T-c is its run's `best.json` checkpoint; v2 is the pinned checkpoint.
3. **Instrument sanity:** `real` over `blank` on v1 has a 95% bootstrap lower bound above 0.
4. **Counts and values:** exactly 240 sentences; exactly 411 ASLLVD and 141 RIT word clips (at least 500 in all); every per-clip field of equal length; every NLL finite; every trained channel has a finite error for both arms, with d2's above 0; any malformed field voids the read.
5. **Code:** the verdict is computed only by the code that made the read (equal code digests, which include this file and the job).

## 4. The rule

Per clip i, the likelihood margin of a form is NLL(blank)ᵢ − NLL(form)ᵢ. The primary statistic is its paired difference dᵢ = margin(rt_clean)ᵢ − margin(rt_d2)ᵢ = NLL(rt_d2)ᵢ − NLL(rt_clean)ᵢ.

| # | Condition | Statistic | Passes when |
|---|---|---|---|
| P | **Likelihood (primary)** | mean of dᵢ over the 240 clips; 95% intervals by the percentile bootstrap over clips (10,000 resamples, seed 0) and by Student's t (239 df) | **both** lower bounds **> −0.024 nats** |
| G1 | BLEU guard | corpus BLEU(rt_clean) − BLEU(rt_d2) (`s0_metrics` BLEU; paired bootstrap interval reported) | point estimate **≥ −0.50** |
| G2 | Words guard | v2 top-5 (rt_clean) − top-5 (rt_d2), on ASLLVD's 411 words **and** on all 552 | both point estimates **≥ −0.05** |
| G3 | Channel guard, How2Sign | error(T-c) / error(d2) for every trained channel on D20-free | every ratio **≤ 1.4** |
| G4 | Channel guard, ASLLRP domain | error(T-c) / error(d2) for every channel on ASLLVD's 411 word clips (RIT's reported) | every ratio **≤ 1.4** |

**Outcomes.**
- **GO:** not void, and P, G1, G2, G3 and G4 all pass.
- **STOP:** not void, and any condition fails. When every point estimate is ≥ 0 and G3 and G4 pass but a bound misses, the verdict also says `direction_only` (still STOP; never on a void read).
- **VOID:** any condition of section 3.

**Why these limits.**
- −0.024 nats is the plan's gate T (clean-retrain plan section 5) and the release audit's margin: half of the selector's measured best-of-16 gain (+0.048). On D20-free, d2's round trip sits 0.110 nats below real (+0.193 against +0.304 over blank), so the margin allows T-c to lose at most about a fifth of the round trip's own cost.
- −0.50 BLEU is the plan's and W5's BLEU margin. At 240 sentences BLEU's interval is about ±0.6, so it is a point-estimate guard against a clear loss, not a non-inferiority test.
- −0.05 top-5 is the plan's recognisability margin. It applies to ASLLVD alone as well as pooled, because T-c trained on RIT and d2 did not: RIT gains must not hide an ASLLVD loss (review finding 5).
- **G3 and G4 replace the plan's gate T(b)**, declared here as a change. The plan asked for an ASLLRP-domain blink ratio within [0.8, 1.25], after a How2Sign-only tokenizer encoded ASLLRP blinks 1.91× worse than How2Sign's (round 3's domain check, whose 1.5 limit was on one tokenizer's corpus-to-corpus ratio). Here the question is T-c against d2 on the same clips, for every channel, on How2Sign (G3) and on ASLLVD (G4; RIT is left out of the guard because T-c trained on RIT and d2 did not, so RIT gains must not hide an ASLLVD loss). The plan's lower limit 0.8 is dropped: a smaller error is not a failure.
- **Why 1.4 (calibrated before declaring, from stored reports only).** The round-3c/3d domain-check reports hold per-channel How2Sign-val and ASLLVD errors (300 clips each) of sibling tokenizers. Ratios between them, over all 10 channels and both domains:
  - equivalent recipes (d4/d3, the same recipe plus a rarely active spike guard; d2/d1, one sampling weight apart; s8v9/s8v8): 0.87–1.11;
  - a different but accepted recipe (d3, from scratch, against d2, warm-started; both passed round 3d): 0.77–1.25;
  - clearly degraded or changed configurations: c1024 (4 stages) against s8, blink 1.99, face 1.73, head translation 2.25 (ASLLVD 1.59–1.84); d2 against s8 (the added head-velocity loss), head rotation 1.88 and 2.50.
  - near the limit (third review): s6 against s8 (6 against 8 stages), face 1.40 on How2Sign and 1.35 on ASLLVD (s6's blink is 1.56); and between the two accepted tokenizers d2 and s8, outside the head channels the loss targets, ASLLVD blink 1.36 and How2Sign root translation 1.38. So 1.4 is close to ratios seen between accepted tokenizers, and a T-c that differs from d2 as much as d2 differs from s8 could pass or fail G3/G4 on one channel.
  So 1.25 would sit at the edge of ordinary run-to-run and recipe variation, and 1.4 lies between the largest accepted-peer ratio (1.25) and the smallest clear degradation (about 1.6). The errors are means over fixed clips, so a re-read of the same checkpoint reproduces them; what moves them is training (data, seed), which is what this calibration spans. No instrument reads the face, blink, gaze or head, so G3 and G4 are their only checks. T-c's own corpus-to-corpus ratios are reported beside d2's.

**Report only (never decides):** per-signer-group means of dᵢ; chrF; top-1; words by corpus; code usage and perplexity per part and stage; wrist speed and spread; hand statistics against real; margins of every form over blank.

## 5. Power (simulated before any clean tokenizer exists)

`scripts/clean_tok_power.py` → `reports/clean_retrain_stage1_power.json`. The noise of dᵢ for a retrained tokenizer is unknown. The nearest stored analogues are D20 reads of d2 variants against d2's own round trip (tok-probes B4/B5) and, as the widest case, real against the round trip. Each gives a per-clip difference vector on D20-free, which the simulation centres, shifts by a true difference, resamples (240 clips, 1,000 simulations) and judges with the rule's own statistics.

P(P passes) by the true mean difference:

| Analogue (SD of dᵢ) | +0.012 | 0 | −0.012 | **−0.024** | −0.036 |
|---|---:|---:|---:|---:|---:|
| k512, k256, k1024, fsq10, no-quantiser (0.042–0.047) | 1.00 | 1.00 | 0.97–0.99 | 0.017–0.030 | 0.00 |
| q_body4, h8b4f2 (0.102–0.105) | 1.00 | 0.93–0.95 | 0.43–0.44 | 0.026–0.035 | 0.00 |
| real vs round trip (0.183) | 0.87 | 0.53 | 0.17 | 0.017 | 0.001 |

- At the margin (−0.024) the false-GO rate of P is 1.7–3.5% in every analogue.
- At no true difference, P passes 93–100% of the time when the SD is ≤ 0.105, but only 53% at 0.183. A noisier tokenizer therefore stops more often even when it is equal to d2; a STOP with a point estimate near 0 is reported as such.
- G1 passes 89–98% at a true BLEU difference of 0, about 50% at −0.50 and 1–8% at −1.00 (BLEU SD 0.23–0.38).
- G2 (552 words, 10–30% discordant pairs) passes 98–100% at 0, about 49% at −0.05 and ≤ 1.2% at −0.10.
- At the margin the false-GO rate of P is up to 3.5% in these simulations, above the nominal 2.5% of a one-sided 95% bound; the rule keeps the margin as declared and states this.
- Jointly, with every true difference 0 and the dᵢ SD near 0.1, P(GO) ≈ 0.85–0.9 from P, G1 and G2 (worked out by hand, taken as independent). G3 and G4 are not simulated: by the calibration in section 4, an equivalent-recipe tokenizer stays within 1.11 and an accepted different one within 1.25, so they would lower this only for a tokenizer that is clearly worse on some channel.
- Every analogue shares d2's encoder, so none measures the spread of a fully retrained tokenizer; the widest row is the nearest guide to a very different one.

## 6. Biases, declared

- **Against T-c:** v1's parent was trained on UWB YouTube-ASL keypoints, so v1 may favour a YouTube-trained tokenizer. d2's checkpoint was selected on How2Sign val loss over 2,048 clips that include 159 of the 240 (reconstruction loss only). The 240 are from signers neither tokenizer trained on, but d2 trained on c04's signer 4 and T-c did not.
- **v1 has seen 133 of the 240 clips.** v1's fine-tuning list holds every c01 and c05 clip of D20 (105 + 28 here), and its selection pool holds c03 (docs/NEXT_PHASE_PLAN.md, "v1 trained on part of its own evaluation sets", 2026-11-02). So real's +0.304 over blank, and both round trips' margins, are partly v1's memory of these sentences. The comparison is paired, so memory affects both arms alike only if both round trips keep what v1 remembers equally. The verdict reports dᵢ separately on the 133 (c01 + c05) and on the 107 (c03) as the contamination split (report only).
- **For T-c:** T-c trained on RIT train signers and d2 never saw RIT, so RIT val words (a held-out signer) may favour T-c in G2; G2 is reported by corpus.
- **v2** was trained on ASL Citizen and ASLLVD train clips (not val), so it shares ASLLVD train signers with both arms.
- **The word read** covers two held-out signers only (one per corpus).
- **D20-free** is a development set read many times for generator decisions; this is its first tokenizer read. No generator output is read here.
- **No gains:** both arms are read without decoder gains, as the stored round-trip reads were. Gains are refitted for T-c in stage 2 if GO.

## 7. Procedure and bounds

1. The smoke job (`S1_SMOKE=1`: 200 + 200 steps into fresh timestamped runs, a 16-clip c02-train read and a smoke verdict) must finish on the declaring commit's code before the real job starts. A smoke read is never a verdict.
2. The real job runs once from a bundle frozen at the declaring commit (`BUNDLE=`, never `POD=`): s8c, then d2c, then the read and the verdict, all write-once under `acquisition/2026-10-17-v1/derived/clean-retrain-s1/check/`. Each finished training stage writes `stage-A.json` / `stage-B.json` (its best key and SHA-256, write-once, retried); a stage whose run finished (its uploaded log ends in an early stop or its last step) but lost its marker is marked from its `best.json`, never resumed, and such a mark is recorded as a deviation (its `best.json` could be older than the true best if the trainer died while uploading); and the job never re-enters a finished stage. Each read attempt writes to its own local folder. Nothing inside the code digest (this file, the job, `scripts/*.py`, `signtranslator/`) may change between the declaring commit and the real job's bundle; a later verdict rerun needs that checkout.
3. **Cost and time bound:** one L40S (secure, $1.09/h). Expected ≈ 6 pod-hours (≈ $6.5; s8's 39k steps took 4.65 h, d2's 15k steps 0.78 h). Timeouts: stage A 7 h, stage B 4 h, read 90 min, verdict 20 min, so at most ≈ 13 h (≈ $14). **A timeout is final:** the job writes `timeout-<stage>-<run>.json`, ends with no verdict, and any relaunch refuses to start while such a marker exists; the stage is reported as failed.
4. **No second chance for T-c:** T-c is not retrained, re-selected or re-read to pass. Limits never change after the read.
5. **A crash during the read** (not a timeout) reruns the read only, on the checkpoint recorded in `stage-B.json`. A VOID read may be repeated once, on the same checkpoint, only after its cause is found and fixed in code that is reviewed; the fix and its cause are recorded.
6. **A pod loss or crash during training** (not a timeout) may be rerun from the same bundle. The trainer resumes from its newest checkpoint with a fresh early-stopping count, so a resumed stage can stop later than an uninterrupted one would have; the rerun and this are recorded.

## 8. After the verdict

- **GO:** recommend stage 2: refit the decoder gains for T-c on How2Sign c02 train (CPU), list T-c in `RELEASE_CLEAN_TOKENIZERS` after review, then the clean prior P0 under its own declared gate (plan section 5, gate P).
- **STOP:** the clean prior is not trained on T-c. The options named by the plan: T-c+ with more clean hand and selfie data (asl-signs after gate A0, PopSign), a longer s8c, or the owner's tier-B licence decision (CC BY-NC-SA admitting Sem-Lex and MySign). Each needs its own evidence first.
- **In both cases** the verdict, the read and every number go to `reports/clean_retrain_stage1.md`, the project sheet and memory.

## 9. Independent review (2027-01-01, of commit 6bf51ce, returned about 10:40 UTC): GO WITH FIXES; every finding applied

1. **Blocking: the read called `tok_v1.load_reader`, which does not exist** (it is `tok_probes.load_reader`). Fixed; a test now checks that every `L.`, `P.` and `T1.` name the read uses exists.
2. **Blocking: a rerun could move T-c.** A rerun re-entered finished stages, and a resumed early-stopped run trains on. Fixed with write-once stage markers (section 7.2) and the rerun rules of 7.3, 7.5 and 7.6.
3. **Blocking: G3 was mis-justified and dropped the plan's gate T(b).** Replaced by G3 and G4 on both domains (section 4; the limit was later set to 1.4 by calibration, second review B3).
4. **Blocking: v1's contamination of 133 of the 240 was not disclosed.** Disclosed in section 6, with the contamination split reported.
5. **Blocking: RIT gains could hide an ASLLVD loss in G2.** G2 now applies to ASLLVD alone as well as pooled.
6. Gaze trained: disclosed (section 1).
7. The other differences (sampling mix, epochs, signers, selection set, code revision): disclosed (section 1).
8. The pins now check both stages' recorded arguments and d2c's init checkpoint and SHA.
9. `decide`'s edge cases (missing or non-finite channel errors, non-finite NLL, `direction_only` on a void read) are defined: void, and never `direction_only`.
10. The verdict records the code digest and refuses a read made by other code.
11. The job refuses an empty best key or SHA.
12. Smoke runs get fresh timestamped names.
13. The trainer guard also refuses non-How2Sign records outside `train`.
14. The power section states how the joint P(GO) is worked out, and the false-GO rate up to 3.5%.

**Second review (2027-01-01, of 5d21df4, between 11:12 and 11:24 UTC): GO WITH FIXES; every finding applied.**
- **B1** the GO line now names G4.
- **B2** G4 reads ASLLVD's word clips only; RIT's channel ratios are reported.
- **B3** the channel limit is calibrated on stored sibling tokenizers (section 4) and set to 1.4 instead of 1.25; the "no sampling noise" sentence is corrected; the power section says how G3 and G4 relate to P(GO).
- **N1** markers are retried, and a finished run without its marker is marked, not resumed. **N2** timeouts leave a marker that blocks any relaunch. **N3** keys read from markers must be non-empty. **N4** each read attempt has its own folder. **N5** malformed reads, wrong per-corpus word counts and length mismatches are void. **N6** the smoke job on the declaring commit remains the end-to-end test of the read, and it must pass before the real job starts.
- Section 7.2 now says nothing in the code digest may change between the declaring commit and the real bundle.

**Third review (2027-01-01, of 0c6d6ae, returned at about 11:26 UTC): GO to declare**, no blocking item. Its two text notes are applied above (the near-limit calibration pairs in section 4; a marker made from a finished run is a recorded deviation, section 7.2). Its third note stands as the procedure: the smoke job on the declaring commit is the end-to-end test of read and verdict, and the real job starts only after it passes.

