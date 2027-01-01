# Clean retrain stage 1: the stop/go rule for the release-clean tokenizer

Status: written 2027-01-01 10:30 UTC; not declared until the independent review below is answered.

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

DataLoader workers are 10 in both stages (s8 used 6); this changes no argument of the model or the loss.

## 2. Sets and instruments

- **Sentences:** D20-free, `acquisition/2026-10-17-v1/youtube-asl-v1/round20/release-audit/d20-free.json`, SHA-256 `44bdb083…8b50`, 240 How2Sign val clips (c01 105, c03 107, c05 28), loaded through `round20_lib.load_sentence_set` against `round10-mixed-v1` (`ccfd10b8…`). No training of either arm read them. d2's checkpoint selection read 159 of them (section 6).
- **Forms:** `real` (as stored), `blank` (`evaluate_text_to_motion.blanked`), `rt_d2` and `rt_clean`. Both round trips take the same input: the clip with each joint's untracked frames holding its nearest tracked value (`tok_v1.nearest_input`, built once with d2's config), through the encoder, all 8 residual stages and the decoder, with no decoder gains (`tok_probes.decoded_form("round_trip", …)`: `tok_v1`'s `rt_nearest`).
- **Instrument v1:** `back-translator-kp2d-uwb-ft-v1`, SHA-256 `2e3ded3f…`, beam 4, and the teacher-forced token-mean NLL of each clip's own reference (`s2_lib.Reader`).
- **Words:** `round10-mixed-v1`'s ASLLVD val and RIT val clips whose Sign Bank gloss maps to exactly one class of recogniser v2 through the exact entries of `asl-citizen-gloss-map.json` (`db98b591…`): 411 ASLLVD + 141 RIT = 552 clips, one held-out signer per corpus. Forms `real`, `rt_d2`, `rt_clean` by `tokenizer_recognisability_check.round_trip` (reconstruction on observed frames, neutral fill elsewhere, no gains).
- **Instrument v2:** `sign-recognizer-v2` step 27000, SHA-256 `a126bf42…82fb` (checked by the read), top-5.
- **Channels:** `tokenizer_domain_check.channel_errors` on D20-free's stored states, per trained channel, for each tokenizer.

## 3. Void conditions (the read says nothing; section 7)

1. **Canary:** `real`, `blank` and `rt_d2` on the 240 clips must reproduce the stored tok-probes-v1 reads (`form-real.json` `498dcb55…`, `form-blank.json` `12aeebc3…`, `form-rt_nearest.json` `4577be5a…`): identical hypotheses on ≥ 98% of clips and mean |ΔNLL| ≤ 0.001 nats, each.
2. **Pins:** T-c's run and its init run are `--release-clean` runs on `clean-tok-core-v1`; T-c's config hash is d2's and its parent's is s8's; T-c is its run's `best.json` checkpoint; v2 is the pinned checkpoint.
3. **Instrument sanity:** `real` over `blank` on v1 has a 95% bootstrap lower bound above 0.
4. **Counts:** exactly 240 sentences; at least 500 word clips.

## 4. The rule

Per clip i, the likelihood margin of a form is NLL(blank)ᵢ − NLL(form)ᵢ. The primary statistic is its paired difference dᵢ = margin(rt_clean)ᵢ − margin(rt_d2)ᵢ = NLL(rt_d2)ᵢ − NLL(rt_clean)ᵢ.

| # | Condition | Statistic | Passes when |
|---|---|---|---|
| P | **Likelihood (primary)** | mean of dᵢ over the 240 clips; 95% intervals by the percentile bootstrap over clips (10,000 resamples, seed 0) and by Student's t (239 df) | **both** lower bounds **> −0.024 nats** |
| G1 | BLEU guard | corpus BLEU(rt_clean) − BLEU(rt_d2) (`s0_metrics` BLEU; paired bootstrap interval reported) | point estimate **≥ −0.50** |
| G2 | Words guard | v2 top-5 (rt_clean) − top-5 (rt_d2), pooled over the 552 words | point estimate **≥ −0.05** |
| G3 | Channel guard | error(T-c) / error(d2) for every trained channel on D20-free | every ratio **≤ 1.5** |

**Outcomes.**
- **GO:** not void, and P, G1, G2 and G3 all pass.
- **STOP:** not void, and any condition fails. When every point estimate is ≥ 0 and G3 passes but a bound misses, the verdict also says `direction_only` (still STOP).
- **VOID:** any condition of section 3.

**Why these limits.**
- −0.024 nats is the plan's gate T (clean-retrain plan section 5) and the release audit's margin: half of the selector's measured best-of-16 gain (+0.048). On D20-free, d2's round trip sits 0.110 nats below real (+0.193 against +0.304 over blank), so the margin allows T-c to lose at most about a fifth of the round trip's own cost.
- −0.50 BLEU is the plan's and W5's BLEU margin. At 240 sentences BLEU's interval is about ±0.6, so it is a point-estimate guard against a clear loss, not a non-inferiority test.
- −0.05 top-5 is the plan's recognisability margin.
- 1.5× is the domain check's long-standing limit (round 3). No instrument reads the face, blink or head, so this is their only check.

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
- Jointly, with every true difference 0 and the dᵢ SD near 0.1, P(GO) ≈ 0.85–0.9.

## 6. Biases, declared

- **Against T-c:** v1's parent was trained on UWB YouTube-ASL keypoints, so v1 may favour a YouTube-trained tokenizer. d2's checkpoint was selected on How2Sign val loss over 2,048 clips that include 159 of the 240 (reconstruction loss only). The 240 are from signers neither tokenizer trained on, but d2 trained on c04's signer 4 and T-c did not.
- **For T-c:** T-c trained on RIT train signers and d2 never saw RIT, so RIT val words (a held-out signer) may favour T-c in G2; G2 is reported by corpus.
- **v2** was trained on ASL Citizen and ASLLVD train clips (not val), so it shares ASLLVD train signers with both arms.
- **The word read** covers two held-out signers only (one per corpus).
- **D20-free** is a development set read many times for generator decisions; this is its first tokenizer read. No generator output is read here.
- **No gains:** both arms are read without decoder gains, as the stored round-trip reads were. Gains are refitted for T-c in stage 2 if GO.

## 7. Procedure and bounds

1. The smoke job (`S1_SMOKE=1`: 200 + 200 steps, a 16-clip c02-train read and a smoke verdict) must finish on the declaring commit's code before the real job starts. A smoke read is never a verdict.
2. The real job runs once from a bundle frozen at the declaring commit (`BUNDLE=`, never `POD=`): s8c, then d2c, then the read and the verdict, all write-once under `acquisition/2026-10-17-v1/derived/clean-retrain-s1/check/`.
3. **Cost and time bound:** one L40S (secure, $1.09/h). Expected ≈ 6 pod-hours (≈ $6.5; s8's 39k steps took 4.65 h, d2's 15k steps 0.78 h). Timeouts: stage A 7 h, stage B 4 h, read 1.5 h, so at most ≈ 12.7 h (≈ $14). A stage that hits its timeout stops the job, and the stage is reported as failed; no verdict is produced from a partial run.
4. **No second chance for T-c:** T-c is not retrained, re-selected or re-read to pass. Limits never change after the read.
5. A VOID read may be repeated once, on the same T-c checkpoint, only after its cause is found and fixed in code that is reviewed; the fix and its cause are recorded.
6. A job failure before the read (pod loss, a crash) may be rerun from the same bundle; the trainer resumes from its last checkpoint, and the rerun is recorded.

## 8. After the verdict

- **GO:** recommend stage 2: refit the decoder gains for T-c on How2Sign c02 train (CPU), list T-c in `RELEASE_CLEAN_TOKENIZERS` after review, then the clean prior P0 under its own declared gate (plan section 5, gate P).
- **STOP:** the clean prior is not trained on T-c. The options named by the plan: T-c+ with more clean hand and selfie data (asl-signs after gate A0, PopSign), a longer s8c, or the owner's tier-B licence decision (CC BY-NC-SA admitting Sem-Lex and MySign). Each needs its own evidence first.
- **In both cases** the verdict, the read and every number go to `reports/clean_retrain_stage1.md`, the project sheet and memory.
