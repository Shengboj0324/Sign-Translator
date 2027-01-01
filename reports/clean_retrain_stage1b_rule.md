# Clean retrain stage 1b: the stop/go rule for the stabilised clean tokenizer T-c′

Declared 2027-01-01 19:18 UTC (second declaration; section 10: the first, 18:07 UTC at 8423cce, was withdrawn before any real run because its smoke found a shell-quoting defect in the job's stage-B marker). The rule was reviewed in three rounds of independent adversarial review (the third, of 66e74fd: GO to declare); the fix was checked by the same reviewer and by a fresh independent reviewer (both: GO to declare). Written at fca4e7f (17:09 UTC); revised at 2095d60 (17:54) and 66e74fd (17:58) after the first two reviews (times from the commits and the clock).

**What it decides.** Whether T-c′, d2's second training stage rerun from stage 1's healthy first-stage checkpoint s8c on the same release-clean data (`clean-tok-core-v1`, `22a79baa…`) with four stability guards, keeps real signing as readable as d2 does and is free of the padding defect that stopped stage 1. GO means stage 2 (the clean prior) may be planned on T-c′. STOP means the clean path does not continue on this recipe. Release of any weights still waits on the lawyer review; this rule decides nothing about release.

Code: `scripts/clean_tok_s1b_check.py` (`select_from`, `decide`: the rule; its constants and `clean_tok_check`'s are the limits), `scripts/clean_tok_health.py` (the health measures and limits), `scripts/train_motion_tokens.py` and `signtranslator/generation/motion_rvq.py` (the guards, opt-in flags), `runpod/fleet/clean_tok_s1b.sh` (the job), `scripts/clean_tok_s1b_power.py` (section 7), `scripts/clean_tok_s1b_mutants.py`. Report: `reports/clean_retrain_stage1b.md`.

## 0. A new declared stage, not a second chance for T-c

- Stage 1's STOP (rule `da87ae32…`, verdict `968eaec8…`) stands. Stage 1's rule 7.4 forbids retraining, re-selecting or re-reading **T-c** to pass. Stage 1b does none of these: T-c (d2c's step 6,000) and its run are not used at all; no d2c checkpoint is a candidate.
- Stage 1b reuses stage 1's **stage A** result, s8c's best checkpoint (`86bb44d3…`, not retrained). s8c was never a candidate. It was measured by the stage-1 diagnosis on the judge clips (section 6).
- The recipe now differs from d2's: stage B adds four guards (section 2). "Only the data changes" no longer holds against d2. The architecture and losses are d2's (the guards are trainer behaviour, not config fields; the config SHA-256 stays d2's `26315a1b…`).
- The limits of stage 1's conditions are unchanged. Stage 1b adds conditions (batch-1 channel guards, a padding-health condition, a confirming guard on a fresh signer) and void conditions (canaries of the word/channel path); it removes none.
- **Said plainly: T-c′ is a retrain of the same stage B with a changed recipe, so stage 1b is a second attempt at the same decision.** P, G1 and G2 are judged on the same clips as stage 1; across the two attempts P's false-GO rate at the margin is about 2 × 0.019 (section 7). G4′ gives fresh confirmation for the channels only; P, G1 and G2 have no fresh set.

## 1. Arms

| | d2 (comparator) | T-c′ (candidate) |
|---|---|---|
| Checkpoint | `training-runs/tokens-rvq-d0b-r3d-d2/checkpoints/step-00005000.pt`, SHA-256 `021ee00a…08de` | the checkpoint the selection rule (section 3) picks from run `tokens-rvq-clean-s1b-d2c` |
| Stage A | s8 (round3c-mixed-v1) | s8c, stage 1's `tokens-rvq-clean-s1-s8c` best checkpoint, step 22,000, `86bb44d3…b091` (stage 1's arguments, `clean_tok_check.S8C_ARGS`) |
| Stage B | d2: init s8, lr 1.5e-4 cosine over 60,000, warmup 500, patience 10, codebooks follow lr, quantiser dropout 0.5, head velocity 0.3, How2Sign ×2 | d2c′: the same arguments (`clean_tok_check.D2C_ARGS`), init s8c, **plus** `--defer-codebook-updates --skip-grad-spikes 8 --skip-commitment-spikes 20 --codebook-write-cap 10` (`clean_tok_s1b_check.D2C1B_ARGS`) |
| Data | round3c-mixed-v1 | clean-tok-core-v1 (`22a79baa…`), as stage 1 |
| Checkpoint selection | validation loss (2,048 How2Sign val clips) | the best validation loss on How2Sign c04 (344 clips) **among healthy checkpoints** (section 3) |

The read checks d2c′'s recorded arguments against `D2C1B_ARGS`, s8c's against stage 1's `S8C_ARGS`, that d2c′ started from s8c's key with its SHA-256 and that this key is s8c's run's `best.json`, the config hashes (d2's and s8's), the release-clean blocks of both runs and the manifest.

## 2. The stability guards (opt-in code; `tests/test_clean_tok_s1b_guards.py`)

Cause they address (stage-1 diagnosis): 9 commitment-loss explosions above 10⁶ before d2c's selected step wrote huge vectors into the left-hand codebooks, because the EMA codebook update ran inside the forward pass, before any spike check.

1. **Deferred codebook updates** (`--defer-codebook-updates`): the training forward keeps its EMA codebook update; the trainer applies it only after the step passed every spike check, and discards it on a skipped step. With no step skipped, training is bit-identical to the earlier code (tested: same weights, EMA and codebooks after 6 steps).
2. **Gradient spike guard** (`--skip-grad-spikes 8`, d4's value): a step whose gradient norm is non-finite or above 8 × the median of the last 200 accepted steps is skipped (optimizer, weight EMA, codebooks), from step 500 once 50 steps are accepted (unchanged criterion).
3. **Commitment spike guard** (`--skip-commitment-spikes 20`): a step whose commitment loss is non-finite or above 20 × the median of the last 200 accepted steps **with the same number of quantiser stages** is skipped, once 20 such steps exist. Per stage count because quantiser dropout makes one-stage batches' commitment about 20–25 × the full-stage median (d2c: 2.85 against 0.12), so a pooled median would skip ordinary steps. Calibrated on the stored logs (offline replay, up to each run's selected step): on the warm-started runs d2, d1 and d2c, the ratio to the per-stage median has 99.9th percentile 2.2 (d2) and 3.7 (d1); the guard at 20 would skip 4 of d2's 4,840 steps (2 of them its events above 100), 4 of d1's (3 events), and 40 of d2c's (all 18 events above 100, the rest inside its spike clusters).
4. **Codebook write cap** (`--codebook-write-cap 10`): a valid token whose latent norm is non-finite or above 10 × its part's running median (last 200 accepted steps in which the part kept a token, once 20 exist) of the per-step largest kept latent norm is written into no stage of that part's codebooks and is never drawn to re-seed a dead code. A part that kept no token adds no value to its history (no downward ratchet). Before 20 values exist only non-finite latents are refused.
5. **Stopping rules:** more than 100 consecutive skipped steps, or more than half of the last ≥ 100 steps of one quantiser stage count skipped (the commitment guard locking a stage count out), stop the run as diverging. A skipped step's non-finite loss no longer stops the run (it changed nothing); a non-finite forward that raises before the guards can act ends training (section 8.3).

All guards skip or refuse only; none changes the loss. Their warm-up (the first 20–500 steps) is unguarded as stated; d2c's first logged event was at step 1,837 (commitment 2.0) and its first above 100 at step 2,747. A resumed run restarts the guards' histories (disclosed; stage 1's resume rule applies). A skipped step still updates the non-persistent velocity-loss normalisers (`velocity_scale_*`, running means of the *real* motion energy, data only, not saved); a non-finite energy no longer updates them (identical behaviour on finite data). Adversarial tests (`tests/test_clean_tok_s1b_guards.py`, 21): injected spike steps (latents × 10⁶), with the job's exact flag set, leave codebooks and weights byte-identical, make no weight-EMA update and no optimizer step, and are counted; without the guards the same injection multiplies the codebooks' largest entry by more than 100; `--skip-grad-spikes` alone still lets the spike into the codebooks (the diagnosed flaw); the cap alone keeps an accepted spike out; non-finite latents are refused; a skipped non-finite step does not stop the run; one-stage batches with 100 × the commitment are not skipped (per-stage medians); the two stopping rules fire.

## 3. Checkpoint health and selection

**Measures** (`clean_tok_health.measure`, on a checkpoint's EMA weights, on 96 health clips: How2Sign c04 val 32 (the mix's selection set), ASLLVD train 16, RIT train 16, ASLLRP plans train 16, How2Sign c02 train 16; seeded draw, none a judge clip):
- **outlier ratio:** largest codebook entry norm over its own stage's median entry norm, over every part and stage;
- **zero ratio:** per part, the largest encoder latent norm on an all-zero 40-frame input over the largest latent norm on the clips' valid tokens; the largest over parts;
- **padding ratio:** each clip alone with 1, 2, 3, 4, 8 and 16 zero frames appended against none; each channel's pooled error on the clip's own valid frames; the largest ratio over channels and padding lengths;
- **batch ratio:** each channel's pooled error in consecutive batches of 16 against each clip alone; the largest over channels.

**Limits** (a checkpoint is healthy when every measure is finite and at or below its limit; a non-finite codebook entry, latent or error anywhere makes its measure infinite, never skipped):

| Measure | Limit | Accepted tokenizers (largest) | Defective checkpoints (smallest) |
|---|---:|---:|---:|
| outlier ratio | **≤ 1,500** | 267 (d1) | 8,322 (d2c step 8,000) |
| zero ratio | **≤ 4,000** | 543 (d4) | 29,371 (d2c step 4,000) |
| padding ratio | **≤ 1.10** | 1.0053 (s8c) | 1.91 (d2c step 8,000) |
| batch ratio | **≤ 1.10** | 1.0047 (d3, s8c) | 1.045 (d2c step 4,000; caught by its padding ratio 3.63), then 1.55 (T-c) |

The structural limits (outlier, zero) sit at the geometric midpoint between the largest accepted value and the smallest defective value (about 5.6× and 7.3× from each side). The functional limits (padding, batch) are the diagnosis's proposed 1.10, about 20 times the accepted tokenizers' largest excess over 1 and far below every defective checkpoint's padding ratio. **Honest note:** the diagnosis's example limits (50× and 10×) would have flagged accepted tokenizers: d1 (outlier 267, zero 509), d3 (142, 41), d4 (zero 543) and s8v9 (outlier 165), all functionally clean (padding and batch ratios ≤ 1.0052); the structural measures vary by two orders of magnitude between healthy tokenizers and only separate the clearly poisoned ones. **d2c step 2,000 is healthy under the declared limits** (outlier 730, zero 26.8, padding 1.017, batch 1.003): its few codebook outliers do not show in any functional measure.

**Calibration** (before declaring; Mac CPU, float32, the same clips; `reports/clean_retrain_stage1b_health_calibration.json`):

| Checkpoint | Role | outlier | zero | padding | batch | Healthy |
|---|---|---:|---:|---:|---:|---|
| d2 (`021ee00a`) | comparator; RC0's tokenizer | 23.6 | 5.0 | 1.0034 | 1.0030 | yes |
| W14b's embedded tokenizer (`0a689471`, the prior) | what RC0 decodes with | 23.6 | 5.0 | 1.0034 | 1.0030 | yes (= d2) |
| d1 (`33b8a226`) | accepted sibling | 267.3 | 509.2 | 1.0042 | 1.0025 | yes |
| d3 (`3bc73664`) | accepted sibling | 142.0 | 41.2 | 1.0052 | 1.0047 | yes |
| d4 (`df721ff8`, `--skip-grad-spikes 8`) | accepted sibling | 49.2 | 542.9 | 1.0047 | 1.0043 | yes |
| s8 (`36f2c84e`) | d2's stage A | 33.9 | 7.0 | 1.0046 | 1.0039 | yes |
| s6, s8v8, s8v9, c1024, full-v1 | round-3c siblings | 7.9–164.9 | 0.1–1.3 | 1.0030–1.0049 | 1.0027–1.0046 | yes |
| **s8c** (`86bb44d3`) | **stage 1b's init** | 37.8 | 1.0 | 1.0053 | 1.0047 | yes |
| s8c step 6,000 (`628a7bfd`) | clean stage A, early | 24.3 | 0.1 | 1.0030 | 1.0027 | yes |
| d2c step 1,000 (`932e0bd9`) | stage 1's stage B | 26.0 | 17.8 | 1.0039 | 1.0029 | yes |
| d2c step 2,000 (`d5b69a44`) | stage 1's stage B | 730.3 | 26.8 | 1.0166 | 1.0030 | yes |
| d2c step 4,000 (`d51cb056`) | stage 1's stage B | 129,933 | 29,371 | 3.63 | 1.045 | **no** |
| d2c step 5,000 (`71fa0071`) | stage 1's stage B | 26,514,385 | 239,248 | 59.4 | 1.74 | **no** |
| **T-c**, d2c step 6,000 (`1f67e6ea`) | stage 1's STOPped candidate | 350,539 | 710,084 | 28.4 | 1.55 | **no** |
| d2c step 8,000 (`75da2dd2`) | stage 1's stage B | 8,322 | 9,492,631 | 1.91 | 1.73 | **no** |

19 checkpoints, 96 health clips each (2027-01-01 16:37–17:09 UTC). These calibration numbers were made with errors summed in float64; the declared code sums as `channel_errors` does (float32 per batch), a difference below 10⁻⁶ relative.

**Selection (declared):** every checkpoint of run `tokens-rvq-clean-s1b-d2c` that carries a validation loss is measured; in ascending (validation loss, step) the first healthy checkpoint is T-c′. **If checkpoints were measured and none is healthy, the verdict is STOP** (no limit is relaxed). If stage B wrote no validated checkpoint (an infrastructure failure, not a result), the verdict is VOID. The selection is written once (`selection.json`) with every checkpoint's measures, before any judge clip is read. The verdict recomputes every checkpoint's health from its stored measures and the choice from the rule (a mismatch is VOID), and the read re-measures the selected checkpoint's health on the pod (a pin).
*Report-only note (review finding 12):* the limits admit a checkpoint with a few codebook outliers that no functional measure shows (d2c step 2,000: outlier 730, padding 1.017); the selection table reports every checkpoint's outlier ratio.

## 4. Sets and instruments

Stage 1's, unchanged, plus one set and two canaries:
- **Sentences:** D20-free (240 How2Sign val clips; `44bdb083…`), instrument v1 (`back-translator-kp2d-uwb-ft-v1`, beam 4, teacher-forced NLL), forms real, blank, rt_d2, rt_clean as stage 1 (nearest-filled input, all 8 stages, no gains). Canary: real, blank and rt_d2 reproduce the stored tok-probes-v1 reads (identical hypotheses ≥ 98%, mean |ΔNLL| ≤ 0.001).
- **Words:** the same 411 ASLLVD + 141 RIT val clips, recogniser v2 (`a126bf42…`) top-5, as stage 1.
- **Channels:** each channel's mean reconstruction error (`tokenizer_domain_check.channel_errors`'s quantity), for both arms, on D20-free, ASLLVD's words, RIT's words (report only) and **ASLLRP plans val**, each **in batches of 16 in the read's order (b16)** and **each clip alone (b1)**; with the padding probe and the batch ratio of section 3 on each set. GPU, TF32 off.
- **ASLLRP plans val (new, G4′):** every `asllrp-dai2-plan-v2` val clip of round10-mixed-v1, 412 clips (29.0 min), all of one performer ("Jonathan" in the builder's fixed split) who is in no training partition of either mix (checked: no state of the 412 in either mix's training records; ASLLVD's performers are Brady, Liz, Dana, Lana, Naomi, Tyler; the plans training performers are Cory, Rachel and RIT P02/P03; RIT's citation performers are numbered P01–P16 by RIT and cannot be matched by name, so a shared person with RIT's training performers is not fully excluded). No tokenizer read has used these clips (stage 1 and its diagnosis did not; they were read earlier by non-tokenizer instruments: the round-15 timing check, the transitions study, the grammar read).
- **d2 canary on the word/channel path (new, audit finding 6):** d2's b16 channel errors on D20-free and ASLLVD's words must reproduce stage 1's read (`read.json` `cd492595…`) within a relative 0.001 on every channel, and d2's per-word top-5 outcomes must be identical on ≥ 98% of the 552 words, in the same order. The smoke exercises the channel part on the pod's GPU (d2 only, no candidate) and fails unless it reproduces; on the Mac (CPU) the declared code reproduces stage 1's d2 values within 1.1 × 10⁻⁴ relative on ASLLVD's words and 3.0 × 10⁻⁵ on D20-free (T-c's differ by up to 15%, so the canary discriminates).
- **Plans val signer pin:** the 412 clips have exactly one performer hash, and no training record of the clean mix, d2's mix or the evaluation mix carries that hash or any of the 412 states. Run on the Mac before declaring: performer `fc9f013d…`, 0 hash hits and 0 state hits among 30,048 (clean), 125,015 (round3c) and 131,354 (round10) training records; the smoke runs it too (manifests only).

## 5. The rule

Per clip i, dᵢ = NLL(rt_d2)ᵢ − NLL(rt_clean)ᵢ (stage 1's primary statistic).

| # | Condition | Statistic | Passes when |
|---|---|---|---|
| P | Likelihood (primary) | mean of dᵢ over 240 clips; 95% bootstrap (10,000, seed 0) and t lower bounds | both **> −0.024 nats** |
| G1 | BLEU | corpus BLEU(rt_clean) − BLEU(rt_d2) | **≥ −0.50** |
| G2 | Words | v2 top-5(rt_clean) − top-5(rt_d2), on ASLLVD's 411 and on all 552 | both **≥ −0.05** |
| G3 | Channels, How2Sign | error(T-c′) / error(d2), every channel, D20-free, **b16 and b1** | every ratio **≤ 1.4** |
| G4 | Channels, ASLLVD | the same on ASLLVD's 411 words, **b16 and b1** | every ratio **≤ 1.4** |
| G4′ | Channels, fresh signer | the same on ASLLRP plans val's 412 clips, **b16 and b1** | every ratio **≤ 1.4** |
| H | Padding health on the judge sets | T-c′'s own padding ratio and batch ratio (section 3's measures) on D20-free, ASLLVD's words and plans val | every value finite and **≤ 1.10** |

A non-finite T-c′ channel error counts as an infinite ratio (the condition fails; not void).

**Outcomes.** **GO:** not void, a healthy checkpoint selected, and P, G1, G2, G3, G4, G4′ and H all pass. **STOP:** no healthy checkpoint, or not void and any condition fails. **VOID:** any condition below.

**Void conditions.** (1) stage 1's canary (3 forms) or the d2 canary not reproduced; (2) a pin fails: d2c′'s arguments, s8c as init (key, SHA-256, its run's best), config hashes (d2's, s8's), release-clean runs, the manifest, the candidate is the selection's checkpoint with its SHA-256, the candidate's health re-check on the pod, v2 pinned, the plans val signer pin, the stage-B marker's code digest equal to the read's (the training ran on the declared code); (3) the stored selection is not the declared rule applied to its rows' recomputed health; (4) the instrument does not read real above blank (bootstrap lower bound ≤ 0); (5) **d2 itself fails H** (its padding or batch ratio above 1.10, or non-finite, on any of the three sets): condition H would be miscalibrated; (6) counts: 240 sentences, 411 + 141 words, 412 plans clips; any missing, non-finite or non-positive d2 channel error, non-finite NLL, field length mismatch or malformed field; (7) code: the verdict is computed only by the code that made the selection and the read (equal code digests, which include this file and the job).

**Why these limits.** P, G1, G2 and the 1.4 channel limit are stage 1's, with stage 1's reasons (its rule section 4), not changed. **Batch 1 and batch 16 both:** stage 1 measured only b16, where a padding defect can inflate (T-c) or a healthy tokenizer deflate (d2's face and blink are 6–14% lower at b16 than b1 on ASLLVD) the ratio; requiring both keeps the guard's meaning whatever the batching. **G4′:** ASLLVD's and RIT's val words and D20-free were read with stage-1 checkpoints by the diagnosis, which shaped this design, and T-c′ is the second clean candidate judged on them; plans val's performer was read by no tokenizer, so a GO needs a set that did not shape the design. **H, 1.10:** the calibration of section 3 (health clips: accepted tokenizers 1.003–1.005, T-c 28.4 and 1.55) and, on stage 1's judge sets with checkpoints the diagnosis had already read there (`reports/clean_retrain_stage1b_health_calibration.json`, `judge_sets`): ASLLVD's words d2 1.010 / 1.009, s8c 1.010 / 1.009, T-c 77.7 / 2.43; D20-free d2 1.003 / 1.003, s8c 1.004 / 1.004, T-c 30.2 / 1.17 (padding / batch). Plans val was not measured (it stays unread); if d2 itself exceeds 1.10 there, the read is void (void condition 5).

**Report only:** RIT's channel ratios and padding; per-signer-group dᵢ (the v1-contamination split of stage 1's section 6); top-1; words by corpus; d2's padding and batch ratios; code usage; the health table of every checkpoint; the guards' counters (skipped steps, commitment skips, refused codebook writes).

## 6. Exposure and biases, declared

- **Judge exposure (the diagnosis, 2027-01-01 15:17–16:20):** it read ASLLVD's 411 and RIT's 141 val words and D20-free's 240 clips with T-c, s8c, s8, d2c step 2,000, s8c step 6,000 and d2, **old checkpoints only**, and stage 1b's design was informed by them (s8c as the start, the 1.10 padding limit, the expected values). No stage-1b checkpoint exists yet and none was read. G4′ on plans val is the confirming guard.
- **The health clips** (How2Sign c04 and training clips) are read repeatedly during selection; they decide no condition of section 5 except through selection.
- Stage 1's biases stand: v1 has seen 133 of the 240 clips (c01 + c05) and separates real from blank only weakly on c03; v1 may favour YouTube-trained tokenizers; T-c′ trained on RIT train signers (a possible pro-T-c′ bias in G2 and RIT's channels; RIT is not in G4 or H); v2 shares ASLLVD train signers with both arms; c04 is T-c′'s selection set.
- **Plans val vs the plans training clips:** both arms trained on the plans training performers, so plans val (an unseen performer) may show a larger ratio than the training-clip ratios used in section 7.
- Multiplicity: P, G1, G2 on the same clips as stage 1 with a second candidate raise the chance of a false GO across the two attempts; G4′ and H add conditions and cannot be passed by a T-c′ that fails P, G1 or G2.

## 7. Power (simulated before any stage-1b checkpoint exists; `reports/clean_retrain_stage1b_power.json`)

Inputs (SHA-checked): stage 1's declared read (T-c against d2; T-c is the nearest analogue of a retrained clean tokenizer, its manual channels passed) and the diagnosis's per-clip batch-1 channel errors. Nothing of stage 1b exists yet.

- **P:** T-c's per-clip dᵢ (SD 0.0864), centred and shifted: P passes 0.992 at a true difference 0, 0.55 at −0.012 and **0.019 at the margin −0.024** (the false-GO rate of P).
- **G1:** paired sentence resampling (BLEU difference SD 0.308): passes 0.948 at 0, 0.913 at −0.10 (T-c's observed), 0.487 at −0.50.
- **G2:** paired word resampling: 1.000 at 0, 0.997 at −0.025, 0.29 at −0.05.
- P, G1 and G2 jointly at no true difference (independent): **0.94**.
- **Channels (G3, G4, G4′ at b16 and b1, every channel):** centres are measured batch-1 ratios to d2 (diagnosis files); each ratio is log-normal with a tokenizer-level effect per channel shared by all sets (run SD 0.05, from the equivalent-recipe spread 0.87–1.11, or 0.08 as a wide case), a per-set effect (SD 0.03) and a b16/b1 factor (SD 0.03):

| Scenario (centres) | P(channels pass), run SD 0.05 / 0.08 | weakest set |
|---|---|---|
| A: T-c's own batch-1 ratios (stable stage B, no padding defect; largest centres D20 head translation 1.20, plans face / blink 1.19) | 0.97 / 0.84 | D20-free 0.99 / 0.92; plans 0.98 / 0.91 |
| B: d2c step 2,000's ratios (less trained; T-c's on D20-free, where it was not measured) | 0.97 / 0.84 | as A |
| C: A with plans val 10% worse than the plans training clips | 0.67 / 0.51 | plans 0.67 / 0.55 |
| D: A with face, blink and head channels 10% worse everywhere | 0.47 / 0.30 | D20-free 0.68 / 0.51 |
| E: A with those channels 20% worse | 0.01 / 0.02 | |

- **P(GO) = P(a healthy checkpoint exists) × 0.94 × P(channels) × P(H):** P(H) is taken as about 1 for a checkpoint that passed the health check: every healthy checkpoint measured is ≤ 1.017 on the health clips and ≤ 1.010 on ASLLVD's words and D20-free, against the 1.10 limit; this is an assumption for plans val (unmeasured), where condition H and void condition 5 apply. P(healthy) cannot be measured before the run (it is what the guards are for); at 0.8 / 0.95: scenario A **0.73 / 0.87** (run SD 0.05) or 0.64 / 0.75 (0.08); C 0.50 / 0.60; D 0.35 / 0.42; E ≈ 0.01.
- **Reading:** the rule has good power when T-c′ reproduces T-c's intrinsic (batch-1) quality, and it stops a tokenizer whose non-manual channels are 20% worse than that. The nearest conditions to their limits are D20-free head translation (1.20) and plans face/blink (1.19, from training clips): a T-c′ about 10% worse than T-c there, or a plans val signer about 10% harder, halves P(GO). s8c's own D20-free head translation is 1.38, so a T-c′ selected very early in stage B would be at risk on G3.
- Limitations: every input comes from one clean run (T-c); the run-to-run spread is borrowed from YouTube-trained siblings; conditions are taken as independent.

## 8. Procedure and bounds

1. **Smoke first:** `S1B_SMOKE=1` on the declaring commit's bundle (200 steps into a fresh timestamped run, smoke selection, a 16-clip training read, a smoke verdict). A smoke is never a verdict. The real job starts only after it passes end to end.
2. **The real job runs once** from a bundle frozen at the declaring commit (`BUNDLE=`, never `POD=`), under `acquisition/2026-10-17-v1/derived/clean-retrain-s1b/check/`, write-once (`stage-B.json`, `selection.json`, `read.json`, `verdict.json`). Nothing inside the code digest may change between the declaring commit and the real bundle.
3. **Stage B's bound: 3 h of wall time, cumulative over attempts** (the first attempt writes `stage-B-start.json`; a rerun gets only the time left). At the bound, when the trainer stops itself as diverging (section 2.5), or when it refuses a non-finite loss of an accepted step (`non-finite loss at step`), training ends and selection proceeds among the checkpoints written (recorded in `stage-B.json` with the code digest as `time-bound` or `diverged`). Any other failure ends the job with no verdict. Selection is bounded at 60 min, the read at 90 min, the verdict at 20 min; a timeout there ends the job with no verdict and is reported as failed.
4. **Cost bound:** one L40S secure pod (about $1.09/h): smoke ≈ $0.6; real job expected 1.5–3.5 h (≈ $1.6–3.8), at most ≈ 5.8 h (≈ $6.3) with every bound reached. Stage 1b's total stays under $8.
5. **Reruns:** a pod loss or an infrastructure crash during training may be rerun once from the same bundle within the cumulative bound (the trainer resumes from its newest checkpoint; the guards' histories restart; recorded). A crash during selection or the read from a pod loss or another infrastructure cause reruns that step only, on the same bundle. **A read made VOID by a defect in the code cannot be repeated:** the verdict accepts only a selection, a stage-B marker and a read made by one code digest, so a code fix would orphan them; such a stage ends with no verdict, is reported as failed, and any retry is a new declared stage. With every bound reached and one infrastructure rerun of the read, the pods stay under $8 for stage 1b.
6. **No second chance for T-c′:** it is not retrained, re-selected or re-read to pass; limits never change after the read.

## 9. After the verdict

- **GO:** recommend stage 2: refit the decoder gains for T-c′ on How2Sign c02 train (CPU), list T-c′ in `RELEASE_CLEAN_TOKENIZERS` after review, then the clean prior under its own declared gate.
- **STOP:** the clean prior is not trained on this recipe. If no checkpoint was healthy, the guards did not prevent the instability (the next step is a recipe change, e.g. a lower stage-B learning rate, with its own evidence); if a condition failed, the report says which and by how much.
- Either way the numbers go to `reports/clean_retrain_stage1b.md`, the project sheet and memory.

## 10. Independent review

One independent adversarial reviewer (an agent given the rule, the code and the numbers), three rounds, 2027-01-01. Times from the commits.

**Round 1, of fca4e7f (returned between 17:09 and 17:54 UTC): GO WITH FIXES**, 3 blocking and 9 non-blocking findings, all applied at 2095d60:
1. *Blocking:* health maxima could hide a NaN (Python `max`), and a channel with a NaN unpadded error was dropped. Now every non-finite value makes its measure infinite (`_worst`, `_ratio`); tested with a NaN in the last part's codebook.
2. *Blocking:* a guarded skip of a non-finite step still stopped training (`flush`). Skipped entries are now exempt.
3. *Blocking:* a stage B that wrote no checkpoint would have been a scientific STOP. It is now VOID; STOP needs measured rows with none healthy, and the verdict recomputes health and the choice from the stored measures.
4. H was calibrated on the health clips only: now also on D20-free and ASLLVD with already-read checkpoints, and the read is void if d2 itself fails H.
5. The canary path never ran before the real read: reproduced on the Mac (1.1 × 10⁻⁴, 3.0 × 10⁻⁵), rounding removed, and the smoke runs it on the GPU.
6. A non-finite candidate error now fails its condition instead of voiding.
7. Guard lock-ins: per-part cap histories without ratchet; a stage count skipped on most of its steps stops the run; "more than 100 consecutive" stated.
8. The bound is cumulative over attempts; the stage-B marker records the code digest (a pin); the dead `sleep` removed.
9. Plans val signer checked on every training record (a pin).
10. Tests: EMA and optimizer counted, the job's exact flags, per-stage medians, stopping rules, re-seeding; mutants recorded; velocity normalisers disclosed.
11. Section 0 says plainly this is a second attempt at the same decision.
12. Codebook outliers admitted by the limits are reported.

**Round 2, of 2095d60 (returned between 17:54 and 17:58 UTC): GO WITH FIXES**, all 12 confirmed fixed; 2 blocking and 5 non-blocking, all applied at 66e74fd: (1, blocking) the rule promised a VOID-read rerun that the digest pins make impossible: rule 8.5 now says a read voided by a code defect cannot be repeated; (2, blocking) the plans-val signer pin had never run: run on the Mac (pass) and in the smoke; (3) the smoke fails unless d2's GPU channel canary reproduces; (4) a non-finite energy no longer updates the velocity normalisers (shared code; identical on finite data; RC0 inference never calls it); (5) the verdict checks the chosen checkpoint's SHA-256; (6) a trainer test reaches the gradient guard; (7) the `diverged` classification is narrowed to the trainer's own messages.

**Round 3, of 66e74fd (returned between 17:58 UTC and the declaration): GO to declare**, nothing blocking. Its procedural note is followed: declaration line and this section filled first, the first 4,000 bytes checked, the smoke run on the declaring commit's bundle before the real job.

**First declaration withdrawn (18:07 UTC, 8423cce).** Its smoke (pod 3k4wvgum2gefj1, 18:21–19:13 UTC, JOB-DONE 1) trained stage B's 200 smoke steps but could not write the stage-B marker: in `runpod/fleet/clean_tok_s1b.sh` `mark_once`, the code-digest line put double-quoted file names inside the bash double-quoted `python -c` string (`NameError: name 'runpod' is not defined`), so no selection, read or verdict ran. No judge clip was read. The fix replaces those inner double quotes with single quotes (the same two file names, the same digest call as the read's); the marker, its write-once refusal and the start marker were tested locally through the exact shell functions. A second, robustness-only change recommended by the fresh reviewer: the job retries reading `selection.json`'s choice three times and stops with no verdict if it cannot read it, so a transient R2 error can never skip the read and write a VOID. Nothing else changed: no limit, condition, set or code path of the read. The rule is declared again at the time above and its smoke is rerun on the new declaring commit.

**Mutants** (`scripts/clean_tok_s1b_mutants.py`, `reports/clean_retrain_stage1b_mutants.json`): 62 mutants of the rule, selection, canary, health and guard code; 60 killed by the tests under `-W error`; the 2 survivors are equivalent (R12: a non-finite ratio already fails `<= 1.10`; C2: the top-5 agreement is already 0 when the word order differs). Tests: 76 stage-1b guard and rule tests; 372 tests of the tokenizer, trainer, stage-1 and probe suites and 239 RC0 tests pass under `-W error`.
