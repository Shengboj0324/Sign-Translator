# Clean retrain, stage 1b: the stabilised clean tokenizer T-c′ and its stop/go read

Branch `clean-retrain-s1b` (from main 16451ca). Started 2027-01-01 16:28 UTC. All times UTC. The rule is `reports/clean_retrain_stage1b_rule.md`; this report is kept current as the stage runs.

**Scope.** Stage 1 (verdict `968eaec8…`) STOPped T-c because its second training stage (d2c) went through commitment-loss explosions that poisoned its left-hand codebooks, so batch padding blew it up (`reports/clean_retrain_stage1_diagnosis.md`). Stage 1b reruns that second stage from stage 1's healthy first-stage checkpoint s8c, on the same clean data, with stability guards, selects the best *healthy* checkpoint, and judges it against d2 under stage 1's limits plus padding-robust and fresh-signer conditions. Report-only: is RC0's production inference exposed to the padding blow-up?

## 1. RC0 and the padding blow-up (report only)

- **Which tokenizers RC0 uses.** Every RC0 config (`configs/rc0/official.json`, `candidate_v4`–`v6`) pins one motion generator, the W14b prior `training-runs/tokens-rvq-d0b-prior-r14b-w14b/checkpoints/step-00030000.pt` (`0a689471…`), and d2's decoder gains. W14b carries its tokenizer's weights inside it (`tokenizer_state`; its `tokenizer_key` is d2 step 5,000, `021ee00a…`). No other tokenizer is pinned (the stage-2 model and the recogniser v3d are not tokenizers).
- **Probe.** The health check of section 3 (codebook outliers, all-zero-input latents, 1–16 frames of zero padding, batch 16 against alone) on W14b's embedded tokenizer and on d2's checkpoint, 96 clips: identical values, **outlier 23.6, zero ratio 5.0, padding ratio 1.0034, batch ratio 1.0030: healthy** (T-c: 350,539, 710,084, 28.4, 1.55). On ASLLVD's 411 val words d2's padding ratio is 1.010 and batch ratio 1.009 (T-c 77.7 and 2.43).
- **Path.** RC0's generation (`scripts/rc_translate.py` `generate_entries` → `evaluate_text_to_motion.load_generator` → `generate_rvq_motion`) never runs the tokenizer's encoder: it decodes the prior's sampled codes (`decode_codes`), so zero-frame encoder latents cannot arise in production; and d2's codebooks hold no outlier entries (largest entry 23.6 × its stage median) that a sampled code could hit.
- **Plainly: no. RC0's production inference is not exposed to the padding blow-up.** The defect lived in T-c (stage 1's STOPped clean tokenizer), which nothing in RC0 uses. W14b's own training data was tokenized by d2 in padded batches; d2 is healthy under padding, so that is not exposed either.

## 2. Code (this branch)

| File | What |
|---|---|
| `signtranslator/generation/motion_rvq.py` | opt-in runtime state: deferred codebook update (`defer_codebook_update`, `apply_pending_codebook_update`, `discard_pending_codebook_update`), capped update (`update_codebooks(..., cap=)`: refuses non-finite or over-cap latents, never re-seeds from them). Default path unchanged operation for operation (config SHA unchanged). |
| `scripts/train_motion_tokens.py` | opt-in flags `--defer-codebook-updates`, `--skip-commitment-spikes K` (per quantiser stage count), `--codebook-write-cap M` (per part); stopping rules; a skipped non-finite step no longer stops the run. Without the flags nothing changes. |
| `scripts/clean_tok_health.py` | the health measures and their calibrated limits; calibration CLI |
| `scripts/clean_tok_s1b_check.py` | `select` (health of every validated checkpoint; declared selection), `read`, `verdict` (`decide`) |
| `runpod/fleet/clean_tok_s1b.sh` | the pod job |
| `scripts/clean_tok_s1b_power.py` | the power simulation (`reports/clean_retrain_stage1b_power.json`) |
| `scripts/clean_tok_s1b_mutants.py` | mutants of the rule, selection, canary, health and guard code |
| `tests/test_clean_tok_s1b_guards.py`, `tests/test_clean_tok_s1b_rule.py` | adversarial tests |

Defaults unchanged: without the new flags the trainer and `motion_rvq.py` run as before (tested bit-identical with deferral alone; RC0 and stage-1 suites pass). One shared-code change is on the default path: `velocity_matching_loss` no longer updates its running normaliser from a non-finite energy (identical on finite data; RC0 inference never calls it).

## 3. Design evidence (before declaring; Mac CPU, $0 except the pre-declaration smoke)

- **Commitment guard calibration** (offline replay of stored logs up to each run's selected step): one-stage batches have 20–25 × the full-stage commitment (d2c: 2.85 against 0.12), so the guard compares per stage count. At 20 × the per-stage median it would skip 4 of d2's 4,840 steps (2 of them its events above 100), 4 of d1's, and 40 of d2c's (all 18 events above 100).
- **Health limits** (19 stored checkpoints, 96 health clips; `reports/clean_retrain_stage1b_health_calibration.json`): accepted tokenizers padding ≤ 1.0053, batch ≤ 1.0047, outlier ≤ 267 (d1), zero ≤ 543 (d4); defective d2c steps 4,000–8,000 and T-c padding ≥ 1.91, outlier ≥ 8,322, zero ≥ 29,371. Limits: padding and batch ≤ 1.10, outlier ≤ 1,500, zero ≤ 4,000 (geometric midpoints). The diagnosis's example limits (50×, 10×) would have flagged accepted d1, d3, d4 and s8v9; d2c step 2,000 is healthy under the declared limits.
- **Condition H on judge sets** (already-read checkpoints only): ASLLVD words d2 1.010 / 1.009, s8c 1.010 / 1.009, T-c 77.7 / 2.43; D20-free d2 1.003 / 1.003, s8c 1.004 / 1.004, T-c 30.2 / 1.17.
- **d2 canary:** the declared code reproduces stage 1's d2 channel errors within 1.1 × 10⁻⁴ (ASLLVD) and 3.0 × 10⁻⁵ (D20-free) relative; T-c differs by up to 15%.
- **Plans val signer:** one performer (`fc9f013d…`), 0 hash and 0 state hits among the training records of the clean mix (30,048), round3c (125,015) and round10 (131,354).
- **Power** (`reports/clean_retrain_stage1b_power.json`): P, G1, G2 jointly 0.94 at no true difference (P 0.992, false GO at the margin 0.019); channels 0.97 / 0.84 (run SD 0.05 / 0.08) if T-c′ matches T-c's batch-1 quality, 0.47 / 0.30 if its non-manual channels are 10% worse, 0.01 at 20% worse; P(GO) 0.73–0.87 in the first case for P(healthy) 0.8–0.95.
- **Tests and mutants:** 76 stage-1b tests; 62 mutants, 60 killed, 2 equivalent; 372 tokenizer/trainer/stage-1/probe tests and 239 RC0 tests pass under `-W error`.

## 4. Timeline (UTC)

- 16:28 start; 16:37–17:09 health calibration on the Mac (3 lanes).
- 17:09 fca4e7f (pre-declaration); 17:16–17:47 **pre-declaration smoke** on pod n90sde94ct6cut (L40S secure): prefetch 911 s, 200 steps, selection on the GPU (both checkpoints healthy), read 241 s, smoke verdict; pod deleted (≈ $0.56).
- Review round 1 of fca4e7f: GO WITH FIXES (3 blocking); 17:54 2095d60. Round 2: GO WITH FIXES (2 blocking); 17:58 66e74fd. Round 3: **GO to declare**.
- **18:07 declared** at `8423cce72d1b76877f2af25e67b028720fa9d4ad`; rule SHA-256 `99f12abe6be58d6eafa2b1623e7c66787fec0fb51a01432e8e99085efe64d87c`; bundle `code-clean-s1b-8423cce.tgz` (SHA-256 `428a378e…df49`).
- 18:08 declared smoke launched; L40S secure capacity exhausted (`SUPPLY_CONSTRAINT`) until 18:21.
- 18:21–19:13 declared smoke on pod 3k4wvgum2gefj1 (deleted, ≈ $0.95): prefetch ~1,000 s, 200 stage-B steps trained, then the stage-B marker failed (a shell-quoting defect introduced by the round-2 fix and not smoked before 18:07) → JOB-DONE 1. No selection, read or verdict; no judge clip read. **First declaration withdrawn.**
- 19:16–19:18 fix (single quotes; retry on reading the selection), tested locally through the job's own shell functions; checked by the round-3 reviewer and a fresh reviewer (both GO to declare). **Re-declared at 19:18 UTC.**

- 19:18 re-declared; 19:18–19:39 **smoke on the declaring bundle passed** (pod jba59nvir55lnj, deleted): every pin true (incl. `stage_b_same_code`, `plans_val_signer_unseen`), d2's channel canary on the pod GPU 1.07 × 10⁻⁴ (limit 10⁻³), smoke verdict computed.
- 19:40 real job launched from `code-clean-s1b-1cb9d0b.tgz` (SHA-256 `194558d6…461f`); pod yi0v4ot3v7luxt (L40S secure) 19:46–20:48; prefetch 303 s; stage B 19:54–≈20:08; selection; read 1,796 s; verdict; pod deleted after its log was verified in R2.

## 5. Results

### 5.1 Stage B (d2c′) and selection

- **The run stopped itself as diverging at step 2,557** ("over half of the last 200 steps with 8 stages skipped"), recorded in `stage-B.json` as `diverged` (status 1; code digest `66e985c0…` = the read's). Up to step 2,000: 18 steps skipped (16 by the gradient guard, 2 by the commitment guard; the largest skipped commitment 66.7, the largest accepted 3.23), 1 codebook write refused. From step 2,000 to 2,557 the gradient spikes became continuous: 192 skips in all by step 2,550 (21 by the commitment guard; gradient norms up to 548 against a median 2.3) and 6 refused writes. **The guards kept every spike out of the weights, the weight EMA and the codebooks, but they did not make d2's stage-B recipe stable on the clean mix:** it turned unstable at about the same point as stage 1's d2c (first commitment event above 100 at step 2,747; here continuous gradient spikes from about step 2,000).
- Validated checkpoints: step 1,000 (val loss 0.2897) and step 2,000 (0.2500); both healthy. Selection (`selection.json`, SHA-256 `97251f21…884f`): **T-c′ = step 2,000**, `training-runs/tokens-rvq-clean-s1b-d2c/checkpoints/step-00002000.pt`, SHA-256 `1e0b9e6b243ebacd49d52ebf882270606a27a1094341246613b368097a326f94`.

| Checkpoint | val loss | outlier ratio (≤ 1,500) | zero ratio (≤ 4,000) | padding ratio (≤ 1.10) | batch ratio (≤ 1.10) | healthy |
|---|---:|---:|---:|---:|---:|---|
| step 1,000 | 0.2897 | 60.1 | 12.2 | 1.0039 | 1.0035 | yes |
| **step 2,000** | **0.2500** | 55.0 | 119.8 | 1.0039 | 1.0020 | **yes (selected)** |

(T-c, for comparison: 350,539; 710,084; 28.4; 1.55. T-c′'s largest codebook entry over its stage median is 55, against d2's 23.6 and stage 1's d2c step 2,000's 730.)

### 5.2 The declared read: **GO** (not void)

Keys (write-once, `acquisition/2026-10-17-v1/derived/clean-retrain-s1b/check/`): `read.json` SHA-256 `c93cd6a8529b3e65e48ffb94c55ede967e2ea9ac18ed407589f287db8a692443`; `verdict.json` SHA-256 `b7d770184ace0132246dc37a36797b19f9046e1ae3fdb7b09c054abdd2d74e7b`; code digest `66e985c0…997b` in the selection, marker, read and verdict; rule file SHA-256 `03b8ed77d13b6267e6f60e660eabbed8219f0c3a20cc468f7ae5657ee18ac5a3`.

**Validity:** stage 1's canary reproduced (identical hypotheses real 1.000, blank 1.000, rt_d2 0.996; mean |ΔNLL| ≤ 3.2 × 10⁻⁵); d2 canary on the word/channel path reproduced (channels max relative 1.07 × 10⁻⁴; top-5 identical 1.000, same order); every pin true (arguments as declared, no argument differs; init s8c; config hashes; release-clean; manifest; selected checkpoint and bytes; health re-check on the pod: outlier 55.0, zero 119.8, padding 1.0039, batch 1.0020; v2 pinned; stage-B code digest; plans val signer); real over blank +0.304 (lower bound 0.243); 240 sentences, 411 + 141 words, 412 plans clips; d2 itself passes H on every set.

| Condition | Value | Limit | Result |
|---|---|---|---|
| P: likelihood margin T-c′ − d2 (nats) | −0.0026; bootstrap [−0.0144, +0.0087], t [−0.0141, +0.0089]; SD 0.090 | both lower bounds > −0.024 | pass |
| G1: BLEU T-c′ − d2 | 4.102 − 4.337 = −0.235 [−0.837, +0.327] | ≥ −0.50 | pass |
| G2: v2 top-5 T-c′ − d2 | ASLLVD +0.0049 [−0.012, +0.022]; all −0.0018 [−0.016, +0.013] (real 0.746, d2 0.761, T-c′ 0.759) | both ≥ −0.05 | pass |
| G3: channels, D20-free, b1 / b16 | max root translation 1.177 / 1.179; face 1.104 / 1.106, head translation 1.046 / 1.043, blink 1.023 / 1.024; hands 0.67–0.72, body 0.72 | every ratio ≤ 1.4 | pass |
| G4: channels, ASLLVD words, b1 / b16 | max blink 1.142 / 1.154; face 1.059 / 1.056; head rotation 0.84; hands 0.67–0.71; body 0.64 | every ratio ≤ 1.4 | pass |
| **G4′: channels, ASLLRP plans val (fresh signer), b1 / b16** | **blink 1.382 / 1.374, face 1.378 / 1.375**; head rotation 0.79; hands 0.68–0.71; body 0.70 | every ratio ≤ 1.4 | **pass, by 0.02** |
| H: T-c′ padding / batch ratio | D20-free 1.0038 / 1.0021; ASLLVD 1.0108 / 1.0062; plans val 1.0046 / 1.0036 | all ≤ 1.10 | pass |

Margins over blank: real +0.304, d2 round trip +0.193, T-c′ round trip +0.191.

**Report only.** RIT words: channel ratios blink 1.168 / 1.236 (b1 / b16), face 1.074 / 1.095, hands 0.67–0.71; top-5 T-c′ 0.525 against d2 0.546. Per signer group, T-c′ − d2: c01 +0.004 (105), c03 −0.013 (107, the group v1 did not train on), c05 +0.013 (28). Top-1: real 0.560, d2 0.558, T-c′ 0.553. d2's own padding / batch ratios: D20-free 1.003 / 1.003, ASLLVD 1.010 / 1.009, RIT 1.007 / 1.006, plans val 1.007 / 1.007.

### 5.3 What the result means

- **By the declared rule, GO:** T-c′ is a healthy, release-clean tokenizer whose manual channels are better than d2's (0.64–0.72 of d2's error everywhere), whose sentence and word readability is within every margin, and which shows no padding defect (every ratio ≤ 1.011, as d2).
- **Three plain caveats for stage 2's planning (they do not change the verdict):**
  1. **The recipe is still unstable.** The guards did their job (no poisoned codebook, no padding pathology), but d2's stage-B recipe on the clean mix diverged at about step 2,000–2,500 again, and T-c′ is a 2,000-step stage-B checkpoint, the same training length as stage 1's d2c step 2,000. Any further training or refit on this recipe inherits the instability.
  2. **The fresh-signer face and blink are at the limit:** 1.38 against 1.4 on ASLLRP plans val (Jonathan). This is the 10–40% non-manual deficit on monocular faces seen in the diagnosis (missing YouTube faces), now measured on an unseen signer; the power section's scenario C (plans val 10% harder) was the relevant one. The margin is 0.02; a T-c′ slightly worse there would have STOPped.
  3. **This is the second attempt at the same decision** on P, G1 and G2's clips (the rule's section 0); P's false-GO risk across the two attempts is about 2 × 0.019.
- Per rule section 9: stage 2 may be planned on T-c′ (refit decoder gains on How2Sign c02 train, list T-c′ in `RELEASE_CLEAN_TOKENIZERS` after review, then the clean prior under its own declared gate). Given caveat 2, the clean prior's gate should read non-manual channels on a fresh monocular signer, and the gap to YouTube-trained faces stays a release-domain risk (DailyMoth-like video).

## 6. Costs and pods (L40S secure, ≈ $1.09/h)

| Pod | Job | Time (UTC) | ≈ Cost | Deleted |
|---|---|---|---|---|
| n90sde94ct6cut | pre-declaration smoke (fca4e7f) | 17:16–17:47 | $0.56 | yes |
| 3k4wvgum2gefj1 | declared smoke (8423cce, failed: marker defect) | 18:21–19:13 | $0.94 | yes |
| jba59nvir55lnj | smoke on the declaring bundle (1cb9d0b) | 19:18–19:39 | $0.38 | yes |
| yi0v4ot3v7luxt | real job (1cb9d0b) | 19:46–20:48 | $1.13 | yes |
| **Stage 1b total** | | ≈ 2.8 pod-hours | **≈ $3.0** (budget $8) | all deleted |

Mac work: health calibration (19 checkpoints) and judge-set calibration on CPU, 1 thread per process, at most 3 processes, niced; scratch deleted after the run. RC0 pins unchanged (no file under `configs/` changed; RC0 suites pass).

## 7. What could not be done

- Stabilising d2's stage-B recipe itself: the guards prevent damage, not the instability (section 5.3). A lower stage-B learning rate or a shorter warm-up of the head-velocity loss would need its own evidence and declared stage.
- The power section could not measure P(a healthy checkpoint exists) before the run; in the event two checkpoints existed, both healthy.
- Plans val's padding behaviour under d2 was not calibrated before the read (it stayed unread); in the read d2 sits at 1.007 / 1.007 there.
- The RIT citation performers (P01–P16) cannot be matched to the plans val performer by name; a shared person with RIT's training performers is not fully excluded.


