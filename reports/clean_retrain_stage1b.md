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

RESULTS-PLACEHOLDER

