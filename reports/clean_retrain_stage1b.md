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

RESULTS-PLACEHOLDER
