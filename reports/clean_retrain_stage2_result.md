# Clean retrain stage 2: result, a declared STOP at C1/C2

Rule: `reports/clean_retrain_stage2_rule.md`, declared 2027-01-02 05:25 UTC at c6afdec (SHA-256 `e94b5d71…`), with its
erratum. Runs used the bundle `code-clean-s2-6af6a6a.tgz` (SHA-256 `7f1fb0ea…`). The verdict is stored at
`round20/clean-prior-s2/verdict.json` (SHA-256 `4474e9bc…`). Ledger row: outcome "failed", check ok.

## Outcome (as declared)

- **Leg 1** (L11c leg: 20k of a 60k schedule, ASLLVD and RIT at weight 60, T-c′, `clean-prior-core-v1`) trained
  cleanly: no non-finite loss, longest spike run 0.
- **C1 failed** (step 10,000): free-run top-5 **0.4333** on the pinned 60 words, against a threshold of 0.64.
- **C2 failed** (step 20,000): **0.4833** against 0.6267.
- **Rule section 7: STOP.** Leg 2 did not run. The read did not run: the W-only word read was stopped unfinished,
  because no condition uses it after a checkpoint STOP (its `references/W.json` stays stored).
- **Pods:**
  - `3g2q6u6zig9tel` ran three smokes and then the chain;
  - `am713itwvljrjv` ran the W read;
  - both job logs are in R2 (`training-runs/jobs/s2-*.out`), and both pods are deleted.
- **Stage-2 pod cost:** about 4.2 L40S-hours, **≈ $4.6**.

## Diagnosis (report only; no rerun and no rule change)

Comparison with L11c's stored reads (same 60 words, same recogniser v2, same exposure code and seeds):

| Top-5 on the 60 words | Clean P0 leg 1, 10k / 20k | L11c, 10k / 20k |
|---|---|---|
| Real clips | 0.933 / 0.933 | 0.933 / 0.933 |
| Tokenizer reconstruction, every frame decoded (`recon_full`) | **0.633 / 0.633** | **0.917 / 0.917** |
| Reconstruction masked to the real clip's validity (`recon_masked`) | 0.933 / 0.933 | 0.933 / 0.933 |
| One step, argmax | 0.55 / 0.60 | 0.83 / 0.85 |
| Free run | 0.433 / 0.483 | 0.80 / 0.783 |

1. **No setup defect was found.**
   - The word list is exactly the pinned one, and all 60 words are clean-mix entries.
   - The checkpoints embed T-c′, and the mix is the pinned clean mix.
   - Gains do not explain the gap. Rerunning the 20k read locally without gains gives reconstruction 0.55 and free run
     0.467; with d2's gains, 0.633 and 0.50; with the refitted gains, 0.633 and 0.483. The outputs are in
     `round20/clean-prior-s2/diagnosis/`.
2. **Most of the gap is T-c′ itself, where a clip is unobserved.**
   - Decoding every frame as valid, as generation does, T-c′'s reconstruction of these words reads 0.633. d2's reads
     0.917.
   - Masked to the real clip's observed frames, both read as the real clip (0.933).
   - These clips' hands are untracked on 15% (left) and 6% (right) of frames. What T-c′'s decoder puts there is not
     recognisable signing, and d2's is.
   - Stage 1b's word guard (G2, G4) judged round trips only on observed frames (`observed_like`), so it could not see
     this.
3. **C1 and C2 could not pass for any prior over T-c′.** Their thresholds (0.8 × L11c's free-run rate) were calibrated
   on d2-tokenized reads. T-c′'s own reconstruction ceiling, 0.633, is below C1's 0.64. This is a design flaw in the
   checkpoint bars, in addition to a real weakness of the clean arm.
4. **The prior also learns somewhat worse,** relative to its tokenizer's ceiling:
   - free run over reconstruction is 0.68–0.76, against L11c's 0.85–0.87;
   - one-step argmax is 0.55–0.60, against 0.83–0.85.

   Plausible causes are the smaller and less varied word data (no WLASL, about 16 ASLLRP performers) and T-c′'s harder
   body codes (PT1 perplexity 260 against 209).

**What would be needed next** (not done; the owner and coordinator decide):
- a tokenizer fix for unobserved frames, either trained with fill supervision or decoded with a neutral fill as d2
  effectively does; this is a stage-1c question;
- then new C1/C2 bars expressed relative to the tokenizer's own reconstruction ceiling.

A rerun under this rule is not allowed: the STOP stands.

## Addendum (2027-01-02, after stage 1c's tests): the C1/C2 failure was an artefact of recogniser v2

Stage 1c's tests are in `docs/research/clean_retrain_stage1c_plan.md` and `reports/clean_retrain_s1c/`; their bars were
committed before each round was computed. They show that the "unobserved hand frames" diagnosis above was **wrong**.

- Recogniser v2 feeds the raw unit columns of every element, the **leg joints** included, into a linear layer.
- The legs are almost never observed in training data, so v2 only ever saw them neutral.
- Generated and decoded states carry decoded leg values. T-c′'s move v2's logits far more than d2's do.
- With v2 reading the four leg joints as neutral:
  - T-c′'s reconstruction of the 60 words reads 0.933 (from 0.617);
  - the clean leg-1 prior's free runs read **0.883 and 0.850** (from 0.433 and 0.483);
  - L11c's read 0.917 and 0.883.
- So under C1/C2's own formula (0.8 × L11c, read the same way) the clean leg 1 would have passed.
- Nothing a viewer sees, and no other instrument, reads the legs.

**The declared STOP stands as recorded.** The rule was applied as written. A stage-2b read with the correction, a fresh
leg 1 and its own declaration is planned in the stage-1c plan.
