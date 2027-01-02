# Clean retrain stage 2: erratum and code fixes after the declaration review (no limit changed)

Written 2027-01-02, after the independent review of the declared rule (`reports/clean_retrain_stage2_rule.md`, declared
05:25 UTC at c6afdec, SHA-256 `e94b5d71…`) and **before any stage-2 pod ran**. The declared rule file is unchanged.

**No limit, margin, tier, set, draw range, schedule, threshold or gain changes.** The fixes make the read compute what
the declared text already says. The review returned "fix blockers, then re-freeze the bundle with a note that no limit
moved, then smoke". The bundle is re-frozen at the commit that carries this file, and the smoke runs on it.

## Code fixes (`scripts/clean_prior_s2_read.py`; tests and mutants in `tests/test_clean_prior_s2_read.py`, 25 of 25 mutants killed)

| Review item | What the declared rule says | Fix |
|---|---|---|
| **B1** | C is leg 2's last checkpoint, step 21000 (section 6). P0's `run.json` release block is a pin (section 5) | Outside a smoke, C must be `training-runs/tokens-rvq-clean-s2-p0-f12/checkpoints/step-00021000.pt`. Its `run.json` must show release-clean, tokenizer T-c′, the clean mix, init from leg 1's step 20000, and 21,000 steps. Every output records C's key, C's SHA-256 and the code digest, and the verdict requires one C everywhere |
| **B2** | Pins: S, the clean stage-2 model, r-clean, the gains, T-c′, the code digest. Void if the arms' frame counts differ (section 5) | The verdict computes each pin from what the outputs recorded: S `8eb2635c…`, model `31d7e8fb…`, r-clean `770286ea…`, C's refitted gains, W's d2 gains, one C, one code digest. It also counts caption-draws whose two arms differ in frames; any such caption-draw voids the read |
| **B3** | Void above 1% of non-empty caption-draws missing **in either arm**, or above 5% in any draw (sections 4 and 5) | The missing share is computed per arm, and the larger arm decides (it was averaged over the two arms) |
| **B4** | The W read covers the r-clean entries with a v2 label (section 3) | The verdict voids unless both arms' word outputs cover exactly the `entries` phase's W-read entry list. **The count is whatever that list holds when the entries phase runs**; the rule said "pinned at declaration" and gave no number |
| N7 | A missing reading is left out of that caption-draw for both arms (section 4) | One mask, "both arms present", applies to P, A, G2, G3 and WA |

## Clarifications (the declared text stands; these state how it is applied)

1. **Leg 1 with a non-finite loss.** The trainer raises an error. That is C2's "non-finite loss" condition, so it is a
   **C2 stop, never an infrastructure rerun**.
2. **Rerunning after a failure in leg 2.** The chain script cannot be rerun as a whole, because its check outputs are
   write-once. Leg 2 is retried directly (`LEG=f12 INIT_SHA=… runpod/fleet/clean_prior_s2.sh`), at most once, within
   the $130 bound.
3. **Section 10's lead-in** cites `stage2_cost(1223, 16, …)`. The table and the total ($93.9) are the 24-draw figures,
   which apply. **Section 8a's** "against the read's 16" means 24.
4. **Money.** The only caps are $6/h of total Runpod spend and the $130 bound. "At most 4 L40S at once" in section 10 is
   not a limit. The owner confirmed billing is settled (coordinator, 2027-01-02).
5. **The draw check** (section 2) was repeated for 301–340 at this re-freeze: `reports/clean_retrain_s2_draw_check.json`.
6. **The ledger row's** "running" means declared. The pods start after this re-freeze.
7. **Smoke outputs.** The pod smoke writes its read outputs and logs under `round20/clean-prior-s2/smoke/<stamp>/` only.
   Its runs are stamped `tokens-rvq-clean-s2-p0-*-<stamp>-smoke`.

## Smoke 20270102T0541 found two loading defects (fixed; no limit changed)

The first pod smoke on bab0a8b ran the training chain end to end: both 300-step legs, the C1/C2/health checks
(recorded with T-c′'s refitted gains), and `CHAIN-DONE 0`. The read phases then found two defects:
- `references` ran the round trip with the tokenizer on the GPU and the clip on the CPU. It now runs on a CPU copy of
  the tokenizer.
- Arm C was loaded with `decoder_gains=False`, which `load_generator` refuses for a tokenizer without accepted gains.
  C is now loaded as is (it must have no accepted gains), then post-processed with the refitted gains.

The bundle is re-frozen at the fix commit, and the smoke is repeated on it with a new stamp.

## Smoke 20270102T0612 found one setup defect (fixed; no limit changed)

The second smoke ran the chain, then the entries, references and words phases for both arms. The sentences phase
stopped: `transformers` was not installed, and instrument v1 (T5) needs it. The read's pod script now installs
`transformers==4.57.6` and sentencepiece before the sentences phase, the version W5's and the L-confirm read's jobs
pin. The bundle is re-frozen, and the smoke is repeated.
