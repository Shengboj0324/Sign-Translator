# W5 phase 2: declared rule for the variant read on D20 (DRAFT)

**Status: DRAFT, not declared.** No clock time is written here; the owner stamps it. Before any read: the owner's stamp, an independent review of this rule and of the code (`--core-squeeze-cap`, `runpod/fleet/w5_variants.sh`, `scripts/w5_variant_verdict.py`), an independent review of the wrist span named in (a), and `W5_DECLARED` set in the job file to the plan commit that declares it. Evaluation only: nothing trains and nothing is generated.

## 1. Arms

All four are the official composition form's words: W14b, best of 16 by v3d, gains on, r10 vocabulary, from the stored word cache `round20/phase-a/cache-w14b-r10/index.json` (sha `d316d544…`, choice 16), stage-2 model `42389ca4…`, sign-fitted timing, `core_crossfade@predicted` (duration model −0.083, 0.3691, 18,289), D20's 500 sentences (sha `d311703b…`).

| Arm | Options | Expected motion, known before the read (W5 split, reproduced through the run's own code) |
|---|---|---|
| official | `--core-margin 0.1` | 1.753 raw pooled, 2.00× real; length 1.198× true |
| V1 | `--core-margin 0` | 1.445, 1.65×; length +0% |
| V2 | `--core-margin 0 --core-squeeze-cap 1.5` | 1.370, 1.56×; length +4.0% |
| V3 | `--core-margin 0 --core-squeeze-cap 1.25` | 1.293, 1.48×; length +9.8% |

The cap raises each core to at least ceil((N − 1)/cap) + 1 frames (N: its clip's own frames); joins keep their frames and the sentence grows by what the cores gain. A capped run also reads `blank@capped`, the blank at each clip's capped length.

**Draws: one, the stored cache.** This follows precedent for this form: the official form's D20 reads (`a4-w14b-n16-r10`, `a10-predicted-gains-r10`) used this one cache. The eight-draw read (A5) was another form (no gains, added words), and no gains-on draw beyond this cache exists. The arms differ only in motion on identical words, so word-draw noise enters each paired difference less than it enters a level. That is an argument, not a measurement. The eight-draw version is an owner option (section 6).

## 2. Instruments

Following Round 20 precedent for composition decisions (A4, A7, a9, A1, A3, A5): **instrument v1** (`back-translator-kp2d-uwb-ft-v1`, step 9000) for BLEU and likelihood margin, and **recogniser v2** as a spotting guard. Parent and mirror were used only in report-only reads (parent-controls, parent_comp) and never decided a composition form, so they don't enter this rule. Back-translator v2 was not accepted and doesn't enter it either.

## 3. Measures and decision rule

All are read on `core_crossfade@predicted`, each variant against the official arm read on the same pod in the same run.

**(a) Wrist.** The pooled raw wrist speed must lie inside the declared real-signer span's raw pooled range, **0.859–1.546** shoulder widths per second. This is the mean over clips of `keypoint_statistics.wrist_speed`, the merged report's `motion[form].wrist_speed`.
- **Span status:** it comes from "Real-signer wrist span, rerun with clips counted" (plan, 2026-11-01). That rerun is **unreviewed and read by no rule.** Its first version was held by review.
- D20's own signers mostly fail this span (D20 pooled passes 2 of 6 readings), and the owner is to see this before any claim uses it.
- **This rule needs that span's independent review before the stamp.** If the review changes the range, the stamped numbers change before any read.
- The other five readings (raw left and right; 3 Hz pooled, left and right) are reported and don't decide. Known from W5: V1, V2 and V3 sit inside on 6 of 6; the official form on 2 of 6.

**(b) Likelihood margin, primary.** Per sentence: the reference log-likelihood per token minus that of the blank at the form's own length (`blank@predicted`; for V2 and V3, `blank@capped`). This is Round 20's metric with its blank at the form's own length: in a10, 20% more length moved form and blank alike (form minus blank +0.002).
- **Test:** the mean paired difference, variant minus official. Percentile bootstrap over sentences, 10,000 resamples, seed 0.
- **Pass:** the lower bound at level 0.025/3 (one-sided) lies above **−0.020 nats**.

**(c) BLEU.** The paired corpus-BLEU difference, variant minus official, with the pilot's paired bootstrap, 10,000 draws, seed 0.
- **Pass:** the lower bound at the same adjusted level lies above **−0.50 BLEU**.
- **Raw, not length-adjusted:** a longer arm is not credited. BLEU minus its own-length blank's BLEU is reported and doesn't decide.

**(d) Guard, as in every Round 20 composition rule.** Recogniser v2's paired own-word recall difference must have a 95% lower bound above −0.02.

**Adoption.** A variant passing (a), (b), (c) and (d) is eligible. If several pass, the order of preference is:
1. least length added over the official form (pooled frames);
2. then the higher likelihood-margin point estimate.

On the expected lengths that order is V1, then V2, then V3. The adopted variant becomes **the official composition form** for later reads.

**Multiplicity.**
- Three variants are compared with the official form. Each instrument condition is tested one-sided at 0.025/3 (Bonferroni; z 2.394 rather than 1.96).
- (b) and (c) are both required, an intersection-union test, so they need no further split.
- (a) is an exact property of the composed states, already known, and isn't a test.
- (d) keeps its precedent level, which only makes adoption harder.

**Void.** No arm is adopted, and the reason is recorded, if any of these holds (`scripts/w5_variant_verdict.py`):
- any setting differs from section 1;
- real, blank or blank@predicted hypotheses or likelihoods aren't identical across the four reports;
- fewer than 500 clips;
- the official arm fails to reproduce the stored a10 shard's motion and plans on every clip. The job stops in that case.

If only the official arm's main-form hypotheses differ from the stored a10, with equal motion, that's an alert and not a void: all arms are paired within the pod.

**Reruns.** A job failure before an arm's merged report is stored reruns that arm on the same pod type. A stored merged report is final. No arm is replaced, and no other margin or cap is read under this rule.

**If none passes.** The official form stays. No other margin or cap value, and no re-read of these arms, follows on D20 under this rule. The next motion lever (velocity-limited joins with margin 0, from the W5 split) needs its own declaration. The failed checks are reported. A failure isn't evidence that the variants are worse: see the power in section 4.

**Scope.**
- Results are **report only for raters.** The rater pilot's declared arms, draw and packets don't change. An adopted form reaches a rater read only by a later decision of the owner and the board.
- **C20 and the reserve (at most 562 sentences) are not read.** Neither are How2Sign's test partition or signer c00.
- No M1 claim and no release-bar claim follow. The release bar also needs unseen signers, raters, and a reviewed span.

## 4. Why these margins: variance in stored Round 20 paired reads

These are same-word, motion-only paired reads on D20 through v1, recomputed from stored merged reports (read-only). Likelihood is against the blank at each form's own length.

| Stored pair (D20, 500 sentences) | Likelihood: SD per sentence | Likelihood: SE of mean | BLEU: bootstrap SE |
|---|---|---|---|
| hold − margin0 @predicted (comp-a) | 0.146 | 0.0065 | 0.165 |
| left 0.5 − margin0 @predicted | 0.130 | 0.0058 | 0.178 |
| both 0.7 − margin0 @predicted | 0.103 | 0.0046 | 0.173 |
| a10 gains: @predicted − true length | 0.141 | 0.0063 | 0.174 |
| a10 no gains: @predicted − true length | 0.125 | 0.0056 | 0.187 |
| a7 − a0, same codes, true length | 0.076 | 0.0034 | 0.128 |
| a9 @lowpass 6 Hz − a9 | 0.041 | 0.0018 | 0.137 |

The core-margin and cap changes touch every word's core, so they are closest to the first five rows (predicted timing, whole-arm motion changes): likelihood SE 0.0046–0.0065 and BLEU SE 0.165–0.187.

**Likelihood margin, 0.020 nats.**
- **Derivation:** the smallest round margin that gives at least 75% power to pass a truly equal arm at the adjusted level, over that SE range: δ ≥ (2.394 + 0.674) × 0.0065.
- **Power for an equal arm:** 75% at SE 0.0065, 85% at 0.0058, 98% at 0.0046.
- **Scale:** 0.020 is 6.8% of real signing's margin over blank on D20 (+0.292). It is 30% of the official form's own margin over blank@predicted (+0.0665 [+0.036, +0.097]).
- **Stricter alternative, for the owner before stamping:** 0.015 nats. Round 20's declared "smallest effect worth naming" (V0, V1: 5% of real's gap). Its power for an equal arm is only 46–81%, so an equally good speed fix would often fail.

**BLEU margin, 0.50.**
- **Precedent:** round 5 rule D, amendment 2, and the path read's 0.5 BLEU case.
- **Power for an equal arm:** 61–74% at the adjusted level. A power-matched margin would be 3.24 × 0.175 ≈ 0.57.
- **Limit, stated plainly:** BLEU can't resolve a meaningful loss here. The official form's BLEU lead over blank@predicted is itself only +0.426 [+0.044, +0.794], so a 0.5 margin guards only against a large loss. Likelihood is the primary measure, as A4's finding advised (draw-to-draw BLEU SD 0.237, likelihood far steadier).

**Joint power.** Requiring both is below each alone, roughly 0.45–0.7 for a truly equal arm. A failed read is therefore weak evidence of harm.

## 5. Known when written

- **W5 split, motion only:** every variant's wrist speed and length above, and that all three sit inside the span on 6 of 6 readings. Condition (a) is therefore known to pass for V1–V3 and to fail for the official form. It is a floor, not evidence.
- **Unpaired stored reads on the no-gains words** (a9's cache):
  - margin 0 (`comp-a/a1-margin0`): BLEU 2.183, likelihood minus blank@predicted +0.0764, wrist 1.533×;
  - margin 0.1 (`a10-predicted-nogains-r10`): BLEU 2.241, +0.0878, wrist 1.84×.
  - Unpaired, margin 0 read −0.058 BLEU and −0.011 nats there.
  - **The paired version of that comparison exists in stored reports and was not computed.** It is reserved as a report-only consistency read after this verdict, and decides nothing.
- **The variance table** in section 4, with those pairs' own point estimates (other levers). The margins were set after these were known.
- **No read of any variant here exists.** The code has run only on the synthetic test store and, motion only, on D20 locally (section 7).

## 6. Compute and run plan (nothing launched)

**Where these reads ran before.**
- `a10-predicted-gains-r10`: one GPU pod, L40S, transformers 4.57.6 (job log `training-runs/jobs/a10-gains-gfzuuol43vy2a7.out`). Its shard records compose 134 s and translation done at 673 s; the run ended at 1,740 s, about 29 min for one arm.
- L40S today: $0.79/h community, $1.09/h secure (Runpod catalog).

**This read.**
- One L40S pod runs all four arms in sequence, so every pair shares one environment. Each arm is one shard (`--shards 1`, block 32), as a10.
- Estimate (not measured): about 4 × 30 min, plus about 10% for `blank@capped` on V2 and V3, plus boot, install and pins (about 15 min), plus the smoke (about 10 min). **About 2.5 h.**
- **Cost:** about $2.0 community or about $2.75 secure, against the $5/h cap: one pod at ≤ $1.09/h.
- The verdict runs in CPU minutes, on the pod at the end of the job or on the Mac.

**Exact steps, after the stamp and the reviews.** Times are UTC. Credentials are read only via `.env.r2.local` and the ops scripts.

1. Commit the stamped rule to `docs/NEXT_PHASE_PLAN.md`. Set `W5_DECLARED="<that commit>"` in `runpod/fleet/w5_variants.sh`. Review, then merge to main.
2. `bash ~/.sign-translator-ops/make_bundle.sh`, and check that the bundle line names the merge.
3. Smoke, which reads 5 real D20 clips under `round20/w5-variants/smoke/<stamp>/`, decides nothing, and is checked against the stored a10 shard's first 5 clips:
   `cd ~/.sign-translator-ops && GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 BAD_DCS="US-NC-1 US-MO-1" DCS="SECURE: COMMUNITY:" bash run_job_pod.sh w5-smoke "SMOKE=1 bash runpod/fleet/w5_variants.sh" >> job_w5-smoke.log 2>&1`
   It must end `W5-VARIANTS-DONE 0` with no ALERT.
4. Full run:
   `cd ~/.sign-translator-ops && GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 BAD_DCS="US-NC-1 US-MO-1" DCS="SECURE: COMMUNITY:" bash run_job_pod.sh w5-variants "bash runpod/fleet/w5_variants.sh" >> job_w5-variants.log 2>&1`
   - **Outputs, write-once** under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/w5-variants/`:
     - `w5-{official,v1,v2,v3}-r10-shard0.json` and `.json`;
     - `w5-official-r10-reproduces.json`;
     - `w5-verdict.json`.
   - **Resuming:** a stored arm is skipped on a rerun. The official arm's check must be stored before any variant runs.
5. Verify GPU and CPU use while it runs (idle-pod rule). The pod is deleted by `run_job_pod.sh` after the R2 log check. Record the hashes and the verdict in the ledger and the plan.

**Owner option, not in this rule: eight draws.** Seven new gains-on best-of-16 caches of D20's entries, at about 3.9 L40S-hours each (Round 20's 2,892 samples per hour on 4 processes), plus 28 arm reads.
- **Cost:** about 41 GPU-hours, about $32–45.
- **Time:** about a day on 4 pods.
- It would need its own declaration: a t interval over draws, as A5's.

## 7. Code and checks behind this draft

- **`--core-squeeze-cap`** in `scripts/round15_compose_eval.py`, through `round15_stage2.render_form` into `compositional_grammar.cap_core_squeeze`.
  - Off by default. A run without it is byte-identical to main c8a14db on the synthetic store: 32 state hashes, the shard (timing fields aside) and the merged report.
  - Refused with other timings, `--retime continuous`, export, and with more than one variant at predicted timing.
  - Pairing (`round20_compare`) requires the cap to be declared as a difference.
- **Motion reproduced through the run's own parser and render path** on all 500 D20 clips (`scripts/w5/variant_motion.py`, local, R2 read-only).
  - The official arm equals the stored a10 per-clip wrist speed and frames on every clip.
  - Ratios to real (494 clips with words) and lengths over true: official 2.002× / 1.198; V1 1.650× / 1.198; V2 1.565× / 1.246; V3 1.477× / 1.316. These match the W5 report's 1.65× +0%, 1.56× +4%, 1.48× +10%.
  - The cap's invariants held on every clip: no core over the cap, joins unchanged, and length grows by the cores' frames.
