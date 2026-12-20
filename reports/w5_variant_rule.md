# W5 phase 2: declared rule for the variant read on D20

**Status: DECLARED 2026-12-20 15:03 UTC**, by the coordinator under the owner's delegation (owner rules of 2026-12-20: full autonomy, accuracy first). Written before any of the 24 draws exists and before any variant is read on instruments. Code: merge 2dc03f5 (branch commits 8e00f79 to 90981d2).

**Reviews done before this declaration:** three independent passes on the code and this rule (go with fixes; all fixes applied; final pass on 90981d2: go after the 32-clip recheck fix), including the wrist span (definition identical to the arms' measure, bounds reproduced, judged a floor only) and a simulation of the two-way bootstrap's calibration.

The design is the coordinator's decision: 24 fresh draws (9–32), likelihood margin 0.015 nats, BLEU margin 0.50, Bonferroni over the three variants, the recogniser spotting guard, and the a10 single draw as a reproduction check only.

**Before any read (all done except the last, which follows this commit):** the stamp; independent reviews of this rule, the code and the wrist span; `W5_DECLARED` set in the job file to the commit that declares this rule.

Evaluation only: nothing trains. The only generation is the 24 word caches, made with the official recipe.

**Rationale for this design.**
- **Target B needs a wrist fix:** the official form fails the wrist span (1.753 raw pooled against a top of 1.546), so a deployable build needs one.
- **Strict margins need many draws:** accuracy and model performance come first, so the margins are strict, and strict margins need the draw-to-draw variation averaged away (section 4).
- **The caches are reusable:** the 24 best-of-16 caches serve every later D20 comparison of composition forms.

## 1. Arms and draws

| Arm | Options | Motion on the stored draw, known before the read (W5 split, through the run's own code) |
|---|---|---|
| official | `--core-margin 0.1` | 1.753 raw pooled, 2.00× real; length 1.198× true |
| V1 | `--core-margin 0` | 1.445, 1.65×; length +0% |
| V2 | `--core-margin 0 --core-squeeze-cap 1.5` | 1.370, 1.56×; length +4.0% |
| V3 | `--core-margin 0 --core-squeeze-cap 1.25` | 1.293, 1.48×; length +9.8% |

The cap raises each core to at least ceil((N − 1)/cap) + 1 frames, where N is its clip's own frames. Joins keep their frames, and the sentence grows by what the cores gain. A capped run also reads `blank@capped`, the blank at each clip's capped length.

**Everything else is a10's own list:**
- r10 vocabulary; stage-2 model `42389ca4…`;
- sign-fitted timing; `core_crossfade@predicted` (duration model −0.083, 0.3691, 18,289);
- D20's 500 sentences (sha `d311703b…`).

**Draws 9 to 32, 24 in all.**
- **Recipe:** each is a fresh word cache of D20's entries with the official recipe: `round20_word_cache.py run --draw K`, W14b step 30000, gains on, 16 samples per entry, choices 4, 8 and 16 by v3d.
- **Seeds:** sample k's seed is `rerank.rerank_seeds(round20_lib.draw_seed(entry, K), 16)[k]`, which belongs to no other run.
- **Draws 1–8 are not used.** The same seeds give A5's codes, because the gains change only the decode, and those draws were read under another form.
- **Each draw's four arms** are composed from that draw's cache only (best of 16), on the same pod.

**The stored cache (a10's single draw) is a reproduction check only, and counts in no mean.** D20 chose the official arm on it.
- **Check, per pod and attempt:** the pod first reads the official arm on the stored cache, pod 0 on all 500 clips and pods 1–3 on the first 32.
- **Same motion:** the read must equal the stored `a10-predicted-gains-r10` shard exactly in motion and plans.
- **Whole batches:** checks read whole translator batches of 32 clips (the block of every stored read), because a shorter run is another batch shape. The stored 5-clip smokes of a10 and a0 each differ from their full read on one clip's blank likelihood by 1e-5 on the same pod.
- **Same environment:** real, blank and blank@predicted must also read exactly as stored. Their hypotheses must be identical on every checked clip and their per-clip likelihoods (own reference, token count) exactly equal (`scripts/w5_pod_check.py`). Otherwise that pod runs nothing else.
- **Only the main form differs:** if only the main-form hypotheses differ, with equal motion, that is an alert.
- **Resumed or replacement pod:** when the check is stored, a 32-clip recheck runs first under a stamped key, so the pod is checked before any draw. The smoke's check is also 32 clips.

**Attempts (A5's pattern).** `W5_ATTEMPT` (1–5) names an attempt:
- **Keys:** caches go under `draw{K}-cache/attempt{A}`, arms under `draw{K}-attempt{A}-*`.
- **Seeds:** every attempt keeps the draw's own seeds. After a device mismatch, a new attempt redraws the same samples on a checked device, and a draw's seeds are never replaced.
- **Final draws:** a draw whose four merged arms are stored under any attempt is final and skipped.
- **When a new attempt starts:** only after a logged failure of the previous attempt (a job ALERT, a failed check, or a device mismatch). The failure and its log are recorded in the ledger before the new attempt is launched.
- **Two complete attempts** for one draw are refused by the verdict. Every partial attempt it ignores is listed in the verdict (`ignored_partial_attempts`).
- **The verdict** reads each draw's one complete attempt (by its `draw` field and attempt key), and refuses a draw with none or two.

## 2. Instruments

As in every Round 20 composition decision:
- **instrument v1** (`back-translator-kp2d-uwb-ft-v1`, step 9000) decides on BLEU and likelihood margin;
- **recogniser v2** is the spotting guard.

Parent and mirror were used only in report-only reads and never decided a composition form, so they don't enter. Back-translator v2 was not accepted.

## 3. Rule

Each variant is compared with the official arm draw by draw, then averaged over the 24 draws (`scripts/w5_variant_verdict.py`).

**(a) Wrist: all six readings, as the owner's amended definition says** (plan, "Release bar: wrist condition moved to the real-signer span", 2026-11-01). For each reading, the mean over draws of each draw's clip mean must lie inside the span: pooled, left and right wrist speed, raw and at 3 Hz.
- **The read:** each composed `core_crossfade@predicted` clip is read by the span script's own clip read (`wrist_by_signer.clip_row`, via `round15_compose_eval --wrist-span-read`). Units are shoulder widths per second.
- **The span, pinned exactly** (no rounding): `reports/wrist_by_signer.json` sha `78909b93…` (`real_signer_span.span`), made by `scripts/wrist_by_signer.py` at 5d38e92 on branch `comp-a6`. Both files are now on this branch.

| Reading | Raw | 3 Hz |
|---|---|---|
| Pooled | 0.85933–1.54568 | 0.72822–1.36361 |
| Left | 0.90985–1.61506 | 0.77157–1.39871 |
| Right | 0.79564–1.60822 | 0.67013–1.28867 |

- **Span status:** the span was independently reviewed (definition identical to the arms' measure, bounds reproduced from the 75 group means, top-of-span bootstrap [1.404, 1.786]) and judged not fit as a discriminating gate; it is used only as a necessary floor, on all six readings.
- **(a) is a necessary floor, not the discriminating test.** On the stored draw, V1–V3 sit inside on 6 of 6 and the official form on 2 of 6. The span is weak in three ways:
  - **Its top is fragile.** The raw pooled p90 has a group-bootstrap 95% interval of [1.40, 1.79] (10,000 resamples of the 75 groups). V2 (1.370) and V3 (1.293) stay inside even at the interval's low end; V1 (1.445) does not.
  - **It is partly circular.** 66 of its 75 groups are YouTube channels, and YouTube clips are in the generator's training mix.
  - **D20's own signers sit below it.** c01 and c05 pass 0 of 6, c03 5 of 6, D20 pooled 2 of 6. A form inside it isn't shown to move like these signers.

**(b) Likelihood margin, primary.** Per sentence: the reference log-likelihood per token minus that of the blank at the form's own length (`blank@predicted`, or `blank@capped` for V2 and V3). The statistic is the mean over draws of each draw's sentence mean of variant minus official.
- **Bootstrap:** two-way percentile bootstrap, 10,000 resamples, seed 0. Each resample takes 24 draws and 500 sentences with replacement, independently.
- **Calibration, checked by simulation in the second independent review:** the two-way bootstrap's adjusted bound gave false-pass rates of 0.80%, 0.20% and 0.20% in the review's three simulated settings, against the nominal 0.83% (0.025/3). It is not anti-conservative there.
- **Pass:** the lower bound at **0.025/3** (one-sided) above **−0.015 nats**.
- **Reported, not deciding:** the t interval over the 24 per-draw means.

**(c) BLEU.** Per draw, the corpus-BLEU difference variant minus official on the resampled sentences, averaged over the resampled draws, with the same resamples and level.
- **Pass:** the lower bound above **−0.50 BLEU**.
- **Raw BLEU can credit length:** a longer arm (V2 +4%, V3 +10%) tends to get longer translations and so a smaller brevity penalty. Raw BLEU therefore includes that gain.
- **Length-matched, report only:** BLEU over the blank at the form's own length (`blank@capped` for V2 and V3, `blank@predicted` otherwise), compared with the official form's BLEU over its own blank, is reported beside it with the same bootstrap and decides nothing.

**(d) Guard, as A5.** Recogniser v2's paired own-word recall difference, with the same two-way bootstrap. The 95% lower bound must be above −0.02.

**Adoption.** A variant passing (a), (b), (c) and (d) is eligible. If several pass, the order of preference is:
1. fewest frames over all draws (least length added);
2. then the higher likelihood-margin point estimate.

On the expected lengths that order is V1, then V2, then V3. The adopted variant becomes **the official composition form** for later reads.

**Multiplicity.**
- Three variants are compared with the official form. Each instrument condition is tested one-sided at 0.025/3 (Bonferroni; z 2.394).
- (b) and (c) are both required, an intersection-union test, so they need no further split.
- (a) is a property of the composed states, not a test.
- (d) keeps its precedent level, which only makes adoption harder.

**Refused, nothing written.** Any of these stops the verdict (besides the W14b checkpoint's hash, which it pins):
- a declared draw or arm missing;
- a draw named twice, or two draws on one cache;
- a report whose cache isn't its draw's;
- clip sets (ids and references, in order) not identical across every report;
- the reproduction or environment check of a draw's pod and attempt missing or not exact;
- a draw with no complete attempt, or two.

**Void, written, no arm adopted. The verdict then prints an ALERT line and exits non-zero**, and the job fails, now and on any rerun that finds it stored.
- any setting not as section 1 says, including a missing span read;
- a draw's cache not holding the official recipe: W14b step 30000, the W14b generator mix, v3d choosing, 16 samples, choices 4, 8 and 16, gains on, its own draw, D20's entries; or a report's cache hash not the stored index's;
- real, blank or blank@predicted hypotheses or likelihoods not identical across all 96 reports, which would mean another environment.

**Incomplete and reruns.**
- Fewer than 24 finished draws is incomplete, not a smaller test.
- Every key is written once. A job failure resumes from what is stored: cache shards, the cache index, arm shards and merged arms.
- No draw is replaced or added after any result.

**If none passes.** The official form stays. No other margin or cap is read on D20 under this rule. The next motion lever, velocity-limited joins with margin 0, needs its own declaration.

**Scope.**
- Results are **report only for raters.** The rater pilot's declared arms, draw and packets don't change. An adopted form reaches a rater read only by a later decision of the owner and the board.
- **C20 and the reserve (at most 562 sentences) are not read.** Neither are How2Sign's test partition or signer c00.
- No M1 claim and no release-bar claim follow. The release bar also needs unseen signers, raters, and a reviewed span.

## 4. Power for a truly equal arm

**One-draw standard errors.** Recomputed from stored same-word, motion-only paired reads on D20 through v1 (read only):

| Stored pair (D20, 500 sentences) | Likelihood: SD per sentence | Likelihood: SE of mean | BLEU: bootstrap SE |
|---|---|---|---|
| hold − margin0 @predicted (comp-a) | 0.146 | 0.0065 | 0.165 |
| left 0.5 − margin0 @predicted | 0.130 | 0.0058 | 0.178 |
| both 0.7 − margin0 @predicted | 0.103 | 0.0046 | 0.173 |
| a10 gains: @predicted − true length | 0.141 | 0.0063 | 0.174 |
| a10 no gains: @predicted − true length | 0.125 | 0.0056 | 0.187 |
| a7 − a0, same codes, true length | 0.076 | 0.0034 | 0.128 |
| a9 @lowpass 6 Hz − a9 | 0.041 | 0.0018 | 0.137 |

These give a central SE of 0.0058 for likelihood and 0.175 for BLEU, or 0.0065 and 0.187 conservatively.

**Draw-to-draw variance, from two stored eight-draw paired reads.** Two-way random-effects decomposition of per-sentence likelihood differences, and a sentence bootstrap of corpus BLEU:

| Proxy, D20, v1, 8 draws | Likelihood: sentence share ρ | Likelihood: draw SD / one-draw SE | BLEU: ρ | BLEU: draw SD / one-draw SE |
|---|---|---|---|---|
| A5: top10 − margin0 (added words, no gains) | 0.27 | 2.39 | 0.02 | 0.75 |
| parent-controls on v1: composition shuffled − composition (same words, order) | 0.41 | 1.46 | 0.16 | 0.96 |

**What the proxies can and can't show.**
- A5 is a usable proxy for draw-to-draw variance: same sentences, same recipe with fresh seeds per draw, same instrument.
- **Limit 1:** both levers change content (new words; word order). The core margin and cap change only timing on identical words, so their draw component is probably smaller. It is unmeasured.
- **Limit 2:** A5 is the no-gains form.
- **Limit 3:** eight draws estimate a draw SD only roughly (about ±25–35%).

**Planning formula.** With r = draw SD / SE₁,

SE_K = SE₁ · √(ρ + (1 − ρ)/K + r²/K)

which equals √(σ²_sentence/S + σ²_draw/K + σ²_residual/(S·K)). A test checks that the verdict's two-way bootstrap reproduces it on a fixture. Joint power is the product of the likelihood and BLEU powers, which errs low.

**Joint power.** Central SE, with conservative SE in brackets. Each column heading is likelihood margin / BLEU margin.

| Draws | Draw effect | 0.010 / 0.30 | 0.010 / 0.50 | 0.015 / 0.30 | 0.015 / 0.50 |
|---|---|---|---|---|---|
| 1 | A5 / shuffle | ≤0.01 | ≤0.03 | ≤0.02 | 0.04 / 0.07 |
| 8 | A5 / shuffle | 0.21 / 0.22 | 0.23 / 0.34 | 0.49 / 0.47 | 0.54 / 0.72 |
| 8 | none | 0.68 | 0.68 | 0.96 | 0.97 |
| 16 | A5 / shuffle | 0.38 / 0.37 | 0.39 / 0.45 | 0.77 / 0.69 | 0.78 / 0.84 |
| **24** | **A5 / shuffle** | 0.48 / 0.44 | 0.48 / 0.50 | 0.87 / 0.77 | **0.87 / 0.88 (0.77 / 0.79)** |
| 24 | none | 0.78 | 0.78 | 0.99 | 0.99 |
| 32 | A5 / shuffle | 0.55 / 0.47 | 0.55 / 0.53 | 0.92 / 0.81 | 0.92 / 0.90 (0.83 / 0.82) |

**Reading the table.**
- **0.010 nats can't reach 80%** on 500 sentences: the sentence part of the SE doesn't shrink with draws.
- **0.30 BLEU** needs 32 or more draws and still misses with conservative SE.
- **The chosen design** (24 draws, 0.015 / 0.50) has 0.87–0.88 joint power under either proxy with central SE, 0.77–0.79 with conservative SE, and about 0.99 if these motion levers have no draw effect.
- A failed read is weak evidence of harm, at most about one in eight for an equal arm.

## 5. Known when written

- **W5 split, motion only, on the stored draw:** every arm's wrist speed and length, and that V1–V3 sit inside the span on 6 of 6 readings. Condition (a) is expected to pass for them and fail for the official form. It is a floor, not evidence.
- **Unpaired stored reads on the no-gains words** (a9's cache):
  - margin 0: BLEU 2.183, likelihood minus blank@predicted +0.0764, wrist 1.533×;
  - margin 0.1: BLEU 2.241, +0.0878, wrist 1.84×.
  - Unpaired, margin 0 read −0.011 nats there.
  - **The paired version exists in stored reports and was not computed.** It is reserved as a report-only consistency read after this verdict, and decides nothing.
- **Both variance tables** above, with those pairs' own point estimates (other levers). The margins were set after these were known, and the draft's first margin (0.020) was tightened to 0.015.
- **No read of any variant exists, and no fresh gains-on draw exists.** The code has run only on the synthetic test store and, motion only, on D20 locally (section 7).

## 6. Compute and run plan (nothing launched)

**Cost.**
- **Rates:** the cache takes about 3.9 L40S-hours per draw (705 entries × 16 samples at Round 20's 2,892 samples per hour on 4 processes), and each arm read about 30 min (a10: 1,740 s). So each draw takes about 5.9 GPU-hours.
- **Pods:** four L40S secure pods at $1.09/h, **$4.36/h in all**, under $5.
- **Totals:** about 143 GPU-hours including the reproduction checks, **about $156**, **about 36 h** of wall time. These are estimates from measured rates, not measured for these jobs.
- **Verdict:** CPU, about 2 min. Storage is about 24 caches plus 96 arm reports in R2.

**Layout.**
- Pod p runs draws p+9, p+13, p+17, p+21, p+25 and p+29, in turn, after its reproduction check.
- Per draw: the cache as 4 shard processes on the pod's GPU (`--shards 4`), merged, then official, V1, V2 and V3. Each arm is a single-shard `round15_compose_eval` run on that draw's cache plus a `--report-only` merge.
- **Keys**, write-once, under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/w5-variants/`:
  - `pod{p}-a10-official-shard0.json` and `pod{p}-a10-reproduces.json`;
  - `draw{K}-cache/` (shards and `index.json`);
  - `draw{K}-{official,v1,v2,v3}-r10{-shard0,}.json`;
  - `w5-verdict.json`.
- **Resuming:** the job tests every key before making it. A stored shard, index or arm is reused, and no key is ever rewritten. A draw's arms never run before its cache index is stored.
- **Cache shards:** they run in parallel, and the first failed shard stops the others at once.
- **Bounds:** every step runs under a timeout: check run 2 h, cache shard 8 h, arm run 2 h, merges and same-codes 30 min, verdict 2 h. A step past its limit fails the job, and a rerun resumes.
- **Disk:** each pod's check and each draw start only with at least 20 GB free on the working and temporary disks (`W5_MIN_FREE_GB`).

**Steps, after the stamp and the reviews.** Times are UTC. Credentials are read only via `.env.r2.local` and the ops scripts.

1. Commit the stamped rule to `docs/NEXT_PHASE_PLAN.md`. Set `W5_DECLARED="<that commit>"` in `runpod/fleet/w5_variants.sh`. Review, then merge to main.
2. `bash ~/.sign-translator-ops/make_bundle.sh`, and check that the bundle line names the merge.
3. Smoke on one pod. Pod 0 runs draw 9 on 5 clips with a 4-sample cache, under `round20/w5-variants/smoke/<stamp>/`, and decides nothing:
   ```
   cd ~/.sign-translator-ops && GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 BAD_DCS="US-NC-1 US-MO-1" DCS="SECURE:" \
     bash run_job_pod.sh w5-smoke "SMOKE=1 W5_PHASE=draws W5_POD=0 bash runpod/fleet/w5_variants.sh" >> job_w5-smoke.log 2>&1
   ```
   It must end `W5-VARIANTS-DONE 0` with no ALERT.
4. The four pods (the slot rule allows five):
   ```
   cd ~/.sign-translator-ops
   for p in 0 1 2 3; do
     GPU_STRICT=1 GPU="NVIDIA L40S" DISK=200 BAD_DCS="US-NC-1 US-MO-1" DCS="SECURE:" \
       bash run_job_pod.sh w5-draws-$p "W5_PHASE=draws W5_POD=$p bash runpod/fleet/w5_variants.sh" >> job_w5-draws-$p.log 2>&1 &
   done
   ```
   - Each pod ends `W5-VARIANTS-DONE 0`.
   - A pod that dies is relaunched with the same command. It resumes from its stored keys.
5. The verdict (CPU), after all four pods:
   ```
   CPU=8 DISK=50 bash run_job_pod.sh w5-verdict "W5_PHASE=verdict bash runpod/fleet/w5_variants.sh"
   ```
   It can also run on the Mac: `python scripts/w5_variant_verdict.py --draws 9-32 --declared <commit> --output-key …/w5-verdict.json`.
6. Verify GPU and CPU use while the pods run (idle-pod rule). The pods are deleted by `run_job_pod.sh` after the R2 log check. Record every hash and the verdict in the ledger and the plan.

## 7. Code and checks behind this draft

- **`--core-squeeze-cap`** in `scripts/round15_compose_eval.py`, through `round15_stage2.render_form` into `compositional_grammar.cap_core_squeeze`.
  - Off by default. A run without it is byte-identical to main c8a14db on the synthetic store: 32 state hashes, the shard (timing fields aside) and the merged report.
  - The cap is read as its decimal value (`Fraction(str(cap))`): cap 1.65 with N = 34 gives 21 frames, not 22.
  - Refused with other timings, `--retime continuous`, export, and with more than one variant at predicted timing.
  - Pairing (`round20_compare`) requires the cap to be declared as a difference, and reads a capped @predicted form against `blank@capped`.
- **Motion reproduced through the run's own parser and render path** on all 500 D20 clips of the stored draw (`scripts/w5/variant_motion.py`, local, R2 read-only).
  - The official arm equals the stored a10 per-clip wrist speed and frames on every clip.
  - Ratios to real and lengths over true: official 2.002× / 1.198; V1 1.650× / 1.198; V2 1.565× / 1.246; V3 1.477× / 1.316.
  - The cap's invariants held on every clip.
- **`runpod/fleet/w5_variants.sh`:** the four-pod, 24-draw job (sections 1 and 6).
- **`scripts/w5_variant_verdict.py`:** the rule in section 3, with the two-way bootstrap, refusals and void.
- **`--wrist-span-read`** (off by default) in `round15_compose_eval.py`: the span's six readings per clip, by `wrist_by_signer.clip_row`.
