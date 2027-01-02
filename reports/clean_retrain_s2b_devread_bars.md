# Clean retrain stage 2b: the G2 development read, bar and decision rule (written before it is computed)

Written 2027-01-02 11:15 UTC on branch `clean-retrain-s2b`, at the coordinator's decision of 11:2x UTC ("don't pick K
on a variance estimated from 4 draws; measure first"), after PT-L3 failed (0.524 at K = 24;
`reports/clean_retrain_stage2b_rule.md` section 8). Nothing of this read exists yet. The script
(`scripts/clean_s2b_devread.py`) is committed with this file, before any pod runs.

## 1. What is read

- **Material:** PT10's and PT-L2's spent development set (`devset.subset(n = 600)`: OpenASL captions of the L-confirm
  read, spent by that read), the 593 captions whose clean R+P+L selection is non-empty and that hold at least one
  recogniser-v2 label, in 220 videos. S (the declared set) is not read.
- **C:** the **stopped** stage-2 clean leg 1, step 20000 (`training-runs/tokens-rvq-clean-s2-p0-l11c/checkpoints/
  step-00020000.pt`, SHA-256 `843b8a71…`), T-c′'s refit gains. It is never C in a declared read (stage 2b retrains leg 1
  with seed 1). It stands in for "a clean prior over T-c′" to measure the **spread** of the C − W difference; its mean
  is reported, not used.
- **W:** W14b step 30000 (`0a689471…`), d2's accepted gains.
- **Sampling as the read:** the stage-2 read's own `load_arm` and `word_sample` (guidance 1.5, temperatures body and
  hands 1.1, face 1.0), one sample per entry per draw, seed `draw_seed(entry, draw)` for both arms; PT9's W-clean
  composition (R+P+L over r-clean, T* with `EMPTY_DENSITY` 1.1818, FL0.1, finger filter 5 Hz order 4), both arms
  composed identically.
- **Instrument:** recogniser v2 under the leg rule (`v2-leg-rule-v1`) for both arms; windows, hop and top-k of the
  read (`round15_compose_eval.SPOT`).
- **Draws: 911–926 (16).** 911–914 are PT10's and PT-L2's spent development draws (W regenerated at the same seeds;
  they give the control in section 4). 915–926 are new numbers in the development range; they are checked unused in R2
  and the repository before the pods start (`reports/clean_retrain_s2b_devread_draw_check.json`) and are never used by
  a declared read. 341–380 (stage 2b's declared draws) are not touched.

**Why 16 draws.** The decision uses the one-sided upper 80% bound of the per-draw SD, s × √((n − 1) / χ²₀.₂₀,ₙ₋₁). The
factor is 1.728 at 4 draws, 1.353 at 8, 1.255 at 12, **1.206 at 16**, 1.177 at 20 and 1.157 at 24. Past 16 each
further 4 draws buys under 3% of SD while costing as much as the first 4; at 16 the bound is within about 20% of the
estimate, against 73% with PT-L2's 4 draws.

## 2. Scores

Per caption i, draw k and arm a:
- **M1, own recall** (as declared in stage 2's read): the share of caption i's v2-label words that the recogniser
  spots in i's composed state (`sentence_word_spotting.score_form`).
- **M2, own − next recall:** M1 minus the recall of the **next** caption's words (the next of the 593 in subset order,
  cyclic) on the same state i.

The G2 difference is D(i, k) = score(C) − score(W), for M1 and M2 separately.

## 3. Analysis and decision rule

For each metric:
1. The per-draw means d_k of D over the 593 captions; their SD s (15 degrees of freedom); its upper 80% bound
   s₈₀ = 1.2064 × s (χ²₀.₂₀,₁₅ = 10.307).
2. D's components (`clean_s2_pt6.components` on the 16 × 593 matrix, videos as clusters): σ_e (within caption across
   draws), σ_c (the C × caption interaction), video ICC. The draw-common SD used is
   σ_g = √max(s₈₀² − σ_e² / 593, 0).
3. G2's pass probability under C = W at K draws: `simulate_reads` with mu 0 and (σ_c, ICC, σ_g, σ_e) of D itself (not
   doubled: D is already a difference), 1,222 simulated captions (611 videos × 2), 4,000 reads, seed 0; passes if the
   two-way lower bound > −0.02 (stage 2's G2 floor, unchanged, for either metric).
4. **Joint** P(≥ GO-ADEQUATE | C = W) = G2(K) × F(K) × W1 × W2 × N, with W1 = 1.00 (PT-L3), W2 = N = 1.00 (stage 2), and
   F(K) = A · G1 · G3 own · WA from stage 2's PT10 rows: 0.968 at 16, 0.979 at 24, 0.985 at 32, and 0.985 for every
   K > 32 (each factor rises with K, so this is conservative).
5. **K** = the smallest of {24, 32, 40, 48, 56, 64} whose joint ≥ 0.80.
6. **Metric:** M1 (as declared) unless M2 is **valid** (section 5) **and** has the higher power: a smaller K, or the same
   K with a higher joint there.
7. **If no K ≤ 64 reaches 0.80 with an eligible metric: STOP** (stage 2b is not declared; reported as failed).

The chosen K and metric go into the draft rule; the soft budget allows any K ≤ 64, with the reason recorded.

## 4. Controls and void (hard stops)

- **Reproduction:** W's rule-on M1 per-draw means at 911–914 within 0.01 of PT-L2's (0.5042, 0.4868, 0.5513, 0.5278).
  Generation here runs on GPU, PT-L2's on CPU; a larger difference stops the read until explained.
- **Completeness:** all 16 draws present, both arms, every one of the 593 captions, the same frame count in both arms
  for every caption-draw (the declared read's void condition), every output recording the leg rule.

## 5. M2's validity (argued now, checked on the read)

**Argument.** M1 asks whether a caption's own words are spotted. Part of M1 is not about meaning: longer or more active
motion gets more recogniser windows and more detections of any word, the recogniser's overall confidence shifts with a
draw's word samples, and a draw with strong samples lifts every caption it composes. The next caption's recall on the
same state measures exactly that non-specific detection, since its words were not signed. M2 = M1 − next is therefore
own-word spotting **corrected for non-specific detection**: the same construct (are the intended words there), made
specific. It is the form the project's RC0 reads v2–v7 used for their spotting guard (`reports/timed_vocab_rule.md`
line 220, "own-word recall minus next-sentence recall"). In a paired C − W difference, draw-wide shifts that raise both
terms cancel, which is why it may have less draw noise. M2 cannot reward a generator for spotting everything; it can
only be stricter than M1 on non-specific motion.

**Checks (all must hold, in each arm, or M2 is not eligible):**
- **V1, specificity exists:** mean next-caption recall ≤ 0.5 × mean own recall.
- **V2, same construct:** Pearson correlation between captions' M1 and M2 (each caption's mean over the 16 draws)
  ≥ 0.7.
- **V3, same direction:** the mean C − W difference of M2 has the same sign as M1's, or both are smaller than 0.01 in
  absolute value.

## 6. Reported, not decided on

Per-arm means of M1, M2 and next recall; C − W means with two-way intervals (the stopped leg 1's dev-set gap, not a
read of stage 2b's C); σ's for both metrics at the point estimate; the joint at every K for both metrics; the cost of
this read (pods, hours, $).

## 7. Run notes (added while the read ran; bar and decision rule unchanged)

- Pods (L40S, bundle `code-s2b-dev-4b8fabe.tgz` at 4b8fabe): a `e5vtf0zhs2kelc` (911–914), b `mxuzg8fetbo44x`
  (915–918), c `yu58559kl12rqz` (919–922), d `oz4txh341xvfds` (923–926), launched 11:16–11:21 UTC, each running its four
  draws in a loop.
- At about 12:00 UTC each pod was running one single-threaded process with its other vCPUs idle, so each pod's draws 3
  and 4, and at about 12:20 its draw 2, were started as parallel processes on the same pod (`par.sh`, same code and
  bundle). The loop's own copy of draw 2 was a duplicate. Once a pod's four draws were stored in R2, a local script
  killed that duplicate by PID, so the job ended (`Terminated`, `JOB-DONE 1`) and `run_job_pod.sh` uploaded the log and
  deleted the pod. Those exits are these deliberate kills, not failures. Each draw file was written by exactly one
  process; no draw was rerun.
