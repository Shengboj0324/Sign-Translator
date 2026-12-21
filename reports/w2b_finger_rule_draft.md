# W2(b): rule for the finger-filter read on D20, DRAFT

**Status: DRAFT, not declared, no clock time.** It becomes a rule only when the coordinator stamps it under the owner's delegation, after:
- independent reviews of this text and of the code it needs (section 7);
- the sentence-set pin (section 1).

Nothing here has run on a GPU. The local evidence is in `reports/w2b_finger_filter.md`.

Evaluation only: nothing trains. The only generation is the fresh word caches, made with the official recipe.

**Rationale.**
- **The noise is there.** The generated fingers carry the single-camera noise: 73% of their velocity power is at or above 5 Hz, against 80% for real single-camera D20. They run 11.4× 3D-LEX.
- **The filters come from data.** Both arms are set by the two-view confirmation spectrum, not by eye and not by v1.
- **A finger filter is deterministic post-processing of the same composed state.** The read pairs filtered with unfiltered inside one run, on the same draw, so draw-to-draw variation largely cancels.

## 1. Arms, sentences and draws

| Arm | Option (in the same run as the unfiltered form) | Filter | Known locally (stored draw, 234 non-rater sentences) |
|---|---|---|---|
| base | none (`core_crossfade@predicted`) | none | dominant finger speed 4.11 rad/s, 11.4× 3D-LEX |
| **E** | `--finger-filter-report 5,4` | 4th order, 5 Hz, zero phase (the confirmation edge) | 0.667× base speed; v1 over blank +0.0016, clip-specific −0.0019 |
| **W** | `--finger-filter-report 1.9,1` | 1st order, 1.9 Hz, zero phase (the confirmation half-point, a relative-Wiener fit) | 0.372× base speed; v1 over blank +0.0070, clip-specific −0.0125 |

**The base form is the official composition form when this is declared.**
- Today: W14b, best of 16 by v3d, gains on, r10 vocabulary, stage-2 model `42389ca4…`, sign-fitted timing, `--core-margin 0.1`, `core_crossfade@predicted`, duration model (−0.083, 0.3691, 18,289).
- If W5's declared verdict adopts a variant first, that variant is the base, with its own options. The declaration must name which applies.

**Sentences.** D20's 240 sentences outside the rater draw:
- D20 is `round20/d20.json`, sha `d311703b…`, in its own order.
- The excluded 260 are the signs of `round20/rater-read-1/w14b-n16-predicted/index.json`, sha `1fec2287…`.
- They are stored as a sentence set (`round20_lib.set_payload`, name `D20-nonrater`) under `round20/w2b-fingers/d20-nonrater.json`, with its sha256 pinned in the declaration.
- Six of the 240 have no vocabulary word. They read as `blank@predicted` in every arm, add a zero difference, and are kept, as in every D20 read.

**Draws.** Eight fresh draws, **33 to 40**, each a word cache with the official recipe:
- `round20_word_cache.py run --draw K`: W14b step 30000, gains on, 16 samples per entry, choices 4, 8 and 16 by v3d;
- seeds `rerank.rerank_seeds(round20_lib.draw_seed(entry, K), 16)[k]`, which belong to no other run;
- caches are built for D20's entries, as W5's are, so they can be reused.

**Per draw, two runs** of `round15_compose_eval.py` on that draw's cache:
- one with `--finger-filter-report 5,4`, one with `--finger-filter-report 1.9,1`;
- both with `--predicted-duration --likelihood`, the run's spotting read, the base form's options and the sentence set;
- each a single-shard run plus a `--report-only` merge.

**Both runs must read the base form identically:** the same hypotheses, likelihoods and motion for `core_crossfade@predicted`, `blank@predicted`, `real` and `blank`. Otherwise the draw is void.

**Reproduction check, per pod and attempt (W5's pattern).** The pod first composes the base form on the stored a10 cache for the first 32 of the 240 sentences.
- **Motion and plans** must equal the stored a10 shard exactly.
- **Likelihood:** each clip's v1 own likelihood must be within **1e-3** of the stored value. It is not bit-exact, because the sentence set changes batch composition. Locally, on CPU, the largest difference was 1.5e-4.
- **If it fails,** that pod runs nothing else.

## 2. Instruments

- **Instrument v1** (`back-translator-kp2d-uwb-ft-v1`, step 9000) decides.
- **Recogniser v2** spotting is a guard, as in W5.
- **Not used:** parent and mirror, which never decided a composition form; and BLEU, which is report only here because the target is noise, not tempo or content.

## 3. Rule

Per arm A (E or W), per draw and sentence, the difference is `<base>@fingers` minus `<base>@predicted` from the same run.

**(a) Targets: properties of the motion, checked before the instrument conditions.**
- **(a1) Generated finger speed.** The dominant-hand finger speed ratio, filtered over unfiltered, over all draws and sentences: the upper 95% bound of the two-way bootstrap must be **≤ 0.85**.
  - The speed is `hand_motion_compare.hand_row`'s `speed_raw`, with the dominant hand by `dominant_of`.
  - Local values: E 0.667, W 0.372.
- **(a2) Two-view agreement on real single-camera D20.** Velocity agreement with both views filtered must exceed raw, with the lower 95% bound of the filtered agreement above raw's upper bound.
  - It is computed on W2(a)'s stored landmarks by `scripts/w2b/evalreal.py` (CPU, deterministic).
  - Already known: E 0.041 [0.035, 0.047] and W 0.066 [0.055, 0.076], against 0.015 [0.011, 0.019]. It is a floor, not evidence.

**(b) Guard 1: likelihood over blank (W5's primary metric).**
- **Statistic:** per sentence, the own-reference per-token log-likelihood minus that of `blank@predicted`, filtered minus unfiltered. The blank is shared, so this is the difference in own likelihood. Averaged over sentences, then over draws.
- **Two-way percentile bootstrap:** 10,000 resamples, seed 0, each taking 8 draws and 240 sentences with replacement, independently.
- **Pass:** the one-sided lower bound at **0.025/2** above **−0.015 nats**.

**(c) Guard 2: clip-specific likelihood.**
- **Statistic:** per sentence, own minus deranged per-token log-likelihood (the run's own reference derangement, shared by both forms), filtered minus unfiltered. The same bootstrap.
- **Pass:** the lower bound at 0.025/2 above **−0.015 nats**.
- **Why this guard is added:** a filter can raise generic fluency, which shows as likelihood over blank, while erasing sentence-specific motion. Locally on real signing, W rose over blank (+0.011) while losing clip-specific margin (−0.026).

**(d) Guard 3: spotting.** Recogniser v2's paired own-word recall difference, with the same bootstrap. The **95%** lower bound must be above **−0.02**, W5's precedent level.

**Report only, deciding nothing:**
- BLEU difference with the same bootstrap;
- each arm's per-draw means and the t interval over draws;
- core RMS bend deviation and lag-1 autocorrelation.

**Adoption.** An arm passing (a1), (a2), (b), (c) and (d) is eligible.
- If both are eligible, **W** is adopted: it removes the most unconfirmed motion.
- Otherwise the eligible arm is adopted.
- If neither is eligible, no finger filter.

**What adoption means.** The adopted filter becomes an option of the official form (`--finger-filter`), for later reads and the main rater read's arms, if the owner and the board agree. It is never applied to training targets under this rule.

**Multiplicity.**
- Two arms, so each instrument condition is one-sided at 0.025/2 (Bonferroni, z 2.241).
- (b) and (c) are both required, an intersection-union test that needs no further split.
- (d) keeps its precedent level.
- (a) holds properties of motion, not tests.

**Refused, nothing written:**
- a draw or run missing;
- a sentence set other than the pinned one;
- a report's cache not its draw's;
- clip sets (ids and references, in order) not identical across the 16 runs;
- a reproduction check missing or failed;
- a run whose settings differ from section 1 in anything but `finger_filter_report`.

**Void, written, nothing adopted, an ALERT line and a non-zero exit:**
- the two runs of one draw disagree on any base-form read;
- `real`, `blank` or `blank@predicted` differ across draws, which would mean another environment;
- a cache not holding the official recipe.

**Incomplete and reruns.**
- Fewer than 8 finished draws is incomplete, not a smaller test.
- Every key is written once, and a failed job resumes from what is stored.
- No draw is replaced or added after any result.

**Scope.**
- Report only for raters.
- C20, the reserve, How2Sign test, c00 and the 260 rater-draw sentences are not read.
- No M1 or release-bar claim follows.

## 4. Power (from the local read, one stored draw, 240 sentences)

**Per-sentence SD of the paired difference** on generated output, stored draw:

| | Over blank | Clip-specific |
|---|---|---|
| E | 0.047 | 0.057 |
| W | 0.086 | 0.109 |

**Planning formula** (W5's): SE_K = SE₁ · √(ρ + (1 − ρ)/K + r²/K). The sentence share ρ and the draw-effect ratio r are unknown for a post-processing difference.

| Arm, guard | Point estimate (local) | 8 draws, ρ = 0.4, r = 0 | 8 draws, ρ = 1, r = 1 (worst) | 8 draws, true effect 0, ρ = 0.4 |
|---|---|---|---|---|
| E, over blank | +0.0016 | SE 0.0021, power 1.00 | SE 0.0032, power 0.998 | 1.00 |
| E, clip-specific | −0.0019 | SE 0.0025, power 0.998 | SE 0.0039, power 0.87 | 1.00 |
| W, over blank | +0.0070 | SE 0.0038, power 1.00 | SE 0.0059, power 0.93 | 0.99 |
| W, clip-specific | −0.0125 | SE 0.0048, power **0.04** | SE 0.0075, power 0.03 | 0.81 |

**What the table says.**
- **E is expected to pass** if its local estimate holds.
- **W is expected to fail guard (c)** if its local estimate holds. If its true clip-specific effect is 0, it has about 0.8 power.
- **Why W is still read:** W is the spectrum's own answer, the local estimate is from one draw on CPU, and the read costs one extra run per draw.

## 5. Known when written

- **Every local number** in `reports/w2b_finger_filter.md`:
  - the confirmation spectrum and both cutoffs;
  - real two-view kept, unconfirmed and agreement;
  - generated speeds and core measures;
  - v1 on CPU for both arms on the stored draw's 234 non-rater sentences, the same sentences this read uses.
- **v1's response over six more cutoffs** (`v1dose.json`), seen after both arms were fixed from the spectrum. No arm was moved because of it.
  - A 3.5 Hz first-order filter looked v1-neutral on generated output. It is not an arm, because it was not set by the spectrum.
  - Adding it after seeing v1 would be choosing on the instrument.
- **W5's variant read is declared and running.** Its result may change the base form (section 1).

## 6. Compute (estimate, nothing launched)

**Rates, from W5's measured figures:**
- **Cache:** about 3.9 L40S-hours per draw, for D20's 705 entries × 16 samples.
- **Runs:** a10's arm read took 1,740 s for 500 sentences. A 240-sentence run with one extra form is about 0.25 h, so two runs per draw are about 0.5 h.

**Totals:**
- **Per draw:** about 4.4 GPU-hours.
- **Eight draws plus four reproduction checks:** about **36 L40S-hours, about $39** at $1.09/h.
- **Wall time:** about 9 h on four pods ($4.36/h, under the $5/h cap).
- **Verdict:** CPU, minutes.

**Cheaper alternative, if the coordinator accepts reusing stored caches.** The two runs on W5's stored caches of draws 9–16 cost about **4 GPU-hours, about $5**.
- Those draws will have been read for W5's arms, though never with a finger filter.
- The finger difference is post-processing within each draw, so the reuse does not bias it.
- It is listed because "fresh" can be read either way. The default is draws 33–40.

**Keys**, write-once, under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/w2b-fingers/`:
- `d20-nonrater.json`;
- `pod{p}-a10-check.json`;
- `draw{K}-cache/`;
- `draw{K}-{e,w}-shard0.json` and `draw{K}-{e,w}.json`;
- `w2b-verdict.json`.

## 7. Code needed before declaration (not written here)

**Already on the branch:**
- `--finger-filter-report`, with `<variant>@fingers` paired with `minus_unfiltered` and `minus_blank_at_predicted_length`;
- `--finger-filter`;
- `finger_filter` as a declared pairing difference;
- tests for zero phase, clock and marks kept, held poses unchanged, no overshoot at order 1, and option off unchanged.

**Still to write and review:**
- `runpod/fleet/w2b_fingers.sh`: caches, the pod check, the two runs per draw, and resume, after `w5_variants.sh`;
- `scripts/w2b_finger_verdict.py`: section 3, with the two-way bootstrap, refusals, void, the (a1) finger-speed read from the stored states' motion, and (a2) from `evalreal.py`'s pinned output;
- the sentence-set builder for `D20-nonrater`;
- a check that the run records the dominant-hand finger speed per clip for (a1). Today it has to be added to the run's motion rows, or recomputed by the verdict from exported states.
