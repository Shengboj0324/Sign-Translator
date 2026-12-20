# W5, first part: where composed wrist speed comes from

Written 2026-12-20, 08:48 UTC, on main 3273a30. **Report only: a measurement, not a change.** Nothing was declared or adopted, and no instrument read anything. All work was local on the Mac (CPU, `nice`, 1 BLAS thread, at most 5 processes). R2 was read only. No pod ran. D20 only: C20, How2Sign's test partition and signer c00 were not read.

## 1. Answer

The official form, read on D20 at predicted timing, moves the wrists **2.00× real** (raw, pooled), with a 95% interval of [1.93, 2.09]. **It does not move them 1.81× real.** The 1.81× in W5 comes from A5's top10 arm: added words, no gains, core margin 0, averaged over eight draws. The official form keeps gains on and uses core margin 0.1. Its own stored D20 read is `a10-predicted-gains-r10` at 1.9974×, and this rebuild reproduces it exactly (section 2).

The excess over real is +1.00. Split in log space, with intervals from resampling sentences:

| Source | Factor | Share of the excess, order-free | Share, in the order native → squeeze → joins |
|---|---|---|---|
| (c) Word motion at its own length | 1.48× [1.43, 1.52] | **56% [53, 59]** | 56% |
| (a) Cores squeezed in time | 1.44× [1.40, 1.47] | **52% [50, 55]** | 63% (1.55×) |
| (b) Joins (their frames and their path) | 0.94× [0.94, 0.95] | **−8% [−10, −7]** | −19% (0.87×) |

In short, about half the excess comes from the generated words already being fast at their own length. The other half comes from squeezing word cores about 1.75× in time. The joins move slower than the squeezed cores, so as frames they slightly lower the mean.

**But squeeze and joins are not separate levers.** The predicted sentence length almost exactly matches the cores' own total length: native core time over sentence time is 0.99 [0.97, 1.02]. So the length rule does not squeeze the cores. The joins do: they take 38% of the sentence's frames, and the cores are compressed into the remaining 57% of the time. A path-and-time view of the same numbers gives a different attribution, and it is just as exact. Mean speed equals total path divided by time, and the factors are:

- word motion: 1.51×, a 57% share;
- length: 0.99×, a −1% share;
- path lost when squeezed cores are resampled: 0.89×, a −17% share;
- path the joins add: 1.56×, a 61% share. The joins carry 36% of all wrist path.

The motion-only variants (section 5) settle which view is useful. **At a fixed sentence length, moving frames between cores and joins does not lower speed**: 2.02× and 2.04×. Only two things lower it:

- carrying less path, for example tighter cores at core margin 0: **1.65×, at the same length**;
- making the sentence longer, for example a squeeze cap or velocity-limited joins: 1.29–1.73×, at 15–71% more length.

## 2. Data, code, and the rebuild check

- **Form:** W14b, best of 16 by v3d, gains on, r10 vocabulary, `--timing sign-fitted --core-margin 0.1`, `core_crossfade@predicted`, stage-2 model `42389ca4…`, duration model (−0.083, 0.3691, 18289).
  - Word cache: `round20/phase-a/cache-w14b-r10/index.json`, sha `d316d544…`.
  - D20: `round20/d20.json`, sha `d311703b…`, all 500 clips; 494 of them have words.
- **The stored export can't be split by itself.** `round20/rater-read-1/w14b-n16-predicted/index.json` (sha `1fec2287…`, 260 sentences) stores each word's native core (`lo`, `hi`) but not the plan (core and gap frames), so it can't label frames. I rebuilt every D20 clip with the stored code path. This follows `scripts/comp_a2_left_arm.py`'s rebuild of a9, with the gains-on cache instead:
  - `round20_lib.cached_material`, `round15_stage2.sign_core` at margin 0.1;
  - `compositional_grammar.fitted_plan(weights, gap_ratio, predicted_seconds)`;
  - `compositional.render`, with `sample_id` as in the run.
- **Checks, all passed:**
  - Every one of 494 clips matches the stored shard `round20/phase-a/a10-predicted-gains-r10-shard0.json` (sha `659b4f00…`) on per-clip `wrist_speed`, with a maximum absolute difference of 0.0, and on frame count.
  - All 260 exported sentences match the export's `state_sha256` and every word's `lo`/`hi`.
  - The real per-clip speed matches the stored one on every clip that has a number. Three clips have none: 11, 196 and 476.
  - The headline in the metric's own convention reproduces the stored value: form mean 1.7533 over 494 clips against real 0.8778 over 500 gives 1.9974. The split itself pairs the 494 clips with words, where real is 0.8757, which is why it shows 2.002.
- **Wrist speed:** the declared measure, `keypoint_statistics.wrist_speed`:
  - the back-translator's 2D keypoints, normalised to shoulder widths around the clip's median shoulder midpoint;
  - mean step speed in shoulder widths per second over frame pairs valid in both frames;
  - pooled means both wrists' steps together; left and right are each wrist alone; mean over clips.
  - 3 Hz applies `composition_v2.lowpass_state(state, 3)` first.
- **Frame labels:** `composition_v2.frame_labels(plan)`. A step is a core step only when both of its frames are in the same core. Every other step, including the step into or out of a gap, is a join step. Fitted plans have no lead or trail.
- **Native cores:** `parts["cores"][k]`, exactly the clip `render` resamples, at its own frame count. It is read in the composed sentence's normalisation (that sentence's median shoulder midpoint and width), so the scale is identical.
- **Squeeze per word:** native core frames N_k over planned core frames n_k. The step-based version uses (N_k − 1)/(n_k − 1).
- **Bootstrap:** 2,000 resamples of the 494 sentences, `numpy.random.default_rng(0)`, recomputing every mean and factor. The intervals are 2.5–97.5 percentiles.
- **Scripts:** in the scratchpad, not the repo: `/private/tmp/claude-501/s/211360666117/scratchpad/w5/`.
  - `w5_split.py`, sha `443da4fb…`, and `analyse.py`, sha `1f5abad5…`, produce `out/analysis.json`, sha `2aaf09f6…`.
  - `w5_m0.py`, sha `97c60e9f…`, and `analyse_m0.py`, sha `56a2f49c…`, produce `out/analysis_m0.json`, sha `39b765e0…`.
  - The parts are `out/part_*.json` and `out/m0_*.json`.

## 3. The split, in full

Raw, pooled, means over clips, in shoulder widths per second:

| Quantity | Value |
|---|---|
| Real | 0.876 [0.852, 0.899] |
| Composed sentence | 1.753 [1.704, 1.805] |
| Cores as placed | 2.005 [1.943, 2.069] |
| Cores at their own length | 1.292 [1.274, 1.311] |
| Cores at their own length with the planned joins (S01) | 1.317 (1.50× real) |

The decomposition has three forms. All are exact on the clip means.

- **Chain native → squeeze → joins.** The factors are 1.476, 1.552 and 0.874. Log shares are 56%, 63% and −19%; additive shares are 47%, 81% and −29%.
- **Order-free.** Native is taken first, then a Shapley average of squeeze and joins over both orders. The factors are 1.476, 1.437 and 0.944, with shares 56%, 52% and −8%. The other order runs native → joins at native timing (S01) → squeeze.
- **Path and time,** on sums over clips: 2.071× = 1.513 native × 0.992 length × 0.886 resampling retention × 1.558 join path. Log shares are 57%, −1%, −17% and 61%.

The squeeze itself:

| Measure | Value |
|---|---|
| Per word, N/n (4,545 words) | Mean 1.86, geometric mean 1.78, median 1.80, p10–p90 1.27–2.50. 95% of words are squeezed, 30% more than 2×, 2% more than 3× |
| Per word, by steps | Mean 1.98, geometric mean 1.88 |
| Pooled core time, native over placed | 1.75 [1.71, 1.80] |
| Native core, mean frames | 19.4 |
| Placed core, mean frames | 11.5 |

- **README 7.4's 1.96×** is closest to the step-based mean, 1.98. Its own derivation isn't in the repo: `reports/post_s2_plan.md` line 126 quotes it without a source.
- **Where the squeeze comes from, per word:** the geometric mean 1.78 = 1.21 × 1.47.
  - 1.21 is 1/plan scale: in most sentences the predicted length is shorter than the plan's natural body. The median scale is 0.85; the mean is 1.03.
  - 1.47 is native core frames over the frames of the plan's weight (24 × isolated annotated seconds). The plan weights the annotated sign, but the 0.1 s margin adds about 0.2 s to every core. At margin 0, native over weight is 1.09 and the squeeze's geometric mean is 1.32 (mean native core 14.6 frames).
- **Joins:** 38.4% of the sentence's frames, median gap 8 frames. Joins carry 36% of the path. Cores move 1.38× as fast as joins.

By side and rate. Shares are order-free (native, squeeze, joins):

| Reading | Ratio | Native | Squeeze | Joins | Path view: native / length / retention / join path |
|---|---|---|---|---|---|
| Raw pooled | 2.00 [1.93, 2.09] | 56% | 52% | −8% | 57 / −1 / −17 / 61 |
| Raw left | 2.49 [2.38, 2.61] | 58% | 40% | +1% | 60 / −1 / −13 / 54 |
| Raw right | 1.65 [1.59, 1.73] | 54% | 71% | −25% | 54 / −2 / −23 / 71 |
| 3 Hz pooled | 2.36 [2.26, 2.47] | 70% | 22% | 8% | 70 / −1 / −40 / 71 |
| 3 Hz left | 2.94 [2.79, 3.10] | 67% | 19% | 14% | 68 / −1 / −30 / 63 |
| 3 Hz right | 1.93 [1.84, 2.03] | 76% | 26% | −2% | 75 / −1 / −54 / 80 |

Intervals on every share are within ±3 to ±5 points; they are in `out/analysis.json`.

- **The left arm is fastest relative to real because real's left arm is slow:** 0.72 against the right's 1.03. The composed left and right run at about the same speed (1.80 and 1.71). Left joins carry 41% of the left path, and on the left, cores move only 1.12× as fast as joins.
- **At 3 Hz, squeeze matters less.** Squeezing pushes motion above 3 Hz, where the filter removes it: retention is 0.70 against 0.89 raw. The 3 Hz native reading low-passes short isolated cores, about 19 frames, so it depends on the filter's edge handling. The raw split is the primary one.

## 4. What (c) is and isn't

The cores move 1.48× real at their own length. This doesn't show that the generator is too fast. Real isolated word clips composed the same way were also fast in A2 (`reports/comp_a2_left_arm.json`, sign-fitted timing, margin 0.1, true length):

| Form | Left | Right |
|---|---|---|
| Real-word oracle | 2.65× | 1.83× |
| Generated a9 | 2.95× | 1.96× |

So much of (c) is likely a property of citation-form word clips with a 0.1 s margin, rather than of W14b. Within-sign speed of real continuous signing (ASLLRP segments) was not measured here. That would be the fair reference for (c).

## 5. Variants, motion only (expected wrist ratio, no reader)

Each variant is rendered from the same words and plan. Ratios are against D20 real on the same 494 clips. "Length" is pooled seconds over the true reference clip, and the official form is 1.198. "Span" counts how many of six absolute readings fall inside the p10–p90 span recorded in "Real-signer wrist span, rerun with clips counted": raw pooled 0.859–1.546, left 0.910–1.615, right 0.796–1.608; 3 Hz pooled 0.728–1.364, left 0.772–1.399, right 0.670–1.289. **That span is unreviewed, and no rule reads it.** D20's own signers mostly fail it.

Definitions:
- **Cap c:** core frames = max(planned, ceil((N − 1)/c) + 1), with gaps as planned.
- **Joins limit v:** each gap is raised to at least ceil(d × 24/v) − 1 frames, where d is the larger wrist chord across the join. v = 0.878 is D20 real's mean; v = 1.546 is the span's raw pooled top.
- **Short core:** under 8 planned frames (17% of words).

| Variant | Raw pooled [95%] | Raw L | Raw R | 3 Hz pooled | Absolute raw P / L / R | Absolute 3 Hz P / L / R | Span, of 6 | Length | Length vs official |
|---|---|---|---|---|---|---|---|---|---|
| Official form (rebuilt) | 2.00 [1.93, 2.09] | 2.49 | 1.65 | 2.36 | 1.753 / 1.795 / 1.711 | 1.345 / 1.400 / 1.289 | 2 | 1.198 | +0% |
| Squeeze cap 2.0 | 1.91 [1.84, 1.98] | 2.37 | 1.58 | 2.29 | 1.672 / 1.711 / 1.633 | 1.304 / 1.355 / 1.253 | 3 | 1.248 | +4% |
| Squeeze cap 1.5 | 1.73 [1.68, 1.79] | 2.15 | 1.43 | 2.15 | 1.516 / 1.549 / 1.483 | 1.227 / 1.272 / 1.182 | 6 | 1.380 | +15% |
| Squeeze cap 1.25 | 1.58 [1.53, 1.64] | 1.97 | 1.31 | 2.03 | 1.387 / 1.417 / 1.358 | 1.156 / 1.194 / 1.118 | 6 | 1.521 | +27% |
| Squeeze cap 1.0 (no core squeezed) | 1.47 [1.42, 1.51] | 1.81 | 1.22 | 1.89 | 1.284 / 1.306 / 1.262 | 1.075 / 1.107 / 1.044 | 6 | 1.722 | +44% |
| Every core at native length (stretched ones too) | 1.50 [1.46, 1.55] | 1.85 | 1.25 | 1.92 | 1.317 / 1.336 / 1.297 | 1.096 / 1.126 / 1.067 | 6 | 1.706 | +42% |
| Velocity-limited joins, limit 1.546 | 1.67 [1.62, 1.73] | 2.08 | 1.38 | 2.01 | 1.465 / 1.497 / 1.433 | 1.147 / 1.185 / 1.108 | 6 | 1.418 | +18% |
| Velocity-limited joins, limit 0.878 | 1.29 [1.25, 1.33] | 1.60 | 1.07 | 1.58 | 1.129 / 1.152 / 1.106 | 0.902 / 0.927 / 0.877 | 6 | 1.867 | +56% |
| Cap 1.5 + joins limit 1.546 | 1.50 [1.46, 1.55] | 1.86 | 1.25 | 1.89 | 1.317 / 1.344 / 1.290 | 1.077 / 1.110 / 1.044 | 6 | 1.599 | +33% |
| Cap 1.5 + joins limit 0.878 | 1.20 [1.16, 1.24] | 1.48 | 0.99 | 1.53 | 1.048 / 1.068 / 1.028 | 0.871 / 0.893 / 0.848 | 6 | 2.048 | +71% |
| No join next to a short core, same length | 2.02 [1.94, 2.11] | 2.51 | 1.68 | 2.35 | 1.772 / 1.810 / 1.734 | 1.343 / 1.410 / 1.275 | 2 | 1.198 | +0% |
| No join next to a short core, sentence shorter | 2.28 [2.17, 2.39] | 2.83 | 1.89 | 2.52 | 1.997 / 2.042 / 1.952 | 1.434 / 1.521 / 1.347 | 0 | 1.096 | −9% |
| All join weights halved, same length | 2.04 [1.96, 2.12] | 2.53 | 1.69 | 2.45 | 1.785 / 1.825 / 1.745 | 1.397 / 1.457 / 1.338 | 0 | 1.198 | +0% |
| All gaps halved, sentence shorter | 2.50 [2.40, 2.60] | 3.11 | 2.06 | 2.84 | 2.188 / 2.241 / 2.135 | 1.618 / 1.704 / 1.532 | 0 | 0.954 | −20% |
| Core margin 0, same plan | 1.65 [1.59, 1.72] | 2.10 | 1.33 | 2.07 | 1.445 / 1.517 / 1.373 | 1.181 / 1.264 / 1.097 | 6 | 1.198 | +0% |
| Margin 0 + cap 1.5 | 1.56 [1.51, 1.63] | 1.99 | 1.26 | 2.01 | 1.370 / 1.437 / 1.303 | 1.143 / 1.221 / 1.066 | 6 | 1.246 | +4% |
| Margin 0 + cap 1.25 | 1.48 [1.43, 1.53] | 1.88 | 1.19 | 1.93 | 1.293 / 1.357 / 1.229 | 1.102 / 1.174 / 1.031 | 6 | 1.316 | +10% |
| Margin 0 + joins limit 1.546 | 1.37 [1.33, 1.43] | 1.75 | 1.11 | 1.75 | 1.203 / 1.260 / 1.147 | 0.998 / 1.058 / 0.937 | 6 | 1.421 | +19% |

How to read the table:
- **Sanity checks:**
  - "Every core at native length" (1.50×) equals the analytic S01 in section 3 (1.317 absolute).
  - Cap 1.0 differs from it only on the 5% of words that are stretched.
  - The rebuilt official row equals the stored read.
- **Inside the span, narrowly:** the official form's 3 Hz right reads 1.289 against a top of 1.289. Cap 1.5's raw pooled reads 1.516 against 1.546.
- **None of these was read by an instrument.** Likelihood is unknown for every row. Longer forms also change the blank and the instrument's length response; earlier reads favoured truer, shorter timing (top10 2.526 predicted, 2.855 true).

## 6. What variants this supports

1. **Declare first: core margin 0 at the official plan.** This is not on W5's list. It is the only lever that lowers speed at the predicted length, because at a fixed length mean speed is path over time.
   - Expected: 2.00× → **1.65× [1.59, 1.72]**; left 2.10×, right 1.33×.
   - Length is unchanged, and all six absolute readings fall inside the span.
   - It also removes most of the word-level squeeze mismatch: the plan's weight doesn't include the 0.1 s margins. Native over weight frames drops from 1.47 to 1.09, and the squeeze's geometric mean from 1.78 to 1.32.
   - Margin 0 is A5's setting, without gains; its eight-draw margin0 arm read 1.543×.
   - It needs a likelihood non-inferiority read against margin 0.1 with gains on, under a margin set in advance. No such paired read is on record.
2. **Declare, with its length cost: a cap on core squeeze, best with margin 0.**
   - Cap 1.5 alone: 1.73× at +15% length, 1.38× true.
   - Margin 0 + cap 1.5: 1.56× at +4% (1.25× true).
   - Margin 0 + cap 1.25: 1.48× at +10% (1.32× true).
   - The cap only works by lengthening the sentence, and predicted timing already runs 1.20× true. That makes margin 0 + cap 1.25–1.5 the efficient combination: the most speed lost per unit of length.
3. **Secondary: velocity-limited joins.**
   - At a lenient limit (the span's top), 1.67× at +18%; with margin 0, 1.37× at +19%.
   - Reaching about 1.2–1.3× needs the limit at real's mean, at +56% to +71% length (1.87–2.05× true). That is far from natural timing and from what the instrument favours.
   - Worth one arm with margin 0 and a lenient limit. A strict limit isn't worth declaring.
4. **Don't declare: shorter or absent transitions for short words.**
   - At the same length they don't help: 2.02×, and 2.04× with all joins halved. Their frames go to cores, whose path is unchanged.
   - If the sentence shortens instead, speed rises: 2.28×, or 2.50× with all gaps halved.
   - A transition's path is the chord between neighbouring cores, whatever its frame count.

If the read uses the old 0.8–1.25× band instead of the span, only cap 1.5 + joins limit 0.878 reaches it (1.20×), at 2.05× the true length.

## 7. Limits

- This covers one form on one set. D20 flatters from reuse, and these are motion-only projections with no likelihood or spotting.
- The 1.81× named in W5 belongs to another form (A5 top10, margin 0, no gains). This split is of the official form, at 2.00×. The plan's figures for W5 should name the form they refer to.
- "Real" is D20 through the two-view path. Words were trained mostly on monocular clips, and through the same single-camera path composition reads about 1.9× (README 7.4).
- (c) is measured against real sentence means, which include real transitions and holds. Within-sign real speed was not measured.
- The span used for "inside" is the unreviewed rerun, and no rule reads it.
- Velocity limits use the larger wrist chord in the metric's 2D view. A declared variant should set its limit and its units in advance.

## Corrections after independent review (2026-12-20)
A reviewer who didn't write this report re-derived its headline numbers. The official form's wrist speed matches the stored a10 shard: 1.9974, or 2.004 paired over 492 clips. The rebuild matches the stored per-clip speeds exactly. Margin 0 gives 1.646 [1.59, 1.72].

Corrections:
- **§1 counted frames and steps together.** Word cores hold 61.6% of frames and 56.6% of steps, because boundary steps count as joins. "Joins 38% … cores 57%" mixed the two.
- **§2's real-signer reference covers 497 clips, not 500.** Clips 11, 196 and 476 have no value.
- **The scripts are committed** in `scripts/w5/`, with the same hashes.
- **Script versions:** the listed script sha (`443da4fb`) is the version after a fix. Clips 0–399 ran on the earlier revision. The difference is a two-line branch for clips with no visible shoulders, and no number changes.
- **Margin 0 at the same plan is a valid variant.** The plan weights don't depend on the margin (`round15_stage2.py:149-158`), and best of 16 is chosen before cores are cut.
