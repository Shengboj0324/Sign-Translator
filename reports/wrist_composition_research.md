# Wrist speed and the composition step: where RC0 v5's excess comes from, what the literature offers, three changes, and a DRAFT read

Written 2026-12-29 (UTC), branch `wrist-composition-research`. **Research, report only.** Mac only (CPU, `nice`, one BLAS thread,
at most six processes, each under 8 GB). No pod, no GPU, no declared read; R2 was read only. **D20 only** (the 500 How2Sign val
sentences every Round 20 composition decision was developed on, sha `d311703b…`). The fresh DM70 dev and test sets, FLEURS, C20,
the reserve, the rater draws, How2Sign test and c00 were not opened. RC0's pinned files are untouched; the new code is opt-in and
nothing in RC0 or any declared read calls it.

## 0. Answer (revised 2026-12-29 after the independent review, `reports/wrist_composition_review.md`)

| Question | Answer |
|---|---|
| How fast is RC0 v5? | D20: raw pooled **1.660** sw/s (1.89× D20 real), left **1.706** (2.37×), right **1.615**. Second development set (600 spent OpenASL captions, 4 draws): 1.594 / 1.669 / 1.518. The v5 ledger (same OpenASL set, 2,216 captions, 32 draws): 1.623 / 1.697 / 1.549. |
| Where does it come from? | Mean speed is path ÷ time, and RC0 v5 already runs 1.39× real's length, so the excess is **path**. Left wrist path (D20): joins 41%, annotated sign 42%, lead margin 11% (the fastest motion, 2.6 sw/s), trail 7%. Joins are almost straight (path/chord 1.036 left): **straightening them could remove at most 1.4% of left path**; their path is set by the core endpoints and only moves with them or with more time. One-handed signs still move the generated left wrist at 0.72 sw/s. |
| What do transitions do? | Minimum-jerk or learned joins cannot lower mean speed at a fixed length (path ≥ chord); stored read: +15–21% wrist, −0.057 nats. Joins timed by distance (Spoken2Sign, arXiv 2401.04730; arXiv 2307.06124) lower speed only by adding time, about one-for-one (−6.9% at +6.2% length), and time costs v1's sentence-specific margin. |
| The lever now proposed | **Left-margin freeze at τ 0.1 (FL0.1)**: in each word core's 0.1 s margins, only the non-dominant (left) arm, wrist and fingers are held at the pose of the outermost margin frame within 0.1 shoulder widths of the sign's own first/last left-wrist position; frames, timing and the dominant hand are untouched. On the second development set (two-way intervals over 4 draws × 220 videos): left **−8.6%**, pooled −4.5%, right 0; v1 margin −0.0077 [−0.0129, −0.0018], sentence-specific −0.0011 [−0.0070, +0.0046], spotting −0.0012 [−0.0064, +0.0042]. Chosen by a rule committed before that read finished (`reports/wrist_composition/arm_choice_rule.txt`, 20:52 UTC): it is the only same-length form whose three bounds clear the declared bars. Its dev levels, 1.522 / 1.526 / 1.518, are inside the span by 0.024 / 0.089 / 0.090. |
| What happened to the 0.2 trim? | On the second set it fails the spotting bar (2.5th percentile −0.0207) and sits at the margin and specific bars (−0.0147, −0.0144); D20's one draw (+0.006, +0.013) was optimistic. It is not proposed. |
| Release bar | **Not established by anything here.** The ledger judges the adopted arm's level on its own read's set (DM70 test), which nobody has measured; the OpenASL dev levels say FL0.1 would bring the same set inside the span. |
| Chance of adoption (clustered power, review B3) | Stage B guards for FL0.1 on DM70 test (16 draws, 230 episodes): margin passes with 0.98 / 0.78 / 0.49 at within-episode share 0 / 0.2 / 0.5; specific ≥ 0.92; spotting ≥ 0.99. Adoption through both stages ≈ **0.97 / 0.67 / 0.32**. The margin guard is the limit, and no feasible size fixes it (its SE is held by the 230 episodes). The OpenASL data put the within-video share near 0. |

Every figure is an automatic reader's, on development material; nothing is declared.

## 1. Data, method and checks

- **RC0 v5 rebuilt on D20** with the entry point's own path: `rc_translate.plan_text` + `rc_translate.lmiss_form` on candidate
  v5's bundle (R+P+L words, T* frames; `scripts/wrist_comp/d20_plan.py`), then the read's own engine
  (`meaning_pack_read.compose_at`: sign-fitted plan at exactly T*'s frames, cores at margin 0.1, linear joins). 498 of 500
  sentences have words; L changes 172 of them.
- **Words:** the configuration's two pinned caches; the **24 entries they lack** (32 uses) were generated with the entry point's
  own recipe (`rc_translate.generate_entries`: entry seeds, 16 samples, v3d's choice; `gen_missing.py`), local folder
  `~/.cache/sign-translator/rc/generated/1103f5707b151290/`.
- **Exactness:** the first 20 sentences of each of three shards (60) equal `compose_at`'s state bit for bit (every channel's
  values and validity, timestamps); every plan's frames and cores equal the entry point's.
- **Wrist speed** is `keypoint_statistics.wrist_speed`'s: back-translator 2D keypoints from forward kinematics, shoulder-width
  units around the clip's median shoulder midpoint, mean step speed over valid steps, pooled = both wrists' steps, mean over
  clips. The finger filter is left off in the motion runs (it changes finger channels only, which the wrist does not read); it is
  on in every instrument read.
- **Readers (local, one draw):** instrument v1 (`back-translator-kp2d-uwb-ft-v1`, memory-mapped, teacher-forced per-token
  likelihood of the own and of the stored deranged reference, blank at each form's own length); recogniser v2 spotting
  (`round15_compose_eval`'s windows 0.6/0.9/1.2 s, hop 0.1 s, top 5). **Calibration (corrected after review N2):** margin 0 (W5's
  V1) on this base reads −0.005 nats [−0.018, +0.007], close to W5's declared 24-draw −0.010 nats on the official form. Its local
  spotting figure (−4.6 points) is **own-word recall only** (round 1's definition), while W5's −4.7 is the guard's own − next
  recall; own-only drops run about 1.5× the guard's (τ 0.2: −0.0135 against −0.0092), so the two are not the same measure and the
  spotting calibration is not established by this comparison.
- **Handedness:** ASL-LEX 2.0 `SignType.2.0` (pinned `signdata.csv`, `080ecc3d…`), two-handed = any type but OneHanded, as
  `wrist_guard_history.sign_types`; 557 of 4,968 word uses have no ASL-LEX gloss ("unknown").
- **Intervals (D20 rounds 1–3):** 2,000 sentence resamples, `numpy.random.default_rng(0)`, paired on the same sentences: **sentence
  resamples only, one word draw; draw variance not included.** With W5's per-draw SDs (0.009 nats, 0.013 spotting) a one-draw
  estimate's uncertainty is roughly 2–3× wider than these brackets (review B5). Section 4.5 repeats the main forms on a second
  development set at four draws with two-way (draws × videos) intervals.
- **Projection to the ledger:** each variant's D20 ratio to the base times the v5 ledger's level (OpenASL). An approximation: D20
  and OpenASL differ, and the ratio's interval covers D20 sampling only.

## 2. Decomposition (task 1)

### 2.1 Levels, D20 (498 sentences)

| Reading | Real D20 | RC0 v5 | × real | v5 ledger (OpenASL) | Span |
|---|---|---|---|---|---|
| raw pooled | 0.878 [0.855, 0.903] | **1.660** [1.614, 1.705] | 1.89 | 1.623 | 0.859–1.546 |
| raw left | 0.720 [0.699, 0.744] | **1.706** [1.654, 1.755] | 2.37 | 1.697 | 0.910–1.615 |
| raw right | 1.040 [1.010, 1.073] | **1.615** [1.570, 1.660] | 1.55 | 1.549 | 0.796–1.608 |
| 3 Hz pooled / left / right | 0.572 / 0.477 / 0.670 | 1.289 / 1.352 / 1.226 | 2.26 / 2.84 / 1.83 | | |

Length: RC0 v5 is **1.39× real's pooled seconds** on D20 (1.17× the official form's frames; T* and the added words). The output is
already slower than real signing in time, so the excess is path.

### 2.2 Where the path is (raw, all sentences pooled)

| Region | Left: path share | steps | speed | Right: path share | steps | speed |
|---|---|---|---|---|---|---|
| Joins (linear bridges) | **41.1%** | 43.4% | 1.62 | 31.0% | 43.4% | 1.15 |
| Lead margin (0.1 s before the annotated sign) | **10.7%** | 7.0% | **2.61** | 12.2% | 7.0% | **2.81** |
| Annotated sign | 41.7% | 42.5% | 1.68 | 49.1% | 42.5% | 1.86 |
| Trail margin | 6.6% | 7.1% | 1.59 | 7.7% | 7.1% | 1.74 |

- **Squeeze:** native cores move 1.21 (left) / 1.33 (right); placed, 1.78 / 1.96. Time squeeze 1.65× (per word: mean 1.73, p10
  1.22, p90 2.33), path kept 0.89 when resampled. As in W5, squeeze and joins trade frames at a fixed length: the mean moves only
  with path or time.
- **Margins** are 25% of native core frames (47.7 of 193 per sentence) and carry **30%** of native core path (lead 18%, trail
  12%). In the lead margin the wrist rises in 68% of words (mean +0.085 sw): the clip's approach from rest. The trail margin falls in
  64% (mean −0.030 sw). Margin 0 removes all of it, which is why it lowers speed 17.5% at the same length, and also why recogniser
  v2 loses 4.6 points: the isolated-sign recogniser keys on citation-form approach.
- **Left versus right.** Real signers' left wrist is slow (0.72 against 1.04); RC0's is not (1.71 against 1.62), so left is the
  reading furthest outside the span.
  - **One-handed signs** (ASL-LEX, 42% of word uses): the generated left wrist still moves **0.72 sw/s** natively (left/right sign
    path 0.61). Two-handed: left 1.56, right 1.43. Unknown: 1.41 / 1.37.
  - **Joins by sign type** (left path per join, share of all left join path): 2→1 **0.91** (26%), 1→2 0.69 (20%), 2→2 0.59
    (18%), 1→1 0.33 (9%); joins touching a one-handed sign carry **68%** of the left join path. Each 2→1 join drops the left hand
    out of a two-handed sign, each 1→2 join raises it again: real signers often leave it where it is (section 3).
  - **Top left-path entries:** IN (two-handed, 119 uses), **AND (one-handed, 335 uses, generated left wrist 0.76 sw/s)**, WITH, CAN,
    **WE (one-handed, generated left/right 1.37)**, **FUTURE (one-handed, the modality mapping's sign, 130 uses)**, WANT, THING, GET,
    HERE. Some one-handed entries are generated with a moving left hand (WE), a generator artefact rather than a composition one.
- **Lever L on D20:** R+P+L − R+P on the 169 sentences L changes: pooled +0.019 [+0.002, +0.035], **left +0.032 [+0.010,
  +0.055]**, right +0.005 [−0.010, +0.021]; over all 498, +0.006 / +0.011 / +0.002. The same direction as the ledger's L row
  (left +0.005) and as `lexical_miss_wrist_hands.json` (two-handed mapped signs raise the left wrist).

### 2.3 What it implies

Mean speed = path ÷ time, so at RC0's length only removing path helps, and the removable path is in three places: the margins'
rest excursions (30% of core path; the lead margin is the fastest motion in the sentence), the left arm in one-handed stretches and
the joins around them, and (with more time) everywhere. Re-timing joins (minimum-jerk, learned, re-allocated frames) is not on the
list: a straight join is already the shortest path between its cores.

## 3. Literature, 2022–2026 (task 2)

Each ID was opened and its title and year checked (a sub-agent fetched every arXiv abstract page or DOI record; IDs it could not
verify are left out).

| ID | Title (year) | What it does | For RC0's wrist |
|---|---|---|---|
| arXiv 2405.07663 | Sign Stitching: A Novel Approach to Sign Language Production (2024) | Dictionary signs normalised, rest **approach and retraction cut by wrist travel**, each sign resampled to a predicted duration, linear joins whose frame count keeps the join speed between the neighbouring signs' end speeds, Butterworth smoothing | Closest analogue; **cuts path**. The travel trim below is its cut, restricted to the 0.1 s margins |
| arXiv 2401.04730 | A Simple Baseline for Spoken Language to Sign Language Translation with 3D Avatars (2024) | MLP "sign connector" predicts transition frames from the joints either side and their distance; trained on CTC blanks of continuous signing | **Adds time** to long joins; continuous-signing cores already lack the rest excursions |
| arXiv 2307.06124 | Enhancing Portuguese Sign Language Animation with Dynamic Timing and Mouthing (2023) | Transition time interpolated from hand distance over 0.3–1.1 s (corpus range) | **Adds time** by distance; signers preferred it, comprehension unchanged |
| arXiv 2203.15354 | Signing at Scale: Learning to Co-Articulate Signs for Large-Scale Photo-Realistic SLP (2022) | Interpolates dictionary signs, a Frame Selection Network keeps the frames that match continuous timing | **Cuts path** by dropping frames; needs training |
| arXiv 2411.16810 | Discrete to Continuous: Generating Smooth Transition Poses from Sign Language Observations (2024) | Diffusion refines linearly padded transitions; transitions 10–20 frames on PHOENIX14T and CSL | Smoother joins, no speed guarantee; a prior for join length |
| arXiv 2506.13156 | StgcDiff: Spatial-Temporal Graph Condition Diffusion for Sign Language Transition Generation (2025) | Graph encoder + conditional diffusion for transitions | Needs a GPU; no speed effect claimed |
| arXiv 2508.04049 | Motion is the Choreographer: Learning Latent Pose Dynamics… (2025) | Gloss lexicon + learned latent dynamics for transitions | Learned transitions; no kinematics reported |
| arXiv 2603.10446 | SignSparK (2026) | Keyframe-to-pose flow matching | Different task (`reports/transitions_learned_inbetweening.md` §2) |
| arXiv 2607.14836 | A Diffusion-Based Kinematics and Dynamics Model for 3D Sign Language Production (2026) | FK head + rigid-body dynamics priors; physical-plausibility evaluation | Evaluation template; its generated signing has less kinetic energy than real, the opposite problem |
| arXiv 2208.09141, 2406.07119 | G2P-DDM (2022), T2S-GPT (2024) | Sequence length / per-code duration prediction | Durations; need retraining |
| arXiv 2102.04942 | Robust Motion In-betweening (SIGGRAPH 2020) | Time-to-arrival embedding, variable-length transitions | General in-betweening |
| arXiv 2201.06701 | Motion Inbetweening via Deep Δ-Interpolator (2022) | Learns offsets from a SLERP baseline | A residual on linear joins |
| arXiv 2202.04307 | Conditional Motion In-betweening (2022) | Pose- and semantics-conditioned in-betweening | Needs training |
| DOI 10.1145/3550454.3555454 | Motion In-Betweening via Two-Stage Transformers (TOG 2022) | Context + detail transformers | Needs training |
| arXiv 2205.02540 | Real-time Controllable Motion Transition for Characters (2022) | Transitions with a **requested duration** | Duration as an explicit knob |
| arXiv 2308.12751 | Motion In-Betweening with Phase Manifolds (2023) | Periodic-autoencoder phases drive a mixture of experts | Needs training |
| arXiv 2302.05905 | Single Motion Diffusion (SinMDM, 2023) | One-sequence diffusion, in-betweening | Needs a GPU |
| arXiv 2405.11126 | Flexible Motion In-betweening with Diffusion Models (CondMDI, 2024) | Keyframe and spatial constraints | Could constrain path; needs a GPU |
| arXiv 2510.23842 | How Pragmatics Shape Articulation… STEM ASL Discourse (2025) | Motion capture: dialogue signs **24.6–44.6% shorter** than isolated ones | Citation cores squeezed to continuous durations move too fast unless their amplitude or excursions shrink too |
| arXiv 2405.05161 | Austrian Sign Language motion-capture study of verb telicity (2024) | Telic verbs: higher peak velocity, shorter duration | Speed profiles inside a sign carry meaning: keep the annotated sign intact |
| DOI 10.1515/opli-2016-0010 | Towards a classification of weak hand holds (Kimmelman, Sáfár, Crasborn, 2016) | 600+ weak-hand holds in 2.5 h of NGT and RSL | **Holding the left hand still is natural**; motivates the weak-hand hold |
| DOI 10.1016/j.wocn.2013.01.001; 10.5334/labphon.45 | Ormel et al. (2013, 2017) | NGT coarticulation strongest at the weak-hand location | The weak hand adapts most |
| DOI 10.1016/j.wocn.2010.02.003; 10.1515/lp-2012-0019 | Tyrone & Mauk (2010, 2012) | Sign lowering with rate and context | Continuous signing shrinks space, not only time |
| DOI 10.1515/lp-2012-0004 | Grosvald & Corina (2012) | ASL location coarticulation across up to three signs | Locations blend between neighbours |
| DOI 10.1523/JNEUROSCI.05-07-01688.1985 | Flash & Hogan (1985), minimum jerk | Straight path, bell-shaped speed | **Same mean speed** at the same path and time; only the peak falls |

Not verified, so not cited as sources: phrase-final lengthening papers (Mantovan; Wilbur). Phrase-final lengthening here rests on
the project's own ASLLRP measurement (final signs keep 0.583 of their sign-fitted span against 0.349 for medial ones,
`reports/timing_floor_cap_rule.md` §1.1).

## 4. Three composition changes, with offline simulation (task 3)

Code: `signtranslator/generation/wrist_composition.py` (opt-in; tests in §8, `-W error`).

1. **D1, travel trim** (`travel_trim_window(wrists, valid, lo, hi, lo0, hi0, tau)`): each core keeps its annotated sign (margin
   0) and, from each 0.1 s margin, only the frames whose wrists (both, in the clip's own normalisation) stay within τ of the
   sign's first (lead) or last (trail) pose. The plan is unchanged, so the length is RC0's and the cores are squeezed less. The
   asymmetric version uses τ_lead and τ_trail.
2. **D2, weak-hand hold** (`weak_hand_hold(state, plan, one_handed, source, strength)`): over each run of ASL-LEX one-handed
   signs the left arm, wrist rotation and fingers are held (at the preceding two-handed sign's last pose, or the run's medoid
   pose), joins touching the run re-bridged on those channels only; `strength` < 1 keeps part of the motion. Right hand, face,
   body and timing untouched.
3. **D3, phrase-final lengthening** (`final_lengthening(plan, 1.67)`): the last sign gets 1.67× its planned core frames
   (ASLLRP's final/medial ratio), resampled slower; `final_hold` (the last frame held as long) is its control.

### 4.1 Wrist (D20, 498 sentences, same words and plans; "projected" = v5 ledger × D20 ratio, NOT the ledger's level: B4)

| Form | Length | Pooled ×base | Left ×base | Right ×base | Projected pooled / left / right | Inside (of 3) |
|---|---|---|---|---|---|---|
| RC0 v5 | 1.000 | 1 | 1 | 1 | 1.623 / 1.697 / 1.549 | 1 |
| margin 0 (W5 V1, calibration) | 1.000 | 0.825 | 0.846 | 0.802 | 1.339 / 1.436 / 1.243 | 3 |
| D1 trim τ 0.1 | 1.000 | 0.875 [0.871, 0.880] | 0.891 | 0.859 | 1.421 / 1.512 / 1.330 | 3 |
| **D1 trim τ 0.2** | 1.000 | **0.935** [0.932, 0.939] | **0.946** [0.941, 0.950] | 0.925 | **1.518 / 1.605 / 1.432** | 3 (left by 0.010) |
| D1 trim lead τ 0.1 only | 1.000 | 0.915 | 0.926 | 0.902 | 1.484 / 1.572 / 1.398 | 3 |
| D1 trim lead τ 0.2 only | 1.000 | 0.947 | 0.954 | 0.940 | 1.537 / 1.619 / 1.456 | 2 |
| D2 hold (perseverate, full) | 1.000 | 0.882 | **0.770** | 1.000 | 1.432 / 1.307 / 1.549 | 3 |
| D3 final lengthening ×1.67 | 1.088 | 0.939 | 0.939 | 0.938 | 1.523 / 1.594 / 1.453 | 3 |
| D3 control: final hold | 1.088 | 0.934 | 0.934 | 0.933 | 1.516 / 1.586 / 1.445 | 3 |
| tempo ×1.07 (everything slower) | 1.070 | 0.939 | 0.938 | 0.939 | 1.523 / 1.592 / 1.455 | 3 |
| **D1 τ 0.2 + D3** | 1.088 | **0.878** | **0.888** | **0.868** | **1.425 / 1.508 / 1.344** | 3 |
| D1 τ 0.1 + D2 | 1.000 | 0.755 | 0.657 | 0.859 | 1.225 / 1.115 / 1.330 | 3 |

Bootstrap intervals on the ratios are ±0.4–0.6% (`analysis.json`, `r2_summary.json`). 3 Hz ratios move with the raw ones (trim
τ 0.1: 0.901 pooled; hold: 0.736 left).

### 4.2 Meaning (local, one draw, paired on the same sentences)

Margin = v1 per-token likelihood of the own reference minus the blank's at the form's own length; specific = own minus deranged
reference. Spotting has **two definitions here (review N2)**: rows marked ᵒ are round 1's own-word recall only; unmarked rows are
rounds 2–3's own minus next-sentence recall, the declared guard's. Own-only drops run about 1.5× the guard's. Brackets: sentence
resamples only, one draw, no draw variance.
The declared reads' bars, for orientation only: margin and specific lower bound above −0.015, spotting above −0.02.

| Form | Margin vs RC0 v5 (nats) | Specific vs RC0 v5 | Spotting vs RC0 v5 |
|---|---|---|---|
| margin 0 (calibration) | −0.005 [−0.018, +0.007] | +0.001 [−0.016, +0.018] | **−0.046 [−0.058, −0.034]** ᵒ |
| D1 trim τ 0.1 | +0.004 [−0.005, +0.015] | +0.009 [−0.004, +0.023] | **−0.036 [−0.047, −0.026]** ᵒ |
| **D1 trim τ 0.2** | **+0.006 [−0.001, +0.013]** | **+0.013 [+0.004, +0.022]** | −0.009 [−0.017, −0.001] |
| D1 trim lead τ 0.1 | +0.001 [−0.008, +0.011] | +0.006 [−0.005, +0.018] | −0.012 [−0.023, −0.002] |
| D1 trim lead τ 0.2 | +0.006 [−0.001, +0.013] | +0.011 [+0.003, +0.020] | −0.008 [−0.015, −0.000] |
| D2 hold, perseverate, full | **−0.075 [−0.094, −0.057]** | −0.061 [−0.080, −0.042] | **−0.105 [−0.120, −0.091]** ᵒ |
| D2 hold, medoid, full (248) | −0.021 [−0.049, −0.003] | −0.014 [−0.026, −0.002] | not read |
| D2 hold, perseverate, half (248) | −0.013 [−0.034, +0.003] | −0.001 [−0.018, +0.016] | not read |
| D2 hold, medoid, half (248) | −0.009 [−0.028, +0.003] | −0.002 [−0.010, +0.005] | not read |
| D3 final lengthening | +0.001 [−0.005, +0.008] | **−0.021 [−0.029, −0.013]** | +0.002 [−0.004, +0.006] ᵒ |
| D3 control: final hold | +0.001 [−0.005, +0.008] | −0.024 [−0.034, −0.015] | +0.005 [+0.002, +0.008] |
| tempo ×1.07 | +0.001 [−0.005, +0.007] | −0.015 [−0.022, −0.008] | +0.005 [−0.003, +0.013] |
| **D1 τ 0.2 + D3** | **+0.006 [−0.003, +0.015]** | −0.010 [−0.022, +0.003] | −0.009 [−0.018, +0.001] |

### 4.3 Reading

- **D1 is the lever.** The margins' rest excursions are path v1 does not need: trimming them *raises* the sentence-specific
  margin (+0.013 at τ 0.2) while lowering speed at no length cost. The price is spotting, because recogniser v2 learned isolated
  citation clips, approach included; it is steep at τ 0.1 (−3.6 points, close to margin 0's −4.6) and small at τ 0.2 (−0.9).
- **Every way of adding time costs sentence-specificity** on v1 (final lengthening −0.021, final hold −0.024, uniform tempo
  −0.015): longer input makes the deranged reference relatively likelier. So D3 alone fails the sentence-specific bar locally,
  and with D1 τ 0.2 the trim's gain offsets most of it (−0.010).
- **D2 holds the left hand where signers do, but v1 and recogniser v2 both read the generated left hand.** The hold removes 23%
  of left wrist speed and costs 0.075 nats and 10.5 spotting points; the cheapest version (medoid pose, half strength) still costs
  0.009 nats for a 6% left drop. It is a rater question (does a still weak hand read as natural?), not a v1-neutral lever.
- **Minimum-jerk or learned joins are not among the designs**: at a fixed length they can only add path, and the stored read
  measured +15–21% wrist and −0.057 nats.

### 4.4 Round 3: the asymmetric trim and τ 0.15

Same build and readers as rounds 1–2 (D20, 498 sentences, one draw; `read_round3.py`, `r3_summary.json`).

| Form | Length | Pooled / left / right ×base | Projected pooled / left / right | Margin | Specific | Spotting (own − next) |
|---|---|---|---|---|---|---|
| D1 trim τ 0.15 | 1.000 | 0.909 / 0.924 / 0.893 | 1.475 / 1.568 / 1.383 | +0.007 [−0.002, +0.017] | +0.012 [+0.000, +0.024] | **−0.020 [−0.031, −0.009]** |
| D1 trim lead 0.1, trail 0.2 | 1.000 | 0.903 / 0.917 / 0.887 | 1.465 / 1.557 / 1.374 | +0.002 [−0.007, +0.012] | +0.008 [−0.004, +0.021] | −0.016 [−0.027, −0.005] |
| D1 lead 0.1/trail 0.2 + D3 | 1.088 | 0.847 / 0.862 / 0.832 | 1.375 / 1.463 / 1.289 | +0.002 [−0.009, +0.013] | −0.015 [−0.030, −0.001] | −0.013 [−0.024, −0.002] |
| D1 τ 0.15 + D3 | 1.088 | 0.853 / 0.868 / 0.838 | 1.384 / 1.472 / 1.297 | +0.006 [−0.004, +0.017] | −0.012 [−0.026, +0.002] | −0.018 [−0.029, −0.007] |

**The trade-off is one curve.** Each step of τ buys wrist speed with spotting, while v1 stays flat or better:

| τ | Pooled | Left | Spotting | Margin | Specific |
|---|---|---|---|---|---|
| 0.20 | −6.5% | −5.4% | −0.009 | +0.006 | +0.013 |
| 0.15 | −9.1% | −7.6% | −0.020 | +0.007 | +0.012 |
| 0.10 | −12.5% | −10.9% | −0.036 ᵒ | +0.004 | +0.009 |
| 0 (margin 0) | −17.5% | −15.4% | −0.046 ᵒ | −0.005 | +0.001 |

ᵒ own-word recall only (round 1); the other rows are the guard's own − next. Own-only drops run about 1.5× the guard's, so the
τ 0.1 and margin-0 points sit lower on the guard's scale (about −0.024 and −0.031) than shown; the curve's shape is unchanged.

**The pick on D20 was D1 at τ = 0.2** (the only trim with spotting clear of −0.02 on that one draw), with τ 0.2 + D3 as a backup.
**Both are superseded by section 4.5**, where the same forms were re-read on a second development set with draw variance.

### 4.5 Second development set: joins, per-hand freeze, and the trim re-read (after review B4/B5)

**Material (`scripts/wrist_comp/devset.py`):** 600 captions of the L-confirm read's 2,216 OpenASL captions (spent: read once by
that adoption read, verdict final), taken video by video in SHA-256("wrist-dev-v1:" + video) order, 220 videos; RC0 v5's own
R+P+L words and T* frames from that read's stored entries; **dev draws 217–220** from its stored caches (stacked, timed and
L-confirm parts, best of 16), so draws 201–216 (stage B's) and 221–228 (stage A's) are untouched. Every form is composed by one
engine (`engine.compose_variant`; the base equals `meaning_pack_read.compose_at` bit for bit on every checked caption), finger
filter on. Reads: v1 (own, partner caption, blank at each form's own length) and recogniser v2 spotting as **own − next-caption
recall** for every form (N2). Intervals: the two-way bootstrap over draws × videos (`modality_read.resamples`/`twoway`, 2,000
resamples, seed 0), the declared reads' own.

**Step 1, motion only (no instrument), all 2,400 caption-draws:** join and freeze candidates.

| Form | What | Length | Pooled ×base | Left ×base | Right ×base |
|---|---|---|---|---|---|
| A1 | trim τ 0.2 | 1.000 | 0.922 | 0.938 | 0.904 |
| A2 | trim τ 0.2 + final lengthening | 1.103 | 0.858 | 0.874 | 0.841 |
| FL0 | left-margin freeze, τ 0 | 1.000 | 0.933 | **0.873** | 1.000 |
| FB0.2 | both-hand margin freeze, τ 0.2 (time kept, hands decoupled) | 1.000 | 0.939 | 0.951 | 0.925 |
| A1 + FL0 | | 1.000 | 0.884 | 0.865 | 0.904 |
| JD1.5 / JD2 / JD2.5 / JD3 | joins timed by distance, join speed ≤ v sw/s | 1.139 / 1.062 / 1.027 / 1.012 | 0.863 / 0.931 / 0.967 / 0.985 | ≈ pooled | ≈ pooled |
| A1 + JD2.5 | | 1.028 | 0.891 | 0.906 | 0.875 |

Per-draw SDs of the ratios are 0.001–0.011. **Joins:** distance-timed joins lower speed in proportion to the time they add (the
path/time identity), so they are a time lever. Straightening the joins is bounded at 1.4% of left path (D20, path/chord 1.036).
**The weak hand's margins are the large meaning-light path:** freezing only the left arm through the margins (FL0) removes 12.7% of
left speed at no length cost, more than the whole trim does for the left.

**Step 2, read (v1 and spotting), forms fixed from step 1 before any read:** A1, A2, FL0, FL0.1 (left freeze at τ 0.1, the gentle
version), A1 + FL0, A1 + JD2.5; the choice rule for the DRAFT read was committed at 20:52 UTC, before this read finished
(`reports/wrist_composition/arm_choice_rule.txt`).

| Form | Pooled / left / right ×base | Dev raw levels (inside span by) | Margin (2.5%, 97.5%) | Specific | Spotting (own − next) | Eligible |
|---|---|---|---|---|---|---|
| A1 trim τ 0.2 | 0.922 / 0.938 / 0.904 | 1.469 / 1.566 / 1.373 (+0.077 / +0.049 / +0.236) | −0.0070 [−0.0147, +0.0005] | −0.0058 [−0.0144, +0.0036] | −0.0102 [**−0.0207**, −0.0005] | no (spotting) |
| A2 τ 0.2 + final | 0.858 / 0.874 / 0.841 | 1.368 / 1.459 / 1.277 | −0.0087 [**−0.0172**, −0.0006] | **−0.0313** [−0.0412, −0.0210] | −0.0017 [−0.0172, +0.0138] | no |
| FL0 left freeze τ 0 | 0.933 / 0.873 / 1.000 | 1.487 / 1.457 / 1.518 | −0.0144 [**−0.0216**, −0.0065] | −0.0025 [−0.0104, +0.0060] | −0.0038 [−0.0106, +0.0033] | no (margin) |
| **FL0.1 left freeze τ 0.1** | **0.955 / 0.914 / 1.000** | **1.522 / 1.526 / 1.518 (+0.024 / +0.089 / +0.090)** | **−0.0077 [−0.0129, −0.0018]** | **−0.0011 [−0.0070, +0.0046]** | **−0.0012 [−0.0064, +0.0042]** | **yes** |
| A1 + FL0 | 0.884 / 0.865 / 0.904 | 1.409 / 1.444 / 1.373 | −0.0127 [**−0.0229**, −0.0023] | −0.0072 [**−0.0171**, +0.0034] | −0.0120 [**−0.0229**, −0.0014] | no |
| A1 + JD2.5 | 0.891 / 0.906 / 0.875 | 1.420 / 1.513 / 1.328 | −0.0085 [**−0.0177**, +0.0004] | −0.0125 [**−0.0229**, −0.0014] | −0.0102 [**−0.0205**, −0.0011] | no |

Base (RC0 v5) levels on this set: 1.594 / 1.669 / 1.518 (pooled and left outside the span by 0.048 and 0.054). Bold bounds fail
the declared bars (margin and specific −0.015, spotting −0.02).

**Reading.**
- **The 0.2 trim does not transfer.** D20's one draw read it +0.006 nats and −0.009 spotting; with four draws and video clustering
  on OpenASL it reads −0.007 and −0.010, and spotting's bound crosses −0.02. Selection on one D20 draw (section 6) is the likely
  cause.
- **Every lever that adds time costs the sentence-specific margin** (A2 −0.031, A1 + JD2.5 −0.012), as on D20.
- **FL0.1 is the one eligible form**: it removes 8.6% of left speed and 4.5% pooled with the dominant hand, the timing and the sign
  frames untouched, and costs v1 0.008 nats on the margin and nothing resolvable on specificity or spotting. It brings this set's
  three raw levels inside the span with more than delta (0.017 / 0.018 / 0.020) of room. The full freeze (FL0) doubles the left
  effect but costs 0.014 nats.
- **What FL0.1 is, linguistically:** the non-dominant hand stops rising out of and dropping back to rest around each sign (the
  citation clip's epenthesis); it is the margin-only, partial form of the weak-hand hold, whose full version cost 0.075 nats.

## 5. DRAFT declared-read plan (task 4; not declared; rewritten after review B1–B5)

> **Built (2026-12-29, after the coordinator's decision to proceed with FL0.1):** the rule is `reports/wrist_freeze_rule.md` (written for
> independent review, no declaration line; `check_declared` passes on it locally), the read `scripts/wrist_freeze_read.py` (both stages,
> the held baseline embedded), the job `runpod/fleet/wrist_freeze.sh`, candidate v6 (`configs/rc0/candidate_v6.json`, opt-in, switched by
> the stage-B verdict, falling back to v5), and the R2 dry run (`reports/wrist_freeze_dry_run.json`, counts only: dev 927 captions in 48
> episodes, 1,854 reads per draw, 116 extra entries; test 2,000 + 450, 8,399 reads per draw, 290 extra entries, stage B's store closed
> until stage A's go). Where this section and the rule differ, the rule holds.
> After the second review (`reports/wrist_freeze_review.md`): stage B reads **15 draws (201–215)**, three per pod, with no smoke-rate
> fallback; at 15 draws the margin guard passes with 0.97 / 0.75 / 0.51 and adoption is about 0.97 / 0.64 / 0.32 at a within-episode share
> of 0 / 0.2 / 0.5; stage B costs 91–119 L40S-h plus the reference.

**Status: DRAFT. Not declared, no time stamp, nothing launched, no DM70 sentence, state or report opened.** Declaring needs: the
pod job (not written yet) built on the code below; an independent review of this rule and that code, and its fixes; **both stages
declared in one commit**, with no edit between them; the stamp written with the clock read at that moment. Stage B's job reads the
stored stage-A verdict's `choice` field and refuses if it is absent or not `go`. Evaluation only: nothing trains.

**Code that exists now:** `signtranslator/generation/wrist_composition.py` (`freeze_margin_clip`, `freeze_pieces`, the trim helpers,
`variant_key`, `state_digest`); `scripts/wrist_comp/engine.py` (`compose_variant`, the variant-keyed `VariantCache`, `check_texts`);
`scripts/wrist_comp/stage_guard.py` (the two-stage store guard); `scripts/wrist_comp/power_wrist.py`; tests
`tests/test_wrist_composition.py`, `tests/test_wrist_composition_review.py`, `tests/test_wrist_comp_engine.py`,
`tests/test_wrist_stage_guard.py`.

### 5.1 Question

On fresh DailyMoth captions no instrument has read, is RC0 v5 with the left-margin freeze (FL0.1) non-inferior to RC0 v5 on
instrument v1's likelihood margin, keeping every guard, while lowering the pooled and left wrist speed? If so it joins RC0 as a new
candidate (candidate v6, RC0 v5's pinned files untouched), and the wrist-drift ledger gains its row at the arm's DM70 levels.

### 5.2 Forms

| Form | What | Frames |
|---|---|---|
| **B** = R+P+L | RC0 candidate v5 (`configs/rc0/candidate_v5.json`, canonical `36b40096…`, switch on), T*, margin 0.1, finger filter E | RC0's |
| **FL0.1** | B with every word clip's margin frames frozen on the left arm chain and fingers beyond 0.1 shoulder widths of the sign's own first/last left-wrist position (`compose_variant(..., {"freeze": {"left": 0.1}})`) | B's exactly; B's blank serves both |
| Stage B only, from the held baseline rule (`reports/fresh_baseline_rule.md`, branch `fresh-baseline-read` `4d926c1`, merged here) | R+P (v4), official, the one-time real and blank reference, the 64-sentence cross-check | as that rule |

- **State reuse (review B2):** the meaning pack read's key `(words, groups, frames)` would serve B's state as FL0.1's. The job
  composes through `engine.compose_variant` with reuse keyed by `wrist_composition.variant_key` (the variant included) and records
  each state's `state_digest`; it refuses if FL0.1's digest equals B's on more sentences than its words allow (sentences whose
  margins hold no far left frame are legitimately identical: 3.2% of the development captions). Tested: `test_cache_never_serves_
  the_base_state_to_a_variant`; a mutant dropping the variant from the key is killed by it.
- **Candidate v6's entry point** needs the same variant-aware engine: `rc_translate`'s compose checks compare against `compose_at`
  bit for bit, so they must compare against `compose_variant` with the configured variant instead (N9).
- **Texts (N3):** the job asserts, per sentence, that the reader's reference and partner texts are the plan's (`engine.check_texts`).

### 5.3 Stage A: `dm70-fresh-v1-dev` (927 captions in 48 episodes, pinned `40af85a6…`)

- **Draws 221–228** (8; their stacked and timed caches are stored, plus an extra cache for the dev entries they lack, official
  recipe), disjoint from stage B's 201–216 and from the development reads' 217–220 (`stage_guard.check_draws`).
- **Store guard mode A** (`stage_guard.allowed(key, "A", names=...)`): the dev set and its clips' states and reports; never the
  test set, FLEURS or their states; everything else as the baseline's guard allows. Tested.
- **Reads:** B and FL0.1 by v1 (own, partner, blank at B's length) and recogniser v2 (own − next), the six wrist readings.
- **Go rule (declared now, mechanical, on point estimates: N10):** go if FL0.1 − B has margin ≥ −0.015, sentence-specific ≥ −0.015,
  spotting ≥ −0.02, and pooled and left wrist differences ≤ −delta (−0.01716, −0.01763). Otherwise **no-go**: stage B is not run,
  the dev numbers are reported, and the freeze is closed under this rule. FL0.1's dev raw levels against the span are reported
  beside the decision; they decide nothing.
- **Nothing is adopted at stage A**, and its sentences never enter stage B.

### 5.4 Stage B: `dm70-fresh-v1-test` (2,000 captions in 230 episodes, pinned `e637ff87…`), embedding the held baseline

- **Draws 201–216**, the baseline's 16 (its pinned stacked and timed caches plus its 290-entry extra cache per draw). Store guard
  mode B: the baseline's guard exactly, and only after stage A's verdict is stored (`stage_guard.allowed(key, "B", stage_a_done=...)`).
- **FL0.1 is composed on the natural set only** (2,000); FLEURS keeps the baseline's forms, report only.
- **Primary:** v1 likelihood margin over the blank at the form's own length, FL0.1 − B, per draw and caption, mean over draws of
  the mean over captions; two-way bootstrap over draws × episodes, 10,000 resamples, seed 0. **Non-inferiority: one-sided 97.5%
  lower bound (`lower_adjusted` at 0.025) above −0.015 nats.** Superiority reported only if the bound is above 0 (not expected).
- **Guards (each must hold):**
  - sentence-specific margin (own − partner), one-sided 97.5% lower bound above −0.015;
  - BLEU, paired corpus-BLEU difference, lower bound above −0.50;
  - recogniser v2 spotting (own − next recall): **the 2.5th percentile of the two-way bootstrap (`ci95[0]`, i.e. one-sided
    97.5%, as `meaning_pack_read` computes it: N7)** above −0.02;
  - the project-wide wrist guard (`wrist_guard_history.side_rule`, delta 2.5% of the span's width), **which is not binding for this
    lever** (N8): FL0.1 leaves the right wrist exactly unchanged and lowers the others, and the guard fails a lowering reading only
    if it starts inside the span and falls more than delta below its bottom.
- **Wrist aim (must hold; the binding wrist criterion):** the one-sided 97.5% upper bounds of the pooled and left raw differences
  below −delta (−0.01716, −0.01763). Development: −0.072 and −0.144 with bounds near −0.067 and −0.135.
- **Adoption:** primary non-inferiority, every guard and the wrist aim.
- **The release bar** is judged by the ledger on FL0.1's own DM70-test levels (`wrist_guard_history.ledger` takes the adopted arm's
  level on its read's set), and is met only if all three raw readings are inside the span. No D20 or OpenASL figure here supports
  "release bar met" on DM70 (B4); the OpenASL development levels (1.522 / 1.526 / 1.518) say only that the same lever would bring
  that set inside.

### 5.5 Power, with episode clustering (review B3; `scripts/wrist_comp/power_wrist.py`, `reports/wrist_composition/power_FL0.1.json`)

The baseline's planning model (D = truth + sentence + draw, a share ρ of the sentence variance common to an episode) and its two-way
bootstrap, on DM70 test's own structure (2,000 captions, 230 episodes, 16 draws) and on a model of the dev pool (927 captions, 48
episodes, 8 draws), 200 simulated reads × 1,000 resamples each. Inputs: FL0.1's second-development figures (truth, per-caption SD,
per-draw SD): margin −0.0077, 0.0747, 0.0041; specific −0.0011, 0.0888, 0.0035; spotting −0.0012, 0.0907, 0.0027. The OpenASL
within-video share was estimated at about 0 (0.00–0.01); ρ 0.2 and 0.5 are the baseline's planning values.

| Guard | Stage B pass, ρ = 0 / 0.2 / 0.5 | Stage B SE | Stage A go (point ≥ bar), ρ = 0 / 0.2 / 0.5 |
|---|---|---|---|
| margin (bound > −0.015) | **0.98 / 0.78 / 0.49** | 0.0020 / 0.0029 / 0.0038 | 1.00 / 0.88 / 0.80 |
| sentence-specific | 1.00 / 0.99 / 0.92 | 0.0022 / 0.0033 / 0.0045 | 1.00 / 0.99 / 0.92 |
| spotting (ci95[0] > −0.02) | 1.00 / 1.00 / 1.00 | 0.0021 / 0.0033 / 0.0045 | 1.00 / 1.00 / 0.98 |
| wrist aim | ≈ 1 at every ρ (effect −0.072 pooled, −0.144 left, against −0.017) | | ≈ 1 |
| **Adoption through both stages** (product; guards positively correlated, so at least this) | **≈ 0.97 / 0.67 / 0.32** | | |

- **Stage A outcomes:** go with probability about 0.99 / 0.87 / 0.71; no-go otherwise, almost always on the margin.
- **The margin guard limits the read, and no feasible size moves it:** its SE is held by the 230 episodes (more draws change it by
  under 0.0002), and the true effect (−0.0077) sits halfway to the bar. Power reaches 0.8 only if the within-episode share is below
  about 0.2. The review's other lever, looser stage-A thresholds, cannot help stage B; the stage-A thresholds are already the
  bars themselves.
- **For comparison, the 0.2 trim (A1)** would be adopted through both stages with about 0.47 / 0.07 / 0.01 at the same three shares (its margin,
  specific and spotting each sit near their bars on the second development set).

### 5.6 Compute (from the held baseline's measured rates: 1.8–2.6 s per caption-form read, 2,892 cache samples per L40S-hour)

| Item | Estimate |
|---|---|
| Stage B, baseline part per draw | 5,949 reads (3.0–4.3 h) + its 290-entry extra cache (1.6 h): 4.6–5.9 h |
| Stage B, FL0.1 per draw | 2,000 reads, its blank B's: 1.0–1.4 h |
| Stage B, 16 draws | 90–117 L40S-h, plus the reference (2.5–3.6 h, on a freed pod) and smokes (3.6 h): **96–124 L40S-h, $105–135** (1.5× worst case $203) |
| Stage B wall time | busiest pod (4 draws) 23–30 h: **at the 30 h per-pod budget at the upper rate**. Declared now: if the smoke's measured rate projects more than 29.5 h on the busiest pod, draw 216 is dropped (15 draws, decided from the smoke alone, before any draw is read); the margin's SE does not depend on the draws |
| Stage A, 8 draws | extra cache 0.8–1.6 h and 1,854 reads (0.9–1.3 h) per draw: 14–24 h plus smokes (3 h): **17–27 L40S-h, $19–29**; wall time 4–7 h on five pods |
| Both stages | **about 113–151 L40S-hours, $124–164**; five L40S at $5.45/h, under the $6/h cap |

### 5.7 What the read does not touch

C20, the reserve, rater draws, How2Sign test, c00, RC0's pinned files and the avatar digest. The dev set only in stage A; the test
set only in stage B and only after stage A's stored go.

## 6. Limits and selection history (rewritten after review B5)

**What was read, and when (D20, one word draw, the a10 cache plus 24 locally generated words):**
- **Round 1** (`read_v1.py`, `spot.py`; v1 on 498 sentences, recogniser v2 own-word recall on 493): base, margin 0, trim τ 0.1,
  weak-hand hold (perseverate) alone and with τ 0.1, final lengthening. τ 0.05 and 0.2 were computed **motion only** in the
  decomposition (`decompose.py`) and not read in round 1.
- **Round 1b** (`read_v1_hold.py`, 248 sentences, v1 only): four hold variants (medoid, half strength, medoid half, medoid + τ 0.1),
  added **after** round 1 showed the full hold's cost.
- **Round 2** (`read_round2.py`, own − next spotting from here on): τ 0.2, lead-only τ 0.1 and 0.2, final hold, tempo ×1.07,
  τ 0.2 + final lengthening, added **after** round 1 showed τ 0.1's spotting cost.
- **Round 3** (`read_round3.py`): τ 0.15, asymmetric lead 0.1 / trail 0.2, each alone and with final lengthening, added **after**
  round 2.
- **In all, about 20 forms were read by an instrument on the same single draw of D20.** τ 0.2 was chosen because it was the only
  trim whose spotting point and interval stayed clear of −0.02, the same bar the declared guard uses. The family is paired on one
  draw and monotone in τ, so the selection bias on the chosen point is probably small, but it is not zero, and one draw's brackets
  understate the uncertainty 2–3× (B5).
- **From here, D20 is exhausted for selection.** Every later choice (section 4.5) was made on a second development set (the
  spent L-confirm OpenASL captions, draws 217–220), and the DRAFT read fixes τ = 0.2 for both stages: no further selection happens
  on the fresh dev set except the declared mechanical choice of section 5.3.

**Other limits:**
- Automatic readers only. The local read tracks W5's declared read for margin 0 on v1 (−0.005 vs −0.010 nats); spotting is not
  calibrated by that comparison (N2).
- **No D20 or OpenASL projection is the ledger's level** (B4): `wrist_guard_history.ledger` takes the adopted arm's level on its
  own read's set, so the release bar would be judged on the arm's DM70-test levels, which no one has measured.
- Recogniser v2's spotting rewards citation-form approach; the guard protects against losing signs, but part of what it
  penalises here is the epenthesis real continuous signing drops.
- ASL-LEX types 89% of the word uses; the hold treats the rest as two-handed.
- **Trim semantics (review N4):** a frame is kept only if *every* tracked wrist is within τ of the sign's pose, so a drifting weak
  hand cuts the dominant hand's approach too (the per-hand freeze of section 4.5 decouples them); untracked frames count as near;
  the walk stops at the first far frame; the distance is to the sign's first/last pose, not the step size. The review's tests pin
  all four.

## 7. Response to the independent review (`reports/wrist_composition_review.md`, 19ce2f5)

| Finding | What was done |
|---|---|
| **B1** baseline embedding | The held baseline (`fresh-baseline-read` 4d926c1) is merged; stage B uses its 16 draws 201–216, its forms, reference and cross-check; margin 0 dropped from stage B; the arm on the natural set only; cost from its measured rates (§5.6), with the 30 h per-pod limit handled by a declared 15-draw fallback; stage A gets draws 221–228 and its own store-guard mode (`stage_guard.py`, tested) |
| **B2** state reuse | `variant_key` (variant in the key), `engine.VariantCache`, `state_digest`; tests; the mutant that drops the variant is killed; the job's digest check and candidate v6's variant-aware compose check are specified (§5.2) |
| **B3** clustered power | `power_wrist.py`: the baseline's model and two-way bootstrap on DM70 test's 230 episodes and the dev pool's 48; adoption ≈ 0.97 / 0.67 / 0.32 at ρ 0 / 0.2 / 0.5, limited by the margin guard; not raisable to 0.8 at ρ ≥ 0.2 by any feasible size (§5.5) |
| **B4** bigger lever, ledger framing | Joins analysed (straightening ≤ 1.4% of left path; distance-timed joins are a time lever with the time levers' sentence-specific cost); per-hand margin freeze found; read with draw variance on a second development set; FL0.1 chosen by a pre-committed rule; projection labelled "not the ledger's level" everywhere; no release-bar claim (§0, §4.5, §5.4) |
| **B5** selection history | §6 rewritten (what was read on D20, when arms were added, about 20 forms on one draw); D20 brackets labelled one-draw; D20 treated as exhausted; new choices on the second development set only |
| N1 | `nested_windows` clamp inside `trim_window`/`trim_pieces`/`freeze_margin_clip`; tested |
| N2 | Spotting rows labelled by definition (ᵒ = own only); calibration restated; every new read uses own − next |
| N3 | `engine.check_texts`; `read_dev.py` calls it; the job must (§5.2) |
| N4 | Semantics stated (§6); the per-hand freeze decouples the hands |
| N5 | Held pose taken from the nearest tracked frame, else the run's tracked medoid, else the run is skipped; the strict xfail is now a passing test |
| N6 | `final_lengthening` updates `scale`; `FPS` used by `distance_joins` |
| N7 | Spotting guard stated as the 2.5th percentile (one-sided 97.5%), as the code computes it |
| N8 | The project-wide wrist guard is stated as non-binding; the wrist aim is the binding criterion |
| N9 | One helper (`wrist_composition.trim_pieces`/`trim_window`) in every script; the refactored `decompose.py` reproduces its stored rows exactly (3 of 3 sentences, every variant); `engine.compose_variant` for the job |
| N10 | Stage A's rule states it compares point estimates |
| Mutation run | 31 of 31 mutants killed by the four test files (7 new mutants for the new code) |

## 8. Files and provenance

Branch `wrist-composition-research` (worktree `~/src/st-wrist-comp`), from main `a770331`, with `fresh-baseline-read` 4d926c1
merged.

- Code: `signtranslator/generation/wrist_composition.py`; `scripts/wrist_comp/` (D20 rounds: `d20_plan.py`, `gen_missing.py`,
  `decompose.py`, `analyse.py`, `read_v1.py`, `read_v1_hold.py`, `spot.py`, `analyse_v1.py`, `read_round2.py`, `read_round3.py`,
  `analyse_r2.py`; second development set: `devset.py`, `read_dev.py`, `analyse_dev.py`; the read: `engine.py`, `stage_guard.py`,
  `power_wrist.py`; review: `review_mutants.py`); tests `tests/test_wrist_composition.py`, `tests/test_wrist_composition_review.py`,
  `tests/test_wrist_comp_engine.py`, `tests/test_wrist_stage_guard.py`. The D20 scripts ran before the N9 refactor; the refactor
  reproduces their stored rows.
- Summaries (committed, no caption text): `reports/wrist_composition/analysis.json`, `v1_summary.json`, `hold_summary.json`,
  `r2_summary.json`, `r3_summary.json` (D20); `devmot_summary.json`, `devread_summary.json` (second development set);
  `power_in_FL0.1.json`, `power_FL0.1.json`, `power_in_A1.json`, `power_A1.json`; `arm_choice_rule.txt` (committed 1f81d25,
  before the second development read finished).
- Per-caption rows (contain caption text; not committed, regenerable deterministically): scratchpad `wristcomp/` (`d20_plan.json`
  `8f179264…`, `dec_*`, `v1_*`, `v1hold_0`, `spot_*`, `r2_*`, `r3_*` on D20; `devmot_217…220`, `devread_0…1920` on the second set).
