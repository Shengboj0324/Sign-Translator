# Wrist speed and the composition step: where RC0 v5's excess comes from, what the literature offers, three changes, and a DRAFT read

Written 2026-12-29 (UTC), branch `wrist-composition-research`. **Research, report only.** Mac only (CPU, `nice`, one BLAS thread,
at most six processes, each under 8 GB). No pod, no GPU, no declared read; R2 was read only. **D20 only** (the 500 How2Sign val
sentences every Round 20 composition decision was developed on, sha `d311703b…`). The fresh DM70 dev and test sets, FLEURS, C20,
the reserve, the rater draws, How2Sign test and c00 were not opened. RC0's pinned files are untouched; the new code is opt-in and
nothing in RC0 or any declared read calls it.

## 0. Answer

| Question | Answer |
|---|---|
| How fast is RC0 v5 on D20? | Raw pooled **1.660** sw/s (1.89× D20 real 0.878), left **1.706** (2.37× real 0.720), right **1.615** (1.55× real 1.040). The v5 ledger (OpenASL, declared reads) reads 1.623 / 1.697 / 1.549: D20 reproduces it within 0.04. |
| Where does it come from? | Mean speed is path ÷ time. RC0 v5 on D20 is already **1.39× real's length**, so the excess is **path**, not hurry. Per side, the left wrist's path is 41% joins, 42% annotated sign, **11% lead margin** (approach from rest, the fastest region: 2.6 sw/s in 7% of the steps) and 7% trail margin. Word cores are squeezed 1.65× in time (path kept 0.89). One-handed signs (42% of words) still move the generated left wrist at 0.72 sw/s, real signers' whole-sentence left average; joins in and out of one-handed signs carry 68% of the left join path. Lever L adds +0.006 pooled, +0.011 left on D20 overall. |
| What do learned / minimum-jerk transitions do? | At a fixed length they **cannot** lower the mean (path ≥ chord); the stored local read had them raise it 15–21% and cost 0.057 nats. The literature that does lower speed does it by **cutting rest excursions** (Sign Stitching, arXiv 2405.07663), **holding the weak hand**, or **adding time** (distance-based join durations, phrase-final lengthening). |
| Best change on the evidence | **Travel trim** of the 0.1 s core margins (`wrist_composition.travel_trim_window`): drop margin frames whose wrists are more than τ shoulder widths from the sign's own first/last pose. At **τ = 0.2**: wrist −6.5% pooled, −5.4% left, −7.6% right at the same length; v1 margin **+0.006** [−0.001, +0.013], sentence-specific **+0.013** [+0.004, +0.022], spotting −0.009 [−0.017, −0.001]. Projected onto the v5 ledger: 1.518 / 1.605 / 1.432, **all inside the span, left by only 0.010**. Smaller τ lowers the wrist more but spotting falls past −0.02 at τ ≤ 0.15. Backup: τ 0.2 plus phrase-final lengthening (×1.67 on the last sign, +8.8% length): −12.2% / −11.2% / −13.2%, projected 1.425 / 1.508 / 1.344, v1 +0.006, spotting −0.009, sentence-specific −0.010 [−0.022, +0.003]. The DRAFT read (section 5) chooses between them on the fresh dev set, then reads one on the fresh test set. |
| Weak-hand hold | Lowers left wrist speed most (−23%, right untouched) but **costs v1 0.075 nats and 10.5 spotting points**; gentler versions still cost 0.009–0.021 nats. Not a v1-neutral lever; a rater question. |

Every number above is **one word draw on D20 with automatic readers**: a development simulation, not evidence for adoption.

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

Code: `signtranslator/generation/wrist_composition.py` (opt-in; tests `tests/test_wrist_composition.py`, 9 tests, `-W error`).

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

**The pick: D1 at τ = 0.2**, the only trim with spotting clear of −0.02 and every v1 reading non-negative; it is the best-supported
single change. Its weakness is size: projected left 1.605 against the span's top 1.615. **The backup: D1 τ 0.2 + D3** (−11%
left, projected 1.508, length +8.8%), whose risk is the sentence-specific margin (−0.010 [−0.022, +0.003]). Both go to the dev
stage below; the test stage reads one.

## 5. DRAFT declared-read plan (task 4; not declared)

**Status: DRAFT. Not declared, no time stamp, nothing launched, no fresh sentence opened.** It may be declared only after (i)
independent reviews of this rule and of the code (the trim inside the composition, the pod job, the verdict), (ii) the code pinned
as the declaring commit, (iii) the stamp written with the clock read at that moment. Style and statistics follow the L-confirm
read (`reports/lexical_miss_confirm_rule.md`) and W5 (`reports/w5_variant_rule.md`). Evaluation only: nothing trains.

### 5.1 Question

On fresh DM70 sentences no instrument has read, does RC0 v5 with the travel trim lower the wrist (pooled and left) while staying
non-inferior on instrument v1's likelihood margin and keeping every meaning guard? If so, the trim joins RC0 as a new candidate
(candidate v6; RC0 v5's pinned files untouched) and the wrist-drift ledger gains its row.

### 5.2 Forms (fixed now, from D20 only)

| Form | What | Plan and length |
|---|---|---|
| **B** (base) | RC0 candidate v5 (`configs/rc0/candidate_v5.json`, canonical `36b40096…`, switch on), R+P+L words at T* frames, cores margin 0.1, finger filter (5 Hz, order 4) | RC0's |
| **A1** | B with every core window cut by `travel_trim_window(…, tau=0.2)` on the word's own clip (lead and trail; annotated sign always kept) | **B's plan and frames exactly** (so B's blank serves both) |
| **A2** | A1 with `final_lengthening(plan, 1.67)` on the last sign | +round(0.67 × last core) frames; its own blank |
| report only | margin 0 (W5's V1, the calibration lever) | B's |

Words, plans, draws and seeds are shared by every form of a draw; the read checks each form's words and plan against B's
(A1: equal; A2: equal but the last core).

### 5.3 Stage A: development, `dm70-fresh-v1-dev` (927 sentences, pinned `40af85a6…`)

- **Draws:** 8 fresh word draws with the official recipe (best of 16 by v3d, gains on; seeds `rerank_seeds(draw_seed(entry, K),
  16)` for K in a new range); the pod's reproduction check first (the a10 cache's official arm, 32 clips, exact).
- **Reads:** v1 (likelihood own, deranged, blank at each length; beam-4 BLEU), recogniser v2 spotting (own and next-sentence
  recall), the six wrist readings, for B, A1, A2 and margin 0.
- **Purpose:** transfer of the D20 effects and choice between A1 and A2 by the rule below. **Nothing is adopted at stage A**, and
  its sentences never enter stage B.
- **Choice rule (declared now, applied mechanically to stage A's point estimates, two-way bootstrap as in 5.5):**
  1. A form is *eligible* if its margin, sentence-specific margin and spotting differences from B have point estimates at least
     −0.005, −0.005 and −0.012, and its BLEU difference at least −0.25.
  2. **A1** is chosen if eligible and its three raw means on the dev set lie inside the real-signer span (W5's pinned span) by at
     least delta (the project-wide guard's: 0.01716 / 0.01763 / 0.02031).
  3. Else **A2** if eligible and its three raw means lie inside the span by at least delta.
  4. Else the eligible form with the larger pooled reduction, labelled "does not reach the span".
  5. Else **no-go**: stage B is not run; the dev numbers are reported and the trim is closed under this rule.

### 5.4 Stage B: declared read, `dm70-fresh-v1-test` (2,000 sentences, pinned `e637ff87…`)

- **Forms:** B and the stage-A choice (one arm, so no multiplicity correction); margin 0 report only.
- **Draws:** 32 fresh draws (a new seed range, disjoint from stage A's).
- **Primary:** v1 likelihood margin over the blank at the form's own length, arm − B, per draw and sentence, mean over draws of
  the mean over sentences. **Non-inferiority: one-sided 97.5% lower bound above −0.015 nats.** Superiority reported only if the
  lower bound is above 0.
- **Guards** (each must hold):
  - sentence-specific margin (own − deranged), lower bound above −0.015;
  - BLEU, paired corpus-BLEU difference, lower bound above −0.50;
  - recogniser v2 spotting, own-word minus next-sentence recall, 95% lower bound above −0.02;
  - **the project-wide wrist guard** (`wrist_guard_history.side_rule`, delta 2.5% of the span's width, raw readings deciding,
    3 Hz reported), which a lowering lever holds unless the right wrist falls far below the span.
- **Wrist aim** (why the lever exists; must hold): the upper 97.5% bounds of the pooled and left raw differences below
  **−delta** (−0.01716 and −0.01763). The arm's six readings against the span and the ledger updated with this row are reported;
  the release bar is met only if every raw reading of the ledger lies inside the span.
- **Adoption:** primary non-inferiority, every guard and the wrist aim. Refusals, void conditions, write-once keys and
  reproduction checks as in the L-confirm rule.

### 5.5 Statistics and power

Two-way percentile bootstrap (draws × videos), 10,000 resamples, seed 0, one-sided 97.5%, as `lexical_miss_confirm_read`.
From D20's one draw (per-sentence SDs of the A1 − B differences: margin 0.084, specific 0.106, spotting 0.092; W5's per-draw SDs
of margin 0's differences, 0.009 nats and 0.013 spotting) and 2,000 × 32: SE about 0.0025 (margin), 0.003 (specific), 0.003
(spotting). If D20's points transfer (+0.006, +0.013, −0.009), the primary and the specific guard pass with probability near 1,
spotting with about 0.94, the wrist aim near 1. A2's specific guard (point −0.010, SD 0.145) passes with about 0.5 at stage B,
which is why stage A prefers A1.

### 5.6 Compute (estimates from the L-confirm read's measured rates; nothing has run)

| Stage | Caches | Reads | L40S-hours | Cost at $1.09/h |
|---|---|---|---|---|
| A, dev (927 × 8 draws, 4 forms + blanks) | DM70-dev entries × 16 per draw | about 4 × 927 per draw | about 20–30 | about $25–35 |
| B, test (2,000 × 32 draws, 2 forms + blank) | DM70-test entries × 16 per draw | about 2 × 2,000 per draw | about 110–150 | about $120–165 |

Five L40S at $5.45/h stay under the $6/h cap; stage B's wall time about 25–30 h.

### 5.7 What the read does not touch

C20, the reserve, rater draws, How2Sign test, c00, FLEURS (report-only stratum, not read here), and RC0's pinned files. The trim
code enters the composition only through a new candidate configuration and its own code pins.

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

## 7. Files and provenance

Branch `wrist-composition-research` (worktree `~/src/st-wrist-comp`), from main `a770331`.

- Code: `signtranslator/generation/wrist_composition.py`; `scripts/wrist_comp/` (`d20_plan.py`, `gen_missing.py`,
  `decompose.py`, `analyse.py`, `read_v1.py`, `read_v1_hold.py`, `spot.py`, `analyse_v1.py`, `read_round2.py`,
  `read_round3.py`, `analyse_r2.py`); `tests/test_wrist_composition.py`. `wrist_composition.py` gained `source`, `strength` and
  `final_hold` after `decompose.py`, `read_v1.py` and `spot.py` ran; their defaults are unchanged.
- Summaries (committed, no sentence text): `reports/wrist_composition/analysis.json`, `v1_summary.json`, `hold_summary.json`,
  `r2_summary.json`, `r3_summary.json`.
- Per-sentence rows (contain D20 text; not committed, regenerable deterministically): scratchpad `wristcomp/`
  (`d20_plan.json` `8f179264…`, `dec_*.json`, `v1_*.json`, `v1hold_0.json`, `spot_*.json`, `r2_*.json`, `r3_*.json`).
