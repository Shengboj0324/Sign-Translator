# Learned transitions ("in-betweening") between word cores: headroom, design, prototype, local read

Written 2026-12-21 (UTC). **Report only.** Local Mac, CPU, `nice`, one BLAS thread, at most two processes of this
work at a time, every process under 4 GB (peaks: v1 reads 3.65 GB, rebuilds 2.10 GB, training 1.73 GB). No pod, no
GPU. R2 read only, except the write-once copies of this work's outputs under `round20/transitions/` (section 8). D20
only for instrument reads; training data How2Sign **train** (no c00) and ASLLRP **train**; held-out data How2Sign train
videos held out by hash and ASLLRP **val**. C20, the reserve, the rater draws, How2Sign test and val outside D20, c00
and ASLLRP test were not read.

## 0. Answer

| Question | Result | Verdict |
|---|---|---|
| What do linear joins cost **real** signing on v1? (D20, 480 sentences, real cores, the composition's own true-length plan) | **−0.042 nats [−0.055, −0.031]** likelihood margin, **−0.55 BLEU [−1.03, −0.06]**. Joins placed where a straight line fits best: −0.039 [−0.050, −0.029], −0.55 [−1.07, −0.08] | The **ceiling** for a perfect transition model with real cores. An overestimate (section 1.3) |
| How much of that can a boundary-conditioned model recover? | Minimum-jerk: −0.004 [−0.012, +0.004]. Learned prototype: −0.002 [−0.010, +0.006] at the plan's places, **−0.020 [−0.027, −0.013]** at aligned places; BLEU ±0.01 [±0.45] | **Nothing resolvable.** The lost part looks like the real frames' content, not join shape |
| Does the prototype beat crossfade on held-out real transitions (motion)? | **Yes on ASLLRP val true transitions**: wrist error −41% (0.0377 against 0.0640), speed ratio 0.97 (crossfade 0.81), speed-profile r 0.73 (0.15), fingers 16.8° (26.1°). Against minimum-jerk: wrist −4%, fingers −38%, profile +0.03 | Motion: GO for the prototype |
| Does it improve the **composition** on v1? (official form, D20, predicted timing, 494 sentences, rebuild exact on 494 of 494) | Likelihood **−0.057 nats [−0.068, −0.047]**, BLEU −0.17 [−0.54, +0.18], wrist 1.753 → **2.016** shoulder widths/s (span 1 of 6 → 0 of 6). Minimum-jerk joins: −0.059 [−0.070, −0.049], BLEU −0.27, wrist 2.115 | **Harmful**, resolved |

**Recommendation: NO-GO for GPU training now.** The local simulation the evidence rule asks for was run on the
deployable form itself, and it points the wrong way on both the primary instrument and the wrist bar. The ceiling with
real cores is about 0.04 nats and 0.5 BLEU, a model that only sees the boundaries recovers none of it, and on the
composition any join that carries the cores' velocity into the gap (minimum-jerk or learned) lowers likelihood by about
0.06 nats and speeds the wrist up by 15–21%. The composition's slow linear joins act as pauses between squeezed cores,
and v1 prefers them. The SignSparK "+0.21 BLEU" is a different experiment (section 2) and doesn't transfer. The
condition for re-opening is in section 7: a transition model has to pass the same local composition read first, at
zero GPU cost, most plausibly after W5 un-squeezes the cores.

## 1. Headroom: what joins cost real signing (task 1)

### 1.1 Method (`scripts/transitions/headroom_joins.py`)

The stored official read `round20/phase-a/a10-predicted-gains-r10-shard0.json` (sha `659b4f00…`) holds, per D20
sentence, the composition's **true-length** plan: core and gap frames that tile the real clip exactly (fitted plans
have no lead or trail). On each real sentence:
- `joined_plan`: every gap's frames replaced by the composition's own join, `compositional.bridge` (linear on each
  channel's manifold from the last frame before the gap to the first after it), through `compositional.render` over
  the real clip cut at the plan; every frame outside the gaps is the real frame, untouched (tested);
- `joined_plan_mj`: the same gaps with `minimum-jerk` joins (the round-15 knob);
- `joined_aligned`: each gap moved by up to 6 frames to where a straight line fits the real wrists and hands best,
  windows kept apart (tested). 75% of gaps move; the line's mean error halves (0.059 → 0.031 shoulder units);
- the learned arms (`--model`): the same two placements with `transition_model.render_learned`.

v1 (`back-translator-kp2d-uwb-ft-v1`, step 9000) reads every form: per-token likelihood of the own reference and of
the stored deranged reference, beam-4 hypotheses. **Anchors:** real and blank likelihoods reproduce the stored read to
1.8e-4 and 6e-5 (stored values are rounded to 1e-5; the batch of 8 against the stored 32 accounts for the rest), and
real's hypotheses are identical on all 62 clips checked. v1 is loaded memory-mapped (`tcommon.load_v1_lean`): the
whole checkpoint, optimiser included, peaks near 9 GB when read into memory.

D20: 500 sentences; 480 read (6 have no fitted plan tiling the clip, 14 have no interior join). Joins take **38.6%**
of the frames, as in the composition (38.4%).

### 1.2 Results (paired over the same 480 sentences; likelihood margin = ll − ll(blank); 95% sentence bootstrap;
BLEU: corpus BLEU and `compare_pilot_lexicon.paired_bleu_difference`, 2,000 resamples, seed 0)

| Form | Margin over blank (nats) | Real − form (nats) | BLEU | Real − form (BLEU) |
|---|---|---|---|---|
| real | 0.298 [0.262, 0.333] | | 4.529 | |
| joined_plan (linear) | 0.256 [0.225, 0.287] | **+0.042 [+0.031, +0.055]** | 3.984 | **+0.55 [+0.06, +1.03]** |
| joined_plan_mj | 0.252 [0.219, 0.285] | +0.046 [+0.035, +0.058] | 3.910 | +0.62 [+0.17, +1.09] |
| joined_aligned (linear) | 0.259 [0.225, 0.293] | +0.039 [+0.029, +0.050] | 3.984 | +0.55 [+0.08, +1.07] |
| joined_plan_learned | 0.254 [0.221, 0.287] | +0.045 [+0.033, +0.056] | 3.978 | +0.55 [+0.10, +1.00] |
| joined_aligned_learned | 0.240 [0.206, 0.272] | +0.059 [+0.047, +0.071] | 3.995 | +0.54 [+0.07, +1.02] |

Learned or minimum-jerk minus linear, same placement: plan mj −0.004 [−0.012, +0.004], BLEU −0.08 [−0.50, +0.34];
plan learned −0.002 [−0.010, +0.006], BLEU −0.01 [−0.49, +0.45]; aligned learned **−0.020 [−0.027, −0.013]**, BLEU
+0.01 [−0.41, +0.43].

### 1.3 The upper bound, and why it is an overestimate

**A perfect transition model, given real cores, could gain at most about 0.04 nats (95% interval 0.03–0.055) and
about 0.55 BLEU (0.06–1.05) on D20 through v1** — 14% of real signing's margin over blank. That is the ceiling: it
assumes the model reproduces the real frames exactly. Three things make it an overestimate for the composition:
1. **The gaps also delete sign content.** At the plan's places the gaps fall wherever the composition's timing puts
   them, not between real signs, so part of what is lost is the real signs' own motion. Moving each gap to where a
   line fits best barely changes the loss (0.039 against 0.042), so most of the loss is not where the gap sits.
2. **Nothing that reads only the boundaries recovers it.** Minimum-jerk joins recover nothing, and neither does a
   model trained on 12,489 real windows (section 4): what the gaps take is not predictable from the two sides.
3. **The composition's gaps are added, not substituted.** Its cores are whole generated words with 0.1 s margins; the
   join frames don't replace any sign. What a perfect model could add there is bounded by (1) and (2), not by the
   0.04.

The realistic recoverable share, on this evidence, is **indistinguishable from 0**: the best interval is −0.010 to
+0.006 nats.

## 2. What SignSparK (arXiv 2603.10446) actually did

Checked against the paper (html v4):
- **The task is keyframe-to-pose, not joins between words.** Sparse keyframes (sign onset, midpoint, offset, from the
  FAST segmenter) are kept and every other frame is generated, sign interiors included. The interpolated share is not
  reported but is most of every sign.
- **The +0.21:** How2Sign back-translation BLEU-4 (SL-Transformer) ground truth 3.37, SLERP interpolation 2.78,
  SignSparK 2.99. No BLEU-1–3; DTW joint errors body 4.18 → 2.11 and hand 0.98 → 0.86.
- **Model:** conditional flow matching with a UNet, text from Multilingual-CLIP; losses CFM, a one-step
  reconstruction MSE and velocity matching (2:1:1); **no jerk loss**. Trained on Phoenix14T, CSL-Daily, How2Sign and
  10% of BOBSL. Compute not reported.
- **Transitions are not scored apart** from within-sign motion. A user study preferred its stitching over
  interpolation 73% of the time.

So the 0.21 measures recovering whole-sign motion from three keyframes, which a model can learn because the
keyframes pin each sign. Between-sign gaps have no keyframes inside; section 1 is the matching measurement for us.

## 3. Design (task 2)

**Code:** `signtranslator/generation/transition_model.py`.

- **Inputs:** the last 8 frames of word A's core and the first 8 of word B's core, **as rendered** (time-scaled to
  their planned frames, so the model sees the speed shown), and the gap length n ≤ 24 frames (longer gaps keep the
  linear bridge; 24 covers the composition's gaps).
- **State space:** the canonical state format. The model writes the 38 rotations the arms and hands live in, as 6D
  columns: Pelvis, Chest, both upper arms, forearms and hands (body channel), and the 15 finger joints of each hand
  (228 numbers per frame), re-orthonormalised by the composition's own Gram–Schmidt. Every other channel (face, head,
  gaze, blink, root, contact) keeps the composition's linear bridge, so nothing outside arms and hands changes. The
  existing RVQ tokenizer is **not** used: it codes 4-frame steps, and gaps of 2–10 frames need frame resolution; the
  output is exactly the state frames `compositional.render` concatenates.
- **Network:** a pre-norm transformer encoder over [8 A tokens | 24 gap tokens | 8 B tokens], each token its features
  and validity, a role embedding, its frame offset from the gap start and the gap length; padding past n masked. The
  output is a **correction** to a baseline path, the linear join or the minimum-jerk quintic of
  `composition_space.minimum_jerk_bridge`. The last layer starts at zero, so an untrained model *is* that join
  (tested against `compositional.bridge` and `minimum_jerk_bridge`). Prototype 0.87 M parameters (width 128, 4
  layers).
- **Losses** (`transition_loss`), all masked by validity and by n: L1 on the 6D features; L1 on the arm chain's
  forward-kinematics positions (a torch port of `canonical_skeleton.skeleton_positions`, equal to it to 1e-6, tested);
  L1 on velocity and acceleration over the gap and its two boundary steps; and two terms tied to the real signer's own
  statistics on each window: squared log ratio of mean wrist speed (generated over real) and a hinge on mean wrist
  jerk above the real window's. Prototype weights rot 1, pos 10, vel 5, acc 1, speed 0.5, jerk 0.2.
- **Integration:** `render_learned(parts, plan, model)` is `compositional.render` with each bridged gap replaced by
  `learned_bridge` between the rendered cores. Untrained, it equals `render` (tested).
- **Training data** (`scripts/transitions/build_windows.py`):
  - **How2Sign train** (`how2sign-two-view-text-v1`, the states D20's real clips come from), never c00, split by
    YouTube video into train and held-out by a hash (10% held out). How2Sign has no sign alignment, so windows are
    placed at random: n uniform in 2–24 with 8 context frames, arm chain valid on both boundary frames and on 80% of
    the gap.
  - **ASLLRP train** (`asllrp-dai2-plan-v2`, Cory, Rachel, RIT P02 and P03): the **true** between-sign gaps, from the
    Sign Bank utterances' annotated sign spans (the alignment the composition's timing model is fitted on), 2–24
    frames at 24 fps.
  - Every clip is low-passed at 6 Hz first (`composition_v2.lowpass_state`): generated cores are smooth, and raw
    targets' tracker jitter dominated the velocity and acceleration losses in a first run (`proto_v1`, raw targets,
    learned speed only).
- **The GPU version** (not run): the same code, width 256, 6 layers, 8 heads (about 5 M parameters), on all of How2Sign
  train outside c00 (16,520 clips, about 50,000 windows) plus all ASLLRP train transitions (7,853), sampled 1:1, batch
  512, 60,000 steps. Section 6 gives hours and cost.

## 4. Prototype and held-out motion (task 3)

**Training** (`scripts/transitions/train_transition.py`, CPU, one thread, 6 min, peak 1.73 GB): `proto_mix_mj`
(sha `83fa109d…`), minimum-jerk baseline, lr 1e-3, batch 64, 6,000 steps, on 4,636 How2Sign windows (1,500 clips)
and 7,853 ASLLRP train transitions (1,651 utterances). The last step is kept (no selection on held-out data). It was
chosen for the instrument reads **before** any of them ran. Held-out loss fell from 2.712 to 2.523 (position 0.0390 →
0.0332 m). A How2Sign-only model (`proto_h2s_mj`) is reported in the JSON for comparison.

**Held-out metrics** (`scripts/transitions/eval_motion.py`): every method fills the same gap between the same real
context frames; reference = the real gap. Positions in nominal shoulder units (FK / 0.36 m), front view. 95% intervals
by bootstrap over clips.

**ASLLRP val (signer Jonathan, unseen), true between-sign transitions, 2,591 gaps in 408 utterances, median 4 frames,
6 Hz:**

| Metric | Crossfade (linear) | Minimum-jerk | Learned | Learned − crossfade |
|---|---|---|---|---|
| Wrist position error | 0.0640 | 0.0392 | **0.0377** | −0.0263 [−0.0274, −0.0251] |
| Elbow + wrist error | 0.0422 | 0.0269 | **0.0261** | −0.0161 [−0.0168, −0.0154] |
| Finger angle error (°) | 26.1 | 27.2 | **16.8** | −9.4 [−10.7, −8.1] |
| Wrist speed / real (pooled) | 0.81 | 1.03 | **0.97** | +0.160 [+0.154, +0.167] |
| Mean abs. log speed ratio | 0.278 | 0.117 | **0.105** | −0.172 [−0.181, −0.163] |
| Speed-profile correlation | 0.15 | 0.70 | **0.73** | +0.58 [+0.55, +0.61] |
| Jerk / real | 0.82 | 1.00 | 0.86 | +0.035 [+0.023, +0.046] |
| Boundary velocity jump / real | 1.80 | 0.45 | 0.77 | −1.02 [−1.05, −1.00] |

Against minimum-jerk: wrist −0.0015 [−0.0020, −0.0010], fingers −10.4° [−11.7, −9.1], profile +0.031 [+0.021,
+0.042], speed ratio −0.055 (0.97 against 1.03, both near 1).

**How2Sign held-out videos, random windows, 719 gaps in 268 clips, median 10 frames, 6 Hz:** wrist error 0.0603
against crossfade 0.0637 (−0.0033 [−0.0055, −0.0012]) and minimum-jerk 0.0672; speed ratio 0.81 (crossfade 0.57,
minimum-jerk 0.89); profile r 0.33 (0.06, 0.32); jerk ratio 0.52 (0.42, 0.47); fingers 15.4° (crossfade 14.4°:
worse by 1.0° [0.8, 1.3]). Random windows include sign interiors, which no boundary model can predict.

**Raw (unfiltered) targets**, reported: on ASLLRP val the ordering holds (wrist 0.0483 against 0.0663 and 0.0510);
on How2Sign held-out the learned and minimum-jerk joins are worse than crossfade on position (0.0776 and 0.0891
against 0.0670), because jittery raw context frames give noisy boundary velocities.

**So the prototype beats crossfade on real transitions on every motion metric but jerk, and edges out minimum-jerk on
all but speed ratio.** Motion realism is not what v1 rewards, though (section 5).

## 5. The decisive local read: the composition with learned joins (D20, v1)

`scripts/transitions/compose_learned.py` rebuilds the official form (W14b, best of 16 by v3d, gains on, r10, margin
0.1, `core_crossfade@predicted`; stage-2 model `42389ca4…`, duration model (−0.083, 0.3691, 18,289)) with W5's
rebuild path and renders each sentence twice from the same parts and plan: linear joins and learned joins.
**The linear rebuild equals the stored a10 read on all 494 sentences** (wrist speed and frames exactly; v1 likelihood
to 1.5e-4 and identical hypotheses on 494 of 494). `read_composed.py` reads both with v1; `analyse_composed.py`
summarises (blank = the stored `blank@predicted`, the same length for both forms). A minimum-jerk arm was read the same
way as a diagnostic.

| Form (494 sentences, same cores, same lengths) | Margin over blank@predicted | − linear (nats) | BLEU | − linear (BLEU) | Wrist raw pooled (×real 0.878) | Span, of 6 |
|---|---|---|---|---|---|---|
| Linear (official) | 0.067 [0.036, 0.100] | | 1.993 | | 1.753 (2.00×) | 1* |
| Learned (`proto_mix_mj`) | 0.010 [−0.020, 0.043] | **−0.057 [−0.068, −0.047]** | 1.824 | −0.17 [−0.54, +0.18] | **2.016** (2.30×) | 0 |
| Minimum-jerk | 0.008 [−0.023, 0.041] | **−0.059 [−0.070, −0.049]** | 1.719 | −0.27 [−0.63, +0.07] | 2.115 (2.41×) | 0 |

\* 3 Hz right reads 1.2890 against the span's top 1.28867: outside by 0.0003, inside at W5's rounding (2 of 6).

Own minus deranged reference (the content check): linear 0.583, learned 0.557, minimum-jerk 0.556.

**Reading.**
- The learned correction is worth +0.002 nats over its minimum-jerk baseline; the harm is the baseline's, and the
  prototype doesn't undo it.
- **Mechanism:** the cores are squeezed 1.44× (W5), so their boundary velocities are high. A join that continues them,
  as real signing does and as the model learned from real signing, runs fast and overshoots (the sentence's wrist
  speed rises 15% with learned joins and 21% with minimum-jerk, at the same length and the same cores), and v1 reads
  that as less like the reference. Linear joins break the velocity and act as short
  pauses.
- **This is the same direction as the round-15 junction knobs** (−0.17 to +0.01 BLEU, unresolved) and lever 3's mixed
  slopes, now resolved on likelihood with paired same-core forms.

## 6. GPU estimate (if a later local read re-opens it)

From the measured CPU rate (0.87 M parameters, batch 64: 60 ms per step) and the stored read rates:
- **Window extraction:** CPU, 16,520 How2Sign train clips plus 1,651 ASLLRP utterances at about 4 clips/s from R2
  (measured locally: 1,500 clips in about 6 min including download), about 1.5 h on one 8-vCPU CPU pod, about $0.5.
- **Training:** about 5 M parameters, batch 512, 60,000 steps on one L40S: about 1–2 GPU-hours with the FK losses,
  **well under the 6-hour target**. About $2 at $1.09/h.
- **Read:** one new arm (learned joins) on each of W5's 24 stored draw caches (W5 stores the official arm), about
  30 min per arm read (a10: 1,740 s) plus each pod's 32-clip reproduction check: about **13 L40S-hours**, about
  **$14**; 4 pods (4 × $1.09 = $4.36/h, under the $5/h cap) for about 3.5 h of wall time.
- **Total:** about 15 GPU-hours and about **$17**.

## 7. Go / no-go

**NO-GO for the GPU training and read now.** The evidence rule asks for local research and simulation showing a
higher chance than the previous round; the local read here shows a resolved loss on the decision instrument (−0.057
nats, upper bound −0.047, far below the W5 rule's non-inferiority margin of −0.015) and a wrist moving away from the
span. Scaling the same objective to all of How2Sign would make the joins *more* like real continuous signing, which
is what hurts.

**What would re-open it, all local and free first:**
1. **After W5:** if W5 adopts an un-squeezed form (margin 0 or a squeeze cap), rerun `compose_learned.py` and
   `read_composed.py` on that form. With slower cores the velocity continuation may stop overshooting.
2. **A speed-conditioned join:** feed the model the cores at native speed (divide boundary velocities by each core's
   squeeze) or add a target-speed input set from the real-signer span; read it locally the same way.
3. **Only if** one of those reads non-inferior (lower bound above −0.015 nats) on this single draw, with the wrist no
   further from the span than the linear join, does the declared draft (`reports/transitions_rule_draft.md`) go to
   review and a pod.

**What the motion result is still good for:** the prototype makes joins that look more like real transitions (speed
profile, fingers), which matters for people, not v1. If the rater pilot says "understood but unnatural", the learned
join is a ready candidate for a rater arm, and its v1 cost (−0.057) is a known price.

## 8. Files and provenance

**Code (this commit):** `signtranslator/generation/transition_model.py`; `scripts/transitions/` (`headroom_joins.py`,
`build_windows.py`, `train_transition.py`, `eval_motion.py`, `compose_learned.py`, `read_composed.py`,
`analyse_headroom.py`, `analyse_composed.py`, `tcommon.py`); `tests/test_transition_model.py` (16 tests).

**Outputs**, local in the scratchpad `trans/out`, `trans/models`, `trans/data` (window JSONs; the npz windows are
derived ASLLRP data and stay local), and copied write-once to
`acquisition/2026-10-17-v1/youtube-asl-v1/round20/transitions/` (listing in `INDEX.json` there, with sha256 of each
file).

| Artefact | sha256 prefix |
|---|---|
| `proto_mix_mj.pt` (the read model) | 83fa109d03ef |
| `proto_h2s_mj.pt` | 4c7ffa4dc41a |
| `proto_v1.pt` (raw targets, linear baseline; superseded) | d2c83903842 |
| windows: How2Sign train / held-out (6 Hz) | 87652a47ccda / a0a8ad365085 |
| windows: ASLLRP train / val (6 Hz) | ac93ceff6355 / bf863f49dba6 |
| headroom code as run | ac53ff028bc7 (`headroom_joins.py`, linear arms; the learned arms ran on this commit's version) |
