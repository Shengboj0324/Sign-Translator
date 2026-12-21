# Learned transitions: declared-rule DRAFT for the GPU training and its read on D20

**Status: DRAFT. Not declared, no time stamp, nothing launched.** It may be declared only after (i) a local
re-opening read passes (section 0), (ii) independent reviews of this rule and the code, and (iii) the stamp, written
with the clock read at that moment. Style and statistics follow `reports/w5_variant_rule.md`.

Evaluation of one new composition arm; the only training is the transition model itself.

## 0. Gate before this draft can be declared (local, free)

The local read of 2026-12-21 (`reports/transitions_learned_inbetweening.md` §5) **failed** it: learned joins on the
official form, one stored draw, −0.057 nats [−0.068, −0.047], wrist 1.753 → 2.016. This draft is declared only if a
later local read, on the form that is official at that time (W5's adopted form if any), with the candidate
transition model trained on CPU or MPS as in the report, shows on D20 through v1 at predicted timing:
- likelihood margin, learned − linear, 95% lower bound above **−0.015 nats** (the W5 margin);
- BLEU paired lower bound above **−0.50**;
- wrist raw pooled no further from the real-signer span than the linear join's.
That read is a gate, not evidence for adoption: the decision is the 24-draw read below, on fresh draws.

## 1. The model to train (GPU, one L40S)

- **Code:** `signtranslator/generation/transition_model.py` at the declaring commit; `scripts/transitions/
  build_windows.py`, `train_transition.py` (a pod job file to be written and reviewed).
- **Data, all fixed here:**
  - How2Sign train (`how2sign-two-view-text-v1` of `round10-mixed-v1`, sha `ccfd10b8…`), partition `train` only,
    signer component never c00, never val, test or heldout_official; YouTube videos split 90/10 by
    `build_windows.heldout` (the held-out 10% never trains). Random windows, n uniform 2–24, context 8, arm chain
    valid at both boundaries and on 80% of the gap, 6 Hz low-pass first. Up to 8 windows per clip, seed 0.
  - ASLLRP train (`asllrp-dai2-plan-v2`, Cory, Rachel, RIT P02 and P03): every annotated between-sign gap of 2–24
    frames at 24 fps, 6 Hz low-pass first. ASLLRP val (Jonathan) is held out; ASLLRP test (Ben) is never read.
  - Sampled 1:1 between the two sources.
  - Never C20, the reserve, the 260 rater-draw sentences, D20 (all How2Sign val), How2Sign test or c00.
- **Model:** width 256, 6 layers, 8 heads, dropout 0.1, context 8, max gap 24, baseline as the gate read chose
  (minimum-jerk or linear), the module's loss terms with the gate read's weights.
- **Training:** AdamW, lr 1e-3, warmup 500, cosine, batch 512, 60,000 steps, seed 0, gradient clip 1. The last step
  is the model; no checkpoint selection. Smoke first: 200 steps on 1% of the windows.
- **Motion check before the read (pass needed, else the read doesn't run):** on ASLLRP val (6 Hz), wrist position
  error learned − crossfade with its clip-bootstrap upper bound below 0, and learned − minimum-jerk upper bound below
  +0.002 shoulder units.

## 2. Arms and draws

| Arm | What it is |
|---|---|
| official | the form official when declared (W5's adopted form, else margin 0.1), with linear joins, as stored by W5 for draws 9–32 |
| L | the same parts and plans, every bridged gap of ≤ 24 frames replaced by the model (`render_learned`); other channels linear |

- **Same words, cores, plans and lengths** in both arms (the read checks frames and cores equal per clip), so
  `blank@predicted` is shared and BLEU needs no length matching.
- **Draws:** W5's fresh best-of-16 caches 9–32 (24 draws, official recipe). None was used to train or choose the
  transition model. Draws 1–8 and the a10 cache are not used, except a10 as the reproduction check.
- **Reproduction check per pod and attempt:** the official arm on the a10 cache (32 clips, whole batches of 32) must
  equal the stored a10 shard exactly in motion, plans, real/blank/blank@predicted hypotheses and likelihoods, as W5.
  L's linear twin must equal W5's stored official arm for its draw in motion and plans.

## 3. Instruments

v1 (`back-translator-kp2d-uwb-ft-v1`, step 9000) decides on likelihood and BLEU; recogniser v2 is the spotting guard.
Parent and mirror are not read.

## 4. Rule

Per draw, L − official; then the mean over the 24 draws. Two-way percentile bootstrap (draws × sentences), 10,000
resamples, seed 0, as `w5_variant_verdict.py`. One comparison, so one-sided **0.025** (no Bonferroni).

**(a) Wrist, floor.** The six readings of the real-signer span (`wrist_by_signer.clip_row`; span pinned at
`reports/wrist_by_signer.json` sha `78909b93…`): L must have **at least as many** of the six inside the span as
official, and its raw pooled mean must be **no further above the span's top** (1.54568) than official's. A floor, not
evidence.

**(b) Likelihood margin, primary.** Per sentence ll(form) − ll(blank@predicted).
- **Non-inferiority:** lower bound above **−0.015 nats** (W5's margin).
- **Superiority (reported as such only if met):** lower bound above **0**.

**(c) BLEU.** Paired corpus-BLEU difference, same resamples and level: lower bound above **−0.50**.

**(d) Guard.** Recogniser v2 paired own-word recall: 95% lower bound above **−0.02**.

**Adoption.** L becomes the official composition form only if (a), (b) superiority, (c) and (d) all pass: a new form
needs a reason to replace the reviewed one, and non-inferiority alone adds compute and a model to every render for
nothing measured. **If (a), (b) non-inferiority, (c) and (d) pass but not (b) superiority**, L is *eligible* as a
rater arm (naturalness), report only, by a later decision of the owner and the board.

**Refused, nothing written:** a missing draw or arm; clip sets not identical; a failed or missing reproduction check;
L's plans or frames not equal to the official arm's; the model's hash not the trained one's; any training window from
a refused source (the job checks every window's clip against the source rule before training).

**Void, written, nothing adopted, ALERT, non-zero exit:** any setting not as sections 1–2 say; the motion check of §1
not passing; real, blank or blank@predicted reads not identical across reports.

**Incomplete:** fewer than 24 draws is incomplete, not a smaller test. Every key write-once under
`acquisition/2026-10-17-v1/youtube-asl-v1/round20/transitions/`.

## 5. Power

Same-length, same-core motion-only pairs on D20 (W5 §4) give a one-draw likelihood SE near 0.006 and BLEU SE near
0.18. The local learned − linear pair had a per-sentence SD of 0.12 nats (SE 0.0055 on 494 sentences), in line. With
24 draws and the A5 draw-variance proxy (W5 table), non-inferiority at 0.015 / 0.50 has about 0.87 joint power for a
truly equal arm. Superiority needs a true gain near +0.015 nats for 80% power; the local evidence so far points the
other way (−0.057), which is why §0 gates the whole read.

## 6. Compute and cost (estimates from measured rates; nothing measured for these jobs)

| Step | Where | Hours | Cost |
|---|---|---|---|
| Windows (16,520 + 1,651 clips) | 1 CPU pod, 8 vCPU | ~1.5 h | ~$0.5 |
| Training, 60k steps, ~5 M params | 1 × L40S | ~1–2 GPU-h | ~$2 |
| Read: L on 24 draws (~30 min each) + reproduction checks | 4 × L40S ($4.36/h) | ~13 GPU-h, ~3.5 h wall | ~$14 |
| Verdict | CPU or Mac | minutes | — |
| **Total** | | **~15 GPU-h** | **~$17** |

## 7. Scope

Report only for raters; no M1, release-bar or C20 claim. C20, the reserve, How2Sign test and c00 are not read.
