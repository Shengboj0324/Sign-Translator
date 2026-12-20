# W2(a): how much video-path finger motion do two cameras agree on? (2026-12-20, 09:20 UTC)

Report only. This is a measurement: nothing trains, no rule is declared, no target moves, and W2(b) and W2(c) were not run. It ran on the Mac only: no pod, nothing written to R2, nothing committed. Processes ran under `nice` with one BLAS thread, at most 6 at a time. No How2Sign test-partition file was read, no c00 file and nothing of C20. The repo was at `c8a14db` (main had moved past `67d2c4c` by the W5 commit; none of the code used here changed).

**Scratch:** `/private/tmp/claude-501/s/211360666117/scratchpad/w2a/`. Scripts are in `scripts/`, per-frame landmarks in `data/raw/{front,side}/` (370 MB, kept), per-frame features in `feat/` (184 MB, kept), and statistics in `data/`. The videos were deleted after use.

**Numbers in this report come from:**
- `data/summary.json` (sha256 `1a259b9af9ee…`), the main read.
- `data/summary_noswapmask.json` (`3373f2c7b24a…`) and `data/summary_tvlag.json` (`0423a7705cf7…`), the sensitivity reads.
- `data/offsets.json` (`a172a85917d0…`) and `data/offsets_vs_two_view.json` (`0fba73ed21bb…`), the time alignment.
- The 3D-LEX reference is `reports/hand_motion_compare.json` (sha `f0e50d18…`), section `motion.capture.dominant`.

## Answer in short

- **Finger angle levels.** About 29% of the within-clip variation in finger bend agrees between the two cameras. That is 0.288 [0.268, 0.309] of the front camera's variance after subtracting the mismatched-clip null; raw r is 0.265.
- **Finger velocity.** Very little of the front camera's finger velocity is confirmed by the side camera:

  | Filter | Shared share of front velocity power |
  |---|---|
  | Raw | 1.5% [1.1, 1.9] |
  | 6 Hz | 3.4% [2.9, 3.9] |
  | 3 Hz | 6.5% [5.6, 7.3] |

- **By frequency.** The two views agree on about a third of the motion below 1 Hz. Agreement falls to about 12% at 3 Hz, and from 5 Hz upward it can't be told apart from zero.
- **Against 3D-LEX.** If only shared motion is kept, the dominant hand's finger speed drops from **10.6× 3D-LEX** to **1.9× [1.7, 2.1]** at 6 Hz. That is 0.70 rad/s against 3D-LEX's 0.366.
- **The catch.** The non-shared part is broadband. No low-pass cutoff leaves motion that is mostly shared: even at 1 Hz, two-thirds of what remains is non-shared. A low-pass can't separate wobble from articulation. It can only trade the two against each other.

## 1. Method

### Same estimator on both views

The extractor is the project's front-view pipeline:
- `scripts/extract_video_states.py`, calling `signtranslator/data_engineering/video_landmarks.extract_clip` and `canonical_from_landmarks`;
- MediaPipe 1.1.1 tasks, the same as the stored states' `inference_method`;
- the pinned models `pose_landmarker_heavy` `64437af8…`, `hand_landmarker` `fbc2a300…`, `face_landmarker` `64184e22…`, from `~/.sign-translator-ops/models`;
- ROI crops, `hand_scale` 0.9, the default options.

**The front run reproduces the stored front states exactly.** For all 500 D20 clips:
- the clip bytes equal the `source_sha256` of the stored state in `derived/how2sign-video-estimate-v1/states/`;
- the locally re-extracted state equals the stored one on both hand channels: max |Δ| 0, valid masks identical (`data/log/0*.jsonl`);
- it is also exact when solved from the saved landmark files (`features.py --verify`).

So the front data here *is* the pipeline's front data.

**One setting had to change for the side view.** The hand crop is 0.9 × the shoulder width in pixels, and the side camera sees the shoulders end-on. The median side shoulder width is 9–59 px, against about 200 px in front (`data/sapiens_boxes.json`, 20 clips). The front rule then gives crops of roughly 20–50 px, and MediaPipe found a hand on only 0.2% of the probe clip's side frames.
- The side view's hands are about the front's pixel size: Sapiens hand boxes 63–125 px against 70–141 px on the same clips.
- So the side view gets the front's own crop side for the same frame: 0.9 × the front's shoulder width, per frame.
- That is the only change. `scripts/xclip.py` is a copy of `extract_clip` that differs in exactly two lines, checked with `diff`.
- With it, the probe clip's side hands were found on 99% and 97% of frames.

### Fetching

The D20 list is the R2 `round20/d20.json` copy from W1, 500 How2Sign train-partition clips: c01 177, c03 265, c05 58. Members were read by ranged GETs from `how2sign-public/train_rgb_{front,side}_clips.zip`, using the `StoreRangeFile` of `extract_video_states.py`. Every member was checked against the SHA-256 in the acquisition manifest. Running both views took 5,599 s in total over 5 processes.

### Time alignment: equal timestamps are NOT synchrony

Every front/side pair has the same frame count and identical presentation timestamps: 500 of 500 (`times_equal`). Even so, the first read at lag 0 showed almost no wrist agreement. Alignment was then estimated from the wrists only, never the fingers (`scripts/offsets.py`):
- The signal is the image-vertical wrist position (pose 15 and 16), low-passed at 6 Hz, as a velocity. Both cameras are level, so vertical image motion is shared.
- Cross-correlation runs over ±48 frames and is pooled over both wrists and over all D20 clips of the same source video (the YouTube id).
- The peak is refined to a sub-frame value with a parabola.
- A video's offset is accepted if its peak r ≥ 0.5, the peak isn't at the edge of the lag range, and it beats every lag more than 3 frames away by ≥ 0.1.

What the alignment found:
- **The offset is per source video and ranges from −17 to +26 frames** (median 3; only 17 of the 417 analysed clips are at 0).
- At the accepted offset, wrist-velocity r has a median of 0.73 per video, against 0.09 at lag 0.
- Where a clip's own peak is reliable (r ≥ 0.5), clips of one video agree: 300 match their video's lag exactly and 75 are within ±1.
- **An independent check:** the two-view pipeline's own epipolar lag (`triangulate_how2sign_sessions.py` shard reports, `data/tv_lags.json`, same convention) equals the wrist lag on 330 of the 418 accepted clips and is within ±1 frame on all 418.

Coverage after alignment:
- Accepted: 418 clips from 155 of 187 videos. The 12 clips under 24 frames or missing pose in a frame are excluded, along with the clips of 32 videos without a clear peak.
- Analysed: 417 (one is too short).
- The sub-frame remainder (median |δ| 0.23 frame) is removed by phase in the spectra. Time-domain reads use the integer shift. Corrected and integer-only spectra differ by less than 0.01 per bin, so the remainder doesn't matter.

**Without alignment** (lag 0): bend-level r is 0.166 instead of 0.265, and the shared velocity share is about 0 (0.0008 raw). Anyone pairing How2Sign's two clip zips frame for frame must apply this lag. The two-view path already does.

### Quantities

These come from the pipeline's canonical states, using `hand_motion_compare.py`'s own functions at 24 fps (`at_rate`), so the speed numbers are the ones the plan quotes:
- **Flexion:** the bend of each of the 15 finger joints (`bends`). For each finger, joint 1 is the MCP, 2 the PIP and 3 the DIP; Thumb1 to Thumb3 are the thumb.
- **Spread:** the adjacent-finger angles index–middle, middle–ring and ring–pinky (`frame_features`' azimuth).
- **Signed bend rate.**
- **Per-joint geodesic angular velocity:** the rotation vector of `R_t^T R_{t+1}` (`log_steps`), and its magnitude, which is the speed.
- **Filters:** raw, and 6 and 3 Hz (`lowpassed`, a 4th-order zero-phase Butterworth over valid runs).

All of these are local rotations of a joint relative to its parent bone, so they don't depend on the view.

**Frames:**
- A frame counts if the whole hand is valid in both views.
- Frames where the aligned side pose has its left and right wrists vertically reversed against the front (by more than 5% of the image height) are dropped: 160 of 62,920 frames, since hands are assigned to pose wrists.
- A clip-hand needs ≥ 24 such frames.

### Agreement

**Statistics:**
- Within-clip centred statistics, pooled over clip-hands and joints.
- **Shared share** = (front–side covariance − null covariance) / front variance. This assumes the side measures real motion with gain 1; the gains look comparable, since the RMS values are similar, as the table below shows.
- For velocity: the shared power is Σ w_f·w_s per frame, null-subtracted, divided by the front's Σ|w_f|².
- **Spectra:** Welch over runs of ≥ 48 frames (2 s windows, 0.5 Hz bins, Hann, linear detrend); shared fraction = (Re C_fs − null) / P_ff.

**Nulls:**
- **Mismatched:** front of clip i against side of clip j, its neighbour by length (cyclic), cut to the shorter.
- **Time-shifted:** side at the aligned lag ±24 and ±48 frames.

**Intervals:** 95% percentile bootstrap over clips, 2,000 draws, seed 0, one fixed set of draws for every measure. The between-clip-means read uses 500 draws. 3D-LEX's own interval (about ±6%) isn't propagated into the ratios.

**Hands:**
- **Near and far:** in every clip the pipeline's "Left" hand is nearer the side camera, judged by the side pose's shoulder depth. So near = Left and far = Right.
- **Dominant:** the hand with more front arm travel (`dominant_of`). That is Left in 287 clips, Right in 129, and unknown in 1.

## 2. Results (417 clips, both hands, frames both views see)

### Finger angle levels, the 15 bends

| Filter | r | r at lag 0 | Mismatched null r | Shifted null r | Shared share of front variance | Shared share of side variance |
|---|---|---|---|---|---|---|
| Raw | 0.265 [0.251, 0.278] | 0.166 | 0.001 | −0.009 | 0.288 [0.268, 0.309] | 0.241 [0.226, 0.257] |
| 6 Hz | 0.288 [0.274, 0.302] | 0.181 | 0.002 | −0.010 | 0.312 | |
| 3 Hz | 0.307 [0.292, 0.322] | 0.201 | 0.000 | −0.011 | 0.336 | |

- **The shifted null gives the same share:** 0.299 raw. So what's shared is timed motion within the clip, not a slow trend.
- **Size of the disagreement (raw):** front within-clip RMS 0.337 rad and side 0.368 rad. The RMS of the difference is 0.428 rad, against 0.504 rad for mismatched clips. The mean offset, front minus side, is 0.002 [−0.006, 0.009] rad.
- **Per clip-hand,** the median r is 0.240 (IQR 0.124 to 0.354), against 0.001 mismatched.
- **Clip means** (each clip-hand's average handshape): r 0.343 [0.298, 0.390] against a mismatched 0.023.

**Per joint (raw r; shared share of front):**
- The MCP and PIP of the four fingers agree best: Index1 0.32, Middle1 0.33, Middle2 0.37, Ring1 0.38, Pinky1 0.36 and Pinky2 0.34, with shares of 0.22 to 0.37.
- The DIPs are lower (0.10 to 0.29).
- **The thumb barely agrees:** Thumb1 0.05, Thumb2 0.13 and Thumb3 0.07, with shares of 0.04 to 0.11.

**Spread barely agrees:**
- Spread levels: r 0.063 [0.052, 0.074], shared share 0.041 [0.032, 0.050].
- Spread spectral velocity share: −0.008 [−0.022, 0.006].
- Front spread varies a lot: RMS 0.73 rad, and 0.92 rad for ring–pinky.
- Spread clip means: r 0.173 [0.110, 0.252], against a mismatched 0.022.

### Finger velocity, the 15 joints

| Filter | Rotation-vector shared power, front | Same, side | Shared power at lag 0 | Signed bend-rate r (null) | Speed-magnitude r (null) | Front RMS speed | Side RMS speed |
|---|---|---|---|---|---|---|---|
| Raw | **0.015 [0.011, 0.019]** | 0.009 | 0.001 | 0.031 (0.001) | 0.107 (0.003) | 9.24 rad/s | 12.07 rad/s |
| 6 Hz | **0.034 [0.029, 0.039]** | 0.021 | 0.006 | 0.064 (0.005) | 0.114 (0.007) | 5.66 | 7.31 |
| 3 Hz | **0.065 [0.056, 0.073]** | 0.038 | 0.014 | 0.100 (0.006) | 0.118 (0.007) | 3.35 | 4.35 |

- **By joint at 6 Hz,** the shared power runs from 0.011 (Thumb1) to 0.051 (Index1). Front RMS speed is 3.6–7.1 rad/s on every joint.
- **In RMS terms at 6 Hz:** the shared part is 1.05 rad/s of the front's 5.66; the non-shared part is 5.57 rad/s.
- **Compared with the plan's earlier two-estimator figure.** That figure (r 0.20/0.16 at 6 Hz) was taken at the best lag, with a null of 0.10–0.13. Here, at the fixed aligned lag, the 6 Hz bend-rate r is 0.064 against a null of 0.005, and 0.079 for the PIPs.

### By hand group, 6 Hz (levels r, raw; velocity shared power)

| Group | Bend-level r | Level shared share | Velocity shared power | Spectral velocity share (raw bends) |
|---|---|---|---|---|
| All | 0.265 | 0.288 | 0.034 [0.029, 0.039] | 0.037 [0.022, 0.051] |
| Dominant | 0.238 | 0.253 | 0.033 [0.025, 0.040] | 0.017 [0.000, 0.035] |
| Side-near (Left) | 0.215 | 0.239 | 0.030 [0.024, 0.038] | 0.009 [−0.008, 0.027] |
| Side-far (Right) | 0.312 | 0.333 | 0.038 [0.029, 0.046] | 0.083 [0.055, 0.111] |
| c01 / c03 / c05 | 0.249 / 0.289 / 0.207 | 0.273 / 0.306 / 0.246 | 0.038 / 0.030 / 0.041 | |

The hand nearer the side camera agrees *less* than the far one. A near hand in profile is seen edge-on, and that view seems to be harder for MediaPipe. The near hand is also usually the dominant one, the more active hand.

### By frequency: shared fraction of the front's bend power (all hands)

| Hz | 0 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 | 4.5 | 5–12 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Shared | 0.37 | 0.34 | 0.31 | 0.23 | 0.17 | 0.13 | 0.12 | 0.08 | 0.07 | 0.04 | −0.01 to 0.03; every interval holds 0 |
| 95% interval | 0.30–0.43 | 0.29–0.39 | 0.27–0.36 | 0.18–0.29 | 0.12–0.22 | 0.08–0.18 | 0.08–0.16 | 0.05–0.11 | 0.03–0.10 | 0.01–0.07 | |

- **Side-far:** 0.48 at 0 Hz, 0.43 at 1 Hz, 0.28 at 2 Hz, 0.24 at 3 Hz, 0.12 at 4 Hz.
- **Side-near:** 0.30, 0.22, 0.08, 0.04, 0.03 at the same frequencies.

### Sensitivity (`summary_noswapmask.json`, `summary_tvlag.json`)

| Run | Clips | Bend-level r | Velocity shared power, raw / 6 / 3 Hz | Shared-only speed / 3D-LEX at 6 Hz |
|---|---|---|---|---|
| Main | 417 | 0.265 | 0.015 / 0.034 / 0.065 | 1.91 |
| No swap mask | 417 | 0.264 | 0.015 / 0.034 / 0.065 | 1.92 |
| Two-view pipeline's epipolar lags instead of the wrist lags | 487 | 0.266 | 0.015 / 0.034 / 0.064 | 1.90 |

## 3. Relating this to the 10× excess (dominant hand, mean geodesic speed as `hand_row` computes it)

| Filter | Front D20 speed | Front / 3D-LEX | Shared power | Shared-only speed | Shared-only / 3D-LEX | 3D-LEX |
|---|---|---|---|---|---|---|
| Raw | 6.30 [6.04, 6.58] | 17.5× | 0.016 [0.011, 0.022] | 0.80 [0.64, 0.94] | **2.2× [1.8, 2.6]** | 0.361 |
| 6 Hz | 3.88 [3.73, 4.05] | **10.6×** [10.2, 11.1] | 0.033 [0.025, 0.040] | 0.70 [0.62, 0.78] | **1.9× [1.7, 2.1]** | 0.366 |
| 3 Hz | 2.33 [2.24, 2.42] | 6.6× | 0.066 [0.056, 0.078] | 0.60 [0.55, 0.65] | **1.7× [1.6, 1.9]** | 0.351 |

- The side view's own mean speeds are 8.08, 4.88 and 2.88 rad/s. D20's front speed at 6 Hz (3.88) matches the plan's c02 monocular sentences (3.65).
- **Shared-only speed** = front mean × √(shared power). This assumes the shared part has the same mean-to-RMS ratio as the whole.

Reading:
- About 97% of the front's finger velocity power at 6 Hz is not confirmed by an independent single camera.
- Keeping only confirmed motion takes the excess over 3D-LEX from about 10× to about 2×.
- The remaining 2× is within what sentence signing against isolated citation signs, or 3D-LEX's solved 24 fps skeleton, could explain. **This read doesn't settle that.**

**Why this is a bound in both directions:**
- **Upper bound on real articulation:** errors that both views make together count as "shared". The same estimator sees the same hand at the same instant, so motion blur, a finger hidden in both views, or a prior that snaps to common handshapes would all count.
- **Lower bound in another sense:** motion the side camera can't see, such as fingers behind the palm in profile, counts as noise. So would a side gain below 1. The side's RMS is not smaller than the front's, so a large under-gain isn't indicated.
- **The better-seen far hand still has only 8% [5.5, 11] spectral velocity share.** So no hand on these views gets near a majority.

## 4. What it implies for W2(b): which cutoffs are worth declaring

How each cutoff splits the front's bend-velocity power (spectra, all hands; fractions of the total):

| Cutoff | Power removed | Shared power removed | Shared kept | Non-shared kept | Shared share of what's kept |
|---|---|---|---|---|---|
| 8 Hz | 0.516 | 0.010 [−0.001, 0.021] | 0.027 | 0.458 | 6% |
| 6 Hz | 0.695 | 0.009 [−0.003, 0.022] | 0.027 | 0.277 | 9% |
| 4 Hz | 0.833 | 0.012 [−0.002, 0.025] | 0.025 | 0.141 | 15% |
| 3 Hz | 0.890 | 0.016 [0.002, 0.028] | 0.021 [0.017, 0.026] | 0.089 | 19% |
| 2 Hz | 0.938 | 0.022 [0.008, 0.035] | 0.015 | 0.047 | 24% |
| 1.5 Hz | 0.959 | 0.025 | 0.012 | 0.030 | 28% |
| 1 Hz | 0.978 | 0.030 | 0.007 | 0.015 | 32% |

Implications, for the W2(b) rule to weigh (not decisions):
- **Above about 5 Hz nothing measurable is shared.** Cutting there costs no confirmed motion. Cutting at 6 Hz, which is what the plan's speeds already use, is free, and anything above it is pure wobble on this evidence.
- **3 Hz is the first cutoff that removes confirmed motion** (interval above 0). It still keeps about 57% of the shared velocity power while removing 89% of all velocity power.
- **2 Hz** keeps about 41% of the shared power. **1 Hz** keeps about 19%.
- Below 2 Hz most of the confirmed motion is gone, and what remains is still two-thirds non-shared.
- **Candidate cutoffs:** 4, 3 and 2 Hz, with 6 Hz as the reference. 1 Hz is useful only as a "handshape held, motion removed" bracket, close to the existing "fingers frozen" rung.

**Approximate speeds after each cutoff.** These come from the spectral power kept, scaled from the raw mean, so they read about 10% low against the measured 6 and 3 Hz values. On the D20 front dominant hand:

| Cutoff | Approximate speed | × 3D-LEX |
|---|---|---|
| 4 Hz | about 2.6 rad/s | about 7× |
| 2 Hz | about 1.6 rad/s | about 4× |
| 1 Hz | about 0.9 rad/s | about 2.5× |

So **no cutoff reaches 3D-LEX speed while keeping most of the shared motion.** The plan's "finger speed against 3D-LEX" is a weak target for (b). Margin kept on v1, the parent and the mirror is the read that matters.

**Why a filter isn't enough.** The non-shared part sits at every frequency: even below 1 Hz, about 63–70% of bend power is non-shared, and the views agree on only about 29% of within-clip handshape variation and r 0.34 on clip means. That error is handshape error rather than jitter, and no temporal filter removes it. It is better left to W3 (SignAvatars or another hand path) and W4 (glove benchmark) than to (b).

**For (c):** composition fingers copy video-path statistics. A cutoff found safe on real D20 in (b) would remove mostly non-shared motion from composition too, but this read can't say what the instruments use. All three instruments lose most of their margin when fingers are frozen, so it is possible they read the non-shared part.

**A separate finding.** How2Sign's front and side clips are offset by −17 to +26 frames per source video, despite identical timestamps. The two-view path already corrects this by epipolar synchronisation (it agrees with the wrist estimate within ±1 frame on all 418 accepted clips). Any new two-view use, W3's included, must apply the lag too.

## Files

All paths are under `/private/tmp/claude-501/s/211360666117/scratchpad/w2a/`.

**Scripts**, in order:
- `scripts/common.py`
- `scripts/xclip.py`
- `scripts/extract_pair.py`, run by `run_extract.sh` (5 shards)
- `scripts/features.py`
- `scripts/offsets.py`
- `scripts/tv_lags.py`
- `scripts/analyze.py`, with `--no-swap-mask` and `--lag-source two_view`
- `scripts/summarise.py`
- `scripts/peek.py`, which prints the summary

**Probes and early checks:**
- `scripts/probe.py` and `scripts/probe2.py`: the side-crop failure and fix.
- `scripts/sapiens_boxes.py`.
- `scripts/sanity.py`: the first unaligned wrist check, which exposed the lag.

**Data:**
- Per-clip extraction log, with the reproduction and byte checks: `data/log/*.jsonl`.
- Per-clip speed rows, with dominant hand and arm travel: `data/feat_rows/*.jsonl`.
- Per-clip sufficient statistics: `data/stats*.npz`, `data/stats_meta*.json`.

## Corrections after independent review (2026-12-20)
A reviewer who didn't write this report re-derived the numbers, with the two-view pipeline's lags, a random-pairing null and no swap mask.
- **Confirmed velocity share:** 1.42% [0.9, 1.9] raw, 3.12% [2.4, 3.8] at 6 Hz, 6.22% at 3 Hz. These agree with the report.
- **Front extraction:** byte-identical to the stored pipeline, with no left/right swaps.
- **Side crop:** no scale bias was found.

What changes:
- **The share is confirmed motion, not true articulation.** The side camera's RMS is higher than the front's, which fits more noise plus a gain below 1. The 1.5–6.5% is what both cameras confirm, not an estimate of real finger motion.
- **The confirmed-only finger speed is roughly 1.5–2.5× 3D-LEX, depending on the model.** It was given as 1.9× [1.7, 2.1], an interval that covers neither the gain assumption nor the mean-to-RMS assumption. The reviewer's own estimate is about 1.76× [1.5, 2.0]. The dominant hand is also the one nearest the side camera in 287 of 416 clips.
- **Above 5 Hz, agreement is "not detected", not "pure wobble".** The spectra cover finger bends only, over stretches of at least 2 s.
- **The low-frequency disagreement can't be pinned on the front camera.** The edge-on side view may be the worse estimate. The pointer to W3 and W4 stands, but not the claim that "no filter removes it".
- **The far hand is found on 76% of side frames against 92% in front.** The near-versus-far contrast therefore mixes in visibility.
