# W2(b): a finger filter chosen from the two-view confirmation spectrum (2026-12-20)

Report only. Nothing trains, no rule is declared, and the filter is off by default everywhere. Work ran on the Mac only (CPU, `nice`, one BLAS thread, at most 2 processes of this work at a time, each under 4 GB). R2 was read only, except the write-once render upload listed at the end. No pod ran.

**Data used and not used.** D20 only: How2Sign train-partition signers c01, c03 and c05. Generated output was read on the **234 D20 sentences outside the rater draw** (240 non-rater sentences, 6 of them with no word); the 260 rater-draw sentences of `rater-read-1` were not read. Real two-view data is W2(a)'s 417 aligned D20 clips. c00, How2Sign test, C20 and the reserve were not read.

**Scripts:** `scripts/w2b/` (scratch paths as W2(a) and W5). **Outputs:** scratch `/private/tmp/claude-501/s/211360666117/scratchpad/w2b/data/`: `cutoff.json` (sha256 `963d0002…`), `evalreal.json` (`dec08d10…`), `evalgen.json` (`47d5a37f…`), `capture.json` (`d7ff8a41…`), `v1summary.json` (`c9f127a9…`), `v1dose.json` (`ce843325…`). The input spectra are W2(a)'s `stats.npz` (`1efbbbbc…`).

## Answer in short

- **The filter: zero-phase first-order Butterworth on the 15 finger joints at 1.9 Hz** (`composition_v2.finger_filter_state`, `FINGER_FILTER_W2B = (1.9, 1)`). Wrist, arms, face and clock are untouched.
  - Its gain is fitted to the two-view confirmation curve: the share of front-camera finger motion that the side camera confirms, rescaled to 1 at 0 Hz.
  - Confirmation falls to half its 0 Hz level at **1.89 Hz [1.46, 2.64]**. The best fit is order 1 at 1.9 Hz [1.55, 2.45], chosen by 90% of bootstrap draws.
  - At order 1 the interior of a run never overshoots, so the filter can't invent a handshape there. A run's end frames can overshoot slightly (see section 1).
- **A second, conservative filter: fourth order at 5 Hz** (`FINGER_FILTER_EDGE`). This is the confirmation edge: the last bin whose confirmation lower bound is above 0 is 4.5 Hz, and from 5 Hz upward agreement can't be told from zero.
- **On real single-camera D20**, with the side camera as an independent witness:

  | Measure | Raw | 1.9 Hz (W) | 5 Hz (E) |
  |---|---|---|---|
  | Unconfirmed finger velocity power kept | 1 | **0.068** [0.065, 0.071] | 0.275 [0.270, 0.281] |
  | Confirmed finger velocity power kept | 1 | 0.46 [0.36, 0.61] | 0.80 [0.65, 1.03] |
  | Two-view velocity agreement (both views filtered) | 1.5% [1.1, 1.9] | **6.6%** [5.5, 7.6] | 4.1% [3.5, 4.7] |
  | Two-view bend-level r (above null) | 0.264 | 0.321 | 0.293 |
  | Confirmed handshape-level covariance kept | 1 | 0.976 [0.961, 0.991] | 1.025 [1.018, 1.032] |

- **On generated output** (the official form, 234 sentences), dominant hand:

  | Measure | Raw | W | E |
  |---|---|---|---|
  | Finger speed (rad/s) | 4.11 [3.94, 4.29] | 1.53 [1.47, 1.59] | 2.74 [2.64, 2.84] |
  | Paired ratio to raw | 1 | **0.372** [0.362, 0.381] | 0.667 [0.655, 0.678] |
  | Ratio to 3D-LEX | **11.4×** [10.9, 11.9] | 4.2× [4.1, 4.4] | 7.6× [7.3, 7.9] |
  | Lag-1 velocity autocorrelation (below 0.1 means frame-to-frame jitter) | 0.06 | 0.80 | 0.65 |

  Within word cores, the RMS bend deviation from the core's handshape falls from 0.188 to 0.124 rad (W) or 0.166 rad (E).

- **Instrument v1, local CPU read** of 234 sentences on the stored draw. Values reproduce the stored GPU reads within 1.5e-4 per clip. Paired against raw:

  | Arm | Likelihood over blank | Clip-specific likelihood (own minus deranged) |
  |---|---|---|
  | Generated, W | +0.0070 [−0.0044, +0.0180] | −0.0125 [−0.0273, +0.0015] |
  | Generated, E | +0.0016 [−0.0045, +0.0076] | −0.0019 [−0.0097, +0.0048] |
  | Real single-camera, W | +0.0113 [−0.0016, +0.0255] | **−0.0258 [−0.0440, −0.0078]** |
  | Real single-camera, E | +0.0071 [+0.0007, +0.0136] | −0.0030 [−0.0129, +0.0063] |

- **Recommendation: go for a GPU read of both filters under the rule** (`reports/w2b_finger_rule.md`, not yet declared; on W5's 24 stored draws, about 9–11 L40S-hours, about $10–12).
  - **E is expected to pass.** It is v1-neutral on both margins and removes 72% of unconfirmed finger velocity power.
  - **W is expected to fail the clip-specific guard.** It removes 93% of unconfirmed power and looks much calmer, but costs v1 clip-specific likelihood on real signing. It also removes 19% of 3D-LEX's own motion-capture finger speed, so part of what it removes is real fast articulation.
  - **No-go** for turning either filter on by default before that read, and no-go for filtering training targets now.

## 1. Choosing the cutoff from the two-view spectrum (`cutoff.py`)

**Input.** W2(a)'s per-clip Welch sums of the 15 finger bends: 417 clips, both hands, aligned lag, mismatched-clip null, 0.5 Hz bins.

**Method.**
- **Confirmed fraction:** c(f) = (Re C_fs − null) / P_ff, the share of the front camera's power at f that the side camera confirms.
- **The filter that estimates confirmed motion best** (least squares) has amplitude gain c(f). Rescaled to 1 at 0 Hz, g(f) = c(f)/c(0) keeps a held handshape exactly.
- **Matching a Butterworth to it:** a Butterworth run forward and backward has amplitude gain |H|², with no phase. |H(f; fc, n)|² is fitted to g over all 25 bins, on a grid of fc in 0.05 Hz steps for orders 1–4.
- **Bootstrap:** W2(a)'s 2,000 clip resamples, seed 0.

| Hz | 0 | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 | 3.5 | 4 | 4.5 | 5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| c(f) | 0.368 | 0.344 | 0.314 | 0.234 | 0.170 | 0.129 | 0.122 | 0.079 | 0.068 | 0.038 | 0.016 |
| lower bound | 0.302 | 0.292 | 0.265 | 0.181 | 0.118 | 0.079 | 0.081 | 0.045 | 0.030 | 0.008 | −0.023 |
| g(f) = c/c(0) | 1 | 0.94 | 0.85 | 0.64 | 0.46 | 0.35 | 0.33 | 0.22 | 0.18 | 0.10 | 0.04 |
| Chosen filter's gain | 1 | 0.94 | 0.79 | 0.62 | 0.47 | 0.36 | 0.27 | 0.21 | 0.16 | 0.13 | 0.10 |

**Results.**
- **Half-point:** g first falls to 0.5 at **1.89 Hz [1.46, 2.64]**, or 1.98 Hz when normalised at the 0.5 Hz bin.
- **Fit by order:**

  | Order | fc | SSE | fc interval |
  |---|---|---|---|
  | 1 | **1.90 Hz** | **0.047** | [1.55, 2.45] |
  | 2 | 2.10 | 0.138 | |
  | 3 | 2.05 | 0.270 | |
  | 4 | 2.05 | 0.360 | |

  Order 1 is best in 90.3% of bootstrap draws and order 2 in 9.6%. Weighting the fit by velocity power gives the same answer.
- **Edge:** the last bin with lower bound above 0 is 4.5 Hz, and the first at or below 0 is 5 Hz.

**Why order 1 rather than the plan's 4th-order cutoffs.**
- Order 1 is what the curve's shape asks for: confirmation decays slowly, not as a cliff.
- **The interior never overshoots:** away from a run's ends, a forward-backward first-order filter is a convolution with a positive, symmetric kernel. Each interior output is a weighted average of nearby frames, so it never leaves the range of the run's handshapes.
  - **Run ends can overshoot slightly.** The ends are filtered with odd padding (`sosfiltfilt`'s default, kept because this evidence was computed with it). Measured on random runs, only a run's first and last frame overshoot (in runs of 5 frames or fewer, also the second and second-to-last). The overshoot reaches about 5% of the run's range, up to about 10% in runs of 3–5 frames, and about 0.005 rad on a 120-frame jittery state.
  - A test pins the interior property.
- **A 4th-order filter rings,** so it can briefly push a finger past the handshape it is changing to; the test shows this.
- **The plan's 4th-order 2 Hz filter** (`b2` below) is close to W on every two-view measure. It is slightly better on level agreement and slightly worse on v1 over blank.

**On the spectral split**, the share of front velocity power kept: W keeps 22% [16, 36] of confirmed and 2.8% of unconfirmed power; E keeps 73% [53, 113] of confirmed. The time-domain reads in section 2 are the primary ones.

## 2. Real single-camera D20 with the side camera as witness (`evalreal.py`)

**Setup.**
- Same clips, lags, swap mask, mismatched-clip null and bootstrap as W2(a): 417 clips, 2,000 draws, seed 0.
- Raw bends reproduce W2(a)'s stored features exactly (checked on the first 5 clips).
- **Each filter runs on each camera's own estimate.**
  - "Kept" uses the unfiltered side camera as witness.
  - "Agreement" filters both views.
- Speeds are `hand_motion_compare`'s mean geodesic finger speed of the dominant hand, 416 clips.
- **3D-LEX through the same filter** (`capture.py`, 564 clips): raw reproduces the stored 0.3609 exactly (0.36089). The 3D-LEX speeds under each filter are listed below the table.

| Filter | Confirmed kept | Unconfirmed kept | Agreement, velocity | Level r | Level kept | Speed (rad/s) | ÷ 3D-LEX raw | ÷ 3D-LEX, same filter |
|---|---|---|---|---|---|---|---|---|
| raw | 1 | 1 | 0.015 [0.011, 0.019] | 0.264 [0.248, 0.279] | 1 | 6.31 [6.05, 6.59] | 17.5× | 17.5× |
| **W, 1.9 Hz order 1** | 0.46 [0.36, 0.61] | **0.068** [0.065, 0.071] | **0.066** [0.055, 0.076] | **0.321** [0.303, 0.340] | 0.976 [0.961, 0.991] | 1.67 [1.60, 1.74] | 4.6× | 5.7× |
| **E, 5 Hz order 4** | 0.80 [0.65, 1.03] | 0.275 [0.270, 0.281] | 0.041 [0.035, 0.047] | 0.293 [0.276, 0.310] | 1.025 [1.018, 1.032] | 3.39 [3.26, 3.53] | 9.4× | 9.3× |
| 6 Hz order 4 (reference) | 0.87 [0.72, 1.09] | 0.369 | 0.034 | 0.287 | 1.020 | 3.89 | 10.8× | 10.6× |
| 3 Hz order 4 | 0.60 [0.47, 0.80] | 0.124 | 0.064 | 0.307 | 1.026 | 2.33 | 6.5× | 6.7× |
| 2 Hz order 4 | 0.43 [0.33, 0.58] | 0.069 | 0.079 | 0.312 | 1.005 | 1.74 | 4.8× | 5.2× |
| One-Euro, causal (1.9 Hz, β 0.8) | 0.83 | 0.465 | 0.022 | 0.294 | 1.008 | 3.76 | 10.4× | 11.8× |

**3D-LEX's own finger speed under each filter:** raw 0.361, W 0.293 (−19%), E 0.363, 6 Hz 0.366, 3 Hz 0.350, 2 Hz 0.337, One-Euro 0.319.

**Reading.**
- **Every zero-phase filter raises two-view agreement**, on velocity and on levels. W multiplies the confirmed share of what remains by 4.5. E multiplies it by 2.8 and keeps confirmed motion within its interval of all of it.
- **Handshapes are kept.** Confirmed level covariance stays at 98–103%, so the slow handshape signal both cameras see survives. The values above 1 come from noise removed from the front estimate.
- **No filter reaches 3D-LEX speed**, as W2(a) predicted. W leaves real single-camera fingers at 4.6× 3D-LEX, and the confirmed-only estimate was about 1.5–2.5×.
- **W also slows 3D-LEX by 19%.** Some of what W removes is real fast articulation, which motion capture has at 24 fps.
- **One-Euro is worse than a zero-phase low-pass** at the same base cutoff. It keeps 47% of unconfirmed power, and its lag lowers agreement. Rejected.

## 3. Generated output (`gen_rebuild.py`, `evalgen.py`)

**Rebuild.** The official form (W14b best of 16, gains on, r10, sign-fitted cores margin 0.1, `core_crossfade@predicted`) was rebuilt for the 240 non-rater D20 sentences with W5's code path. All 234 with words match the stored a10 shard's per-clip wrist speed exactly (maximum |Δ| 0.0). Generated hands are marked valid on 100% of frames.

**Does the generator carry the camera's noise? Yes, nearly the same spectrum.**

| Share of finger-bend velocity power | Generated | Real D20 front |
|---|---|---|
| Above 2 Hz | 90% | 94% |
| At or above 5 Hz | 73% | 80% |

- Generated dominant finger speed is 0.66× [0.61, 0.71] the real speed of the same sentences.
- Its lag-1 velocity autocorrelation is 0.06, against −0.19 for real. Both are jitter-dominated.

**Per filter.** Paired bootstrap over 234 sentences, 2,000 draws, seed 0. Cores are those of at least 6 planned frames.

| Filter | Dominant speed | ÷ raw | ÷ 3D-LEX raw | Lag-1 autocorr | Core speed | Core RMS bend deviation (rad) | Core median shift (rad) | ÷ real, same filter |
|---|---|---|---|---|---|---|---|---|
| raw | 4.11 [3.94, 4.29] | 1 | 11.4× [10.9, 11.9] | 0.06 [0.04, 0.09] | 5.62 | 0.188 [0.183, 0.194] | 0 | 0.66 |
| **W** | 1.53 [1.47, 1.59] | **0.372** [0.362, 0.381] | 4.2× [4.1, 4.4] | 0.80 [0.79, 0.82] | 1.53 | 0.124 [0.119, 0.129] | 0.058 [0.054, 0.061] | 0.91 |
| **E** | 2.74 [2.64, 2.84] | **0.667** [0.655, 0.678] | 7.6× [7.3, 7.9] | 0.65 [0.63, 0.66] | 3.12 | 0.166 [0.161, 0.172] | 0.030 [0.028, 0.032] | 0.82 |
| 6 Hz | 3.03 | 0.737 | 8.4× | 0.56 | 3.58 | 0.172 | 0.026 | 0.79 |
| 3 Hz order 4 | 2.08 | 0.507 | 5.8× | 0.80 | 2.13 | 0.150 | 0.040 | 0.89 |
| 2 Hz order 4 | 1.67 | 0.407 | 4.6× | 0.86 | 1.62 | 0.136 | 0.050 | 0.95 |
| One-Euro | 2.70 | 0.656 | 7.5× | 0.36 | 3.28 | 0.162 | 0.036 | 0.73 |
| Hold snap (bracket) | 2.96 | 0.721 | 8.2× | 0.13 | 3.67 | 0.157 | 0.029 | |

**Reading.**
- **The core median shift is small.** It measures how far a filter moves a word's typical handshape, and it is 3.3° for W and 1.7° for E. For scale, the two cameras disagree on handshape by an RMS of 24.5° (0.428 rad).
- **The shift comes from short cores.** A filter mixes the joins' handshapes into a short core. Under W the shift falls with core length: 0.073 rad for cores of 6–8 frames, 0.061 for 9–11, 0.057 for 12–15, 0.049 for 16–23 and 0.031 for 24 or more.
- **Hold snapping was rejected as a bracket.** It holds each core's middle half at the core's median handshape. It removes every within-word handshape change, which is linguistically wrong for signs with an internal handshape change, and it still leaves jitter at the edges (autocorrelation 0.13).

## 4. Instrument v1 on CPU (`v1_slim.py`, `v1local.py`, `v1summary.py`, `v1dose_summary.py`)

**Setup.**
- **Checkpoint:** `back-translator-kp2d-uwb-ft-v1` step 9000. The download's sha256 is `2e3ded3f…`, equal to the W3 read's pin. The EMA weights were kept in a slim scratch copy, loaded with mmap, then the full file was deleted.
- **Metric:** `score_back_translation.reference_log_likelihood`, the selection metric, with each sentence's own reference and a deranged one (the list rotated by half).
- **Forms:**
  - generated: the official form at predicted timing, raw, W and E, and its blank;
  - real single-camera: the stored monocular D20 states, conformed exactly as `path_read` builds `real_monocular`, raw, W and E, and the blank at its length.
- **Anchors:** per clip, the local generated raw likelihood equals the stored a10 shard's GPU value within 1.5e-4 (234 of 234). Local real monocular equals the stored W3 read's per-clip NLL within 1.0e-4 (234 of 234).
- **Bootstrap:** 2,000 sentence draws, seed 0.

| Paired difference, filtered minus raw | Over blank (the W5 primary) | Clip-specific (own minus deranged) |
|---|---|---|
| Generated, W | +0.0070 [−0.0044, +0.0180] | −0.0125 [−0.0273, +0.0015] |
| Generated, E | +0.0016 [−0.0045, +0.0076] | −0.0019 [−0.0097, +0.0048] |
| Real single-camera, W | +0.0113 [−0.0016, +0.0255] | **−0.0258 [−0.0440, −0.0078]** |
| Real single-camera, E | **+0.0071 [+0.0007, +0.0136]** | −0.0030 [−0.0129, +0.0063] |

The blank is unchanged by a finger filter, so "over blank" is the paired difference in own likelihood. Levels for context:
- generated raw over blank: +0.071 [0.016, 0.124];
- real monocular raw over blank: +0.039 [−0.010, 0.090];
- clip-specific margins: 0.59 (generated) and 0.60 (real).

**Response over cutoffs** (`v1dose.json`; report only, run after W and E were fixed from the spectrum, not used to choose them):

| Filter | Generated, over blank | Generated, clip-specific | Real, over blank | Real, clip-specific |
|---|---|---|---|---|
| 2 Hz order 4 | +0.004 | −0.006 | +0.005 | −0.028 [−0.045, −0.010] |
| 2.5 Hz order 1 | +0.008 | −0.007 | +0.014 | −0.015 [−0.030, +0.002] |
| 3 Hz order 4 | +0.005 | −0.002 | +0.011 | −0.010 |
| 3.5 Hz order 1 | +0.007 | −0.003 | +0.015 | −0.007 |
| 4 Hz order 4 | +0.002 | −0.003 | +0.010 | −0.006 |
| 6 Hz order 4 | +0.001 | −0.002 | +0.004 | −0.003 |

**Reading, with the caveat stated.**
- **Over blank**, no filter lowers v1 on generated or real data, and E raises it on real single-camera signing (lower bound above 0).
- **Clip-specific margin** falls steadily as the cutoff drops. Below about 2.5 Hz it falls on real signing with an interval below 0.
- **Two readings of that fall can't be separated here.**
  - (i) The low cutoffs remove real articulation v1 uses. 3D-LEX losing 19% of its speed under W supports this in part.
  - (ii) v1, fine-tuned on two-view keypoints from the same kind of noisy estimates, keys on motion the side camera does not confirm.
- **v1 was trained on such data.** A neutral v1 reading of E is therefore weak evidence that E keeps content, and a negative reading of W is not proof that W removes content.
- **Raters decide naturalness.** This instrument can't.

## 5. Renders (before, E, W)

Three non-rater D20 sentences, chosen on generated finger speed (one fast, two at the median) and short length:
- 410, "Wash it off in the morning.", 51 frames;
- 220, "Tip number one, for determining your signature scent.", 69 frames;
- 226, "From the side, squat and hop, squat and hop.", 78 frames.

**How they were rendered.** `render_avatar.py` unchanged (EEVEE, its own render-side filter included), one at a time under `nice`, from commit ef893f8. All nine share one render-settings hash, `cef9b5ee…`. Each sentence has three versions:
- `before`: the official state;
- `edge`: E;
- `after`: W.

The renderer's own light finger filter (Savitzky-Golay 5/2, −3 dB at 5.7 Hz) already removes some jitter.

Finger speed as drawn (rad/s, after the renderer's filter, from each `verification.json`):

| Clip | Version | Left | Right | Left peak | Right peak | Finger range (°) |
|---|---|---|---|---|---|---|
| 410 | before | 4.42 | 2.60 | 10.8 | 5.7 | 63 / 65 |
| 410 | E | 3.72 | 2.32 | 9.3 | 4.6 | 62 / 65 |
| 410 | W | 2.68 | 1.88 | 6.6 | 5.3 | 61 / 57 |
| 220 | before | 1.40 | 2.46 | 2.6 | 5.5 | 45 / 55 |
| 220 | E | 1.24 | 2.18 | 2.0 | 4.3 | 46 / 56 |
| 220 | W | 0.72 | 1.22 | 1.3 | 2.9 | 43 / 52 |
| 226 | before | 1.85 | 1.23 | 6.3 | 2.1 | 52 / 47 |
| 226 | E | 1.64 | 1.15 | 3.9 | 2.0 | 53 / 47 |
| 226 | W | 1.02 | 0.74 | 2.5 | 1.8 | 46 / 42 |

**Reading.** As drawn, W lowers finger speed by 33–51% and E by 7–16%. W also narrows the finger range by up to 12%, so its calmer hands come partly from smaller handshape excursions. E's visual change is small because the renderer already filters fingers lightly.


**R2 keys.** Write-once, all under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/noise/`:
- `INDEX.json`: states, hashes and drawn speeds;
- `{410,220,226}-{before,edge,after}/avatar.mp4` and `verification.json`;
- `states/{clip}-{kind}.npz`.

**Local previews** (before | E | W side by side, 256 px panels): `/private/tmp/claude-501/s/211360666117/scratchpad/w2b/renders/previews/{410,220,226}-before-edge-after.mp4`.

## 6. What this changes

- **Code** (off by default; `tests/test_finger_filter.py`, `tests/test_finger_filter_eval.py`):
  - `composition_v2.finger_filter_state`, `parse_finger_filter`, `FINGER_FILTER_W2B` and `FINGER_FILTER_EDGE`;
  - `round15_compose_eval.py --finger-filter HZ[,ORDER]`, applied to every composed form;
  - `--finger-filter-report HZ[,ORDER]`, repeatable, which adds `<variant>@fingers-<hz>-<order>`: the `@predicted` state with its fingers filtered. It is paired in the same run with `minus_unfiltered` and `minus_blank_at_predicted_length`, with v2 spotting and each clip's dominant finger speed;
  - `round20_compare` treats `finger_filter` as a declared difference.
- **The read:** `reports/w2b_finger_rule.md` (not yet declared), run by `runpod/fleet/w2b_finger_read.sh` and `scripts/w2b_finger_read.py`.
- **Training targets: not now.** A filter on targets would need a retrain under the evidence rule. Locally, W lowers v1's clip-specific margin on real signing, and E's effect on the generated output is available without retraining. The non-shared low-frequency handshape error (W2(a)) is not something a temporal filter removes, and W3 showed better hands don't move v1.
- **The speed target against 3D-LEX can't be met by filtering.** The best filter leaves generated fingers at 4.2× 3D-LEX, so finger speed against 3D-LEX stays a diagnostic, not a gate.
