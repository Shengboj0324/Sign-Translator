# Phase 3 local tests on stored D20 reads: levers 1–3

Written 2026-12-20 (UTC). Report only. Local Mac, `nice`, 1 BLAS thread, at most 4 processes. No pod, no training, no new instrument read, no commit, no R2 write (the rebuild patches `R2Store.put` to raise). Nothing was unpickled: states load through `np.load(allow_pickle=False)`. Data is D20 only: A5's eight stored draws (`round20/comp-a5/`, summary sha `4f3d1f38`). C20, the reserve, How2Sign test and c00 were not touched. The length models were fitted on How2Sign **train** only.

Scripts are in `scripts/phase3/` (untracked). Outputs are in scratch `phase3/out/`, and every JSON's sha256 prefix is listed in §5.

## 0. Verdicts

| Lever | Decision numbers (research report) | Result | Verdict |
|---|---|---|---|
| 1. Length recalibration at predicted timing | Step 1: lower bound of true − predicted likelihood margin > 0. Projection ≥ +0.15 BLEU **and** ≥ +0.01 nats | Step 1 top10 **+0.0021**, two-way [−0.0074, +0.0116], t [−0.0021, +0.0063]; margin0 **−0.0041**, t [−0.0065, −0.0018]. Best deployable likelihood projection +0.0006 nats | **NO-GO** (tempo artefact) |
| 2. Best-of-K by a non-v1 scorer | Held-out likelihood lower bound > 0, ≥ 25% of v1's own-pick gain, BLEU point > 0 | Best scorer, draw consensus: top10 **+0.043** [+0.027, +0.059], **18%** of own pick (+0.236), BLEU +0.08; margin0 +0.022 [+0.007, +0.035], **10%**, BLEU +0.33. v2 spotting and v3d ≈ 0 on top10 | **NO-GO as declared**: no scorer reaches 25%. Consensus is resolved and cheap; replicate on W5's 24 draws before dropping it |
| 3. Join fit predicts likelihood | Slope resolved below 0 (upper bound < 0); projected ≥ +0.005 nats | top10: wrong sign, unresolved (seam position +0.005 per SD [−0.004, +0.013]). margin0: resolved negative on all three seam measures (position −0.009 per SD [−0.017, −0.002]), best-of-8 projection +0.012 [+0.002, +0.022] | **NOT A GO**: the arms disagree, and the primary arm fails. margin0 alone meets the bar. Replicate on W5's draws before the $3.5 all-16-samples cache |

## 1. Lever 1: sentence length at predicted timing

### 1.1 Step 1: same form, true length against predicted timing (8 draws × 499 sentences)

Each clip's margin is read over the blank at its own length: true = ll(`core_crossfade`) − ll(`blank`), predicted = ll(`core_crossfade@predicted`) − ll(`blank@predicted`). The two-way bootstrap resamples sentences × draws (`comp_a5_read.mean_row`/`bleu_row`, 2,000 resamples, seed 0). The t interval is over the 8 draw means. Source: `out/lever1_stored.json`.

| top10 (A5's primary arm) | Mean | Two-way 95% | t 95% | Draws > 0 |
|---|---|---|---|---|
| **Likelihood margin, true − predicted** | **+0.0021** | [−0.0074, +0.0116] | [−0.0021, +0.0063] | 4 of 8 |
| Raw likelihood, true − predicted (no blank) | +0.0320 | [+0.0218, +0.0425] | [+0.0278, +0.0362] | 8 of 8 |
| Blank at true − blank at predicted length | +0.0299 | [+0.0221, +0.0379] | — (identical every draw) | 8 of 8 |
| BLEU, true − predicted | +0.377 | [+0.139, +0.606] | [+0.224, +0.531] | 8 of 8 |
| BLEU over own-length blank, true − predicted | +0.256 | — | — | 8 of 8 |
| v2 spotting recall, true − predicted | −0.0453 | [−0.0550, −0.0361] | [−0.0509, −0.0397] | 0 of 8 |

| margin0 (second arm) | Mean | Two-way 95% | t 95% | Draws > 0 |
|---|---|---|---|---|
| **Likelihood margin, true − predicted** | **−0.0041** | [−0.0127, +0.0049] | [−0.0065, −0.0018] | 0 of 8 |
| Raw likelihood, true − predicted | +0.0258 | [+0.0153, +0.0357] | [+0.0234, +0.0281] | 8 of 8 |
| BLEU, true − predicted | +0.317 | [+0.024, +0.569] | [+0.067, +0.566] | 6 of 8 |
| v2 spotting recall, true − predicted | −0.0410 | [−0.0504, −0.0322] | [−0.0466, −0.0355] | 0 of 8 |

Cross-checks: top10's 8-draw BLEU means reproduce A5's summary (true 2.780, predicted 2.402); predicted wrist 1.813× reproduces A5's 1.813×.

**Reading.** The raw likelihood rise at true length (+0.032) is the length effect on any input: the blank rises by +0.030 over the same change. Against its own-length blank, the composed form gains nothing (top10 +0.002, both bounds below 0) or loses (margin0 −0.004, t-resolved). Recogniser v2 finds fewer of the sentence's words at true length on every draw (−0.045). The BLEU gain (+0.38) therefore carries no content on either reader. It is the tempo/length artefact S0 showed on real signing (faster: +0.615 BLEU, flat likelihood). **By the research report's own step-1 rule, lever 1 stops here.** Steps 2–3 were run for the record.

### 1.2 Step 2: dose-response on the length error

The length error is x = log(predicted frames / true frames) per clip. It depends on the text only and is identical in every draw (checked). Over 499 clips it is pooled 1.198×, per clip 1.342×, median |log ratio| 0.290, and predicted is longer on 78% of clips. The model g(x) = b_over·max(x,0) + b_under·max(−x,0) has no intercept, so g(0) = 0. Per-clip outcomes are 8-draw means; the bootstrap is sentence-clustered (2,000). BLEU uses linearised per-sentence contributions (gradient of corpus BLEU at the predicted form's summed statistics). They sum to 0.157–0.611 per draw, against corpus differences of 0.163–0.674.

| top10 | b_over (pred too long) | b_under (pred too short) | Sextile means, x low → high |
|---|---|---|---|
| Likelihood margin | −0.009 [−0.052, +0.028] | +0.062 [−0.007, +0.122] | +0.003, +0.003, +0.005, −0.001, +0.000, +0.003 |
| BLEU (linearised) | +1.25 [+0.72, +1.75] | −1.33 [−1.72, −0.93] | −0.47, +0.25, +0.27, +0.49, +0.76, +0.77 |

margin0 is the same shape. Likelihood: b_over −0.032 [−0.076, +0.006], b_under +0.058 [−0.009, +0.114], sextiles +0.004 … −0.016. BLEU: b_over +1.23, b_under −1.34.

**Reading.** Likelihood is flat in the length error, so getting the length right buys nothing on v1. BLEU is *linear through zero*, at about +1.3 BLEU per unit of log length, with the same slope on both sides. Where prediction was too short (x < 0), moving to the true length *lengthens* the form and BLEU falls by 0.47. If BLEU rewarded correct length, the curve would be a V. It is a line: "shorter reads higher", whether or not that is closer to the truth.

### 1.3 Step 3: length models on How2Sign train, measured on D20

How2Sign train is 17,945 c02 + 344 c04 records, at 0.366 and 0.288 s per token. D20's val signers run at 0.284 (c01), 0.311 (c03) and 0.335 (c05) s/token. The current model (−0.083 + 0.3691 × tokens, 18,289 records) reproduces every stored predicted frame count. A global scale fitted on train is 0.9997: the bias is a **signer shift**, not a misfit. A train-only model can reduce it only by weighting c04 (balanced or c04-only fits). Source: `out/lever1_length.json`.

| Model (train only) | D20 pooled ratio | Mean per-clip ratio | Median \|log r\| |
|---|---|---|---|
| M0 current (tokens, c02-dominated) | 1.197 | 1.341 | 0.289 |
| M1 tokens, signer-balanced | 1.071 | 1.167 | 0.247 |
| M2 tokens, c04 only | 0.946 | 0.993 | 0.204 |
| M3/M3b log-log tokens (plain / balanced) | 1.244 / 1.107 | 1.357 / 1.203 | 0.310 / 0.255 |
| M4/M4b linear tokens+chars+entries+native s (plain / balanced) | 1.202 / 1.073 | 1.330 / 1.159 | 0.286 / 0.207 |
| M5/M5b log-log 4 features (plain / balanced) | 1.235 / 1.097 | 1.349 / 1.196 | 0.300 / 0.212 |
| M6 log-log 4 features, c04 only | 0.968 | 1.031 | 0.185 |
| REF current ÷ D20's own pooled bias (**uses D20, not deployable**) | 1.000 | 1.120 | 0.216 |

Projected through step 2's g, top10, against the current predicted length. Intervals carry only g's fit uncertainty (sentence bootstrap), not draw variance. Wrist is exact: the @predicted material of every draw was re-rendered at the model's frames with the run's own `render_round20`, raw pooled, mean of 8 draws, against real. The real-signer span is 0.859–1.546. Sources: `out/lever1_project.json`, `out/lever1_wrist_exact.json`.

| Model | Length vs current | Projected likelihood (nats) | Projected BLEU | Wrist × real, top10 / margin0 |
|---|---|---|---|---|
| Current predicted | 1.000 | 0 | 0 | 1.814 / 1.546 |
| M1 tokens, balanced | 0.894 | −0.0034 [−0.0083, +0.0012] | +0.177 [+0.126, +0.227] | 2.065 / 1.760 |
| M4b 4 features, balanced | 0.896 | −0.0027 [−0.0077, +0.0018] | +0.173 [+0.116, +0.229] | 2.088 / 1.779 |
| M5b log-log 4 features, balanced | 0.916 | −0.0019 [−0.0057, +0.0017] | +0.134 [+0.087, +0.179] | ≈2.02 (interpolated) |
| M6 log-log, c04 only | 0.809 | −0.0064 [−0.0155, +0.0021] | +0.326 [+0.233, +0.417] | 2.336 / 1.989 |
| M2 tokens, c04 only | 0.790 | −0.0091 [−0.0198, +0.0020] | +0.392 [+0.291, +0.492] | ≈2.42 (interpolated) |
| M3, M4, M5 (c02-dominated) | 1.004–1.039 | +0.0002 to +0.0006 | −0.018 to 0.000 | 1.79–1.83 |
| REF D20 bias removed (not deployable) | 0.835 | −0.0045 [−0.0109, +0.0015] | +0.230 [+0.164, +0.294] | 2.145 / 1.830 |
| REF true length (not deployable) | 0.835 | +0.0003 [−0.0128, +0.0113] | +0.296 [+0.144, +0.440] | 2.377 / 2.024 |

margin0's projections match to within 0.01 BLEU. Its likelihood projections are slightly more negative: for M1, −0.0054 [−0.0102, −0.0007].

**Reading.**
- No deployable model reaches +0.01 nats. The best likelihood projection is +0.0006, from the c02-dominated models, which barely change length.
- Every model that shortens the sentence projects a BLEU "gain" in proportion to how much it shortens: M2 at 0.79× length projects +0.39. These models also project a likelihood *loss*.
- Each of them pushes the wrist further outside the real-signer span: 1.81× → 2.07–2.34× on top10, and 1.55× → 1.76–1.99× on margin0.
- The BLEU leg of the go rule (≥ +0.15) is met by M1, M4b, M2 and M6, but only through the artefact. The likelihood leg and step 1 fail.

**Lever 1: NO-GO.** Keep length for the release bar and for people: duration and pause models did help Deaf comprehension in the literature. Not for v1.

**Limit.** These models shorten the whole plan uniformly: `fitted_plan` reallocates frames by weight. The research report's "shorten joins and holds first" was not simulated. Step 1 already shows that v1's likelihood does not respond to the length change that *was* made (predicted → true), and that change shortened cores and joins alike.

## 2. Lever 2: sentence-level best-of-8 by a scorer outside v1

**Setup** (`scripts/phase3/lever23.py`, output `out/lever23_top10_margin0.json`).
- **Outcome:** v1's margin over its own-length blank at predicted timing, m[d, i] = ll(@predicted) − ll(blank@predicted), and corpus BLEU of the stored @predicted hypotheses.
- **Scorers.** None uses v1, its parent or the mirror. All except v2 spotting are computed from the rebuilt forms (§4).
  - **Consensus:** frame-aligned distance to the other 7 draws, on v1-view normalised points. Body (shoulders, elbows, wrists, in shoulder units) and hands (40 hand-local points, in palm units) are each divided by their median over all pairs, then averaged. This is a medoid/MBR choice; no DTW is needed, since the draws are frame-aligned.
  - **v2 spotting:** stored own-word recall at @predicted.
  - **v3d:** mean of the chosen samples' stored cache scores over the sentence's words.
  - **Seam position, velocity and hand shape** (defined in §3).
  - **mix3:** a within-sentence linear mix of consensus, v2 and v3d.
- **Split and tuning.** Halves come from a seeded permutation. Each half's direction (or mix weights) is tuned on the other half, so every choice is held out. The primary split uses seed 0; seeds 0–19 are reported as a range.
- **Gains** are measured against the mean draw (the expected value of a random draw), with a sentence bootstrap (2,000, seed 0). Ties use the mean over tied draws. BLEU uses a seeded tied draw.
- **Upper bound:** v1's own pick (argmax m), report only.

| top10, held out (seed 0) | Likelihood gain | 95% | Share of own pick | BLEU gain | 95% | Wrist vs mean draw | 20 splits, likelihood |
|---|---|---|---|---|---|---|---|
| **Consensus (lower = chosen)** | **+0.0427** | [+0.0266, +0.0592] | **18.1%** | +0.084 | [−0.230, +0.377] | 0.970 | +0.0427 (direction the same in every split) |
| v2 spotting | +0.0001 | [−0.0107, +0.0103] | 0.1% | +0.005 | [−0.278, +0.294] | 1.008 | −0.016 to +0.000 |
| v3d | +0.0022 | [−0.0119, +0.0177] | 0.9% | −0.175 | [−0.473, +0.130] | 0.983 | −0.032 to +0.002 |
| Seam position | −0.0115 | [−0.0257, +0.0027] | −4.9% | −0.146 | | 1.003 | −0.022 to +0.003 |
| Seam velocity | +0.0129 | [−0.0025, +0.0276] | 5.4% | −0.117 | | 1.077 | −0.004 to +0.013 |
| Seam hand shape | +0.0118 | [−0.0036, +0.0253] | 5.0% | −0.155 | | 1.036 | −0.008 to +0.012 |
| mix3 | +0.0039 | [−0.0109, +0.0182] | 1.6% | −0.164 | | 0.976 | +0.000 to +0.012 |
| v1's own pick (upper bound, not deployable) | +0.2363 | [+0.2240, +0.2497] | 100% | +0.694 | [+0.359, +1.043] | 1.002 | |

| margin0, held out (seed 0) | Likelihood gain | 95% | Share of own pick | BLEU gain | 95% | 20 splits, likelihood |
|---|---|---|---|---|---|---|
| **Consensus** | **+0.0216** | [+0.0073, +0.0351] | **10.1%** | **+0.332** | [+0.068, +0.615] | +0.0216 |
| mix3 | +0.0251 | [+0.0115, +0.0389] | 11.7% | +0.349 | [+0.060, +0.673] | +0.001 to +0.028 (BLEU +0.01 to +0.38) |
| v3d | +0.0129 | [+0.0000, +0.0255] | 6.0% | +0.334 | [+0.021, +0.672] | −0.008 to +0.013 |
| Seam position | +0.0139 | [+0.0008, +0.0264] | 6.5% | +0.227 | [−0.061, +0.534] | −0.014 to +0.014 |
| Seam velocity / hand | +0.0100 / +0.0087 | both include 0 | 4.7% / 4.1% | −0.010 / +0.027 | | |
| v2 spotting | −0.0021 | [−0.0113, +0.0072] | −1.0% | +0.013 | | |
| v1's own pick (upper bound) | +0.2134 | [+0.2033, +0.2241] | 100% | +0.661 | [+0.315, +1.016] | |

**Within-sentence structure.**
- The within-sentence SD of v1's margin, σ_w, is 0.233 (top10) and 0.168 (margin0). Per sentence it is about 3× the mean margin (0.080), so draws matter a lot to v1.
- Within-sentence correlation with v1's margin is ρ = −0.52 for consensus on top10 and −0.07 on margin0. For every other scorer, |ρ| ≤ 0.09.
- The ρ·σ_w·e_8 rule predicts 0.17 for consensus on top10, against 0.043 realised. The gap is because top10's correlation comes from extremes: the within-sentence *rank* correlation is only −0.10.
- Consensus mostly steers away from whole draws that v1 reads low. Draws 1 and 5 have top10 mean margins of 0.038 and 0.035, against 0.064–0.132 for the rest. They are the most distant draw in 90 and 130 of 499 sentences.
- So part of the gain is choosing against a draw-level bad word (likely a frequent entry). That points at word-level selection as much as sentence-level.
- Length is identical across draws by construction. The chosen draw's wrist is 0.92–1.08× the mean draw's, so wrist does not move outside the W5 floor.

**Verdict: NO-GO as declared.**
- Consensus passes the held-out likelihood lower bound on both arms. Its BLEU point is > 0 on both (+0.08 and +0.33).
- It recovers 18% (top10) and 10% (margin0) of v1's own-pick gain, under the declared 25%.
- Nothing else passes on top10. On margin0, v3d, seam position and mix3 are positive but at ≤ 12%.
- **Recommendation (report only):** consensus is the one scorer worth replicating on W5's 24 × 4 draws when they land, at no extra cost. K = 24 would also show whether the share grows with K. Do not spend GPU on it before then.

## 3. Lever 3: does worse join fit predict lower likelihood?

**Join measures.** Per join between cores k and k+1, on the rebuilt @predicted forms in the v1 view, with a = the last frame of core k and b = the first of core k+1:
- **Seam position:** the wrist chord from a to b, in shoulder units.
- **Seam velocity:** |v_in − v_join| + |v_join − v_out| for the wrists, in shoulder units per second.
- **Seam hand shape:** the mean hand-local point change from a to b, in palm units.

Each is averaged over the sentence's joins. Sentences with one word have no join and are excluded. The model is within-sentence (sentence fixed effects) OLS of m on the measure, with a sentence-clustered bootstrap (2,000, seed 0). Slopes are given per within-sentence SD of the measure. The "best of 8" projection is the slope × (the min-seam draw's measure − the mean draw's).

| Arm | Measure | Sentences | Slope per within-SD (nats) | 95% | Best-of-8 projection | 95% |
|---|---|---|---|---|---|---|
| top10 | Seam position | 486 | +0.0046 | [−0.0038, +0.0125] | −0.0058 | [−0.0159, +0.0049] |
| top10 | Seam velocity | 486 | +0.0058 | [−0.0012, +0.0122] | −0.0071 | [−0.0151, +0.0014] |
| top10 | Seam hand | 486 | −0.0009 | [−0.0097, +0.0085] | +0.0010 | [−0.0096, +0.0109] |
| margin0 | Seam position | 480 | **−0.0091** | [−0.0171, −0.0016] | **+0.0118** | [+0.0020, +0.0221] |
| margin0 | Seam velocity | 480 | **−0.0072** | [−0.0141, −0.0007] | +0.0086 | [+0.0008, +0.0170] |
| margin0 | Seam hand | 480 | **−0.0070** | [−0.0133, −0.0006] | +0.0076 | [+0.0006, +0.0145] |

The realised held-out seam choice (§2) agrees in direction. margin0's seam position gains +0.0139 [+0.0008, +0.0264]; top10's loses −0.0115.

**Verdict: not a go.**
- On margin0, worse joins resolve as lower likelihood on all three measures, and the best-of-8 projection (+0.012) clears +0.005. That arm's word list (a9's, margin 0) is the closer of the two to the official form.
- On top10, A5's primary arm, every slope is unresolved and two point the wrong way.
- The two arms share the same draws' words except top10's seven added entries. So the join effect is fragile to which words are in the sentence. It is about −0.007 to −0.009 nats per SD, small next to σ_w of 0.17–0.23.
- This agrees with SignRR (boundary selection ≈ random) and with the round-15 knobs.
- **Recommendation:** do not spend the $3.5 all-16-samples cache yet. First repeat this regression on W5's 24 draws (free). Go only if the slope resolves below 0 there on the official form.

## 4. Rebuild of A5's compositions (input to levers 2–3)

`rebuild_a5.py` runs `round15_compose_eval.run` with each arm's own run line from `runpod/fleet/comp_a5.sh` (CPU, store read-only), captures every main and @predicted composition, and stops before any reader loads. **All 16 draw × arm rebuilds reproduced the stored reads exactly on every clip with words** (499 for top10, 494 for margin0). The checks were exact float equality of true-length and predicted wrist speed, true-length frames, cores and gaps, and predicted frames. Within a sentence, all 8 draws share one @predicted plan (text only, checked), so the draws are frame-aligned.

## 5. Provenance

Inputs, fetched read-only from R2, with sha256 prefixes:
- `a5-summary.json` 4f3d1f38bfb6
- Draw 1: `draw1-attempt1-top10.json` 536deaf8c9e8 / shard 7f545cd7b290, margin0 814841b895c9 / 2f3146080818
- Draws 2–8: hashes printed by `scripts/phase3/fetch_a5.py`
- Caches `draw{1..8}-cache/attempt1/index.json` and `draw{1..8}-extra/attempt1/index.json`
- `round10-mixed-v1/manifest.json` ccfd10b8…
- `round20/d20.json` d311703b…
- `reports/comp_a3_tokens.json` c1105410…

Outputs, with sha256 prefixes:
- `lever1_stored.json` 5e22f62df7bb
- `lever1_perclip.npz` 3812016709a9
- `lever1_length.json` 40459711eb59
- `lever1_lengths.npz` 1b68b34b66d8
- `lever1_project.json` d29ea0bfe210
- `lever1_wrist_exact.json` 68eb64408525
- `lever23_top10_margin0.json` bdb098be4a8e
- `lever23_features_top10.npz` 1609502eb093
- `lever23_features_margin0.npz` 05832e2569dd
- Rebuilds `rebuild-draw{d}-{arm}.json`:
  - top10, draws 1–8: 269149f5b60a, 31c689935916, 11d32b79c254, 7b59a15dcd0d, 141b54e00123, b21bd16e6975, 4b8d1c3256d8, 45e463e0f101
  - margin0, draws 1–8: b873dc8c4414, 58afd7f8281b, 481e9b93e487, a80bf578a933, 35baf95f92dd, 11d948f68a68, 3865266960a6, 599b0b3aab8c

## 6. Run notes

- **Memory incident.** The first lever 2–3 run, two processes, grew to about 52 GB resident each and pushed swap onto disk. Free disk fell to 13 GB, and the coordinator killed both processes.
  - Cause: per-clip slicing of `NpzFile` arrays. Each `z["points"][a:b]` re-reads the whole array, and the slice keeps it alive.
  - Fix: `lever23.py` now streams 100-clip chunks, reads each draw's arrays once per chunk with copied slices, keeps only per-clip scalars, and aborts above a 4 GB peak RSS.
  - The rerun was one process, peak 0.56 GB.
  - The 16 rebuilds (≤ 4 at once, about 3.3 GB each) finished before the incident.
- **Not done:** DTW (frame-aligned distance was used instead, since the draws share one plan), the path-matched DTW ceiling, the W5 24-draw replication (not yet available), and a "shorten joins and holds first" length variant.
