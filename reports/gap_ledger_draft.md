# Gap ledger (draft): where the generated-to-real gap goes, and what caps it

Draft, 2026-12-22 18:56 UTC. Read-only: stored reports, the plan, memory notes and four stored R2 verdicts (`round20/w5-variants/w5-verdict.json`, `round20/levers23-w5/verdict.json`, `round20/tok-rt-read/verdict.json`, a listing of `round20/w3-read/`). Nothing was trained, launched or committed. `round20/stacked-read/`, `round20/w2b-fingers/`, the reserve, c00 and the test partition were not opened. All BLEU and likelihood figures are instrument v1 unless a row says otherwise. "Plan" means `docs/NEXT_PHASE_PLAN.md`.

## 0. Bottom line

1. **The headline 2.40 is not the deployable number.** C20's 2.400 was read at true length, on one draw. The same arm at predicted timing, as it would ship, averages **2.025 BLEU over 24 fresh D20 draws** (SD 0.175, range 1.735–2.347; W5 verdict, `arms.official.bleu_per_draw`). Its own-length blank is 1.559, so the deployable lead over blank is +0.466 BLEU.
2. **On likelihood, composition already matches real one-camera signing, on both instruments that were fitted to a path.** On v1, A5 top10's margin over a still pose is 0.396 and real one-camera signing's is 0.395. On the mirror (fitted to one-camera data), composition keeps 90% [82, 98] of real one-camera's margin. On BLEU it is 40–94% of one-camera's lead, depending on the form and the timing. **On v1, the one-camera ceiling is close to reached.**
3. **Almost all of v1's remaining headroom is the one-camera vs two-camera gap** (−1.97 BLEU, −0.19 nats, marks-free). **Most of that gap is the ruler's own training.** v1 was fine-tuned on two-camera How2Sign keypoints. Its parent, trained on neither path, reads the two paths equally (99.8%). A copy fine-tuned on one-camera data reverses the gap (+1.08 BLEU for one-camera). At most ~0.4–0.9 BLEU of the 1.97 is left unexplained by fit, and that residual is an inference, not a measurement.
4. **The generator mostly learned one-camera motion.** The single-word training clips that composition draws on are 99.73% one-camera by weight. Two-camera data exists only as How2Sign *sentences* (33.9 h). End-to-end generation trained on those sentences reads at or below blank. No word-level two-camera corpus exists. **Retraining on "better data" is therefore not a two-week option.** The only fast route to two-camera-like output is a learned mapping from one-camera to two-camera motion, which is unmeasured.
5. **Every other measured lever is ≤ 0.3 BLEU or ≤ 0.02 nats, and most are zero or negative on v1.** A jump of more than 0.5 BLEU on v1 in two weeks can only come from the path representation. **That is the lever most open to gaming the ruler, so it needs a ruler that was not fitted to either path, and then people.**

## 1. Waterfall (D20 = 500 How2Sign val sentences, signers c01/c03/c05, v1)

| Step | Form | BLEU [95% CI] | Lik. over blank | Lead over blank, share of real one-camera's | Source |
|---|---|---|---|---|---|
| 0 | Blank at true length / at predicted length | 1.680 [1.344, 2.01] / 1.559 | 0 | — | ledger "Reference numbers"; a10 (ledger 11-01 00:29) |
| 1 | Real word clips stitched (oracle, one-camera ASLLVD/RIT/WLASL), true length | 2.219 [1.847, 2.612] | +0.032 [+0.001, +0.061] | 46% | ledger D20 table (a1 r10) |
| 1b | Same, predicted, 8 draws | 2.163 [1.968, 2.358] | still-margin 0.300 | 52%* | plan:6504 |
| 2 | **Official arm (W14b, gains, best of 16) at predicted, 24 draws** | **2.025** (draw SD 0.175) | +0.056 (own blank) | 40%* | W5 verdict JSON |
| 2b | Official arm at true length, 1 draw | 2.328 | ≈ +0.065 (a0 +0.017 plus paired +0.048) | 55% | ledger (a4 n16, a0) |
| 3 | A5 top10 (no gains, margin 0, added words) at predicted, 8 draws | 2.402 [2.244, 2.561] | still-margin 0.396 | 72%* | plan:6502 |
| 3b | Same at true length | 2.780 | — | 94% | phase3_research.md:33 |
| 4 | **Real one-camera** (MediaPipe + swing IK), marks-free / marked | 2.653 [2.165, 3.077] / **2.849 [2.373, 3.348]** | +0.041 / +0.056; still-margin 0.395 | 100% | plan:6184–6187 |
| 4b | Real one-camera through tokenizer d2 | 2.391 [1.947, 2.838] | +0.024 | 61% | plan:6189 |
| 5 | Real two-camera through d2 | 4.124 [3.485, 4.764] | +0.188 | — | plan:6188 |
| 6 | **Real two-camera** (Sapiens, triangulated), marks-free / marked | 4.621 / **4.493 [3.733, 5.195]** | +0.234 / +0.292; still-margin 0.560 | 241% | plan:6183, 6186 |

\* Predicted-timing rows are scored against blank at predicted length (1.559) and divided by one-camera's lead at true length (1.169). **That is cross-timing, so treat it as indicative.** No real one-camera read at predicted timing exists.

**Step sizes on D20 (marked, true length):** blank → stitched real words +0.54. Real words → official generated +0.11. Official → best form (top10) +0.45. Top10 → real one-camera +0.07. **One-camera → two-camera +1.64** (marks-free +1.97 [1.32, 2.62]). Timing (true → predicted) costs −0.32 to −0.38 for A5's forms (8 draws) and −0.343 [−0.69, +0.004] for the official arm (1 draw). The 0.3–0.4 anchor holds for gains-on forms and A5. **But a10's no-gains arm lost only −0.066 [−0.436, +0.309].**

**The same official arm on three sets, at true length:**

| Set | Blank | Official | Real two-camera | Official share of real − blank | Real one-camera |
|---|---|---|---|---|---|
| D20 (500) | 1.680 | 2.328 (1 draw) | 4.493 | 23.0% | 2.849 |
| The 1,000 | 1.859 | 2.570 [2.236, 2.892] | 4.136 | 31.2% | **never read** |
| C20 (1,000) | 2.053 | 2.400 [2.06, 2.737] | 4.033 | 17.5% | **never read** |

**Matched-set warning.** "2.40 vs 2.85" compares C20 at true length with D20 one-camera. If C20 kept D20's one-camera ratio (41.6% of the two-camera lead), C20's one-camera ceiling would be about 2.88. The official arm would then sit at about 42% of it on C20, against 55% on D20 and roughly 74% on the 1,000. **That is an inference.** D20's real score is carried by c03 (5.56; c01 3.74, c05 2.77), and c05 collapses on one-camera (0.90) (plan:6266–6276).

**Likelihood tells a tighter story than BLEU.** BLEU rewards tempo: real signing at 1.25× speed gains +0.615 BLEU with flat likelihood (plan:5532). On likelihood, composition ≈ real one-camera on v1: 0.396 vs 0.395 still-margin, and +0.056 vs +0.056 over blank for the official arm, not length-matched. On the mirror it reaches 90%.

**English word order** supplies 46.2% [30.1, 62.2] of composition's lead over blank on v1 (51% on the parent, 40% on the mirror; plan:6518). Real ASL does not have this help.

## 2. What each model was trained on

| Model | Training data | Keypoint source | Size | Source |
|---|---|---|---|---|
| Tokenizer d2 (init s8) | round3c-mixed-v1 | YouTube-ASL **one-camera** MediaPipe 151.2 h; How2Sign **two-camera** (`how2sign-two-view-text-v1`, Sapiens triangulated body + hands, MediaPipe face) 33.9 h at weight 2; ASLLVD 3.3 h; ASLLRP plans 1.9 h (one-camera) | 124,421 records, 190.3 h; 82% of hours one-camera | release_licence_audit.md:84 |
| Prior W14b (step 30000, from F12, from L11c) | round14b-mixed-v1 | YouTube 151.2 h, Sem-Lex 9.9 h, RIT 2.7 h, ASLLVD 2.5 h, ASLLRP 1.9 h, WLASL 0.6 h (all one-camera); How2Sign two-camera 33.9 h. **Single-word clips: 0.27% two-camera by one-word weight**; output conformed to the two-camera layout | 157,458 records, 202.7 h; 83% one-camera | licence audit:80; ledger 11-01 13:31; plan:6111 |
| Selector v3d | ASL Citizen 39,253, Sem-Lex 17,562, RIT 3,924, ASLLVD 2,447, WLASL 2,297 clips, plus d2-decoded copies (p 0.5); ASL Citizen glosses | one-camera MediaPipe | ~65k clips | licence audit:86 |
| **Instrument v1** | Pretrain `kp2d-uwb-v2`: 323,978 UWB YouTube-ASL clips (MediaPipe **2D image** points). Fine-tune: How2Sign FK keypoints from the **two-camera** states | 48 arm and hand points; **no face or head** | Fine-tune lists include 234 of D20's and 455 of C20's clips | plan:643–650, 6246, 6262; `runpod/fleet/keypoint_back_translator.sh:31`; nmm_layer.md:175 |
| Parent `kp2d-uwb-v2` | UWB only | MediaPipe 2D | 323,978 | plan:6224 |
| Mirror (`…-ft-mono-v1`) | v1's recipe on How2Sign **one-camera** states (19,182 train clips; refused C20, did not refuse D20) | MediaPipe world + IK | | plan:6285 |
| Recogniser v2 (spotting guard) | ASL Citizen + ASLLVD | one-camera | | licence audit:91 |

**Consequence.** The generator emits a two-camera *layout* filled with mostly one-camera *statistics*. Only v1 is fitted to two-camera statistics.

## 3. Binding constraints, ranked by headroom

| # | Constraint | Headroom on v1, D20 | Evidence |
|---|---|---|---|
| 1 | **Path representation**: output is one-camera-like, and the ruler is fitted to two-camera | Up to +1.64 to +1.97 BLEU, +0.19 to +0.24 nats. Part not explained by fit: ~+0.44 to +0.89 BLEU (half the sum, or the full net, of v1 −1.968 and mirror +1.080). On the 178 clean clips it may be larger | **Gap measured; content vs fit split inferred.** Parent 99.8% [92.6, 107.6]; mirror reverses |
| 2 | Predicted vs true timing (deployment headwind) | −0.32 to −0.38 BLEU; likelihood flat (top10 +0.0021 [−0.0074, +0.0116]) | Measured, **tempo artefact** (phase3_local_tests). Not a content lever, but any M1 re-read at predicted timing starts lower |
| 3 | Decoder gains at predicted timing | **+0.23 to +0.26 BLEU** for gains off (a10, paired, 1 draw: 2.241 vs 1.985; unpaired: margin0 2.307 against official 2.025, minus W5 V1's +0.05 margin effect). Likelihood +0.088 vs +0.067 over blank@predicted, unpaired. At true length, gains are neutral (2.306 vs 2.328; 2.565 vs 2.570) | **Two weak indications, unresolved.** A5 margin0 still lost −0.316 to timing, which partly contradicts it |
| 4 | Draw choice | Consensus +0.0173 nats [97.5% LB +0.0016], +0.22 BLEU [LB +0.006]. Bound: v1 picking its own draw gives +0.236 nats | Measured, unresolved (needed LB > +0.010) |
| 5 | Join discontinuity | −0.0042 nats per SD [−0.0080, −0.0006]; with 4 candidates, expected gain ≲ 0.01 nats | Measured slope; read underpowered (P ≈ 0.59) |
| 6 | Composition format vs continuous signing | Real words stitched are 0.63 BLEU below real one-camera, but generated forms already reach 0.07–0.52 below. ≈ 0 nats left | Measured |
| 7 | Vocabulary (57.7% of content words) | Negative on v1 so far (r14b −0.244 BLEU, −0.076 nats; top10 +0.095, t [−0.078, +0.269]) | Measured; a comprehension lever, not a v1 lever |
| — | Not binding on v1 | Tokenizer on stitched real words −0.0017 nats [−0.0127, +0.0093]; learned transitions −0.057 [−0.068, −0.047]; slower wrists −0.010 nats and −3 to −5 points of spotting; face/NMM 0 (v1 is blind to them); end-to-end ≤ blank in rounds 16–19 | Measured |

**Reading.** Constraints 2–7 together are worth at most ~0.3–0.5 BLEU at predicted timing. That is roughly the distance from 2.03 to 2.5 on D20. **Only constraint 1 is large.** For M1 on v1 it is a legitimate lever, since v1 defines M1. For people it is an open question.

## 4. Unknowns that matter most, and the cheapest settlement

| Unknown | Why it matters | Cheapest measurement | Cost (estimate) |
|---|---|---|---|
| **U1. Is v1's two-camera advantage content or fit?** | Decides whether constraint 1 is real quality | **Joint-fit instrument:** fine-tune the parent on How2Sign train on both paths, refusing D20, C20, the reserve and c00, with symmetric_ft's recipe. Read D20 real on both paths plus the 8 stored A5 draws. A two-camera advantage that survives means content | ~$4–6 (symmetric_ft was ~$3.90), ~1 day including review |
| **U2. Can generated motion be mapped to two-camera statistics?** | The only two-week route to constraint 1; data retraining is blocked by the lack of two-camera words | Mono→two-camera regressor trained on paired How2Sign **train** states (the same clips exist on both paths; use c02/c04 rows only, per the hygiene note). Apply to D20 real one-camera first, then to stored draws. Read on v1, the joint instrument and the mirror. Adopt only if the joint instrument rises and the mirror does not fall | ~$5–10 GPU; 1–2 days build and review |
| U3. Gains off at predicted timing | A free +0.25 if real | Paired read of gains on vs off over ≥ 8 fresh draws at predicted | Re-caching ≈ 3.9 L40S-h per draw → ~$30 for 8 draws; less if the gains post-step can be re-applied to stored decodes (unchecked) |
| U4. One-camera ceiling on the 1,000 (and C20) | Fixes the matched-set error in the headline comparison | Real one-camera v1 read on the 1,000 (already heavily read, so no hygiene cost). C20 only under a declared report-only rule | ~$1 per set |
| U5. Do people understand composition at all, and does English order help or hurt them? | The release bar; no instrument can answer it | Rater pilot 60 × 8 (drawn, rendered; R01 silent since 12-03) | ~$800, owner-gated |

**Recommendation.** Run U4 and U1 first: about $6, inside the cap, one day. If U1 says content, build U2 and stack it on the official form with U3. If U1 says fit, a two-camera mapping can still raise v1 BLEU, but **it should be reported as instrument alignment, not as better signing.** The two weeks are then better spent on U5 and the release-bar levers, such as negation, wrist speed, coverage and fingerspelling.

## 5. Corrections to the anchor numbers given in the brief, and unverified items

- **"Generated 2.40 vs one-camera 2.85" mixes sets and timings.** The matched D20 comparison is official 2.328 (true length, 1 draw) or **2.025 (predicted, 24 draws)** against 2.849.
- **"Two-camera hands 4.62" (W3) is the whole two-camera motion**, marks-free, not the hands alone. The SignAvatars form replaces only the fingers, on a one-camera body (w3_signavatars_path.md:198). With a two-camera body, one-camera fingers alone cost 70% of the BLEU loss (3.128). So the channels interact; no single channel holds the loss.
- **"Hands 80%"** is hand pose, hand-local, on likelihood. Fingers alone are 62% [55, 70] and hand orientation 55%. The shares overlap (+0.389) and sum above 100%.
- The 0.3–0.4 timing loss does not hold for a10's no-gains arm (−0.066, 1 draw).
- **v1 is not blind to its test clips:** it trained on two-camera keypoints of 234 D20 and 455 C20 clips. Real signing on those clips reads lower, so there is no sign of memorisation, but signer is confounded.
- **Not verified directly:** the C20 and 1,000 one-camera ceilings (never read), and whether How2Sign's train-split records in the generator mix exclude every val-signer row (memory flags that the train CSV holds c01/c03/c05). Also unverified: v3d's per-corpus keypoint path beyond "MediaPipe states", and the fine-tune list sizes of v1 beyond the overlap counts.

**Correction (2026-12-22 22:20 UTC, after an external audit):** the "part not explained by fit, ~+0.44 to +0.89 BLEU" in constraint 1 is a scenario calculation that assumes equal and opposite biases in v1 and the mirror; it is not an identified quantity, a confidence interval or a bound. Equal rounded likelihood margins (0.396 vs 0.395) also do not establish equivalence. The 0.3-0.5 BLEU total for constraints 2-7 is not a ceiling: the arms interact through duration, selection and the reader.
