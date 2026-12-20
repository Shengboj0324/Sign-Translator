# Phase 3 research: generation levers toward M1, with local tests before any training

Written 2026-12-20 (UTC), read-only research for phase 3 of "Road to May 2027" (`docs/NEXT_PHASE_PLAN.md`). No pod was started, nothing was trained or committed, and R2 was not read. The report builds on the 2026-10-30 research report (`desktop_backup_2026-11-14/reports/Sign production breakthrough methods.md`, with its notes in `desktop_backup_2026-11-14/research_notes/`). That report's top levers have since been tested: continuous forms (A2), tempo (A3), best-of-N (A4), low-pass (A6), vocabulary (A1), the refiner and the junction knobs. This report starts from those results and from the instrument reads of November and December, and adds papers from 2026.

## 0. Summary

Our record changes the question in four ways.

1. **The M1 read used oracle timing.** C20's 2.400 and the 1,000's 2.570 were read at each reference's true length (`core_crossfade`, not `@predicted`). The deployable form is at predicted timing. On D20, A5's top10 reads **2.402 at predicted timing and 2.780 at true length**, a mean over 8 draws. margin0 reads 2.307 and 2.623. Predicted lengths run **1.198× true pooled and 1.3445× per clip** (a10). So a release candidate frozen at predicted timing starts roughly 0.3–0.4 BLEU below the form that read 2.40 on C20. That is an inference from D20, and C20 at predicted timing has not been read. Sentence duration is therefore the largest measured lever available. Whether it carries content or only the tempo artefact (S0: real signing at 1.25× speed gained +0.615 BLEU with flat likelihood) has to be settled first, on stored reads.
2. **On likelihood, composition already equals real monocular signing on v1.** Composition's margin over a still pose is 0.396 and real monocular's is 0.395 (D20). Better hands don't move v1 (W3: SignAvatars 2.626, monocular 2.653, two-view 4.621). v1's parent reads both paths equally (99.8%). So any "quality" lever measured on v1 sits on top of a path confound, and the honest ceiling for monocular-like motion on v1 is about 2.65–2.85 BLEU on D20, not 4.49.
3. **Draws are a big, free source of variance.** The between-draw SD of a D20 mean is about 0.2 BLEU, and per sentence it is much larger. Choosing among word draws at sentence level, by a scorer outside v1, is cheap. It can be simulated today on the 8 stored A5 draws, and on the 24 × 4 W5 draws when they land.
4. **One read of the reserve is a coin flip at 2.55.** Assume an SE of about 0.23 on ≤562 sentences (scaled from C20's interval) and a draw SD of about 0.2. Then a candidate whose true C20-scale mean is exactly 2.55 passes a single-draw read about 50% of the time. 80% needs a true mean of about **2.81**. If the declared read averages 8 draws, that drops to about **2.75** (§1.3).

**Top three levers:**

| Rank | Lever | Local test, no training | What decides |
|---|---|---|---|
| 1 | **Sentence-duration recalibration at predicted timing**: a text-only length model fitted on How2Sign train. It shortens joins and holds first, then cores | Stored A5 and a10 per-clip reads at predicted and true length: paired likelihood. Then a dose-response regression of per-clip gain on log(predicted/true). Then duration regressors fitted on train text | True − predicted likelihood margin with lower bound > 0 over 8 draws, else it is the tempo artefact. Projected gain from the fitted model ≥ +0.15 BLEU with likelihood ≥ +0.01 nats. Wrist projection reported |
| 2 | **Sentence-level best-of-K over word draws, by a scorer outside v1**: MBR consensus, v2 spotting, seam cost or v3d sums. Never v1 or its lineage | Split-half simulation on the 8 A5 draws (and later the 24 W5 draws). Each scorer's realised gain against a random draw, with v1's own choice reported as an upper bound only | Held-out-half paired likelihood lower bound > 0 and BLEU point estimate > 0 at K = 8. Gain consistent with ρ·σ_w·e_K |
| 3 | **Seam-aware word choice plus velocity-bounded junction lengths**: Viterbi over the 16 samples with a boundary pose and velocity cost | Same draw data: within-sentence regression of likelihood on seam mismatch. Only if the slope is resolved, one cache draw with all 16 samples kept (eval-only GPU, about $3.5) | Slope lower bound < 0. Then Viterbi beats best-of-16 on paired likelihood (lower bound > 0) and BLEU (point > 0) on D20 |

## 1. Facts from our record that shape the levers

### 1.1 Numbers used below (instrument v1 unless stated)

| Read | Value | Source |
|---|---|---|
| D20 real two-view / monocular / monocular nearest-fill / still / blank | 4.493 / 2.849 / 2.653 / 2.218 / 1.680 | path read, word-format v1 read |
| D20 composition (A5 top10, 8 draws, predicted) | 2.402 [2.244, 2.561]; margin over still 0.396 | `reports/parent_controls_v1_report.json` |
| D20 real monocular, margin over still | 0.395 | same |
| D20 composition shuffled / real word clips (oracle) | 2.006 / 2.163 | same |
| Word order's share of composition's lead over blank | 46% [30, 62]; about 60% on clips v1 never saw | same |
| D20 top10 / margin0 at true length | 2.780 / 2.623 | A5 summary |
| Predicted / true length | 1.198× pooled, 1.3445× per clip | a10 declaration |
| C20 official (true length) | 2.400 [2.06, 2.737]; real 4.033; blank 2.053; wrist 2.64×; length ratio 1.607 | C20 verdict |
| Official predicted-timing form's wrist (D20) | 2.00×: words 1.48×, cores squeezed 1.44×, joins 0.94×; joins take 38% of frames | W5 split |
| best of 16 by v3d (a4 n16) vs plain | BLEU +0.385 [+0.014, +0.791], likelihood +0.048 [+0.026, +0.072] | Round 20 |
| Continuous-form oracle (A2) vs isolated | BLEU −0.340 [−0.764, +0.044], likelihood −0.122 | A2 |
| Junction knobs (round 15) vs oracle | jerk −0.17, space −0.06, tight +0.01, all unresolved | M1 memory |
| S0 tempo: real 1.25× speed − real | BLEU +0.615 [+0.258, +0.998], likelihood −0.0045 (flat) | S0 |
| S0 tempo: real − real 0.8× (slower, longer) | BLEU +0.234 (unresolved), likelihood +0.023 [+0.018, +0.030] | S0 |
| End-to-end rounds 16–19 | 1.60–1.79, all ≤ blank 1.859 | rounds 16–19 |

### 1.2 What these imply

- **Word forms aren't the bottleneck on v1.** Generated words read at or above real word clips in every format. Continuous real forms read lower (A2). Levers that change the word material are unlikely to move v1.
- **The order effect is a property of the reader.** English order is rewarded on all three instruments. Reordering toward ASL grammar cost the oracle about 0.9 BLEU in round 15. For M1 on v1, order is fixed. For people, it is an open question that belongs in the rater slot.
- **Timing is where the deployable and the read forms differ most.** The gap between true and predicted length (+0.38 BLEU on top10) is larger than any adopted lever (best of 16: +0.385 at true length). Most of the bias is systematic (1.198×), which a single scale factor fitted on train would remove.
- **Length and wrist speed pull in opposite directions.** At true length, top10's wrist rises to about 1.87× (rough), outside the real-signer span (top 1.546). Any length lever must be paired with W5's core-margin and squeeze-cap variants, or must shorten joins and holds rather than cores.

### 1.3 Power of the reserve read (approximate)

C20's interval [2.06, 2.737] at n = 1,000 gives a sentence SE of about 0.173. At n = 562 that becomes 0.173 × √(1000/562) ≈ 0.230. A5's draws of one arm spread from 2.08 to 2.687, so a draw SD of about 0.2 is assumed.

- **One draw:** total SD ≈ √(0.230² + 0.2²) ≈ 0.305. P(point ≥ 2.55) = Φ((μ − 2.55)/0.305). That is 50% at μ = 2.55, 80% at about 2.81, and 90% at about 2.94.
- **Mean of 8 draws, declared before the read:** SD ≈ √(0.230² + 0.2²/8) ≈ 0.241. 80% needs μ ≈ 2.75.
- **Consequence:** phase 4 should declare the reserve read as a mean over 8 or more draws. A candidate should go to the reserve only if its D20 evidence puts the projected C20-scale mean near 2.75 or higher. Otherwise the one read is likely wasted. This scales C20's interval and assumes D20-like draw variance. It is not a fitted model.

## 2. Findings from the literature

### Q1. What improves production quality, especially for composition?

**Timing and duration have the strongest, most repeated evidence, on machines and on people.**
- **Duration models:** T2S-GPT generates codes together with their durations; the earlier notes record +2.48 BLEU-4 for its separate duration transformer on PHOENIX14T ([arXiv 2406.07119](https://arxiv.org/abs/2406.07119), ACL 2024).
- **Junction length:** Spoken2Sign's sign connector predicts each junction's length from the boundary poses. The earlier notes record test BLEU-4 rising from 20.82 with direct concatenation to 25.46, and duration error falling from 1.83 to 1.04 frames ([arXiv 2401.04730](https://arxiv.org/abs/2401.04730)).
- **Frame dropping:** FS-Net found dictionary sequences longer than real signing in most mDGS sentences, and learned frame-dropping added +2.51 ([arXiv 2203.15354](https://arxiv.org/pdf/2203.15354)). Our predicted lengths are 1.2× too long, which is the same failure.
- **On people:** Huenerfauth's linguistically motivated model of sign durations and pause placement improved native signers' comprehension scores and understandability ratings over a uniform baseline (ACM TACCESS 2(2), 2009, [doi 10.1145/1530064.1530067](https://api.crossref.org/works/10.1145%2F1530064.1530067)).
- **What people prefer:** "At a Different Pace" (Al-khazraji et al., ASSETS 2021) found native signers preferred human-like pause length and frequency, but *faster signs, slower transitions and less speed variation* than human signers ([RIT thesis record](https://repository.rit.edu/theses/11023); [pause-model LREC 2018](https://www.sign-lang.uni-hamburg.de/lrec/pub/18013.html)).
  - The specific values (sign 0.81 s, transition 0.5 s) appear only on a third-party summary and were not verified.
  - This bears on W5. Our cores are already squeezed (1.44×) and our joins are slow (0.94× real). That pattern is the one raters preferred, so un-squeezing cores may help the wrist bar and still hurt preference. That is for the rater slot to settle.

**Learned in-betweening beats linear joins, modestly, on How2Sign.**
- **SignSparK** (Low et al., ECCV 2026, [arXiv 2603.10446](https://arxiv.org/abs/2603.10446)) generates dense motion from sparse keyframes (sign onset, midpoint, offset) with conditional flow matching.
  - **On How2Sign keyframe-to-pose:** back-translation BLEU-4 is ground truth 3.37, SLERP interpolation 2.78 and SignSparK 2.99, which closes about 36% of the gap from interpolation to ground truth ([html v4](https://arxiv.org/html/2603.10446v4)).
  - **In stitching:** users preferred it over standard interpolation in 73% of trials (16 signers, 6 Deaf).
  - **For us:** this is the best published estimate of what better joins buy on How2Sign: about +0.2 BLEU on a ground truth of 3.4. Our own junction knobs (jerk, space, tight) moved v1 by −0.17 to +0.01, all unresolved, which suggests v1 cares less about join shape.
- **Human-motion work:** DoubleTake ([arXiv 2303.01418](https://arxiv.org/abs/2303.01418)) builds long sequences from a short-clip prior with no transition training. Each segment is generated while seeing its neighbours (a "handshake" of about 1 s), then the transitions are refined. FlowMDM ([arXiv 2402.15509](https://arxiv.org/abs/2402.15509)) and the masked token models MMM ([arXiv 2312.03596](https://arxiv.org/html/2312.03596v2)), MoMask ([arXiv 2312.00063](https://arxiv.org/html/2312.00063v1)) and BAMM ([arXiv 2403.19435](https://arxiv.org/pdf/2403.19435v3.pdf)) all inpaint transitions at inference time.
  - **Caveat:** these are bidirectional or masked models. An autoregressive RVQ prior like ours can condition on the left context only, and has to reach the right boundary by selection.

**Selection helps, with one important counter-example.**
- Spoken2Sign's recogniser-picked instance added 23.81 → 25.46. Our best of 16 added +0.385 BLEU and +0.048 likelihood.
- SignRR ([arXiv 2608.28568](https://arxiv.org/abs/2608.28568), BMVC 2026) is the counter-example. Its DP selection of real segments without the refiner was no better than random (8.31 against 9.13 ± 0.40, from the earlier notes). Its whole-sequence refiner added +2.65.
- So selection by boundary cost alone may do nothing. Our refiner failed because composed words covered only about 5 of 20 sentence words. SignRR's dictionary covers every gloss.
- Best-of-N gains saturate near N ≈ 10 in human motion ([arXiv 2508.19527](https://arxiv.org/html/2508.19527), from the earlier notes).
- MBR (consensus) selection is a well-established text-generation method ([Bertsch et al., arXiv 2310.01387](https://arxiv.org/pdf/2310.01387); Freitag et al., TACL 2022, arXiv 2111.09388). I found **no** application to sign or motion selection, so its value here is untested.

**Non-manuals matter for comprehension, and our instruments don't see them.**
- Kacorri and Huenerfauth's studies built comprehension questions whose answers depend on the facial expression for negation, yes/no and wh-questions (18 stories, 6 of each, 14 native signers). They warn that signers may not consciously notice the expression ([UAHCI 2013](https://terpconnect.umd.edu/~hernisa/pub/2013-uahci-kacorri-lu-huenerfauth.pdf); [TACCESS 2013](https://terpconnect.umd.edu/~hernisa/pub/2013-taccess-kacorri-lu-huenerfauth.pdf); [UAHCI 2015](https://terpconnect.umd.edu/~hernisa/pub/2015-uahci-kacorri-huenerfauth.pdf)).
- On v1, face forms read the same as real. So non-manuals are a release-bar lever (negation), not an M1 lever.

**Linguistics: continuous signing reduces signs.**
- Signs get shorter and lower in fluent signing (KNOW moves from the forehead to the cheek). Signers change rate mainly through sign duration, not the number of signs. Undershoot grows with rate and context (Mauk 2003) ([review, PMC4489421](https://pmc.ncbi.nlm.nih.gov/articles/PMC4489421)).
- Sentence-final focus and stress show up as peak velocity (Wilbur). Phrase position changes sign duration ([KSL prosody, Frontiers 2025](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2025.1601842/full)).
- Shortening sentences while keeping cores at citation amplitude is unnatural. Reduced amplitude at higher rate is what signers do. That is the physics behind our length-vs-wrist tension.

### Q2. Do back-translators trained on one keypoint path misjudge production? Which evaluation practices are recommended?

- **The estimator changes translation scores even within one pipeline.** O'Brien, Sant, Müller and Ebling (sign-lang@LREC 2026) trained the same pose-based SLT on PHOENIX, changing only the pose estimator. Sapiens and SDPose reach BLEU ≈ 11.5 against MediaPipe's ≈ 10. Estimators that drop hand keypoints score lower ([abstract](https://www.sign-lang.uni-hamburg.de/lrec/pub/26035.html); [ACL Anthology 2026.signlang-1.39](https://aclanthology.org/2026.signlang-1.39/)).
  - They did not test training on one estimator and evaluating on another, and I found no paper that does.
  - Our path read, parts read, parent and mirror are, as far as I can find, the most direct cross-path evidence that exists. They show it directly: v1, fine-tuned on two-view, keeps 18% of the monocular gap. Its parent keeps 99.8%. The mirror, trained on monocular, reverses the preference.
- **Back-translators collapse to template text on How2Sign.** Hong and Košecká ([arXiv 2606.01643](https://arxiv.org/abs/2606.01643), v2 Nov 2026) find How2Sign back-translation emits "input-independent template language". It reads about 2.5 BLEU-4 on ground truth and 1.24 on generated motion. They conclude that BLEU there reflects the evaluator more than the generator.
- **What they recommend:**
  - report conditioning, diversity and faithfulness (ρ_cond, ρ_div, ρ_faith) against each dataset's ground-truth-vs-ground-truth reference;
  - use DTW against a human baseline where possible;
  - treat FID as uninformative: it varied 80× with near-zero correlation to faithfulness.
- **Human correlation** (Jiang et al., [arXiv 2510.07453](https://arxiv.org/html/2510.07453v1), 11,471 Deaf ratings): back-translation BLEU-4 Spearman 0.21, chrF 0.42, back-translation *likelihood* 0.42 (most consistent), tuned DTW (DTWpp) 0.76. Untuned DTW can correlate negatively.
- **BackTranslation2.0** (Cory et al., ECCV 2026, [arXiv 2606.28673](https://arxiv.org/abs/2606.28673)) scores grammar, phonology, fluency and fidelity with tool pipelines and LLM cross-checks. It reports "strong" human correlation on BSL, but gives no coefficients in the abstract and links no code.

**Recommended practice for us, all cheap:**
1. **Keep likelihood margin as the deciding metric for levers**, and BLEU as the declared gate. Our S0 tempo artefact is a concrete case of BLEU moving without content.
2. **Add a path-matched DTW** (DTWpp settings from the pose-evaluation library used in 2510.07453). Compute it between each generated sentence and the *monocular* real state of the same sentence, against a still-pose floor. It is instrument-free and path-fair, and it runs locally on stored states. It is a fidelity check, not a meaning check.
3. **Require non-negative movement on parent and mirror** for any lever whose v1 gain might be path fit (lever 7).
4. **Report Hong and Košecká's ρ_cond on end-to-end outputs** if end-to-end is ever revisited. Our sentence-replacement and shuffled controls are already a version of it.

### Q3. Cheap at inference vs needs training, with reported effect sizes

| Intervention | Needs training? | Reported effect (domain) | Our status |
|---|---|---|---|
| Sentence duration model (text → length) | Tiny regression, or a scale factor | T2S-GPT duration +2.48 BLEU-4 (PHOENIX); FS-Net +2.51 | Predicted 1.198× too long; true-length headroom +0.38 BLEU on D20 |
| Junction length from boundary poses | Rule: none; MLP: tiny | Spoken2Sign 20.82 → 25.46 | W5 velocity-limited joins measured motion-only (1.67×, +18% length), not read |
| Recogniser-picked instance | No | +6.9% relative (Spoken2Sign) | Adopted: best of 16, +0.385 |
| Selection by boundary cost alone | No | No better than random without a refiner (SignRR) | Untested |
| Sentence-level best-of-K / MBR | No | Best-of-N saturates near N ≈ 10 (human motion); MBR established in MT | Untested; 8 draws stored |
| Learned in-betweening | Yes (or a prior used training-free) | How2Sign KF2P 2.99 vs SLERP 2.78, GT 3.37; 73% user preference (SignSparK) | Crossfade; knobs unresolved |
| Butterworth low-pass | No | User preference only (Sign Stitching, [2405.07663](https://arxiv.org/abs/2405.07663)) | Rejected (A6) |
| Continuous-form dictionary | Oracle: no | PHOENIX 3.12 → 6.67 | **Reversed on v1** (A2 −0.34) |
| Pauses and tempo model | Rule: none | Comprehension improved (Huenerfauth 2009) | Not in composition |
| Facial non-manuals | Rule or data | Comprehension questions depend on them (Kacorri) | v1 face-blind; avatar head fixed |
| More sentence data, end-to-end | Yes | No faithfulness gain, 13K → 26K (2606.01643) | Round 19 null |
| Pretrained text encoder (T5) | Yes | ρ_faith 0.954 → 0.942 on How2Sign, no gain (2606.01643) | MiniLM → flan-T5 no change |

### Q4. What the strongest recent systems do differently (existence checked)

| System | Verified | What it does | What it reports that matters to us |
|---|---|---|---|
| T2S-GPT ([2406.07119](https://arxiv.org/abs/2406.07119)) | ACL 2024 | Dynamic-rate VQ plus GPT predicting codes *and durations* | PHOENIX only; duration ablation (earlier notes) |
| Neural Sign Actors ([2312.02702](https://arxiv.org/abs/2312.02702)) | CVPR 2024 | SMPL-X graph diffusion | How2Sign BLEU 13.12 (earlier notes); collapsed on reimplementation (2606.01643) |
| SignLLM ([2405.10718](https://arxiv.org/abs/2405.10718)) | v3 Apr 2025 | Multilingual Prompt2Sign, RL loss | Abstract gives no How2Sign BLEU; 15.03 in the earlier notes is from the body |
| SignDiff ([2308.16082](https://arxiv.org/html/2308.16082)) | earlier notes | Diffusion; reports PT on How2Sign at 15.92 | Evaluator not comparable |
| Spoken2Sign ([2401.04730](https://arxiv.org/abs/2401.04730)) | ECCV 2024 | CTC-segmented *continuous* dictionary, sign connector for junction length, recogniser-picked instances | 25.46 PHOENIX; connector +22% relative |
| SOKE ([2411.17799](https://arxiv.org/html/2411.17799v3)) | yes | Part-wise VQ plus mBART, dictionary word signs as conditions | How2Sign 14.48 (no ground-truth row); independent re-evaluation puts it at 7.05 PHOENIX and 4.33 CSL ([2611.06781](https://arxiv.org/abs/2611.06781)) |
| Stable Signer ([2512.04048](https://arxiv.org/html/2512.04048v1)) | exists | Hierarchical generator | 21.03 How2Sign (earlier notes), above any real-video translator: not a target |
| SignSparK ([2603.10446](https://arxiv.org/abs/2603.10446)) | ECCV 2026 | Sparse keyframes (onset, mid, offset) plus CFM in-betweening; FAST segmentation | How2Sign keyframe-to-pose 2.99 against GT 3.37 and SLERP 2.78 |
| SignRR ([2608.28568](https://arxiv.org/abs/2608.28568)) | BMVC 2026 | Retrieve real segments, refine with part-aware RVQ | Refiner +2.65; selection alone ≈ random |
| SRVQ ([2611.06781](https://arxiv.org/abs/2611.06781)) | WACV 2027 | Semantic first RVQ level, masked semantic generator, then kinematic residuals | CSL and PHOENIX only; R@1 70–82 |
| DARSLP ([2504.06610](https://arxiv.org/abs/2504.06610)) | SLRTP 2025, 3rd | Articulator-disentangled, explicit length predictor | PHOENIX |

**What they do differently from us**, and which of it we can use:
- **Word-level anchoring with real dictionary motion** (Spoken2Sign, SOKE, SignRR, SignSparK stitching). The owner declined this for shipping.
- **Explicit duration modelling** (T2S-GPT, Spoken2Sign, DARSLP, Sign Stitching). We have predicted timing, but it is biased by 1.2×.
- **Learned co-articulation between anchors** (SignSparK, SignRR refiner, FS-Net).
- **Masked or bidirectional generation** (SRVQ, MoMask family) rather than left-to-right at 768 codes/s.
- **Gloss-dense datasets** (PHOENIX, CSL). Hong and Košecká's coverage argument explains why none of this transfers to How2Sign end-to-end: test-to-nearest-train cosine is 0.80 on How2Sign against 0.95 on PHOENIX.

**No published system reports a blank or still-pose floor**, and none splits scores by keypoint path. Our end-to-end failure is the documented How2Sign failure. Composition is the documented way around it, and its remaining levers are duration, joins and selection.

## 3. Ranked levers

Each lever lists its mechanism, the evidence, its fit with our constraints, the local test with its deciding number, and the cost. "Draw data" means the 8 stored A5 draws on D20 (`round20/comp-a5/`, summary sha 4f3d1f38) with their per-clip BLEU and likelihood at predicted and true length. It also means the 24 × 4 W5 draws when that job's verdict lands, which come at no extra cost. Compositions are rebuilt locally with the W5 tooling (`scripts/w5/w5_split.py`, `variant_motion.py`), which reproduced all 494 stored wrist speeds.

### Lever 1. Sentence-duration recalibration at predicted timing

- **Mechanism.** Predicted lengths are 1.198× true pooled. A longer sequence lowers v1's likelihood (S0: real signing slowed 0.8× loses +0.023 nats, resolved) and BLEU, through fewer clear words per second and more decoder loops. A text-only length model fitted on How2Sign train removes the bias, and part of the per-clip error, while staying deployable.
  - Shorten in this order: holds and core margins first, then joins, then cores.
  - Joins take 38% of frames at 0.94× real speed. Cores are already squeezed 1.44×.
- **Evidence.** T2S-GPT's duration model +2.48 BLEU-4. FS-Net's frame dropping +2.51 (dictionary sequences too long). Spoken2Sign's junction durations +22% relative. On people, Huenerfauth 2009 (comprehension). Our own headroom is +0.38 (top10) and +0.32 (margin0) BLEU, true minus predicted on D20, 8-draw means.
- **Fit.** Inside the architecture, deployable (predicted timing is the release-bar rule), no hybrid, no gloss. The one tension is wrist speed: shortening by 1/1.198 raises wrist speed about 1.2× unless joins and holds absorb it.
- **Local test, CPU, from stored data.**
  1. **Content or artefact.** Using the stored A5 per-clip reads, compute the paired likelihood margin at true length minus predicted, each over its own-length blank, per draw, with a t interval over the 8 draws (`scripts/comp_a5_read.py` already carries both forms: `core_crossfade@predicted` and `core_crossfade`). **If the lower bound ≤ 0, the BLEU gain is the tempo or loop artefact: stop, and keep length for the release bar only.**
  2. **Dose-response.** Over 500 clips × 8 draws, regress per-clip Δlikelihood and ΔBLEU-contribution on log(predicted/true), with sentence-clustered bootstrap. Use sentence-level chrF or likelihood, since corpus BLEU isn't additive. This shows how much of the gain is the pooled bias (log 1.198 = 0.181) and how much is per-clip scatter.
  3. **Fit duration models on How2Sign train text only** (never D20, C20 or test). The candidates are, in order:
     - a global scale factor;
     - linear in token count, characters, selected-entry count and the sum of the cores' native seconds (`compositional_grammar.fit_timing` inputs);
     - the same with per-signer-group rate removed.

     Report the pooled ratio and the per-clip |log ratio| on D20, then apply the step-2 slope to project ΔBLEU and Δlikelihood.
  4. **Wrist projection.** Recompute wrist speed from the rebuilt motion at the new lengths (`scripts/wrist_by_signer.py` span, sha 78909b93), with W5's margin0 and caps.
- **What decides (proposed for declaration).**
  - Step 1's lower bound > 0, and step 3's projected gain ≥ +0.15 BLEU with ≥ +0.01 nats likelihood.
  - Then one eval-only GPU read on D20 at the recalibrated length, for confirmation: ≤ 2 L40S h, ≤ $3.
  - Then the same multi-draw rule as W5. If the wrist projection leaves all six readings outside the span, the lever goes forward only stacked with a W5 variant, declared as a stack.
- **Cost.** About 1 day of CPU work and ≤ $5 GPU. **Expected effect:** +0.1 to +0.25 BLEU at predicted timing, if the likelihood check passes. Bias correction alone probably captures less than half of the true-length gain, because the per-clip mean ratio (1.3445) is well above the pooled ratio.

### Lever 2. Sentence-level best-of-K over word draws, by a scorer outside v1

- **Mechanism.** Each sentence's composition varies a lot between word draws (8-draw D20 means span 2.08 to 2.69). If a scorer independent of v1 correlates with v1's per-sentence likelihood at ρ, choosing the best of K draws gains about **ρ · σ_w · e_K**.
  - σ_w is the within-sentence SD of the likelihood margin across draws.
  - e_K is the expected maximum of K standard normals: 1.03 for K = 4, 1.42 for K = 8, 1.77 for K = 16.
  - This is additive in likelihood. Corpus BLEU follows only roughly.
- **Candidate scorers** (none is v1, the parent or the mirror, which share lineage):
  - (a) **MBR consensus:** choose the draw with the smallest mean DTW (DTWpp settings) to the other K − 1 draws, on the canonical skeleton. It is instrument-free and ASL-Citizen-free, which matters for the public build.
  - (b) **Recogniser v2 spotting** within the composed sentence. It is biased toward ASLLVD material, so compare only within one word source.
  - (c) **Sum of v3d log-probabilities** of the chosen words (already stored in the caches; consent caveat).
  - (d) **Seam cost** (lever 3).
  - (e) **Path-matched DTW** to the sentence's own real monocular state. This is a **report-only ceiling**: it uses the reference, so it isn't deployable.
- **Evidence.** MBR in text generation (2310.01387; Freitag et al. 2022). Best-of-N saturating near 10 in motion (2508.19527). Recogniser-picked instances +6.9% (Spoken2Sign). Our word-level best of 16, +0.385. Counter-evidence: SignRR's selection without a refiner was no better than random.
- **Fit.** Inference-time only. No architecture change, no retrieval, no gloss. The cost is K× word generation at inference, which is acceptable for a non-streaming release.
- **Local test, CPU.**
  - **Simulation.** On the 8 A5 draws, split the sentences into halves with a seeded split. Fit nothing, or at most a 2–3-feature linear mix, on half A. Choose a draw per sentence on half B. Report paired Δlikelihood and ΔBLEU against (i) a random draw and (ii) the draw-mean, with v1's own best draw as the upper bound, labelled non-deployable. Repeat with sides swapped and over 20 seeded splits.
  - **Estimate ρ and σ_w** directly, and check them against the realised gain.
  - **Repeat on W5's 24 draws** when they land, which gives a K-curve up to 24.
- **What decides.**
  - The realised held-out Δlikelihood lower bound > 0 and the ΔBLEU point estimate > 0 at K = 8.
  - The scorer must recover ≥ 25% of the v1-oracle gain.
  - Wrist and length must not move outside W5's floor.
  - If MBR passes, it is preferred over v3d-based scorers, for consent and independence.
  - Then a declared D20 read with K fresh draws: K × 3.9 L40S h ≈ K × $3.4, so $27 for K = 8.
- **Cost.** 1–2 days CPU, then ≈ $30 GPU. **Expected effect:** unknown until σ_w and ρ are measured. With ρ = 0.3, and σ_w equal to the D20-scale 0.2 (conservative, since per-sentence spread is larger), K = 8 gives about +0.085 in mean-equivalent units. The simulation replaces this guess.
- **Bonus.** Averaging the reserve read over K draws (§1.3) shares this machinery.

### Lever 3. Seam-aware word choice and velocity-bounded junction lengths

- **Mechanism.**
  - **Seam-aware choice:** choose each word's sample from the 16 by Viterbi over (v3d log-probability) − λ·(end-pose distance + velocity jump to the next word's start). This picks samples that meet.
  - **Junction lengths:** set each join's length to distance divided by a bounded velocity (Sign Stitching; Spoken2Sign's connector as a rule), instead of a fixed crossfade.
- **Evidence.** Spoken2Sign: junction durations +22% relative, recogniser-picked instances +6.9%. Sign Stitching uses velocity bounding. SignSparK keyframe-to-pose shows interpolation leaves about 0.2 BLEU on How2Sign. **Against it:** SignRR found boundary selection alone ≈ random, and our join-shape knobs were unresolved.
- **Fit.** Inference-time, inside the composition code (`compositional_grammar.plan_frames` and `allocate`, `round15_stage2.render_form`). It interacts with W5, which already measured velocity-limited joins motion-only (1.67×, +18% length).
- **Local test, CPU.** With the draw data, compute per join the end/start pose distance and velocity discontinuity (canonical skeleton, wrists and hands). Regress the per-sentence likelihood margin on the mean seam mismatch with sentence fixed effects, so variation comes only between draws of the same sentence.
- **What decides.**
  - A slope lower bound < 0, and a projected gain (slope × achievable reduction) ≥ +0.005 nats per sentence.
  - The achievable reduction comes from one eval-only cache regeneration keeping all 16 samples: `round20_word_cache.py` stores only the chosen samples. That costs about 4 L40S h, about $3.5.
  - Then a D20 read, Viterbi against best of 16: paired likelihood lower bound > 0, BLEU point > 0, spotting guard, wrist floor.
  - If the slope isn't resolved, stop. That agrees with SignRR and our knobs.
- **Cost.** 1 day CPU, then about $5–10 GPU.

### Lever 4. Joins generated by the existing prior (left-context handshake), not crossfades

- **Mechanism.** Generate the transition frames with the W14b prior, continuing from the previous word's codes for the join length. Sample several continuations and keep the one whose last frame is nearest the next word's first frame. This is DoubleTake's handshake made to work with an autoregressive model by selection.
- **Evidence.** DoubleTake; MMM, MoMask and BAMM training-free inpainting; SignSparK keyframe-to-pose (+0.21 over SLERP on How2Sign). **Against it:** W5 shows joins aren't fast (0.94×), and the junction knobs didn't move v1.
- **Fit.** Inside the architecture, inference-only, but GPU at inference.
- **Local test, CPU.** Compare the kinematics of our crossfade joins with real transitions: duration, velocity-profile peak ratio, path straightness, hand-shape change. Real transitions come from ASLLRP continuous utterances, where gaps are annotated (0.167 s median, per the earlier notes). They are compared in the canonical skeleton.
- **What decides.** If crossfade joins fall outside the real transitions' 10th–90th percentile on two or more measures, run one eval-only D20 read (about $5–10). If not, close the lever.
- **Cost.** 0.5–1 day CPU. **Expected effect** on v1: small, about +0.05 at most. A human-naturalness gain is plausible.

### Lever 5. Phrase prosody: pauses at clause boundaries and phrase-final lengthening

- **Mechanism.** Insert holds at punctuation and clause boundaries, at human-like length and frequency. Lengthen the phrase-final sign. Keep signs fast and transitions slower (Al-khazraji 2021).
- **Evidence.** Huenerfauth 2009 (comprehension improved). Al-khazraji 2021 (preference). KSL and TID prominence studies.
- **Fit.** Rule-based, deployable. It conflicts mildly with lever 1, since it adds length, so it is budgeted inside the duration model.
- **Local test.** Count boundaries in D20 text. Simulate the length budget with lever 1. Read v1 likelihood for **non-inferiority only** (margin 0.015 nats, as W5), stacked with lever 1's read at no extra cost.
- **What decides.** Non-inferior on v1, then a rater-slot arm. It is never adopted on v1 numbers.
- **Cost.** 0.5 day.

### Lever 6. Rule-based non-manuals for negation and questions

- **Mechanism.** A headshake over the negated span (the span `n't` and `not` mark; `n't` is already signed as NOT in A3). Brow raise over yes/no questions, brow furrow over wh-questions. Avatar-level, no training.
- **Evidence.** Kacorri and Huenerfauth's comprehension designs. The release bar names negation.
- **Fit.** Neutral on M1: v1 reads face forms as real. It needs an invariance check, then raters.
- **Local test.** Check v1 invariance on 50 D20 forms (minutes of GPU, or CPU), and the face-channel statistics against real negated How2Sign clips.
- **What decides.** Invariance on v1. A negation detection rate is measured only by raters.
- **Cost.** 1–2 days, including the avatar.

### Lever 7. Path-statistics adapter: a diagnostic first, with a gaming warning

- **Mechanism.** Generated motion is monocular-like, and v1 prefers two-view values: body channel 77% and fingers 70% of the swap loss. A map from monocular to two-view statistics, fitted on How2Sign train clips that have both paths, would raise v1's reading.
  - The map can be a per-channel affine or a low-rank linear map. It must apply W2(a)'s per-video lag and exclude D20, C20 and v1's selection pool.
- **Evidence.** O'Brien et al. 2026 (the estimator changes SLT scores); our parent, mirror and W3 reads.
- **Fit.** Inside the architecture as a post-map, but **this is likely instrument fitting**. The parent reads both paths equally, and the mirror prefers monocular.
- **Local test.** Apply the map to *real monocular* D20, not to generated motion, and read it on v1, the parent and the mirror (≤ 1 L40S h, about $1–2, the same harness as `scripts/path_read.py`).
- **What decides.**
  - v1 recovers ≥ 1/3 of the monocular→two-view gap, the parent is flat and the mirror drops: **v1 fit**. Do not adopt it, and record that M1 on v1 is path-confounded. Any M1 claim should then carry parent and mirror non-inferiority.
  - All three rise: the map restores real arm and wrist values, which also helps the avatar. Only then is it considered as a generator post-map, declared separately.
- **Cost.** 1 day CPU, about $2 GPU.

### Lever 8 (needs training, gated): learned junction and duration model, or left-context word generation

- **Mechanism.** A Spoken2Sign-style MLP predicting junction length from boundary poses, trained on ASLLRP gaps. Or a word generator conditioned on the previous word's last frames, so its onset co-articulates.
- **Gate.** Train only if lever 1 or lever 3 shows a resolved positive effect with rules, and the learned version beats the rule's held-out duration error on ASLLRP before any instrument read. That is the evidence rule.
- **Cost.** CPU training for the MLP (minutes). The generator variant needs a GPU round of about $20–60.

## 4. One shared local tool: the draw-variance study

Levers 1–3 rest on the same cheap analysis.
- **Data:** for each D20 sentence, compositions from many draws (8 now, 24 × 4 soon), with v1's per-clip likelihood and BLEU already stored.
- **Features**, rebuilt locally per draw:
  - seam mismatch;
  - length ratio;
  - wrist and hand speed;
  - v3d and v2 scores;
  - DTW to the other draws, and to the real monocular state (report only).
- **Model:** a within-sentence regression, with fixed effects so only variation between draws of the same sentence counts. It says which selection criterion or knob would move v1 before anything is generated or trained. This is the "local simulation" the evidence rule asks for, and it costs nothing but CPU.
- **Before any coefficient is computed:** declare the features, the split, the metric (likelihood margin over own-length blank), and the bar.

## 5. What not to do, and why

- **More end-to-end prior training or more sentence data.** Hong and Košecká: How2Sign collapses at every scale (13K → 26K no faithfulness gain; T5 no gain), because coverage is sparse. Our rounds 16–19 agree, all ≤ blank.
- **Continuous-form words or fine-tuning on continuous segments.** The literature's largest composition gain reversed on v1 (A2 −0.34, likelihood −0.122, audited real).
- **Reordering toward ASL grammar for M1.** English order holds about half the lead on all three instruments, and stage 2's ASL structure cost about 0.9. Keep it as a rater arm only.
- **Chasing BLEU through length or tempo.** S0: faster real signing +0.615 BLEU at flat likelihood. Any length lever is decided on likelihood, and on wrist speed for the release bar.
- **Reranking or best-of-N with v1, its parent or the mirror.** They share lineage, so it is circular. v1 is read-only by declaration.
- **Selection by boundary cost alone, without the draw-variance evidence.** SignRR found it ≈ random.
- **Low-pass filtering (A6), the refiner without full coverage (r1/r2), or plan-code retokenisation (round 17).** Each was measured and closed.
- **Diffusion or a new tokenizer for phase 3.** These are structural, unjustified under the evidence rule, and the owner declined structural changes without evidence.
- **Reading the C20 reserve before a candidate's projected mean is near 2.75** (§1.3), or with a single draw.
- **Comparing spotting across word sources** (v2's ASLLVD bias), or treating parent or mirror reads above real as quality (both flagged).
- **Retrieval or hybrid shipping** (declined by the owner). The literature favours it, but our oracle reads show real clips don't beat generated ones on v1 anyway.

## 6. Limits of this research

- **Not verified:** Al-khazraji et al.'s numeric preferred timings (third-party only); Spoken2Sign's, SignRR's, T2S-GPT's and SignLLM's numeric ablations, which come from the 2026-10-30 notes and not from a re-read; BackTranslation2.0's coefficients; the EMNLP 2026 Findings paper in the search results (the PDF would not parse).
- **No paper** tests back-translators across keypoint paths, MBR for motion selection, or the comprehension of English-order signing by Deaf viewers of avatars. Our own reads, and raters, are the only evidence on those.
- **The §1.3 power numbers** scale C20's interval and assume a draw SD of 0.2. Effect projections in §3 are ranges for planning, not predictions.

## Sources

Our record: `docs/NEXT_PHASE_PLAN.md` (Round 20, C20 verdict, a10, A3, A5, path and parts reads, parent and mirror reads, word-format reads, W1, W2(a), W3, W5); memory files `milestone-m1.md`, `round20-ledger.md`, `road-to-may-2027.md`, `road-to-3-8.md`, `round16-state.md`, `round17-state.md`, `gloss-path-preference.md`, `evidence-before-training.md`; `desktop_backup_2026-11-14/reports/Sign production breakthrough methods.md`.

Web:
- [SignSparK, arXiv 2603.10446](https://arxiv.org/abs/2603.10446), [html v4](https://arxiv.org/html/2603.10446v4)
- [Hong & Košecká, Conditional Collapse, arXiv 2606.01643](https://arxiv.org/abs/2606.01643), [html v2](https://arxiv.org/html/2606.01643v2)
- [SignRR, arXiv 2608.28568](https://arxiv.org/abs/2608.28568)
- [BackTranslation2.0, arXiv 2606.28673](https://arxiv.org/abs/2606.28673)
- [Meaningful Pose-Based Sign Language Evaluation, arXiv 2510.07453](https://arxiv.org/html/2510.07453v1)
- [O'Brien et al., Evaluation of Pose Estimation Systems for SLT, sign-lang@LREC 2026](https://www.sign-lang.uni-hamburg.de/lrec/pub/26035.html), [ACL Anthology](https://aclanthology.org/2026.signlang-1.39/)
- [SRVQ, arXiv 2611.06781](https://arxiv.org/abs/2611.06781)
- [SOKE, arXiv 2411.17799](https://arxiv.org/html/2411.17799v3)
- [Stable Signer, arXiv 2512.04048](https://arxiv.org/html/2512.04048v1)
- [SignLLM, arXiv 2405.10718](https://arxiv.org/abs/2405.10718)
- [T2S-GPT, arXiv 2406.07119](https://arxiv.org/abs/2406.07119)
- [Neural Sign Actors, arXiv 2312.02702](https://arxiv.org/abs/2312.02702)
- [Spoken2Sign, arXiv 2401.04730](https://arxiv.org/abs/2401.04730)
- [Sign Stitching, arXiv 2405.07663](https://arxiv.org/abs/2405.07663)
- [FS-Net / Signing at Scale, arXiv 2203.15354](https://arxiv.org/pdf/2203.15354)
- [DARSLP, arXiv 2504.06610](https://arxiv.org/abs/2504.06610)
- [SLRTP 2025 report, arXiv 2508.06951](https://www.arxiv.org/pdf/2508.06951)
- [DoubleTake / PriorMDM, arXiv 2303.01418](https://arxiv.org/abs/2303.01418)
- [FlowMDM, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Barquero_Seamless_Human_Motion_Composition_with_Blended_Positional_Encodings_CVPR_2024_paper.pdf)
- [Less is More (sparse keyframes), arXiv 2503.13859](https://arxiv.org/pdf/2503.13859)
- [MMM, arXiv 2312.03596](https://arxiv.org/html/2312.03596v2)
- [MoMask, arXiv 2312.00063](https://arxiv.org/html/2312.00063v1)
- [BAMM, arXiv 2403.19435](https://arxiv.org/pdf/2403.19435v3.pdf)
- [MBR all the way down, arXiv 2310.01387](https://arxiv.org/pdf/2310.01387)
- [Huenerfauth 2009, TACCESS](https://api.crossref.org/works/10.1145%2F1530064.1530067)
- [Al-khazraji dissertation, RIT](https://repository.rit.edu/theses/11023)
- [Pause prediction, LREC 2018](https://www.sign-lang.uni-hamburg.de/lrec/pub/18013.html)
- [SIGACCESS timing award note](https://www.sigaccess.org/?p=1117)
- [Kacorri et al. UAHCI 2013](https://terpconnect.umd.edu/~hernisa/pub/2013-uahci-kacorri-lu-huenerfauth.pdf), [TACCESS 2013](https://terpconnect.umd.edu/~hernisa/pub/2013-taccess-kacorri-lu-huenerfauth.pdf), [UAHCI 2015](https://terpconnect.umd.edu/~hernisa/pub/2015-uahci-kacorri-huenerfauth.pdf)
- [Reduction and coarticulation review, PMC4489421](https://pmc.ncbi.nlm.nih.gov/articles/PMC4489421)
- [KSL visual prosody, Frontiers 2025](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2025.1601842/full)
