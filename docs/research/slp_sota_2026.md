# Text-to-sign production: state of the art 2023 to December 2026, and what it means for us

Written 2026-12-22 (UTC). Desk research only: no training, no pod, nothing signed in to. Sources are arXiv HTML pages,
GitHub repositories and their licence files (read through `gh api`), and Hugging Face model cards. Tags:
**[V]** means I read the number in the paper's own table or text. **[S]** means it came from a search snippet or another
paper's table and I did not confirm it in the source. **[U]** means I could not verify it.

## 0. Short answer

1. **No published How2Sign back-translation number can be compared with ours, or with any other paper's.** The
   ground-truth (real-signing) BLEU-4 on How2Sign ranges from **2.04 to 10.89** depending on the back-translator
   (Table 1b). The headline systems, Neural Sign Actors 13.12, SOKE 14.48, SignLLM 13.93 to 15.03 and Stable Signer
   15.67 or 21.03, report **no ground-truth row** under their own back-translator. The papers that do report one put
   generated signing at about 60–90% of real. Our 2.40 against 4.49 real (two-camera) and about 2.0 blank is
   **0.4 BLEU above blank, about 16% of the real-minus-blank gap**, on a stricter protocol: predicted timing, no ground-truth length.
2. **The largest gains that were measured cleanly** came from these sources:
   - **Representation and tokenizer choices.** Dynamic or downsampled tokens gave +3.5 BLEU-4 on PHOENIX14T
     (T2S-GPT). Per-part codebooks cut How2Sign DTW 28–34% (SOKE). We already have per-part RVQ.
   - **Real continuous-signing motion: retrieval, then refinement.** A continuous-form dictionary instead of an
     isolated one doubled stitching BLEU-4, 3.12 → 6.67. Retrieve-and-refine leads PHOENIX14T at 10.96, and retrieval
     won the SLRTP 2025 challenge.
   - **Contrastive text–motion alignment pretraining.** It added +2.39 BLEU-4 on How2Sign in Text2SignDiff.
   - **Duration modelling.** A duration predictor added +2.48 BLEU-4 on PHOENIX14T.
3. **Transitions:** learned transition models win clearly on pose metrics, by 20–40% DTW or joint error. Their
   effect on back-translation is small: +0.21 BLEU-4 on How2Sign in SignSparK. This matches our own local NO-GO in
   `reports/transitions_learned_inbetweening.md`.
4. **Evaluation pitfalls are now documented in print:**
   - back-translators that emit input-independent template sentences on How2Sign;
   - leaks of ground-truth length and counter in the Progressive Transformers code;
   - DTW that favours under-articulated motion;
   - Total Distance above 1, which means over-moving;
   - English-order bias, which is our own finding.

   No paper trains text-to-sign against a back-translation reward with RL and reports reward hacking. That gap is
   open (section 4).
5. **For the next two weeks (section 5)** I rank seven moves that fit the current architecture and one that is
   structural, deferred. In order:
   1. A second, independent back-translator plus collapse diagnostics.
   2. Sentence-level joint draw selection by dynamic programming with a boundary cost.
   3. Durations learned from continuous signing, feeding W5.
   4. Continuous-form exemplars as a reranking reference.
   5. A word-level contrastive selector.
   6. An LLM ASL-order plan arm for the planned rater pilot.
   7. Hand re-estimation with HaMeR, to measure only.
   8. Deferred: retokenising at 4× with retrieval-conditioned parallel decoding.

## 1. Who reports what (Question 1)

### 1a. ASL / How2Sign text-to-sign systems

BT = back-translation. "GT row" = the paper scores real (ground-truth) poses with the same back-translator.

| System (venue) | How2Sign BLEU-4 (BLEU-1) generated | GT row with same BT | Back-translator | Gloss / GT timing at test | Representation | Code / weights / licence |
|---|---|---|---|---|---|---|
| **Neural Sign Actors**, Baltatzis et al., CVPR 2024, [arXiv 2312.02702](https://arxiv.org/abs/2312.02702) | **13.12** (41.31); ROUGE 47.55 [V] | **none** [V] | "Transformer-based" SLT trained on curated How2Sign, no details [V] | text (CLIP); GT length not stated [V] | SMPL-X, diffusion with anatomical GNN | project page only; no licence stated [V] |
| **SOKE** "Signs as Tokens", Zuo et al., ICCV 2025, [arXiv 2411.17799](https://arxiv.org/abs/2411.17799) | **14.48** [V] (BLEU-4 only); CSL-Daily 11.30; PHOENIX14T 11.87 | none [V] | "follows NSA", not described [V] | text, no gloss; EOS-stopped, no GT length [V] | SMPL-X upper body + hands; 3 VQ-VAEs (body 96, each hand 192 codes); mBART-large AR, multi-head decoding; retrieval of dictionary signs as **conditioning** | [github 2000ZRL/SOKE](https://github.com/2000ZRL/SOKE): **CC BY-NC-ND 4.0** (license.txt); tokenizer checkpoint + How2Sign SMPL-X fits linked [V] |
| **SignLLM**, Fang et al., ICCV-W 2025, [arXiv 2405.10718](https://arxiv.org/abs/2405.10718) | 13.06–15.03 test (Super-M 15.03, BLEU-1 46.17); dev up to 20.09 [V] | none; BT itself scores "22.3–27.6" BLEU-4 on Prompt2Sign pose data [V] | Sign Language Transformers (Camgoz 2020) trained on Prompt2Sign [V] | text; GT length not stated [V] | Prompt2Sign compressed 2D keypoints | [github SignLLM/Prompt2Sign](https://github.com/SignLLM/Prompt2Sign): no SPDX licence; code was "coming soon" [S]; How2Sign-derived data inherits CC BY-NC 4.0 |
| **Stable Signer**, [arXiv 2512.04048](https://arxiv.org/abs/2512.04048) | 15.67 (Table 1) **or** 21.03 (Table 3, "final video") test [V] | none [V] | not named [V] | text → **gloss** (SLUL, from Prompt2Sign gloss), then MoE retrieval of poses [V] | keypoints → video diffusion | project page only [V]. **Internally inconsistent** (8 issues listed by the reader, e.g. wrong % gains, dataset mismatch) |
| **HybridSign**, ACL 2026 ([ACL](https://aclanthology.org/2026.acl-long.31.pdf)), [arXiv 2507.09105](https://arxiv.org/abs/2507.09105) | **6.48** (30.12); dev 6.92 [V] | **8.03** (34.01) [V] | pre-trained SLT (Camgoz 2020b) [V] | text; 60-frame protocol; gloss use not stated [V] | 2D keypoints, 3 experts (face/body/hands) | none stated [V] |
| **Sign-IDD** (AAAI 2025) as HybridSign's baseline | 6.06 (28.90) [V, in HybridSign] | 8.03 | same | gloss-to-pose originally ([arXiv 2412.13609](https://arxiv.org/abs/2412.13609)) | 4D bone representation | [github NaVi-start/Sign-IDD](https://github.com/NaVi-start/Sign-IDD) **MIT** [V] |
| **Text2SignDiff**, [arXiv 2509.10845](https://arxiv.org/abs/2509.10845) | **5.68** (17.91) [V] | **9.93** (28.37) [V] | SLT, Camgoz 2020 [V] | text, gloss-free; EOS frame, 256-frame cap [V] | keypoints, latent diffusion + contrastive aligner | none stated [V] |
| **MS2SL**, ACL Findings 2024, [arXiv 2407.12842](https://arxiv.org/abs/2407.12842) | **4.26** (14.67) [V] | **10.89** (22.38) [V] | SLT, Camgoz 2020 [V] | text/audio; GT length not stated [V] | keypoints, diffusion | project page only [V] |
| **SignFLIP**, EMNLP Findings 2026, [arXiv 2609.35225](https://arxiv.org/abs/2609.35225) | **7.10** (BLEU-1 not given) vs Teach Me Sign 3.95, PT 1.63 [V] | none; human 1–5: GT 3.48, SignFLIP 1.69 [V] | "follows Saunders 2020", not specified [V] | text; MLP length predictor [V] | 2D RTMPose keypoints; pretraining on YouTube-ASL (~610K pairs) + CSL-News [V] | none stated [V] |
| **M3T**, Surrey, [arXiv 2603.23617](https://arxiv.org/abs/2603.23617) | **1.72** (ROUGE 13.15) [V] | **2.04** [V] | one SLT trained on GT 3DMM params, shared across methods [V] | text; EOS on any stream, greedy [V] | SMPL-X(+FLAME face), FSQ per modality, 4× downsampling, AR LM + auxiliary translation | code promised; paper CC BY-NC-SA [V] |
| **SignSparK**, ECCV 2026, [arXiv 2603.10446](https://arxiv.org/abs/2603.10446) | Text-to-pose: **no BT** ("evaluation model publicly unavailable") [V]. Keyframe-to-pose: 2.99 vs SLERP 2.78 [V] | **3.37** [V] | SL-Transformer [V]; later released as [SignSparK_BT](https://huggingface.co/LionelLow/SignSparK_BT): How2Sign GT **3.53** BLEU-4 / 23.07 BLEU-1 [V] | keyframes from FAST segmentation (GT in KF2P), text via M-CLIP [V] | SMPL-X + MANO + FLAME (6D rot), conditional flow matching | [github JianHe0628/SignSparK](https://github.com/JianHe0628/SignSparK) **Apache-2.0**; checkpoints (HF licence "other"); BT checkpoints **Apache-2.0**; reoptimised How2Sign data on HF [V] |
| **MaDiS**, Imperial, [arXiv 2601.19577](https://arxiv.org/abs/2601.19577) | no BT (argues BT is flawed); SiBLEU-4 body/hands 4.41/3.46 vs SOKE 2.57/1.97; SiCLIP R@1 34.27 vs 18.48 [V] | n/a | n/a | text; 100 tokens = 400 frames [V] | per-part tokens, masked diffusion LM (Qwen3-0.6B) | "will be released" [V] |
| **SEEL**, Zuo et al., [arXiv 2611.33588](https://arxiv.org/abs/2611.33588) | no BT; How2Sign DTW-JPE all 10.93 vs SOKE 14.98, SiCLIP R@1 36.05 [V] | n/a | n/a | text | end-to-end tokenizer + LM | "will be released" [V] |
| **MV-Sign**, WACV 2027, [arXiv 2611.07811](https://arxiv.org/abs/2611.07811) | no BT (judged unreliable); DTW-PA body/hands 4.58/1.86 vs SOKE 6.82/2.35 [V] | n/a | n/a | text → pseudo-gloss (GPT-5.2) + keyframe retrieval [V] | multi-view curated 3D (AiOS + WiLoR + side view) | [github ronggong000/MV-Sign](https://github.com/ronggong000/MV-Sign), no licence detected [V] |
| SignDiff (2308.16082) | 12.85 test / 17.19 dev [S: from SignLLM's table] | none | [U] | [U] | pose → SD-1.5 video | [U] |
| SemRAG [arXiv 2611.18189](https://arxiv.org/abs/2611.18189), SIGNTOK [arXiv 2611.23944](https://arxiv.org/abs/2611.23944), SignGPT [arXiv 2609.21709](https://arxiv.org/abs/2609.21709), Orlando [arXiv 2612.31740](https://arxiv.org/abs/2612.31740), SignMask (ACM TOMM 22, [doi 10.1145/3776750](https://doi.org/10.1145/3776750)) | numbers not on abstract pages [U] | | | Orlando takes a **timed gloss** sequence [V abstract] | | Orlando: code and weights on project page [V abstract]; licence [U] |

### 1b. How2Sign ground truth under different back-translators (BLEU-4)

M3T 2.04 · Conditional Collapse "≈2.5" (own BT, best ≈1.22–1.24) · SignSparK 3.37 · SignSparK_BT release 3.53 ·
**ours: v1 4.49 (two-camera) / 2.85 (one-camera)** · HybridSign 8.03 · Text2SignDiff 9.93 · MS2SL 10.89. Sources in 1a
and [arXiv 2606.01643](https://arxiv.org/abs/2606.01643). For scale, the best published **sign-to-text** How2Sign
systems need roughly 11k hours of pretraining to reach about 12 BLEU (Uthus et al., cited in 2606.01643 [V]). Without
pretraining they score about 1.2. A How2Sign-trained back-translator that reads ground truth at 10 or more, or
generated output at 13 to 21, is therefore implausible without large pretraining, and none is described. Treat the
13–21 headline numbers as **not comparable and unverified**.

### 1c. PHOENIX14T for comparison (BLEU-4, test)

| System | Generated | GT row | Input | Source |
|---|---|---|---|---|
| SignRR (retrieve + refine, part-aware RVQ) | **10.96** (B1 28.78) | 13.43 | **gloss** (predicted length) | [arXiv 2608.28568](https://arxiv.org/abs/2608.28568) [V] |
| G2P-DDM (as listed by SignRR / own paper) | 10.78 / 7.50 | | gloss | conflict across papers [V] |
| SOKE | 11.87 | none | text | [V] |
| T2S-GPT (dynamic VQ + duration) | 11.87 (B1 33.16) | 14.34 | text | [arXiv 2406.07119](https://arxiv.org/abs/2406.07119) [V] |
| Text2SignDiff | 11.23 | 19.45 | text | [V] |
| DARSLP+KL (articulator-disentangled latents) | 11.07 (B1 33.17) | 12.81 | text | [arXiv 2504.06610](https://arxiv.org/abs/2504.06610) [V] |
| HybridSign | 10.03 | 11.93 | text | [V] |
| M3T w/ SLT | 10.58 | 11.84 | text | [V] |
| Sign Stitching T2P, continuous dictionary | 6.67 (B1 25.14) | — | text → predicted gloss | [arXiv 2405.07663](https://arxiv.org/abs/2405.07663) [V] |
| Spoken2Sign (dictionary + connector, 3D avatar) | 25.46 | — | text → gloss | [arXiv 2401.04730](https://arxiv.org/abs/2401.04730), ECCV 2024; strong BT on avatar renders, not comparable [V] |
| SLRTP 2025 challenge winner (retrieval) | 12.06 (B1 34.85) | 12.78 | text → gloss (XLM-R) | [arXiv 2508.06951](https://arxiv.org/abs/2508.06951) [V] |

On PHOENIX14T the best systems reach about 75–90% of the ground-truth BLEU-4 under their own back-translator. On How2Sign
the honest ratios are lower: HybridSign 81%, Text2SignDiff 57%, MS2SL 39%, M3T 84%, SignSparK keyframe-to-pose 89% with
ground-truth keyframes. Our ratio, generated over real, is 2.40 / 4.49 = 53%, but that counts blank's 2.0 floor. The
"above blank" ratio is 0.40 / 2.49 = 16%. **No paper reports a blank or mean-pose row.** That omission alone makes
their ratios look better than ours.

## 2. Techniques with the largest measured gains (Question 2)

| Technique | Ablation numbers (same paper, same BT) | Fit to us |
|---|---|---|
| **Temporal compression of tokens / dynamic-length codes** | T2S-GPT, PHOENIX14T: fixed-rate VQ (×4) 8.39 → dynamic DVQ 11.87 BLEU-4 (+3.48) [V]. All 2025–26 token systems (SOKE, M3T, MaDiS, SignRR) downsample 4× [V] | Structural: we run 24 fps × 32 codes. Our earlier pooling test kept 54% of above-blank content (NEXT_PHASE_PLAN line 4979) |
| **Per-part tokenizers** | SOKE How2Sign DTW-PA body/hand: whole-body 9.49/3.56 → body+hands 7.99/3.13 → body+L+R 6.82/2.35 [V]. HybridSign BLEU-4: 1 expert 5.14 → 4 experts 6.03 → 3 experts (hands joint) **6.48** [V]. DARSLP PHOENIX dev: entangled 80-d 6.13 → disentangled ≈7.25–7.54 [V] | **Already have** part-wise RVQ. HybridSign's evidence: model the two hands **jointly** rather than as independent streams |
| **Retrieval of real signs (as output or as conditioning)** | Sign Stitching: isolated → continuous dictionary 3.12 → **6.67** BLEU-4 (T2P, PHOENIX) [V]; users preferred stitching over PT 87.5% [V]. SignRR: retrieval-only (DP) 8.31 → +latent refine **10.96** [V]. SOKE: retrieval as conditioning, avg DTW-PA 4.17 → 3.34 (−20%) How2Sign [V]. SLRTP 2025: retrieval system won, best BLEU-1 on both test sets [V]. MV-Sign: retrieval effect small and non-monotonic (4.49 → 4.52 body) [V] | Partly: our words are generated, then stitched. Continuous-form exemplars can be a reranking reference without retraining (move 4). Our own caution: stitched real **isolated** clips read 3.32 on the parent, above real, because of English-order bias |
| **Contrastive text–motion alignment** | Text2SignDiff: without aligner pretraining, How2Sign 3.29 → with it **5.68** BLEU-4; PHOENIX 8.32 → 11.23 [V]. MS2SL embedding-consistency: 3.76 → 4.26 [V]. SIGNTOK: word-level alignment beats sentence-level "on every benchmark"; cross-signer same-sentence NN 2% → 82% on CSL-Daily [V abstract]. MaDiS SiCLIP How2Sign R@1 9.27 → 41.33 with decoupled encoders + fine-grained loss [V] | Fits as an extra **selector** (move 5) |
| **Duration modelling** | T2S-GPT: Duration-Transformer vs FC layer 9.39 → **11.87** BLEU-4 [V]. BRAID: without the gloss duration predictor, DTW-MPJPE 0.0653 → 0.0701; without the sentence duration predictor, length ratio 1.02 → 0.47 [V]. SignRR: predicted length beat GT length on BLEU-4 (10.96 vs 10.28) [V] | Fits (move 3). Our sentence-length lever was a NO-GO (tempo artefact); the open problem is the core/join split (W5: 2.00× real wrist) |
| **Auxiliary translation (sign→text) loss on the generator** | M3T How2Sign BLEU-4 1.58 → 1.72, CSL 4.74 → 5.80 [V]. T2S-GPT also uses one [V]. SignFLIP SLT stage: DTW −16% [V] | Needs retraining; small on How2Sign |
| **Training the tokenizer and generator end to end** | SEEL, CSL-Daily: two-stage 13.81 → 10.86 DTW, SiCLIP 31.49 → 41.84; added to SOKE: 25.05 → 39.27 R@1 [V] | Structural |
| **Large-scale pretraining** | SignFLIP: pretraining + SLT improve generation DTW 11% / 16% (CSL) [V]. SignSparK: released checkpoints trained on "15× more data" (How2Sign, CSL-Daily, BOBSL, CSL-News) [V README]. **Conditional Collapse v2: faithfulness follows test-sentence coverage, not corpus size; How2Sign "collapses at every scale"** [V abstract]. Doubling How2Sign 13K → 26K didn't fix faithfulness [V] | Data scale alone is not a proven lever for open-domain How2Sign |
| **Data quality (3D fitting, hands)** | MV-Sign: SOKE retrained on multi-view curated H2S-MV3D: DTW-PA body 6.82 → 4.58 (training data and evaluation confounded) [V]. SignAvatars hand annotation PA-MPJPE 5.8 vs 23.9 for Motion-X [V] | Our one-camera hands are a known weakness (move 7) |
| **Pose representation** | Quaternion + geodesic vs xyz: MBAE −3% but MJE +7%, PCK −12%; gloss-contrastive PCK +16% [V, [arXiv 2508.14574](https://arxiv.org/abs/2508.14574)]. FSQ vs VQ: reconstruction −14%, codebook usage 67–79% → 96–99% (M3T) [V] | Minor |
| **RL loss** | SignLLM: MSE 9.27 → RL loss 13.26 → +PLC 14.13 test BLEU-4 (How2Sign-derived, own BT) [V]; mechanism not a BT reward; dev BLEU-1 inconsistent between its own tables [V] | Unreliable evidence |
| **Text → gloss intermediate** | Stable Signer: T5 base → +SLUL 12.99 → 17.09 test BLEU-4 [V] (inconsistent paper). Beyond BLEU: on PHOENIX the gloss-supervised SLT system leads gloss-free ones by 9.3 points on a QA metric that BLEU-4 does not show [V abstract, [arXiv 2609.03734](https://arxiv.org/abs/2609.03734)]. CHI 2025 ASL: GPT-4o few-shot English → ASL gloss BLEU-4 **0.276** (prior 0.191) [V] | Owner prefers no gloss path; see move 6 |

## 3. Transitions, co-articulation and duration (Question 3)

| Method | Mechanism | Numbers |
|---|---|---|
| **Sign Stitching** (Walsh et al. 2024) | crop rest frames by wrist travel; resample each sign to its **predicted duration**; number of transition frames chosen so velocity stays between the end velocity of one sign and the start of the next; linear fill; 4th-order Butterworth low-pass at a **predicted cutoff** | 100% of users said the filter improved realism; 37.5% had no preference on resampling [V] |
| **Spoken2Sign connector** (ECCV 2024) | 4-layer MLP predicts co-articulation **length** from boundary joints of the two signs; trained on CTC-blank segments of continuous signing | mean L1 error in frames: fixed 4 frames 1.83 → connector **1.04** [V] |
| **SignRR** (2026) | DP choice of one segment per gloss: cost = boundary pose + velocity distance (α 1.0) + segment quality (β 0.5); latent RVQ refinement of the **whole** sequence; MLP length offset | retrieval-only 8.31 → refined 10.96 BLEU-4; random choice + refine BLEU-1 28.23 vs DP 28.78 [V] |
| **Sign-D2C** (CVPR 2025) | diffusion in-betweening, trained by masking spans of continuous video; initialised from **linear interpolation** | PHOENIX 20→10: B1 22.36 vs 9.85 (VQ-GCDM); linear-pad init beats front/back padding [V] |
| **BRAID** (2026, ASL: ASLLRP + web dictionaries) | inpainting diffusion transformer refines each gloss **pair** boundary after duration alignment; sentence duration plan + cosine fusion | sentence DTW-MPJPE linear 0.1020 → 0.0757; length ratio 1.63 → 1.02; SignConnector and SignD2C ≈ linear [V] |
| **SignSparK keyframe-to-pose** | flow matching between onset/mid/offset keyframes from FAST segmentation | How2Sign BT-4: GT 3.37, SLERP 2.78, SignSparK 2.99 (+0.21); DTW-PA body 4.18 → 2.11 [V] |
| **CHI 2025 ASL pipeline** (Zhang et al., [doi 10.1145/3706598.3713855](https://dl.acm.org/doi/10.1145/3706598.3713855)) | motion matching: choose sign **variants** minimising end-to-start keypoint distance ("economy of motion"); trim with ASLLRP annotations; speed up fingerspelling | DHH raters: naturalness ≥ neutral 34.5% vs 71.1% for retargeted real ASLLRP; fingerspelling joins noted as a problem [V] |
| **Motion is the Choreographer** ([arXiv 2508.04049](https://arxiv.org/abs/2508.04049)) | diffusion transitions over a lexicon from continuous video | PHOENIX T2P B4 9.11 vs 8.47 (SignAligner); ROUGE lower [V] |
| **LLM-guided video stitching for SLT augmentation** ([arXiv 2606.11925](https://arxiv.org/abs/2606.11925)) | CTC-aligned per-gloss clips, LLM sentences | +2.92 BLEU-4 for SLT; **optimising transitions for smoothness hurt** [V abstract] |
| End-of-sequence duration (SOKE, M3T, Text2SignDiff, MaDiS) | EOS token or frame; no explicit duration | — |

**Reading for us.** Learned transitions reliably cut joint error by 20–40%. On a back-translator they add at most
about 0.2 BLEU-4 on How2Sign. That is consistent with our local measurement: a learned prototype cut wrist error 41% on
ASLLRP val but **lowered** v1 likelihood on the composition, by −0.057 nats. The literature's stronger levers sit
elsewhere:
- **duration** (T2S-GPT +2.48);
- **using continuous-signing segments rather than citation forms** (3.12 → 6.67);
- **choosing among candidates with a boundary cost** (SignRR DP; CHI economy of motion).

## 4. Evaluation pitfalls (Question 4)

1. **Back-translator dependence.** Ground-truth BLEU-4 on How2Sign varies 5× across papers (1b). SignSparK_BT's card
   warns that "the language model can produce fluent sentences from poor poses" and recommends reporting the relative
   drop from ground truth [V]. MV-Sign, MaDiS and SEEL drop back-translation entirely [V].
2. **Template output and conditional collapse.** In [arXiv 2606.01643](https://arxiv.org/abs/2606.01643) the How2Sign
   back-translator emits input-independent template phrases; its non-zero BLEU comes from short n-gram overlap with
   high-frequency How2Sign vocabulary [V]. FID ranged 1.91–151 while faithfulness stayed failed (ρ_faith 0.89–1.00),
   and FID did not track faithfulness. Proposed checks: ρ_cond, ρ_div, ρ_faith on a released frozen motion
   autoencoder [V].
3. **Ground-truth leaks in public code.** The Progressive Transformers repository overwrites the predicted counter
   with the GT counter, sets output length to GT length, and selects models by GT-aligned DTW [V, 2606.01643]. With
   the leaks off, all 632 PHOENIX test samples ran to the 300-frame cap [V]. Our "true length vs predicted timing"
   finding (−0.3 to −0.4 BLEU) is the same effect.
4. **Fast motion and under-articulation.** SLRTP 2025 introduced **Total Distance**, hand travel relative to GT:
   - the PT baseline scored 0.32, regression to the mean;
   - the winner scored **1.185–1.631**, over-moving;
   - DTW-MJE "favoured less articulated or longer sequences";
   - a 2.46× length excess sank one team on PHOENIX [V].

   Our 2.00× wrist speed is the same failure as the winner's, only larger. Back-translation did not penalise the
   winner for it.
5. **Gloss leakage / GT conditioning.** Many PHOENIX results are gloss-to-pose with GT gloss: SignRR, G2P-DDM,
   Sign-IDD originally. Keyframe-to-pose uses GT keyframes. Orlando takes a timed gloss sequence. None of these are
   text-to-sign comparable.
6. **BLEU-4 near zero / noise.** On the BSL Corpus and mDGS, even stitching scores BLEU-4 0.2–0.4 [V, 2405.07663].
   On PHOENIX, five gloss-free SLT systems are "within noise" of each other on a content QA metric [V, 2609.03734].
   BackTranslation2.0 (ECCV 2026, [arXiv 2606.28673](https://arxiv.org/abs/2606.28673)) scores grammar, phonology,
   fluency and fidelity separately; correlation figures are not in the abstract [U].
7. **Order bias (ours).** A caption-trained back-translator rewards English-order word clips: stitched real word clips
   read 3.32 against 3.30 for composition, above real signing, and shuffling removed the lead (NEXT_PHASE_PLAN, 11-02).
   No paper tests this. It means **any ASL-order change will look worse on BLEU** and must be judged by raters.
8. **Reward hacking with BT-guided training.** I found **no** text-to-sign paper that optimises a back-translation
   reward with RL or GRPO. GRPO with BLEU/ROUGE rewards exists only for sign→text (RVLF,
   [arXiv 2512.07273](https://arxiv.org/abs/2512.07273)). Round-trip RL exists for text MT
   ([arXiv 2601.12535](https://arxiv.org/abs/2601.12535)). Given items 2, 4 and 7, a BT reward on How2Sign would very
   likely be gamed through template n-grams and motion energy. Reranking by the evaluation instrument is the mild form
   of the same problem.

## 5. Ranked moves for the next two weeks (Question 5)

Costs assume L40S at about $1/h, as in recent rounds. "Gain" is my translation of the cited evidence to our metric. All
gains are **uncertain**, and none of the cited ablations used our instrument or protocol. Every move respects the
evidence-before-training rule and the How2Sign hygiene rule: train-side reads only from signers c02/c04, never
c01/c03/c05.

| # | Move | Evidence → expected gain | Effort | GPU | Licence / data blockers | Fits current architecture? |
|---|---|---|---|---|---|---|
| **1** | **Second, independent instrument + collapse diagnostics.** Add [SignSparK_BT How2Sign](https://huggingface.co/LionelLow/SignSparK_BT) (Apache-2.0; GT 3.53 BLEU-4 on their fits) as a second back-translator. Our states need retargeting to its 240-d SMPL body + MANO hand features (6D). Add ρ_faith/ρ_div from 2606.01643, SLRTP Total Distance, and the relative drop from GT. Validate first on our real D20 states: real ≫ blank ≈ shuffled. | No BLEU gain. It guards against adopting instrument artefacts (pitfalls 1, 2, 7). Per the instrument-skepticism rule it should precede the moves below. | 3–4 eng-days (retarget is the risk) | ≈$0–5 (CPU inference) | BT trained on How2Sign (CC BY-NC 4.0): research use only. SMPL-X/MANO model licences (non-commercial) | Yes, evaluation only |
| **2** | **Sentence-level joint draw selection (Viterbi/DP).** Over the 16 draws per word, choose the path that maximises recogniser score + consensus (lever 2) − λ·boundary cost (end/start pose and velocity, SignRR α=1, β=0.5). Fit λ on a split, never on D20 outcomes. | SignRR DP vs random: +0.55 BLEU-1 after refinement; CHI economy of motion; our lever-3 slope −0.009 nats per SD of join discontinuity. Expect +0.0–0.2 BLEU and slightly **lower** wrist speed (shorter joins). | 2–3 days | $0; CPU over stored draws, re-read ≈$10–20 | none | Yes, zero training |
| **3** | **Durations from continuous signing, feeding W5.** Segment c02/c04 How2Sign-train and YouTube-ASL continuous signing into word spans, using our recogniser's spotting or caption alignment; FAST needs WiLoR features. Learn (a) per-word core duration in context and (b) join length as a function of boundary distance and velocity (Spoken2Sign connector; Walsh velocity rule). Replace the fixed 38% join share and the sign-fitted core timing. | T2S-GPT duration +2.48 BLEU-4 (PHOENIX); connector L1 1.83 → 1.04 frames; SLRTP length and over-motion lessons. Targets the release-bar wrist item: W5's best motion-only variants reach 1.37–1.65×, and this attacks the 52% squeeze share directly. BLEU: neutral to +0.2; wrist toward 1.0–1.3× (uncertain). | 3–4 days | $5–15 (segmentation on a pod) | WiLoR is CC BY-NC-ND (use our own spotter instead); YouTube-ASL research-only | Yes (planner timing) |
| **4** | **Continuous-form exemplars as a reranking reference.** From move 3's segments, keep 1–5 in-context exemplars per vocabulary word (other signers, never the target clip). Score each draw by DTW distance to them, alongside the recogniser. Keep them as a "real continuous word" oracle arm too. | Continuous vs isolated dictionary 3.12 → 6.67 BLEU-4 (Walsh); retrieval conditioning −20% DTW (SOKE); retrieval won SLRTP 2025. As a selector only: +0.1–0.3 BLEU at best. The exemplars run at natural tempo, which may also pull wrist speed down. | 3 days after move 3 | $5–10 | leakage control: exemplars only from c02/c04 + YouTube-ASL; the English-order bias inflates any stitched-real arm | Yes |
| **5** | **Word-level contrastive text↔motion encoder as a second selector.** Train a small encoder pair on isolated datasets plus move-3 segments (SIGNTOK: word-level > sentence-level; MaDiS SiCLIP recipe: decoupled encoders + fine-grained loss). Ensemble it with recogniser v3d for best-of-16. | Aligner pretraining +2.39 BLEU-4 How2Sign (Text2SignDiff); MS2SL +0.50. As a selector: +0.1–0.2 BLEU, and less dependence on one recogniser's quirks | 3–4 days | $10–20 | same data licences as now (research-only) | Yes |
| **6** | **LLM ASL-order plan arm, for the already planned 60-sentence / 8-rater word-order pilot.** Prompt few-shot with ASLLRP train pairs; reorder only (topic-comment, wh-final, drop articles/copula); same vocabulary, so it is not a gloss pipeline. Grammar-rule prompts did not help in CHI 2025. | GPT-4o English → ASL gloss BLEU-4 0.276 with ASLLRP in-context examples; DHH raters judged meaning **better** with LLM glosses than with ASLLRP annotation glosses (z = 2.73); NMMs raised acceptability without a significant translation difference [V]. **BT BLEU will drop** (pitfall 7); only raters decide. | 2–3 days | $0 (API ≈ $5–20) | ASLLRP terms; LLM API terms; owner's no-gloss preference respected because words and models stay unchanged | Yes, planner only |
| **7** | **Hand re-estimation, measure only (W3).** Run HaMeR (MIT code; MANO licence) on vocabulary training clips. Measure agreement with W2(a)'s two-view fingers before any retokenisation. | SignAvatars hands PA-MPJPE 5.8 vs 23.9; MV-Sign curated multi-view data, DTW −33% body / −21% hands (confounded). No BLEU until retrain. | 3 days | $20–40 | MANO registration (owner); prefer HaMeR to WiLoR (CC BY-NC-ND) | Data only; the retrain comes later |
| 8 (defer) | **Structural:** retokenise at 4× with jointly modelled hands. Use parallel or masked decoding (SOKE multi-head, MaDiS) or a SEEL-style end-to-end tokenizer, with retrieval-conditioned inputs (SOKE). | Largest literature gains (T2S-GPT +3.5; SOKE/SEEL/MaDiS DTW −20–30%). But Conditional Collapse says How2Sign open-domain faithfulness is coverage-limited. Owner rule: only with strong evidence. | 3–5 weeks | $80–150 | all the current research-only licences carry over | No |

**Not recommended now:**
- **RL against a back-translation reward** (pitfall 8).
- **More learned-transition training**: our own local NO-GO stands until W5 un-squeezes the cores, which is also the
  literature's reading.
- **Chasing FID or DTW**: neither tracks faithfulness on How2Sign.
- **Adopting published How2Sign BLEU numbers as targets**: see 1b.

## 6. What I could not verify

- **How2Sign BT protocol or model details** for NSA, SOKE, SignLLM, Stable Signer and SignFLIP: not described in
  their papers. No GT row is given in any of them.
- **SignDiff numbers**: seen only in SignLLM's table.
- **SemRAG, SIGNTOK, SignGPT, Orlando, SignMask, DiscoSign**: no numbers on the abstract pages I could read.
- **BackTranslation2.0 correlations**: not in the abstract.
- **Which dictionary SOKE retrieves from for How2Sign**: not checked.
- **Unresolved conflicts**:
  - G2P-DDM: 7.50 in its own paper vs 10.78 in SignRR's table;
  - Stable Signer: 15.67 vs 21.03;
  - SignLLM: dev BLEU-1 differs between its Table 2 and Table 5.
- **SignSparK model weights**: the HF licence is "other". I did not read its terms.
- **Search coverage**: arXiv and venue pages up to 2026-12-22. Papers without an arXiv HTML version (SignPR, CVPR
  2026; SignMask) were not read in full.
