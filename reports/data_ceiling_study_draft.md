# Data-ceiling study (DRAFT, read-only, 2026-12-22 UTC)

Question: would retraining on two-camera (triangulated) motion raise the generator's quality ceiling? Nothing was trained, launched or committed. R2 was listed and small JSON objects read (manifests, run.json, two-view reports); no state, score or banned prefix was opened. Scratch: `/private/tmp/claude-501/s/211360666117/scratchpad/dc/`.

**Verdict.** The premise is half wrong. The generator already trains on two-camera How2Sign. The tokenizer reconstructs two-camera motion well. The back-translator v1 was itself fine-tuned on two-camera How2Sign, and that fine-tune explains most of the 4.49 against 2.85 gap. What is truly one-camera is the **word material** that composition is made of, and no two-camera word data exists. One cheap probe (section 4, about $5–10) can settle whether any data-path change can lift generated output on instruments other than v1. No generator retrain is justified before it runs.

## 1. What trained each model

| Model | Training data (evidence) | Keypoint source |
|---|---|---|
| **d2** tokenizer, `training-runs/tokens-rvq-d0b-r3d-d2` step 5000 | `round3c-mixed-v1` (sha 004bf659), 124,421 train records; `--corpus-weight how2sign-two-view-text-v1=2`; `--conform-to-corpus how2sign-two-view-text-v1`; init s8 (same mix, unweighted). Source: R2 `run.json`, `reports/release_licence_audit.md:84` | YouTube-ASL 99,918 clips, **68.0% of weighted frames**: one camera (MediaPipe Tasks + swing IK). **How2Sign 18,289 clips (33.9 h), 29.7% of frames: two-camera** (`derived/full-v1/how2sign-two-view-v1/states/`). ASLLVD (cam1) 1.5% and ASLLRP (cam1) 0.9%: one camera |
| **W14b** prior, step 30000 | `round14b-mixed-v1` (710a3941), 157,458 train records; weights ASLLVD/RIT/WLASL 3, Sem-Lex 2; warm start F12 ← L11c (round10 mix). `release_licence_audit.md:80-82` | YouTube 67.6% of weighted frames, **How2Sign two-camera 14.8%**, Sem-Lex 8.8%, RIT 3.7%, ASLLVD 3.4%, WLASL 0.8%, ASLLRP 0.9%. Every isolated-word corpus is one-camera |
| **v3d** recogniser | ASL Citizen 39,253, Sem-Lex 17,562, RIT 3,924, ASLLVD 2,447, WLASL 2,297, plus d2-decoded copies (`recon_p` 0.5). `release_licence_audit.md:86` | All one camera |
| **v1** back-translator, `back-translator-kp2d-uwb-ft-v1` step 9000 | Parent `kp2d-uwb-v2`: 323,978 UWB YouTube-ASL clips (MediaPipe 2D image landmarks). Fine-tune: `train_index` = `derived/full-v1/how2sign-fk-keypoints-v1/index.json`, 19,637 train clips (36.3 h), built from `how2sign-text-manifest-v1`, whose `corpus_id` is **`how2sign-two-view-text-v1`**. Source: R2 `run.json`, index.json, `docs/NEXT_PHASE_PLAN.md:644-650` | **Two camera**, as 48-point orthographic FK projections. The list also holds val signers c01 and c05: **234 of D20's 500 clips** (`NEXT_PHASE_PLAN.md:6258`) |

The generators' How2Sign records are c02/c04 only (c02 17,945 clips, 33.37 h; c04 344, 0.54 h), so they are hygienic. v1's are not.

**Yes, v1 is trained on two-camera keypoints.** Three stored reads show that this fit, rather than lost content, drives most of the gap:
- v1's parent reads the two paths equally: 99.8% [92.6, 107.6] (`NEXT_PHASE_PLAN.md:6243-6248`).
- The same recipe fine-tuned on one-camera How2Sign (the "mirror") **reverses** the preference: mono 4.78 against two-view 3.70, +1.08 [0.32, 1.89] (`:6336-6339`).
- Better one-camera hands (SignAvatars) read 2.626 against mono's 2.653 on v1, which is 0% of the gap (W3, `NEXT_PHASE_PLAN.md:6929`).

Harsh corrections to the brief:
- **"Hands are 80% of the loss" is one of several overlapping shares.** Hand pose takes 80% of the likelihood loss, the body channel with wrist orientation 77% and fingers 62%; the shares sum well above 100% (`:6229-6237`). Arms-only is the smallest loss.
- **d2 is not capped near one camera.** Its round trip of real two-view D20 reads **4.124 BLEU and +0.188 nats**, against 4.621 and +0.234 (`reports/phase3_coverage_and_tokenizer.md:147-150`). The older "d2 caps at 3.36" mixed in a neutral fill (`NEXT_PHASE_PLAN.md:6023`) and is superseded.
- **The real one-camera evidence.** Composition already matches real monocular on v1's likelihood (0.396 against 0.395 over still, `phase3_coverage_and_tokenizer.md:30`). Its words are generated from one-camera isolated-sign corpora. On v1, composition therefore sits at the one-camera level.

## 2. What two-camera data exists, and what could be made

| Holding (R2, under `acquisition/2026-10-17-v1/`) | Content | Usable for training? |
|---|---|---|
| `derived/full-v1/how2sign-two-view-v1/states/` (24,496 objects, 7.26 GB) | 1,962 of 2,818 sessions passed the gate (two-view reports). c02 17,945 (33.37 h), c04 344 (0.54 h), c01 1,142, c03 1,627, c05 327, c00 92, `heldout_official` 3,019 | **c02/c04 only: 18,289 clips, 33.9 h**, already in every generator mix. **c02 is just two signers (5 and 8)** and c04 is signer 4 (fold-plan `components`) |
| `derived/full-v1/how2sign-sapiens-{front,side}-v1/` (63,704 / 63,867 objects) and `...-side-recut-v1` (11,766 clips) | Sapiens-1B 2D for essentially every How2Sign clip, both views | Raw material for more two-view states |
| `how2sign-public/train_rgb_{front,side}_clips.zip`, `how2sign-raw/` (294 + 313 GB raw) | Videos of both views | Same signers |
| `3d-lex-v1.0-asl/` | Mocap and gloves; 611 signs pass validation; one take each; 2 performers (`reports/w1_holdings_audit.md` §1) | Benchmark (W4), too small for training |
| `asllrp-dai2-v1/` RIT pairs | 280 utterances and 199 citation tokens with a side view; sync unverified; no states (`w1_holdings_audit.md` §2) | Too small |
| SignAvatars, 2M-Flores, STEM Wiki | One camera, or held out | No |

**What could be made.** 8,915 c02/c04 clips have no two-view state: 702 c02 sessions failed the gate.
- Reasons: bone-CV not below mono (261 sessions), no sharp epipolar minimum (228), take-5 mis-cut with no re-cut applied (223), reprojection (75+).
- At c02's mean clip length that is **about 16.6 h (UNVERIFIED)**. Recovery means relaxing the strict bone-CV gate or re-cutting the 223 take-5 sessions.
- It adds **no new signers**.
- Val, test, c00, c01, c03, c05 and `heldout_official` are never read for training.

## 3. Options for two-camera-quality hands on the bulk (YouTube is one-camera)

Cost basis:
- L40S at $1.09/h.
- Headroom until about 12-24 is $0.55/h ($6 cap against $5.45 committed, per the brief, not re-verified), so **no GPU option starts before then**. The Mac CPU can.
- One D20 read draw costs about 5.9 L40S-h (W5).

| Option | Expected effect on the ceiling (evidence) | GPU-h / $ | Wall clock | Licence | Risk |
|---|---|---|---|---|---|
| **(a) Lifter**, one camera → two camera, fit on c02/c04 paired states (never built; `reports/phase3_research.md:253-266` proposes the affine version) | On v1, at most what it recovers on real mono: the gap is 0.193 nats and 1.97 BLEU. The parent says that is ≈ 0 content; the mirror says negative. **Unknown on generated output** | Probe ≈ 3–5 h, about $5–10. Post-hoc use needs no retrain. Lifted-word prior: W14b from F12 4.4 h, or the full chain 15.7 h, then an 8-draw read of 47 h: **$60–75**; 24 draws about $175 | Probe 1–2 days; retrain plus read 4–6 days after 12-24 | How2Sign and Sapiens are CC BY-NC, so the lifter is non-commercial | **Goodhart:** v1 was trained on exactly the lifter's target domain. Studio-to-ASLLVD/YouTube domain shift (the 10-30 UWB lifter failed its gate on wrists, 18.6°, and on forearm survival). Three signers. Regression damps fingers |
| **(b) Better monocular hands** (WiLoR/HaMeR/Sapiens with lifting) | W3: SignAvatars 2.626 against 2.653 on v1, 0% of the gap; finger agreement with two-view r 0.406 against 0.335; the mirror drops. **About 0 on instruments** | W7: $42–66 per 16 h of video (`NEXT_PHASE_PLAN.md:6689`), so the word corpora (about 15.7 h) cost about $50 and YouTube's 151 h about **$400–620 (linear scaling, UNVERIFIED)**, plus a retrain ($20–40) and reads ($51+) | 1–3 weeks | MANO is non-commercial and needs the owner to register | ASLLVD hands are about 54 px and WLASL hands appear on only 39–56% of frames (`w1_holdings_audit.md` §5). W3 already closed this for v1 |
| **(c) Two-view How2Sign only, then fine-tune** | Already in the mix (d2 29.7%, W14b 14.8%). How2Sign has no glosses, so it yields **no words for composition**. End-to-end on this data reads below blank (1.786 against 1.859) and collapses in the literature (`phase3_research.md:101`). **None or negative** | d2 about 2 h; prior chain about 16 h; reads $51+: **about $70** | 3–5 days | CC BY-NC (the cleanest licence) | Two signers. Throws away the vocabulary. The decoder-side variant reduces to (a) |
| **(d) Distil a video → two-view estimator** from How2Sign triangulation | Like (b), with a teacher that may only teach "v1 style"; no evidence | Training 20–60 h ($22–65, **UNVERIFIED**) plus inference as in (b): **$500+** | 2–4 weeks | CC BY-NC | The highest risk: green screen against webcam and YouTube, three signers, and Goodhart as in (a) |

**Ranking:** (a) as a probe only. Then (b) and (d) do not run unless the probe shows that content, not fit, is recoverable. (c) is dropped.

## 4. Minimal decisive experiment: "L0 path-lift probe" (report only, declared before any read)

**Question.** If generated motion is mapped into two-camera space, do readers *other than v1* find more content? Retraining on lifted data can't carry more than the lifter knows, so this bounds options (a) and (d). Done post hoc, it is also the cheapest deployment.

**Build**, by reusing existing code:
- Pairs: c02/c04 clips only, mono state `derived/how2sign-video-estimate-v1/states/<clip>.npz` → two-view state `derived/full-v1/how2sign-two-view-v1/states/<clip>.npz`. That is 18,289 pairs.
- Alignment: use the alignment in `scripts/path_read.py` and `scripts/symmetric_ft.py:548` (`c.conformed`, "two-view's frames and marks"). Verify the lag on 100 pairs; the stated MediaPipe lag is ≤ 1 frame, about 0.5.
- Lifter validation: hold out 5% of c02 *sessions*.
- Two maps:
  - **A**, per-channel affine in 6D rotation space (closed form);
  - **L**, a residual temporal conv over body and both hands (about 2 M parameters; loss on FK joints plus rotations; validity carried through).
- Compute: Mac CPU (1 BLAS thread, 4–8 h, UNVERIFIED), or about 1–2 L40S-h after 12-24.

**Read** on D20 with v1, the parent and the mirror, using the `w3_read.py` anchors (v1 real 4.493, blank 1.680; parent 0.2372; mirror 3.702/4.783 must reproduce, else void):
- **Real step (500 clips):** real two-view, real mono (nearest fill), mono→A, mono→L, blank, still.
- **Generated step:** stored A5 top10 compositions, draws 1–4 (`round20/parent-controls/composed/draw{1..4}/states/`, with their stored reads reproduced). Use the **240 non-rater sentences** (W2b's pinned set, sha 6aab1794). Forms: G, G→A, G→L.
- Also v2 spotting and wrist speed.
- About 3,400 clip-reads per instrument; about 2–4 L40S-h, or the Mac CPU (CPU and GPU agree within 1.5e-4, W2b).

**Declared outcomes** (likelihood decides; BLEU reported; paired sentence-cluster bootstrap):
1. **Real.** s = (mono→L − mono) / (two-view − mono) on v1's likelihood.
   - s < 0.25: **lifting is not learnable from states.** Close (a) and (d); (b) is already closed by W3.
   - s ≥ 1/3, the parent flat (|Δ| upper bound < 0.01) and the mirror dropping: **v1 fit.** Record that M1 on v1 is path-confounded and retrain nothing.
   - s ≥ 1/3 and the parent's lower bound > 0: **content-like.** Go to step 2.
2. **Generated.** Open the data path only if all of these hold:
   - Δv1 = G→L − G has lower bound > +0.02 nats (≈ 10% of the real gap; SE ≈ 0.007 from the per-clip SD of 0.104 at n = 240);
   - the parent's Δ lower bound is > 0;
   - v2 spotting's lower bound is > −0.02;
   - G→A gives < 50% of G→L's gain (so it is not just style).

   If it opens: adopt L as a post-map candidate under its own declared read, and consider retraining lifted words only with separate evidence. Otherwise: **the ceiling is generation and coverage, not data**.

**Cost and time:** $5–10, worst case $15 with one rerun; about 1 day to build, review and declare, and half a day to run. That fits ≤ $30 and ≤ 1 day of compute. Hygiene: training reads c02/c04 only. D20 is read as an evaluation. Nothing touches c00, test/val zips, `heldout_official`, C20, the reserve, the FLORES stacked set or rater rows (for generated forms).

**Stated limits:**
- The parent fails as a ruler for generated motion: composition reads 3.30 against real 2.13 on it (`NEXT_PHASE_PLAN.md:6470`). So a parent rise on G is necessary, not sufficient.
- Only Deaf raters can confirm content.

## Unverified numbers

- The 16.6 h of recoverable c02 data.
- Sapiens and YouTube re-extraction costs: linear scaling, no throughput record found.
- Distillation training hours.
- The lifter's CPU time.
- The end time of the $5.45/h commitment.
- The "W2b pinned set" of 240 sentences: taken from the ledger, not re-opened.
