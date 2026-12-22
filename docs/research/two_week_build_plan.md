# Two-week build plan (2026-12-22 to 2027-01-03)

Written 2026-12-22 19:03 UTC from three studies: `reports/gap_ledger_draft.md`, `docs/research/slp_sota_2026.md`,
`reports/data_ceiling_study_draft.md`. Replaces lever-by-lever testing as the main track (owner, 12-22).

## What the studies settled

- The realistic score is **BLEU 2.03** (official form at predicted timing, 24 fresh D20 draws), not 2.40 (true length,
  one C20 draw). Real one-camera signing reads 2.85 on D20; real two-camera 4.49.
- Generated motion already equals real one-camera signing on likelihood. Small levers (timing, gains, draw choice,
  joins, vocabulary) are worth **at most ~0.3-0.5 BLEU together**.
- **The only large headroom is the camera path** (one-camera-like output vs two-camera): +1.6 to +2.0 BLEU on v1.
  Most of it is v1's own fit (v1 was fine-tuned on two-camera How2Sign; its parent reads both paths equally; a
  one-camera copy reverses the gap). An estimated +0.4 to +0.9 BLEU may be real content. **Unmeasured.**
- Retraining the generator on two-camera data is not a two-week option (no word-level two-camera corpus).
- The literature's largest stitching gain came from **continuous-signing word instances instead of isolated citation
  signs** (3.12 to 6.67 BLEU-4, Walsh et al. 2024); our words come from isolated corpora.

## Track 1: settle the camera-path question, then build on it (decisive)

1. **U1 joint-fit instrument** (~$4-6, ~1 day): fine-tune v1's parent on How2Sign train, both paths, signers c02/c04
   only. Read D20 real on both paths plus stored generated draws. A two-camera advantage that survives on this neutral
   reader is content; one that vanishes is v1's fit.
2. **Matched-set ceiling** (~$1): real one-camera read on the sets our headline numbers use.
3. **If content:** a one-camera to two-camera mapper (U2) applied after generation, trained on paired c02/c04 train
   states; declared read on all three readers (v1, parent, one-camera mirror). Adopt only if the neutral reader rises.
   **If fit:** report it, retrain nothing, and redirect Track 1's budget to Track 2.

## Track 2: continuous-signing word bank (the foundation)

Segment continuous signing (How2Sign train c02/c04, YouTube-ASL) into word spans with caption-constrained spotting by
the pipeline recogniser v3d (never an instrument). Validate precision on ASLLRP's gloss-timed sentences. One bank feeds:
- **durations** learned in context (core length and join length), replacing the fixed 38% join share;
- **continuous-form exemplars** as a reranking reference for the 16 draws per word;
- **joint sentence-level draw selection** (the lever-3 dynamic-programming chooser, branch `lever3-join-read`);
- later, a word-level contrastive text-motion selector.
First a diagnostic: real continuous instances stitched vs real isolated words stitched, same sentences, three readers.

## Kept

- Combined test (stacked read) and the finger-filter verdict finish as declared; they set RC0's honest headline.
- Every adoption still passes a declared rule, independent review and the three-reader check.
- Not now: RL against a back-translator, more learned-transition training, FID/DTW chasing, retokenisation (structural).

## Owner items

- MANO / SMPL-X registration would allow an independent second back-translator (SignSparK_BT, Apache-2.0).
