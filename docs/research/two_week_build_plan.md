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
  one-camera copy reverses the gap). How much is real content is **not identified**: the earlier "+0.4 to +0.9 BLEU"
  was a scenario calculation that assumes equal and opposite reader biases, not an estimate or a bound (amendment below).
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

## Amendment after the external audit (2026-12-22 22:20 UTC)

An external research audit of this repository (snapshot 148ed73, U1 1629673, word bank b92b260, join 1bd2e22) was
reviewed. Adopted:

1. **Meaning before motion (new first priority).** Verified locally: the official word plan drops negation in
   contractions ("I don't have money" -> MONEY; "I can't go", "I won't go" -> GO); the audit counts 40 of 43 D20
   sentences with an n't token affected. The contractions option keeps NOT but has no scope or modality ("Why don't
   you go" becomes a negation). Build a meaning trace (negation, modality, questions, numbers and units, names,
   pronoun roles) from English to the word plan and NMM scopes, with states realized / licensed omission / uncertain /
   missing, and a guard that marks an output incomplete instead of presenting a partial translation as complete
   (`--meaning-guard`, off by default until reviewed). Negation is part of the release bar.
2. **Track 2 test changes from bulk stitching to one-slot substitution.** In a fixed real carrier sentence, replace a
   single verified sign, with controls in this order: self-cut and reinsert (editing cost), same sense from another
   instance and another signer, a matched isolated instance, the generated word, and a confusable wrong sign. This
   says which stage loses meaning. Round 20 A2 already found bulk continuous ASLLRP material lower (-0.340 BLEU), so
   bulk replacement is not repeated.
3. **Word bank v2 and an erratum.** The declared v1 run stands. Known defects: the validator loads only the ASLLRP
   continuous table, so 137 RIT clips are scored with empty truth; the window grid cannot reach IoU 0.5 on 3-frame
   signs; the location test suppresses genuine repeats; `bank_material` is called without `core_seconds`. Publish a
   retrospective erratum (same rule, corrected inputs) and fix these in v2 with new development and confirmation
   material, collection-aware joins and explicit annotation states; tier the bank (retrieval vs substitution); audit
   accepted examples with fluent reviewers before substitution use.
4. **Timing is analysed at fixed lexical density.** Generated wrist speed correlates 0.85 with selected entries per
   second; slow-down arms are compared within density strata, and later timing work optimises path length and time
   jointly (stroke and hold anchors kept).
5. **Measurement discipline.** U1 runs as a measurement and its label is published literally, with a separate
   interpretation. Detectable effects at 24-32 draws are about 0.10-0.12 BLEU, so hundredth-level levers are not
   funded. Blank back-translation carries clock information; report own-text minus matched-blank, not margins against
   random captions.
6. **Efficiency.** Future word caches keep every sampled code (about 17 MB per draw) so later post-processing reuses
   samples; batched sampling (about 3.5x on CPU) is a recipe change that needs its own validation; the bank's
   competitor margin gets the exact O(T+W) prefix/suffix kernel in v2.
7. **Kept frozen:** W14b and d2 for this cycle. A major retrain needs a demonstrated mechanism first (best of 16
   failing on high-value senses while real and reconstructed donors work).
8. **Logged, off the RC path:** transposed adjacency in skeleton/graph.py + models/stgcn.py, NaN in the online
   softmax with a fully masked first block, and a rounding edge case in the conformal quantile.
