# Clean retrain stage 1c: the unobserved-frame test, bar (written before computing)

Written 2027-01-02 08:21 UTC on branch `clean-retrain-s1c-plan` (from main d615ccb), before any of the test below was
computed. Mac CPU only: no pod, no training. The test is report-only for planning. Its bar decides whether the cause
named in `reports/clean_retrain_stage2_result.md` counts as confirmed, and which fix the plan should lead with.

## Material

- **W60:** the 60 pinned words (`reports/clean_retrain_s2_c1c2_words.json`), one clip each. Each is the first clean-mix
  train record of the label, as `exposure_diagnostic.py` picks it.
- **R300:** 300 ASLLVD / RIT train clips of the clean mix, the 300 with the smallest SHA-256(`s1c-test|` + sign).
  Served as the prior's dataset serves them: 24 fps, conformed to How2Sign.
- **Tokenizers:**
  - T-c′, its weights as embedded in the stage-2 leg-1 checkpoint (identical to `1e0b9e6b…`), with the refitted gains;
  - d2, as embedded in L11c step 20000, with gains `1437b965…`.
  - Post-processing is `make_post(gains)`, as generation and the exposure read apply it.
- **Reader:** recogniser v2, top-5 of the clip's label (`exposure_diagnostic`'s reading).

## Forms, per clip and tokenizer (all decoded "every frame valid", as generation decodes)

| Form | What it is |
|---|---|
| F0 `recon_full` | encode the real clip (the tokenizer input convention: unobserved cells set to the neutral value), quantise, decode. **Control:** on W60 it must reproduce the stored exposure reads, 0.6333 (T-c′) and 0.9167 (d2), within one word (±0.017) |
| F1 oracle post-decode fill | F0's decoded unit vectors, with every cell the real clip did not observe replaced by linear interpolation along time between the nearest observed frames of that column, held at the ends |
| F2 input fill | the real clip's unobserved cells filled the same way **before** encoding (instead of the neutral value), then encode, quantise, decode |
| F3 detector fill (no oracle) | F0's decoded frames whose hand-part unit vector lies within ε of the neutral hand are replaced as in F1, per hand. ε is the 1st percentile of the distance to neutral over the real clips' **observed** hand frames in R300. This uses no knowledge of the real clip |

## Measurements (report)

- Per tokenizer and hand, on unobserved frames:
  - RMS distance of the decoded unit vectors from the neutral value;
  - RMS distance from the interpolation of the real clip's observed neighbours.
- How often hands are unobserved in the clean mix's ASLLVD / RIT train clips: the share of frames, and the span lengths.
- F3's detection rate on free runs of the stage-2 leg-1 prior (step 20000) and of W14b, for W60's words (one sample,
  the exposure seeds): how often generated hands sit at neutral.

## Bar

- **The cause counts as confirmed** if, on W60, F1 or F2 closes **at least 75%** of T-c′'s gap to d2's F0:
  (top5_T(form) − 0.6333) / (0.9167 − 0.6333) ≥ 0.75. In addition, d2's same form must stay within 0.05 of its own F0,
  and the same ordering must hold on R300 (report).
- **An inference-time fix (option b) counts as sufficient to plan around without a retrain** if F3 closes at least 75%
  of the gap on W60 **and** at least 60% on R300. Otherwise the plan leads with the fill-trained retrain (option a).
- The control (F0 reproduction) failing voids the test.
