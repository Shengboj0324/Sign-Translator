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

---

## Addendum 1 (written 2027-01-02 08:26 UTC, after round 1's W60/R300 top-5 rows printed, before anything below is computed)

**Round 1 as printed** (the full JSON follows when its free runs finish):

| Set / tokenizer | F0 | F1 | F2 | F3 |
|---|---:|---:|---:|---:|
| W60 T-c′ | 0.6167 | 0.6000 | 0.5500 | 0.6167 |
| W60 d2 | 0.9167 | 0.8833 | 0.8833 | 0.9167 |
| R300 T-c′ | 0.3633 | 0.3800 | 0.3800 | 0.3633 |
| R300 d2 | 0.5700 | 0.6000 | 0.5800 | 0.5700 |

- The F0 control reproduces within one word.
- **Filling unobserved frames closes none of the gap, so round 1's cause is not confirmed.**

**Round 1's interpolation cannot touch a channel the clip never observes.** Such a column has no observed cell, so the
interpolation leaves it as decoded. ASLLVD and RIT states have no root translation, head translation or gaze. Yet
generation decodes those channels as valid, and the exposure read's `recon_masked` (0.933 for both tokenizers) zeroes
them.

**Hypothesis 2:** T-c′ decodes the channels a word clip never observes (root translation, head translation, the two
gaze channels) into values that move the body or head, where d2 stays near neutral. Recogniser v2 then reads
displaced signing.

**Forms, same material and reader as round 1:**

| Form | What it is |
|---|---|
| F4 | F0, with every channel the real clip observes in no frame reset to its neutral value after decoding (`diffusion_targets`' neutral, all of the channel's columns). At generation this is a fixed per-channel rule, "channels the word corpora never observe", and needs no oracle |
| F5 | F4, then F1's interpolation |
| F6 (report only) | F0 with only root translation reset, to attribute |

**Also measured:** per tokenizer, the RMS of the decoded unit-vector columns of each never-observed channel against
neutral, and the same on free runs.

**Bar:**
- **Hypothesis 2 counts as confirmed** if F4 or F5 closes at least 75% of W60's gap (the stored 0.6333 to 0.9167), d2's
  F4 stays within 0.05 of its F0, and R300 orders the same way (report).
- **The inference-time fix counts as sufficient to plan around** if F4 closes at least 75% on W60 and at least 60% on
  R300, measured against R300's own d2 F0.
- **Otherwise neither cause is confirmed,** and the plan says so.

---

## Addendum 2 (written 2027-01-02 08:30 UTC, after addendum 1's top-5 rows printed, before anything below is computed)

**Addendum 1 as printed:**
- **W60, T-c′:** F0 0.6167, F4 0.6167, F5 0.6000, F6 0.6167.
- **W60, d2:** F0 0.9167, F4 0.9167, F5 0.8833, F6 0.9167.
- **R300, T-c′:** F0 0.3633, F4 0.3633, F5 0.3800.
- **R300, d2:** F0 0.5700, F4 0.5700, F5 0.6000.
- The never-observed channels decode about equally far from neutral for the two tokenizers.
- **Hypothesis 2 is not confirmed.**

**What is left.** The exposure read's `recon_masked` (0.9333 for both tokenizers) differs from F0 in one way only: it
marks every cell the real clip does not observe as **invalid** (zero payload), while F0 marks every trained channel
valid. Round 1 and addendum 1 changed the **content** of those cells and moved nothing. This addendum changes their
**validity** flags, channel group by channel group, to find where the 0.62-to-0.93 difference sits.

**Forms** (all from F0's decoded state; `exposure_diagnostic.masked_like`'s rule applied to the named channels only):

| Form | Channels that take the real clip's validity |
|---|---|
| V_all | all channels (the control: it must reproduce W60 0.9333 for both tokenizers, within one word) |
| V_hands | left and right hand |
| V_never | the channels the clip never observes (root translation, head translation, gaze), marked invalid |
| V_body | body, head rotation, face and blink |

**Report only:** the attribution, on W60 and R300.
- A component "carries the gap" if its form alone closes at least 75% of W60's T-c′ gap, measured between this run's
  F0 and V_all.
- If none does alone, the report gives the numbers and says so.

---

## Addendum 3 (written 2027-01-02 08:31 UTC, after addendum 2 printed, before anything below is computed)

**Addendum 2 as printed:**

| Set / tokenizer | F0 | V_all | V_hands | V_never | V_body |
|---|---:|---:|---:|---:|---:|
| W60 T-c′ | 0.6167 | 0.9333 | 0.6167 | 0.6167 | 0.9333 |
| W60 d2 | 0.9167 | 0.9333 | 0.9000 | 0.9167 | 0.9333 |
| R300 T-c′ | 0.3633 | 0.7333 | 0.3533 | 0.3633 | 0.7067 |
| R300 d2 | 0.5700 | 0.7567 | 0.5967 | 0.5700 | 0.7300 |

- **V_body carries the whole gap:** body, head rotation, face and blink taking the real clip's validity.
- The hands and the never-observed channels carry none of it.
- These channels are valid on every frame of the clips (round 1), so the difference must sit in **columns**, that is
  joints or elements, that the clip never observes **inside** an observed channel. Round 1's interpolation and
  addendum 1's whole-channel reset both left such columns as decoded.

**Hypothesis 3:** T-c′ decodes the elements a word clip never observes within its observed channels (for example
torso or leg joints of `body`) into poses that, through forward kinematics, displace the arms and hands recogniser v2
reads. d2 keeps them near neutral.

**Forms, same material:**

| Form | What it is |
|---|---|
| F7 | F0, with every unit column that the real clip observes in no frame reset to its neutral value after decoding |
| F8 | F7, then F1's interpolation |

**Measured (report):** which elements of `body` and `head_rotation` the clips never observe, and per element the decoded
RMS distance from neutral, T-c′ against d2.

**Bar:**
- **Hypothesis 3 counts as confirmed** if F7 or F8 closes at least 75% of the W60 gap (stored 0.6333 to 0.9167) and
  d2's F7 stays within 0.05 of its F0.
- **The inference-time fix counts as sufficient to plan around** if F7 closes at least 75% on W60 and at least 60% on
  R300, against R300's own F0 gap to d2. At generation F7 becomes a fixed rule: the elements the word corpora never
  observe are set to neutral.

---

## Addendum 3 result and addendum 4 (written 2027-01-02 08:36 UTC, before addendum 4 is computed)

**Addendum 3 result** (`reports/clean_retrain_s1c/column_test.json`):

| Set / tokenizer | F0 | F7 | F8 |
|---|---:|---:|---:|
| W60 T-c′ | 0.6167 | **0.9333** | 0.9333 |
| W60 d2 | 0.9167 | 0.9333 | 0.9167 |
| R300 T-c′ | 0.3633 | **0.6633** | 0.6567 |
| R300 d2 | 0.5700 | 0.7033 | 0.6967 |

- **Hypothesis 3 is confirmed.** F7 closes 106% of the W60 gap and 145% of R300's gap to d2's F0, and d2 stays within
  0.05.
- **The inference-time fix counts as sufficient by the bar.**
- The never-observed elements are the **legs**: body elements 6–9 (LeftThigh, LeftShin, RightThigh, RightShin). They
  are unobserved in every ASLLVD and RIT clip (shins 100%, thighs 70–97%).
- Both tokenizers decode them far from neutral, but T-c′'s values hurt recogniser v2's reading much more.

**Addendum 4 (report only, no bar).** The free-run top-5 of exposure's C1/C2 read, recomputed with the leg rule applied
to the generated states (leg elements reset to neutral after decoding), for:
- the clean leg-1 checkpoints (steps 10k and 20k, T-c′ refitted gains);
- L11c (steps 10k and 20k, d2's gains).

Same 60 words, same seeds (9500 + 10n), same reader. Also their reconstruction ceilings with the rule.

This measures the prior's learning ratio under the fix, for the plan's odds. **It does not change the declared stage-2
STOP.**
