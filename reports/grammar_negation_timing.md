# Grammar, negation and timing levers (running report, from 2027-01-01)

Branch `grammar-negation-timing`, from main `c8b3caa` (RC0 = candidate v6), with `grammar-redesign` (80d2a20) merged. Each lever is
opt-in and can be adopted only by a declared automatic read. This report records every result, number and decision as it lands.
Times are UTC.

## 0. Status

| Lever | Status |
|---|---|
| 1. **WF3**, wh-final for *where*, *when*, *why* | **Failed at development** (section 6): benefit shown on ASLLRP train/val, but its no-harm wrist guard fails there; withdrawn before declaration |
| 2a. **N1**, the negation headshake | Rule `reports/grammar_read_rule.md`; reviewed once, fixes under re-review; read on ASLLRP test (placement) and dm70 dev (no harm), Mac only |
| 2b. **NE**, negation-sign lengthening (manual emphasis) | **Failed the local pre-test** (section 3); no read |
| 3. **Timing** (CB clause-boundary pauses, NE, earlier final lengthening / hold / tempo) | **No lever passes the evidence bar** (section 4); no read |

## 1. What the instruments can see (checked, not assumed)

- **Instrument v1** reads 48 arm and hand points (`keypoints2d.from_state`) and no face or head. The headshake leaves its input
  byte-identical: 56 of 56 dm70 dev negated captions on draw 221, and `tests/test_grammar_levers.py`.
- **Recogniser v2 does read the face and head.** `sign_recognizer` is trained with face dropout, on multichannel states. On draw 221,
  N1 changed its spotting on 3 of the 56 marked captions (mean −0.0147 on them). So recogniser v2's spotting is the one automatic
  no-harm reading N1 can move.
- **The DailyMoth fresh sets hold no question.** 0 of the 927 dev captions end in "?". The 33 that open with a wh-word are relative
  clauses ("which means …", "when she …"). WF3 changes no dev caption.
- **v1 rewards English order.** Shuffling removes 39–51% of the composition's lead over blank. So v1 cannot judge a reordering.

## 2. Negation: how much survives RC0 v6 today (dm70 dev, the freeze read's stored stage-A readings, report only)

- **Plan level.** Of the 56 dev captions whose English negates (the NMM layer's trigger), v6 signs a negation entry in all 56. The
  content-word list also flags "Winter *Haven*" as a fragment, which is not a negation.
- **Through v1, v6 over 8 draws:**

  | Captions | Back-translation holds a negation word |
  |---|---|
  | Negated | **288 / 448 (64.3%)** |
  | Not negated | **400 / 6,960 (5.7%)**, false alarms |

- **By the negation sign** (recovered / shown):

  | Sign | Recovered | Shown | Share | Median core / native window |
  |---|---:|---:|---:|---:|
  | NOT | 265 | 320 | 83% | 0.82 |
  | NO | 10 | 56 | 18% | 0.53 |
  | CANNOT | 13 | 32 | 41% | 0.63 |
  | NEVER | 2 | 16 | 12% | 0.59 |
  | NOTHING | 5 | 24 | 21% | 0.55 |
  | NOT YET | 0 | 8 | 0% | 2.5 |

- **So the audit's "negation collapse" is a word-plan finding.**
  - The official selector turns "I don't have money" into MONEY. RC0 already fixes that, since v1's contractions fix.
  - What remains is weak reading of the less frequent negators.
  - One plan-level gap is left: *nobody* is unmatched ("Nobody knows." → KNOW). dm70 dev has no such caption.

## 3. NE, negation-sign lengthening: FAILED the local pre-test (no read)

**Hypothesis.** The weakly read negators are the more squeezed ones (median core 0.53–0.63 of the native window, against 0.82 for
NOT), so giving them their time would raise v1's negation recall.

**Test** (local CPU, scratch harness; v6 re-composed from the stored caches):
- All 56 negated dev captions, draws 221 and 222.
- 56 of 56 digests reproduced on each draw.
- v1's hypotheses were identical to the stored GPU readings (likelihood max |Δ| 0.0002).

| Form | Recall, draw 221 | Recall, draw 222 | Sentence-specific (draw 222) | Frames |
|---|---:|---:|---:|---:|
| v6 | 33/56 | 35/56 | 1.4605 | 102.4 |
| NEn: each negation core at least its native window | 31 | 31 | 1.4393 | 106.9 |
| NE1.5: each negation core × 1.5 | 32 | 29 | 1.4248 | 110.6 |

- False alarms on 56 controls were unchanged (4/56).

**Verdict: no evidence of a gain, and a cost to the sentence-specific margin (about −0.02 to −0.04).** The weak negators fail by sign
identity (the generated clip or the reader), not by time. Under the evidence-before-training rule, no GPU read.

## 4. Timing

**What the release bar asks.** The bar asks that every condition hold "at predicted timing". RC0 v6 already runs at predicted timing:
- T* frames come from the text-only duration model;
- then the floor and cap are applied;
- no reference length is used.

So the condition is met by construction. The open question is whether a timing change makes the signing better.

**Measured on dm70 dev (report only).**
- v6's sentence length is 0.66× the real DailyMoth clip length, pooled (median 0.656 per caption; the official form 0.54).
- On How2Sign D20 it was 1.2–1.4×.
- The duration model was fit on How2Sign and under-predicts news signing. The real clips also hold signs the plan does not (pronouns,
  classifiers), so a shorter composition is expected.

**Levers tested. Every one added time, and every one cost the sentence-specific margin without a content gain:**

| Lever | Where | Margin | Sentence-specific | Spotting | Raw pooled wrist |
|---|---|---|---|---|---|
| Final lengthening ×1.67 (+ trim), final hold, tempo 1.07 | OpenASL dev, earlier wrist research | ≈ 0 | −0.015 to −0.031 | | |
| NE / NE1.5, negation-sign lengthening | dm70 dev, section 3 | | −0.02 to −0.04 | | negation recall down |
| **CB6**, a 6-frame (0.25 s) pause at each English clause break between signed words | dm70 dev draw 221, 105 changed captions, v6 reproduced 105/105 | +0.0006 [−0.015, 0.017] | **−0.017** [−0.038, 0.005] | +0.002 | −0.113 (by construction) |
| **CB12**, 0.5 s | same | +0.006 [−0.018, 0.031] | **−0.023** [−0.053, 0.007] | −0.003 | −0.209 |

**Verdict: no timing lever has a better chance than v6; none is declared** (the evidence-before-training rule).
- Instrument v1 rewards the current density. Added time dilutes the sentence-specific signal.
- Lower wrist speed from added time is not progress: dm70 test's v6 levels are already inside the real-signer span.
- Whether signers prefer a slower tempo or clause pauses is a rater question. It belongs in the rater pilot's naturalness items, not
  an automatic read.

## 5. The grammar read (N1)

Rule `reports/grammar_read_rule.md`, code `scripts/grammar_read.py`. Dev figures are in `reports/grammar_read_dev.json`, power in
`reports/grammar_read_power.json`, and dm70 dev no-harm figures in `reports/grammar_read_dev_n1.json`.

**Research basis.** Negation in ASL is carried by the manual sign and by a negative headshake over its scope:
- the headshake can negate alone and aligns with constituents (Veinberg & Wilbur 1990, *Sign Language Studies* 68);
- it starts before the manual sign and spreads over its scope (Neidle et al. 2000; Neidle et al. 2022, arXiv:2201.07899);
- ASL and other sign languages differ in how manual NOT and the headshake combine (Pfau & Quer 2002).

For avatars, Kacorri & Huenerfauth (2016, ACL P16-1196) generated five NMM types, negative included, and Deaf raters preferred the
modelled face over a neutral one.

The ASLLRP corpus (train and val) shows:
- a negative marker in 26% of train utterances and 12% of val;
- a manual negation sign inside 80% and 84% of those spans;
- face-only negation in 13%.

**Dev figures** (ASLLRP train / val; the bars are Wilson lower bounds ≥ 0.70):

| | Train | Val |
|---|---|---|
| Coverage | 0.916 (lower bound 0.886) | 0.902 (0.790) |
| Support | 0.956 (0.934) | 0.867 (0.758) |
| Marker precision (report only) | 0.821 (0.784) | 0.767 (0.646) |

**Power.** At train's negation rates: 1.00 at train's accuracy, 0.98 at val's. At val's lower rates: 0.94 and 0.71. At the floor:
0.00.

**Reviews.**
- Review 1: 6 blocking findings (e98c90f), which led to WF3's withdrawal and N1-only phases.
- Review 2: 5 blocking findings (c017196), fixed in the declaring commit.

(Status: see section 0.)

## 6. WF3, wh-final for *where*, *when*, *why*: failed at development

**Benefit, oracle-lexical order on ASLLRP** (`reports/grammar_read_dev.json`): the signer's own aligned signs put in English order,
reordered by WF3, Kendall tau against the signed order.

| | Changed utterances | Up | Down | Same | Mean gain [95% CI] |
|---|---:|---:|---:|---:|---|
| Train | 64 | 56 | 7 | 1 | 0.976 [0.788, 1.148] |
| Val | 28 | 25 | 2 | 1 | 0.981 [0.698, 1.217] |

Both pass the primary (exact sign test and bootstrap bound). The unrestricted wh_final rule changes 133 and 51 utterances (*who* and
*how* included).

**No harm: the wrist guard fails.** Setup:
- RC0 v6 compositions of ASLLRP English wh-questions that WF3 changes under v6's own word plan, at v6's frames;
- dm70 dev draws 221–228 caches;
- `grammar_read.py dev-no-harm`, and the independent review's dry runs.

| | Val: 79 questions, 33 changed, 24 covered | Train: 203, 76, 55 |
|---|---|---|
| v6 level, pooled / left / right | 1.85 / 1.72 / 1.98 (above the real-signer span) | 2.02 / 1.88 / 2.16 |
| WF3 − v6, pooled | +0.052 [0.007, 0.105] | +0.042 [0.011, 0.074] |
| WF3 − v6, left | +0.074 [0.012, 0.139] | +0.050 [0.001, 0.098] |
| WF3 − v6, right | +0.030 [−0.032, 0.108] | +0.034 [−0.005, 0.078] |
| Wrist guard (above the span: upper bound ≤ delta 0.017–0.020) | fails on all three sides | fails on all three sides |
| Spotting | +0.019 (passes) | +0.010 (passes) |

**The cause is the joins, not the timing.** On val, 4 draws, raw wrist difference against v6:

| Variant | Pooled | Left |
|---|---|---|
| WF3 | +0.042 [−0.007, 0.098] | +0.074 [0.006, 0.144] |
| WF3-P: each word keeps its own v6 core frames | +0.046 [−0.003, 0.102] | +0.079 [0.010, 0.150] |
| Control: every word reversed | +0.034 | +0.050 |

**Decision.**
- WF3 is withdrawn before declaration and reported as failed at development.
- The guard was not changed: that would loosen a project-wide rule after seeing the data.
- The ASLLRP test partition stays unread for order.
- A wh-final order needs join-aware composition first. It stays a Deaf-rater question (the design doc's 2×2).
