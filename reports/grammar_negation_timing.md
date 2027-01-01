# Grammar, negation and timing levers (running report, from 2027-01-01)

Branch `grammar-negation-timing`, from main `c8b3caa` (RC0 = candidate v6), with `grammar-redesign` (80d2a20) merged. Each lever is
opt-in and can be adopted only by a declared automatic read. This report records every result, number and decision as it lands.
Times are UTC.

## 0. Status

| Lever | Status |
|---|---|
| 1. **WF3**, wh-final for *where*, *when*, *why* | Rule written (`reports/grammar_read_rule.md`), not yet declared; read on ASLLRP test, Mac only |
| 2a. **N1**, the negation headshake | Same rule and read |
| 2b. **NE**, negation-sign lengthening (manual emphasis) | **Failed the local pre-test** (section 3); no read |
| 3. **Timing** | Section 4 |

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

(in progress)

## 5. The grammar read (WF3 and N1)

Rule `reports/grammar_read_rule.md`, code `scripts/grammar_read.py`. Dev figures are in `reports/grammar_read_dev.json`, power in
`reports/grammar_read_power.json`.

(in progress)
