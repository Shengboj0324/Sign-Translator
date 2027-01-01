# Grammar read: wh-final (WF3) and the negation headshake (N1), rule

**NOT YET DECLARED.** The declaration replaces this paragraph with a dated declaration line after the independent review and its
fixes. The read runs on the Mac from the declaring commit, with this file's SHA-256 as `--declared`; it reads ASLLRP's test partition
once.

Nothing trains. No instrument (back-translator, recogniser, grader) is used for a training loss, reranking or best-of-N. Code:
`scripts/grammar_read.py` (the read), `signtranslator/planning/wh_final.py` (WF3), `signtranslator/grammar/negation_nmm.py` (N1).
Tests: `tests/test_grammar_levers.py`. Evidence and history: `reports/grammar_negation_timing.md`.

## 1. Question and what this read can show

Two opt-in levers, each adopted or not on its own:

- **WF3.** In a direct wh-question whose wh-sign renders *where*, *when* or *why*, move the wh-sign to the end of the question.
- **N1.** Draw the negation headshake (and the negation brows) of the existing NMM layer `nmm-layer-v2`, over the negated predicate,
  on the face and head channels. Only that marker: the wh and yes/no faces stay off.

**Stated before any read: no automatic reader of this project can judge either lever's benefit.**

- **N1 is invisible to instrument v1.** v1 reads 48 arm and hand points and no face or head. With N1 its input arrays are
  byte-identical (this read checks it on every marked caption). Its likelihood margin, sentence-specific margin and BLEU are therefore
  unchanged by construction, and cannot show a gain.
- **Recogniser v2 does read the face and head.** Its spotting is a no-harm guard here (section 6).
- **WF3 cannot be judged by v1.** v1 rewards English order: shuffling the composition's words removes 39–51% of its lead over blank
  (docs/NEXT_PHASE_PLAN.md, "Word-format forms through v1"), and Stage 2's ASL structure cost the oracle about 0.9 BLEU.
- **The DailyMoth fresh sets hold no question.** On `dm70-fresh-v1-dev`, 0 of 927 captions end in "?", and WF3 changes none of them.
  The test set is drawn the same way.

What the read measures instead:

- **WF3's benefit:** order agreement with a native signer's own signing, on a signer no rule was fitted on (section 5).
- **N1's placement:** whether English-triggered headshakes fall where the native signer negated (section 6).
- **No harm for each:** motion and spotting for WF3, and construction, identity and spotting for N1.

Whether Deaf signers understand the result better is not measured here. It is the release bar's question (comprehension and
"negation recovered", read by Deaf raters). An adopted lever becomes part of the candidate the raters will see; it does not meet the
release bar.

## 2. The levers

**WF3** (`wh_final.wf3_order`, `wf3_plan`; version `wh-final-wf3-v1`):
- It is the ASL-order planner's rule 3 (`asl_order.plan` with only `wh_final` on, `wh_mode="final"`, no span plan), kept only for a
  question whose moved wh-signs render *where*, *when* or *why*.
- Any other wh-question keeps the English order: *who*, *how*, *what*, *which*, and a question mixing a kept word with another.
- A wh-word inside a yes/no question ("Do you know where…?") does not move.
- Words are never added, dropped or substituted. Units never cross sentences.
- In RC0 v6 the reordered words are composed by the left-margin freeze read's engine (`engine.compose_variant` with FL0.1, then
  finger filter E) at v6's own frames.

**N1** (`negation_nmm.apply_negation`; version `negation-nmm-n1-v1`):
- It calls `nmm_layer`'s own functions with the layer's measured parameters: `plan_scopes` filtered to negation, `frame_markers` (with
  the shown order), `draw` and `apply_drawn`.
- `nmm_layer.py` is pinned by RC0 v4 and v5 and is not edited.
- Parameters: peak-to-peak yaw 12.06°, 1.20 Hz, onset −0.09 s, minimum 0.75 s, and the negation brows. All were measured on How2Sign
  train signer groups c02 and c04 (`reports/nmm_layer.md`).
- A text without a negation marker returns the input state object itself.

**Why these two.**
- The ASLLRP corpus check supports only wh-final among the reorderings. Time-first, condition-first and negation-final all lower
  agreement (`reports/asl_order_stats.json`; docs/research/grammar_redesign.md).
- *who* is the contested word: the val signer moved 10 up and 13 down.
- In ASLLRP, 80% (train) and 84% (val) of negative-marker spans hold a manual negation, and 13% of negations are marked on the face
  only.
- RC0 v6 already keeps the manual negation at the plan level. How2Sign train text misses 23 of 4,383 negations
  (`reports/meaning_pack_rule.md`), and dm70 dev misses none of its 55 negated captions.
- The headshake adds the channel ASL grammar expects, over the predicate's scope.

## 3. Data and what has been read

**ASLLRP (DAI 2)**, read locally and never committed or uploaded:

| File | SHA-256 |
|---|---|
| `derived/asllrp-dai2-v1/english-gloss-v1/pairs.json` | `91c9f83f…` (`PAIRS_SHA256`) |
| `derived/signbank-v1/utterances.json` | `e703e6d1…` (`UTTERANCES_SHA256`) |

- The partition split is round 15's: val is Jonathan, test is Ben, train is the others.
- **The test partition: 339 pairs, one signer (Ben).** It is opened only by `verdict`, after `check_declared`.
- No order, alignment or marker statistic of this project has been computed on it: `asllrp_gloss_corpus.build_corpus` and
  `asl_order_stats.py` refuse it.
- Other work used ASLLRP material for other purposes (manifests, fingerspelling and sign-spotting instruments). None of it fitted WF3
  or N1.
- The triggers (`nmm_layer` v2) were written on How2Sign English and review probes. The WF3 word list was chosen on ASLLRP train and
  val (section 8).

**dm70 dev** (`dm70-fresh-v1-dev`, `40af85a6…`, 927 captions, 48 episodes): the left-margin freeze read's stored stage-A
draws 221–228 are reused, not re-read:
- its per-draw plan, words, frames and pre-filter state digests;
- its cache indexes and word states;
- recogniser v2's stored own and partner recall.

Reads go through `grammar_read.Guarded`:
- the freeze read's stage-A guard: of the fresh sets, the dev set only;
- plus refusal of the freeze read's stage B, the fresh baseline's prefix and the v7 read's prefix.

**The dm70 test set is not read.** Its captions have been read by two declared reads, the fresh baseline and FL0.1's stage B, and a
third (v7) is planned.

## 4. Measures (identical in `dev`, `power` and `verdict`; code constants)

**WF3, oracle-lexical order** (`wf3_rows`, the construction of `asl_order_stats.planner_check`):
1. Take each utterance with at least two signs aligned to English tokens.
2. Put the signer's own aligned signs in English order.
3. Reorder them with `wf3_order` on the utterance's English.
4. Compute Kendall tau against the signed order.

A **changed** utterance is one whose order WF3 changed. Its gain is tau(WF3) − tau(English); up, down and same count the gain's sign.
This isolates order from word choice. For wh-questions the English order is set by English grammar (the wh-word opens the question),
so the translation-direction confound of the other reorderings (design doc, section 2.6) does not arise.

**N1, placement** (`n1_rows`, sentence level, per utterance):
- **triggered:** `nmm_layer.english_scopes` gives a negation scope;
- **marked:** the signer's annotation holds a `negative` tier;
- **signed negation:** marked, or a manual negation sign (`asl_order_stats.sign_class` = negation).

Two rates follow:
- **coverage** = triggered among marked;
- **support** = signed negation among triggered.

**WF3, no harm** (`wf3_no_harm`, `wf3_guard`), on the verdict partition's English wh-questions:
- Only questions WF3 changes under RC0 v6's own word plan (`lexical_miss_read.selection`; v6's frames from
  `wrist_freeze_read.timing_record`).
- Only questions whose words every draw's caches hold.
- Each draw 221–228 composes v6 and WF3 at v6's frames. Per question, take the mean over draws of:
  - the raw wrist readings (pooled, left, right): v6's level and WF3 − v6;
  - recogniser v2's spotting difference: (own − partner recall) of WF3 minus that of v6, where the partner is the next composed
    question, cyclic.

**N1, no harm** (`n1_dm70`, `n1_guard`):
- **Text level, all 927 dev captions:** N1's markers on v6's plan words (a marker without an English negation is a problem).
- **Each draw 221–228, each marked caption:**
  - RC0 v6 is re-composed from the stored caches. Its pre-filter digest must equal the stored one, and recogniser v2's own and partner
    recall of it must equal the stored readings (the reproduction check).
  - Then N1. These must be identical to v6's: every channel but the face and head rotation (`manual_identity`), v1's input
    (`keypoints2d.from_state`) and the six wrist readings.
  - Recogniser v2's spotting difference is taken, per caption as the mean over draws, with the partner the next dev caption.
- **Spotting over the whole set** = the sum of the marked captions' differences divided by 927. Unmarked captions are exactly 0: N1
  returns the input state.

## 5. WF3: adopted if both hold

1. **Primary** (`wf3_primary`), on the test partition:
   - at least **8** changed utterances whose tau moved (up + down);
   - the exact one-sided sign test of up against down, **p < 0.025**;
   - the one-sided 97.5% percentile-bootstrap lower bound of the mean gain over the changed utterances **above 0** (10,000 resamples
     over utterances, seed 20270101).

   Fewer than 8 is **unresolved**: not adopted, not failed.
2. **No harm** (`wf3_guard`):
   - at least **5** composed questions (fewer: unresolved, not adopted);
   - the **project-wide wrist guard**, raw pooled, left and right (`wrist_guard_history.side_rule`: v6's level on these questions
     against the real-signer span, the one-sided 97.5% bounds of WF3 − v6 over questions, delta = `wrist_guard_history.margin("raw",
     side)` = 0.01716, 0.01763, 0.02031);
   - the mean spotting difference **≥ −0.02**.

Report only:
- each word's up and down;
- the mean gain over all utterances with its interval;
- exact-order shares;
- the unrestricted wh_final rule's changes;
- the smallest ratio of a word's core under WF3 to its core under v6 (the T* floor is checked on v6's order).

## 6. N1: adopted if both hold

1. **Placement** (`n1_primary`), on the test partition:
   - at least **20** marked and **20** triggered utterances (fewer: unresolved, not adopted);
   - coverage's Wilson 95% lower bound **≥ 0.70**;
   - support's Wilson 95% lower bound **≥ 0.70**.

   0.70 is the release bar's negation-recall floor (Wilson lower bound ≥ 70%).
2. **No harm** (`n1_guard`), on dm70 dev draws 221–228:
   - **no** construction, identity or reproduction problem;
   - spotting over the whole set **≥ −0.02** (the project's spotting guard);
   - spotting on the marked captions **≥ −0.05**. This is the v7 rule's tolerance on a changed subset, since N1 changes only those
     captions.

Report only:
- the recall of any signed negation;
- the triggered share of unnegated utterances;
- the largest drawn yaw;
- the marked captions' spotting interval.

## 7. Procedure, outputs and keys

```
python scripts/grammar_read.py verdict --phase corpus --declared <sha> --pairs-file P --utterances-file U --work-dir W --upload
python scripts/grammar_read.py verdict --phase wf3    --declared <sha> --pairs-file P --utterances-file U --work-dir W --upload
python scripts/grammar_read.py verdict --phase n1     --declared <sha> --work-dir W --upload
python scripts/grammar_read.py verdict --phase decide --declared <sha> --work-dir W --upload
```

- Each phase writes its part write-once, locally and to `acquisition/2026-10-17-v1/youtube-asl-v1/round20/grammar-read/parts/`.
- Each part carries the rule's SHA-256, the declared time and the code digest. `decide` refuses parts of another rule, code or phase.
- The verdict goes to `…/grammar-read/verdict.json` and, as aggregates only, to `reports/grammar_read_verdict.json`. It holds no
  sentence, gloss or utterance id.
- A failed phase is re-run from the same commit. A part, once written, is never replaced.
- **Cost:** Mac only, about 1–2 CPU-hours; no pod.

**After the verdict:**
- An adopted lever joins a candidate configuration stacked on RC0 v6 (not on the unaudited v7 bank) on this branch, with its pins,
  fallback chain and tests. Main is not switched here.
- A lever not adopted is reported as failed (or unresolved) and closed under this rule.

## 8. Known before declaration (stated so that nothing here is mistaken for a test result)

- **ASLLRP train and val** (`reports/grammar_read_dev.json`):
  - **WF3:** train 64 changed, 56 up, 7 down, mean gain 0.976 [0.788, 1.148]; val 28 changed, 25 up, 2 down, 0.981 [0.698, 1.217].
    Both pass section 5's primary.
  - **N1:** coverage 0.916 (train) and 0.902 (val); support 0.956 and 0.867. Wilson lower bounds 0.886 and 0.790 (coverage), 0.934
    and 0.758 (support).
  - WF3's word list was chosen from these figures.
- **Power** (`reports/grammar_read_power.json`; 2,000 simulated test partitions of 339 pairs, 323 with two aligned signs):
  - **WF3:**
    - at train's changed rate (4.1%, about 13 changed): pass 0.78 at the pooled down share (12%), 0.56 at 20%, 0.29 at 30%;
    - at val's rate (7.3%): 0.98, 0.89 and 0.55;
    - false pass: at a 50% down share 0.02–0.05 (the down pool holds two ties); at an artificial mean-0 gain distribution 0.08.
    - **The test's small count is the limit.**
  - **N1:**
    - at train's rates: pass 1.00 at train's accuracy, 0.98 at val's;
    - at val's lower negation rates: 0.94 and 0.70;
    - at true 0.80 / 0.80: 0.32 and 0.10;
    - at the floor (0.70): 0.00.
- **The bootstrap bound alone** (the first design) passed 10% of simulated studies at a mean-0 gain. The sign test was added before
  any read.
- **WF3 no harm on ASLLRP val questions** (`grammar_read.py dev-no-harm --partition val`): see `reports/grammar_negation_timing.md`.
- **N1 on dm70 dev draw 221**, computed locally before this rule (scratch harness; the read recomputes it):
  - 56 marked captions, 56 digests reproduced, 56 recogniser readings reproduced;
  - 0 manual or v1-input differences;
  - spotting on the marked captions −0.0147 (3 of 56 changed);
  - largest yaw 6.03°.
- **Negation emphasis (lengthening the negation sign), tested locally and failed:** dm70 dev, 56 negated captions, draws 221 and 222.
  - v1's negation-word recall: v6 33/56 and 35/56; lengthened to its native window 31 and 31; ×1.5: 32 and 29.
  - Sentence-specific margin −0.02.
  - It is not part of this read.

## 9. Limits

- **One test signer.** ASLLRP's test partition is Ben alone, and val's Jonathan differed on *who*. A pass says Ben's signing agrees;
  it does not establish a population rate.
- **The English is a translation of the signing.** For wh-questions English fixes the order, but the signer's choice among ASL orders
  is still only one signer's.
- **Placement is not perception.** N1's coverage and support say where a headshake belongs, not that the avatar's headshake reads as
  negation. The headshake's shape is not negation-specific in How2Sign (controls shake at 10.9° and 1.14 Hz; `reports/nmm_layer.md`).
- **No instrument can show either lever's benefit** (section 1). Adoption means corpus-supported and no measured harm, not "better
  understood".
