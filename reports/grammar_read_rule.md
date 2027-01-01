# Grammar read: the negation headshake (N1), rule

**Declared 2027-01-01 12:37 UTC**, after three independent reviews and their fixes (`reports/grammar_negation_timing.md` section 5).
Code digest: `1f4822833a3a34499088047ff7640c601a1c4f182fb6d6539a9c6d89a68361ad` (`grammar_read.code_digest()` of commit 8a38388, whose code is the
declaring commit's; only this file differs). The read runs from the declaring commit, with this file's SHA-256 as `--declared`, and reads
ASLLRP's test partition once: the `corpus` and `decide` phases on the Mac from a clean export of the declaring commit, the `n1` phase on
a CPU pod from a bundle frozen at the declaring commit (the Mac's disk guard pauses long local jobs).

This is an evaluation only; nothing trains. No instrument (back-translator, recogniser, grader) is used for a training loss, reranking
or best-of-N.

| | File |
|---|---|
| The read | `scripts/grammar_read.py` |
| The lever | `signtranslator/grammar/negation_nmm.py` |
| Tests | `tests/test_grammar_levers.py` |
| Evidence and history | `reports/grammar_negation_timing.md` |
| First review | section 10 of that report |

WF3 (wh-final) was prepared in the same rule and **withdrawn before declaration**: its no-harm guard failed on development data
(section 5).

## 1. Question and what this read can show

**N1** draws the negation headshake of the existing NMM layer `nmm-layer-v2`, with its negation brows, over the negated predicate,
on the face and head channels. It draws that marker only: the layer's wh and yes/no faces stay off.

Is N1 adopted into a candidate stacked on RC0 v6? It is adopted if both hold:
- its English trigger agrees, at sentence level, with where a native signer on whom nothing was fitted negated;
- no measured harm.

**Stated before any read: no automatic reader of this project can judge N1's benefit.**
- **Instrument v1 cannot see N1.** It reads 48 arm and hand points and no face or head. With N1 its input arrays are byte-identical
  (this read checks it on every marked caption and draw), so its likelihood margin, sentence-specific margin and BLEU are unchanged by
  construction.
- **Recogniser v2 reads the face and head.** It is trained on multichannel states with face dropout. Its spotting is the one automatic
  reading N1 can move, so it is a no-harm guard here (section 6).
- **Nothing here measures comprehension.** Whether Deaf signers read the headshake as negation is the release bar's question
  ("negation recovered", read by Deaf raters). An adopted N1 becomes part of the candidate the raters see. It does not meet the
  release bar.

## 2. The lever

**N1** (`negation_nmm.apply_negation`, version `negation-nmm-n1-v1`):
- It calls `nmm_layer`'s own functions with the layer's measured parameters:
  - `plan_scopes`, filtered to the negation marker;
  - `frame_markers`, with the shown order;
  - `draw` and `apply_drawn`.
- `nmm_layer.py` is pinned by RC0 candidates v4 and v5 and is not edited.
- Parameters were measured on How2Sign train signer groups c02 and c04 (`reports/nmm_layer.md`): peak-to-peak yaw 12.06°, 1.20 Hz,
  onset −0.09 s before the first covered core, minimum 0.75 s plus a half cycle, and the negation brows.
- A text with no negation marker returns the input state object itself.
- In RC0 v6 it would run after composition and the finger filter, on the plan's English-order words (RC0 signs in English order).

**Why this lever.**
- **RC0 v6 already keeps the manual negation.**
  - On How2Sign train text (c02/c04), 23 of 4,383 negations are missing at the plan level (`reports/meaning_pack_rule.md`).
  - On dm70 dev, v6 signs a negation entry in all 56 captions whose English the layer reads as negated.
- **Through instrument v1, the manual sign comes back unevenly.** On dm70 dev, v6's back-translations hold a negation word in 64% of
  negated captions, against 5.7% of the others. By sign: NOT 83%, CANNOT 41%, NOTHING 21%, NO 18%, NEVER 12%.
  - Lengthening the negation sign does not help: that lever failed its local test (`reports/grammar_negation_timing.md` section 3).
- **The headshake is the non-manual marker ASL grammar uses for negation** (Neidle et al. 2000; Pfau & Quer 2002).
  - In ASLLRP, 26% of train utterances (12% of val) carry a negative marker.
  - 80% (train) and 84% (val) of those marker spans hold a manual negation sign.
  - Negation is marked on the face only in 13% of cases.

## 3. Data and what has been read

**ASLLRP (DAI 2)**, read locally and never committed or uploaded:

| File | SHA-256 |
|---|---|
| `derived/asllrp-dai2-v1/english-gloss-v1/pairs.json` | `91c9f83f…` |
| `derived/signbank-v1/utterances.json` | `e703e6d1…` |

- Both are pinned in code (`PAIRS_SHA256`, `UTTERANCES_SHA256`).
- The split is round 15's: val is Jonathan, test is Ben, train is the others.
- **Test partition: 339 pairs, one signer (Ben).** `verdict --phase corpus` opens it, once, after `check_declared`. It builds the
  corpus records and runs `asl_order_stats.analyse` (which also aligns signs to English; nothing of the alignment is stored or used),
  and uses three things: each utterance's English, its raw annotated marker tiers, and its signs' glosses (for the negation class).
  - No order statistic is computed: nothing of WF3 runs on the test partition.
- **No order, alignment or marker statistic of this project has been computed on the test partition before.**
  `asllrp_gloss_corpus.build_corpus` and `asl_order_stats.py` refuse it.
- Other work used ASLLRP material for other purposes (manifests, fingerspelling and sign-spotting instruments). None of it fitted N1.
- N1's English triggers (`nmm_layer` v2) were written on How2Sign English and review probe sentences. They were checked against ASLLRP
  train and val only.

**dm70 dev** (`dm70-fresh-v1-dev`, `40af85a6…`, 927 captions, 48 episodes): the left-margin freeze read's stored stage-A draws 221–228
are reused, not re-read.
- Reused per draw: the plan, words, frames and pre-filter state digests; the cache indexes and word states; recogniser v2's stored
  own and partner recall.
- Pinned by SHA-256: the stage-A plan and each draw's run file (`STAGE_A_PLAN_SHA256`, `STAGE_A_RUN_SHA256`). The dev set is pinned
  by `dm70_fresh_set.FINAL_SETS`.
- Reads go through `grammar_read.Guarded`:
  - the freeze read's stage-A guard: of the fresh sets, the dev set only;
  - refusing the freeze read's stage B, the fresh baseline's prefix and the v7 read's prefix, and any listing over them.

**The dm70 test set is not read.** It has had two declared reads (the fresh baseline and FL0.1's stage B), and v7 is planned.

## 4. Measures (identical in `dev`, `power`, `dev-n1` and `verdict`; code constants)

**Trigger agreement** (`n1_rows`, `n1_summary`; sentence level, per utterance):
- **Triggered:** `nmm_layer.english_scopes` gives a negation scope.
- **Marked:** the signer's annotation holds a `negative` tier.
- **Signed negation:** marked, or a manual negation sign (`asl_order_stats.sign_class` = negation).

From these:
- **Coverage:** triggered among marked.
- **Support:** signed negation among triggered.

Support asks whether a headshake is drawn only where the native signer negated, manually or on the face. In ASL a headshake with a
manual negation is grammatical and frequent, and it is obligatory without one. So a triggered utterance negated manually without an
annotated headshake supports the headshake's place.

Report only:
- **Marker precision:** marked among triggered, the stricter "this signer also shook the head here".
- The triggered share of unnegated utterances.

This is sentence-level agreement, not span alignment: no scope boundary is compared.

**No harm** (`n1_dm70`, `n1_caption_problems`, `n1_guard`):
- **Text level, all 927 dev captions:** N1's markers on v6's plan words. A marker on a caption whose English holds no negation word
  (`english_negation_word`, which is independent of the trigger) is a problem.
- **Each draw 221–228, each marked caption:**
  - RC0 v6 is re-composed from the stored caches (`Engine.compose`: `engine.compose_variant` with FL0.1; the frame plan recomputed as
    it plans and checked against its record).
  - Then the finger filter, then N1.
  - `n1_caption_problems`: v6's pre-filter digest equals the stored one; recogniser v2's own and partner recall of v6 equal the stored
    readings (the reproduction check); N1 leaves every channel but face and head (`manual_identity`), v1's input
    (`keypoints2d.from_state`) and the six wrist readings as they were.
  - Recogniser v2's spotting difference: (own − partner recall) of N1 minus that of v6. The partner is the next dev caption, cyclic,
    as in the stored readings. Each caption's figure is the mean over draws.
- **Spotting over the whole set** = the sum of the marked captions' differences divided by 927. An unmarked caption is exactly 0:
  N1 returns the input state.

## 5. WF3: withdrawn before declaration

WF3 moved the wh-sign of a *where*, *when* or *why* question to the question's end (`signtranslator/planning/wh_final.py`; kept as
code, off everywhere).

**Its benefit test passed on development data** (oracle-lexical Kendall tau against the signed order, `reports/grammar_read_dev.json`):

| | Changed | Up | Down | Mean gain [CI] |
|---|---:|---:|---:|---|
| Train | 64 | 56 | 7 | 0.976 [0.788, 1.148] |
| Val | 28 | 25 | 2 | 0.981 [0.698, 1.217] |

**Its no-harm guard failed there**, before any test read. The guard is the project-wide wrist guard (`wrist_guard_history.side_rule`)
on RC0 v6 compositions of ASLLRP English wh-questions, dm70 dev draws 221–228:

| Raw wrist, WF3 − v6 | Val (24 questions) | Train (55 questions) |
|---|---|---|
| Pooled | +0.052 [0.007, 0.105] | +0.042 [0.011, 0.074] |
| Left | +0.074 [0.012, 0.139] | +0.050 [0.001, 0.098] |

- v6's level on these questions (1.85–2.02) is above the real-signer span. There the guard allows a rise of at most delta (0.017).
- Exploratory (val, 4 draws, not controls of a declared design): keeping each sign's own v6 core frames gives pooled +0.046
  [−0.003, 0.102], left +0.079 [0.010, 0.150]; reversing the words gives pooled +0.034 [−0.017, 0.090]. Both pooled intervals include
  0; reversal also moves the wh-sign last (for two-sign questions it is WF3 itself); and the stand-in render path was not checked to
  reproduce v6 itself. **That the rise comes from the joins rather than the timing is a hypothesis, not a finding.**
- At about 24 questions this guard passes only about 2–3% of the time even at a true zero effect (the review's simulation on val's
  centred differences): any future wh-final lever needs a no-harm design sized before any data is seen.

Changing the guard after seeing this would loosen a project-wide rule on data, so it was not done. **WF3 is reported as failed at
development and closed under this rule.** The ASLLRP test partition stays unread for order.

## 6. N1: adopted if both hold

1. **Trigger agreement** (`n1_primary`), on the test partition:
   - at least **20** marked and **20** triggered utterances (fewer: unresolved, not adopted);
   - coverage's Wilson 95% lower bound **≥ 0.70**;
   - support's Wilson 95% lower bound **≥ 0.70**.

   0.70 is the release bar's negation-recall floor (Wilson lower bound ≥ 70%).
2. **No harm** (`n1_guard`), on dm70 dev draws 221–228:
   - **no** construction, identity or reproduction problem;
   - spotting over the whole set **≥ −0.02** (the project's spotting guard);
   - spotting on the marked captions **≥ −0.05**, the v7 rule's tolerance on a changed subset (N1 changes only those).

   The second condition implies about −0.003 over the whole set, so the first never binds. It is kept because it is the project's
   standing guard. With no marked caption both differences are 0 and pass (nothing is drawn).

**Adopted** if 1 and 2 hold. **Not adopted** otherwise. A failed read is reported as failed; unresolved is reported as unresolved.

## 7. Procedure, outputs and keys

```
# Mac (the ASLLRP files are local and never leave it)
python scripts/grammar_read.py verdict --phase corpus --declared <sha> --pairs-file P --utterances-file U --work-dir W
# CPU pod, bundle frozen at the declaring commit (make_bundle_at.sh <commit>; launched with BUNDLE=, never POD=)
python scripts/grammar_read.py verdict --phase n1     --declared <sha> --work-dir /tmp/gr
# Mac: each part's SHA-256 as its phase printed it (the n1 phase's line is in the pod's job log in R2)
python scripts/grammar_read.py verdict --phase decide --declared <sha> --work-dir W --part-sha256 corpus=<sha>,n1=<sha>
```

**Every phase:**
1. Refuses unless the rule's SHA-256 is `--declared`, its first 4,000 bytes hold no "draft" and no "not yet declared", it carries its
   declaration line, and the code digest it names equals the running code's (`check_declared`).
2. Refuses if its own part (or the verdict) is already stored in R2, or its file already exists in the work directory. The verdict
   reads and writes R2 only.
3. Writes a started marker. Then it writes its part, with the machine's environment (python, torch, transformers, tokenizers, GPU),
   write-once, to R2 under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/grammar-read/parts/` and to the work directory, and
   prints the part's SHA-256.

**`decide`:**
- Reads the stored parts, checks each one's SHA-256 against the hash its phase printed (`--part-sha256`) and that each names this
  rule, code and phase. The hashes are copied from each phase's printed line (the Mac console for corpus, the pod's job log for n1),
  never recomputed from the stored objects.
- Writes `…/grammar-read/verdict.json`. It is copied by hand to `reports/grammar_read_verdict.json` (aggregates only: no sentence,
  gloss or id).

A phase that fails before writing its part is re-run from the same commit. Its started markers show every attempt. A stored part is
never replaced.

**Cost:** the corpus and decide phases take seconds on the Mac. The n1 phase is about 15 CPU-minutes on one CPU pod (about $0.2).
No GPU is used.

**If N1 is adopted:**
- It joins a candidate configuration stacked on RC0 v6, not on the unaudited v7 bank, on this branch.
- That candidate gets its verdict pin, fallback to v6 and tests.
- Main is not switched here; the coordinator merges.

## 8. Known before declaration (so that nothing here is mistaken for a test result)

- **ASLLRP train and val** (`reports/grammar_read_dev.json`):

  | | Coverage | Lower bound | Support | Lower bound | Marker precision | Lower bound |
  |---|---|---|---|---|---|---|
  | Train | 394/430 (0.916) | 0.886 | 459/480 (0.956) | 0.934 | 394/480 (0.821) | 0.784 |
  | Val | 46/51 (0.902) | 0.790 | 52/60 (0.867) | 0.758 | 46/60 (0.767) | 0.646 |

- **Power** (`reports/grammar_read_power.json`: 2,000 simulated test partitions of 339 pairs, binomial counts at train's or val's
  rates):

  | Negation rates | At train's accuracy | At val's | At 0.85 | At 0.80 | At the floor (0.70) |
  |---|---|---|---|---|---|
  | Train's | 1.00 | 0.98 | 0.86 | 0.33 | 0.00 |
  | Val's (lower) | 0.94 | 0.71 | 0.40 | 0.10 | 0.00 |

- **The no-harm figures on dm70 dev** (`reports/grammar_read_dev_n1.json`: a CPU pod from the frozen bundle of c017196, whose
  `n1_dm70` is this code's, python 3.12.16, torch 2.13.0+cu130; all 8 draws; the review's Mac run of the same draws agrees to the
  printed digit):
  - 0 problems: every stored digest and every stored recogniser reading reproduced; v1's input, the manual channels and the wrist
    readings identical on all 448 marked caption-draws;
  - 56 marked captions (the 56 the trigger reads as negated; 57 hold a negation word, the 57th is "Winter Haven"), 448 headshakes,
    largest yaw 6.03°, none unplaced;
  - spotting on the marked captions −0.0012 [−0.0060, 0.0035]; over the whole set −0.00007. The guard passes on dev.
  dm70 dev is development data, so these figures are known before declaration; the verdict recomputes them under the declared rule,
  on a pod of the same image.
- **Negation-sign lengthening (NE) failed its local test**, as did the timing levers (`reports/grammar_negation_timing.md` sections 3
  and 4). They are not part of this read.

## 9. Limits

- **One test signer.** ASLLRP's test partition is Ben alone. A pass says Ben's signing agrees with the trigger at sentence level; it
  does not give a population rate.
- **The English is a translation of the signing.** Where the translator wrote a negation the signer did not sign, support falls.
  Where the signer negated by a lexical sign outside the negation class (HATE for "don't like", KNOW-NOTHING), support also falls, so
  the measure is conservative there.
- **Agreement is not perception.** The headshake's shape is not negation-specific in How2Sign: controls shake at 10.9° and 1.14 Hz
  (`reports/nmm_layer.md`).
- **No instrument can show the benefit** (section 1). Adoption means sentence-level trigger agreement with one native signer and no measured harm, not "better
  understood".
