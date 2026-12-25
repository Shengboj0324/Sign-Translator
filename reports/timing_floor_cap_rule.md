# Timing floor and cap read: rule

**Status: DRAFT, not yet declared.** Written 2026-12-25 UTC. It needs an independent review before it is declared. Declaring it means replacing this one line with the declaration line (`**Declared YYYY-MM-DD HH:MM UTC**`) and changing nothing else. The job refuses a declared read unless `TFC_DECLARED` is this file's SHA-256 and the file passes `timing_floor_cap_read.check_declared` (no unfinished marker in its first 4,000 bytes).

Eval only: nothing trains. The only generation is the word cache of the 137 entries that neither the stacked read's stored caches nor the timed read's stored extra caches hold. It uses the official recipe at the same draws and seeds. Code: `signtranslator/generation/timing_floor_cap.py` (the rule T*), `scripts/timing_floor_cap_read.py`, `runpod/fleet/timing_floor_cap_read.sh`, tests `tests/test_timing_floor_cap_read.py`.

**Why this read.** RC0 is `configs/rc0/candidate_v2.json` (canonical SHA-256 `b142e5a4…`): the official form, finger filter F, and the vocabulary fixes timed by V_t (`timed_vocabulary.timed_frames`). The timed vocabulary read switched it on (verdict `round20/timed-vocab-read/verdict.json`, SHA-256 `09c0d858…`). Two timing defects remain:

- **I053, over-expansion.** V_t keeps every official sign's plan scale. When the official plan is one light sign, the official form stretches that sign far past its isolated length, and V_t gives every added sign the same stretch. "Here's another one." goes from 25 to 129 frames. On How2Sign c02/c04 train text, V_t's frames over the official frames have a median of 1.13, p95 1.78, p99 2.94 and a maximum of 8.0 on the sentences V changes. 3.6% of those sentences run over 2× the official length.
- **I054, compression.** The length is predicted from the English text alone: T = max(0.5, −0.083 + 0.3691 × normalised tokens). The sign-fitted plan divides it over the signs by weight, and nothing keeps a sign's core from being resampled far below its own length. Example: "tree" alone gets 12 frames, while TREE's core spans 25 frames (frames 12–36 of its 50-frame clip).

**The question.** On fresh sentences no instrument has read, are RC0's words at T* non-inferior to RC0 on instrument v1's likelihood margin over each form's own blank, and do they keep every guard? The guards include the wrist floor; a length precondition (no more sentences over twice the official length than RC0) is met before reading. If everything passes, T* may replace V_t's timing in RC0.

## 1. The rule T*

`timing_floor_cap.star_frames`. Notation:
- F0 is the official frame count, round(24 T).
- F_Vt is V_t's frame count for the form's words.
- The form's signs k have plan weights a_k (the sign-fitted plan's isolated annotated seconds) and sign-fitted cores of c_k frames.

The rule:

1. **Cap:** F_cap = min(F_Vt, max(F0, ceil(1.75 × F0))).
2. **Floor:** F* = the smallest F ≥ F_cap at which `compositional_grammar.fitted_plan` gives every sign k at least ceil(0.365 × c_k) core frames. This is the plan the composition renders. **A single-sign form** (exactly one selected entry) is an isolated, citation-form utterance: its one sign is floored at its whole core, c_1 frames (`SINGLE_FRACTION` 1.0, section 1.4).

A form with no word is the blank: the cap only. A sign's core c_k is `compositional.fraction_window` on its generated clip of round(24 × its listed seconds) frames: the entry's ASLLVD fraction (else the pooled one), widened by the official 0.1 s margin on each side. This is exactly the window `round15_stage2.sign_core` cuts, and `timing_floor_cap.core_frames` is tested equal to it on 3,000 random clips. The rule reads only the text's selections and the pinned plan model. So it is the same in every draw, and each form's blank is duration-matched per form and sentence.

What T* guarantees, per sentence:
- **The floor never raises density:** it only adds frames.
- **The floor takes precedence over the cap: T* may exceed 1.75 × F0.** It does in 0.39% of train sentences and, text only, in 3 natural, 6 changed-stratum and 3 capped-stratum sentences.
- **The cap removes only frames V_t added,** and never goes below the official length.
- **No sign is squeezed below 0.365 of its own core; a single sign is not squeezed at all.** One caveat: the allocation is not monotone in F. F* is the smallest length that holds the floor, and F* + 1 may not hold it. The control checks F* itself.

### 1.1 The floor's fraction: 0.365

Source: ASLLRP train utterances, the stage-2 model's own fit records (`round15_stage2_fit.fit_model`, `prep["train"]`). There are 9,114 timed occurrences of a vocabulary entry. For each, the ratio is the sign's continuous duration over the entry's sign-fitted span. The span is the annotated sign's position (end − start fraction) on its generated clip.

The composition resamples the whole core window, sign and margins, by one factor. So that factor is compared with the sign's own real compression.

Per-occurrence quantiles of continuous duration over the sign-fitted span (`timing_floor_cap_read.py derive`):

| Position | n | p10 | p25 | **p50** | p75 | p90 |
|---|---:|---:|---:|---:|---:|---:|
| all | 9,114 | 0.131 | 0.226 | **0.3654** | 0.522 | 0.720 |
| first | 1,075 | 0.075 | 0.186 | 0.329 | 0.464 | 0.602 |
| medial | 7,055 | 0.132 | 0.223 | 0.349 | 0.494 | 0.654 |
| final | 980 | 0.247 | 0.414 | 0.583 | 0.829 | 1.065 |
| single-sign utterance | 4 | | | 0.475 | | |

**The declared fraction is the median, 0.3654, rounded to 0.365:** no sign is squeezed in time beyond what a real signer's median continuous production of it does. The pooled ASLLRP continuous sign has a median of 0.234 s, and its isolated citation forms are longer. Two alternatives were tried on train text and not chosen:
- **A position-aware floor** (final sign 0.583, others 0.345) changes 47% of train sentences and adds 0.85 s per train sentence on average (the declared floor: 0.25 s). The plan can lengthen the final sign only by lengthening the whole sentence.
- **The p25 (0.226)** would bind on almost no sentence.

### 1.2 The cap's ratio: 1.75

Source: How2Sign train, signers c02 and c04 (18,289 records, every train record with a text). For each record, the real sentence's seconds (`continuous.seconds`) over its predicted seconds. Quantiles: p50 0.928, p90 1.500, **p95 1.746**, p99 2.608.

**The declared ratio is the p95, 1.746, rounded to 1.75:** V_t may lengthen a sentence only as far as 19 in 20 real train sentences run over their prediction. No evaluation set is read. The r10 manifest's How2Sign records are: train c02 17,945 and c04 344 (the only ones read); val c01 1,142, c03 1,627 and c05 327; test c00 92; heldout_official 3,019. D20, C20, the rater draw and the reserve are val records of c01, c03 and c05. FLORES, OpenASL and the timed read's sets are not touched. **The p95 is an in-sample residual:** these are the duration model's own fit records, almost all one signer (c02). On train text the cap binds on 0.79% of sentences.

### 1.3 What T* does on train text (text only, no instrument; 18,289 sentences)

Each column is one form's frames against RC0's (B+F+Vt), all on RC0's words. Density is selected entries per predicted second. The predicted wrist effect is W5's slope (1.236 shoulder widths per second per entry per second, raw pooled) times the mean density change.

| | RC0 (V_t) | cap alone | floor alone | **T\*** |
|---|---:|---:|---:|---:|
| sentences whose frames change | | 0.79% | 19.7% | **20.5%** |
| frames / official: p95, p99, max | 1.20, 1.65, 8.0 | 1.20, 1.65, 1.76 | 1.41, 1.83, 8.0 | **1.41, 1.75, 2.38** |
| over 2× the official length: all / V-changed | 0.56% / 3.59% | 0% / 0% | 0.63% / 3.66% | **0.08% / 0.07%** |
| mean density (RC0 1.2792) | | +0.0018 | −0.0568 | **−0.0550** |
| sentences whose density rises against RC0 | | 0.79% | 0% | 0.79% |
| predicted wrist, raw pooled | | +0.002 | −0.070 | **−0.068** |
| seconds added where the form changes | | −1.91 | +1.27 | **+1.14** |

- **The cap alone fixes I053's examples:**
  - "Here's another one.": 129 → 44 frames;
  - "There's also 100 grits.": 236 → 58;
  - "You can't lie to yourself.": 148 → 74;
  - the digit list "1 and 2, 3, …": 1,256 → 275.
- **The cap raises density only on the 0.79% it shortens** (+0.002 pooled). **The floor lowers density everywhere it binds.** Net: T* lowers the mean density by 0.055 entries per second, so the cap does not re-create untimed V's wrist rise (+0.327 predicted for V on its changed sentences, section 1 of the timed rule).
- **Alternatives, the same train text** (each changes one constant of T*):

| Variant | Changes | Over 2× official: all / V-changed | Max ratio | Density vs RC0 | Predicted wrist | Seconds added where changed |
|---|---:|---:|---:|---:|---:|---:|
| **T\* (cap 1.75, floor 0.365)** | **20.5%** | **0.08% / 0.07%** | **2.38** | **−0.055** | **−0.068** | **+1.14** |
| floor at the per-entry median 0.452 | 44.8% | 0.60% / 0.74% | 2.86 | −0.144 | −0.178 | +1.89 |
| cap at p90 (1.50) | 21.0% | 0.08% / 0.07% | 2.38 | −0.054 | −0.066 | +1.09 |
| cap at p99 (2.61) | 20.0% | 0.63% / 3.66% | 2.64 | −0.057 | −0.070 | +1.22 |

- **When the choice criterion was fixed.** The medians (floor) and the p95 (cap) were chosen on 2026-12-25, after the train-text figures of the position-aware floor and of the p90, p95 and p99 caps had been seen, and before the dry run counted any OpenASL sentence. No OpenASL figure informed either constant. The table above was added at the review; it did not change the choice.
- **What drives the floor:** light entries whose annotated weight is far below their generated core. The binding sign in the 3,460 train sentences the continuous floor (0.365, before section 1.4's single-sign floor) changes:
  - ONE 745 (weight 0.2 s, core 13 frames);
  - THAT 309;
  - FIRST 248;
  - GO 225;
  - BECAUSE 134;
  - ALSO 134.
- **By length:** the continuous floor binds in 0% of one-token sentences and in 15–28% of every longer length; the single-sign floor (section 1.4) adds 150 sentences with one selected entry.
- **I054's example:** "tree" alone goes from 12 to 25 frames, its whole core, by the single-sign floor (section 1.4). The continuous floor alone would keep it at 12 (12/25 = 0.48 ≥ 0.365).

### 1.4 A single sign: its whole core

**`SINGLE_FRACTION` 1.0 is a design choice, not a derived figure.** This rule's first version kept "tree" at 12 frames and said the ASLLRP single-sign median (0.475) did not support lengthening single words; the coordinator then asked for citation timing for one-sign inputs, and this section reverses that call by design. The evidence below is indirect, and the How2Sign figure is biased upward (a one-entry sentence also holds signs the selection does not cover).

A form with exactly one selected entry is an isolated, citation-form utterance, not continuous signing, so the continuous compression of section 1.1 does not apply. Its one sign is floored at its whole sign-fitted core (`SINGLE_FRACTION` 1.0): the core of its generated clip, which is itself a citation production, is not squeezed. With one sign the plan has no transitions, so F* = max(F_cap, c_1).

Evidence (non-evaluation material only):
- **How2Sign c02/c04 train:** the 666 sentences whose RC0 selection has exactly one entry run, in real time, a median 1.78× that entry's core (p25 0.87, p75 3.03). So a real one-entry utterance is longer than the core in about four of five cases; RC0 gives fewer frames than the core in 22.5% of them.
- **The generated clip** is produced at the entry's typical isolated (citation) length; its core window is that production's own sign, margins included.
- **Against:** ASLLRP's 4 single-sign train utterances have a median ratio of 0.475 (section 1.1). Four is too few to set a fraction.

Effect: the single-sign floor changes 150 train sentences (0.82% of 18,289) beyond the continuous floor. Against the continuous floor alone, T*'s mean density falls by a further 0.005 entries per second and its predicted raw pooled wrist effect by a further 0.006 (all figures in section 1.3 include it). On this read's sets (text only): 26 natural sentences have one entry and the single-sign floor changes 1 of them; 7 of the changed stratum's 300 (all of its 7 one-entry sentences); none of the capped stratum. The natural set's predicted wrist effect moves from −0.0660 to −0.0663.

## 2. Forms

All forms are RC0's words (candidate_v1's options: gate v1's free fixes on its targets, its 17 admitted entries, no spelling) with finger filter E (5 Hz, 4th order). Each is composed by the stacked read's engine at its own frame count (`timed_vocab_read.compose_at`, the official base, `--core-margin 0.1`, no squeeze cap). The NMM layer and the meaning guard are off, as in the timed read. The forms differ in frames only.

| Form | Frames | Role |
|---|---|---|
| **B+F+Vt** | V_t's | RC0, the base |
| **B+F+Vt\*** | T*'s | **the decision arm** |
| B+F+Vt+floor | V_t's, floored, no cap | report only |
| B+F+Vt+cap | V_t's, capped, no floor | report only |

- **Reads are not repeated for identical states.**
  - RC0 is read on every sentence.
  - B+F+Vt* is read only where its frames differ from RC0's.
  - A report form is read only where its frames differ from both decision forms.
- **Elsewhere a form's state is that form's** (same words, frames and filter), so it takes those reads, marked `copied_from`. The control checks every copy is identical and only where the frames are.
- **Each form's margin is own minus the blank at that form's own length** (duration-matched).

## 3. Sentences: three pinned strata of fresh OpenASL captions

**Source:** OpenASL v1.0 captions (`openasl-v1.0.tsv`), as the timed read. Licence CC BY-NC-ND 4.0: the sets stay in the private store.

**Excluded, in this order** (`timed_vocab_read.eligible`):
1. Every video the timed read excluded.
2. Empty and repeated texts.
3. Every text the timed read excluded: r10, r14b, r19, ASL STEM Wiki, the G4 manifest, FLORES dev and devtest, D20, C20, the rater draw, the stacked read's 359, the modality read's 600 (`e1d6c3a85f8e8410d7644d7ff10b3eadd86dada05b936e22ce959565c96e3bf0`).
4. **The texts of both of the timed read's sets** (natural `790dc77ddc9eb8c08124e4aa32d7278bbf7248f6e1193ac6c14c2a6aa349ceca`, 800; changed `8620e2220ba760f2146d6678625ba682622d8aae6b8acc3b7b8bf16f470aabb6`, 370).
5. Length outside 3–40 tokens.

**Counts** (dry run on R2, 2026-12-25; text only, no instrument):

| Step | Rows |
|---|---:|
| OpenASL rows | 98,420 |
| In a YouTube-ASL or project video | 71,289 |
| Empty | 3 |
| Repeated text | 2,093 |
| An excluded text | 2,180 (timed natural 800, timed changed 370, modality 600, r10 285, r14b 323, r19 406, STEM 1, D20 2, C20 2; a text may sit in several) |
| Outside 3–40 tokens | 692 |
| **Pool** | **22,163** |

**The natural set:** the pool-wide estimand.
- The pool ordered by SHA-256(`timing-floor-cap-read|` + clip id), at most 2 per video, the first **800** (515 videos).
- SHA-256 `6c94f80068d83d05c272919298aec170b53b777e678d1266258bbb4bfc592a23`.
- Text only: T* changes 159 of them (19.9%); the cap binds in 4; 8 have an empty selection; 26 have one entry.
- **The primary and every guard but the changed-subset guard read this set only.**

**The changed stratum:** power for the changed-subset guard; it never enters the primary.
- Pool captions outside the natural set's clips whose T* frames differ from RC0's (text only), at most 2 per video, videos the natural set does not use first, each tier ordered by SHA-256(`timing-floor-cap-read|changed|` + clip id), the first **300**.
- 197 videos, none shared with the natural set; the cap binds in 3; 7 have one entry.
- SHA-256 `ce33751d86829b83427c7a355b2dfd4a0f9b616362923ed7835bddc644f77d18`.
- **The changed subset** = the natural set's 159 + the stratum's 300 = **459 sentences**.

**The capped stratum:** report only.
- Captions outside both sets' clips where the cap binds, at most 2 per video, videos neither uses first, each tier ordered by SHA-256(`timing-floor-cap-read|capped|` + clip id), the first **100**.
- 84 videos; 97 of the 100 share a video with the natural or changed set (the cap binds in few captions, and the disjoint videos run out).
- SHA-256 `3344a1fbd25e413b9e6bbd44feff5c4fac4617e2d0081845bae3282748fba6a4`.
- Without it the cap's own effect would rest on about 7 sentences.

**Limits, stated before any read:**
- captions are translations of ASL, out of How2Sign's domain;
- pretrained text parts may have seen such captions (paired: both arms);
- text only, no real form is read;
- the changed and capped strata are selected subpopulations;
- the length precondition is text only, so it is known to hold before reading (section 5).

## 4. Draws and caches: two stored parts reused, one built

- **Draws 201–232**, the stacked read's 32.
- **Each draw's cache has three pinned parts:**
  1. **The stacked read's stored cache** of the draw (794 entries, pinned by SHA-256 in the plan and checked complete), as the timed read reused it.
  2. **The timed read's stored extra cache** of the draw: 353 entries, built from its `inputs/extra.json` (`3ccce1e3…`), best of 16. Each of the 32 accepted indexes is pinned by SHA-256 in code (`TIMED_CACHES`; all in the first folder `caches/draw<K>/`) and checked complete.
  3. **This read's extra cache** of the 137 entries both lack, built here under `caches/draw<K>/` or a declared retry folder (the timed read's mechanics: four shards; a failed shard never stops its siblings; a folder with orphan sample files is never built in again; the lowest-n complete index is the accepted one).
- **The recipe:** W14b step 30000, gains on, guidance 1.5, part temperatures 1.1/1.1/1.1/1.0, 16 samples, v3d's choice. The seeds are `rerank_seeds(draw_seed(e, K), 16)`, per entry and draw.
- **What the reuse rests on:** the same code, seed and recipe, GPU nondeterminism aside. The plan refuses unless each of the sampling path's seven files still has the SHA-256 it had at 13ea125 (`timed_vocab_read.SAMPLING_SHA`).
- **`cache_misses` refuses unless:** every recipe key agrees across the three parts; all are draw K and best of 16 (the smoke's extra part: 4); the timed part is built from the timed read's extra list; no entry is in two parts; every needed entry is in one.
- **The store allows from the timed read only:** its two sets (texts, for exclusion), its extra list and its caches of draws 201–232. Never its draws, logs, plan or verdict (`timing_floor_cap_read.allowed`).
- **Reuse costs independence:** this read shares word samples with the stacked and timed reads, so their results correlate through the draws.

## 5. Reads and the decision

**Per draw, form and sentence read** (the timed read's reads, `timed_vocab_read.read_subsets`):
- v1's hypothesis;
- own and deranged reference log-likelihood per token (the derangement within each stratum);
- the blank's log-likelihood at the form's own length;
- recogniser v2 own-word and next-sentence recall (within the stratum);
- the six span readings.

**Bounds:** every bound is a two-way percentile bootstrap over the 32 draws and the videos of the sentences a condition reads: **10,000** resamples, seed 0. BLEU uses `twoway_bleu` on the same resamples.

**Primary (P1), the natural set.** Likelihood margin over blank, B+F+Vt* minus B+F+Vt, paired per draw and sentence. Non-inferiority: the one-sided 97.5% lower bound must be above **−0.015 nats**.

**Guards (all required):**
- **Changed subset.** The same margin on the 459 sentences T* changes (natural and changed strata). The lower bound must be above **−0.03 nats**. On the other 641 natural sentences the states are identical and the difference is exactly 0, so the primary is diluted about fivefold.
- **Sentence-specific margin** (natural): own − deranged, lower bound above **−0.015 nats**.
- **Spotting** (natural): own-word recall minus next-sentence recall, 95% lower bound above **−0.02**.
- **BLEU** (natural): per-draw corpus BLEU difference, lower bound above **−0.50**.
- **Wrist floor** (W5's rule, natural): B+F+Vt*'s six span readings against RC0's.
  - If all six of RC0's lie inside the pinned real-signer span, all six of T*'s must too.
  - Otherwise none may lie further outside.
  - On the timed read's set RC0 read raw pooled 1.658 and raw left 1.722, both outside the span (upper bounds 1.546 and 1.615).

**The changed-subset guard is the real test; P1 is close to decorative.** 80% of the natural set is identical in both arms, so P1 is diluted fivefold: under the ×2 stress it still passes 0.855 of reads even when every changed sentence is −0.03 nats worse (section 6).

**Precondition, met before reading (not a guard):** the length precondition. On the natural set, B+F+Vt*'s share of sentences over **2× the official** frames must be at most **1%** and at most RC0's share. It is text only. `inputs` (before any spend) and the plan refuse to start if it fails, and the verdict re-reads it on the stored frames (refused if it fails) and reports it under "preconditions met before reading". The dry run found RC0 4 of 800 (0.50%) and T* 1 of 800 (0.13%).

**Adoption.**
- **If P1 and every guard pass:** T* may replace V_t's timing in RC0. A configuration that switches it on must cite this verdict and needs its own review.
- **Otherwise:** RC0 keeps V_t.

**Report only, deciding nothing:**
- superiority (P2), **on the duration-matched margin only**: the same lower bound above 0;
- **the raw own and raw blank differences** of the decision pair, on the natural set and on the changed subset, the changed subset also split into floor-lengthened and cap-shortened sentences (what each side of the margin did: a longer form lowers both, as the timed read's B+F+t against B showed, −0.040 and −0.039 nats);
- **declared now:** if on the changed subset the raw blank difference is negative (the blank fell) and raw blank's drop exceeds raw own's drop by more than **0.015 nats**, the outcome text states that the non-inferiority rests partly on the blank reading worse at the longer length. That excess (raw own minus raw blank) equals the changed-subset margin difference, so the statement fires only when the margin's gain comes with a falling blank. The duration-matched margin still decides; no raw-own guard is added;
- on the changed subset: the floor alone and the cap alone against RC0;
- on the capped stratum: T* and the cap alone against RC0;
- on every sentence the cap binds: the cap alone;
- on the natural set: the floor alone against RC0 with every guard;
- each form's margin over blank, frames, density, frames-over-official quantiles and share over 2×, per subset.

**Refused (no verdict written):**
- a control naming another rule than the declared SHA-256;
- draws read by more than one code digest, or by other code than the verdict's;
- a bootstrap other than 10,000;
- a draw not final;
- strata not 800, 300 and 100;
- a stored plan other than the one this code makes then.
- the length precondition failing on the plan or on the read's stored frames.

**Void (a verdict is written, nothing is adopted, not retried):**
- a control miss:
  - another plan, entry list, set or order, or rule constant;
  - a cache part not this draw's (the stored parts not the plan's pinned ones, the timed part not from its extra list, the extra part not the accepted lowest-n folder or not exactly the extra entries);
  - a form missing;
  - words, frames or official frames other than the entry list's;
  - a timing record breaking the rule (`check_timing`: RC0 not V_t's frames; T* not the cap then the floor; a report form not its rule; a form shorter than official; a T* core below its floor);
  - a copy where the frames differ, or whose reads differ;
  - a likelihood missing;
- a smoke's read among the draws;
- another entries or extra list than the stored ones;
- any form's frames or blank likelihoods differing between draws.

## 6. Power and size

**The planning model** comes from the timed read's stored verdict (`09c0d858…`), "changed: B+F+t against B". That comparison put the official words at V_t's longer frames against the official length, a timing-only change of +1.2 s on average over 451 sentences × 32 draws, as T* against RC0 is (+1.18 s where it binds). Figures:
- difference −0.0008;
- two-way SE 0.004053;
- SD of the 32 per-draw means 0.005046;
- so a sentence SD of 0.0840 (`timed_vocab_read.planning_figures`).

The draw SD is not shrunk (conservative). 20% of the sentence effect is shared within a video. An unchanged natural sentence contributes exactly 0.

**Simulated** (`timing_floor_cap_read.py power`; 1,000 reads per cell, 1,000 resamples each, decided as the verdict decides; Monte Carlo SE about 0.005 on a level). Natural set 800 with 19.75% changed. Changed-subset guard at −0.03 nats:

| Changed subset | Sentence SD | SE | Passes at truth 0 | at −0.02 | Level at −0.03 | P1 passes at −0.03 on the changed |
|---:|---|---:|---:|---:|---:|---:|
| 300 | ×1 / ×1.5 / ×2 | 0.0052 / 0.0077 / 0.0103 | 1.000 / 0.978 / 0.820 | 0.479 / 0.255 / 0.162 | 0.028 / 0.029 / 0.029 | 1.000 / 0.971 / 0.846 |
| **458 (this read: 459)** | **×1 / ×1.5 / ×2** | **0.0043 / 0.0063 / 0.0084** | **1.000 / 0.994 / 0.946** | 0.668 / 0.356 / 0.223 | 0.023 / 0.023 / 0.024 | 1.000 / 0.983 / 0.855 |
| 600 | ×1 / ×1.5 / ×2 | 0.0037 / 0.0055 / 0.0073 | 1.000 / 1.000 / 0.983 | 0.790 / 0.461 / 0.295 | 0.028 / 0.029 / 0.030 | 1.000 / 0.970 / 0.859 |

- **Why 459.**
  - The natural set alone gives 159 changed sentences: SE about 0.007.
  - At 458–459 the guard passes a harmless T* with probability ≥ 0.946 even if OpenASL's spread is twice the planning figure. That meets the ≥ 0.9 target at the declared −0.03 margin.
  - 600 buys 0.983 in that stress case, at 142 more sentences × 2 reads per draw.
- **P1** passes with probability at least 0.997 at truth 0 in every cell: 80% of the natural set is identical in both arms, so its difference there is exactly 0. It passes 0.855 even at −0.03 on every changed sentence under ×2 stress, so it is close to decorative; the changed-subset guard is the real test.
- **Independence simplifications.** The simulation draws the natural set and the changed subset independently. In the read they share the draw effect (the same 32 draws) and 159 sentences (the natural set's changed ones are in both), and its video layout is a planned one (a third of videos holding two sentences), not the sets' own. These simplifications only affect the joint pass rate of P1 and the changed guard. Every guard must pass on its own, so each guard's pass rate above is what matters, and those are simulated as the verdict decides them.
- **The sentence-specific, spotting and BLEU guards** were not simulated. They passed the timed read's B+F+Vt against B with lower bounds +0.0040, −0.0022 and +0.020, on a comparison that moved V's words as well as the timing. Here the words do not move.
- **The wrist floor** is not simulated: it compares means over 25,600 natural-set reads.
  - Text only, T* lowers the natural set's mean density from 1.2539 to 1.2003 entries per second (−0.054).
  - W5's slope predicts −0.066 raw pooled (−0.039 at 3 Hz).
  - The noise of the realised mean is about 0.001–0.0015, so T* is predicted below RC0 on every reading.

## 7. Running it: write-once, first read stands (the timed read's conventions)

**Pods:** at most five L40S (`GPU_STRICT=1 GPU="NVIDIA L40S"`), $5.45/h, with no other project pod running. Pod p reads draws 201+p, 206+p, … (pods 0–1 seven draws, pods 2–4 six).

**Smoke first, per pod.** Nothing decides on it.
1. a10's stored D20 composition reproduced by this read's engine.
2. Every form on up to 7 How2Sign c02 train sentences (the first 5 T* changes, the first where the cap binds, the first single-sign one T* changes), on draw 201's stacked and timed caches plus a 4-sample extra cache under `smoke/`: the declared three-part path.

**Preflight:**
- the declared SHA;
- nothing standing outside `smoke/`, `partial/`, `logs/`, `void/`, `started/`, `inputs/`, `caches/`, `draws/`;
- no void;
- every stored control by this code in this environment record;
- a cause after any earlier declared run;
- a start marker without its log refuses unless named abandoned with "pod <id>";
- every seen draw named in `RECOVER_DRAWS`.

**Every phase resumes:**
- the sets, entry lists and plan are stored write-once and must rebuild byte-identical;
- stored cache shards are kept;
- a final draw is not read again;
- a seen one is only recovered.

**Extra caches may run first** (`TFC_CACHE_ONLY=1`): no instrument reads a fresh sentence there.

**The plan** (`inputs/plan.json`, write-once) names:
- RC0's and candidate_v1's SHA-256s and RC0's switch;
- the finger filter and both gates;
- the timing constants (cap 1.75, floor 0.365, core margin 0.1, empty-selection density 1.2824, the duration pin, the stage-2 model);
- the stacked entry list and the timed extra list;
- every stored cache index's SHA-256 (stacked and timed);
- the sampling path's seven SHA-256s;
- the three sets;
- the guards' constants;
- the length precondition, as met on the natural set.

The verdict refuses unless the stored plan equals the plan this code makes then.

**Per draw:** extra cache (if not stored), run, control, then upload to `draws/draw{K}/` (shard, then `control.json` last).
- A control miss writes a void marker and promotes the failed draw.
- Any void marker stops every pod before its next draw.
- A failure uploads to `partial/<run>/` only.

**Verdict** (CPU): `verdict.json` last of all. No outcome figure goes to stdout or a log.

**Timeouts:** cache shard 3 h, draw run 4 h, control 15 min, upload 20 min, smoke check 1 h, verdict 3 h, other steps 30 min.

**Budget:** 30 h per pod, checked before every draw.

## 8. Compute (estimate; nothing has run)

| Item | Estimate |
|---|---|
| Extra cache per draw | 137 entries × 16 samples = 2,192 samples at W5's 2,892 per L40S-hour: 0.76 h |
| Read per draw | 1,762 sentence-form reads (RC0 1,200, T* 559, cap alone 3, floor alone 0) at the stacked read's measured 1.8–2.6 s each: 0.88–1.27 h |
| Per draw | 1.64–2.03 h |
| 32 draws | 52–65 L40S-hours |
| Smokes (five pods) | about 3 h |
| **Total** | **about 55–68 L40S-hours, about $60–74** at $1.09/h |
| Worst case (1.5×) | about $111 |
| Wall time | about 12–15 h on five pods at $5.45/h (seven draws on pods 0–1) |
| Verdict | CPU, under 3 h |

**Commands, after the declaration** (from `~/.sign-translator-ops`; the bundle frozen at the declaring commit `<c>`, the same bundle on every command):

```
bash make_bundle_at.sh <c> code-tfc-<c>.tgz
BUNDLE=code-tfc-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh tfc-smoke "TFC_PHASE=draws TFC_POD=0 SMOKE=1 bash runpod/fleet/timing_floor_cap_read.sh"
for p in 0 1 2 3 4; do   # five L40S, $5.45/h, no other project pod running
  BUNDLE=code-tfc-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh tfc-p$p "TFC_PHASE=draws TFC_POD=$p TFC_DECLARED=<sha256> bash runpod/fleet/timing_floor_cap_read.sh" &
done; wait
BUNDLE=code-tfc-<c>.tgz CPU=8 DISK=50 bash run_job_pod.sh tfc-verdict "TFC_PHASE=verdict TFC_DECLARED=<sha256> bash runpod/fleet/timing_floor_cap_read.sh"
```

**Keys:** under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/timing-floor-cap-read/`.

## 9. Known when written, and open points

**Known:**
- the timed read's verdict figures (sections 1 and 6);
- T*'s train-text derivation (section 1);
- the three sets' text-only counts, densities and length shares;
- the simulated power.

**Not known:** any instrument's read of any sentence of the three sets, and any wrist reading of them.

**Doubts:**
- **The single-sign floor's evidence is indirect.** How2Sign one-entry sentences contain unselected signs too, so their real length over-states the one sign's time; ASLLRP's 4 single-sign utterances (median 0.475) point the other way. Its effect on this read is small (1 natural sentence, 7 in the changed stratum).
- **The floor adds +1.14 s where it binds, through light entries** (ONE, THAT, FIRST). The plan scales every sign to give one light sign its floor. A per-sign plan reweighting would add fewer seconds but changes the plan model, which is outside this rule.
- **The floor's median is occurrence-weighted.** The median of per-entry medians is 0.452; frequent short function signs pull the pooled median down.
- **The cap's p95 is an in-sample residual** of the duration model's own fit records, almost all one signer (c02); it binds on 0.79% of train.
- **The timing-only planning figure comes from V_t's lengthening** (+1.2 s on V's sentences). T*'s changed sentences are other sentences; the ×2 stress column covers a wider spread.
- **The capped stratum shares 97 of its 100 sentences' videos** with the other sets. It is report only and bootstrapped on its own videos.
- **A sign's core is nominal:** the generated clip's frames at its listed seconds (float32 rounding could differ by a frame at an exact half).
- **Reuse of two stored caches** rests on the sampling path being unchanged since 13ea125 (pinned and checked).
- **Code digest.** `provenance.code_digest` covers every `scripts/*.py` and `signtranslator/`. Merging this read into main changes the digest of any job bundled from main afterwards.
- **The deployed form needs its own configuration change** (rc_translate does not implement T*).
