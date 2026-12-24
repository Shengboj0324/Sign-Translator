# Timed vocabulary read: rule

**Declared 2026-12-24 01:34 UTC** (first declared 2026-12-24 00:45 UTC; that text still contained the word the declaration check refuses, so every pod's preflight refused before any read of this rule's sentences; re-declared with that wording removed and nothing else changed) by the coordinator under the owner's delegation, after two independent reviews (go with fixes: S1–S8, C1–C4) and an independent re-review (go with fixes: 1–6), all applied. Decision on the stacked-cache reuse: **reuse**, as declared in section 4 (both reviews found it legitimate; the sampling path is pinned by SHA-256 and checked on every pod). History: Written 2026-12-23 20:40 UTC; the two independent reviews' fixes (go with fixes: S1–S8, C1–C4) applied 2026-12-23 22:30 UTC (84f4583); the re-review's fixes (1–6) applied 2026-12-23 23:51 UTC (34dc45e), before any instrument read of this rule's sentences. The job refuses a declared read unless `TV_DECLARED` is this file's SHA-256 and the file passes `timed_vocab_read.check_declared`.

Eval only: nothing trains. The only generation is the word cache of the entries the stacked read's stored caches do not hold, made with the official recipe at the same draws and seeds (the stacked caches are reused, section 4). Code: `signtranslator/generation/timed_vocabulary.py` (the timing rule), `scripts/timed_vocab_read.py`, `runpod/fleet/timed_vocab_read.sh`, tests `tests/test_timed_vocab_read.py`.

**Why this read.** The declared stacked read (verdict `round20/stacked-read/verdict.json`) found official + finger filter F + vocabulary fixes V non-inferior and better on v1's likelihood margin (+0.0068, lower bound +0.0024), the sentence-specific margin (+0.0078, lower bound +0.0019) and BLEU (+0.063), with spotting unchanged. It failed only the wrist floor:
- pooled raw wrist speed 1.533 → 1.548, over the real-signer upper bound 1.546;
- the left hand, already outside, went further out: 1.621 → 1.637.

F alone moved no wrist reading (its six readings equal B's). All of the rise came from V: V adds signs (NOT from n't, digits, gated words) while the predicted sentence length T = max(0.5, −0.083 + 0.3691 × normalised English tokens) stays fixed, so the signs get fewer frames and the wrists move faster. The external audit (section 5.2, 8.3) predicted this density effect.

**The question.** On fresh sentences no instrument has read, is official + F + V_t (V's words, each added sign given its own time) non-inferior to the official form on instrument v1's likelihood margin over each form's own blank, and does it keep every guard, the wrist floor included? A further guard reads the sentences V changes on their own: there the arms differ by more than F, and a harm would be diluted in the pooled primary. If everything passes, the timed vocabulary fixes may join RC0.

## 1. The timing rule V_t

**The rule** (`timed_vocabulary.timed_frames`). Let F0 = round(24 T) be the official frame count. Let n0 and W0 be the official selection's sign count and body weight, and n and W the form's. The body weight is the sign-fitted plan's own total weight: the signs' isolated annotated weights a_k plus each transition's 0.714 × (a_k + a_k+1) / 2 (`compositional_grammar.fitted_plan`, the plan model of `stacked_read.bundle`). Then:

- the form's words equal the official words: **F0**;
- the official selection is empty (its form is the blank): **max(F0, ceil(24 n / 1.2824))**, where 1.2824 entries per second is the official form's median density on How2Sign train;
- otherwise: **max(F0, ceil(F0 × max(n / n0, W / W0)))**.

What this guarantees, per sentence:
- **density never rises:** the form's density n / F is never above the official n0 / F0;
- **no official sign loses frames:** the frames per unit of plan weight, F / W, are never below the official F0 / W0, so every official sign keeps at least its official frames, up to the plan's integer allocation;
- **added signs are paced like the rest:** each added sign gets frames at the official sentence's own scale;
- **never shorter:** the form is never shorter than the official one.

The rule reads only the text's two selections and the pinned plan model. So it is the same in every draw, and each form's blank is duration-matched to that form and sentence, never to a draw.

**Derivation: How2Sign c02/c04 train text only** (`timed_vocab_read.py derive`; text only, no instrument; 18,289 sentences, every train record). V changes 2,839 of them (15.5%). On the 2,815 of those with official words:

| Rule | Mean density (entries/s) | Against official | Sentences whose density rises | Sentences whose official signs lose plan scale | Seconds added, mean |
|---|---:|---:|---:|---:|---:|
| Official form | 1.2122 | 1 | | | |
| V untimed (the stacked read's) | 1.4273 | +17.7% | 100% | 100% | 0 |
| a: each added sign's in-context target (`target_seconds`, ASLLRP sentence median, else 0.3926 × annotated) plus one gap (0.1668 s): the brief's example | 1.3154 | +8.5% | 99.96% | 97.4% | 0.46 |
| b: density kept (F0 n / n0) | 1.2097 | −0.2% | 0% | 39.7% | 1.12 |
| c: plan weight kept (F0 W / W0) | 1.2118 | −0.03% | 50.9% | 0% | 1.10 |
| **d: max(b, c), the rule** | **1.1928** | **−1.6%** | **0%** | **0%** | **1.23** |

- **Why not a.** An added sign's in-context core plus a gap is 0.35–0.46 s. A sentence's official signing spends 0.82 s per sign (median), joins included. So rule a halves the density rise and keeps the other half. The ASLLRP word-bank durations (`round20/word-bank/durations/asllrp-gloss-timing-v1.json`) give the same picture: label core median plus overall gap median gives +9.8%.
- **Why not b or c alone.** Each holds one invariant and breaks the other in 40–51% of the changed sentences. Rule d holds both, at 0.11 s more per changed sentence than b.
- **With the modality mapping** (report-only form): V+M changes 6,940 train sentences (37.9%). Rule d gives density −1.6% against official there too, rising in 0%, with 0.97 s added on average.

**Motion check: train sentences, motion only, no instrument.**
- **Script:** the session scratchpad `tv/motion.py`, SHA-256 `221c4827…`, output `173b556a…`. The repo's `timed_vocab_read.py motion-check` computes the same readings for the declared forms.
- **Material:** 800 c02/c04 train sentences that V changes, every word in the stacked read's or the modality read's stored caches of draws 201–205 (complete indexes, read as word samples only), first 800 in a hashed order. Each is composed at draws 201–205 and read on the six span readings only, by `round15_compose_eval.span_readings`.
- **Bias:** choosing fully cached sentences favours frequent words.

Differences against the official form per changed sentence, in shoulder widths per second. Each cell gives the mean over the 5 draws, with the SD over draws in brackets.

| Reading | Official | V untimed | a | **d (V_t)** | V+M, d |
|---|---:|---:|---:|---:|---:|
| raw pooled | 1.572 | +0.269 [0.019] | +0.115 | **−0.068 [0.019]** | −0.081 |
| raw left | 1.592 | +0.207 [0.006] | +0.061 | **−0.112 [0.013]** | −0.123 |
| raw right | 1.551 | +0.331 [0.034] | +0.170 | **−0.024 [0.025]** | −0.039 |
| 3 Hz pooled | 1.241 | +0.164 [0.021] | +0.078 | **−0.043 [0.015]** | −0.055 |
| 3 Hz left | 1.274 | +0.125 [0.012] | +0.037 | **−0.079 [0.012]** | −0.087 |
| 3 Hz right | 1.208 | +0.203 [0.031] | +0.118 | **−0.006 [0.019]** | −0.022 |

- **V_t makes the changed sentences slower on five readings and about neutral on the right hand at 3 Hz** (+0.002, −0.006, −0.040, +0.007, +0.006 by draw). The added signs (NOT, THAT, THERE, digits) are right-hand signs. The time rule d gives every sign slows the left hand most.
- **Against the stacked read.** V changed 36 of the stacked read's 359 FLORES sentences (10.0%, from its stored draws). Times V's per-sentence effect here, that predicts +0.027 pooled raw and +0.021 left; the stacked verdict measured +0.015 and +0.016. So the motion check over-predicts V's rise by 1.3–1.8×, probably because its fully cached sentences favour frequent, fast function signs. Read its V_t figures as a direction and an order of magnitude.
- **These readings informed the rule (S8).** Rule d's form (the larger of b and c, rather than b or c alone) was chosen partly on these wrist readings. They were composed from the word samples of draws 201–205 on How2Sign train text, and this read reuses those draws' stacked caches. The train sentences are not this read's sentences, but the word samples overlap.

**W5's density–speed relation** (stored W5 split parts, scratchpad `w5/out/part_*.json`, the 494 a10 D20 clips with words). Raw pooled wrist speed against entries per predicted second:
- the fit: slope **1.236** shoulder widths per second per entry per second, r **0.848**, as the audit found;
- by hand: left 1.257, right 1.215; at 3 Hz the slope is 0.73.

It is a cross-sectional fit. Against the motion check it predicts:
- V: +0.327 (observed +0.269);
- a: +0.160 (observed +0.115);
- d: −0.035 (observed −0.068).

So it gets the direction and the rough size right, and under-predicts the slowdown.

**What V_t should do on this read's set** (text only, section 2's 800; V changes 10.1% of them). Densities, in entries per second:

| Form | Density | Against official |
|---|---:|---:|
| official | 1.2313 | |
| V untimed | 1.2574 | +0.0261 |
| V_t | 1.2297 | −0.0016 |
| V_t + M | 1.2284 | −0.0029 |

Expected pool-wide wrist effect of V_t, from the motion check (share × per-sentence effect):

| Reading | V_t | V untimed, for comparison |
|---|---:|---:|
| raw pooled | −0.007 | +0.027 |
| raw left | −0.011 | +0.021 |
| raw right | −0.002 | +0.034 |
| 3 Hz pooled | −0.004 | +0.017 |
| 3 Hz left | −0.008 | +0.013 |
| 3 Hz right | −0.001 | +0.021 |

W5's relation predicts −0.002 for V_t on every raw reading and +0.032 for V untimed.

## 2. Forms and strata

Every form is composed by the stacked read's engine (`stacked_read.compose_one`'s path, here `compose_at`) on the official base (`--core-margin 0.1`, no squeeze cap), from the same draw's cache, each at its own frame count. F is candidate_v1's finger filter E (5 Hz, 4th order, `configs/rc0/candidate_v1.json`, canonical SHA-256 `6a1dcc80…`) on the composed state.

| Form | Words | Frames | Role | Strata |
|---|---|---|---|---|
| **B** | official selection | F0 (predicted) | the base: the stacked read's B | both |
| **B+F+Vt** | candidate_v1's (gate v1's free fixes on its G1 targets, its 17 admitted entries, no spelling; `round20/vocab-gate/gate.json`, `cbbde609…`) | the rule's | **the decision arm** | both |
| **B+F+t** | official selection | B+F+Vt's | report only: the timing without V's words. Against B+F+Vt it isolates V's words at equal timing; against B, the timing and F | both (read where V changes the plan) |
| **B+F+V** | candidate_v1's | F0 | report only: the stacked read's B+F+V on this set; against B+F+Vt it isolates the timing | natural |
| **B+F+Vt+M** | B+F+Vt's options plus the modality mapping, fix targets = gate v1's united with gate v2's (`d607ff8d…`; 405 targets) | the rule's, against the official words | report only | natural |

- **The blank is duration-matched per form.** Each form's margin is own minus the blank at that form's own length, as `stacked_read.read_forms` builds it. Predicted timing now differs between arms by design: B+F+Vt is longer than B in every sentence V lengthens.
- **Off in every form, as in the stacked read:** the NMM layer and the meaning guard.
- **Reads are not repeated for identical states.**
  - B and B+F+Vt are read on every sentence of both strata.
  - Every other form of a sentence's stratum is read only where its words or frames differ from B+F+Vt's. Elsewhere its state is B+F+Vt's (same words, same frames, same filter), so it takes B+F+Vt's reads, marked `copied_from`. The control checks every copy is identical and only where the states are.
  - A form outside a sentence's stratum is neither composed nor read.
  - Per draw that is 2,947 reads: B 1,170, B+F+Vt 1,170, B+F+t 451, B+F+V 81, B+F+Vt+M 75.

## 3. Sentences: two pinned strata of fresh OpenASL captions

**Source:** OpenASL v1.0 captions (`openasl-v1.0.tsv`, `e7e1559b…`), as the modality read. No model of this project trained on OpenASL and no instrument read it. Licence CC BY-NC-ND 4.0: the sets stay in the private store.

**Excluded from both** (`timed_vocab_read.eligible`, mechanical, in this order):
1. **Videos:** every video the modality read excluded: YouTube-ASL's id list (`ca562273…`) and every `video_id` of r10, r14b and r19.
2. **Empty texts, and repeats** of a normalised text.
3. **Texts:**
   - every text the modality read excluded: r10, r14b, r19, ASL STEM Wiki, the G4 manifest, FLORES dev and devtest, D20, C20, the rater draw, the stacked read's 359;
   - **the modality read's 600** (its stored set, SHA-256 `e1d6c3a85f8e8410d7644d7ff10b3eadd86dada05b936e22ce959565c96e3bf0`, pinned). The modality read was stopped (2026-12-23 19:48 UTC), but its sentences were partly read, so they stay out.
   - The reserve, the 1,000 and the 300 are How2Sign val records of r10.
4. **Length:** 3–40 tokens.

**Counts** (dry run on R2, 2026-12-23; text only, no instrument):

| Step | Rows |
|---|---:|
| OpenASL rows | 98,420 |
| In a YouTube-ASL or project video | 71,289 |
| Empty | 3 |
| Repeated text | 2,093 |
| An excluded text | 1,010 (the modality read's 600; r10 285, r14b 323, r19 406, STEM 1, D20 2, C20 2; a text may sit in several) |
| Outside 3–40 tokens | 692 |
| **Pool** | **23,333** |

**The natural set** (`sentence-set`): the pool-wide estimand.
- The pool ordered by SHA-256(`timed-vocab-read|` + OpenASL clip id), at most 2 per video, the first **800**, from **522 videos**.
- SHA-256 `790dc77ddc9eb8c08124e4aa32d7278bbf7248f6e1193ac6c14c2a6aa349ceca`, stored write-once at `round20/timed-vocab-read/inputs/fresh-set.json` by the first pod.
- Text-only facts: V changes 81 sentences (10.1%), every one lengthened; V+M changes 143 (17.9%); 8 have an empty official selection.
- **The pooled primary and its guards read this set only.**

**The changed stratum** (`sentence-set`, `draw_changed`): power for the changed-subset guard (section 5). It never enters the pooled primary.
- **Drawn from** the same pool outside the natural set's clips: captions whose plan V (candidate_v1's options) changes (`v_changes`, text only), at most 2 per video, the first **370**.
- **Order:** videos the natural set does not use come first, then its videos. The disjoint videos run out at 272 under the cap; 98 sentences come from natural-set videos. Within each tier the order is SHA-256(`timed-vocab-read|changed|` + clip id).
- A shared video is one cluster of the guard's bootstrap.
- 269 videos; 364 of the 370 are lengthened by the rule. The other 6 have an empty official selection and need no more than F0 frames.
- SHA-256 `8620e2220ba760f2146d6678625ba682622d8aae6b8acc3b7b8bf16f470aabb6`, stored write-once at `round20/timed-vocab-read/inputs/changed-set.json`.
- **The changed subset** = the natural set's 81 V-changed sentences + the stratum's 370 = **451 sentences**.

**Limits, stated before any read:**
- pretrained text parts may have seen such captions; the read is paired, so this enters both arms;
- the captions are translations of ASL;
- text only: no real or monocular form is read;
- out of How2Sign's domain, as FLORES was, but closer in register;
- the changed stratum is a selected subpopulation (captions with n't, digits or gated words). Its guard speaks for those sentences, not for the pool.

## 4. Draws and caches: the stacked read's draws, reused

- **Draws 201–232**, the stacked read's 32 draws.
- **The modality read is not used for caches.** It was stopped on 2026-12-23 at 19:48 UTC (its premise failed: the stacked verdict kept RC0 official), and it will store no more caches. This read neither waits for its caches nor reads them.
- **Each draw's cache has two pinned parts:**
  - **The stacked read's stored cache of that draw: declared reuse.** It holds all 794 entries of `inputs/entries.json` (`1ddc043a…`), best of 16, with a chosen sample for every entry. At the dry run all 32 were stored and complete (`stacked_complete`).
  - **This read's extra cache of the 353 entries the stacked caches lack, built here** (`round20_word_cache.py run --entries-file --draw K`, under `round20/timed-vocab-read/caches/draw<K>/`, or a declared retry folder, below).
- **The recipe:** W14b step 30000, gains on, guidance 1.5, part temperatures 1.1/1.1/1.1/1.0, 16 samples, v3d's choice.
- **The seeds** are `rerank_seeds(draw_seed(e, K), 16)`: per entry and draw, independent of any sentence.
- **What the reuse rests on: the same code, seed and recipe, GPU nondeterminism aside.** A stacked cache entry and one this read would make share:
  - the entry;
  - the seed (entry and draw);
  - the recipe (every key, checked);
  - the sampling code. No commit after the stacked read's code (2c7471d, 2026-12-21) touches the sampling path. The plan refuses unless each of its seven files still has the SHA-256 it had at 13ea125 (`SAMPLING_SHA`: `round20_word_cache.py`, `round20_lib.py`, `evaluate_text_to_motion.py`, `exposure_diagnostic.py`, `validate_sign_recognizer.py`, `generation/motion_rvq.py`, `generation/rerank.py`).

  A GPU may sample other bits from the same seeds (`round20_word_cache.py` says so), so the union is a draw of the same generator under the same recipe, not a bit-identical copy. If the review rejects the reuse, the alternative is to build all 940 entries: about 5.2 L40S-hours per draw, about $180 more.
- **Refused** (`cache_misses`): unless:
  - every recipe key agrees across the two parts;
  - both parts are draw K and best of 16;
  - no entry is in both;
  - every needed entry is in one.
- **Retry folders, declared.** The extra cache is built in four shards.
  - A failed shard never stops its siblings: each finishes and stores its shard file.
  - The risk is a shard that dies after writing sample files but before its shard file. A rerun on another device may sample other bits, which `round20_word_cache.py` refuses ("exists with other content"), and that would block the draw for good.
  - So a draw's build goes to the first folder of `caches/draw<K>/`, `caches/draw<K>-r1/`, `-r2/`, … (to `-r9`) that is either empty or holds no sample file unnamed by a stored shard file ("orphans"; `extra_folder`, `orphans`). A folder with orphans is never built in again.
  - **Exactly one extra cache is accepted per draw: the lowest-n folder holding a complete `index.json`** (`complete_extra`).
- **The control also requires:**
  - the extra cache's key to be that accepted index, recorded in `control.json` as `extra_cache`;
  - its entries to be exactly the entry list's extra entries.

  The verdict re-checks both against the store for every draw.
- **The verdict also requires** every shard's entry list to be the stored `inputs/entries.json`, and every extra cache to be built from the stored `inputs/extra.json`.
- **The plan pins** each stacked index by SHA-256 and refuses an incomplete one.
- **Reuse costs independence.** This read shares word samples with the stacked read, so their results correlate through the draws. It never opens the stacked read's draws, consensus, logs or verdict. The store refuses every key under `round20/stacked-read/` except its set, entry list and caches of draws 201–232, and every key under `round20/modality-read/` except its set (`timed_vocab_read.allowed`).

## 5. Reads and the decision

**Per draw, form and sentence read:**
- v1's hypothesis;
- the own and deranged reference log-likelihood per token. The derangement (seed 0) runs within each stratum, so the natural set's deranged references come from the natural set only (`stratum_maps`; with one stratum it is `read_forms`'s);
- the blank's own log-likelihood at the form's own length;
- recogniser v2 own-word and next-sentence recall, the next sentence of the sentence's own stratum;
- the six span readings.

These are the stacked read's reads, in its blocks of 32.

**Units and bounds:** the 32 draws and the videos of the sentences a condition reads.
- Every bound is a two-way percentile bootstrap resampling draws and videos independently: **10,000** resamples, seed 0, one set of resamples per condition's sentence set (`resamples_of`; `modality_read.twoway`, W5's `twoway_mean` with videos for sentences).
- BLEU uses `twoway_bleu` on the same resamples.

**Primary (P1), the natural set only.** Likelihood margin over blank, B+F+Vt minus B, paired per draw and sentence: (own − blank@own length)(B+F+Vt) − (own − blank@own length)(B). Non-inferiority: the one-sided 97.5% lower bound must be above **−0.015 nats**.

**Guards (all required):**
- **Changed subset (S1).** The same likelihood margin, B+F+Vt minus B, on the 451 sentences V changes (both strata). Two-way bootstrap over the draws and those sentences' videos; the lower bound must be above **−0.03 nats**. On the other 719 natural sentences the arms differ only by F, so a harm to V_t's own sentences is diluted about ninefold in the pooled primary. This guard reads it undiluted.
- **Sentence-specific margin** (natural set): (own − deranged), paired, lower bound above **−0.015 nats**.
- **Spotting** (natural set, S2): own-word recall minus next-sentence recall, paired, 95% lower bound above **−0.02**. The difference is taken because a longer form gets more recogniser windows, which can raise both recalls.
- **BLEU** (natural set): per draw, B+F+Vt's corpus BLEU minus B's; lower bound above **−0.50**.
- **Wrist floor (W5's rule, the stacked read's; natural set):** compares B+F+Vt's six span readings with B's (each the mean over draws of the sentence mean).
  - If all six of B's lie inside the pinned real-signer span (`w5_variant_verdict.SPAN`, `78909b93…`), all six of B+F+Vt's must too.
  - Otherwise, none of B+F+Vt's may lie further outside than B's.

**Adoption.**
- **If P1 and every guard pass:** the timed vocabulary fixes may join RC0. A configuration that switches them on (candidate_v1's words with V_t timing) must cite this verdict and needs its own review. This read changes no running form by itself.
- **Otherwise:** RC0 stays on the official form.

**Report only, deciding nothing:**
- **Superiority (P2)**, fixed sequence after P1: the same lower bound above 0.
- **The raw own and raw blank differences** of the decision pair (S3), on the natural set and on the changed subset: what each side of the margin did.
- **On the changed subset (S3):**
  - B+F+Vt against B+F+t: V's words at equal timing;
  - B+F+t against B: the timing and F with the official words.
- **On the natural set, with every guard:**
  - B+F+V against B: the stacked comparison on this set; its wrist floor is expected to fail here as on FLORES;
  - B+F+Vt against B+F+V: what the timing alone does;
  - B+F+Vt+M against B, and against B+F+Vt.
- **Each form's margin over blank** on the natural set.
- **The density read** (natural set): each form's mean density and frames, and the share of sentences whose density rises against B. That share is 0 for the timed forms by the rule; the control checks it per sentence.

**Refused (no verdict written):**
- a control naming another rule than the declared SHA-256;
- draws read by more than one code digest, or by other code than the verdict's;
- a bootstrap other than 10,000;
- a draw not final;
- the sets not 800 natural and 370 changed sentences;
- a stored plan other than the one this code makes then, including the sampling path's pinned SHA-256s.

**Void (a verdict is written, nothing is adopted, not retried):**
- a control miss:
  - another plan, entry list, either set or their order, or another empty-selection density;
  - a cache part not this draw's official one, a stored part not the plan's, or an extra cache not the draw's accepted one (the lowest-n complete `caches/draw<K>[-r<n>]/`) or not holding exactly the extra entries;
  - a form missing, or not the sentence's stratum's forms;
  - words or frames other than the entry list's;
  - a sentence whose timing breaks the rule (`check_timing`): an untimed form off F0; B+F+V and B+F+Vt with other words; the official words not kept in order; B+F+t not the official words at B+F+Vt's frames; a timed form not at `timed_frames`, shorter than B, denser than B, or with fewer frames per unit of plan weight;
  - a copy where the state is not B+F+Vt's, or a copy whose reads differ;
  - a likelihood missing;
- a smoke's read among the draws;
- a shard not the sets' sentences in order and strata;
- a shard read from another entry list than the stored one, or an extra cache built from another list than the stored one, or not the draw's accepted one;
- any form's frames, or its blank's likelihoods, differing between draws (another environment).

## 6. Power and size

**The planning model, from the stacked verdict's stored figures** (B+F+V against B on 359 FLORES sentences × 32 draws, its two-way SE and the SD of its 32 per-draw means; `planning_figures`). Per draw and sentence:

D = truth + sᵢ + d_u, where:
- SE² = sd_pd² / 32 + s² / 359;
- the residual is folded into d_u (conservative: it does not shrink with more sentences);
- 20% of sᵢ is shared by a video's sentences, a third of the videos holding two.

| Condition | Stacked SE | Per-draw SD | Sentence SD s | Draw SD |
|---|---:|---:|---:|---:|
| Likelihood margin | 0.00243 | 0.00222 | 0.0455 | 0.00222 |
| Sentence-specific | 0.00348 | 0.00233 | 0.0655 | 0.00233 |
| Spotting (recall − mismatched recall; from its stored draws) | 0.00117 | 0.00327 | 0.0192 | 0.00327 |

BLEU uses its per-draw SD of 0.110, scaled to the set's size.

**V's share is the same on both sets.** V changed 10.0% of the stacked read's FLORES sentences (36 of 359, from its stored draws) and changes 10.1% of the natural set. So the stacked figures need no inflation. The stress case doubles the sentence SDs.

**The natural set** (`timed_vocab_read.py power`: 1,000 simulated reads per cell, 1,000 resamples each, decided as the verdict decides; Monte Carlo SE about 0.005 on a level). 800 sentences, 32 draws, truth 0 unless stated. Each cell gives draw SD as planned / doubled.

| Sentence SD | Level of P1's bound | P1 passes | P1, truth −0.005 | Specific | **Joint pass, wrist floor excluded** |
|---|---|---|---|---|---|
| as the stacked read | 0.030 / 0.025 | 1.00 / 1.00 | 0.999 / 0.999 | 1.00 / 0.999 | **1.00 / 0.999** |
| doubled (stress) | 0.027 / 0.030 | 0.99 / 0.99 | 0.82 / 0.82 | 0.84 / 0.83 | **0.84 / 0.83** |

Spotting and BLEU passed in every simulated read.

- **S6, the stress case.** If OpenASL's per-sentence spread is twice FLORES's, the sentence-specific guard fails a harmless V_t in about one read in six. P1 holds at truth 0, but at a true −0.005 it fails in about one read in five.
- **S5.** The joint pass covers P1, the sentence-specific, spotting and BLEU guards only. It excludes the wrist floor and the changed-subset guard.

**The changed subset** (`simulate_changed`). The model is built from the stacked read's 36 V-changed FLORES sentences (`CHANGED_PLANNING`, from its stored draws):
- B+F+V − B margin mean +0.077;
- SD over sentences of the sentence means 0.121;
- residual SD 0.101;
- SD of the per-draw means 0.0157, taken as a pure draw effect that does not shrink (conservative).

In the simulation, videos are clustered as in the natural set, there are 32 draws, the margin is −0.03, and each cell is 1,000 reads.

| Changed sentences | Sentence SD | Level | SE | Passes at truth 0 | at −0.02 | at −0.025 | at −0.03 | at −0.035 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 300 | ×1 | 0.023 | 0.0080 | 0.958 | 0.249 | 0.099 | 0.023 | 0.006 |
| 300 | ×1.5 | 0.023 | 0.0115 | 0.745 | 0.152 | 0.074 | 0.023 | 0.010 |
| **451 (this read)** | **×1** | **0.030** | **0.0067** | **0.996** | **0.336** | **0.120** | **0.030** | **0.003** |
| 451 | ×1.5 | 0.031 | 0.0095 | 0.881 | 0.214 | 0.080 | 0.031 | 0.008 |
| 600 | ×1 | 0.034 | 0.0060 | 0.999 | 0.378 | 0.129 | 0.034 | 0.005 |
| 600 | ×1.5 | 0.032 | 0.0084 | 0.956 | 0.217 | 0.098 | 0.032 | 0.010 |

- **Why 451.**
  - The natural set alone gives 81 changed sentences, far too few: at 81 the SE is about 0.014.
  - At 451 the guard passes a harmless V_t with probability 0.996 under the stacked read's figures, and 0.88 if the spread is half as large again.
  - 600 would buy 0.96 in that stress case, at 150 more sentences × 3 forms per draw.
- **Smallest detectable harm.** With the stacked read's figures, the guard fails with probability 0.88 at a true −0.025 nats and 0.97 at −0.03. So it catches a harm of about 0.026 nats on the changed sentences with probability 0.9, and about 0.018 nats half the time.
- **The guard's level.** At truth 0 the bound lies above the truth in 0.023 (300 sentences), 0.030 (451) and 0.034 (600) of reads with the planned spread. Pooled, that is about 0.029 ± 0.003, consistent with the nominal 0.025 (Monte Carlo SE about 0.005 per cell). The margin (−0.03 nats) and the one-sided 0.025 level stay as declared.

**The wrist floor (S5).** It is not simulated. It compares means over 25,600 natural-set sentence reads, without inference.
- **From section 1's motion check:** V_t's expected pool-wide effect is negative on five readings (−0.004 to −0.011), against a noise of the realised mean of about 0.001–0.0015. On those readings B+F+Vt lies below B with near certainty.
- **On the right hand at 3 Hz the effect is about −0.0006 ± 0.0014,** so B+F+Vt lands above B there in about a third of reads.
- **When that matters.** Only if B's 3 Hz right reading on OpenASL lies outside the span (upper bound 1.289), or within about 0.003 of it. B's 3 Hz right was 1.117 on FLORES and 1.208 on the motion check's train sentences. A short-caption set could run faster, and no figure of this set exists to say.
- **The risk, stated before any read:** if B's 3 Hz right sits near 1.289, the floor is close to a coin flip on that reading and may block a V_t that is otherwise sound.

## 7. Running it: write-once, first read stands (the stacked read's conventions)

**Pods:** at most five L40S (`GPU_STRICT=1 GPU="NVIDIA L40S"`), $5.45/h, with no other project pod running. Pod p reads draws 201+p, 206+p, … (pods 0–1 seven draws, pods 2–4 six).

**Smoke first, per pod.** Nothing decides on it.
1. **a10's stored D20 composition reproduced by this read's engine:** `compose_at` at the official frames stands in for `compose_one`. Plan and motion row must match exactly, and the blank's likelihood within 1e-3.
2. **Every form on the first 5 How2Sign c02 train sentences where V adds a sign,** on draw 201's stacked cache plus a 4-sample extra cache under `smoke/`: the declared two-part path.

**Preflight:**
- the declared SHA;
- nothing standing outside `smoke/`, `partial/`, `logs/`, `void/`, `started/`, `inputs/`, `caches/`, `draws/`;
- no void;
- every stored control by this code in this environment record;
- a cause after any earlier declared run;
- a start marker without its log refuses, unless named abandoned with "pod <id>";
- every seen draw named in `RECOVER_DRAWS`.

**Every phase resumes (C1):**
- the sets, the entry lists and the plan are stored write-once, and a rerun must rebuild them byte-identical;
- a stored cache shard is kept and not rebuilt (`round20_word_cache.py` refuses to write it again), so a rerun builds only the missing shards;
- a failed shard does not stop its siblings, and a folder with orphan sample files moves the draw's build to the next retry folder (section 4);
- a stored cache index skips the draw's cache;
- a final draw is not read again, and a seen one is only recovered.

**Extra caches may run first** (`TV_CACHE_ONLY=1`). No instrument reads a fresh sentence there, and they need no plan.

**The plan** (`inputs/plan.json`, written once, byte-identical for every pod) names:
- the candidate's SHA-256, the finger filter and both gates;
- the union's target hash;
- the timing constants (empty-selection density 1.2824, the duration pin, the stage-2 model);
- the stacked entry list;
- every stacked cache index's SHA-256;
- the sampling path's seven pinned SHA-256s;
- both sets, and the changed-subset margin.

The verdict refuses unless the stored plan equals the plan this code makes then.

**Per draw:**
- extra cache (if not stored), run, control, then upload to `draws/draw{K}/` (the shard, then `control.json` last);
- a control miss writes a void marker and promotes the failed draw;
- any void marker stops every pod before its next draw;
- a failure uploads to `partial/<run>/` only; a draw seen there is only ever recovered.

**Verdict** (CPU): `verdict.json` last of all, with this file's SHA-256, its declaration time, the plan's SHA-256 and both sets' counts.

**No outcome figure** goes to stdout or a log.

**Timeouts:**

| Step | Timeout |
|---|---|
| Extra cache shard | 3 h |
| Draw run | 4 h |
| Control | 15 min |
| Upload | 20 min |
| Smoke check | 1 h |
| Verdict | 3 h |
| Other steps | 30 min |

**Budget:** 44 h per pod, checked before every draw.

## 8. Compute (estimate; nothing has run)

| Item | Estimate |
|---|---|
| Extra cache per draw | 353 entries × 16 samples = 5,648 samples at W5's 2,892 per L40S-hour: 1.95 h |
| Read per draw | 2,947 sentence-form reads at the stacked read's measured all-in 1.8–2.6 s per sentence-form (2,600–3,700 s per draw of 4 × 359, cache stored): 1.5–2.1 h |
| Per draw | 3.4–4.1 h |
| 32 draws | 109–131 L40S-hours |
| Smokes (five pods) | about 3 h |
| **Total** | **about 112–134 L40S-hours, about $122–146** at $1.09/h |
| Of which: the changed stratum | about 1,110 reads and 52 extra entries per draw: about 27–35 L40S-hours, about $30–38 |
| Worst case (1.5×) | about $220 |
| Wall time | about 24–29 h on five pods at $5.45/h (seven draws on pods 0–1) |
| Verdict | CPU, under 4 h (seven BLEU bootstraps dominate) |

**Commands, after the declaration** (from `~/.sign-translator-ops`; the bundle frozen at the declaring commit):

```
GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh tv-smoke "TV_PHASE=draws TV_POD=0 SMOKE=1 bash runpod/fleet/timed_vocab_read.sh"
for p in 0 1 2 3 4; do   # five L40S, $5.45/h, no other project pod running
  GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh tv-p$p "TV_PHASE=draws TV_POD=$p TV_DECLARED=<sha256> bash runpod/fleet/timed_vocab_read.sh" &
done; wait
CPU=8 DISK=50 bash run_job_pod.sh tv-verdict "TV_PHASE=verdict TV_DECLARED=<sha256> bash runpod/fleet/timed_vocab_read.sh"
```

**Keys:** under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/timed-vocab-read/`.

## 9. Known when written, and open points

**Known:**
- the stacked verdict's figures, and its stored draws' per-sentence figures on its V-changed sentences (the introduction and section 6);
- the rule's train-text derivation and motion check (section 1);
- W5's density–speed fit;
- both sets' text-only counts and the simulated power.

**Not known:** any instrument's read of any sentence of either set, and any wrist reading of them (none was computed).

**Doubts:**
- **The right hand at 3 Hz is about neutral under V_t** (section 6). If OpenASL's official right-hand speed sits at the span's edge, the floor is a coin flip on that reading.
- **The motion check over-predicts V's rise by 1.3–1.8×** against the stacked read, and its sentences are biased toward frequent words. It also informed the rule's form (S8).
- **V_t lengthens changed sentences by about 1.2 s.** A longer sentence can read differently to v1 for reasons other than density. The duration-matched blank removes the clock part only; B+F+t separates the timing from the words (report only).
- **The changed stratum shares 98 sentences' videos with the natural set.** The bootstrap clusters them; the stratum is a selected subpopulation.
- **The deployed form needs its own configuration change.** Its predicted length is no longer the text's alone but the rule's; rc_translate does not implement V_t yet.
- **Code digest.** `provenance.code_digest` covers every `scripts/*.py`. Merging this read into main changes the digest of any job bundled from main afterwards.
- **The stacked-cache reuse rests on the sampling code being unchanged** (section 4, pinned). The review should confirm it, or choose the full rebuild (about $180 more).

**Before declaring (done 2026-12-24 00:45 UTC):**
- a re-review of the fixes: go with fixes 1–6, applied in 34dc45e;
- the decision on reusing the stacked caches: reuse.
