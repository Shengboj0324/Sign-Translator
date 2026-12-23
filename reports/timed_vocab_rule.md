# Timed vocabulary read: rule (DRAFT)

**DRAFT, not yet declared.** Written 2026-12-23 20:40 UTC, before any instrument read of this rule's sentences. It needs an independent review of the code and this rule before it is declared; the job refuses a declared read unless `TV_DECLARED` is this file's SHA-256 and the file no longer reads as a draft (`timed_vocab_read.check_declared`).

Eval only: nothing trains. The only generation is the word cache of the entries the stacked read's stored caches do not hold, made with the official recipe at the same draws and seeds (the stacked caches are reused, section 4). Code: `signtranslator/generation/timed_vocabulary.py` (the timing rule), `scripts/timed_vocab_read.py`, `runpod/fleet/timed_vocab_read.sh`, tests `tests/test_timed_vocab_read.py`.

**Why this read.** The declared stacked read (verdict `round20/stacked-read/verdict.json`) found official + finger filter F + vocabulary fixes V non-inferior and better on v1's likelihood margin (+0.0068, lower bound +0.0024), the sentence-specific margin (+0.0078, lower bound +0.0019) and BLEU (+0.063), with spotting unchanged. It failed only the wrist floor:
- pooled raw wrist speed 1.533 → 1.548, over the real-signer upper bound 1.546;
- the left hand, already outside, went further out: 1.621 → 1.637.

F alone moved no wrist reading (its six readings equal B's). All of the rise came from V: V adds signs (NOT from n't, digits, gated words) while the predicted sentence length T = max(0.5, −0.083 + 0.3691 × normalised English tokens) stays fixed, so the signs get fewer frames and the wrists move faster. The external audit (section 5.2, 8.3) predicted this density effect.

**The question.** On fresh sentences no instrument has read, is official + F + V_t (V's words, each added sign given its own time) non-inferior to the official form on instrument v1's likelihood margin over each form's own blank, and does it keep every guard, the wrist floor included? If it does, the timed vocabulary fixes may join RC0.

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
- **The stacked read is reproduced by these numbers.** FLORES's changed share, about 6.4% (the stacked rule, section 3), times V's per-sentence effect predicts +0.017 pooled raw and +0.013 left. The stacked verdict measured +0.015 and +0.016.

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

## 2. Forms

Every form is composed by the stacked read's engine (`stacked_read.compose_one`'s path, here `compose_at`) on the official base (`--core-margin 0.1`, no squeeze cap), from the same draw's cache, each at its own frame count. F is candidate_v1's finger filter E (5 Hz, 4th order, `configs/rc0/candidate_v1.json`, canonical SHA-256 `6a1dcc80…`) on the composed state.

| Form | Words | Frames | Role |
|---|---|---|---|
| **B** | official selection | F0 (predicted) | the base: the stacked read's B |
| **B+F+Vt** | candidate_v1's (gate v1's free fixes on its G1 targets, its 17 admitted entries, no spelling; `round20/vocab-gate/gate.json`, `cbbde609…`) | the rule's | **the decision arm** |
| **B+F+V** | the same | F0 | report only: the stacked read's B+F+V on this set; against B+F+Vt it isolates the timing |
| **B+F+Vt+M** | B+F+Vt's options plus the modality mapping, fix targets = gate v1's united with gate v2's (`d607ff8d…`; 405 targets) | the rule's, against the official words | report only |

- **The blank is duration-matched per form.** Each form's margin is own minus the blank at that form's own length, as `stacked_read.read_forms` builds it. Predicted timing now differs between arms by design: B+F+Vt is longer than B in every sentence V changes.
- **Off in every form, as in the stacked read:** the NMM layer and the meaning guard.
- **Reads are not repeated for identical states.** B and B+F+Vt are read on every sentence. B+F+V and B+F+Vt+M are read only where their words or frames differ from B+F+Vt's. Elsewhere their state is B+F+Vt's (same words, same frames, same filter), so they take B+F+Vt's reads, marked `copied_from`. The control checks every copy is identical and only where the states are. On the 800: B+F+V is read on 81 sentences and B+F+Vt+M on 75.

## 3. Sentences: fresh OpenASL captions

**Source:** OpenASL v1.0 captions (`openasl-v1.0.tsv`, `e7e1559b…`), as the modality read. No model of this project trained on OpenASL and no instrument read it. Licence CC BY-NC-ND 4.0: the set stays in the private store.

**Excluded** (`timed_vocab_read.eligible`, mechanical, in this order):
1. **Videos:** every video the modality read excluded: YouTube-ASL's id list (`ca562273…`) and every `video_id` of r10, r14b and r19.
2. **Empty texts, and repeats** of a normalised text.
3. **Texts:**
   - every text the modality read excluded: r10, r14b, r19, ASL STEM Wiki, the G4 manifest, FLORES dev and devtest, D20, C20, the rater draw, the stacked read's 359;
   - **the modality read's 600** (its stored set, SHA-256 `e1d6c3a85f8e8410d7644d7ff10b3eadd86dada05b936e22ce959565c96e3bf0`, pinned).
   - The reserve, the 1,000 and the 300 are How2Sign val records of r10.
4. **Length:** 3–40 tokens.

There is **no arm filter**: the estimand is the pool-wide effect.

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

**The set** (`sentence-set`):
- the pool ordered by SHA-256(`timed-vocab-read|` + OpenASL clip id), at most 2 per video, the first **800**, from **522 videos**;
- SHA-256 `790dc77ddc9eb8c08124e4aa32d7278bbf7248f6e1193ac6c14c2a6aa349ceca`, stored write-once at `round20/timed-vocab-read/inputs/fresh-set.json` by the first pod;
- each pod rebuilds it from the pinned inputs and refuses any byte difference;
- splits: 774 train, 18 test, 8 valid (OpenASL's own; no model used them).

**Text-only facts of the set:**
- V changes 81 sentences (10.1%), every one of them lengthened;
- V+M changes 143 (17.9%);
- 8 sentences have an empty official selection;
- 835 entries over all forms.

**Limits, stated before any read:**
- pretrained text parts may have seen such captions; the read is paired, so this enters both arms;
- the captions are translations of ASL;
- the set is text only: no real or monocular form is read;
- the set is out of How2Sign's domain, as FLORES was, but closer in register.

## 4. Draws and caches: the stacked read's draws, reused

- **Draws 201–232**, the stacked read's 32 draws.
- **The modality read is not used for caches.** It was stopped on 2026-12-23 at 19:48 UTC (its premise failed: the stacked verdict kept RC0 official), and it will store no more caches. This read neither waits for its caches nor reads them. It keeps the modality read's 600 sentences excluded (section 3), because they were partly read.
- **Each draw's cache has two pinned parts:**
  - **The stacked read's stored cache of that draw: declared reuse.** It holds all 794 entries of `inputs/entries.json` (`1ddc043a…`), best of 16, with a chosen sample for every entry. At the dry run all 32 were stored and complete (`stacked_complete`).
  - **This read's extra cache of the 301 entries the stacked caches lack, built here** (`round20_word_cache.py run --entries-file --draw K`).
- **The recipe:** W14b step 30000, gains on, guidance 1.5, part temperatures 1.1/1.1/1.1/1.0, 16 samples, v3d's choice.
- **The seeds** are `rerank_seeds(draw_seed(e, K), 16)`: per entry and draw, independent of any sentence.
- **Why the reuse is byte-identical input.** A stacked cache entry and one this read would make share:
  - the entry;
  - the seed (entry and draw);
  - the recipe (every key, checked);
  - the sampling code. No commit after the stacked read's code (2c7471d, 2026-12-21) touches `round20_word_cache.py`, `round20_lib.py`, `evaluate_text_to_motion.py`, `exposure_diagnostic.py`, `validate_sign_recognizer.py`, `generation/motion_rvq.py` or `generation/rerank.py`, nor the model and tokenizer packages. The plan records each of these files' SHA-256 (`SAMPLING_PATH`).
  
  So the union of the two parts is the cache one run of draw K would make. If the review rejects the reuse, the alternative is to build all 835 entries: about 4.6 L40S-hours per draw, about $160 more.
- **Refused** (`cache_misses`): unless:
  - every recipe key agrees across the two parts;
  - both parts are draw K and best of 16;
  - no entry is in both;
  - every needed entry is in one.
- **The plan pins** each stacked index by SHA-256 and refuses an incomplete one.
- **Reuse costs independence.** This read shares word samples with the stacked read, so the two reads' results correlate through the draws. It never opens the stacked read's draws, consensus, logs or verdict. The store refuses every key under `round20/stacked-read/` except its set, entry list and caches of draws 201–232, and every key under `round20/modality-read/` except its set (`timed_vocab_read.allowed`).

## 5. Reads and the decision

**Per draw, form and sentence read:**
- v1's hypothesis;
- the own and deranged reference log-likelihood per token (derangement over the whole set, seed 0);
- the blank's own log-likelihood at the form's own length;
- recogniser v2 own-word and next-sentence recall;
- the six span readings.

These are the stacked read's reads, in its blocks of 32.

**Units and bounds:** the 32 draws and the set's 522 videos.
- Every bound is a two-way percentile bootstrap resampling draws and videos independently: **10,000** resamples, seed 0, one set of resamples for every condition (`modality_read.resamples` and `twoway`, W5's `twoway_mean` with videos for sentences).
- BLEU uses `twoway_bleu` on the same resamples.

**Primary (P1).** Likelihood margin over blank, B+F+Vt minus B, paired per draw and sentence: (own − blank@own length)(B+F+Vt) − (own − blank@own length)(B). Non-inferiority: the one-sided 97.5% lower bound must be above **−0.015 nats**.

**Guards (all required):**
- **Sentence-specific margin:** (own − deranged), paired, lower bound above **−0.015 nats**.
- **Spotting:** recogniser v2 own-word recall, paired, 95% lower bound above **−0.02**.
- **BLEU:** per draw, B+F+Vt's corpus BLEU minus B's; lower bound above **−0.50**.
- **Wrist floor (W5's rule, the stacked read's):** compares B+F+Vt's six span readings with B's (each the mean over draws of the sentence mean).
  - If all six of B's lie inside the pinned real-signer span (`w5_variant_verdict.SPAN`, `78909b93…`), all six of B+F+Vt's must too.
  - Otherwise, none of B+F+Vt's may lie further outside than B's.

**Adoption.**
- **If P1 and every guard pass:** the timed vocabulary fixes may join RC0. A configuration that switches them on (candidate_v1's words with V_t timing) must cite this verdict and needs its own review. This read changes no running form by itself.
- **Otherwise:** RC0 stays on the official form.

**Report only, deciding nothing:**
- **Superiority (P2)**, fixed sequence after P1: the same lower bound above 0.
- **B+F+V against B, with every guard:** the stacked comparison on this set. Its wrist floor is expected to fail here as on FLORES.
- **B+F+Vt against B+F+V:** what the timing alone does to the margin, the guards and the six readings.
- **B+F+Vt+M against B, and against B+F+Vt.**
- **Each form's margin over blank.**
- **The density read:** each form's mean density and frames, and the share of sentences whose density rises against B. That share is 0 for the timed forms by the rule; the control checks it per sentence.

**Refused (no verdict written):**
- a control naming another rule than the declared SHA-256;
- draws read by more than one code digest, or by other code than the verdict's;
- a bootstrap other than 10,000;
- a draw not final;
- a stored plan other than the one this code makes then.

**Void (a verdict is written, nothing is adopted, not retried):**
- a control miss:
  - another plan, entry list, set or order, or another empty-selection density;
  - a cache part not this draw's official one, or a stored part not the plan's;
  - a form missing;
  - words or frames other than the entry list's;
  - a sentence whose timing breaks the rule (`check_timing`: an untimed form off F0; B+F+V and B+F+Vt with other words; the official words not kept in order; a timed form not at `timed_frames`, shorter than B, denser than B, or with fewer frames per unit of plan weight);
  - a copy where the state is not B+F+Vt's, or a copy whose reads differ;
  - a likelihood missing;
- a smoke's read among the draws;
- any form's frames, or its blank's likelihoods, differing between draws (another environment).

## 6. Power and size

**The planning model, from the stacked verdict's stored figures** (B+F+V against B on 359 FLORES sentences × 32 draws, its two-way SE and the SD of its 32 per-draw means; `timed_vocab_read.planning_figures`). Per draw and sentence:

D = truth + sᵢ + d_u, where:
- SE² = sd_pd² / 32 + s² / 359;
- the residual is folded into d_u (conservative: it does not shrink with more sentences);
- 20% of sᵢ is shared by a video's sentences, a third of the videos holding two.

| Condition | Stacked SE | Per-draw SD | Sentence SD s | Draw SD |
|---|---:|---:|---:|---:|
| Likelihood margin | 0.00243 | 0.00222 | 0.0455 | 0.00222 |
| Sentence-specific | 0.00348 | 0.00233 | 0.0655 | 0.00233 |
| Spotting | 0.00096 | 0.00272 | 0.0156 | 0.00272 |

BLEU uses its per-draw SD of 0.110, scaled to the set's size.

**OpenASL's V share is higher** (10.1% against FLORES's 6.4%). The sentence SDs are therefore also run inflated by √(10.1/6.4) = 1.26, and as a stress case by 2.52.

**Simulated** (`timed_vocab_read.py power`: 1,000 simulated reads per cell, 1,000 resamples each, decided as the verdict decides; Monte Carlo SE about 0.005 on a level). 32 draws, truth 0 unless stated. Each cell gives draw SD as planned / doubled.

| Sentences | Sentence SD | Level of P1's bound | P1 passes | P1, truth −0.005 | Specific | **All simulated pass (joint)** |
|---:|---|---|---|---|---|---|
| 400 | ×1.26 | 0.031 / 0.033 | 0.999 / 0.999 | 0.90 / 0.89 | 0.93 / 0.92 | **0.93 / 0.92** |
| 600 | ×1.26 | 0.019 / 0.024 | 1.00 / 1.00 | 0.98 / 0.97 | 0.98 / 0.98 | **0.98 / 0.98** |
| **800** | ×1 | 0.030 / 0.025 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | **1.00 / 1.00** |
| **800** | ×1.26 | 0.029 / 0.026 | 1.00 / 1.00 | 0.99 / 0.99 | 0.998 / 0.995 | **0.998 / 0.995** |
| **800** | ×2.52 | 0.028 / 0.029 | 0.94 / 0.94 | 0.64 / 0.63 | 0.67 / 0.66 | **0.67 / 0.66** |
| 1,000 | ×2.52 | 0.027 / 0.027 | 0.97 / 0.97 | 0.73 / 0.72 | 0.78 / 0.77 | **0.78 / 0.76** |

Spotting and BLEU passed in every simulated read.

**Size: 800.**
- At 800, the joint pass at truth 0 is at least 0.99 under the stacked figures and the OpenASL inflation.
- At 600 it is 0.98, at 400 0.92–0.93.
- 1,000 gains little except in the stress case (0.67 → 0.78), at about 20% more read cost.
- **The stacked read's own effect** (+0.0068) would pass P1 with near certainty at any of these sizes. Power is about not losing a harmless V_t to noise; at 800 it is not lost.

**The wrist floor** is not simulated with the others. It compares means over 25,600 sentence reads, without inference. From section 1's motion check:
- V_t's expected pool-wide effect is negative on five readings (−0.004 to −0.011). The noise of the realised mean is about 0.001–0.0015: the 81 changed sentences' per-sentence SD of 0.10–0.15 over 800, plus draw noise of about 0.0005 over 32 draws.
- On those five readings, B+F+Vt lies below B with near certainty.
- **On the right hand at 3 Hz the effect is about −0.0006 ± 0.0014**, so B+F+Vt lands above B there in about a third of reads. That matters only if B's 3 Hz right reading lies outside the span (bound 1.289) or within about 0.003 of it.
- B's right-hand readings were 0.17 inside on FLORES (1.117) and 0.08 inside on the train sentences (1.208). So the floor is expected to hold unless OpenASL's official right-hand speed is far above both. That risk is stated here, before any read.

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

**Extra caches may run first** (`TV_CACHE_ONLY=1`). No instrument reads a fresh sentence there, and they need no plan.

**The plan** (`inputs/plan.json`, written once, byte-identical for every pod) names:
- the candidate's SHA-256, the finger filter and both gates;
- the union's target hash;
- the timing constants (empty-selection density 1.2824, the duration pin, the stage-2 model);
- both stored entry lists;
- every stored cache index's SHA-256;
- the set.

The verdict refuses unless the stored plan equals the plan this code makes then.

**Per draw:**
- extra cache (if not stored), run, control, then upload to `draws/draw{K}/` (the shard, then `control.json` last);
- a control miss writes a void marker and promotes the failed draw;
- any void marker stops every pod before its next draw;
- a failure uploads to `partial/<run>/` only; a draw seen there is only ever recovered.

**Verdict** (CPU): `verdict.json` last of all, with this file's SHA-256, its declaration time, the plan's SHA-256 and the pool counts.

**No outcome figure** goes to stdout or a log.

**Timeouts:**

| Step | Timeout |
|---|---|
| Extra cache shard | 3 h |
| Draw run | 3 h |
| Control | 15 min |
| Upload | 20 min |
| Smoke check | 1 h |
| Verdict | 3 h |
| Other steps | 30 min |

**Budget:** 34 h per pod, checked before every draw.

## 8. Compute (estimate; nothing has run)

| Item | Estimate |
|---|---|
| Extra cache per draw | 301 entries × 16 samples = 4,816 samples at W5's 2,892 per L40S-hour: 1.67 h |
| Read per draw | 1,756 sentence-form reads (B 800, B+F+Vt 800, B+F+V 81, B+F+Vt+M 75). The stacked read's measured all-in rate was 1.8–2.6 s per sentence-form (2,600–3,700 s per draw of 4 × 359, cache stored): 0.9–1.3 h |
| Per draw | 2.6–3.0 h |
| 32 draws | 82–95 L40S-hours |
| Smokes (five pods) | about 3 h |
| **Total** | **about 85–98 L40S-hours, about $93–107** at $1.09/h |
| Worst case (1.5×) | about $160 |
| Wall time | about 18–21 h on five pods at $5.45/h (seven draws on pods 0–1) |
| Verdict | CPU, under 3 h (five BLEU bootstraps dominate) |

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
- the stacked verdict's figures (the introduction and section 6);
- the rule's train-text derivation and motion check (section 1);
- W5's density–speed fit;
- the set's text-only counts and the simulated power.

**Not known:** any instrument's read of any of the 800 sentences, and any wrist reading of them (none was computed).

**Doubts:**
- **The right hand at 3 Hz is about neutral under V_t** (section 6). If OpenASL's official right-hand speed sits at the span's edge, the floor is a coin flip on that reading.
- **The motion check's sentences are biased** toward frequent words (fully cached). The share V changes on OpenASL (10.1%) is lower than on train (15.5%).
- **V_t lengthens changed sentences by about 1.2 s.** A longer sentence can read differently to v1 for reasons other than density; the duration-matched blank removes the clock part only.
- **The deployed form needs its own configuration change.** Its predicted length is no longer the text's alone but the rule's; rc_translate does not implement V_t yet.
- **Code digest.** `provenance.code_digest` covers every `scripts/*.py`. Merging this read into main changes the digest of any job bundled from main afterwards.
- **The stacked-cache reuse rests on the sampling code being unchanged** (section 4). The review should confirm it, or choose the full rebuild (about $160 more).

**Before declaring:**
- an independent review of the code and this rule;
- the review's decision on reusing the stacked caches.
