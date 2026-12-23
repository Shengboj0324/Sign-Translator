# Phase 3: quality-gated vocabulary expansion

Written 2026-12-20 (UTC); revised the same day after an independent review (findings F1–F8 and four surviving mutants, all addressed below). Code, tests and stored-read analysis only: no pod, no training, no instrument read, nothing written to R2. R2 was read for stored reads and manifests, each checked against its pin. Builds on `reports/phase3_coverage_and_tokenizer.md` and `reports/phase3_research.md`.

**Code**
- `signtranslator/generation/vocabulary_expansion.py`: free fixes, gated entries, fingerspelling selection, the spelled frame plan, the quality gate, draw agreement and the letter check. Every option is off by default; with none on, the selection *is* `compositional.selection_details`, row for row. The review confirmed this on all 500 D20 selections and on real-state SHAs.
- Off-by-default hooks:
  - `scripts/round15_compose_eval.py`: `stage1_selection(texts, vocab, expansion=None)` and `spelling_groups`;
  - `scripts/round15_stage2.py`:
    - `attach_groups` sets a plan's spelled-word groups only when a sentence has a spelled word;
    - `plan_jobs` copies them, and its core_chained `/shuffled` job permutes them with the words (`PER_WORD`);
    - `render_form`'s sign-fitted plan goes through `_fitted`, which is `fitted_plan` unless the job carries groups;
    - under a W5 squeeze cap, letters are exempt (`_squeeze_natives`).
- `scripts/vocab/stored_reads.py` (section 1) and `scripts/vocab/coverage_after.py` (sections 3 and 4): read-only, pinned inputs.
- `tests/test_vocabulary_expansion.py`: 55 tests.

## 0. Summary

- **Why added words did not help.** Most added words are signs the generator cannot produce recognisably, and they take frames from the words already signed.
  - In A5, where the official words are identical and only the added words differ, an added word helps when its generated sign is recognised. Within a sentence across draws, each added word whose chosen sample v3d ranks in its top 5 is worth **+0.016 nats [+0.011, +0.022]**.
  - The added pronouns are almost never recognised: v3d top-5 share over 128 samples is or 0.000, so 0.000, you 0.023, your 0.008. D20's labelled official entries sit at a median of 0.961.
  - n't → `not` (`not`'s R5 is 0.648) is worth **+0.090 nats [+0.061, +0.123]** per affected sentence.
  - A1 (r14b) confounds vocabulary with other changes. It displaced 433 official entries, most of them r14b's own "going" taking "go" (88 of go's 96), and it changed the typical duration of 64.1% of the shared entries (53.4% by more than 5%), so every one of those words was regenerated.
- **The gate** is fixed in advance and uses no v1, parent or mirror. An added entry needs:
  - a recogniser label and 16 fresh samples;
  - v3d top-5 on at least half of the samples (the official entries' 10th percentile is 0.505);
  - its best-of-16 sample top-5;
  - v2 recognition at least at the official entries' 10th percentile;
  - draw agreement within the official entries' 90th percentile.

  Free-fix targets must pass G1 too.
  - **As built, the gate depends on ASL Citizen:** G0's labels are ASL Citizen glosses, and v2 and v3d were both trained on it. Only G4 is free of it. A public build needs the owner's consent decision, as best of 16 does.
  - On stored samples the gate already refuses or, so, you, your, at, our, way and need. "different" passes the two stored checks.
- **Coverage of D20 content tokens:**

  | Configuration | Coverage |
  |---|---:|
  | Official | 57.7% |
  | Free fixes (G1 targets only) | 59.0% |
  | Free fixes without G1 | 59.7% |
  | After the gate, projected (stored refusals removed) | **≤ 63.9%** |
  | Gate ceiling (all 706 labelled candidates pass) | 72.3% |
  | No gate | 81.4% |

  The gate's real outcome needs the gate job (section 5).
- **Fingerspelling: designed and implemented, unvalidated.**
  - Letters are **generated**, not retrieved: each letter is the prior's own sample of the ASLLVD letter entry.
  - Timing is re-derived from Wheatland et al.'s Table 1, normal column: 1.85–2.44 letters/s before the sentence fit.
  - Names only (the default) touches **7.8% of D20 sentences**: 39 sentences, 53 words, 282 letters.
  - The letter check rests on real clips only:
    - a handshape classifier identifies 6 of 9 held-out real letters (9 letters covered) and 0.646 leave-one-out;
    - it cannot separate i/j, u/v, h/p, g/q or x/z, which differ in movement or orientation;
    - a copy check refuses generated letters that reproduce a training clip.
  - No generated letter has been read. **Fingerspelling is unvalidated until a generated-letter read.**
- **Free fixes:**
  - **Contractions:** n't → not, it's → it is, possessives → the noun.
  - **Digits:** a number is signed only if all its words are in the vocabulary; commas, decimals, money and times are left alone.
  - **G1 targets:** both fixes may only reach targets passing G1, so "we" (R5 0.133) is excluded.
  - **Reach on D20:** contractions touch 16.8% of sentences and numbers 0.6%.
- **Draft rule:** section 5. Fixed-sequence non-inferiority on D20 at predicted timing, stacked on W5's adopted variant over W5's draws 9–32. About 51–68 L40S hours, roughly **$45–75**, at ≤ $5/h. Do not merge before W5 ends.

## 1. Why added words lowered v1 (stored reads)

`scripts/vocab/stored_reads.py`. Intervals are 95% bootstrap over sentences (seed 0, 2,000 resamples). Within-sentence slopes are bootstrapped over sentences. The review reproduced every number here.

### 1.1 A1: r14b against r10, generated sample 0, true length (`phase-a/a0-w14b-r14b-fraction` against `a0-w14b-r10`)

**Overall:** likelihood −0.0756 [−0.101, −0.050] on 500 clips (stored −0.076).

**By number of added entries:**

| Added entries | Mean difference | Clips |
|---|---|---:|
| 0 | +0.024 [−0.061, +0.106] | 38 |
| 1 | −0.063 [−0.136, +0.012] | 77 |
| 2 | −0.089 [−0.164, −0.014] | 73 |
| 3–4 | −0.106 [−0.158, −0.055] | 153 |
| 5+ | −0.070 [−0.104, −0.034] | 159 |

There is no dose-response. Any change costs about 0.07.

**Regression:**

| Term | Coefficient |
|---|---|
| Intercept | −0.083 [−0.123, −0.042] |
| Per added function word | −0.003 [−0.014, +0.009] |
| Per added content word | **+0.021 [+0.005, +0.036]** |
| Per added multi-word entry | −0.007 |
| Per official entry removed | −0.016 [−0.045, +0.010] |

**What the arm changed besides adding words:**
- r14b's vocabulary medians include Sem-Lex records, so **64.1%** of the 2,378 shared entries changed their typical seconds (53.4% by more than 5%; median ×0.94). Each of those words was regenerated at a new length: a word redraw.
- Greedy longest match displaced 433 official entries. Most were r14b's own inflected and phrase entries, not Sem-Lex phrases:
  - "going" took "go" (88 of go's 96 removals);
  - then make 25, look 15, thing 15, that 14, "little bit" 13, and 13.
- Shared cores were compressed to 0.80× (median), and raw wrist speed rose from 2.29 to 3.25.

**Recognition (recogniser v2 spotting, in-sentence):**
- Shared labelled words were spotted at **0.467 under r10 and 0.468 under r14b**. The squeeze did not cost the official words their recognisability.
- Added labelled words were spotted at **0.059** (783 words).
- Half the added occurrences are pronouns or determiners: you 298, it 164, your 146, or 64, them 31, they 30.

### 1.2 A5: top10 against margin0, 8 fresh draws, predicted timing (the clean design)

Within a draw, both arms use the same cached words for every shared entry, so the difference is only the added words and the time they take. Clips with no added token read exactly 0.000.

- **Overall:** −0.0022 [−0.009, +0.004], over 4,000 clip-draws.
- **By added tokens per sentence:** 1: −0.002; 2–3: −0.008; 4+: +0.004. All are near 0.

**Sentence-mean regression** (396 sentences with additions):

| Term | Coefficient |
|---|---|
| Per unlabelled added word (i, it, this) | +0.0005 [−0.007, +0.007] |
| Per labelled added word (or, so, you, your) | −0.002 [−0.010, +0.006] |
| **Sentence has n't → not** | **+0.090 [+0.061, +0.123]** |

**Within sentence, across draws** (292 sentences, 2,336 sentence-draws). The added word's chosen sample changes between draws, and the official words cancel in the pair.
- Each added word whose chosen sample v3d ranks top-5 is worth **+0.0162 [+0.0109, +0.0220]**.
- Sentence-draws where every added labelled word was recognised read +0.029 (307). Those where none was recognised read −0.013 (1,615).

**Per-entry v3d reliability R5** (share of samples with the label in the top 5):

| Entries | R5 |
|---|---|
| D20's 438 labelled r10 entries, 128 samples each | 5% 0.218, **10% 0.505**, 25% 0.838, median 0.961. 90.4% (396) have R5 ≥ 0.5 |
| A5's added or, so, you, your | 0.000, 0.000, 0.023, 0.008 |
| A3 top30's extra cache (16 samples) | different 0.75 (chosen rank 1), need 0.19, you 0.06; at, or, our, so, way, your 0.00. No label: as, i, it, their, them, they, this |

### 1.3 Reading

- The added words were mostly signs the prior generates unrecognisably. Its Sem-Lex and pointing material is thin: Sem-Lex clips have hands tracked at 0.57× real, and the pronouns come from short ASLLRP segments or Sem-Lex.
- Such a word adds no readable content. It takes frames from its neighbours and raises wrist speed.
- When an added sign *is* recognised, the sentence reads better, by a resolved +0.016 per word within sentence. The one addition that maps to an r10 sign the prior usually renders recognisably (`not`, R5 0.648) gives the largest and clearest gain.
- A1's larger loss is that mechanism plus two confounds: displaced official words (mostly go → going) and the redraw of 64% of the shared words at changed durations.
- Squeezing alone did not reduce v2's recognition of the official words (0.467 against 0.468). Its cost is wrist speed, not recognisability.
- **Therefore:** add only words whose generated sign is reliably recognised, never replace or split an official match, and keep the official words' generation unchanged.

## 2. The quality gate (fixed in advance; `vocabulary_expansion.GATE`, `gate_entry`, `gate_anchors`)

**Candidates.** Entries of the generator's own training vocabulary that the official vocabulary lacks: r14b mix, round-15 corpora plus `semlex-text-v2`, train only, 6,150 − 2,378 = 3,772 entries.
- 706 of them have a recogniser label.
- WLASL manifest-v1 extras and ASLLRP segments are not candidates: the prior never trained on them as words, and using segments would be retrieval.
- ASL Citizen and STEM Wiki never feed the generator. WLASL and Sem-Lex stay research-only and private.

**Samples.** 16 fresh samples per candidate, by the official word-cache recipe (`round20_word_cache.py`: W14b, guidance 1.5, part temperatures 1.1/1.1/1.1/1.0, decoder gains on, seeds `rerank_seeds(entry_seed(e), 16)`), each read by v3d and by v2.

**Checks.** All must hold. A missing measurement fails its check, so nothing is admitted on missing evidence.

| Check | Condition |
|---|---|
| G0 | A recogniser label, and exactly 16 samples |
| G1 | v3d R5 ≥ **0.5**. The floor is fixed from stored data: the 10th percentile of D20's official entries is 0.505 |
| G2 | The best-of-16 chosen sample's v3d rank ≤ 5 |
| G3 | v2 R5 ≥ the **10th percentile** of the incumbents' v2 R5. v2 does not choose the sample, so it is the guard independent of the choice, though not of the data (below) |
| G4 | Draw agreement ≤ the **90th percentile** of the incumbents (`draw_agreement`: dominant wrist and hand-local finger tracks over the core, resampled to 32 frames, each feature standardised; mean pairwise RMS) |

G3 and G4 use incumbents because no stored v2 word read or agreement exists. The incumbents are the first 200 of D20's official labelled entries ordered by sha256(entry), measured in the same job by the same recipe.

**Free-fix targets pass G1 too** (`fix_targets`). A contraction or number part may sign an official entry only if that entry's stored v3d R5 over the eight A5 draws is ≥ 0.5:
- 396 of 438 measured entries pass;
- "we" (R5 0.133) does not, though it was 43 of the 165 free-fix words on D20;
- unlabelled or uncached targets (can, what, five, ten, six to nine, thousand …) wait for the gate job's measurement and are excluded until then.

**Use.**
- Admitted entries fill only runs of tokens still unmatched after the official selection and the free fixes: longest first, inflection fallback, never stop words. So the official words of every sentence are unchanged, in content and order.
- A contraction's part may be an admitted entry ("you're" → `you`, if admitted).
- Refused entries stay dropped, or are spelled if they are names (section 4).

**Known before declaring** (so these checks are not evidence for the gate):
- r10's R5 distribution;
- that or, so, you, your, at, our, way and need fail G1 or G2 on stored samples;
- that "different" passes G1 and G2.

**Dependence on ASL Citizen (correction).**
- v2's training manifest is `asl-citizen-v1` (its `run.json`).
- The recognisers' 2,731 labels, which G0 requires, are ASL Citizen glosses.
- v3d was trained with ASL Citizen too.
- So G0–G3 all rest on ASL Citizen; only G4 (draw agreement) is free of it.
- ASL Citizen is recognition-only and never feeds the generator, and the gate only *chooses* which generated words to keep. That is the same use as best of 16, and it has the same status: **a public build needs the owner's consent decision.** Without it, the only ASL-Citizen-free gate is agreement alone, which says nothing about whether the sign is the right one. That would be a separate, weaker declaration.

## 3. Free fixes (`contractions=True`, `digits=True`, `fix_targets`; off by default)

These apply only to tokens the official selection leaves unmatched, so a contraction that is itself an entry ("don't know", "can't") stays as matched.

**Contractions** (`expand_contraction`):
- n't → the auxiliary plus `not` (can't → can not, won't → will not, don't → do not);
- 'm → am, 're → are, 'll → will, 've → have, 'd → would;
- 's → is after a closed list (it, that, there, what …), otherwise it is a possessive and gives the noun (mother's → mother);
- let's → let us.

Each part is matched alone, with the stage-1 fallback and stop words, and only to a G1 target. If no part is kept, the token keeps one row: unmatched if any part was unmatched, otherwise stop. So token shares and the content denominator are unchanged.

**Digits** (`number_words`, `compound_digit_tokens`):
- **Cardinals** up to 999,999,999.
- **Years** 1100–1999 and 2010–2099 are read in pairs (1990 → nineteen ninety; 1000–1099 and 2000–2009 stay cardinal).
- **Ordinals:** 3rd → third.
- **All words or none (F1):** a number is signed only if every one of its words is a kept G1 target. r10 has zero–forty, hundred, thousand, million and first–third, and lacks fifty–ninety and "oh". So 285, 1990, 75 and 1905 now stay unmatched; before the fix they were misread as "two hundred five", "nineteen", "five" and "nineteen five".
- **Compound numbers:** a digit token inside a larger written number is left unmatched. That covers decimals, thousands separators, times, fractions and money ("1,000", "2.5", "3:30", "1/2", "$3.50", "$ 3").

**On D20:**
- coverage 57.7% → **59.0%** (59.7% without the G1 restriction);
- contractions touch 84 sentences (16.8%), numbers 3 (0.6%);
- the most frequent fixes: don't → not 25, that's → that 24, there's → there 17, doesn't → not 7, here's → here 4.

**Evidence.**
- n't → not is the arm with the stored +0.090 per sentence. That arm signed can't and won't as `not` alone; here can't is can + not when "can" is a G1 target. "can" is unlabelled, so for now it is `not` alone, as in A5.
- The other fixes add official r10 signs that pass G1 (that 0.953, there 0.945, here 0.977, two 0.992, three 0.953, four 0.93). They are untested on v1.
- **The free-fix choice was informed by D20** (A5's n't → not evidence is D20's). X1's read on D20 is therefore not fresh for that fix and is flagged as such. Any claim needs fresh sentences.

`predicted_seconds` still counts the original text's tokens, so timing is unchanged.

## 4. Fingerspelling at the motion level

**Feasibility: generation, not retrieval.**
- r10's vocabulary holds the 26 ASLLVD letters: 50 train clips, about 2 per letter, typical 1.35–2.54 s. The prior trained on them.
- A spelled word is generated letter by letter, exactly as any word: `generate_word(prior, tokenizer, "b", seconds, seed)` or the word-cache recipe, cut to its core by `core_window`. No clip is retrieved, so the owner's no-hybrid rule holds. A generated letter that merely reproduces a training clip is refused by the copy check below.
- Letters have no recogniser label (no single-letter gloss among the 2,731), so the cache's best-of-16 falls back to the prior's own PMI.

**Selection** (`expanded_selection(..., spelling={...})`):
- A still-unmatched alphabetic token of 2–12 letters, not a function word, is spelled if it is a **name**. A possessive counts as its noun ("John's" → JOHN), with or without the contraction fix.
- **What counts as a name:**
  - capitalised in at least 75% of its mid-sentence uses in How2Sign train texts;
  - or, for a word train never shows mid-sentence, capitalised mid-sentence in its own text, which is known at inference;
  - a common word capitalised in a title ("Restorative Cinema") is not a name.
- **Never spelled, even as a name:**
  - the `SIGNED_NAMES` list (months, weekdays, hi/hello, holidays, common nationalities, languages and countries, signed states and cities);
  - any word, or inflection of one, in the `no_sign` gloss lists: r14b entries plus ASL-LEX 2.0 entry and lemma IDs.
- Rare words (train count ≤ 3) are spelled only with `rare=True`, under the same `no_sign` exclusion.
- **Budget: 12 letters per sentence, given to the strongest evidence first, not to sentence order.** The order is:
  1. names capitalised both in the sentence and in train;
  2. names from train only;
  3. words unseen in train but capitalised in the sentence;
  4. rare words.

  Within a tier, the rarer word goes first.
- With `letters=…` only letters that passed the letter check are used.
- `words_and_groups` turns a spelled word into its letter entries plus a group index. `round15_stage2.attach_groups` puts the groups on the plans, and from there they flow through `plan_jobs` (permuted with the words in `/shuffled`) to `_fitted`.
- **What remains:** the CLI flag that turns this on in `round15_compose_eval.py` is still to be built, before X3 (section 5).

**Timing** (`LETTER_TIMING`, `letter_seconds`, `letter_weights`, `spelled_fitted_plan`), corrected to match the cited table:
- **The source:** Wheatland, Abdullah, Neff, Jörg and Zordan, "Analysis in Support of Realistic Timing in Animated Fingerspelling" (IEEE VR poster; motion capture of one proficient signer), Table 1, average time per letter by word length:

  | Style | 3 letters | 4 letters | 5+ letters | Hold inside the letter |
  |---|---|---|---|---|
  | Careful | 0.80 s | 0.71 s | 0.63 s | 0.13–0.16 s |
  | Normal | 0.54 s | 0.48 s | 0.41 s | 0.08–0.10 s |

  The first plan wrongly used hold-like values as whole-letter durations.
- **The plan uses the normal column:** each letter's slot is the table's time per letter, split into its core and one bridging frame (1/24 s) to the next letter. Words shorter than 3 letters take the 3-letter value.
- **Rate:** 1.85 letters/s (3 letters) to 2.44 letters/s (5+), before the sentence fit scales every weight uniformly. The 1.2× long predicted lengths will slow it further, so the read reports the realised rate.
- **First and last letters:** Wheatland et al. report them held longer, the last longest, but give no numbers in the text, so all letters of a word get equal slots.
- **For comparison:**
  - Quinto-Pozos (2010, TISLR poster, as reported by Wheatland et al.) measured fluent rapid spelling at 7.08–7.65 letters/s (130–141 ms per letter).
  - Huenerfauth (2009, ACM TACCESS 2(2)) animated at 4.1 letters/s, and it was still found hard to understand.
  - Our rate is slower than both, deliberately. Raters decide whether it is too slow.
- **Squeeze cap interaction:** stacked on a W5 variant with a core squeeze cap, `cap_core_squeeze` would raise letter cores, because a letter's native core is long (about 1–2.5 s clips). **Letters are declared exempt:** `_squeeze_natives` gives a letter its planned frames as native, so the cap never moves it. The letter timing is declared on its own terms.
- **Transitions:** letters are joined by `render`'s bridges over about one frame, keeping the hand raised. Double letters repeat the core (a short hold), with no bounce.

**Letter check** (`letter_check`, `LETTER_CHECK`, `HANDSHAPE_AMBIGUOUS`), outside v1, its parent and the mirror:
- The dominant hand's 15 joint rotations (6-D) are averaged over the core, and the nearest centroid is taken among the 26 real ASLLVD **train** letter centroids. Held-out clips never enter the centroids; a test pins this.
- The check is valid only if held-out real ASLLVD *val* letters are identified at ≥ 0.5.
- **A letter passes only if both hold:**
  - at least half of its 16 generated samples classify as itself;
  - **fewer than half are copies.** A copy lies closer to some train clip than the 10th percentile of distances between two real train clips of the same letter (`copy_threshold`; 0.715 on the real feature data). A memorised clip is retrieval by another route.
- Spelling runs only if at least 20 letters pass, and only words made of passing letters are spelled.
- **Honest coverage, from real clips only** (no generated letter has been read):

  | Check | Result |
  |---|---|
  | Held-out ASLLVD val | 6/9 = 0.667 |
  | Letters the held-out clips cover | d, e, f, g, h, i, k, l, m (9) |
  | Held-out errors | d→r, h→p, i→j |
  | Train leave-one-out | 31/48 = 0.646 (26-way, chance 0.038) |
  | Leave-one-out errors | u↔v ×4, x↔z ×3, j→i, q→g, q→z, and others |

  The handshape feature cannot tell i/j, u/v, h/p, g/q or x/z apart: they differ in movement or palm orientation. For those letters a pass says nothing about which of the pair was signed.
- **Fingerspelling is unvalidated** until a generated-letter read by people, or by an instrument that sees movement and orientation. The letter check is a necessary floor, not validation. With about 2 training clips per letter, the prior's letters may well fail it, and then fingerspelling stops at this design.

**What it touches on D20:**

| Mode | Sentences | Words | Letters | Letters per touched sentence | Coverage |
|---|---|---:|---:|---|---|
| Names only (default) | **39 (7.8%)** | 53 | 282 | 7.2 | 59.0% → 59.7% |
| With names and rare words with no known gloss | 202 (40.4%) | 234 | 1,617 | 8.0 | 61.9% |

- Caption capitalisation still lets some common words through as names (cinema, denial, restorative: words unseen in train and capitalised in a title). A Deaf reviewer must vet the rule and extend `SIGNED_NAMES`.
- **Fingerspelled output needs Deaf review before any claim**, as the report on 12-20 said.

## 5. Draft declared rule for the vocabulary read (not declared; for review)

**Question.** On D20 at predicted timing, does vocabulary expansion keep v1's reading of the official form, while raising coverage?

**Slot.** After W5's verdict. The base form **B** is W5's adopted variant (or the official form if none passes), read on W5's own fresh draws 9–32, from W5's stored word caches and per-draw reads.
- B is not re-read, except on one draw's first 20 clips, which must reproduce W5's stored hypotheses and NLLs exactly, or the read is void.
- If lever 1 (length recalibration) is adopted first, B is that stack, re-read under its own rule.

**Arms.** Each is B's form and recipe with only the selection changed. Official words, caches, seeds, plan rule, margin and squeeze cap are B's; letters are exempt from the cap.

| Arm | Change | Note |
|---|---|---|
| X1 | Free fixes with G1 targets (contractions, digits) | Flagged: D20 informed this fix (A5's n't → not), so X1's read is not fresh evidence for it |
| X2 | X1 + gate-admitted entries | |
| X3 | X2 + names spelled, with only passing letters | Read only if the letter check allows spelling and the spelling CLI flag and group wiring pass review; otherwise not read and reported as such. Even a pass leaves fingerspelling unvalidated for people |

New entries come from an extra cache per draw: gated entries, free-fix targets missing from W5's caches, and letters. It uses the official recipe and draw seeds `rerank_seeds(draw_seed(e, K), 16)`, best of 16 by v3d (letters and unlabelled entries by the prior's PMI).

**Gate job first, on the same pod, before any arm is composed.** It covers:
- the 706 labelled candidates;
- the unmeasured free-fix targets;
- the 200 incumbents;
- the 26 letters with the letter check (real ASLLVD train and val letter states only, never test).

It writes `gate.json` once. The admitted list and the targets are fixed by it, and nothing later changes them.

**Instruments.** v1 decides. The parent and the mirror are report only.

**Decision.** Fixed sequence X1 → X2 → X3. Each arm is tested only if the previous one passed, each at one-sided 0.025, so no multiplicity correction is needed. An arm passes if all of these hold:
1. **Likelihood non-inferiority:** paired likelihood minus blank@predicted, arm − B, has a 95% lower bound > **−0.015 nats** (W5's margin) on the two-way bootstrap (draws × sentences) **and** on the t interval over the 24 draw means.
2. **BLEU non-inferiority:** mean paired BLEU over draws, lower bound > **−0.50** (W5's margin), two-way bootstrap.
3. **Recogniser guard:** v2 spotting recall paired against B, lower bound > −0.02.
4. **Wrist floor:** if all six of B's real-signer-span readings are inside the pinned span, the arm's six must be too. Otherwise none may move further from the span than B's.

The last passing arm in the sequence is adopted as the stack **B + X**. If X1 fails, nothing is adopted and the official vocabulary stays.

**Reported, deciding nothing:**
- D20 content coverage and the touched shares per arm (computed from text before the read; X2's needs `gate.json`), and the same on val broad;
- paired likelihood on touched sentences only;
- the within-sentence slope of section 1.2, re-estimated;
- realised letters/s;
- loop share and length ratio;
- the parent and mirror rows;
- true-length forms.

Superiority is not claimed from this read.

**Power.** A5's between-draw SD of the paired likelihood is 0.0245. Over 24 draws the SE is about 0.0050 and the lower-bound half-width about 0.010.
- A true difference of 0 passes the 0.015 margin about 82% of the time.
- The expected X1 effect from n't → not alone is about +0.09 × 8.6% of sentences ≈ +0.008, which gives about 97% power.
- With 8 draws the half-width is about 0.020, so a true 0 would usually fail. Hence W5's 24 draws.

**Cost on L40S** (≤ $5/h, $0.86–1.11/h each). Timings are from A5's stored shards: compose 139 s, translation 696 s and spotting 1,764 s per arm and draw (about 43 min), and about 17 s per entry for 16 samples with v3d.

| Item | Hours |
|---|---|
| Gate job: 706 candidates + about 20 targets + 200 incumbents × 16 samples × (v3d + v2), plus 26 letters | ≈ 4.5 |
| Extra caches: about 110 entries plus letters per draw × 24 draws | ≈ 12 |
| Arms: X1 and X2, 2 × 24 × 0.72 h | ≈ 35 |
| X3, if it runs | + 17 |

- **Total:** about 51 L40S hours (≈ $45–57), or about 68 with X3 (≈ $59–75).
- **Layout:** one pod is ≈ 2–3 days. Four L40S pods in parallel ($4.36/h combined, W5's layout) take about 13–17 h. The budget guard stops at 1.5× the estimate.

**Order and data.**
- **Before declaring:** an independent review of the code, then CLI flags in `round15_compose_eval.py` and `round20_word_cache.py`, which are not built yet.
  - The flags are `--vocab-expansion` with a committed JSON of options, the gate file's hash and the fix targets, `--word-cache-extra-key` reused for the new entries, and `attach_groups` called on the plans when spelling is on.
  - Then a 5-clip c02-train smoke, and the rule file `reports/vocab_read_rule.md` committed with a clock-stamped declaration.
- **Data:** D20 only. Never C20, the reserve, How2Sign test or c00. ASL Citizen and STEM Wiki never feed the generator. v2 and v3d are used as scorers under the consent caveat of section 2.

**Merge timing.** The hooks change `round15_compose_eval.py` and `round15_stage2.py`, so the code digest changes. Merge only after W5's pods finish, so that W5's reads stay single-digest.

## 6. Reproduction

The A5 files formerly in the session scratchpad's `phase3/data` are now in R2 under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/phase3-local/data/` (same names, same hashes); fetch them to `$A5`.

```
python scripts/vocab/stored_reads.py --a5 $A5 --phase-a $S/vocab/data --out $S/vocab/stored_reads.json
python scripts/vocab/coverage_after.py --r10 $A5/round10-mixed-v1__manifest.json \
  --r14b $S/phase3b/data/acquisition__2026-10-17-v1__youtube-asl-v1__round14b-mixed-v1__manifest.json \
  --d20 $A5/round20__d20.json --labels $S/vocab/data/training-runs__sign-recognizer-v2__run.json \
  --asllex $S/phase3b/data/acquisition__2026-10-17-v1__asl-lex-2.0__signdata.csv --a5 $A5 --out $S/vocab/coverage_after.json
```

**Pins** (in the scripts):
- round10 ccfd10b8, round14b 710a3941, d20 d311703b, v2 run 0dfd334b, ASL-LEX 080ecc3d;
- a0-r10 shard f37248ac, a0-r14b shard b57c0f6a, A3 top30 cache 2d614f41;
- 32 A5 per-draw files, and the 8 A5 r10 caches again in `coverage_after.py`.

**Other numbers:**
- The 64.1% / 53.4% typical-duration figures compare `training_vocabulary` on round10 and round14b; the review computed them.
- The letter feasibility figures come from 59 ASLLVD letter states (train and val; test not read), using `core_window` with margin 0 and the dominant hand's 15 6-D joint rotations. That script is scratch only. The gate job makes the check part of `letter_check`'s inputs.

## 7. The gate job, built (2026-12-21)

`scripts/vocab_gate.py` and `runpod/fleet/vocab_gate.sh` (tests: `tests/test_vocab_gate.py`). A measurement under section 2's fixed thresholds; it decides nothing beyond them.

- **Entries:** 706 labelled candidates, the 31 free-fix targets with no stored G1, 200 incumbents and 26 letters: 963 entries. Measured locally from text and manifests only.
  - The targets are those reachable on D20 outside the rater draw, or on the stacked read's fresh set.
  - **The rater draw's texts are excluded** from incumbent and target selection (review of 52b334a, A3): its 260 clips and every D20 sentence sharing one of their texts. That leaves 239 D20 sentences with 312 labelled official entries; the incumbents are the first 200 of them by sha256.
- **Letter shares are over all 16 samples** (A1). A sample with no measured handshape counts as a miss.
- **Samples:** 16 fresh samples each at draw 200, read by v3d and v2, with draw agreement and letter handshapes. Real ASLLVD letters come from train (50) and val (9), never test.
- **Output:** `gate.json`, last of the job's files. A rerun never makes a second gate (A2): it finishes a failed run's complete stored shards, or its `gate.json` must be byte-identical to the stored one, else the gate is void. It holds the admitted entries (hashed), the G1 targets (hashed), the letter check and the fingerspelling name list on the fresh set (hashed).
- **No sentence-level read:** no back-translator is loaded, and the store wrapper refuses every `round20/` key but the gate's own inputs.
- **Cost:** about 4.6–5.3 L40S-hours, $5–6. It may run beside W5 ($5.45/h in all).

**Section 5's D20 read (X1–X3) is replaced** by the stacked read on fresh sentences (`reports/stacked_read_rule.md`, a draft). D20 informed the n't → not fix, so D20 cannot test it. The vocabulary enters as one lever, V, read on 359 FLORES dev sentences no instrument has read.

**Gate v2, prepared (2026-12-23, not launched).** v1 never measured G1 for MUST or CAN, so the modality mapping cannot use them. A small v2 job measures MUST with v1's own code and thresholds and writes once to `round20/vocab-gate-v2/`. Its outcome can only add fix targets: `reports/vocab_gate_v2_rule.md` (draft), `scripts/vocab_gate_v2.py`, `runpod/fleet/vocab_gate_v2.sh`. CAN is excluded: under v1's label rule it has no recogniser label (only `CAN1` and `CAN2` exist), so it would fail G1 by construction. A label amendment needs its own declared rule.
