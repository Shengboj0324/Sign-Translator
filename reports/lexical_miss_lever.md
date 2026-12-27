# Lever L: closing vocabulary misses (design, built, NOT declared)

**Status: a draft for review.** The code is built and tested; nothing is switched on, trained, launched or declared. RC0 candidate v4's 177 pinned files are unchanged (`tests/test_rc0_candidate_v4.py` passes). Written 2026-12-27 UTC.

Code:
- `signtranslator/generation/lexical_miss.py`: the pass, `map_misses`;
- `signtranslator/generation/concept_map_v1.json`: the concept map, with its candidates (`concept_map_candidates_v1.json`) and curation (`concept_map_curation_v1.json`);
- `scripts/build_concept_map.py`: builds the candidates and the table;
- `scripts/vocab_miss_inventory.py`: the inventory, coverage and power;
- `tests/test_lexical_miss.py`.

Figures: `reports/vocab_miss_inventory.md` (and `.json`) and `reports/lexical_miss_power.json`. They are text and sign-plan counts only. No reader, recogniser or back-translator output was opened to build, curate or measure anything here.

## 0. Summary

**The misses** (RC0 v4 = R+P). On the meaning pack read's natural set (800 captions, 6,212 reference content tokens), R+P leaves **2,916 tokens (46.9%) unsigned**. In category order:

| Category | Tokens | % of content | % of dropped | Distinct lemmas | What closes it |
|---|---:|---:|---:|---:|---|
| L irregular inflection of an entry ("said": SAY) | 126 | 2.0 | 4.3 | 33 | **this lever** (no generation) |
| (iv) concept held under another gloss ("conference": MEETING) | 488 | 7.9 | 16.7 | 192 | **this lever** (no generation) |
| (v) name | 730 | 11.8 | 25.0 | 444 | fingerspelling (S, alphabet v3) |
| (i) generator entry, refused by gate v1 | 281 | 4.5 | 9.6 | 96 | a better generator (retrain or data); a re-gate cannot pass G1–G4 failures |
| (ii) generator entry, never gated (no recogniser label) | 333 | 5.4 | 11.4 | 175 | a label-free gate rule (new declared gate, GPU only, **no retrain**) |
| (iii) a gloss in a lexical source we hold, not a generator entry | 292 | 4.7 | 10.0 | 163 | **generator retrain** (noted only) |
| (vi) none of these | 666 | 10.7 | 22.8 | 455 | new data and a retrain, or paraphrase (125 are numbers: the digits fix lacks targets) |

**The cheap fix L** signs **614 of the 2,916** dropped tokens (21.1%), using entries the vocabulary already has:

| Text | Content signed by R+P | **R+P+L** (any entry) | Gain | R+P+L (fix targets only) | Sentences changed | Signs added per changed sentence |
|---|---:|---:|---:|---:|---:|---:|
| natural (800) | 53.06% | **62.94%** | **+9.88 pts** | 57.45% (+4.39) | 50.5% | 1.52 |
| changed stratum (831) | 56.67% | **65.40%** | **+8.73 pts** | 60.42% (+3.75) | 50.7% | 1.48 |
| How2Sign c02/c04 train (17,938 distinct captions; disjoint from L's construction and from OpenASL) | 63.73% | **69.69%** | **+5.96 pts** | 67.44% (+3.71) | 33.8% | 1.39 |

The irregular table alone gives +2.0 points on natural; the concept map gives +7.9.

**The retrain gap** (natural, after L):
- (i) + (iii): **573 tokens, 9.2% of content tokens**. These need a generator that produces the sign: (i) better samples, (iii) a new token.
- (vi) adds **666 (10.7%)**. Data we do not hold, or a paraphrase.
- (ii), **333 (5.4%)**, needs no retrain. The generator holds these tokens; only the gate's label requirement blocks them.
- Names, **730 (11.8%)**, belong to fingerspelling.
- On How2Sign train text, the same gap is: (i) 5.5%, (iii) 4.8%, (vi) 11.1%, (ii) 6.8% of content tokens.

**Coverage is not comprehension.** The evaluator diagnostics measured that v1 recovers a signed content word in 13.6% of draws and a dropped one in 0.6%; mapped words were recovered about as often as signed ones (13–18%, n small). The +9.9 points of planned coverage is therefore an upper bound on any reader gain. Only the declared read (section 6) can say whether L helps v1's margin. Only signers can say whether MEETING reads as "conference".

## 1. Task 1: the miss inventory (method)

`scripts/vocab_miss_inventory.py inventory`.

**R+P rebuilt and checked.** R+P is rebuilt from the pinned gates (v1 `cbbde609…`, v2 `d607ff8d…`, union of 405 targets) and the r10 manifest (`ccfd10b8…`). It is checked word for word against the meaning pack read's stored `entries.json` on all 1,631 sentences of the natural and changed strata (R and R+P), so it is RC0 v4's own selection.

**Content tokens and classes:** `signtranslator/eval/content_words.py`, as in the evaluator diagnostics.

**Category order** (the first category that holds the token):
1. L_irregular, then iv_concept: L under `any` signs the token.
2. v_name: the token is a name by `content_words`' capital rule.
3. i_gate_rejected: the token or a lemma form is a gate v1 candidate that was not admitted (failed checks counted).
4. ii_generator_ungated: in r14b (the W14b generator's 6,150 entries) but not in r10 or among the admitted entries, and never gated.
5. iii_lexical_only: a gloss of ASL-LEX 2.0 (2,310), the ASL Signbank ECV (3,736), Sem-Lex labels (8,558), WLASL (2,000), the ASL Citizen labels (2,301) or the ASLLRP Sign Bank (3,826), but no r14b entry.
6. vi_unavailable.

Lemma forms are the token, the content lexicon's lemmas, L's irregular lemma and the official inflection candidates.

**Why gate v1 refused the (i) tokens** (natural, 281):
- G1 + G2 + G4 (unreliable to v3d, the chosen sample unrecognised, the draws disagree): 148;
- G1 + G2: 51;
- G4 alone (the draws disagree): 48;
- G1 + G4: 32;
- G1 alone: 2.

The top (i) lemmas are share, need, interpreter, different, access, own, event and public.

**Where the (iii) glosses sit** (a token may count under several sources): Sem-Lex 228, ASL Signbank 145, WLASL 96, ASL Citizen 43, ASL-LEX 42, ASLLRP 37. Top lemmas: involve, post, several, driver, bill, education, resource.

**The (ii) tokens:** issue, call, mean, coronavirus, officer, forward, data, dementia, pandemic, virus. All are generator entries that gate v1 never measured, because G0 needs a recogniser label (ASL Citizen glosses).

**Flagged:**
- `content_words`' capital rule calls some title words names ("American", "Conference" in a title). This is a known limitation: on natural, 117 of the 730 v_name tokens sit in title-case captions, where every capitalised word counts as a name (`vocab_miss_inventory.title_case`, reported per set in the inventory). The rule itself is the evaluator diagnostics' and is unchanged.
- "need" sits in (i), not in L. The modality mapping M owns modal words, and L never touches them or their inflections (section 2).

## 2. Task 2: lever L (built)

`lexical_miss.map_misses(rows, text, vocab, extra_vocab=…, targets=…)` is a pure, deterministic pass over a finished selection (R+P's). It replaces only rows that are unmatched, single-token and carry no `via`, so no row that R+P signs changes. This is tested on every test text and on 300 random texts, and checked on all 140k content tokens of the coverage runs. A replaced row is `kind="fallback"`, `via="irregular"|"concept"`, so it composes like an inflection fallback.

### 2.1 The irregular table (fixed, committed, no runtime ML)

- 189 forms: standard English irregular verbs (past and participle) and irregular plurals (men, women, children, feet, …).
- A form listed under two bases is dropped.
- `AMBIGUOUS` forms are never mapped: left, bit, lay, ground, bound, wound, rose, bore, lives, leaves, shot, drunk, people, spat.

### 2.2 The concept map (lexical sources only)

**Candidates** (`build_concept_map.py candidates`). A pair (word, entry) is a candidate when one Signbank lemma has the entry among its names and the word among its English translations. Names come from ASL-LEX 2.0 EntryID, LemmaID and SignBankLemmaID, and from the ECV gloss with its variant tag removed. Translations come from ASL-LEX's SignBankEnglishTranslations, DominantTranslation and NondominantTranslations, and from the ECV DESCRIPTION.

A word is excluded when it is:
- already an entry, or reached by the official inflection fallback;
- a function, negation, modal or number word;
- an ECV variant code (askix).

**Counts:**
- 2,289 candidate words;
- 527 hold options under two or more signs;
- 413 have an own sign that the vocabulary lacks (for example, VIDEO exists in ASL-LEX; the candidate is MOVIE).

**Inputs pinned:** ASL-LEX `080ecc3d…`, ECV `7f51c84d…`, r10, gate v1.

**Curation** (`concept_map_curation_v1.json`). Four independent reviewers each decided every candidate in a quarter of the list. Each saw only the candidate line (word, options, the lexical entries listing the word, own sign) and a fixed rubric (in the file):
- **Accept** only when the attested sign carries the word's dominant English sense: one ASL sign for both words, a close rendering of the same referent, or a derivational relative.
- **Reject** a narrow or idiomatic sense (DRAW: NEEDLE), a category/item swap (ACCESSORY: UMBRELLA), a polarity or role change, or a grammatical word.
- **When in doubt, reject.**

Result: **992 accepted, 1,297 rejected.** No reader output, sentence set or coverage figure was shown to a reviewer. The miss inventory was computed after the curation. The table builder refuses a missing or unknown decision, or an accepted entry that is not a candidate. A test rebuilds the committed table from the candidates and the curation, byte-identical in content.

**Examples accepted** (with the source that lists the word):
- conference: MEETING (Signbank MEETING);
- community: CITY (ASL-LEX `community` is the Signbank lemma CITY);
- information: INFORM (Signbank INFORM);
- video: MOVIE (ASL-LEX/Signbank MOVIE);
- online: INTERNET;
- provide: GIVE;
- election: VOTE;
- job: WORK;
- thank: THANK YOU;
- death: DIE.

**Examples rejected:** absolutely: PROMISE; adult: TALL; ever: NEVER; diagram: CALENDAR; mittens: GLOVES; issue (problem / topic / emergency / title: senses balanced).

### 2.3 Guards in the pass

- **Names stay unmapped.** A token written with a capital not at a sentence start is left for S. This guard is off when most of the text is written in capitals.
- **Modal words are M's.** Modal words, their inflections ("needs") and lexical modal spans ("going to", "be able to") are never mapped.
- **Allowed targets only.** A target must be a multi-letter entry of `vocab` or of the admitted entries, and not a stop word. With `targets`, it must also be among them (the free fixes' discipline).
- **Safe failure.** If the text's cased tokens do not line up with `normalise`, nothing is mapped.

### 2.4 Which targets: `any` or `fix`

**L's targets.** L reaches 646 distinct entries:
- 181 are current fix targets;
- 8 are admitted entries;
- 457 lie outside the fix targets. Of these, 10 already failed G1 (add, balance, box, bring, create, find, next to, start, street, value), 272 hold a recogniser label and could be G1-measured, and **175 cannot pass G1 by construction**, because they have no label (city, allow, build, choose, deaf, baby, …).

**The free fixes' discipline** would therefore drop more than half of L's gain (+4.39 instead of +9.88 on natural). It would do so mostly by the arbitrary label rule. Meanwhile, the official selection signs those same entries by exact match with no G1.

**Proposal:**
- **the decision arm uses `any`.** L is an extension of the official inflection fallback, which may reach any official entry.
- **`fix` is read beside it, report only.**
- The risk the discipline guarded against (A5: added words lowered v1) is exactly what the read's changed-subset guards test.

**Alternative, for the owner.** Run a gate v3 first: G1 on the 272 labelled targets (stated list from the committed table; draw 200; 16 samples each, 4,352 samples ≈ 1.5 L40S-hours ≈ $2). Then read `fix ∪ v3`. The 175 unlabelled targets would stay out.

## 3. Doubts and limits (stated before any read)

- **Every mapping is a hypothesis** (like M's rules). Only a fluent signer can confirm that MEETING reads as "conference" and CITY as "community".
- **The vocabulary's clip may be another variant** than the lexical source's sign. r10's "city" comes from ASLLVD, RIT, WLASL or Sem-Lex v1 labels; the gloss match is by English name.
- **v1 is scored against the English reference.** A mapped sign that v1 reads as "meeting" earns no BLEU or content-word credit for "conference". The read's BLEU and content-recall reports are biased against L. The margin (likelihood of the reference) is less so.
- **L adds signs:** 1.5 per changed sentence, about half of natural sentences, 6.89 → 7.66 signs per sentence. T* times added signs at the official scale (cap 1.75 ×). Density, wrist and length must be checked in the dry run (the plan model's weights need the store).
- **Some mappings are borderline:**
  - let: ALLOW (221 times on How2Sign train);
  - sure: REALLY (698);
  - hand: HANDS (363);
  - done: FINISH (182).

  They were accepted under the rubric. A signer review of the top 50 mappings by frequency (text-only) before the read would cost nothing in compute.
- **Licences.** ASL-LEX 2.0 is CC BY-NC 4.0 (site footer); the ASL Signbank ECV follows aslsignbank.com terms. The committed table holds glosses, translation words and source IDs. Add it to the release licence audit before any public release.
- **Coverage figures do not transfer by default.** They are text-only and for OpenASL captions. How2Sign (instructional) gains less (+6.0).

## 4–5. What needs a generator retrain (size of the gap)

| | natural | changed | How2Sign train |
|---|---:|---:|---:|
| (i) gate-refused generator entries | 281 tokens / 96 lemmas (4.5%) | 324 (4.5%) | 7,836 (5.5%) |
| (iii) lexical-source glosses, not generator entries | 292 / 163 lemmas (4.7%) | 339 (4.8%) | 6,755 (4.8%) |
| **(i) + (iii): retrain with data we hold** | **573 (9.2%)** | **663 (9.3%)** | **14,591 (10.3%)** |
| (vi) unavailable (new data; 125 numbers on natural) | 666 / 455 lemmas (10.7%) | 716 (10.0%) | 15,686 (11.1%) |
| (ii) generator entries never gated (a label-free gate, no retrain) | 333 / 175 lemmas (5.4%) | 339 (4.8%) | 9,675 (6.8%) |

Percentages are shares of all content tokens.

**A retrain is out of scope here (frozen d2 and W14b).** Its ceiling on natural is +9.2 points of planned coverage with data we hold. That is about the same size as L, which needs no retrain.

## 6. Task 3: the declared read for L (planned; NOT declared, NOT launched)

> **Superseded by the draft rule `reports/lexical_miss_rule.md` (2026-12-27), built in `scripts/lexical_miss_read.py`.** After the independent review, the lever uses **concept map v2.1** (934 words, 58 removed; phrase, passive, name and modal/negation guards; rule section 1). The dry run on R2 gives:
> - **2,400 natural sentences, at most 3 per video** (2 yields only 1,715): set `91267fa2…`, 870 videos;
> - L changes 978 of them (40.8%);
> - the extra cache needs 219 entries;
> - 3,560 reads per draw.
>
> Power on the set's own structure (1,000 × 1,000, `reports/lexical_miss_power.json`): joint pass 0.946 at V's spread, 0.819 at 2 × M. The cost is about $108–135 (worst case $203). The rule's figures govern. The table below is the earlier 300-read scratch estimate, kept for the record. Sections 0–2 above report concept map v1; `reports/vocab_miss_inventory.md` is regenerated with v2.1.

Same design as the meaning pack read (`reports/meaning_pack_rule.md`), on top of RC0 v4.

**Question.** On fresh natural captions no instrument has read, is R+P+L non-inferior to R+P (RC0 v4 at T*) on instrument v1's likelihood margin over each form's own blank, keeping every guard?

**Forms:**
- **R+P**: the base, RC0 v4;
- **R+P+L**: the decision arm, L with `any` targets;
- R+P+L(fix): report only.

Every form is composed by the stacked read's engine at T* frames (`meaning_pack_read.form_frames`), with finger filter E and core margin 0.1. There is no NMM layer and no meaning guard on motion. Identical (words, groups, frames) states are read once and copied (`copied_from`), with every copy checked.

**Sentences.**
- **One natural stratum of 2,000 fresh OpenASL captions**, drawn from the meaning pack read's pool. Everything that read excluded is excluded again, plus its four strata (1,803 texts). The draw is by SHA-256(`lexical-miss-read|` + clip id), at most 2 per video. If the pool cannot supply 2,000, at most 3 per video, recorded.
- About 50% of them change under L (about 1,010 sentences). That changed subset carries the changed-subset guards, so no separate changed stratum is needed: it would not power P1.
- The sentence-set dry run fixes the counts and the SHA before declaration.

**Preconditions** (text-only, refused at `inputs`):
1. **Coverage.** R+P+L's signed share of reference content tokens is higher than R+P's on the natural set. This is known (+9.9), and declared as a precondition, not as evidence.
2. **Meaning guard v2.** No sentence loses a critical item or gains a conflict against R+P.
3. **Length.** The share over 2× official frames is at most R+P's share + 1 point.

**Primary (P1).** Natural set, margin over blank, R+P+L − R+P, paired per draw and sentence. The one-sided 97.5% lower bound must be above **−0.015 nats** (two-way bootstrap over 32 draws and videos, 10,000 resamples, seed 0).

**Guards (all required):**
- **Changed subset, margin:** lower bound above **−0.03**.
- **Changed subset, sentence-specific margin** (own − deranged): lower bound above **−0.03**.
- **Natural, sentence-specific margin:** lower bound above **−0.015**.
- **Spotting** (recogniser v2, own − next-sentence recall): 95% lower bound above **−0.02**.
- **BLEU** (per-draw corpus BLEU difference): lower bound above **−0.50**.
- **Wrist floor** (W5's rule, six span readings): if all six of R+P's readings lie inside the real-signer span, all six of R+P+L's must too; otherwise none may lie further outside.

**Report only, deciding nothing:**
- **superiority** on the duration-matched margin;
- **raw own and raw blank differences;**
- **R+P+L(fix)** against R+P and against R+P+L;
- **sub-subsets** (no extra reads): sentences changed only by irregular rows, and sentences changed only by concept rows;
- **content-word recall** (`evaluator_diagnostics`' unit and taxonomy code, stored outputs only):
  - per form and stratum, split by plan status (signed_exact, signed_fallback, signed_mapped with via irregular or concept, dropped);
  - L's mapped tokens against the same tokens under R+P (dropped there);
  - scored both against the reference word and against the mapped entry's English gloss (synonym credit: "meeting" for "conference");
  - with the mismatched and prior baselines;
- **the vocabulary-miss taxonomy before and after.**

**Adoption.**
- If P1 and every guard pass, L may join the base. A configuration that switches it on (RC0 candidate v5) must cite the verdict and needs its own review.
- Otherwise the base stays RC0 v4.
- Void and refusal rules are the meaning pack read's (another plan, entry list, set, rule constant; a copy that differs; a smoke among the draws; …).

**Power** (`reports/lexical_miss_power.json`: `meaning_pack_read.simulate`, its planning model, 300 reads × 500 resamples per cell; 50.5% of the natural set changed, the changed subset being those sentences). Joint pass of P1 and both changed-subset guards, at truth 0:

| natural n | V's spread (word changes, 0.195) | 2 × M (0.245, the meaning pack read's stress) | 1.5 × V (0.293) |
|---:|---:|---:|---:|
| 1,600 | 0.87 | 0.64 | 0.43 |
| **2,000** | **0.95** | **0.78** | 0.53 |
| 2,400 | 0.98 | 0.87 | 0.69 |

- **P1 is the binding guard.** Because L changes half the natural set, P1 is no longer diluted. With 800 sentences, P1 alone passes a harmless L only 0.74 of the time at V's spread.
- **2,000 nearly matches the meaning pack read** at 2 × M (0.78 against its 0.806). At truth −0.01 on every changed sentence, the joint pass falls to 0.61 (V's spread).
- The changed-subset bound's miss rate (the lower bound above the truth) is 0.03–0.05 against the nominal 0.025, at 300 simulated reads. That is noisy; rerun at 1,000 × 1,000 before declaring.

**Draws and caches.**
- **Draws:** 201–232. Each draw's cache reuses the stored parts (the stacked read's 794 entries, the timed read's 353 extra and the meaning pack read's 210 extra), all pinned by SHA-256 and checked complete.
- **New:** one extra cache of the entries none of them hold, about 250–350 (the fresh sentences' base entries plus L's new targets; on the stored strata L adds 17–21 entries beyond the read's list). They are built by the official recipe: W14b step 30000, gains on, guidance 1.5, part temperatures 1.1/1.1/1.1/1.0, 16 samples, v3d's best of 16 (the pinned recipe's own scorer), seeds `rerank_seeds(draw_seed(e, K), 16)`.
- **No instrument selects anything new.** v1, recogniser v2 and OpenFS only read.

**Compute** (estimate; nothing has run):

| Item | Estimate |
|---|---|
| Extra cache per draw | 250–350 entries × 16 = 4,000–5,600 samples at 2,892 per L40S-hour: 1.4–1.9 h |
| Reads per draw | R+P 2,000 + R+P+L ≈ 1,010 + R+P+L(fix) where it differs from both ≈ 400 = ≈ 3,400 at 1.8–2.6 s: 1.7–2.5 h |
| Per draw | 3.1–4.4 h |
| 32 draws | 99–141 L40S-hours |
| Smokes (five pods) | about 3 h |
| **Total** | **about $111–157** at $1.09/h; worst case 1.5× about $235 |
| Wall time | about 20–29 h on five L40S at **$5.45/h** (under the $6/h cap; 7 draws on pods 0–1) |
| Verdict | CPU, under 3 h |

- **The 30 h per-pod budget holds** at the low and middle of the range. If the dry run's extra-entry count puts the per-pod estimate above 28 h, the cache-only phase runs first on all five pods (as `MP_CACHE_ONLY`). A sixth pod would break the $6/h cap.

**What must be built before declaring:**
- `scripts/lexical_miss_read.py`, a new file. It reuses `meaning_pack_read`'s machinery by import and never edits it: the set builder with the new salt and exclusions, entries and extra list, plan, draws with the copy rule, the verdict with the guards above, and content-word recall through `evaluator_diagnostics`' functions.
- `runpod/fleet/lexical_miss_read.sh` and tests.
- The sentence-set dry run (pins the set SHA and the counts).
- Two independent reviews, then the declaration (`date -u` first).

Optional before that:
- gate v3 (section 2.4);
- a text-only signer check of the top 50 mappings.

**Not known when this was written:**
- any instrument's read of any L form;
- the fresh set;
- its density and wrist predictions under T*.
