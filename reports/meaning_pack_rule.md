# Meaning pack read: rule

**Status: DRAFT, not yet declared.** The job refuses a declared read unless `MP_DECLARED` is this file's SHA-256 and the file passes `meaning_pack_read.check_declared`. Declaring replaces this status line only, after the review, with the time read from the clock.

Eval only: nothing trains. The only generation is the word cache of the 210 entries that neither the stacked read's stored caches nor the timed read's stored extra caches hold (25 of them letters). It uses the official recipe at the same draws and seeds. Code: `signtranslator/generation/meaning_pack.py` (the pack), `scripts/meaning_pack_read.py`, `runpod/fleet/meaning_pack_read.sh`, tests `tests/test_meaning_pack_read.py`.

**Why this read.** RC0 (`configs/rc0/candidate_v2.json`, canonical SHA-256 `b142e5a4…`) is the official form, finger filter F and the vocabulary fixes timed by V_t, switched on by the timed read's verdict (`09c0d858…`). Its meaning guard still marks meaning lost. On How2Sign c02/c04 train text (26,286 distinct captions, traced by the meaning guard v2) RC0 loses 2,586 of 6,419 critical modals ("have to", must, should, "can't" as an ability modal), clock times ("7 o'clock", "5 p.m."), and 1,060 names outright (2,211 more uncertain). Unmarked questions also remain, but they need facial grammar that no automatic reader sees, so they are not part of this read. Earlier evidence: the modality mapping was read as a report-only arm in the timed read (B+F+Vt+M against B+F+Vt: +0.0011 nats, lower bound −0.0015, every guard passed). A report-only arm cannot be adopted, so it needs a declared read of its own.

**The question.** On fresh sentences no instrument has read, is the base with the meaning pack P non-inferior to the base on instrument v1's likelihood margin over each form's own blank, keeping every guard? The meaning co-primary is met before reading: the meaning guard's critical-item completeness rises and no sentence regresses. If everything passes, P may join the base.

## 1. The pack

`meaning_pack.pack_selection(text, vocab, options, modality=…, clock=…, names=…)`. Every component is off by default. With all off it is `vocabulary_expansion.expanded_selection` itself, row for row (with no options, the official selection); this is tested on every text of the test battery. Pure and deterministic. Every label obeys the free fixes' discipline: a multi-letter vocabulary entry among the fix targets (here gate v1's united with gate v2's, 405 targets, as the timed read's M arm), or a gate-admitted entry. No label is invented. Every rule is a research hypothesis that a fluent signer must confirm.

### 1.1 M, the modality mapping

- **`vocabulary_expansion.map_modality`, unchanged**: the timed read's report-only arm.
- **Plus one fallback** (`map_inability`): "can't" and "couldn't" are signed with the one sign CANNOT when no row signs their ability concept.
  - Why: CAN fails the gate's G1, so `map_modality` cannot sign CAN NOT, and "She can't come" stays SHE NOT COME, which reads "she does not come". CANNOT passes G1.
  - Never applied to an n't that negates nothing ("Can't you see?"), to an idiom ("can't help but"), or to a "could" that `map_modality` refuses as unsure ("It couldn't be easier", "The sauce couldn't burn").
  - "couldn't" as CANNOT loses its past or conditional sense. The row records it as mapped, so the trace counts the modal as uncertain, not realised.

### 1.2 C, the clock mapping

A clock time is signed TIME + the hour's number signs (+ the minutes' number signs). This follows the ASL convention of marking a clock time with TIME (a tap on the wrist) before the number. a.m. adds MORNING (hours 1–11) or MIDNIGHT (12); p.m. adds NOON (12), AFTERNOON (1–5) or NIGHT (6–11).

A span is mapped only when it is unambiguous (`clock_spans`):
- `H o'clock` (H 1–12, digits or words);
- `H:MM` (H 0–23, MM two digits 00–59), but not inside a longer group ("1:30:15", "2.7:30"), not after a currency sign, and not before a duration unit ("3:45 minutes", "4:30 laps");
- `H am`, `H p.m.`, `5pm`, `10:15am` (H 1–12).

Mapping rules:
- **Whole or nothing.** TIME and every number sign of the hour and the minutes must be allowed, or the span keeps its rows. "7:30" without an allowed THIRTY stays as it was: TIME SEVEN alone would state another time.
- An hour the official selection already signs needs no target ("seven o'clock").
- The period sign is added only when allowed. Otherwise its tokens stay unsigned and the trace reports the unit missing.
- Known false positives: a sports score or a verse reference written H:MM ("John 3:16") reads as a time.

Clock times are rare in OpenASL. Only 26 of the pool's 20,963 captions change, because only nine hour words are gate targets (1–4, 6–9 and 11).

### 1.3 S, names fingerspelled (report only)

- **Which tokens are spelled.**
  - Only names found by the merged detector's high-precision evidence (`proper_nouns.detect`): a gazetteer word or phrase, a speaker label, or a title with its name.
  - Never a word found only by capitalisation (per-name precision 0.68 on hand-labelled train captions).
  - Inside a gazetteer entity the detector may widen the hit over a capitalised run ("Jim McLean Golf School"). Only the gazetteer tokens are spelled ("jim").
  - A token is spelled only if the selection leaves it unmatched (an official sign is never replaced), it is alphabetic, it has 2–12 letters, and every letter is allowed.
  - At most 12 letters per sentence, in sentence order.
- **Letters.** They are the vocabulary's single-letter entries: ASLLVD's 26, generated by the prior like any word and chosen by its own PMI (letters have no recogniser label).
- **S cannot be adopted by this read.** The declared letter check (R2 `round20/vocab-gate/gate.json`) refused spelling: **6 of 26** letters passed (b, g, h, m, p, q).
  - The prior's letters are recognised by handshape (24 of 26 letters at ≥ 0.8 of samples).
  - But 20 of them are copies of their roughly two ASLLVD training clips: retrieval by another route.
  - So S is read beside P, report only, to show its effect. Adopting it needs a new letter decision by the owner and a read of its own.

### 1.4 Text-only evidence: How2Sign c02/c04 train, meaning guard v2 (`meaning_pack_read.py derive`, `reports/meaning_pack_derivation.json`; 26,286 distinct captions; no instrument)

Critical items missing (uncertain), per type. RC0 is R; P is M + C.

| Type (critical items) | R | R+M | R+C | **R+P** | R+P+S |
|---|---:|---:|---:|---:|---:|
| modality (6,419) | 2,586 (0) | 593 (1,838) | 2,586 | **593 (1,838)** | 593 |
| negation (4,383) | 23 (348) | 23 (188) | 23 | **23 (188)** | 23 |
| number (6,854) | 1,200 | 1,200 | 1,198 | **1,198** | 1,198 |
| unit (1,015) | 441 | 441 | 437 | **437** | 437 |
| name (3,350) | 1,060 (2,211) | 1,060 | 1,060 | **1,060** | 65 (2,567) |
| question, suggestion | 369, 3 | unchanged | unchanged | unchanged | unchanged |
| **critical items not missing** | 75.41% | 84.04% | 75.44% | **84.06%** | 88.37% |
| sentences incomplete | 4,488 | 2,913 | 4,484 | **2,908** | 2,099 |
| sentences changed | | 7,114 (27.1%) | 6 | **7,118 (27.1%)** | 7,888 |
| sentences regressed (a critical item lost, or a conflict added) | | 0 | 0 | **0** | 0 |

- **M's mapped modals become uncertain, not realised.** The trace marks a mapped modal as uncertain until a fluent signer confirms the mapping. "Not missing" is therefore the completeness measure.
- **The inability fallback** turns 160 uncertain negations ("can't" signed NOT without its modal) into signed CANNOT.

**Density and length** (each form timed by V_t against the official selection; density is selected entries per predicted second; W5's slope is 1.236 shoulder widths per second per entry per second, raw pooled):

| | R+M | R+P | R+P+S, letters as entries | R+P+S, a spelled word once |
|---|---:|---:|---:|---:|
| mean density against R | −0.0044 | −0.0044 | +0.0158 | −0.0113 |
| predicted wrist, raw pooled: all / changed sentences | −0.005 / −0.020 | −0.005 / −0.020 | +0.020 / **+0.065** | −0.014 / −0.047 |
| sentences denser than R | 1.35% | 1.36% | 5.0% | 1.5% |
| seconds added where changed | +0.64 | +0.64 | +1.06 | |
| frames over official: p95, max; share over 2× (R: 1.21, 8.0, 0.60%) | 1.33, 8.0, 0.81% | 1.33, 8.0, 0.82% | 1.44, 26.2, 1.65% | |

- **P does not raise density.** V_t times every added modal or clock sign at the official sentence's scale.
- **The letters are the wrist risk.** Counted as entries, a spelled word adds many short signs, and W5's slope predicts +0.065 shoulder widths per second on the sentences S changes. That is an upper bound: the slope was fitted on lexical signs, while fingerspelling holds the wrist roughly in place.
- **S's 26× length** comes from V_t's official-scale stretch (I053) applied to the letters' weight. Under T* the 1.75× cap holds it.

### 1.5 Spelled-letter timing (S only)

The rule:
- **Plan weights.** Each letter carries the declared letter timing of `vocabulary_expansion.LETTER_TIMING`: Wheatland et al., Table 1, normal column, 0.54 / 0.48 / 0.41 s per letter for words of ≤3, 4 and 5+ letters, including a one-frame bridge to the next letter.
- **Density.** In V_t a spelled word counts as **one** lexical unit, and its letters count in the body weight. A fingerspelled word is one lexical item, and W5's density is lexical entries per second.
- **Under T*,** every sign, letters included, is floored at 0.365 of its own length. A letter's own length is its planned core (`letter_cores`). So no letter runs faster than about 6.7 letters per second.

Data (ASLLRP train, fingerspelled glosses `fs-`, 410 words of ≥ 2 letters; never val or test):
- A letter takes a median **0.0945 s** (p25 0.075, p75 0.120).
- A lexical sign takes a median 0.200 s.
- So a letter takes **0.472** of a sign's time in native continuous signing.

The declared weights give a letter 0.76–1.00 of the base's median lexical plan weight (0.542 s). Letters are thus about 1.6–2.1× slower, relative to signs, than in native signing. This is deliberate: Huenerfauth (2009) found avatar fingerspelling at 4.1 letters per second hard to understand. Realised on train text under V_t: a median **2.40 letters per second** (p10 1.26, p90 3.43). Letters at the data's ratio would run at about 4–5 letters per second, beyond what avatar evidence supports. **Only a Deaf reader can settle the rate.**

## 2. The base and each form's frames

**The base is RC0, or RC0 at T*.**
- The plan reads the timing floor and cap read's verdict (R2 `round20/timing-floor-cap-read/verdict.json`): its `kind`, `void`, `adopted` and `declared_rule_sha256` only, never a figure.
- If it stands, is not void and adopted T*, the base timing is T*; otherwise it is V_t.
- The verdict's SHA-256 and the timing are written into the plan. The verdict re-derives the plan, so it re-reads the same file.
- **No verdict stored: the plan refuses.** The read waits for that verdict, expected about 2026-12-26 early UTC.

**Frames** (`form_frames`). Notation: F0 is the official frames, n0 and W0 the official selection's sign count and body weight. A form's lexical units n count each sign once and each spelled word once; its body weight W is the sign-fitted plan's (letters at their declared weights).
- **V_t:** F = `timed_frames(F0, n0, W0, n, W)`.
- **T*:** cap, then floor, as `timing_floor_cap.star_frames`. A form with letters is floored with every sign at 0.365 of its own length.
- **The same function times the base.** On RC0's words it is RC0's own frames: tested equal to `timed_vocab_read.timing_record` (V_t) and `timing_floor_cap_read.timing_record` (T*) on every test sentence.
- **Each form's blank is the blank at its own length** (duration-matched per form and sentence).

## 3. Forms

| Form | Words | Role |
|---|---|---|
| **R** | RC0's (candidate_v1's options: gate v1's 404 targets, its 17 admitted entries) | the base |
| **R+P** | P = M + C, fix targets gate v1 ∪ v2 (405: adds MUST) | **the decision arm** |
| R+M | M alone (the same targets) | report only |
| R+C | C alone (the same targets) | report only |
| R+P+S | P + S, every letter of the vocabulary | report only |

- Every form is composed by the stacked read's engine at its own frames, with finger filter E (5 Hz, 4th order) and core margin 0.1 s. A spelled word's letters carry their group, so the render plans them by `spelled_fitted_plan`.
- No NMM layer and no meaning guard on the motion, as in the timed and T* reads.
- **Reads are not repeated for identical states.** R is read on every sentence. Any other form is read only where its (words, groups, frames) are no earlier form's; elsewhere it takes those reads, marked `copied_from`. The control checks every copy.

## 4. Sentences: four pinned strata of fresh OpenASL captions

**Source:** OpenASL v1.0 captions, as the timed and T* reads. Licence CC BY-NC-ND 4.0: the sets stay in the private store.

**Excluded, in order:**
1. Every video and text the T* read excluded: YouTube-ASL's and the project manifests' videos; the texts of r10, r14b, r19, ASL STEM Wiki, the G4 manifest, FLORES dev and devtest, D20, C20, the rater draw, the stacked read's set and the modality read's 600 (`e1d6c3a85f8e8410d7644d7ff10b3eadd86dada05b936e22ce959565c96e3bf0`); the timed read's two sets (`790dc77ddc9eb8c08124e4aa32d7278bbf7248f6e1193ac6c14c2a6aa349ceca`, `8620e2220ba760f2146d6678625ba682622d8aae6b8acc3b7b8bf16f470aabb6`).
2. **The texts of the T* read's three sets** (natural `6c94f80068d83d05c272919298aec170b53b777e678d1266258bbb4bfc592a23`, 800; changed `ce33751d86829b83427c7a355b2dfd4a0f9b616362923ed7835bddc644f77d18`, 300; capped `3344a1fbd25e413b9e6bbd44feff5c4fac4617e2d0081845bae3282748fba6a4`, 100).
3. Empty and repeated texts; length outside 3–40 tokens.

**Counts** (dry run on R2, 2026-12-25; text only, no instrument):

| Step | Rows |
|---|---:|
| OpenASL rows | 98,420 |
| In a YouTube-ASL or project video | 71,289 |
| Empty / repeated | 3 / 2,093 |
| An excluded text | 3,380 (T* 800 + 300 + 100, timed 800 + 370, modality 600, r10 285, r14b 323, r19 406, STEM 1, D20 2, C20 2; a text may sit in several) |
| Outside 3–40 tokens | 692 |
| **Pool** | **20,963** (P changes 2,041; S 3,462; C 26) |

| Stratum | Sentences | Videos | SHA-256 | Role |
|---|---:|---:|---|---|
| **natural**: the pool by SHA-256(`meaning-pack-read|` + clip id), at most 2 per video | **800** | 511 | `f0126a3ea32e9d938e14c3cc792a61056f7a4e563a850c373471a9fdd39b643a` | the primary and every guard but the changed-subset guard |
| **changed**: outside the natural clips, P changes the words; videos the natural set does not use first | **830** | 522 (549 sentences share a natural video) | `3a91741aca5ad099ccb02b6f553a165c68324c2deb9b0cdc30aefb32c29c1d9f` | the changed-subset guard |
| names: outside both, S spells a name | 150 | 120 | `619286f652e7e82c757cca34287b6eeab75708e37185696800813355b5d05fe1` | report only |
| clock: outside the three, C maps a time (every one left) | 14 | 14 | `9942d6270d1c3274af208287ac1f349d3beb65b78319981021601886569f1e54` | report only |

- **The natural set**, text only: P changes 70 sentences (8.75%: M 69, C 1); S would change 128.
- **The changed subset** is the natural set's 70 plus the changed stratum's 830 = **900 sentences**. A video shared across strata is one cluster of the bootstrap.
- **C's own effect rests on 25 sentences** (natural 1, changed 10, clock 14). It is report only and cannot be powered: the pool holds no more.

**Limits, stated before any read:**
- captions are translations of ASL, out of How2Sign's domain;
- pretrained text parts may have seen such captions (paired: every form);
- text only, no real form is read;
- the changed, names and clock strata are selected subpopulations;
- both preconditions are text only, so they are known to hold before reading (section 5).

## 5. Reads and the decision

**Per draw, form and sentence read** (the timed read's reads, `timed_vocab_read.read_subsets`):
- v1's hypothesis;
- own and deranged reference log-likelihood per token (the derangement within each stratum);
- the blank's log-likelihood at the form's own length;
- recogniser v2 own-word and next-sentence recall (within the stratum);
- the six span readings.

**Bounds:** every bound is a two-way percentile bootstrap over the 32 draws and the videos of the sentences a condition reads: **10,000** resamples, seed 0. BLEU uses `twoway_bleu` on the same resamples.

**Primary (P1), the natural set.** Likelihood margin over blank, R+P minus R, paired per draw and sentence. Non-inferiority: the one-sided 97.5% lower bound must be above **−0.015 nats**.

**Guards (all required):**
- **Changed subset.** The same margin on the 900 sentences P changes (natural and changed strata). The lower bound must be above **−0.03 nats**. 91% of the natural set is identical in both arms, so P1 is diluted about elevenfold, and this guard is the real test.
- **Sentence-specific margin** (natural): own − deranged, lower bound above **−0.015 nats**.
- **Spotting** (natural): own-word recall minus next-sentence recall, 95% lower bound above **−0.02**.
- **BLEU** (natural): per-draw corpus BLEU difference, lower bound above **−0.50**.
- **Wrist floor** (W5's rule, natural): R+P's six span readings against R's.
  - If all six of R's lie inside the pinned real-signer span, all six of R+P's must too.
  - Otherwise none may lie further outside.

**Preconditions, met before reading (not guards).** Both are text only. `inputs` (before any spend; under both base timings while the T* verdict is not stored, so a smoke may run before it) and the plan refuse to start if either fails. The verdict re-checks both on the stored entry list (refused if either fails) and reports them under "preconditions met before reading".

- **The meaning co-primary.** The meaning guard v2 (`meaning_trace`, `version="v2"`) on each form's rows. The share of critical items not missing must be higher for R+P than for R on the changed subset **and** on the natural set. On both, no sentence may have a critical item missing that R carries, or a conflict R has not. The dry run (identical under either base timing):

| | Critical items | Missing R → R+P | Not missing R → R+P | Incomplete sentences R → R+P | Regressed |
|---|---:|---:|---:|---:|---:|
| changed subset (900) | 1,728 | 648 → 332 (modality 314 → 9, unit 23 → 17, number 160 → 155) | **62.50% → 80.79%** | 460 → 206 | 0 |
| natural (800) | 1,242 | 307 → 279 (modality 35 → 8, unit 14 → 13) | **75.28% → 77.54%** | 213 → 194 | 0 |

- **The length precondition.** On the natural set, R+P's share of sentences over **2× the official** frames is at most R's share plus **1 point**. Dry run: V_t base R 0%, R+P 0.37%; T* base 0% and 0%.

**Adoption.**
- **If P1 and every guard pass:** P (M with its fallback, and C) may join the base. A configuration that switches it on must cite this verdict and needs its own review.
- **Otherwise:** the base stays without P.

**Report only, deciding nothing:**
- superiority (P2), **on the duration-matched margin only**: the same lower bound above 0;
- **the raw own and raw blank differences** of every comparison (what each side of the margin did; a longer form lowers both);
- the changed subset with every guard;
- **per component:**
  - M alone and C alone against R on the natural set with every guard;
  - each on every sentence it changes;
  - R+P on the clock stratum;
- **S:**
  - R+P+S against R+P on every sentence S changes;
  - on the names stratum with every guard;
  - R+P+S against R on the natural set with every guard;
- each form's margin over blank, frames, density (letters as entries and a spelled word once), frames-over-official quantiles and share over 2×, per subset.

**Refused (no verdict written):**
- a control naming another rule than the declared SHA-256;
- draws read by more than one code digest, or by other code than the verdict's;
- a bootstrap other than 10,000;
- a draw not final;
- strata not 800, 830, 150 and 14;
- a stored plan other than the one this code makes then;
- a precondition failing on the plan or on the stored entry list.

**Void (a verdict is written, nothing is adopted, not retried):**
- a control miss:
  - another plan, entry list, set or order, base timing, or rule constant;
  - a cache part not this draw's (the stored parts not the plan's pinned ones; the timed part not from its extra list; the extra part not the accepted lowest-n folder or not exactly the extra entries);
  - a form missing;
  - words, groups, frames or official frames other than the entry list's;
  - a timing record breaking the rule (`check_timing`: a form not at `form_frames`, shorter than official, R not RC0's words, under T* a core below its floor);
  - rendered cores other than the plan's, or resampled core windows of the signs other than their recorded cores;
  - a copy where the state differs, or whose reads differ;
  - a likelihood missing;
- a smoke's read among the draws;
- another entries or extra list than the stored ones;
- any form's words, groups, frames or blank likelihoods differing between draws.

## 6. Power and size

**The planning model**:
- **The sentence spread, from M itself.** The timed read's report-only M arm (verdict `09c0d858…`, as recorded in the model card) read +0.0011 with lower bound −0.0015 on the natural set. That is a two-way SE of 0.00133 over 800 sentences, all of whose variance sits on the 75 it changed: a sentence SD of **0.123**.
- **The stress case, V's word changes.** The timed read's changed subset (451 sentences, +0.111, lower bound +0.093) gives a sentence SD of **0.195**.
- **The draw SD**: the stacked read's changed planning figure, 0.0157, not shrunk (conservative).
- 20% of the sentence effect is shared within a video. An unchanged natural sentence contributes exactly 0.

**Simulated** (`meaning_pack_read.py power`, `reports/meaning_pack_power.json`; 1,000 reads per cell, 1,000 resamples each, decided as the verdict decides). Natural set 800 with 8.75% changed. Changed-subset guard at −0.03 nats:

| Changed subset | Sentence SD | SE | Passes at truth 0 | at −0.02 | Level at −0.03 |
|---:|---|---:|---:|---:|---:|
| 300 | M 0.123 / V 0.195 / 2×M | 0.0080 / 0.0122 / 0.0152 | 0.972 / 0.692 / 0.497 | 0.241 / 0.130 / 0.098 | 0.027 / 0.027 / 0.028 |
| 600 | M / V / 2×M | 0.0060 / 0.0089 / 0.0110 | 0.997 / 0.931 / 0.807 | 0.420 / 0.214 / 0.158 | 0.022 / 0.026 / 0.027 |
| **900 (this read)** | **M / V / 2×M** | **0.0051 / 0.0074 / 0.0091** | **1.000 / 0.973 / 0.905** | 0.498 / 0.272 / 0.197 | 0.020 / 0.018 / 0.018 |

- **Why 900.** It passes a harmless P with probability ≥ 0.9 even at twice M's spread (0.905), and 0.973 at V's spread. 600 would fall to 0.81 at twice M's spread. The extra 300 sentences cost about $14 (section 8).
- **P1** passes with probability ≥ 0.998 at truth 0 in every cell. It also passes ≥ 0.98 at −0.03 on every changed sentence, so it is close to decorative; the changed-subset guard is the real test.
- **The sentence-specific, spotting and BLEU guards** were not simulated. They passed the timed read's comparison, whose changes (V's words) were of the same kind.
- **The wrist floor** is not simulated: it compares means over 25,600 natural-set reads. Text only, R+P lowers the natural set's mean density from 1.2314 to 1.2295 entries per second (T* base: 1.1804 to 1.1794). W5's slope predicts −0.002 raw pooled.

## 7. Draws and caches: two stored parts reused, one built

- **Draws 201–232**, the stacked read's 32.
- **Each draw's cache has three pinned parts:**
  1. **The stacked read's stored cache** of the draw (794 entries, pinned by SHA-256 in the plan and checked complete).
  2. **The timed read's stored extra cache** of the draw: 353 entries, built from its `inputs/extra.json` (`3ccce1e3…`), each of the 32 indexes pinned by SHA-256 in code and checked complete.
  3. **This read's extra cache** of the 210 entries both lack (25 letters), built here under `caches/draw<K>/` or a declared retry folder.
- **The recipe:** W14b step 30000, gains on, guidance 1.5, part temperatures 1.1/1.1/1.1/1.0, 16 samples, v3d's choice (letters: the prior's PMI). The seeds are `rerank_seeds(draw_seed(e, K), 16)`, per entry and draw.
- **What the reuse rests on:** the same code, seed and recipe, GPU nondeterminism aside. The plan refuses unless each of the sampling path's seven files still has the SHA-256 it had at 13ea125 (`timed_vocab_read.SAMPLING_SHA`).
- **Not reused: the T* read's extra cache.** Its 137 entries are its own sentences' words, and its index SHA-256s are not known before it finishes. Reusing it would save at most about $10 of 210 entries' generation.
- **The store opens from the T* read only:** its three sets (texts, for exclusion) and its verdict (the base's switch). Never its draws, caches, logs or plan (`meaning_pack_read.allowed`).
- **Reuse costs independence:** this read shares word samples with the stacked, timed and T* reads, so their results correlate through the draws.

## 8. Compute (estimate; nothing has run)

| Item | Estimate |
|---|---|
| Extra cache per draw | 210 entries × 16 samples = 3,360 samples at W5's 2,892 per L40S-hour: 1.16 h |
| Read per draw | 3,111 sentence-form reads (R 1,794, R+P 915, R+P+S 396, R+M 3, R+C 3) at the stacked read's measured 1.8–2.6 s each: 1.56–2.25 h |
| Per draw | 2.72–3.41 h |
| 32 draws | 87–109 L40S-hours |
| Smokes (five pods) | about 3 h |
| **Total** | **about 90–112 L40S-hours, about $98–122** at $1.09/h |
| Worst case (1.5×) | about $183 |
| Wall time | about 19–24 h on five L40S at $5.45/h (under the $6/h cap; seven draws on pods 0–1; the 30 h budget per pod holds) |
| Verdict | CPU, under 3 h |

**Commands, after the declaration and after the T* verdict stands** (from `~/.sign-translator-ops`; the bundle frozen at the declaring commit `<c>`, the same bundle on every command):

```
bash make_bundle_at.sh <c> code-mp-<c>.tgz
BUNDLE=code-mp-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh mp-smoke "MP_PHASE=draws MP_POD=0 SMOKE=1 bash runpod/fleet/meaning_pack_read.sh"
for p in 0 1 2 3 4; do   # five L40S, $5.45/h, no other project pod running
  BUNDLE=code-mp-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh mp-p$p "MP_PHASE=draws MP_POD=$p MP_DECLARED=<sha256> bash runpod/fleet/meaning_pack_read.sh" &
done; wait
BUNDLE=code-mp-<c>.tgz CPU=8 DISK=50 bash run_job_pod.sh mp-verdict "MP_PHASE=verdict MP_DECLARED=<sha256> bash runpod/fleet/meaning_pack_read.sh"
```

**Running it** follows the T* read's conventions, unchanged:
- smoke first, per pod: a10's reproduction, then every form on up to 7 How2Sign c02 train sentences (the first 5 P changes, the first S changes, the first C changes), on draw 201's stored caches plus a 4-sample extra cache;
- preflight: the declared SHA; nothing outside the kept folders; no void; every stored control by this code; a cause after any earlier declared run; start markers; recovery of seen draws;
- write-once sets, entry lists and plan, resumable cache shards and retry folders, uploads with control.json last, void markers that stop every pod, `verdict.json` last of all;
- no outcome figure goes to stdout or a log;
- extra caches may run first (`MP_CACHE_ONLY=1`);
- the same timeouts and the same 30 h budget per pod.

**Keys:** under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/meaning-pack-read/`.

## 9. Known when written, and open points

**Known:**
- the timed read's verdict figures (sections 1 and 6);
- the T* read's three sets (texts, for exclusion);
- the pack's train-text figures (section 1);
- the four strata's text-only counts, the preconditions on them, densities and length shares;
- the simulated power;
- the gate's letter check.

**Not known:** any instrument's read of any sentence of the four strata, any wrist reading of them, and the T* verdict.

**Doubts:**
- **Fingerspelling is out of P.** The gate's letter check refused the prior's letters (copies of about two clips each). S is measured, not adoptable. Names stay missing in RC0+P (1,060 on train).
- **C is nearly empty.** Few clock times in OpenASL and only nine hour words are gate targets. Its report-only effect rests on 25 sentences.
- **M's mapped modals stay "uncertain" in the trace.** The co-primary counts them as not missing; only a fluent signer can say whether WILL/FUTURE, MUST, MAYBE or CANNOT read as intended.
- **The automatic readers see no face.** Modals carried by facial grammar or by time signs are out of reach, as are unmarked questions.
- **The meaning co-primary is circular by design.** The trace counts what the planner adds, so it is known before reading and declared as a precondition, not as evidence of comprehension.
- **The base is decided by another read's verdict.** If T* is adopted, every form is timed by T*. The preconditions hold under both (dry run).
- **The sentence spread of the planning model is M's own report-only arm** (75 changed sentences); V's spread is the stress case.
- **Reuse of two stored caches** rests on the sampling path being unchanged since 13ea125 (pinned and checked).
- **Code digest.** `provenance.code_digest` covers every `scripts/*.py` and `signtranslator/`. Merging this read into main changes the digest of any job bundled from main afterwards.
- **The deployed form needs its own configuration change** (`rc_translate` does not implement P).
