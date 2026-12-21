# Phase 3b: vocabulary coverage and the tokenizer round trip (two cheap measurements)

Written 2026-12-20 (UTC). Read-only: no pod, no training, no commit, nothing written to R2. R2 was read for manifests and stored reads only, each checked against its pin. Sets measured: **D20** (500) and **val broad**, the How2Sign val pool (c01/c03/c05) minus C20 (1,000), minus the C20 reserve (562) and minus any clip sharing a normalised text with them: 1,534 sentences, which hold D20, the 1,000 and the 300. C20 and reserve texts were used only to build that exclusion and were never measured. No test partition and no c00 were read.

Scripts: `scripts/phase3b/coverage.py`, `scripts/phase3b/stored_rt.py`, `scripts/phase3b/fetch.py` (untracked; they read local copies in the session scratchpad `phase3b/data/`). Outputs: scratch `phase3b/out/coverage.json` (every unmatched type, 2,096 rows) and `phase3b/out/stored_rt.json`.

## 0. Summary

- **Coverage today is low, and most of the gap is function words.** The official form's selection (r10 vocabulary, 2,378 entries) signs **57.7% of D20's content tokens** (non-stop). It reproduces the stored a10 `coverage` exactly: exact 42.49%, fallback 4.90%, stop 17.94%, unmatched 34.68% of 9,721 tokens. 98.4% of sentences have at least one unmatched content word, **81.2% have ≥ 30% unmatched** and 34.8% have ≥ 50%. Val broad is the same: 57.9%, 98.2%, 81.8%.
  - Of D20's 3,371 unmatched occurrences: function words 44% (you 301, it 174, your 146, this 99, so 96, I 89, or 64, just 63), common content words 33%, contractions 10%, rare words 9%, names 2.5% and digits 0.5%.
- **Fill from held, generator-permitted material: 57.7% → 88.1% of content tokens on D20** (val broad 87.7%). Sentences with ≥ 30% unmatched drop from 81.2% to **9.8%**. The steps:
  - The generator's own r14b vocabulary alone gives 79.0%. W14b already trained on it, so this needs no new data.
  - WLASL v1 train glosses, ASLLRP continuous train segments (pointing and fingerspelled words) and contraction aliasing add 9 points.
  - Val partitions add 0.5 points. 3D-LEX adds nothing: every validated gloss is already in WLASL or Sem-Lex. ASL Citizen (recognition-only) would add nothing either.
- **With fingerspelling: 92.5%** (names and rare words), 92.8% with digits as number signs, and ≥ 30% unmatched falls to 3.2%. Fingerspelling every remaining content word reaches 97.8%, but that includes common words such as *anything* and *stuff*, which have signs. The residual 2.2% is function words with no held sign (just, would, into, might, could, by, actually).
- **Fingerspelling capability: none at the motion level.**
  - The planning and grammar layers have a symbolic `FINGERSPELL` event (`signtranslator/grammar/sir.py`, `integration.py`, `planning/lexicon.py`; `grammar_tests.realise_with_fingerspelling` builds fixtures only).
  - The composition deliberately never matches single-letter entries (`compositional._matchable`).
  - There is no letter-sequence composer and no fingerspelling timing.
  - The raw material exists. The generator trained on **all 26 ASLLVD letters** (50 train clips, mostly 2 per letter; Sem-Lex adds 2), and on number words (zero–thirteen, twenty, thirty, hundred, thousand, million, first–third). ASLLRP continuous holds 766 fingerspelled and 562 lexicalised-fingerspelling sign tokens, whole words with spans and no letter timing.
  - Digit tokens stay unmatched because no digit-to-number-word mapping exists. That is a free fix.
- **Caveat that dominates the vocabulary lever.** The vocabulary route has already been read on v1 and did not pay:
  - A1: r14b vocabulary on the oracle and on generated a0 −0.244 BLEU / −0.076 nats.
  - A3/A5: the top-10 added words (pointing and fingerspelled segments) were not confirmed over 8 draws.
  - The parent-controls coverage bands do show a strong *association*: composition's margin over still is 0.491 on clips with > 0.5 word coverage against 0.217 at 0.25–0.5. But coverage is confounded with the kind of sentence.
  - So coverage is a release-bar and comprehension lever (raters, the "unseen signers" and negation conditions), not an established M1 lever on v1.
- **Tokenizer round trip: stored reads mostly answer it at true length.**
  - On D20, real monocular (nearest fill) through d2's round trip loses **−0.0168 nats [−0.0260, −0.0079]** (resolved; 41% of monocular's small margin over blank) and **−0.262 BLEU [−0.613, +0.077]** (not resolved). Two-view loses −0.0453 nats and −0.497 BLEU.
  - About 75–95% of the loss is the encoder and decoder, not the codebook (V1/B4 reads).
  - Composition already sits at real monocular's likelihood (0.396 vs 0.395 over still), above the round trip's ≈ 0.363.
  - Round 15's oracle → oracle@recon −0.272 [−0.517, −0.030] BLEU (the 1,000) mixes the round trip with marks, neutral fill and gains. The D20 parent-controls "oracle" (2.163) is *already* a d2 round trip.
  - **Not stored:** predicted timing, an un-round-tripped oracle on D20, parent and mirror round trips, and a composition idempotence control. §2.3 gives a ≈ $2–4 eval-only read and a draft rule. My recommendation: the stored numbers are enough to keep a tokenizer upgrade out of the top phase-3 levers. Run the read only if phase 3 wants the predicted-timing figure before closing the question.

## 1. Vocabulary coverage

### 1.1 Method

- Selection: `compositional.selection_details` on the r10 training vocabulary (`training_vocabulary(round10-mixed-v1, ROUND15_CORPORA)`: 2,378 entries, the a10 report's `round20.vocabulary`).
  - The rebuild reproduces a10's stored `round20.coverage` token shares and word total exactly.
  - D20 was rebuilt from the manifest with `build_round20_sets.build` and matches `d20.json` clip for clip.
- **Content tokens** are tokens not dropped as stop words. **Per-sentence coverage** is the covered share of a sentence's content tokens, averaged over sentences.
- **Categories of unmatched tokens**, declared in `coverage.py`:
  - digit;
  - number word;
  - contraction;
  - function word, from a fixed list (pronouns, determiners, prepositions, conjunctions, modals, discourse adverbs);
  - **name**: capitalised in ≥ 50% of its mid-sentence uses in How2Sign train plus the measured texts;
  - **rare**: How2Sign train-text frequency ≤ 3;
  - common content word: everything else.
- **Held gloss sources and licence status** (entries are normalised English texts):

| Source | Entries | May feed the generator? | Motion held? |
|---|---:|---|---|
| r10 vocabulary (ASLLVD, RIT, WLASL-r6 train; official) | 2,378 | yes | yes |
| r14b vocabulary (adds Sem-Lex v2 train; W14b trained on it) | 6,150 | yes (Sem-Lex CC BY-NC-SA) | yes |
| WLASL v0.3 manifest-v1 train (C-UDA; superset of wlasl-text-r6) | 1,858 | yes | yes (converted states) |
| ASLLRP continuous train segments (`comp_a3_tokens.token_segments` rules: IX/POSS pronouns, fs-/# spellings, single-entry lexical) | 85 of the unmatched types | yes (DAI terms) | yes (segments) |
| Sem-Lex v2 val; ASLLVD/RIT/WLASL val | 2,756; 1,032 + 1,097 | needs repartition | yes |
| ASLLVD/RIT/WLASL **test** | 1,220 | no (test) | counted only |
| 3D-LEX validated skeleton (CC BY 4.0, mocap, needs retargeting) | 611 | yes | yes, other format |
| ASL-LEX 2.0 IDs and lemmas; PopSign game list (250; only "zebra" held) | 2,309; 250 | gloss only | **no** (videos not taken) |
| ASL Citizen gloss map | 1,381 | **no** (recognition-only) | info only |
| ASL STEM Wiki | not counted | **no** (instruments only) | n/a |

### 1.2 Coverage by tier

Each cell gives content-token coverage | mean per-sentence coverage | sentences fully covered | sentences with ≥ 1 unmatched | sentences with ≥ 30% unmatched, all in %.

| Tier | D20 (500 sentences, 9,721 tokens) | Val broad (1,534 sentences, 28,204 tokens) |
|---|---|---|
| T0 official r10 | 57.7 \| 57.0 \| 1.6 \| 98.4 \| 81.2 | 57.9 \| 56.9 \| 1.8 \| 98.2 \| 81.8 |
| T0c + contraction alias (n't → not, else first piece; no new clip) | 60.2 \| 59.8 \| 2.2 \| 97.8 \| 75.6 | 60.6 \| 59.9 \| 2.5 \| 97.5 \| 75.1 |
| T1 r14b selection vocabulary only | 79.0 \| 77.6 \| 9.0 \| 91.0 \| 25.4 | 78.6 \| 77.2 \| 9.7 \| 90.3 \| 26.1 |
| **T2 (a): T1 + WLASL v1 train + ASLLRP segments + contraction alias** | **88.1** \| 87.6 \| 27.6 \| 72.4 \| **9.8** | **87.7** \| 86.9 \| 26.5 \| 73.5 \| 10.1 |
| T3 T2 + val partitions (Sem-Lex, ASLLVD, RIT, WLASL) | 88.6 \| 88.1 \| 28.4 \| 71.6 \| 9.0 | 88.3 \| 87.5 \| 27.9 \| 72.1 \| 9.3 |
| T4 T3 + 3D-LEX validated | 88.6 (no change) | 88.3 (no change) |
| **T5 (b): T4 + fingerspell names and rare words** | **92.5** \| 92.4 \| 38.6 \| 61.4 \| **3.4** | **92.4** \| 92.2 \| 40.7 \| 59.3 \| 3.3 |
| T6 T5 + digits as number signs | 92.8 \| 92.6 \| 39.0 \| 61.0 \| 3.2 | 92.9 \| 92.6 \| 41.7 \| 58.3 \| 3.0 |
| T7 T4 + fingerspell every remaining content word (upper bound, unnatural) | 97.8 \| 97.7 \| 73.6 \| 26.4 \| 0.6 | 97.8 \| 97.6 \| 74.5 \| 25.6 \| 0.8 |
| Info: a gloss exists anywhere (incl. ASL-LEX/PopSign, no motion) | 89.0 | 88.6 |
| Info: + ASL Citizen (not allowed) | 88.6 (no change) | 88.3 |

D20 token shares at T2: exact 63.2%, fallback 4.1%, added segments 2.4%, contraction alias 3.4%, stop 17.1%, unmatched 9.8% of all tokens.

### 1.3 What is unmatched under r10

- **2,096 unmatched types.**
  - D20 occurrences by category: function 1,483, common content 1,127, contraction 343, rare 315, name 84, digit 16, number word 3. Total 3,371.
  - Val broad: 4,161 / 3,175 / 1,020 / 987 / 272 / 104 / 6. Total 9,725.
- **Top unmatched words, D20 count (val broad count):**
  - pronouns and function words: you 301 (819), it 174 (475), your 146 (374), this 99 (286), so 96 (290), i 89 (243), or 64 (155), just 63 (173), as 49 (118), will 40 (98), they 30 (95), them 31 (84), at 27 (79), our 20 (73), into 21 (60), would 23 (56), he 17 (50), their 16 (48);
  - contractions: it's 47 (137), you're 47 (116), we're 37 (131), i'm 32 (83), that's 24 (78), don't 25 (73), there's 17 (47);
  - content words: way 32 (70), sure 28 (67), different 20 (52), another 22 (35), need 16 (40), hand 15 (37).
- **First held source that serves each D20 unmatched occurrence:**
  - r14b train 1,638 (48.6%);
  - WLASL v1 train 179;
  - ASLLRP fingerspelled segments 157;
  - ASLLRP pointing segments 101;
  - Sem-Lex val 17, ASLLVD/RIT/WLASL val 13, WLASL val 5;
  - PopSign or ASL-LEX gloss only 29;
  - test only 1;
  - **none 1,229 (36.5%)**.
- **Still unmatched after T4: 917 occurrences in D20** (val broad 2,741). By category: common content 405, rare 251, function 173, name 64, digit 16.
  - Top: just 62, would 23, into 21, might 15, could 12, by 9, jack 9, anything 8, actually 6, okay 6, case, cord, stuff, parsley, massage, particular, extension, found, corrosion, zone.
- **Fingerspelling candidates with no motion source** (D20 + val broad):
  - names: 143 types, 272 occurrences. Examples: brad, john, laura, gibson, oregon, smirnoff, klein, firefly, ocd, and single letters k, v, e, q, x, which the text spells out;
  - rare words: 583 types, 1,016 occurrences (resin, flounder, corrosion, amplifier, eyeliner, borax …);
  - digits: 28 types, 120 occurrences. These take number signs, not fingerspelling.
  - About 511 common content types (1,562 occurrences) also have no held sign: anything, stuff, obviously, heat, cord, safety, particular, exactly. ASL signs most of these, so they need clips or synonyms, not fingerspelling.

### 1.4 Reading

- **(a) Adding available glosses: about 88% content coverage, ≥ 30%-unmatched sentences down from about 81% to about 10%.**
  - Most of it (21 points) is the r14b vocabulary the W14b prior already trained on. That is a selection change with zero new data. It was A1's arm, and it read lower on v1.
  - Contraction aliasing (+2.5 points) needs no clip and is negation-safe (n't → not, as A3 did).
- **(b) Fingerspelling the rest of the names and rare words: about 92.5%.**
  - It needs a letter-sequence realiser that does not exist yet: compose ASLLVD letter entries at fingerspelling rate.
  - It is within the architecture, because the prior trained on those letters. But it lengthens sentences, so it interacts with predicted timing and the wrist bar, and its quality is unmeasured. Only 2 clips per letter, and the instruments read isolated letters poorly.
  - **Fingerspelled output needs Deaf review before any claim,** like A3's pointing and fingerspelled entries.
- **The residual is mostly English function words** that ASL drops or expresses grammatically (just, would, might, could, into, by). Coverage of these is not a fair target, and fingerspelling them would be wrong.
- **Evidence status:**
  - On v1, more words have not read higher: A1 −0.244 BLEU / −0.076 nats generated; A5 not confirmed.
  - The parent-controls bands (coverage > 0.5: margin 0.491, 89% of real's; 0.25–0.5: 0.217; < 0.25: −0.039) are an association across sentences, not a paired effect.
  - Any coverage lever for M1 needs a paired read under its own declared rule. For the release bar, coverage feeds comprehension directly.

## 2. Tokenizer round trip

### 2.1 How "@recon" was made

- **Round 15** (`round15_compose_eval.py`, refiner path; `oracle-refined-r1.json`, the 1,000):
  - `<variant>@recon` = the composed form tokenized with the refiner's tokenizer (d2, `tokens-rvq-d0b-r3d-d2` step 5000, sha 021ee00a), decoded **as a generation** with d2's accepted decoder gains and the generator's post-processing.
  - The input oracle is real word clips with their own tracking marks, untracked frames neutral-filled by `diffusion_targets` for the encoder. The output is all-valid.
  - So oracle → @recon mixes four things: the round trip, marks → all-valid, the neutral fill and the gains.
- **Round-20 D20 parent-controls `oracle`** (2.163, 8 draws): real word clips through d2's round trip (`build_recon_states.decode_state`, no gains, A5's recipe), then cut and stitched. **It is already @recon.** States are stored at `round20/parent-controls/composed/draw{1..8}/states/*-oracle.npz`.
- **V1 and path-read forms** (`tok_v1.cap_form`): `rt_nearest` = nearest-valid fill, then d2's round trip (`tokenizer_recognisability_check.round_trip`, no gains). This is the clean marks-free form.
- The W14b prior's tokenizer is d2 (`training-runs/tokens-rvq-d0b-prior-r14b-w14b/run.json`), so these reads concern the official generator's tokenizer.

### 2.2 What stored reads already say

All on v1, D20 at true length. Paired over clips with 2,000 bootstrap resamples, from the stored per-clip hypotheses and NLL, using the project's `corpus_bleu`. Every form reproduces its stored BLEU.

| Pair (from stored forms) | BLEU | Likelihood (nats) | Share of the second form's margin over blank |
|---|---|---|---|
| real mono nearest → real mono round trip | −0.262 [−0.613, +0.077] | **−0.0168 [−0.0260, −0.0079]** | −41% [−123, −17] |
| real mono (marked) → real mono round trip | −0.458 [−0.819, −0.107] | −0.0320 [−0.0427, −0.0214] | −57% |
| real mono (marked) → nearest | −0.196 [−0.553, +0.140] | −0.0152 [−0.0219, −0.0088] | −27% |
| two-view nearest → two-view round trip | −0.497 [−0.997, +0.021] | −0.0453 [−0.0581, −0.0317] | −19% [−25, −14] |
| The 1,000 (round 15): oracle → oracle@recon (confounded, §2.1) | −0.272 [−0.517, −0.030] | not read | |

Levels: mono nearest 2.653 / +0.0410; mono round trip 2.391 / +0.0242; two-view nearest 4.621 / +0.2337; two-view round trip 4.124 / +0.1883; blank 1.68. Per-clip SD of the mono likelihood difference is 0.104.

**Also stored:**
- **Where the loss sits (V1 and tok-probes B4, two-view).**
  - Removing the quantiser recovers only 0.131 of the 0.497 BLEU and 0.0023 of the 0.0453 nats; codebook size 256 to 4,096 reads the same.
  - So about 75% (BLEU) to 95% (likelihood) of the loss is in the encoder and decoder (smoothing; the round trip keeps about 0.84 of finger speed), not in the codebook.
- **Composition against the decoded real path (unpaired, own lengths and stills).**
  - Composition's margin over still is 0.396 [t 0.370, 0.423] (A5 top10, predicted timing, 8 draws; `reports/parent_controls_v1_report.json`), against real monocular's 0.395.
  - Mono round trip ≈ 0.363, derived as 0.0242 + (real mono over still 0.395 − real mono over blank 0.056).
  - So on v1's likelihood the generated composition already reads at or above real monocular signing decoded by d2.
  - A better tokenizer could at most recover the round-trip loss of what the words were trained from: about 0.017 nats and up to about 0.26 BLEU on monocular-like motion. That is the size of one phase-3 lever (+0.01 nats, +0.15 BLEU bars), and it would cost a tokenizer *and* a prior retrain (the 32–53 pod-hour route plus a prior).

**Does stored data answer it?** At true length on v1, yes for real monocular. Not for:
- predicted timing;
- an un-round-tripped oracle on D20, where the stored oracle is round-tripped;
- the no-quantiser split on monocular;
- the parent and the mirror;
- whether re-encoding generated output is idempotent.

### 2.3 Eval-only instrument read (designed, not run)

**Question.** At the deployable predicted timing, how much does d2's round trip cost real monocular signing and stitched real words on v1? Is that loss in the codebook or in the autoencoder? Is it v1-specific?

**Forms** (D20, 500 clips; nearest-valid fill everywhere, all-valid, d2 step 5000, no gains unless stated). Stored forms are reused by hash and must reproduce.

| # | Form | Length | New or stored |
|---|---|---|---|
| R1 | `nearest_monocular` | true | stored (path read 2b8683a8), control |
| R2 | `round_trip_monocular` | true | stored (0ce7d0d7), control |
| R3 | `nearest_monocular@predicted`: real mono resampled to the clip's predicted frame count (a10's `predicted.frames`, duration model −0.083, 0.3691, n 18,289) | predicted | new |
| R4 | `rt_nearest_monocular@predicted`: R3 through d2 | predicted | new |
| R5 | `noquant_nearest_monocular@predicted` (`tok_v1` `no_quant_nearest` on R3) | predicted | new |
| O1 | `oracle_nearest@predicted`: parent-controls' oracle words and picks (`pick_index`, draws 1–4), real clips nearest-filled, **no round trip**, same cut, stitch and plan | predicted | new |
| O2 | `oracle_rt_nearest@predicted`: O1's clips through d2 after nearest fill, then the same cut and stitch | predicted | new |
| O3 | `oracle_noquant@predicted` | predicted | new |
| O4 | stored `oracle` (A5 recipe: neutral-fill input, round trip) | predicted | stored, control per draw |
| O5, O6 | O1 and O2 at true length (total fit to the reference length) | true | new |
| C1 | official composition (a10 `core_crossfade@predicted`, rebuilt from the cache `d316d544`) | predicted | rebuilt; must reproduce stored a10 hypotheses |
| C2 | `composition@recon`: C1 re-encoded and decoded by d2 (idempotence control) | predicted | new |
| C3 | official at true length (a4, sha 25bff851) | true | stored, reference only |
| B | blank, blank@predicted, still | both | stored |

**Instruments:** v1 first, and it decides. The parent and the mirror are report-only, with the anchors and controls from `w3_read.py`: real two-view, blank and nearest mono must reproduce their stored reads, or that instrument is void.

**Data:**
- `d20.json` (d311703b);
- `round10-mixed-v1` (ccfd10b8) for word pools (train records of asllvd-text-v1, rit-text-r6, wlasl-text-r6 only);
- a10 report (85388696) for predicted frames;
- parent-controls draws 1–4 (composed index and oracle states);
- path-read forms (pins above);
- tok-probes v0 and v1 forms (e1bfd0ac, 4577be5a);
- d2 checkpoint (021ee00a);
- v1 (2e3ded3f), parent and mirror checkpoints as in `scripts/w3_read.py`.
- Never C20, the reserve, How2Sign test or c00. ASL Citizen and STEM Wiki are refused by name.

**Code** (built on its own branch; needs line-by-line review and an independent reviewer before any pod, per the project rules):
- `scripts/tok_rt_read.py`: subcommands `stored-check | inputs | preflight | build | read | control | start | merge | verdict | check | upload | upload-log | first-forms | recover`. It reuses `path_read.py`'s read, `tok_v1.cap_form`, `parent_controls`' oracle builder (nearest, round-trip and no-quantiser fills; predicted and true length) and `w3_read.py`'s three-instrument loop and controls.
- Job file `runpod/fleet/tok_rt_read.sh`, modelled on `w3_read.sh`: v1 first, budget guard, write-once outputs under `round20/tok-rt-read/`, and `TOK_DECLARED` set to the SHA-256 of the committed rule file `reports/tok_rt_rule.md`.

**Commands** (after code review, the rule committed and the clock-stamped declaration):

```
# local (Mac, nice, 1 BLAS thread): read-only, every pin and stored figure
python scripts/tok_rt_read.py stored-check
# pod: the smoke alone (5 c02 train clips, and the first 5 D20 sentences' stored words, through every build, form and instrument)
cd ~/.sign-translator-ops && GPU_STRICT=1 GPU="NVIDIA L40S" DISK=100 BAD_DCS="US-NC-1 US-MO-1" DCS="SECURE: COMMUNITY:" \
  bash run_job_pod.sh tok-rt-smoke "SMOKE=1 bash runpod/fleet/tok_rt_read.sh"
# pod: the smoke, then D20 under the declared rule
cd ~/.sign-translator-ops && GPU_STRICT=1 GPU="NVIDIA L40S" DISK=100 BAD_DCS="US-NC-1 US-MO-1" DCS="SECURE: COMMUNITY:" \
  bash run_job_pod.sh tok-rt-read "TOK_DECLARED=<sha256 of reports/tok_rt_rule.md> bash runpod/fleet/tok_rt_read.sh"
```

**Cost.**
- About 34 built forms (3 real mono, 4 draws × 6 oracle, 2 composition, plus controls), each built once at about 55–60 s on GPU (path-read pace). About 100 reads at about 35 s across the three instruments. Word-clip fetch and caching takes about 20 min.
- Total about 2–2.5 h on one L40S, about **$2–3** at $0.86–1.11/h. With `BUDGET_SECONDS` 3 h, a 1 h read timeout and the per-step timeouts after it, the true worst case is about 4.5–5 h, about $5.00–5.55 (≤ $5/h, a single pod); `reports/tok_rt_rule.md` has the build's measured estimate.

**Power.** The per-clip SD of the mono likelihood difference is 0.104 nats, so the 95% half-width on 500 clips is about 0.009 nats. A true loss of 0.015 nats has its upper bound below 0 about 90% of the time.

**Draft decision rule** (v1 decides; primary is likelihood margin over blank@predicted; BLEU is the second gate; paired over clips, with oracle forms paired within draw and averaged over draws 1–4; the two-way bootstrap and the t interval over draws must both agree):

Definitions:
- ΔR = R4 − R3 (real monocular round-trip loss at predicted timing).
- ΔO = O2 − O1 (stitched real words' round-trip loss at predicted timing).
- q = (O3 − O2) / (O1 − O2), the share of ΔO the quantiser holds.

Outcomes:
- **Tokenizer upgrade becomes a phase-3 candidate** only if all of these hold:
  1. ΔO ≤ −0.020 nats and ΔR ≤ −0.015 nats, each with its 95% upper bound < 0. 0.015 nats is W5's non-inferiority margin; 0.020 is about 30% of the official form's margin over blank@predicted, by the W5 draft's arithmetic.
  2. ΔO in BLEU ≤ −0.30, with upper bound < 0. A new tokenizer recovers only part of the loss: no-quantiser recovered 26% of the BLEU and 5% of the likelihood on two-view. So ≥ 0.30 is needed for a plausible ≥ +0.15 at the system level.
  3. The parent shows ΔO < 0 at point (direction agreement); the mirror is reported.
  4. C2 − C1 (re-encoding generated output) is above half of ΔR, i.e. it loses at most half as much. Otherwise the loss is generic re-encoding, not content.

  The part to upgrade is named by q: q ≥ 0.5 means the codebook or quantiser; q ≤ 0.25 means the autoencoder (latent rate or decoder). Candidate status only allows the evidence-rule local test: a 200-clip overfit beating d2 on round-trip fidelity and on this read's forms, before any pod.
- **Closed for phase 3:** ΔO's and ΔR's 95% lower bounds ≥ −0.010 nats and ΔO's BLEU lower bound ≥ −0.15.
- **Otherwise unresolved:** no tokenizer work in phase 3; reported, and revisited only after the rater slot.
- **Report-only throughout:** true-length forms (O5, O6, R1, R2), O4 against O2 (neutral against nearest input fill), C3, all parent and mirror rows, wrist speed and loop share. No outcome is a system score, an M1 read or a selection input.

**Expected outcome from stored data:** ΔR near −0.017 nats suggests the candidate condition on ΔR may pass narrowly. Two things argue against the candidate overall: composition already reads at or above decoded real monocular, and the loss sits in the autoencoder. My prior is "unresolved" or "closed". That is the reason not to prioritise this read over levers 1–2 of `reports/phase3_research.md`.

## 3. Reproduction

- `coverage.py`:
  - asserts r10 = 2,378 entries, the rebuilt D20 equals `d20.json`, and the rebuilt token shares equal a10's stored coverage;
  - pins each input by SHA-256: round10 ccfd10b8, round14b 710a3941, gloss manifest f8c40aea, Sign Bank utterances e703e6d1, ASL-LEX signdata 080ecc3d, ASL Citizen map db98b591, WLASL manifest-v1 596027b9, 3D-LEX manifest v2 c7617289;
  - val broad = pool 3,096 − C20 1,000 − reserve 562 = 1,534, with 0 further clips dropped for shared texts.
- `stored_rt.py`: from path-read forms (sha 2b8683a8, 0ce7d0d7, c0af37f3, 853dc56c, 737da8ef) and tok-probes-v0 `v0_nearest_fill` (e1bfd0ac). Every BLEU reproduces the report (2.653, 2.391, 2.849, 4.124, 4.621, 1.68).
- Inputs were fetched read-only to the scratchpad (`phase3b/data/`). Credentials were sourced from `.env.r2.local` and never printed.
