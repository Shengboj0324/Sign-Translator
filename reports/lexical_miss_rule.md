# Lexical-miss read: rule

**DRAFT: not yet declared.** Written 2026-12-27 (UTC) for independent review. Nothing has been launched, and no instrument has read any of this rule's sentences. Declaring it means:
- replace this paragraph with a `**Declared YYYY-MM-DD HH:MM UTC**` line (read `date -u` first);
- commit;
- give the job the file's SHA-256 as `LM_DECLARED`.

The job refuses a declared read unless the file passes `lexical_miss_read.check_declared` (no "draft" in its first 4,000 bytes; the SHA-256 the job is given).

Eval only: nothing trains. The only generation is the word cache of the 201 entries the stacked read's and the timed read's stored caches do not hold. It uses the official recipe at the same draws and seeds.

Code:
- `signtranslator/generation/lexical_miss.py`: the lever, `map_misses`, the irregular table, `concept_map_v1.json`;
- `scripts/lexical_miss_read.py`: the read;
- `runpod/fleet/lexical_miss_read.sh`: the job;
- tests: `tests/test_lexical_miss.py`, `tests/test_lexical_miss_read.py`.

The engine is `scripts/meaning_pack_read.py`'s, pinned by RC0 candidate v4 and not edited. `lexical_miss_read.bound()` rebinds its module names (prefix, rule, set, forms, selection, base, preconditions, strata, verdict) for the length of each command and restores them afterwards. A test checks the restoration and that the meaning pack read's files keep their pinned bytes.

**Why this read.** RC0 candidate v4 leaves 46.9% of the reference content words of fresh OpenASL captions unsigned (`reports/vocab_miss_inventory.md`, natural set of the meaning pack read, text only). One in five of those words is a word the vocabulary already signs under another English form:
- an irregular inflection ("said": SAY);
- a concept held under another gloss ("conference": MEETING).

Lever L signs them with the existing clips (`reports/lexical_miss_lever.md`). A content word that is signed is recovered by v1 in 13.6% of draws; one that is dropped, in 0.6% (`reports/evaluator_diagnostics.md`).

**The question.** On fresh sentences no instrument has read, is RC0 v4 with L non-inferior to RC0 v4 on instrument v1's likelihood margin over each form's own blank, keeping every guard? If everything passes, L may join RC0.

## 1. The lever (unchanged from `reports/lexical_miss_lever.md` section 2)

`lexical_miss.map_misses` runs after RC0 v4's selection. It replaces only rows that are unmatched, single-token and carry no `via`, so no sign RC0 v4 plans changes. Each mapping is one of:
- **an irregular lemma:** a fixed table of 189 forms, with `AMBIGUOUS` forms never mapped;
- **a concept-map entry:** 992 words, each listed as an English translation of the target sign by ASL-LEX 2.0 or the ASL Signbank, curated under a fixed rubric from the lexical evidence only.

**Never mapped:**
- names (a capital not at a sentence start);
- modal words, their inflections and lexical modal spans (the modality mapping owns them);
- stop words.

**Targets:**
- **R+P+L:** any official entry, as the official inflection fallback (decided by the coordinator, 2026-12-27);
- **R+P+Lf:** only gate v1 ∪ v2's 405 fix targets; report only.

Gate-admitted entries are allowed in both.

**Every mapping is a research hypothesis a fluent signer must confirm.** The 50 most frequent are in `reports/concept_map_signer_check.md`. A **no** from the signer check removes a mapping before declaration (a new curation version), never after a read.

## 2. The base and each form's frames

**The base is RC0 candidate v4 at T*** (`base_timing`):
- the timing floor and cap read's verdict (`2a86ab56…`);
- the meaning pack read's verdict (`47a4347e…`).

Both are read with their pinned bytes (`rc_translate`'s pins), each of its kind, under its declared rule (`fcf1b18b…`, `2d75c630…`), not void and adopted. `configs/rc0/candidate_v4.json` must hold its pinned canonical SHA-256 (`26539f4c…`). Otherwise the read refuses: it has no base. Unlike the meaning pack read, the base does not depend on time order: both verdicts stood before this rule was written.

**Frames.** Each form is timed by `meaning_pack_read.form_frames` at T* (V_t on its lexical units and body weight against the official selection's, then T*'s cap 1.75 and floor 0.365). Each form's blank is the blank at its own length.

**The timing check** (`check_timing`) is the meaning pack read's, with one condition dropped: "the official words are kept in order in the base". The base here is R+P, whose modality mapping replaces official words inside a modal span ("going to": FUTURE). The meaning pack read's base, R, kept the official words; its R+P never had this check. In the dry run, 4 of 2,000 sentences fall under the dropped condition, and none breaks any other condition.

## 3. Forms

| Form | Words | Role |
|---|---|---|
| **R+P** | RC0 v4: `meaning_pack.pack_selection` on gate v1 ∪ v2's fix targets with the modality mapping | the base |
| **R+P+L** | R+P, then L with any official entry | **the decision arm** |
| R+P+Lf | R+P, then L limited to the fix targets | report only |

- Composed by the stacked read's engine at each form's frames, with finger filter E (5 Hz, 4th order) and core margin 0.1 s.
- No NMM layer and no meaning guard on the motion.
- R+P+Lf is read only where its state is no earlier form's, and copied (`copied_from`) elsewhere. In the dry run it is read on 204 of 2,000 sentences.

## 4. Sentences: one natural stratum of 2,000 fresh OpenASL captions

**Source:** OpenASL v1.0 captions, as the timed, T* and meaning pack reads. Licence CC BY-NC-ND 4.0, so the set stays in the private store.

**Excluded:**
- every video and text the meaning pack read excluded;
- the texts of its four strata (natural `abbb5511…`, changed `600f175b…`, names `11fa2a4f…`, clock `56db9a10…`);
- every OpenASL clip of every read's stored set (`read_clips`);
- empty and repeated texts, and texts outside 3–40 tokens.

**Drawn** by SHA-256(`lexical-miss-read|` + clip id), **at most 3 per video**, the first **2,000**. At most 2 per video yields only 1,715 sentences. A video is one cluster of the bootstrap.

**Counts** (dry run on R2, 2026-12-27; text only, no instrument):

| Step | Rows |
|---|---:|
| OpenASL rows | 98,420 |
| In a YouTube-ASL or project video | 71,289 |
| Empty / repeated | 3 / 2,093 |
| An excluded text | 5,183. A text may sit in several sources: r10 285, r14b 323, r19 406, STEM 1, D20 2, C20 2, modality 600, timed 800 + 370, T* 800 + 300 + 100, meaning pack 800 + 831 + 150 + 22 |
| Outside 3–40 tokens | 692 |
| A clip of a read's set (after text exclusion) | 0 |
| **Pool** | **19,160** |

| Stratum | Sentences | Videos | SHA-256 |
|---|---:|---:|---|
| **natural** (`openasl-unread-pool-4`) | **2,000** | 779 | `e091dd491893ac703d32852eadd1d42807de19252dfe9fdde21c706e91f248ff` |

**Disjointness, proved on R2** (dry run, `disjoint` in `reports/lexical_miss_dry_run.json`, counts only): the natural set shares **0 normalised texts and 0 clips** with each of the following:
- D20 (499 texts);
- C20 (997);
- the rater draw (260);
- the stacked read's set (359);
- the modality read's set (600 texts and clips);
- the timed read's two sets (800, 370);
- the T* read's three sets (800, 300, 100);
- the meaning pack read's four strata (800, 831, 150, 22).

`disjoint_all_zero` is true. The meaning pack read's stored draws, caches, plan and entry lists are never opened (`allowed`; tested).

**The changed subset** is the natural sentences whose R+P+L words are not R+P's: **939 of 2,000 (47.0%)**, text only.

**Limits, stated before any read:**
- captions are translations of ASL, out of How2Sign's domain;
- pretrained text parts may have seen such captions (paired across forms);
- text only: no real signing is read;
- up to 3 sentences share a video (clustered in the bootstrap).

## 5. Reads and the decision

**Per draw, form and sentence read** (`timed_vocab_read.read_subsets`, through the meaning pack read's engine):
- v1's hypothesis;
- own and deranged reference log-likelihood per token (the derangement within the set);
- the blank's log-likelihood at the form's length;
- recogniser v2 own-word and next-sentence recall;
- the six span readings.

**Bounds:** two-way percentile bootstrap over the 32 draws and the videos of the sentences a condition reads, **10,000** resamples, seed 0. BLEU by `twoway_bleu` on the same resamples.

**Primary (P1), the natural set (2,000).** Likelihood margin over blank, R+P+L minus R+P, paired per draw and sentence. Non-inferiority: the one-sided 97.5% lower bound must be above **−0.015 nats**.

**Guards (all required):**
- **Changed subset, margin** (the 939 sentences L changes): lower bound above **−0.03 nats**.
- **Changed subset, sentence-specific margin** (own − deranged, R+P+L minus R+P, same sentences): lower bound above **−0.03 nats**.
- **Sentence-specific margin** (natural): lower bound above **−0.015 nats**.
- **Spotting** (natural): own-word recall minus next-sentence recall, 95% lower bound above **−0.02**.
- **BLEU** (natural): per-draw corpus BLEU difference, lower bound above **−0.50**.
- **Wrist floor** (W5's rule, natural): if all six of R+P's readings lie inside the pinned real-signer span, all six of R+P+L's must too; otherwise none may lie further outside.

**Preconditions, met before reading (not guards).** All three are text only. `inputs` and the plan refuse to start if one fails, and the verdict re-checks them on the stored entry list (refused if one fails).

| Precondition | Rule | Dry run |
|---|---|---|
| **Coverage** | R+P+L signs a larger share of reference content tokens than R+P on the natural set and on the changed subset, and unsigns none on any sentence | natural 52.72% → **62.26%** (R+P+Lf 57.30%), 15,055 tokens; changed subset 47.82% → 64.47%; 0 sentences unsigning |
| **Meaning** | meaning guard v2: R+P+L's critical-item completeness not lower than R+P's, and no sentence losing a critical item R+P carries or adding a conflict, on both | natural 77.76% → 77.80%; changed subset passes; 0 regressed |
| **Length** | the natural set's share over 2× the official frames at most R+P's + 1 point | 0.10% and 0.10% |

- Unlike the meaning pack read, no rise in completeness is required: L maps no modal, negation, number or name.
- **Text-only figures** (dry run, T*): mean signs per sentence 6.57 → 7.29 (R+P+Lf 6.91); mean frames 134.0 → 153.3. Natural density 1.1749 → 1.1645 entries per second, so W5's slope predicts **−0.013** shoulder widths per second (raw pooled). T* times added signs at the official scale, so density does not rise.

**Adoption.**
- **If P1 and every guard pass:** L may join RC0 candidate v4. A configuration that switches it on (RC0 candidate v5) must cite this verdict and needs its own review.
- **Otherwise:** the base stays RC0 candidate v4.

**Report only, deciding nothing:**
- superiority, on the duration-matched margin only;
- the raw own and raw blank differences of every comparison;
- the changed subset with every guard;
- sentences changed by irregular rows only and by concept rows only (margin and sentence-specific);
- R+P+Lf against R+P (natural, every guard; and on its own changes), and R+P+L against R+P+Lf where they differ;
- **content-word recall** of v1's outputs (evaluator diagnostics' units and two-way bootstrap), natural and changed subset:
  - per form and plan status (signed exact, signed by the inflection fallback, signed through a mapping, dropped);
  - L's mapped tokens under R+P+L against the same tokens under R+P, scored on the reference word, and again with synonym credit (the mapped sign's English gloss also counts: "meeting" for "conference");
- each form's margin over blank, frames, density, frames-over-official quantiles and share over 2×.

**Refused (no verdict written):**
- a control naming another rule than the declared SHA-256;
- draws read by more than one code digest, or by other code than the verdict's;
- a bootstrap other than 10,000;
- a draw not final;
- not 2,000 natural sentences;
- a stored plan other than the one this code makes then;
- a precondition failing on the plan or on the stored entry list.

**Void (a verdict is written, nothing is adopted, not retried):** as the meaning pack read.
- A control miss:
  - another plan, entry list, set, order, base timing or rule constant (including the concept map's SHA-256 and the irregular table's);
  - a cache part not the draw's;
  - a form missing;
  - words, groups, frames or official frames other than the entry list's;
  - a timing record breaking `check_timing`;
  - rendered cores or core windows other than the plan's;
  - a copy where the state differs or the reads differ;
  - a likelihood missing.
- A smoke's read among the draws.
- Another entries or extra list than the stored ones.
- Any form's words, groups, frames or blank likelihoods differing between draws.

## 6. Power and size

**The planning model:** the meaning pack read's (`meaning_pack_read.simulate`, decided as the verdict decides; 20% of the sentence effect shared within a video; draw SD 0.0157). The natural set has n sentences, of which **46.95%** change (the dry run's share), and the changed subset is those sentences.
- **Planning spread:** V's (the timed read's word changes, sentence SD 0.195). L changes words, as V did.
- **Stresses:** 1.5 × V (0.293), and twice M (0.245), the meaning pack read's headline stress.

`reports/lexical_miss_power.json`: **1,000 simulated reads × 1,000 resamples per cell.** Joint pass (P1 and both changed-subset guards) at truth 0, with truth −0.01 on every changed sentence in brackets:

| natural n | V (0.195) | 2 × M (0.245) | 1.5 × V (0.293) |
|---:|---:|---:|---:|
| 1,600 | 0.867 (0.530) | 0.652 (0.293) | 0.433 (0.178) |
| **2,000** | **0.940 (0.632)** | **0.767 (0.372)** | 0.560 (0.230) |
| 2,400 | 0.963 (0.721) | 0.831 (0.490) | 0.645 (0.296) |

- **Size: 2,000.** It is the smallest simulated size whose joint pass reaches 0.9 at the planning spread (0.940; P1 alone 0.994). 1,600 falls short (0.867).
- At the meaning pack read's stress (2 × M), 2,000 gives 0.767 against that read's 0.806. 2,400 would give 0.831 for about $20 more. **This is the owner's option, decided before declaration.**
- The changed-subset bound's miss rate at truth −0.03 is 0.023–0.029 against the nominal 0.025 (level holds).
- **P1 is the binding guard.** L changes half the natural set, so P1 is not diluted as in the meaning pack read; at 800 sentences it would pass a harmless L only about 0.74 of the time.
- **Not simulated:**
  - the natural sentence-specific, spotting and BLEU guards (they passed the timed read's comparison of the same kind of word change);
  - the wrist floor (text only, density falls: W5 predicts −0.013).

## 7. Draws and caches: two stored parts reused, one built

- **Draws:** 201–232, the stacked read's 32.
- **Each draw's cache has three pinned parts** (the meaning pack read's layout):
  1. the stacked read's stored cache (794 entries; 32 of 32 complete in the dry run);
  2. the timed read's stored extra cache (353 entries; 32 of 32 at their pinned SHA-256);
  3. **this read's extra cache** of the **201** entries both lack (no letter), under `caches/draw<K>/` or a declared retry folder.
- **The recipe:** W14b step 30000, gains on, guidance 1.5, part temperatures 1.1/1.1/1.1/1.0, 16 samples, v3d's choice (the pinned recipe's own scorer). Seeds are `rerank_seeds(draw_seed(e, K), 16)`.
- **No instrument (v1, recogniser v2, OpenFS) selects, reranks or filters any clip.**
- The reuse rests on the sampling path being unchanged since 13ea125 (`timed_vocab_read.SAMPLING_SHA`, checked by the plan).
- **The meaning pack read's own extra caches are not reused.** Its prefix is closed to this read; independence costs about 1 L40S-hour per draw at most.

## 8. Compute (estimate; nothing has run)

| Item | Estimate |
|---|---|
| Extra cache per draw | 201 entries × 16 = 3,216 samples at 2,892 per L40S-hour: 1.11 h |
| Reads per draw | 3,143 sentence-form reads (R+P 2,000, R+P+L 939, R+P+Lf 204) at the stacked read's measured 1.8–2.6 s: 1.57–2.27 h |
| Per draw | 2.68–3.38 h |
| 32 draws | 86–108 L40S-hours |
| Smokes (five pods) | about 3 h |
| **Total** | **about 89–111 L40S-hours, about $97–121** at $1.09/h |
| Worst case (1.5×) | about $182 |
| Wall time | about 19–24 h on five L40S at **$5.45/h**: 7 draws on pods 0–1; within the 30 h budget per pod and the **$6/h total cap** |
| Verdict | CPU, under 3 h |

**Launch** only after the declaration, and only when no other project pod is running (the total stays ≤ $6/h). Commands from `~/.sign-translator-ops`, with the bundle frozen at the declaring commit `<c>` and the same bundle on every command:

```
bash make_bundle_at.sh <c> code-lm-<c>.tgz
BUNDLE=code-lm-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh lm-smoke "LM_PHASE=draws LM_POD=0 SMOKE=1 bash runpod/fleet/lexical_miss_read.sh"
for p in 0 1 2 3 4; do   # five L40S, $5.45/h, no other project pod running
  BUNDLE=code-lm-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh lm-p$p "LM_PHASE=draws LM_POD=$p LM_DECLARED=<sha256> bash runpod/fleet/lexical_miss_read.sh" &
done; wait
BUNDLE=code-lm-<c>.tgz CPU=8 DISK=50 bash run_job_pod.sh lm-verdict "LM_PHASE=verdict LM_DECLARED=<sha256> bash runpod/fleet/lexical_miss_read.sh"
```

**Running it** follows the meaning pack read's conventions, unchanged:
- smoke first, per pod:
  - a10's stored D20 composition reproduced by the engine;
  - every form on up to 6 How2Sign c02 train sentences (the first 5 L changes, then the first where R+P+Lf differs from both), on draw 201's stored caches plus a 4-sample extra cache, at T*'s frames;
- preflight:
  - the declared SHA;
  - nothing outside the kept folders;
  - no void;
  - every stored control by this code;
  - a cause after any earlier declared run;
- start markers;
- write-once set, entry list and plan;
- resumable cache shards and retry folders;
- uploads with control.json last, void markers that stop every pod, and `verdict.json` last of all;
- no outcome figure to stdout or a log;
- the same timeouts and 30 h budget per pod;
- pod liveness by `run_job_pod.sh`'s checks.

**Keys:** under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/lexical-miss-read/`.

## 9. Known when written, and open points

**Known:**
- the evaluator diagnostics' figures and the miss inventory (text only);
- the natural set and its text-only figures (section 4–5);
- the simulated power;
- the two base verdicts.

**Not known:** any instrument's read of any sentence of the natural set, in any form.

**Doubts:**
- **Every mapping is a hypothesis.** The automatic readers are scored against English words, so a mapped sign read as its own gloss ("meeting") earns no BLEU or reference-recall credit. The synonym-credit recall is reported for that reason.
- **The vocabulary's clip may be another variant** than the lexical source's sign.
- **Borderline mappings** (let: ALLOW, sure: REALLY, hand: HANDS, done: FINISH, and others flagged in `reports/concept_map_signer_check.md`) await a signer.
- **3 sentences per video** (not 2) raises within-video correlation. The bootstrap clusters by video.
- **The engine is rebound, not copied.** A later edit to the meaning pack read would change this read's code digest; its files are pinned by RC0 candidate v4, and a test checks their bytes.
- **Licences.** `concept_map_v1.json` derives from ASL-LEX 2.0 (CC BY-NC 4.0) and the ASL Signbank ECV (aslsignbank.com terms). See `reports/release_licence_audit.md` section 2a.
- **The deployed form needs its own configuration change:** `rc_translate` does not implement L.
