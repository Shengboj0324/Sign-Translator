# Lexical-miss read: rule

**DRAFT: not yet declared.** Written 2026-12-27 (UTC) for independent review. Nothing has been launched, and no instrument has read any of this rule's sentences. Declaring it means:
- replace this paragraph with a `**Declared YYYY-MM-DD HH:MM UTC**` line (read `date -u` first);
- commit;
- give the job the file's SHA-256 as `LM_DECLARED`.

The job refuses a declared read unless the file passes `lexical_miss_read.check_declared` (no "draft" in its first 4,000 bytes; the SHA-256 the job is given).

Eval only: nothing trains. The only generation is the word cache of the 219 entries the stacked read's and the timed read's stored caches do not hold. It uses the official recipe at the same draws and seeds.

Code:
- `signtranslator/generation/lexical_miss.py`: the lever, `map_misses`, the irregular table, its guards, and `concept_map_v2.json` (tag v2.1; v1 kept for provenance);
- `scripts/lexical_miss_read.py`: the read;
- `runpod/fleet/lexical_miss_read.sh`: the job;
- tests: `tests/test_lexical_miss.py`, `tests/test_lexical_miss_read.py`.

The engine is `scripts/meaning_pack_read.py`'s, pinned by RC0 candidate v4 and not edited. `lexical_miss_read.bound()` rebinds its module names (prefix, rule, set, forms, selection, base, preconditions, strata, verdict) for the length of each command and restores them afterwards. A test checks the restoration and that the meaning pack read's files keep their pinned bytes.

**Why this read.** RC0 candidate v4 leaves 46.9% of the reference content words of fresh OpenASL captions unsigned (`reports/vocab_miss_inventory.md`, natural set of the meaning pack read, text only). One in five of those words is a word the vocabulary already signs under another English form:
- an irregular inflection ("said": SAY);
- a concept held under another gloss ("conference": MEETING).

Lever L signs them with the existing clips (`reports/lexical_miss_lever.md`). A content word that is signed is recovered by v1 in 13.6% of draws; one that is dropped, in 0.6% (`reports/evaluator_diagnostics.md`).

**The question.** On fresh captions no instrument has read (fresh captions, not fresh videos: section 4), is RC0 v4 with L non-inferior to RC0 v4 on instrument v1's likelihood margin over each form's own blank, keeping every guard? If everything passes, L may join RC0.

## 1. The lever

`lexical_miss.map_misses` runs after RC0 v4's selection. It replaces only rows that are unmatched, single-token and carry no `via`, so no sign RC0 v4 plans changes (a property test over random texts, and mutation tests, check this). Each mapping is one of:
- **an irregular lemma:** a fixed table of 189 forms;
- **a concept-map entry** of **concept map v2.1: 934 words** (`concept_map_v2.json`, tag v2.1; v1, 992 words, kept for provenance). Each is listed as an English translation of the target sign by ASL-LEX 2.0 or the ASL Signbank, and curated under a fixed rubric.

**v2.1's curation** (`concept_map_curation_v2.json`, every change recorded in `changes`) applies four stages after v1's decisions:
1. **18 removals named by the independent review.** Wrong in the news sense: plead, recall, network, criticize, stimulus, intelligence, explosion, earphones. Borderline: video, injure, injury, task, winner, hop, burn, seat, submit, brief.
2. **11 mappings into a modal or negation gloss:** unable, necessary, need, probably, perhaps, someday, clueless, ignorance, ignorant, nil, zilch.
3. **28 removals by an in-context re-review.** The 300 most frequent remaining mappings were re-reviewed in the OpenASL caption pool outside this read's 2,400 sentences: 16,760 captions, up to 4 examples each, two independent reviewers, the same rubric, text only, no reader output. Among them: recognize, consider, film, moment, remain, private, significant, target, heat, package, neighborhood, academic, technical, selection, production, giant.

4. **v2.1, the coordinator's re-review:** real (REALLY: the adjective "real name", "real world" is not the adverb). investigation (RESEARCH) is kept and flagged on the signer sheet.

That is **58 removals in all, 934 words remain.**

**Never mapped** (exact rules; `lexical_miss.py`, each tested):
1. **Names.** A token is left unmapped if any of these holds:
   - it is written with a capital letter, is not "I", and does not start a sentence (a sentence starts at the first token or after `. ! ? : ;` or a quotation mark). This rule is off for a text where most words of two letters or more are written all in capitals;
   - it lies in any entity `planning.proper_nouns.detect` finds on `meaning_trace.tokens_of(text)`: a speaker label, a capitalised run, a gazetteer word or phrase in any position and any case, or a name after a title;
   - it is written with a capital letter and its lower-case form is a word of `proper_nouns`' lexicon. That lexicon (`name_lexicon()`) holds the gazetteer, first names, surnames, brands and the proper-noun homographs such as rob, sue, joy, bill, will, mark. This is the lexicon check that keeps sentence-initial names unsigned ("Rob said": ROB is not STEAL).
2. **Fixed expressions and the passive.** "done" directly after a form of "be" (`BE_FORMS`: am, is, are, was, were, be, been, being, and contractions such as it's, that's, we're) is never mapped: "was done" is the passive, not FINISH. No token of a phrase in `PHRASES` (140 phrases) is mapped. The list includes:
   - from the review: make sure, let me know, let's, let us, plead guilty, pleaded guilty, recall election;
   - from the in-context review and ours: on the other hand, real estate, as a whole, well done, take place, thanks to, take advantage, significant other, time zone, rush hour, and others.
3. **Modal words.** A modal word, an inflection of one ("needs"), and every token of a lexical modal span (`lexical_modal_spans` with the trace's clauses: gonna, going to + verb, be able to). The modality mapping owns these.
4. **Ambiguous forms:** left, bit, lay, ground, bound, wound, rose, bore, lives, leaves, shot, drunk, people, spat.
5. **Stop words.**
6. **No modal or negation sign is added.** No target whose gloss holds a modal or negation word (`MODAL_NEGATION`: can, cannot, could, will, would, shall, should, must, may, might, maybe, perhaps, future, need, ought, gotta, gonna, not, no, never, none, nothing, nobody, neither, nor, or any n't). The table builder also refuses such an entry from v2 on.

**Known limitation: split phrases.** A phrase is matched only as a contiguous run of tokens. "let X know" with any X other than me, us, them, him, her or you ("let the team know") is not caught, so its "let" may still map to ALLOW. The same holds for any phrase split by an inserted word ("make very sure", "was already done").

If the meaning trace cannot tokenise a text, or its tokens do not line up with `normalise`, nothing is mapped in that text.

**Targets:**
- **R+P+L:** any official entry, as the official inflection fallback (decided by the coordinator, 2026-12-27);
- **R+P+Lf:** only gate v1 ∪ v2's 405 fix targets; report only.

Gate-admitted entries, which passed the gate, are allowed in both.

**Every mapping is a research hypothesis a fluent signer must confirm.** `reports/concept_map_signer_check.md` holds the 50 most frequent mappings in the OpenASL pool outside this read's set, and every remaining flagged mapping. A **no** from the signer check removes a mapping before declaration (a new curation version), never after a read.

## 2. The base and each form's frames

**The base is RC0 candidate v4 at T*** (`base_timing`):
- the timing floor and cap read's verdict (`2a86ab56…`);
- the meaning pack read's verdict (`47a4347e…`).

Both are read with their pinned bytes (`rc_translate`'s pins), each of its kind, under its declared rule (`fcf1b18b…`, `2d75c630…`), not void and adopted. `configs/rc0/candidate_v4.json` must hold its pinned canonical SHA-256 (`26539f4c…`). Otherwise the read refuses: it has no base. Unlike the meaning pack read, the base does not depend on time order: both verdicts stood before this rule was written.

**Frames.** Each form is timed by `meaning_pack_read.form_frames` at T* (V_t on its lexical units and body weight against the official selection's, then T*'s cap 1.75 and floor 0.365). Each form's blank is the blank at its own length.

**The timing check** (`check_timing`) is the meaning pack read's, with one condition dropped: "the official words are kept in order in the base". The base here is R+P, whose modality mapping replaces official words inside a modal span ("going to": FUTURE). The meaning pack read's base, R, kept the official words; its R+P never had this check. In the dry run, 4 of 2,400 sentences fall under the dropped condition, and none breaks any other condition.

## 3. Forms

| Form | Words | Role |
|---|---|---|
| **R+P** | RC0 v4: `meaning_pack.pack_selection` on gate v1 ∪ v2's fix targets with the modality mapping | the base |
| **R+P+L** | R+P, then L with any official entry | **the decision arm** |
| R+P+Lf | R+P, then L limited to the fix targets | report only |

- Composed by the stacked read's engine at each form's frames, with finger filter E (5 Hz, 4th order) and core margin 0.1 s.
- No NMM layer and no meaning guard on the motion.
- R+P+Lf is read only where its state is no earlier form's, and copied (`copied_from`) elsewhere. In the dry run it is read on 182 of 2,400 sentences.

## 4. Sentences: one natural stratum of 2,400 fresh OpenASL captions (fresh captions, not fresh videos)

**Source:** OpenASL v1.0 captions, as the timed, T* and meaning pack reads. Licence CC BY-NC-ND 4.0, so the set stays in the private store.

**Excluded:**
- every video and text the meaning pack read excluded;
- the texts of its four strata (natural `abbb5511…`, changed `600f175b…`, names `11fa2a4f…`, clock `56db9a10…`);
- every OpenASL clip of every read's stored set (`read_clips`);
- empty and repeated texts, and texts outside 3–40 tokens.

**Drawn** by SHA-256(`lexical-miss-read|` + clip id), **at most 3 per video**, the first **2,400** (coordinator's decision, 2026-12-27: section 6). At most 2 per video yields only 1,715 sentences; 3 is the smallest cap that supplies 2,400. The set holds 870 videos: 736 with 3 sentences, 58 with 2, 76 with 1. A video is one cluster of the bootstrap.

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
| **natural** (`openasl-unread-pool-4`) | **2,400** | 870 | `91267fa2d743ecf56fc61734c7f94efe21484bd489230163ec0471d1244ec3f3` |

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

**Fresh captions, not fresh videos.** **841 of the set's 870 videos** also hold captions of earlier read sets. Per set:
- modality 400;
- timed 518 + 259;
- T* 513 + 191 + 84;
- meaning pack 508 + 518 + 111 + 21.

No caption is shared, but the signers, topics and recording conditions of a video recur across reads. **Near-duplicates:** 7 captions of the set are one token away (one token substituted, inserted or deleted, texts of 4 tokens or more) from a caption of a read set: timed 2 + 1, T* 1 + 1, meaning pack 2. The independent review counted 4 under its own definition. They are kept and reported: the draw was fixed before they were counted, and the instrument reads each sentence fresh.

**The changed subset** is the natural sentences whose R+P+L words are not R+P's: **978 of 2,400 (40.8%)**, from 621 videos, text only.

**Limits, stated before any read:**
- captions are translations of ASL, out of How2Sign's domain;
- pretrained text parts may have seen such captions (paired across forms);
- text only: no real signing is read;
- up to 3 sentences share a video (clustered in the bootstrap);
- 841 of the 870 videos were seen by earlier reads (other captions).

## 5. Reads and the decision

**Per draw, form and sentence read** (`timed_vocab_read.read_subsets`, through the meaning pack read's engine):
- v1's hypothesis;
- own and deranged reference log-likelihood per token (the derangement within the set);
- the blank's log-likelihood at the form's length;
- recogniser v2 own-word and next-sentence recall;
- the six span readings.

**Bounds:** two-way percentile bootstrap over the 32 draws and the videos of the sentences a condition reads, **10,000** resamples, seed 0. BLEU by `twoway_bleu` on the same resamples.

**Primary (P1), the natural set (2,400).** Likelihood margin over blank, R+P+L minus R+P, paired per draw and sentence. Non-inferiority: the one-sided 97.5% lower bound must be above **−0.015 nats**.

**Guards (all required):**
- **Changed subset, margin** (the 978 sentences L changes): lower bound above **−0.03 nats**.
- **Changed subset, sentence-specific margin** (own − deranged, R+P+L minus R+P, same sentences): lower bound above **−0.03 nats**.
- **Sentence-specific margin** (natural): lower bound above **−0.015 nats**.
- **Spotting** (natural): own-word recall minus next-sentence recall, 95% lower bound above **−0.02**.
- **BLEU** (natural): per-draw corpus BLEU difference, lower bound above **−0.50**.
- **Wrist floor** (W5's rule, natural): if all six of R+P's readings lie inside the pinned real-signer span, all six of R+P+L's must too; otherwise none may lie further outside.

**Preconditions, met before reading (not guards).** All three are text only. `inputs` and the plan refuse to start if one fails, and the verdict re-checks them on the stored entry list (refused if one fails).

| Precondition | Rule | Dry run |
|---|---|---|
| **Coverage** | R+P+L signs a larger share of reference content tokens than R+P on the natural set and on the changed subset, and unsigns none on any sentence | natural 53.32% → **61.24%** (R+P+Lf 57.06%), 17,955 tokens; changed subset 47.81% → 63.43%; 0 sentences unsigning |
| **Meaning** | meaning guard v2: R+P+L's critical-item completeness not lower than R+P's, and no sentence losing a critical item R+P carries or adding a conflict, on both | natural 77.63% → 77.66%; changed subset passes; 0 regressed |
| **Length** | the natural set's share over 2× the official frames at most R+P's + 1 point | 0.08% and 0.08% |

- Unlike the meaning pack read, no rise in completeness is required: L maps no modal, negation, number or name.
- **Text-only figures** (dry run, T*): mean signs per sentence 6.56 → 7.15 (R+P+Lf 6.84); mean frames 133.0 → 148.8. Natural density 1.1827 → 1.1750 entries per second, so W5's slope predicts **−0.010** shoulder widths per second (raw pooled). T* times added signs at the official scale, so density does not rise.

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
- not 2,400 natural sentences;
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

**Size: 2,400** (the coordinator's decision, 2026-12-27, made before declaration: accuracy over about $20). The earlier choice was 2,000, the smallest size reaching 0.9 at the planning spread.

**The model:** the meaning pack read's planning model (sentence effects with 20% shared within a video; draw SD 0.0157; decided as the verdict decides; 10,000-resample bounds approximated by 1,000), run on **this set's own structure** (`lexical_miss_read.simulate_structure`). Its inputs are in `reports/lexical_miss_dry_run.json` under `structure`:
- the 2,400 sentences' 870 video clusters, up to 3 per video (736 videos hold 3);
- the 978 changed sentences (concept map v2.1).

The changed subset is those same sentences with the same effects. An unchanged sentence's difference is exactly 0.

**Spreads:**
- **planning:** V's (the timed read's word changes, sentence SD 0.195), since L changes words as V did;
- **stresses:** twice M (0.245, the meaning pack read's headline stress) and 1.5 × V (0.293).

`reports/lexical_miss_power.json`, **1,000 simulated reads × 1,000 resamples per cell**:

| Spread | P1 | changed-subset margin guard | changed-subset sentence-specific guard | **joint** | joint at truth −0.01 | joint at truth −0.03 |
|---|---:|---:|---:|---:|---:|---:|
| V (0.195) | 0.999 | 0.985 | 0.956 | **0.946** | 0.775 | 0.030 |
| **2 × M (0.245)** | 0.988 | 0.921 | 0.855 | **0.819** | 0.599 | 0.028 |
| 1.5 × V (0.293) | 0.941 | 0.825 | 0.725 | **0.672** | 0.454 | 0.027 |

- **At the meaning pack read's stress, 2,400 passes a harmless L with probability 0.819**, against that read's 0.806.
- The changed subset shrank from 1,101 (v1) to 978 sentences with concept map v2.1, so these figures are slightly below the v1 figures.
- **Level.** At truth −0.03 on every changed sentence (the changed guard's margin), the joint pass is 0.027–0.030. The changed bound misses the truth in 2.7–3.0% of reads, against the nominal 2.5%. That is **within simulation error**: the binomial SE at 1,000 reads is about 0.5 points.
- **The size curve** under the meaning pack read's planned clustering (at most 2 per video, 67 videos per 100 sentences, changed share 46.95%) is kept in `reports/lexical_miss_power_sizes.json`. Joint at V / 2 × M: 1,600: 0.867 / 0.652; 2,000: 0.940 / 0.767; 2,400: 0.963 / 0.831. The set's own structure reads higher at 2,400, because P1 and the changed guard share the same sentences' effects.
- **Not simulated:**
  - the natural sentence-specific, spotting and BLEU guards (they passed the timed read's comparison of the same kind of word change);
  - the wrist floor (text only, density falls: W5 predicts −0.010).

## 7. Draws and caches: two stored parts reused, one built

- **Draws:** 201–232, the stacked read's 32.
- **Each draw's cache has three pinned parts** (the meaning pack read's layout):
  1. the stacked read's stored cache (794 entries; 32 of 32 complete in the dry run);
  2. the timed read's stored extra cache (353 entries; 32 of 32 at their pinned SHA-256);
  3. **this read's extra cache** of the **219** entries both lack (no letter), under `caches/draw<K>/` or a declared retry folder.
- **The recipe:** W14b step 30000, gains on, guidance 1.5, part temperatures 1.1/1.1/1.1/1.0, 16 samples, v3d's choice (the pinned recipe's own scorer). Seeds are `rerank_seeds(draw_seed(e, K), 16)`.
- **No instrument (v1, recogniser v2, OpenFS) selects, reranks or filters any clip.**
- The reuse rests on the sampling path being unchanged since 13ea125 (`timed_vocab_read.SAMPLING_SHA`, checked by the plan).
- **The meaning pack read's own extra caches are not reused.** Its prefix is closed to this read; independence costs about 1 L40S-hour per draw at most.

## 8. Compute (estimate; nothing has run)

| Item | Estimate |
|---|---|
| Extra cache per draw | 219 entries × 16 = 3,504 samples at 2,892 per L40S-hour: 1.21 h |
| Reads per draw | 3,560 sentence-form reads (R+P 2,400, R+P+L 978, R+P+Lf 182) at the stacked read's measured 1.8–2.6 s: 1.78–2.57 h |
| Per draw | 2.99–3.78 h |
| 32 draws | 96–121 L40S-hours |
| Smokes (five pods) | about 3 h |
| **Total** | **about 99–124 L40S-hours, about $108–135** at $1.09/h |
| Worst case (1.5×) | about $203 |
| Wall time | about 21–27 h on five L40S at **$5.45/h**: 7 draws on pods 0–1, 6 on pods 2–4 (about 18–23 h); within the 30 h budget per pod and the **$6/h total cap**. The budget is enforced during a draw too: each cache shard's and each draw run's timeout is capped at the budget's remaining seconds (`within` in the job); a step stopped by it goes to `partial/` and a rerun resumes |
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
- the same timeouts, capped by the 30 h budget per pod during each cache shard and draw run;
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
- **Borderline mappings** (let: ALLOW, sure: REALLY, hand: HANDS, done: FINISH, investigation: RESEARCH, and others flagged in `reports/concept_map_signer_check.md`, now outside their fixed expressions) await a signer.
- **3 sentences per video** (not 2) raises within-video correlation. The bootstrap clusters by video.
- **The engine is rebound, not copied.** A later edit to the meaning pack read would change this read's code digest; its files are pinned by RC0 candidate v4, and a test checks their bytes.
- **Licences.** `concept_map_v2.json` (v2.1, like v1) derives from ASL-LEX 2.0 (CC BY-NC 4.0) and the ASL Signbank ECV (aslsignbank.com terms). See `reports/release_licence_audit.md` section 2a.
- **The deployed form needs its own configuration change:** `rc_translate` does not implement L.
