# Modality read: rule for candidate_v2 (DRAFT)

**DRAFT, not yet declared.** Written 2026-12-23 10:54 UTC; review fixes (independent review: go with fixes) applied 2026-12-23 12:03 UTC, before any read of this rule's sentences by any instrument. It needs an independent review before it is declared; the job refuses a declared read unless `MR_DECLARED` is this file's SHA-256 and the file no longer reads as a draft (`modality_read.check_declared`).

Eval only: nothing trains. The only generation is the word cache of the entries the stacked read's caches lack, made with the official recipe at the stacked read's own draws and seeds. Code: `scripts/modality_read.py`, `runpod/fleet/modality_read.sh`, tests `tests/test_modality_read.py`.

**The question.** On sentences no instrument has read, does candidate_v1's form plus the modality mapping keep instrument v1's likelihood margin over blank at predicted timing non-inferior, and keep every guard, while signing modals the candidate drops? If it does, modality joins the candidate as **candidate_v2**.

## 1. Arms

Every form is composed by the stacked read's engine (`stacked_read.compose_one`, `rc_translate.compose`'s path) at predicted timing on the official base (`--core-margin 0.1`, no squeeze cap), from the same draw's cache. The decision compares **A+M with A**; O and A+R are read on the same sentences and draws for section 4's cumulative check and sham control.

| Form | What it is |
|---|---|
| **O** | the official form (`configs/rc0/official.json`): the official selection, no finger filter; the stacked read's B. Its words are a subset of A's (V keeps every official word in order), so it needs no new cache entry |
| **A** | candidate_v1 (`configs/rc0/candidate_v1.json`, canonical SHA-256 `6a1dcc80…`, checked at every step): the official form, the finger filter E (5 Hz, 4th order) on the composed state, and gate v1's vocabulary options: contractions and digits on gate v1's G1 targets, its 17 admitted entries, no spelling (`round20/vocab-gate/gate.json`, `cbbde609…`) |
| **A+M** | A with `expanded_selection(..., modality=True)` and the fix targets of `vocab_gate_v2.union_gates`: gate v1's 404 targets plus MUST (gate v2, `round20/vocab-gate-v2/gate.json`, `d607ff8d…`), 405 in all |
| **A+R** (sham) | A+M with each sign it adds over A (the multiset difference: FUTURE, MUST, MAYBE, SHOULD) replaced, at its own position, by a random non-modal sign: drawn uniformly, seeded by SHA-256(`modality-read|sham|` + sentence id + position), from the 20 entries whose frequency among the set's A+M words is nearest the modal sign's (log scale; `sham_substitutions`). Every sham sign is a word the set already signs, so it is in the same caches; the entry list stores each substitution and the control checks it |

- **Off in every form, as in the stacked read:** the NMM layer (no instrument reads its brows and head as such) and the meaning guard (it labels; it changes no state). **The deployed candidate_v2 has the NMM layer on**, as candidate_v1 does. So the read speaks for the manual channels only. A mapped "won't" (FUTURE NOT) gets the negation headshake in deployment and none here.
- **What candidate_v2 would deploy for the new modal signs.** The read draws them from the stacked read's draws 201–232 (MAYBE from this read's extra cache). candidate_v2 would sign them from candidate_v1's own stored caches:
  - FUTURE and MAYBE from `round20/phase-a/cache-w14b-r10/` (`d316d544…`);
  - MUST from `round20/phase-b/cache-w14b-gains-val1000-n16/` (`fecec2d0…`).

  The dry run checks this on R2 (`deployment_caches`): FUTURE is in the phase-a cache, MAYBE in both (the first cache gives it, and `rc_translate.cache_words` refuses two different chosen samples), MUST in the phase-b cache. So no cache would be built for them.

  Both caches use the stored seeds (`rerank_seeds(entry_seed(e), 16)`, no draw number), so the deployed draw is not among the 32 read. The read estimates the effect averaged over draws, not the deployed draw's own.
- **The union's only new target is MUST**, so A+M can also differ from A through a contraction ("mustn't" now signs MUST NOT). That difference lies inside a modal span too, and the set rule (section 2) admits only sentences whose arms differ inside modal spans alone.

## 2. Sentences: fresh, never read by any instrument, where the arms differ

**Excluded by the brief, and how each is kept out:**

| Set | Excluded by |
|---|---|
| D20 and the rater draw | text equality: `d20.json` (`d311703b…`) and the rater export's index (`1fec2287…`); and r10 (below) |
| C20 | text equality: `c20.json` (`24ac16f2…`); and r10 |
| The reserve, the 1,000, the 300 | they are How2Sign val records of r10: every r10 text is excluded. No reserve file is opened: the store refuses any key naming a reserve |
| The stacked read's 359 FLORES dev sentences | text equality: its set (`ffc1449c…`) |
| FLORES dev (all 999) and FLORES devtest | text equality: both metadata files (`6974542d…`, devtest `c8f9ba9d…`); devtest is opened for its texts only, never read by an instrument, and its videos and extracts are refused |
| How2Sign train | r10 holds it; it trained v1 |

**The candidates, and the choice:**

- **2M-Flores beyond the stacked set.** FLORES has only dev and devtest. Dev's other 638 sentences were read by instrument v2's G4 gate, and devtest is held back. Nothing is left.
- **How2Sign train captions.** v1 trained on them: biased. Not used.
- **ASL STEM Wiki.** Instrument v2 trained on it. Not used.
- **OpenASL v1.0 captions (chosen).** `acquisition/2026-10-30-v1/openasl-v1/openasl-v1.0.tsv`, SHA-256 `e7e1559b…`, 98,420 English captions of ASL news and vlog videos, already in R2 (no download). OpenASL was skipped for training (docs/NEXT_PHASE_PLAN.md), so no model of this project trained on it, and no instrument read it. Its captions are everyday English, closer to How2Sign's register than FLORES's encyclopaedic prose, and dense in modals.

**Eligibility** (`modality_read.eligible`, mechanical, in this order):

1. **Videos.** Drop every OpenASL video in YouTube-ASL's id list (`youtube_asl_video_ids.txt`, `ca562273…`; 1,137 of OpenASL's videos overlap it) or in any project manifest (the `video_id`s of r10, r14b and r19). YouTube-ASL's captions trained the generator and instrument v2.
2. Drop empty texts, and repeats of a normalised text (the first in the TSV's order stays).
3. **Texts.** Drop every normalised text held by r10 (`ccfd10b8…`), r14b (`710a3941…`), r19 (`99508be6…`), the ASL STEM Wiki manifest (`f2571d8d…`), the G4 manifest (`cd78068d…`), FLORES dev and devtest, D20, C20, the rater draw and the stacked set. A manifest's every `"text"` value counts, at any depth, so the exclusion errs wide. Each source must yield at least one text, or the build refuses.
4. **Length.** Keep 3–40 tokens (`compositional.normalise`).
5. **The arms differ.** Keep a sentence only if the two arms' word plans differ, and only at tokens inside a modal span: the meaning trace's modality items, plus the mapping's lexical spans (gonna, going to + verb, be able to). A difference elsewhere is counted (`differ_outside_modal`) and the sentence is left out.

**The set** (`sentence-set`): the eligible sentences ordered by SHA-256(`modality-read|` + OpenASL clip id), at most 2 per video, the first **600**. Its SHA-256 is `e1d6c3a85f8e8410d7644d7ff10b3eadd86dada05b936e22ce959565c96e3bf0`, stored write-once at `round20/modality-read/inputs/fresh-set.json`. Each pod rebuilds it from the pinned inputs and refuses any byte difference.

**Counts** (the dry run on R2, 2026-12-23; text only, no instrument):

| Step | Rows |
|---|---:|
| OpenASL rows | 98,420 |
| In a YouTube-ASL or project video | 71,289 |
| Empty | 3 |
| Repeated text | 2,093 |
| An excluded text | 410 (r10 285, r14b 323, r19 406, STEM 1, D20 2, C20 2; a text may sit in several) |
| Outside 3–40 tokens | 692 |
| **Pool** | **23,933** |
| Arms differ, inside modal spans only | **2,783** (11.6%) |
| Arms differ outside a modal span | 0 |
| A modal item, arms identical | 2,897 |
| No modal item | 18,253 |

- **The other 88.4% of the pool is unchanged by construction** (`unchanged_share` 0.8837). There the arms compose the same words from the same cache, so they are the same state, and nothing there is read. The verdict records these counts.
- **The 600:** 403 videos; 762 entries over both arms; A+M's added signs are FUTURE 431, MUST 139, MAYBE 78, SHOULD 1.
- **Modals left unmapped (no rule, or no allowed label)** stay as in A: ability CAN has no recogniser label and no G1 record, and conditional "would" has no sign.

**How fresh it is, and the limits (stated before any read):**

- No instrument has read these texts, and no lever's evidence came from them.
- **Pretrained parts may have seen such text.** v1's T5 text side and the prior's text encoder are pretrained, and OpenASL's captions are public. The read is paired, so this enters both arms.
- **They are translations.** The captions are English translations of ASL, which may make their phrasing a little closer to ASL order than native English.
- **Text only.** No real or monocular form is read.
- **Licence.** OpenASL is CC BY-NC-ND 4.0: research use, no derivatives shared. The set and its texts stay in the private store. Publishing any sentence of the set needs a check first.
- **Modal sentences only.** The verdict speaks for sentences where modality changes the plan. The rest are identical by construction, not measured.

## 3. Draws and caches: the stacked read's draws, reused

- **Draws 201–232**, the stacked read's 32 draws. Each draw's cache is two pinned parts:
  - **The stacked read's stored cache of that draw** (`round20/stacked-read/caches/draw<K>/index.json`, every index pinned by SHA-256 in the plan; the stacked entry list, 794 entries, is `inputs/entries.json`, `1ddc043a…`).
  - **This read's cache of the 262 entries that cache lacks** (`round20_word_cache.py run --entries-file --draw K`: W14b step 30000, gains on, guidance 1.5, part temperatures 1.1/1.1/1.1/1.0, 16 samples, v3d's choice, seeds `rerank_seeds(draw_seed(e, K), 16)`), under `round20/modality-read/caches/draw<K>/`.
- **Same recipe, same seeds.** The seeds are per entry and draw, independent of any sentence, so the union is exactly the cache a single run of draw K would make. The run refuses unless every recipe key agrees, both parts are of draw K and best of 16, no entry is in both, and every needed entry is in one (`cache_misses`).
- **The new modal labels.** FUTURE, MUST, SHOULD and CANNOT are already in the stacked list (FLORES's official words). MAYBE is new and is cached here with the other 261.
- **What reuse costs.** The two reads share their word samples, so their results are correlated through the draws. Neither reads the other's sentences. This read never opens the stacked read's draws, consensus, logs or verdict: the store refuses every key under `round20/stacked-read/` except `inputs/` (the set and entry list) and `caches/draw201–232/` (index and states).
- **The plan waits** until all 32 stacked caches are stored. At the dry run 31 were stored; draw 232's was not yet.

## 4. Reads and the decision

**Per draw, per form and sentence:**
- v1's hypothesis;
- the own and deranged reference log-likelihood per token (derangement seed 0);
- the blank's own log-likelihood at the arm's length;
- recogniser v2 own-word recall;
- the six span readings.

This is the stacked read's `read_forms`.

**Estimand.** The effect of the modality option on OpenASL-style sentences whose word plan it changes. In the pool those are 2,783 of 23,933 sentences (0.116); everywhere else the forms are identical, so the pool-wide effect is 0.116 × the estimand (a −0.015 margin here bounds the pool-wide effect at about −0.0017).

**Units and bounds:** the 32 draws and the set's **403 videos**. Every bound is a two-way percentile bootstrap that resamples draws and videos independently (a sentence's weight is the number of times its video is drawn), **10,000** resamples, seed 0, one set of resamples for every condition (`modality_read.resamples`, `twoway`, `twoway_bleu`: W5's `twoway_mean` and `twoway_bleu` with videos in place of sentences). Videos, not sentences, because 197 of the 403 videos give two sentences, which may share a topic and speaker; with every sentence its own video the bootstrap is W5's exactly.

**Primary (P1).** Likelihood margin over blank, A+M minus A, paired per draw and sentence: (own − blank)(A+M) − (own − blank)(A). Non-inferiority: the one-sided 97.5% lower bound must be above **−0.015 nats** (W5's margin, as the other levers).

**Cumulative check (required).** A+M against the official form O on the same sentences and draws: (own − blank)(A+M) − (own − blank)(O), lower bound above **−0.03 nats**.
- **Why:** candidate_v1 enters only by the stacked read's non-inferiority at −0.015 against the official base, and modality by this read's at −0.015 against candidate_v1. Chained, the two bounds (each one-sided 97.5%) give candidate_v2 against the official form at no worse than −0.03 with at least 95% joint confidence, but across two sentence sets (FLORES and OpenASL).
- **So the read checks the sum directly** on its own set. The official form needs no new cache entry and adds one read per draw (about $7 for the 32 draws, section 7): cheaper than any separate read, and rigorous.
- **Report only beside it:** A against O on these sentences (what the stacked levers do here).

**Guards (all required):**
- **Sentence-specific margin:** (own − deranged), paired, lower bound above **−0.015 nats**.
- **Spotting:** recogniser v2 own-word recall, paired, 95% lower bound above **−0.02**.
- **BLEU:** per draw, A+M's corpus BLEU minus A's, two-way bootstrap, lower bound above **−0.50**. Weak on these short captions.
- **Wrist floor (W5's rule):** if all six of A's span readings lie inside the pinned span, all six of A+M's must too; otherwise none of A+M's may lie further outside than A's.

**Sham control (report only; `sensitivity`).** A+R against A, likelihood margin over blank, with P1's bound and margin.
- **If the sham also passes non-inferiority,** the read cannot show that v1 detects a wrong sign in the modal slot. An adoption then claims only **"no detectable harm on v1"**, and the verdict's outcome says so.
- **If the sham fails,** v1 does detect a wrong sign there on this set, and an adoption reads as non-inferior against a read that can see harm.
- **Also reported:** A+M against A+R (the right modal sign against a wrong one in the same slot), with its interval.
- The sham decides nothing.

**Adoption.**
- **If P1, the cumulative check and every guard pass,** modality joins the candidate: **candidate_v2 = candidate_v1 + modality** (union fix targets).
- **It is RC0's form only where candidate_v1 is.** candidate_v2's configuration must be switched on by both stored verdicts: the stacked read's, switching candidate_v1 on, and this one. If the stacked read does not switch candidate_v1 on, this verdict changes no running form, and modality on another base needs its own read.
- **Otherwise** candidate_v1 stays as it is.

**Report only, deciding nothing:**
- **Superiority (P2)**, fixed sequence after P1: the same lower bound above 0.
- **Each arm's margin over blank**, with its interval.
- **Modal recovery** (`modal_recovery`): the meaning trace's modality items by state for each arm, and the items each arm signs (realised, or uncertain because the mapping signed them). It gives the per-sentence difference with a 10,000-resample sentence bootstrap. It is text only, so the same in every draw. The readers barely measure meaning, which is why it is reported, not decided on.
- **The pool counts** of section 2, including the unchanged share.

**Refused (no verdict written):**
- a control naming another rule than the declared SHA-256;
- draws read by more than one code digest, or by other code than the verdict's;
- a bootstrap other than 10,000;
- a draw not final;
- a stored plan other than the one this code makes now.

**Void (a verdict is written; modality is not adopted; not retried):**
- a control miss: another plan, entry list, set or order; a cache not this draw's official one, or not the plan's; a form missing; words other than the entry list's; A and A+M not differing by modality alone; a sham that does not replace exactly A+M's added signs by the stored non-modal ones; the forms at different lengths; a likelihood missing;
- a smoke's read among the draws;
- A's predicted lengths or its blank's likelihoods differing between draws (another environment).

## 5. Power and size

**The planning model (W5's, as the stacked read's).** Per draw and sentence, D = truth + sᵢ + d_u + e:
- sᵢ ~ N(0, ρσ²) and e ~ N(0, (1 − ρ)σ²), with σ = SE₁·√359 (SE₁ = 0.0068 central, 0.0077 conservative: D20's one-draw SE scaled to 359 sentences, the stacked read's figures);
- d_u ~ N(0, (r·SE₁)²).

The stacked read's own variance figures are not stored (its read is running; its outcome files are not opened), so this is W5's model with the stacked read's SE₁. Proxies: A5 (ρ 0.27, r 2.39) and the shuffle (ρ 0.41, r 1.46).

**One change, conservative: the draw effect does not shrink with more sentences.** The arms differ by three or four modal signs (FUTURE, MUST, MAYBE), and a draw fixes each one's sample for every sentence. So the draw effect stays at its 359-sentence size whatever the set's size. That is why the read takes all 32 draws (bootstrap over draws) and 600 sentences, and not more sentences with fewer draws.

**Planning figures for the guards** (`PLANNING`):
- **Videos:** 20% of the sentence effect is shared by a video's sentences, laid out as the set's 403 videos (197 with two sentences).
- **Sentence-specific margin:** the same model, correlated 0.7 with the primary.
- **Recall:** per-sentence SD 0.136, from the 1,000's second − first spotting interval (half-width 0.0085).
- **BLEU:** per-draw SD 0.198, from the 1,000's second − first BLEU interval (half-width 0.30), scaled to 600 sentences.
- **Cumulative check:** the primary plus an independent difference of the same model (the stacked levers), truth 0.
- **Wrist floor:** not simulated. It compares means over 19,200 sentence reads; it is assumed to hold.

**Simulated** (`modality_read.py power`: 2,000 simulated reads per cell, 1,000 resamples each, decided as the verdict decides, with one set of draw and video resamples per read; Monte Carlo SE about 0.0035 on a level, 0.005–0.011 on a pass share). 600 sentences × 32 draws, truth 0 for the primary unless stated. Each cell gives A5 / shuffle.

| SE₁, draw SD | Level of P1's bound | P1 passes | Specific | Spotting | Cumulative | **All pass (joint)** | Joint, primary truth +0.008 | P2, truth +0.008 |
|---|---|---|---|---|---|---|---|---|
| central, as planned | 0.026 / 0.026 | 0.95 / 0.95 | 0.95 / 0.96 | 1.00 / 1.00 | 1.00 / 1.00 | **0.91 / 0.93** | 0.94 / 0.96 | 0.49 / 0.50 |
| conservative, as planned | 0.026 / 0.026 | 0.88 / 0.90 | 0.88 / 0.90 | 1.00 / 1.00 | 0.99 / 1.00 | **0.81 / 0.84** | 0.88 / 0.90 | 0.39 / 0.42 |
| central, draw SD doubled | 0.032 / 0.027 | 0.67 / 0.84 | 0.66 / 0.85 | 0.81 / 0.96 | 0.90 / 0.98 | **0.43 / 0.73** | 0.52 / 0.81 | 0.25 / 0.36 |
| conservative, draw SD doubled | 0.032 / 0.027 | 0.55 / 0.75 | 0.55 / 0.76 | 0.81 / 0.96 | 0.83 / 0.96 | **0.32 / 0.62** | 0.42 / 0.72 | 0.21 / 0.30 |

BLEU passed in every simulated read.

- **The two-way bootstrap holds its level** at 32 draws and 403 videos (0.026–0.027), except under A5 with the draw SD doubled: 0.032, about 1.6 Monte Carlo SEs above 0.025. That case is slightly anti-conservative.
- **The joint pass is what adoption needs.** If modality truly changes nothing, every condition passes in 81–93% of reads when the draw effect is as planned, and in 32–73% when it is twice the planned size.
- **The primary and the sentence-specific margin fail together** (they share v1's own likelihood), so the joint share is close to their pass share, not their product.
- **A failure is therefore weak evidence of harm.**
- **Spend risk:** about $87 (section 7) buys a verdict that misses a harmless modality option 7–19% of the time as planned, and up to 68% if draw effects are twice the planned size. A failure leaves candidate_v1 unchanged; the money is the only loss.
- **Why not fewer draws.** At 16 draws and the same 600 sentences, the planning model gives P1 about 0.85 (central, as planned). Halving the draws saves about $43 and costs most of the doubled-draw cases.
- **Why not more sentences.** Past 600, the per-draw modal-sign effect dominates. 1,000 sentences raise P1 at 0 by about 0.01–0.02 (analytic, central), and cost about 74 more extra-cache entries per draw.

## 6. Running it: write-once, first read stands (the stacked read's conventions)

- **Pods:** at most two L40S (`GPU_STRICT=1 GPU="NVIDIA L40S"`). Pod p reads draws 201+p, 203+p, …, 231+p (16 each). Total Runpod spend stays under $6/h:
  - while the stacked read's four pods run ($4.36/h), one pod ($5.45/h);
  - once at most three stacked pods run, two.
- **Smoke first, per pod.** Nothing decides on it.
  1. The stacked read's reproduction of a10's stored D20 composition: plan, motion row, and the blank's likelihood within 1e-3.
  2. Both arms on the first 5 How2Sign c02 train sentences whose arms differ by modality. This uses draw 201's stacked cache plus a 4-sample extra cache under `smoke/`, which is the declared two-cache path.
- **Preflight** (the stacked read's `check_rerun`, for two pods): the declared SHA; nothing outside `smoke/`, `partial/`, `logs/`, `void/`, `started/`, `inputs/`, `caches/`, `draws/`; no void; every stored control by this code in this environment record; a cause after any earlier declared run; a start marker without its log refuses unless named abandoned with "pod <id>"; every seen draw named in `RECOVER_DRAWS`.
- **Extra caches may run first** (`MR_CACHE_ONLY=1`). No instrument reads a fresh sentence there.
- **The plan** (`inputs/plan.json`, written once, byte-identical for every pod) names:
  - the candidate's SHA-256, the finger filter and both gates;
  - the union's target hash;
  - the stacked entry list;
  - every stacked cache's index SHA-256;
  - the set.

  The verdict refuses unless the stored plan equals the plan this code makes then.
- **Start marker:** `started/v1-<digest>-<UTC>p<pod>.json` before the first declared read.
- **Per draw:**
  - extra cache (if not stored), run, control, then upload to `draws/draw{K}/` (shard, then `control.json` last);
  - a control miss writes a void marker and promotes the failed draw;
  - any void marker stops every pod before its next draw;
  - a failure uploads to `partial/<run>/` only; a draw seen there is only ever recovered.
- **Verdict** (CPU): `verdict.json` last of all, with this file's SHA-256, its declaration time, the plan's SHA-256 and the pool counts.
- **No outcome figure** goes to stdout or a log.
- **Timeouts:**

  | Step | Timeout |
  |---|---|
  | Extra cache shard | 3 h |
  | Draw run | 2 h |
  | Control | 15 min |
  | Upload | 20 min |
  | Smoke check | 1 h |
  | Verdict | 3 h |
  | Other steps | 30 min |

- **Budget:** 66 h per pod (1.5× a pod's estimated 40 h, plus its smoke), checked before every draw.

## 7. Compute (estimate; nothing has run)

| Item | Estimate |
|---|---|
| Extra cache per draw | 262 entries × 16 samples = 4,192 samples at W5's 2,892 per L40S-hour: 1.45 h |
| Read per draw | 4 forms (O, A, A+M, A+R) × 600 sentences, v1 and v2: about 0.84 h (the stacked read's 4 × 359 in about 0.5 h, scaled) |
| Loads and uploads per draw | about 0.15 h |
| 32 draws | about 78 L40S-hours |
| Smokes (two pods) | about 2 h |
| **Total** | **about 80 L40S-hours, about $87** at $1.09/h |
| Of which: the official form and the sham | about 12.5 h, about $14 (no new cache entry: both use the same caches) |
| Worst case (1.5×) | about $131 |
| Wall time | each pod reads its 16 draws in about 40 h. With both pods together the read takes about 40 h. While the stacked read's four pods run only one pod fits under $6/h, so pods 0 and 1 then run one after the other: about 80 h end to end |
| Verdict | CPU, under 3 h (the BLEU bootstrap dominates) |

**Commands, after the declaration** (from `~/.sign-translator-ops`; the bundle frozen at the declaring commit):

```
GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh mr-smoke "MR_PHASE=draws MR_POD=0 SMOKE=1 bash runpod/fleet/modality_read.sh"
for p in 0 1; do
  GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh mr-p$p "MR_PHASE=draws MR_POD=$p MR_DECLARED=<sha256> bash runpod/fleet/modality_read.sh" &
done; wait
CPU=8 DISK=50 bash run_job_pod.sh mr-verdict "MR_PHASE=verdict MR_DECLARED=<sha256> bash runpod/fleet/modality_read.sh"
```

**Keys:** under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/modality-read/`.

## 8. Known when written, and open points

- **Known:**
  - the set's text-only counts (section 2), and that the official form and the sham add no cache entry (762 entries, 262 extra, unchanged);
  - the modal labels the mapping adds;
  - the simulated level and power (section 5);
  - gate v2's result (MUST passes G1).
- **Not known:**
  - any instrument's read of any set sentence;
  - the stacked read's draws, consensus or verdict.
- **Code digest.** `provenance.code_digest` covers every `scripts/*.py`. Merging this file into main changes the digest of any job bundled from main afterwards. The stacked read's consensus and verdict must run from its own frozen bundle, as its rule already requires.
- **Before declaring:**
  - an independent review of the code and this rule;
  - the stacked cache of draw 232 stored;
  - the stacked read's own pods off the $6/h budget before the second pod.
