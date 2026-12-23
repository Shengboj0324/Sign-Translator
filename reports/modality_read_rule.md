# Modality read: rule for candidate_v2 (DRAFT)

**DRAFT, not yet declared.** Written 2026-12-23 10:54 UTC, before any read of this rule's sentences by any instrument. It needs an independent review before it is declared; the job refuses a declared read unless `MR_DECLARED` is this file's SHA-256 and the file no longer reads as a draft (`modality_read.check_declared`).

Eval only: nothing trains. The only generation is the word cache of the entries the stacked read's caches lack, made with the official recipe at the stacked read's own draws and seeds. Code: `scripts/modality_read.py`, `runpod/fleet/modality_read.sh`, tests `tests/test_modality_read.py`.

**The question.** On sentences no instrument has read, does candidate_v1's form plus the modality mapping keep instrument v1's likelihood margin over blank at predicted timing non-inferior, and keep every guard, while signing modals the candidate drops? If it does, modality joins the candidate as **candidate_v2**.

## 1. Arms

Both arms are composed by the stacked read's engine (`stacked_read.compose_one`, `rc_translate.compose`'s path) at predicted timing on the official base (`--core-margin 0.1`, no squeeze cap), each from the same draw's cache.

| Arm | Form |
|---|---|
| **A** | candidate_v1 (`configs/rc0/candidate_v1.json`, canonical SHA-256 `6a1dcc80…`, checked at every step): the official form, the finger filter E (5 Hz, 4th order) on the composed state, and gate v1's vocabulary options: contractions and digits on gate v1's G1 targets, its 17 admitted entries, no spelling (`round20/vocab-gate/gate.json`, `cbbde609…`) |
| **A+M** | A with `expanded_selection(..., modality=True)` and the fix targets of `vocab_gate_v2.union_gates`: gate v1's 404 targets plus MUST (gate v2, `round20/vocab-gate-v2/gate.json`, `d607ff8d…`), 405 in all |

- **Off in both arms, as in the stacked read:** the NMM layer (no instrument reads its brows and head as such) and the meaning guard (it labels; it changes no state).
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

**Per draw, per arm and sentence:**
- v1's hypothesis;
- the own and deranged reference log-likelihood per token (derangement seed 0);
- the blank's own log-likelihood at the arm's length;
- recogniser v2 own-word recall;
- the six span readings.

This is the stacked read's `read_forms`.

**Units:** the 32 draws. Every bound is the two-way percentile bootstrap: draws and sentences resampled independently, **10,000** resamples, seed 0 (`w5_variant_verdict.twoway_mean`, W5's).

**Primary (P1).** Likelihood margin over blank, A+M minus A, paired per draw and sentence: (own − blank)(A+M) − (own − blank)(A). Non-inferiority: the one-sided 97.5% lower bound must be above **−0.015 nats** (W5's margin, as the other levers).

**Guards (all required):**
- **Sentence-specific margin:** (own − deranged), paired, lower bound above **−0.015 nats**.
- **Spotting:** recogniser v2 own-word recall, paired, 95% lower bound above **−0.02**.
- **BLEU:** per draw, A+M's corpus BLEU minus A's, two-way bootstrap, lower bound above **−0.50**. Weak on these short captions.
- **Wrist floor (W5's rule):** if all six of A's span readings lie inside the pinned span, all six of A+M's must too; otherwise none of A+M's may lie further outside than A's.

**Adoption.**
- **If P1 and every guard pass,** modality joins the candidate: **candidate_v2 = candidate_v1 + modality** (union fix targets).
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
- a control miss: another plan, entry list, set or order; a cache not this draw's official one, or not the plan's; an arm missing; words other than the entry list's; the arms not differing by modality alone; the arms at different lengths; a likelihood missing;
- a smoke's read among the draws;
- A's predicted lengths or its blank's likelihoods differing between draws (another environment).

## 5. Power and size

**The planning model (W5's, as the stacked read's).** Per draw and sentence, D = truth + sᵢ + d_u + e:
- sᵢ ~ N(0, ρσ²) and e ~ N(0, (1 − ρ)σ²), with σ = SE₁·√359 (SE₁ = 0.0068 central, 0.0077 conservative: D20's one-draw SE scaled to 359 sentences, the stacked read's figures);
- d_u ~ N(0, (r·SE₁)²).

The stacked read's own variance figures are not stored (its read is running; its outcome files are not opened), so this is W5's model with the stacked read's SE₁. Proxies: A5 (ρ 0.27, r 2.39) and the shuffle (ρ 0.41, r 1.46).

**One change, conservative: the draw effect does not shrink with more sentences.** The arms differ by three or four modal signs (FUTURE, MUST, MAYBE), and a draw fixes each one's sample for every sentence. So the draw effect stays at its 359-sentence size whatever the set's size. That is why the read takes all 32 draws (bootstrap over draws) and 600 sentences, and not more sentences with fewer draws.

**Simulated** (`modality_read.py power`: 2,000 simulated reads per cell, 1,000 resamples each; Monte Carlo SE about 0.0035 on a level, 0.005–0.011 on a power), 600 sentences × 32 draws. Each cell gives A5 / shuffle.

| SE₁, draw SD | Level (bound above the truth, 0) | P1 passes, truth 0 | P1 passes, truth +0.008 | P2, truth +0.008 |
|---|---|---|---|---|
| central, as planned | 0.025 / 0.027 | 0.96 / 0.97 | 1.00 / 1.00 | 0.50 / 0.53 |
| conservative, as planned | 0.025 / 0.027 | 0.90 / 0.93 | 1.00 / 1.00 | 0.41 / 0.43 |
| central, draw SD doubled | 0.027 / 0.026 | 0.67 / 0.86 | 0.95 / 1.00 | 0.25 / 0.38 |
| conservative, draw SD doubled | 0.027 / 0.026 | 0.56 / 0.77 | 0.89 / 0.99 | 0.21 / 0.30 |

- **The two-way bootstrap holds its level** at 32 draws in every cell (0.025–0.027).
- **If modality truly changes nothing,** P1 passes 90–97% of the time when the draw effect is as planned. If draw effects are twice the planned size, it passes 56–86% of the time. A P1 failure is therefore weak evidence of harm.
- **Why not fewer draws.** At 16 draws and the same 600 sentences, the planning model gives P1 about 0.85 (central, as planned). Halving the draws saves about $35 and costs most of the doubled-draw cases.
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

- **Budget:** 48 h per pod, checked before every draw.

## 7. Compute (estimate; nothing has run)

| Item | Estimate |
|---|---|
| Extra cache per draw | 262 entries × 16 samples = 4,192 samples at W5's 2,892 per L40S-hour: 1.45 h |
| Read per draw | 2 arms × 600 sentences, v1 and v2: about 0.45 h (the stacked read's 4 × 359 in about 0.5 h, scaled) |
| Loads and uploads per draw | about 0.15 h |
| 32 draws | about 66 L40S-hours |
| Smokes (two pods) | about 2 h |
| **Total** | **about 68 L40S-hours, about $74** at $1.09/h |
| Worst case (1.5×) | about $111 |
| Wall time | about 33 h on two pods; about 66 h on one while the stacked read's four pods run |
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
  - the set's text-only counts (section 2);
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
