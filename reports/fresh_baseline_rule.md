# Fresh baseline read: rule (report only)

**Status: DRAFT: not yet declared.** Nothing has launched. No instrument has read any sentence, state or clip of the fresh sets.
Declaring needs an independent review, its fixes, a commit with the declaration line, and that commit's SHA-256 of this file given to
the job as `FB_DECLARED`. The job refuses a declared read while this file reads as a draft in its first 4,000 bytes
(`fresh_baseline_read.check_declared`; tested).

**HELD (coordinator, 2026-12-29): this read will not run on its own.** Reading `dm70-fresh-v1-test` for a report-only baseline would
spend the set's first instrument read, and with it the set's freshness for the next adoption test (the wrist and transition fix being
designed). The code stays as shared machinery; this file stays a DRAFT and is not to be declared as a standalone read. The next
declared adoption read on `dm70-fresh-v1-test` embeds it, so the baseline comes out of that same read:
- **Arms:** that read's candidate (or candidates) beside `R+P+L` (v5), `R+P` (v4) and `official`, composed per draw by this engine
  (`FORMS` extended; the official form unfiltered and never a copy; `copy_source`), on the same sentences and draws.
- **The one-time reference:** `real` and `blank` (blank at the real length) read once by `run-reference`, under that read's declared
  rule, with its start marker and reference control, on a pod freed by the draws (never a sixth GPU pod).
- **The 64-sentence cross-check:** the reference pod re-reads the blank at the official frames on the first `ENV_CHECK` = 64
  sentences; each must equal every draw's official blank reading within 1e-3, or the read is void (`reference_void`).
- **What carries over unchanged:** the 224-px real reference with its caveat (§3), 16 draws (§6), the store guard, the text-aware
  maps, the bootstrap (§7) and this file's levels, differences and gap shares as that read's report-only section. The adoption
  decision itself (primary, guards, the project-wide wrist guard as a guard) is that read's own rule.

**What this read is.** A report-only baseline of RC0 as it ships (candidate v5), candidate v4 and the official configuration on the
declared fresh held-out set `dm70-fresh-v1-test`, beside real signing and a duration-matched blank, with the FLEURS unseen-signer
stratum report only. It uses the declared-read machinery of the lexical-miss and L-confirm reads.

**What it is not.**
- **It adopts nothing.** No lever, configuration, threshold or rule is adopted, rejected, tuned or changed by this read, whatever it
  shows. Its report carries `adopts: null` and no `adopted` field (tested). There is no primary, no guard and no pass or fail.
- It is not a confirmation of lever L. L's adoption rests on the L-confirm verdict (`70e997e4…`); this read only describes v5 − v4 on new
  material.
- It makes no unseen-signer claim on DailyMoth (a seen host, §10).

**Code:**
- `scripts/fresh_baseline_read.py`: rebinds the meaning pack read's engine (`scripts/meaning_pack_read.py`) as the L-confirm read does;
  `bound()` restores every name on exit (tested);
- `runpod/fleet/fresh_baseline.sh`: the job; its draw part is the L-confirm job line for line with this read's names (tested);
- tests: `tests/test_fresh_baseline_read.py` (every job step end to end on a local store, the report step included; 27 source
  mutants, each killed).

**Committed inputs, read-only, counts only:** `reports/fresh_baseline_dry_run.json` (the dry run on R2, no instrument) and
`reports/fresh_baseline_power.json` (§6).

## 1. Sets and strata

Both sets are the declared ones (`reports/dm70_fresh_set_rule.md`, declared 2026-12-29 12:38 UTC), read at their pins.

| Stratum | Set | Records | Clusters | Role |
|---|---|---:|---:|---|
| `natural` | `dm70-fresh-v1-test` `e637ff87e81946c31630fd0ca0d0fb926396be580b8613a27a999fc935e7e369` | 2,000 | 230 episodes | the headline |
| `complete_sentence` | the natural records flagged complete sentences | 228 | | report only |
| `l_changes` | the natural records whose v5 words are not v4's (text only) | 768 | | report only |
| `fleurs` | `fleurs-devtest-fresh-v1` `95f3e82b4c1653d6ef380275d30319175f07f2dbac140ab11c0752d20bf2a951` | 450 clips, 333 texts | 165 documents | report only; unseen signers |

- **The dev set (`dm70-fresh-v1-dev`) is never opened.** The store guard refuses its key, its states and its reports (tested).
- **FLEURS clusters are documents.** Its 3 interpreters (155, 117 and 178 clips) cannot be resampled as units; each interpreter's
  margins are reported beside the stratum (`fleurs_by_interpreter`), descriptively.
- A FLEURS text signed by several interpreters is one text: the derangement and the next-sentence partner never pair a clip with a
  clip of the same normalised text (`text_maps`). With no repeated text they are exactly the timed read's maps (tested). On the real
  sets (dry run, `maps`): no derangement pair needed a repair, one next-sentence partner did, and no pair shares a text.

## 2. Forms

All five are read on the same sentences and compared paired.

| Form | What it is |
|---|---|
| `R+P+L` (RC0 candidate v5, live) | the lexical-miss read's own selection of R+P+L (lever L frozen at 7558cbb), timed at T*, finger filter E |
| `R+P` (RC0 candidate v4) | the meaning pack's R+P at T*, finger filter E |
| `official` (RC0 official) | the official words (options `O`) at the official predicted frames, **no finger filter** (`configs/rc0/official.json` has none) |
| `real` | the clip's own state, as the fresh-set extraction stored it (§3), at 24 fps |
| `blank` | the blank at the real clip's length (duration-matched to real) |

- **The configuration that ships is checked before anything reads** (`base_timing`): candidate v4's two verdicts (T* and meaning pack)
  at their pins, adopted, not void; `configs/rc0/candidate_v5.json` at its canonical SHA-256 (`36b40096…`); the L-confirm verdict
  `70e997e42cda66151604de4ebf27a499003f69f3d2bec88ef96a1475227081a9` stored with its bytes, of its kind and declared rule, adopted and
  superior; the first lexical-miss verdict it cites (`ae79cc64…`) stored with its bytes. Every pin equals `rc_translate`'s (tested).
  Every command first checks that lever L's files are the frozen ones (`lexical_miss_confirm_read.check_frozen`).
- **Timing.** R+P and R+P+L: the meaning pack read's `timing_record` and the lexical-miss read's timing check, unchanged. The official
  form: exactly the official words, no letter, at exactly the official frames (`check_timing`, tested).
- **Composition.** The meaning pack read's engine at each form's frames; the finger filter on R+P and R+P+L only. The official form is
  never a copy of another form's state, since it is unfiltered (`copy_source`). R+P+L copies R+P's reads where its words and frames are
  R+P's (61.6% of DailyMoth sentences).
- **A form with no word is the blank at its frames.** On DailyMoth, R+P has no word on 54 sentences, R+P+L on 34 and the official
  form on 57. They are read and reported, not dropped.
- Text-only figures (dry run): signs per sentence 3.37 (R+P), 3.83 (R+P+L) and 3.27 (official). Mean frames 74.4, 87.2 and 69.8.
  Coverage of reference content tokens 44.6%, 54.8% and 43.9%. On FLEURS: 9.96, 11.05 and 9.78 signs.

## 3. The real-signing reference: the stored 224-px extraction, not a re-extraction from the full mirror

**Decision: real signing is the state the fresh-set extraction stored for each clip, pinned here, and nothing else.**
- DailyMoth: the 224 x 224 unblurred clips as stored, 24 fps. FLEURS: cut from the document video and re-encoded to 720p at 24 fps.
- The YouTube-ASL monocular recipe was used for both (`scripts/dm70_extract.py`).
- Pinned by `REFERENCE_STATES_SHA` = `026ce0d8f81cf7618ad17e0cfcdacb455b458b25e38ca3c430b7c02ebb7bd459`: the SHA-256 of the list
  `[id, state key, state SHA-256, frames]` in record order, from each clip's extraction report.
- The extraction's `DONE.json` is pinned at `b0204c81a95e506197d6bf924f97f81f6929605953cad99d1b190b5d2e2add86`.
- Each state is loaded through its own SHA-256, and its frames must equal its report's.

**Why not re-extract from the full-resolution episodes** (`acquisition/2026-12-29-v1/dailymoth-70h-full/`, `raw/raw_videos.tar.gz`):
1. **The declared set rule says evaluation reads use only the canonical prefix** (`reports/dm70_fresh_set_rule.md` §1). The mirror is
   not canonical for evaluation, and the set builder's guard refuses it. A full-resolution reference would depart from a declared
   rule. A report-only read could state such a departure, but it would gain nothing, by points 2 and 3.
2. **A re-cut would not be the same clip.** On the canonical TSVs (dry run, `srt_check`, test clips only, counts only), each clip's
   7-digit global index names its `srt_data.tsv` row: episode 2,000 of 2,000 and caption 2,000 of 2,000. But the row's SRT span equals
   the clip's duration within 50 ms for only **253** of the 2,000 (within 0.5 s: 1,750). The median gap is 0.147 s, the 90th
   percentile 208 s and the largest 957 s. So the publisher's clips are not plain cuts of the SRT spans: some are padded or trimmed,
   and about a tenth of the spans are wrong by minutes. A paired real-at-224 against real-at-full-resolution comparison would confound
   resolution with time window.
3. **The mirror is one archive.** `raw_videos.tar.gz` is 23.8 GB and holds every episode, the dev and train-only ones included. Reading
   one test episode means streaming all of it. It would need a new extraction and a new quality filter, so in effect a new set.
4. **The stored states are what the set was built on.** They were extracted before any read, with the pinned recipe. The quality
   filter (hand presence ≥ 0.5) ran on them, and no clip was refused. Hand presence: lowest 0.55, 10th percentile 0.88, median 0.98
   (DailyMoth); 0.55, 0.82 and 0.92 (FLEURS).

**The store guard refuses every key of the mirror, in every mode** (`allowed`; tested). It also refuses the extraction's landmarks,
plan, log and refusals, and any state or report of a clip outside the two sets.

**The caveat this leaves, stated before any read:**
- **The 224-px reference likely understates real signing for instrument v1.** v1 was pretrained on YouTube-ASL keypoints extracted at
  the videos' own resolution, and 224 px leaves the hands a few dozen pixels wide.
- So real − blank on DailyMoth is probably a lower bound in this respect, and **every gap share (§4) is probably overstated by it**.
  The report labels the real form "real signing (stored extraction)".
- The FLEURS reference was re-encoded at 720p. A DailyMoth-against-FLEURS difference in real signing therefore mixes signer, domain
  and resolution, and is not read as any one of them.
- **Real clips are longer than the official form:** real/official frames, median 1.83 (10th–90th percentile 1.22–2.85) on DailyMoth
  and 2.15 on FLEURS. Each form's margin is over its own duration-matched blank, so length alone does not move a margin. BLEU and
  spotting are not duration-matched.
- **A follow-up, not this read**, could re-extract a hashed subsample from the raw episodes with an alignment step (landmark
  cross-correlation against the 224-px clip) and read the difference. It would need its own declared rule.

## 4. Measures (instrument v1 `back-translator-kp2d-uwb-ft-v1`, recogniser v2, the span readings)

Per form, on each stratum:
- the **likelihood margin**: own reference log-likelihood per token minus the blank's at the form's own length (duration-matched);
- the **own** and **blank** likelihoods;
- the **sentence-specific margin**: own minus the deranged reference's;
- **word spotting**: recogniser v2's own-word recall minus its next-sentence recall;
- **BLEU**: corpus BLEU of v1's hypotheses, per draw, then averaged;
- **content-word recall**: the reference's content words found in v1's hypothesis (`content_words`). For the composed forms it is
  also given by plan status (signed exact, fallback, mapped, dropped). Real and blank are scored on the same units;
- the **six wrist readings** (raw and 3 Hz; pooled, left and right): each form's mean and its side of the real-signer span (W5's pin);
- **lengths**: the meaning pack read's `length_read`, plus the real clips' frames.

**Paired differences** (a − b, per draw and sentence): v5 − v4, v5 − official, v4 − official, real − v5, real − official,
v5 − blank, official − blank and real − blank. Each covers margin, own, blank, sentence-specific, spotting, BLEU and content-word recall.

**Gap shares** (composed forms): (form − blank)/(real − blank) for BLEU and spotting, and form margin/real margin for the likelihood
margin (each margin is over its own blank, so the blank's margin is 0 by construction). The point comes from the point values. The
interval comes from the same resamples; a resample whose denominator is not positive has no share, and those are counted.

**The project-wide wrist guard, report only.** This is the L-confirm rule §5 guard: for each raw reading, the one-sided 97.5% bound of
arm − base on the side away from the span, within delta = 2.5% of the span's width (0.01716 / 0.01763 / 0.02031), with 3 Hz
reported. It is computed for v5 against v4 and v5 against official. Here it decides nothing: `holds` is reported, and every reading
carries `decides: false` (tested). The wrist-drift ledger (`reports/wrist_drift_ledger_v5.json`, its SHA-256) is reported. Beside it
come DailyMoth's v5 raw readings, whether each is inside the span, and the real DailyMoth host's own readings (another signer than
the span's How2Sign signers).

**Content-word measures and one FLEURS text.** The content-word tokeniser cannot align one FLEURS text, which starts with a dotted
capital I (the dry run's `content_untraced`: 0 on DailyMoth, 1 on FLEURS). That clip has no content-word measure in any form. It is
counted and kept in every other measure.

## 5. Estimands

- **Headline (`natural`):** on 2,000 fresh DailyMoth captions (fresh text, videos posted after every training video, 230 episodes, a
  **seen host**), each form's level of every measure, and the paired differences. **v5 − v4** is RC0's last lever on new material.
  **v5 − official** is RC0's cumulative change since the official configuration. **real − v5** is the distance to the stored real
  reference.
- **`l_changes`**: the same, on the 768 captions L changes (text only, fixed before any read).
- **`complete_sentence`** (228): report only.
- **`fleurs`** (450 clips, 3 interpreters unseen by every model, out of domain, fingerspelling-heavy; spelling is off in v4 and v5):
  report only. It is the project's only unseen-signer figure on fresh text, and it is small.

## 6. Draws and power

**Draws:** 16 word draws, **201–216**. Their stored stacked and timed caches are pinned (`MPR.TIMED_CACHES`); the dry run found all 16
complete. A new extra cache of the **290** entries the stored parts lack is built per draw, with the official recipe (16 samples,
best of 4, 8 and 16). Real and blank are deterministic and read once.

**Power to resolve v5 − v4 at the sizes seen** (`reports/fresh_baseline_power.json`):
- The planning model is the lexical-miss read's: a changed sentence's difference is truth + sentence + draw, and an unchanged
  sentence's is exactly 0. The two-way bootstrap is read as the report reads it.
- It is calibrated on the L-confirm read's stored verdict (`70e997e4…`, pinned bytes) and structure (2,216 sentences, 806 videos,
  32 draws). Its changed-subset difference was +0.1121 with SE 0.00779 (944 sentences); its natural difference +0.0478 with SE
  0.00364.
- It is simulated on DailyMoth's own structure: 2,000 sentences in 230 episodes, 768 changed. Two shares of sentence variance are
  common to an episode: 0.2 (the planning model's) and 0.5 (episodes are large, up to 9 captions).
- "Resolved" means the two-way 95% interval excludes 0. 500 reads x 1,000 resamples.

| Draws | Cluster share | Natural SE | Resolved at the size seen (+0.048 natural; +0.112 changed) | Resolved at half of it | Smallest resolvable shift, 80% power (natural / changed) |
|---:|---:|---:|---|---|---|
| 8 | 0.2 | 0.0041 | 1.000 / 1.000 | 1.000 / 1.000 | 0.012 / 0.029 |
| **16** | 0.2 | **0.0040** | 1.000 / 1.000 | 1.000 / 1.000 | **0.011 / 0.028** |
| 32 | 0.2 | 0.0040 | 1.000 / 1.000 | 1.000 / 1.000 | 0.011 / 0.028 |
| 8 | 0.5 | 0.0045 | 1.000 / 1.000 | 0.996 / 0.994 | 0.013 / 0.032 |
| **16** | 0.5 | **0.0045** | 1.000 / 1.000 | 1.000 / 1.000 | **0.012 / 0.031** |
| 32 | 0.5 | 0.0044 | 1.000 / 1.000 | 1.000 / 1.000 | 0.012 / 0.031 |

Calibration (from the L-confirm read's stored verdict): changed-subset SE 0.00779 at 32 draws on its structure. That gives a sentence
SD of 0.213 (share 0.2) or 0.192 (share 0.5) and a draw SD of 0.0107 on L's sentences. The smallest resolvable shift is 2.8 x the
simulated SE (normal approximation).

**v5 − v4's likelihood margin is resolved at any of these sizes.** If L's effect on DailyMoth is even half of what the L-confirm read
saw, 16 draws resolve it with probability at least 0.99. Draws barely move the margin's SE (0.0041 at 8, 0.0040 at 32): it is held
by the 230 episodes, not by the draws.

**BLEU** (normal approximation from the L-confirm interval, scaled by effective clusters): the L-confirm BLEU difference (−0.0225)
is **not resolvable** on DailyMoth at any feasible size. At 32 draws its SE would be about 0.014–0.016, and the power to resolve
−0.0225 is 0.37 (cluster share 0.2) or 0.29 (share 0.5); the smallest resolvable BLEU shift is about 0.039–0.045. More draws remove
only the draw part of that SE: the L-confirm per-draw SD of the BLEU difference (0.0255) over √K is 0.0090 at 8 draws, 0.0064 at 16
and 0.0045 at 32. BLEU differences between RC0's versions are reported with their intervals and are expected to be unresolved.

**Why 16 draws:** the margin's SE is the same at 8, 16 and 32 (above). 16 draws cut BLEU's draw part from 0.0090 (8 draws) to 0.0064 (32: 0.0045),
and each form's level carries the full word-draw variance, which 8 draws would estimate from 8 points only. 32 draws would cost about
twice as much ($166–214) and would put 7 draws on one pod at 4.6–5.9 h each, i.e. 32–41 h, beyond the 30-hour per-pod budget with
five pods and the $6/h cap. 16 draws (pod 0 holds 4) fit: 19–24 h.

## 7. Bootstrap and reporting

- Every interval is the **two-way percentile bootstrap** over the 16 draws and the clusters (episodes; FLEURS documents), with
  **10,000** resamples and seed 0 (`modality_read.resamples` and `twoway`; BLEU and content-word recall as the earlier reads compute
  them).
- Real and blank repeat their one reading on every draw, so resampling draws moves only the composed forms (tested: real − blank has
  zero draw variance).
- 95% intervals, with the one-sided 97.5% lower bounds alongside. **No multiplicity correction:** nothing is decided, and each
  figure is labelled with its stratum and form.
- The report prints no figure to the job log (counts only). Figures live in `verdict.json` under this read's prefix.

## 8. Refusals and void

**Refused, with no report written:**
- a control under another rule, or draws read by other code;
- a draw missing;
- a set not at its pinned size;
- the stored plan not the plan this code makes now;
- the report already stored (write-once).

**Void, with the report written and no figure in it, not retried:**
- the meaning pack read's `void_reasons` on the draws: a control that did not hold, a smoke, another plan, another entries list or
  extra cache, or words, frames or blank readings that differ between draws;
- **or the reference's**: not stored; its control did not hold; a smoke; read under another rule, by other code, or on other states or
  sets; not the sentences in order;
- **or the environment check fails.** The reference pod reads the blank at the official frames on the first **ENV_CHECK = 64**
  sentences, and each must equal every draw's official blank reading within 1e-3 (another environment otherwise).

**The reference's own control:**
- real and blank read on every sentence, with finite likelihoods;
- real at the frames its extraction report records;
- the blank at the real length, its own reading equal to the real length's blank within 1e-3;
- the environment rows present.

**The reference is read once.** A start marker is written before reading; a second start needs a recorded `RERUN_CAUSE`, and it
refuses once the reference stands. Real and blank are deterministic, so a lost read reread gives the same states.

## 9. Cost, wall time and launch (estimate; nothing has run)

| Item | Estimate (dry run, `cost`) |
|---|---|
| Reads per draw | 5,949 (R+P 2,450; R+P+L 1,049, the rest copies; official 2,450) at 1.8–2.6 s: 3.0–4.3 h |
| Extra cache per draw | 290 entries x 16 = 4,640 samples at 2,892 per L40S-hour: 1.6 h |
| Per draw | 4.6–5.9 h |
| 16 draws | 73–94 L40S-hours |
| Reference (real and blank on 2,450, 64 environment rows) | 2.5–3.6 h |
| Smokes (each of the five draw pods and the reference pod, about 0.6 h each) | about 3.6 h |
| **Total** | **about 79–102 L40S-hours, $86–111** at $1.09/h; worst case (1.5x) $166 |
| Wall time | **19–24 h** on five L40S at **$5.45/h** (pod 0 holds 4 draws), within the 30 h per-pod budget and the **$6/h** total cap |
| Reference | after the first pod frees, on that pod: never a sixth GPU pod |
| Report | CPU, after the draws and the reference |

Launch only after the declaration, and only when no other project pod is running:

```
bash make_bundle_at.sh <c> code-fb-<c>.tgz
BUNDLE=code-fb-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh fb-smoke "FB_PHASE=draws FB_POD=0 SMOKE=1 bash runpod/fleet/fresh_baseline.sh"
for p in 0 1 2 3 4; do
  BUNDLE=code-fb-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh fb-p$p "FB_PHASE=draws FB_POD=$p FB_DECLARED=<sha256> bash runpod/fleet/fresh_baseline.sh" &
done; wait   # the reference starts when the first of these ends (five pods at most)
BUNDLE=code-fb-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=150 DCS="SECURE:" bash run_job_pod.sh fb-ref "FB_PHASE=reference FB_DECLARED=<sha256> bash runpod/fleet/fresh_baseline.sh"
BUNDLE=code-fb-<c>.tgz CPU=8 DISK=50 bash run_job_pod.sh fb-report "FB_PHASE=verdict FB_DECLARED=<sha256> bash runpod/fleet/fresh_baseline.sh"
```

**Keys:** under `acquisition/2026-10-17-v1/youtube-asl-v1/round20/fresh-baseline-read/` (`inputs/`, `caches/`, `draws/`, `reference/`,
`verdict.json`).

## 10. Limits, stated before any read

**DailyMoth:**
- **A seen host.** The host appears in 182 Daily Moth videos of the generator's data and in v1's UWB pretraining, so no DailyMoth
  figure is an unseen-signer figure.
- One news programme, in OpenASL's register, and pretrained text parts may have seen similar news text.
- Most captions are SRT fragments: only 228 of the 2,000 are complete sentences. They are short (3.4 signs per sentence for v4).
- The real reference is 224 px (§3).

**FLEURS:**
- Small: 450 clips, 165 documents, 3 interpreters.
- Out of domain: Wikinews, Wikivoyage and Wikibooks text, about 25 tokens long.
- Fingerspelling-heavy, while spelling is off in v4 and v5, so names are dropped.
- The real reference was re-encoded at 720p.

**Instruments:**
- v1 reads monocular keypoints. Earlier reads found its real − blank separation weak on some corpora (ASLLRP).
- Recogniser v2 shares ASLLVD roots with the selector v3d.
- Every number here is an instrument's, not a person's: nothing here says what a signer understands.

**This read spends the test set's first read.** After it, `dm70-fresh-v1-test` has been read by v1 and v2 on these five forms:
- a later declared read on it must say so;
- this read's stored draws and reference become that read's baseline to pair with, or it needs a set of its own;
- dev stays unread.

## 11. Known when written

**Known:**
- the dry run's counts (text only: words, frames, coverage, meaning completeness, entries, reads);
- the extraction's reports (status, frames, hand presence);
- the SRT check's counts;
- the L-confirm verdict's figures (used only to size §6);
- the simulated power.

**Not known:** any instrument's read of any sentence, state or clip of these sets.

**Disclosure.** During the dry run (counts only), the content-word tokeniser's error message printed one FLEURS English sentence, a
public FLORES devtest text, to a local error log the agent read. No instrument read it, no figure depends on it, and it is not a
DailyMoth caption. The code now counts such texts instead of failing (`units_or_none`).

## 12. Before declaration (checklist)

1. Done: code, tests (every job step end to end on a local store, the report included), mutants.
2. Done: dry run on R2 (counts only, no instrument); `REFERENCE_STATES_SHA` and `EXTRACTION_DONE` pinned from it.
3. Done: power (§6).
4. An independent review of this text and the code, and its fixes.
5. The coordinator confirms: report only, the 224-px decision (§3), 16 draws (§6), and the reference on a freed pod.
6. Declaration commit: the draft line replaced by the declaration with the time read from `date -u`; the SHA-256 given as `FB_DECLARED`.
