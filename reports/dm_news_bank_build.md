# DailyMoth news word bank: build of S1, S2b/S2c and S3 (engineering and Mac prototypes)

**Status (2026-12-31): S1 reviewed and cleared to launch (commit 05ae954); S2/S3 revised after the review (phase 2 below) and ready
for re-review.** No pod was launched by this work, no read was declared and no bank exists yet. The design is
`reports/research/dm_news_word_bank.md` (branch popsign-vocab-workstream, merged into this branch with the S0 filter branch
`dm70-train-filter`). Everything below reads DailyMoth only through the training-safe filtered prefix
`acquisition/2026-12-29-v1/dailymoth-train-filtered/` (S0, finished 2026-12-31 08:52 UTC: 20,390 clips, 35.44 h, 217 episodes, caption
check applied). No DailyMoth val/test, fresh-set text, FLEURS text, C20, rater draw or How2Sign c00/test was opened. No instrument was
imported or run.

## 1. What was built

| Stage | Code | What it does |
|---|---|---|
| Guarded source | `signtranslator/data/dm_bank_source.py` | `GuardedFetch` only (refuses the mirrors; refuses the filtered prefix unless `MANIFEST.json` records the caption check); the two manifests checked by the SHA-256 `MANIFEST.json` lists; every clip paired with its SRT row (per episode, row by row, captions equal, fail closed); the raw-video window; the bank-dev split; the private write-once prefix `acquisition/2026-12-29-v1/dm-news-bank-v1/` (`BankStore`: reads the filtered prefix and its own prefix only, writes its own prefix only). |
| S1 extraction | `scripts/dm_bank_extract.py`, `runpod/fleet/dm_bank_s1_launch.sh` | `extract_clip(roi=True)` then `canonical_from_landmarks(upright_chest=True, upright_root=True)` (the generator convention, raw landmarks stored), per episode (raw video fetched once, SHA-checked). Cut: SRT span +- 0.5 s from the 720p raw video at its native 29.97 fps, widened symmetrically when the stored clip is more than 1 s longer (410 rows); the stored 224x224 clip is the fallback only for a reversed or empty SRT span (395) or one over 20 s (397): **792 fallbacks** (review N1; the first rule sent 2,481 rows there, 1,279 of them only because the clip was ~1.1 s shorter). Plan: 20,390 items, 19,598 raw cuts (34.29 h) + 792 clips (1.42 h), about 3.85 M frames; plan SHA-256 `4461ad00...` (deterministic from S0's manifest). Per item: landmarks, state, report (hand, both-hands, forearm, elbow-in-image, face fractions, dominant side, other person), write-once. Resume: an item with a report is done; one with landmarks but no report is re-solved from the stored landmarks, never re-extracted (N4). A `ValueError` is refused by `extraction`; any other exception from one item is refused by `error:<type>` and the shard goes on; write-once conflicts and SHA mismatches still stop the job (N4). Smoke first on the pod: 4 episodes x 8 items must pass `smoke_verdict` (>= 90% converted, mean better-hand tracking and better-forearm >= 0.85, >= 8 frames/s per worker) (N5). The launcher needs a 40-hex commit, always rebuilds the bundle (N3), and the pod job exits non-zero after the last failed attempt (N2; `dm70_extract_launch.sh` fixed the same way). |
| S2b Tier B | `signtranslator/generation/dm_bank.py` (pure), `scripts/dm_bank_spot.py`, `runpod/fleet/dm_bank_s2_launch.sh` | Features (feature set `v2`, chosen on ASLLRP, section 3): both wrists from the shoulder in the chest frame, their per-frame velocity, the dominant hand's 15 finger flexion angles, the mouth blendshapes (`jawOpen`, `mouth*`); each group z-scored per episode and weighted equally; one dominant side for the corpus. Positives: up to 40 clips from at least 3 episodes; 40 length-matched negatives; guest and interview clips (S1 other-person share > 0.1) left out of both (N10). **Selection and held-out halves** (B1): positives and negatives are split by keyed hash; only the selection half chooses the prototype; the AUC and the consistency come from the held-out half alone. Windows 0.3/0.4/0.5/0.7/1.0 s (core floor 0.3 s), hop 2 frames at 24 fps; window score = relative margin (median DTW distance to the negatives minus to the other positives, over the negatives' median), comparable across lengths (B2). Prototype = medoid of the better half of the candidates, re-matched and re-chosen twice; **every match re-cut at the prototype's length** around its centre (`recut`, B2; this replaces `widen`). Consistency = held-out positives' median distance over the held-out negatives' median (normalised per lemma, N10). Bank-dev adds 40 **size-matched null** pseudo-lemmas per positive-count band (B1). Joint disjoint assignment with Tier A as before; assignment refuses non-bank-train instances. Stores come from `dm_bank_source.make_store` (N8). |
| Bank-dev | `dm_bank_source.bank_dev_weeks` | Whole ISO weeks in keyed-hash order until they hold 20% of the episodes: 44 episodes (4,206 clips, 7.59 h) bank-dev, 173 (16,184 clips) bank-train. Fixed before any threshold; the week set's SHA-256 is pinned (`BANK_DEV_WEEKS_SHA256`, the weeks themselves are dates and stay out of the repository). Thresholds read bank-dev only; the bank is built from bank-train only. |
| S2c | `scripts/dm_bank_validate.py` | Tier B unchanged on ASLLRP gloss-timed sentences (glosses as captions, collections as episodes; train and val signers only: Ben's manifest records are skipped and his CSV rows are skipped at the join: the CSV is tokenised whole, then his rows are dropped before any field but the source collection is used, N7); precision at IoU 0.5 and centre containment of accepted instances, of every positive's best match, and the chance level (same spans placed at random); `--feature-set`. |
| S3 gate and build | `scripts/dm_bank_build.py` | `fit-thresholds` (bank-dev only, refuses any other episode): **per positive-count band** (2-9, 10-19, 20-39, 40), AUC floor = max(0.8, the null's 95% quantile) and consistency bound = the null's 5% quantile, from held-out statistics of size-matched nulls; a band with fewer than 20 nulls gets no bounds (B1). `gate` (bank-train: support >= 5 instances from >= 3 episodes, the band's consistency and AUC, physical checks: hands tracked >= 90% of core frames, dominant forearm, elbows in image, core 0.15-1.2 s, not fingerspelling, not a point: index-only handshape on >= 80% of the core, held, and the wrist travelling <= 8 cm, so a moving index-handshape content sign passes, N10). `leak-check` (Mac only, secret by path; any hit blocks the word; the record goes to the private prefix beside S0's caption drop list, which every training read refuses, N6). `build` (exemplar = span + 0.1 s each side at 24 fps, at most 16; the leak check must name this gate's SHA-256; typical seconds = the median spotted core plus the pads, N10; each exemplar's core fraction sits half a frame inside its span so `fraction_window` cuts exactly the span: the off-by-one is fixed and tested at every realistic length). |
| Candidate v7 | `configs/rc0/candidate_v7_dm.json`, `scripts/rc_dm_bank.py`, hooks in `scripts/rc_translate.py` | v6 plus `dm_bank` only (checked field by field). Alias `rc0-candidate-v7-dm`, never `rc0`. Plan: v6's R+P+L rows, then `popsign_vocab.fill_popsign(..., via="dm-bank", prefix="dm:")`; frames by T*'s rule on the filled words (checked to reproduce v6's frames on v6's words); `compose_at` then FL0.1 by the wrist freeze engine (base checked bit for bit); a sentence the fill does not change is v6's state. Switch: off until `DM_INDEX_SHA256`, `DM_RULE_SHA256` and `DM_VERDICT_SHA256` are pinned (all None); the alias then falls back to v6 (then v6's chain), visibly. `--allow-candidate --dm-bank-sha256` runs it unswitched. |

Branch `dm-news-bank`; commits listed in the final report. RC0 pins verified unchanged after every change: candidate v4 pins (177 files),
v5 (185), v6 (8), `mpack/lmiss/wfreeze_code_misses() == []`, avatar code digest `5ea19db3...`; `rc0` still names candidate v6.

## 2. S1 smoke (Mac, 20 clips from 4 episodes, counts only; `reports/dm_bank_s1_smoke.json`)

| Source | hand (any) | left | right | both | forearm L | forearm R | elbow in image L / R | face |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw cut (720p, SRT +- 0.5 s) | 0.960 | 0.892 | 0.944 | 0.859 | 0.987 | 0.929 | 1.000 / 1.000 | 0.992 |
| small clip (224x224) | 0.981 | 0.908 | 0.951 | 0.865 | 0.942 | 0.830 | 1.000 / 1.000 | 0.997 |

- 20 of 20 converted from each source; 3,732 vs 3,790 frames (the cuts line up with the clips: the clips are SRT span +- 0.5 s too).
- The raw cut solves the forearms more often (right +9.9, left +4.5 points); hand tracking is 1-2 points lower. Raw stays the primary
  source (the arms carry the body-rotation states), the small clip the fallback.
- Elbows are inside the image in both sources on every pose frame of the sample.
- **Dominant side is not stable per clip**: by image-plane wrist path, raw 9 left / 11 right, small clip 6 / 14. The 3D
  wrist-from-shoulder speed was abandoned for this (a resting arm's depth jitters: equal 3D speeds where image paths differed 2x). S2b
  therefore uses one dominant side for the whole corpus (the longer total image path over all S1 items), not per clip or per episode.

## 2b. S1 on the pods: throughput (2026-12-31)

S1 was launched at 05ae954 on 2 shards; both smokes passed (32/32 items). The full shards then ran about 6x slower than planned:
shard 1 did 5 of 108 episodes in ~1,600 s, ~51 frames/s for the whole 32-vCPU pod, with only ~4 Python workers busy at ~64% CPU;
projected ~10 h per shard (~$23 for both, against $3-4.5 planned).

**Cause.** The per-worker rate is what was planned (~13 frames/s per worker: 51 / 4); the number of workers is not. (1) The launcher
derived the worker count from `nproc - 4`, and `nproc` printed 8 because `run_job_pod.sh` exports `OMP_NUM_THREADS=8` into the job and GNU
`nproc` honours `OMP_NUM_THREADS`; so the pool had 4 workers, not 28. (2) The unit of work was a whole episode (about 94 items, ~25 min for one worker),
so even a full pool would leave workers idle near the end of a shard. (3) The smoke checked frames per second **per worker** only, which
passed at 4 workers.

**Memory.** Measured on the running pods: a MediaPipe worker peaks at 4.1-4.8 GB RSS (55-86 threads each); the cgroup limit is 64 GB, so
28 workers would run out of memory.

**Fixed for any S1 rerun and for S2** (the running S1 job is untouched; it runs its frozen bundle):
- Workers are set explicitly, never from `nproc`: S1 `WORKERS` default 12 (`MIN_WORKERS` 12), S2 default 16 (no MediaPipe there). `run`
  logs `os.cpu_count`, the scheduler affinity, the cgroup CPU quota, `memory.max`, `OMP_NUM_THREADS` and `MALLOC_ARENA_MAX` at start.
  The job sets `MALLOC_ARENA_MAX=2` and one OpenMP/BLAS thread; each worker sets torch and OpenCV to one thread (MediaPipe's own threads
  cannot be set from its Python tasks API). At 4.77 GB a worker, 12 workers need 57 GB: 89% of 64 GB if the limit is decimal, 83% of
  64 GiB. The smoke's memory check decides; `WORKERS=11 MIN_WORKERS=11` is the fallback.
- The smoke takes the shard's first 48 items with **no report yet** (one listing of the reports; the first episodes are already done
  by the running pods) and counts only items **extracted in this run** (resumed and re-solved items add no frames, tracking or time).
  It fails when peak RSS x workers exceeds 85% of `memory.max` (logged).
- One shared work queue of item chunks (`work_queue`, 4 items per task) across all episodes of the shard; the raw video is downloaded
  once per pod into a shared, locked, SHA-checked cache (`cached_raw_video`), not once per task.
- The smoke also checks the whole pool: frames over wall-clock time per requested worker >= 4 (`smoke_verdict(..., wall_seconds,
  workers)`); the 4-worker run would have failed it.
- S2b's features go through one shared queue of item chunks (8 items per task; the parent normalises and writes each episode when its
  last chunk is in, byte-identical to the sequential path, tested); spotting already used one queue of lemmas; the features smoke checks
  peak RSS x 16 against 85% of the limit.

## 3. S2c validation on ASLLRP (Mac; `reports/dm_bank_validation_asllrp.json`)

30 most frequent glosses (40 positives and 40 negatives each), 1,788 train/val utterances, 6 workers. Precision at IoU 0.5 and centre
containment of accepted instances; chance = the same spans placed at random in their utterances. AUC is on the held-out half.

**Before the review (run 2, for reference):** accepted 213, precision 0.103, centre 0.249 (chance 0.019 / 0.042), AUC median 0.62 (not
held out), spans at the 0.2 s floor.

**After B1/B2, feature sets compared (B3):**

| Feature set | accepted | precision IoU 0.5 | centre | chance (IoU / centre) | content glosses (n; IoU; centre) | function glosses (n; IoU; centre) | held-out AUC median | glosses with AUC >= 0.8 |
|---|---:|---:|---:|---|---|---|---:|---:|
| v1: wrists, 15 finger rotations (6D), mouth | 242 | 0.120 | 0.211 | 0.033 / 0.095 | 109; 0.266; 0.431 | 133; 0.000; 0.030 | 0.53 | 2 |
| **v2: wrists, wrist velocity, 15 flexion angles, mouth** | 165 | **0.182** | **0.333** | 0.036 / 0.073 | 78; **0.333**; 0.500 | 87; 0.046; 0.184 | 0.52 | 1 |
| v2 without mouth | 200 | 0.160 | 0.240 | 0.015 / 0.070 | 104; 0.250; 0.365 | 96; 0.063; 0.104 | 0.58 | 1 |

- **v2 is chosen** (`dm_bank.FEATURE_SET`) by precision at IoU 0.5. Median core 0.417 s with every set (the 0.2 s collapse is gone).
- The content/function split is my grouping of the 30 glosses (11 content: HOME, BUY, PARTY, FRIEND, CAR, FATHER, MOTHER, RAIN, WORK,
  ARRIVE, GO-OUT...; 19 function, pointing or question glosses: IX, POSS, NOT, WHY, WHO, ...). It is post hoc; read it as a description.
- **Honest reading:** overall precision 0.18 stays far below v3d's 0.47 (word bank v1). On content glosses it reaches 0.33, about 9x
  chance, still below 0.47. The held-out AUC is at chance (median 0.52): on a multi-signer corpus the prototype does not separate
  positives from negatives, so the S3 gate (AUC >= 0.8 per band) would admit almost nothing here. DailyMoth (one host, many repetitions,
  mouthing) may do better; only the bank-dev null-versus-real comparison in `fit-thresholds` will show it.
- An earlier run of this comparison crashed on v2: `finger_flexion` refused the zero 6D values of unavailable hand frames (which would
  also have crashed S2b's physical flags on real data); fixed and tested before the v2 runs reported here.

**Should Tier A carry the bank instead?** Measured reach (bank-train, lemmas in >= 5 captions): of 2,184 bankable lemmas, 616 have a
v3d label; of the 1,423 not in RC0's vocabulary (the words the fill exists for), only **136** have one. So Tier A cannot carry the news
bank's reach: it covers about 10% of the new words. Proposal:
1. Build Tier A (word bank v1's v3d spotting with its audited fixes) for every labelled lemma; it should take precedence in the joint
   assignment (it already does) and carry those 136 words plus E3's exemplars of words v6 already signs (480 labelled).
2. Keep Tier B only for unlabelled words, and only if bank-dev shows separation: launch S2b's bank-dev spot first (about 20 min of one
   CPU pod), compare real against size-matched null per band, and stop Tier B if real lemmas pass the bounds at no more than about
   twice the null's 5%. That is a pre-registered decision, not a read.
3. Expect the reach to fall well short of the design's +10 points if Tier B stops; the honest upper bound is then the 136 labelled new
   words.

## 3b. Tier A and the Tier B rule (2026-12-31, after the coordinator's decision)

**Tier A** (`signtranslator/generation/dm_tier_a.py`, `scripts/dm_tier_a.py`, `runpod/fleet/dm_tier_a_launch.sh`): word bank v1 (merged,
b92b260) with the audit's four defects fixed:
1. truth from **both** ASLLRP tables joined by (collection, utterance), each at its rate (29.97 / 59.94 fps), explicit states; on the real
   inputs 2,067 train/val utterances are annotated (1,788 ASLLRP + 279 RIT, 1 RIT malformed), Ben's 4,389 CSV rows skipped at the join (tokenised, no field but the source collection used);
2. 3- and 4-frame cores at stride 1 (a 3-native-frame sign now reaches IoU >= 0.6 at every phase; v1's grid < 0.5);
3. location margin against the label's median background (two equal peaks both pass; no disjoint window abstains) and up to 2 repeats
   per placed word, joined into the bank's assignment after the one-span-per-word solve;
4. every span cropped to its label's in-context median core (ASLLRP durations), the v3d window kept beside it.
The gate is chosen on a session-grouped dev half by word bank v1's declared rule unchanged and voided by its floors on the report half.
Candidates: caption lemmas with an **exact** v3d label. The 99 bankable lemmas with only numbered variant labels (ARREST1/2, BAT1/2, ...)
are excluded: the gloss source has an ASL-LEX code per variant but no sense, and some numbers are other senses. A CPU dry run on 50 real
ASLLRP utterances exercised the full validation path (reads 0.4 s per utterance on the Mac CPU). Two phases on one L40S: `validate`, then
(with its SHA pinned) `run` (smoke 64 items, then bank-train, then merge); about 0.5-1 h, ~$1.

**Tier B rule** (`reports/dm_bank_tierb_rule.md`, the re-reviewer's version; declaration line left to the coordinator): bank-dev only;
100 size-matched nulls per band split into fit half A (bounds) and evaluation half B (null pass rate); real words without a v3d label
through the full gate; keep Tier B only if R >= 30, E0/R <= 0.2 (E0 = sum of N_b x one-sided 95% Clopper-Pearson upper bound of the
half-B pass rate), at most half the passing prototypes at the 0.3 s floor and their median held-out AUC >= 0.85. Spotting refuses to run
before the declaration, and bank-train refuses without a stored verdict that keeps Tier B. Spotter changes folded in: >= 6 positives,
bands 6-9/10-14/15-19/20-29/30-39/40, best windows grown while their margin stays >= 90% of the best (a planted 24-frame sign is found
at 25 frames, median IoU 0.96; v2 cut it to 10-12).

## 3c. Tier A result: no gate (2026-12-31)

The validate phase ran at the declaring commit 2059fa1 (one L40S, JOB-DONE 0); `s2a/validation.json`, sha256
`5f48838b50c77711b1bb53b5fd681d3e06aa843a21521504d95cac818704264c`. On the dev half (1,261 utterances) every one of the 896 gates emits at
least 30 spans and the control ratios are about 0.014, but the best centre containment is **0.771** (gate s -0.3, m 2, loc 8, p 0:
precision at IoU 0.5 0.521, recall 0.076), below the declared floor of **0.80**. That gate sits at the edge of the location-floor axis (8).

**What the declared rules say.** Word bank v1's gate rule (unchanged by the amendment, `reports/dm_tier_a_gate_amendment.md` section 1)
chooses a gate only among dev-half rows with centre containment >= 0.80, control ratio <= 0.2 and >= 30 spans. No row meets it, so **no
gate is chosen**. The report half is therefore not read, and the void floors (report-half centre containment < 0.75 or control ratio
> 0.25) are never reached: the outcome is "no gate", not "void". In v1 this meant the bank job refuses to run ("the validation chose no
gate (its rule was not met)"); here `dm_tier_a.py run` refuses the same way (`chosen_gate`: "the Tier A validation chose no gate: Tier A
does not run"). No threshold is changed and the grid is not extended: either would be a post-hoc search on data already read. The
grid-edge position is reported, as the amendment requires, and not acted on.

**What the bank becomes.** Tier A does not feed it. The bank is **Tier B only**, subject to its declared rule
(`reports/dm_bank_tierb_rule.md`): if the bank-dev verdict keeps Tier B, bank-train is spotted by Tier B and every gated word, labelled or
not, enters through Tier B's gate; if the verdict drops Tier B, there is no bank. The assignment proves Tier A's absence from the stored
validation rather than assuming it: `assign --tier-a-absent-validation-sha256 5f48838b...` (refused if that validation chose a gate and is
not void, and refused with "no bank" when the Tier B verdict dropped Tier B).

## 3d. Tier B result: kept (2026-12-31)

S1 merged: 20,390 of 20,390 items converted, 0 refused, 35.37 h. S2b ran on bank-dev at bb3e46e (one cpu5c-32, JOB-DONE 0, pod
deleted). `fit-thresholds` stored `s3/thresholds.json`, sha256 `20501d55c22ef842d52d86e1f227d875eb220c59553a5fbc34663d79f910e944` (its
summary print then failed on the old single-band keys; the stored file was already written and is unaffected; the print is fixed and
tested). `decide-tierb` (BUNDLE_COMMIT bb3e46e) under the declared rule (sha 1231d0f2...) stored `s3/tierb-decision.json`, sha256
`34d14d0dc64f0d7cc8097faccbd31b79da3391a3c763b6810db8523fbc74a91c`: **keep Tier B**.

| band | real words (no v3d label) | real passing | null half-B sets | null half-B passing |
|---|---:|---:|---:|---:|
| 6-9 | 165 | 29 | 203 | 1 |
| 10-14 | 91 | 22 | 195 | 1 |
| 15-19 | 39 | 14 | 198 | 0 |
| 20-29 | 32 | 10 | 204 | 0 |
| 30-39 | 12 | 5 | 202 | 0 |
| 40 | 22 | 10 | 190 | 0 |

R = 90 (>= 30), E0 = 7.586, E0/R = 0.0843 (<= 0.2), floor share 0.278 (<= 0.5), median held-out AUC of the passing words 0.930
(>= 0.85): all four checks hold. Bank-train spotting may now run (`PHASE=bank-train` of `runpod/fleet/dm_bank_s2_launch.sh`), and the
bank is Tier B only (section 3c). The verdict says only that Tier B separates real words from size-matched random sets on bank-dev; it is
not a precision estimate, and the fluent-signer audit stays a precondition of any adoption read.

## 3e. The bank is built (2026-12-31)

Chain at 79c94a7 (Tier B only; Tier A had no gate, section 3c):

| Step | Result |
|---|---|
| bank-train spot | JOB-DONE 0 |
| assign (`--tier-a-absent-validation-sha256 5f48838b...`) | 15,725 instances (10,329 exact assignments), 962 dropped by overlap, 0 Tier A |
| gate | `G=d6b0d24023ae98ab4a7ff7bb85678987dab0f1c4310bc1a96e200a00445d82aa`: 1,860 words gated, **533 pass**; fails (a word can fail several): support 959, consistency 943, specificity 1,125 |
| leak check (Mac, guarded) | `K=af78548901241076ada7801bb2566793da07baa196067b3848eefbe9a6a0d4b9`: 7,021 instance captions checked, 0 blocked |
| build | `s3/index.json` sha256 `8e8a7c0f6dbe5abbfba0028ceeee7febf903a08d49b7c2b79f2dcd8d3bf72a63`: **533 words, 5,830 exemplars** |

`8e8a7c0f...` is the bank index candidate v7 would pin as `DM_INDEX_SHA256`, but only after a declared read adopts it; v7 stays off
until then, and the fluent-signer audit of the top 100 words is a precondition of that read.

## 3f. Coverage on the development text (report only; `reports/dm_bank_dev_coverage.json`)

`scripts/dm_bank_dev_coverage.py` works on text and sign plans only: no reader and no instrument (its import closure is tested). It
uses `dm70-fresh-v1-dev` at its pinned SHA, opened through the failure taxonomy's read-only guarded store, which refuses stage B, the
test set, FLEURS and the protected sets. v6's R+P+L words are recomputed and checked equal to the stored stage-A words for all 927
sentences. v7 is the same plan followed by the bank fill, exactly as `rc_dm_bank` applies it (`dm_bank.bank_fill`, below). Intervals
use an episode-cluster bootstrap (48 episodes).

| Plan | Content words signed (of 4,194) | % [95% CI] |
|---|---:|---:|
| v6 (R+P+L) | 2,285 | 54.5 [53.0, 56.0] |
| v7 (v6 + bank, fixed-phrase exclusion) | 2,483 | 59.2 [57.7, 60.7] |
| added by the bank | 198 | +4.7 [4.1, 5.3] |

Sentences changed: 180 of 927 (19.4%). The v6 row reproduces the taxonomy's 54.5 [53.0, 56.0] and its 866 names (206 signed).

| Class | Content words | v6 signs | v7 signs | Added (% of class [CI]) |
|---|---:|---:|---:|---:|
| vocabulary miss (taxonomy (a)) | 1,114 | 0 | 170 | 15.3 [13.2, 17.2] |
| names | 866 | 206 | 230 | 2.8 [1.7, 3.9] |
| numbers | 256 | 121 | 125 | 1.6 [0.0, 3.6] |
| signed by v6 | 1,958 | 1,958 | 1,958 | 0 |

- **Fixed-phrase exclusion (`dm_bank.FILL_PHRASES`, fixed before stage A).** A token inside a listed fixed phrase is never filled.
  The list covers phrases such as "at least", "of course", "as well", "by means of", "I mean", "pronounced dead" and "tried as"; it
  adds to L's own guards. Against the bare fill (210 uses, +5.0 [4.3, 5.7]) it removes **12 of the 210 uses**: *least* 10,
  *pronounce* 1 and *try* 1.
- **'mean' is kept and flagged.** Its five dev uses are the verb sense ("this means that", "meaning it would"), which is the sign
  MEAN. Only the noun sense is excluded ("by means of", "a/the means", "means of"), together with "I mean".
- **Homographs are filled and flagged** for the signer audit (`dm_bank.FILL_HOMOGRAPHS`: bank, bond, check, content, degree, guard,
  lie, march, mean, rule, sentence, state, toll, try). They account for 19 dev uses: bank 4, bond 1, degree 1, guard 2, lie 2, mean 5,
  toll 1, try 3.
- **Names stay mostly unsigned.** L's protected-name guard blocks the fill for detected names. The 24 names that were filled are
  tokens the guard does not mark, such as acronyms and outlet names. A name sign is still a sign the audit has to confirm.
- **Projection (arithmetic only, not a measurement).** 112 of the 198 newly signed words (56.6%) are words v1 can write. At the
  taxonomy's read-back rate (11.2%) that is about +0.30 content-recall points on v1. v1 is a How2Sign-trained reader and cannot write
  43% of these news words, so this is a floor on what a news-capable reader could show, not an estimate of it.
- **The 533 words.**
  - Training-caption counts (bank-train) have percentiles 10/25/50/75/90 of 7/10/18/36/67. Exemplars per word: 5/7/11/16/16.
    Episodes per word: 4/6/9/16/23. 377 of the 533 are in the content-word lexicon; the rest are mostly proper nouns and acronyms.
  - 100 words are used on dev, 198 times in total. The top 10 words carry 28.3% of uses, the top 25 48.5% and the top 50 73.7%.
  - By caption count:

    | Caption count | Words | Used on dev | Uses |
    |---|---:|---:|---:|
    | 5–9 | 113 | 20 | 27 |
    | 10–19 | 167 | 22 | 38 |
    | 20–49 | 170 | 39 | 83 |
    | 50–99 | 53 | 14 | 31 |
    | 100+ | 30 | 5 | 19 |

  - The signer audit's "top 100 by dev use" is exactly the used set.

## 3g. The signer audit package (2026-12-31)

`scripts/dm_bank_audit.py` builds the package; the templates are in `reviewer_package/bank_audit/`.
- **The clips.** For each of the 100 bank words candidate v7 fills on the development text:
  - the medoid exemplar on RC0's avatar (code digest `5ea19db3…`, Blender 5.3.0, 768 px, RC0's finger filter);
  - beside it, the source span of the real recording (the stored raw episode video, or the stored clip for 6 clip-fallback items);
  - then the recording again with one second of context and the span framed.
- **The medoid is proved, for all 100.** It is the index's draw-0 exemplar: the S1 state's exemplar window, rebuilt, equals the stored
  exemplar value for value.
- **Codes** W001–W100 follow a keyed hash of the word. The auditor sees no reader output or score.
- **Names.** A word written with a capital in at least half of its mid-caption uses in the training-safe captions is a name or acronym.
  - That is 172 of the 533 words; 21 of them are audited and flagged.
  - The read's index drops a name unless the audit confirms it (`audited_index`). Unconfirmed names are not filled.
  - An earlier flag ("not in the content-word lexicon") marked words like *lockdown* as names. It was replaced before any auditor saw
    a sheet, and the first zip uploaded with it (`bank_audit_f9e56466….zip`) is superseded.
- **Storage.** Everything went to R2 `renders/dm-bank-audit-2026-12-31/` with per-word and top-level `INDEX.json` (`80bd0a57…`). That
  covers renders, frames, bundles, verification, the exemplar states, the cuts and the side-by-sides. `names.json` is `371391a8…`.
  The zip (46 MB, `3800de8a…`) is local in the gitignored `reviewer_package/bank_audit/package/`, with a copy in R2 under `package/`.
- **Render notes.**
  - 4 renders fail the renderer's arm acceptance check (W035 forearm; W046, W093, W096 upper arm). They are kept and recorded; Q2
    (the avatar) is report only.
  - The first 4 renders (W009, W086, W088, W050) ran on an uncommitted tree: repo digest `14d5d310…`, the avatar's code unchanged.
    A later repo change refused a fifth render; the other 96 ran at `1a35a50`.
- **The decision**, fixed before the audit (rule section 9): Q1 no or unsure removes the word. Above 20% removed, the read does not run.
- **Revision after the second review (2026-12-31).**
  - W035, W046, W093 and W096 are marked on the sheet "judge Q1 on the recording only".
  - The selection is pinned (`selection.json` `54a27a88…`, R2, private), and `apply` takes the engaged auditors' codes, one sheet each,
    answers keyed by code.
  - **The current zip is `fcd5b08c…`** (46 MB, `reviewer_package/bank_audit/package/bank_audit.zip`, copy in R2 under `package/`).
    Zips `f9e56466…` and `3800de8a…` are superseded.
- **The names flag's coverage cost.** On dev it costs nothing, because every dev-used name is audited. Were none audited, v7 would lose
  40 of its 198 dev uses (about 1.0 content-word point; 147 changed sentences instead of 180). The flag catches common words the captions
  capitalise: *president*, *national*, *news*, *minister*, *secretary*, *senator*, *republican*, *house*, months and weekdays (90 of the
  172 are lexicon words). On the test set, unaudited flagged words are not filled.

## 3h. The candidate v7 read: design, power and code (2026-12-31; rule Declared PENDING)

- **Rule:** `reports/dm_v7_read_rule.md`, revision 2, following the coordinator's review decisions.
  - The changed-subset guards sit at −0.05 (whole-set equivalent ≈ −0.0098, against L's ≈ −0.0128).
  - Stage B is refused below 350 changed sentences.
  - The reproduction check is widened: every changed sentence's digest; a 32-sentence sample's likelihoods within 1e-3 and its
    recogniser, wrist and beam criteria; and the environment.
  - It adds a T* timing precondition, the frozen-file list, and the selection-history and bias statements.
- **Power** (`reports/dm_v7_power.json`). The model is calibrated on the L-confirm read's stored draws
  (`reports/dm_v7_power_calibration.json`) and reproduces its two-way SE (0.00754 against 0.00762). At about 390 changed, sigma 0.24,
  episode share 0.2, the joint changed guards pass:

  | Truth on changed captions | Joint pass |
  |---:|---:|
  | 0 | 0.83 |
  | −0.02 | 0.35 |
  | −0.04 | 0.03 |

  Stage A's go at truth 0 is 0.96, and the probability through both stages is 0.82.
- **Code:** `scripts/dm_v7_read.py`, `runpod/fleet/dm_v7_read.sh`, `tests/test_dm_v7_read.py`. A text-level run of the stage-A plan
  on the real dev set, with the built index in place of the audited one, gives:
  - 180 changed sentences;
  - coverage 2,285 → 2,483 of 4,194;
  - 0 timing breaks and 0 meaning regressions;
  - v7 adds 31 frames per changed sentence on average (1.3 s; maximum 91).
- **Revision 3 (second review, 2026-12-31):**
  - the store guard closes the fresh baseline read's prefix in stage A and before stage A's go;
  - v7 composes the audited medoid in every draw;
  - `plan`, `preflight` and `run-draw` refuse before declaration and check RC0's pins and the avatar digest, and the measurement's
    reader refuses v7;
  - a reproduction or environment miss refuses the pod (status 5, recorded, re-run elsewhere), and void is kept for control misses
    after v7's readings;
  - the control checks the plan by SHA-256, and FLEURS is not read for v7.
  - Mutation run on the review's mutant list plus 9 new mutants and 2 new audit mutants: 50 of 51 killed. The survivor is an equivalent
    mutant: the declaration-line check is also made inside `check_declared`.
- **The measurement pod's failure and the CPU compose check (2026-12-31).** The pod at `03c5681` stopped composing v6 on a changed dev
  sentence with no v6 word. FL0.1 stores those as the blank at their frames, and the read now does the same (tested). A local CPU check
  of dev draw 221 (`dm_v7_read.py --stage A compose-check`, no reader; `reports/dm_v7_compose_check_draw221.json`) found two more
  faults on v7's path:
  - the MediaPipe exemplars' channel layouts do not join the generator's (174 of 180 failed);
  - FL0.1's freeze copied untracked frames (4 failed).
  Both are fixed by `rc_dm_bank.conform_exemplars` (the declared layout adapter plus a nearest-frame hold), also used by `rc_translate`.
  The check now gives 180 changed (2 with an empty v6), 32 sampled from 32 episodes, 0 v6 digest misses, and v7 composed on all 180
  at the plan's frames.
- **Re-review at 588c8ba (2026-12-31).**
  - The engaged auditor set is committed before any sheet is returned: `dm_bank_audit.ENGAGED_AUDITORS = ("R01",)`, and `apply` refuses
    any other list.
  - The exemplars are conformed against a fixed, pinned template (`rc_dm_bank.GENERATOR_LAYOUT`, checked identical on 30 of 30 cached
    generator states). That makes `rc_translate`'s v7 path equal to the read's, including sentences whose v6 has no word, and the read
    refuses a generator state off that layout.
  - New tests cover the Declared line even when the hash check passes, the plan's pin check, run-draw's plan rule, preflight's plan
    identity, a joint never tracked, and one auditor per sheet.
- **What the audit's Q2 shows.** The audit renders are of the medoids **before** the conform and the hold: `render_avatar.py` treats
  untracked joints its own way. Q2 (the avatar) therefore describes those renders, not v7's composed form, and it stays report only.
  - The hold changes 29 of the 100 audited medoids: W008, W011, W012, W015, W021, W022, W024, W028, W032, W036, W037, W038, W039,
    W041, W043, W044, W046, W050, W052, W062, W065, W066, W068, W069, W074, W086, W088, W094 and W097. That is 2,043 joint-frames in
    all, almost all the non-dominant hand's fingers and wrist lost by the tracker.
  - Of the four whose avatar renders failed the arm check, only **W046** (*medal*) is among them.
  - Q1 judges the recording, which the hold does not touch.
- **Before declaration:** the audit and its addendum (`dm_bank_audit.py apply` gives the audited index's SHA-256); the GPU
  reproduction measurement on dev draw 221 (`DM_PHASE=measure`, one L40S, about $1–2), which sets the beam criteria; the dev dry run;
  and review.

## 4. Tests

`tests/test_dm_bank.py` (68 tests). Before the review: the guarded source, clip-SRT pairing, the bank-dev split and its pin, DTW, the
spotter, positives and negatives, z-scoring, the joint assignment, physical checks, the gate, thresholds refused from evaluation or
bank-train episodes, a leak-check hit blocking the entry, the entry format, the fill, the lemma rule, candidate v7, no instrument in any
stage, and the S2b -> S3 plumbing end to end on synthetic states. Added in phase 1 (S1): `Source.get`'s SHA check and unlisted keys, the
manifest pins, the EXPECTED counts, the plan SHA, the raw-window rule, the smoke verdict and a failed smoke stopping the job, resume from
landmarks without re-extraction, per-item errors recorded, write-once conflicts and SHA mismatches never swallowed. Added in phase 2:
selection/held-out disjointness (the prototype from the selection half only), noise at chance on the held-out half over 12 seeds, the keyed
split, `recut` (exact cases, shifts at both ends, short clips), a planted 12-frame sign found at median IoU >= 0.5, the per-band
thresholds (null quantiles, no bounds without nulls, refusals), the banded gate, the core fraction at every realistic length (and both the
old rounding and a frame-boundary fraction are caught), the private leak record bound to its gate, Ben's CSV rows skipped at the join
(a malformed row of his would raise if read), load_split and assign refusing other splits, guest clips left out, size-matched nulls, the
lemma plan's default pin, exemplars outside the bank prefix refused, the v7 switch needing every pin, the v7 base being the pinned v6,
`finger_flexion` on unavailable frames, and the import closure over every import in each stage file, function-level ones included
(`train_text_to_motion` never loaded).

Full suite under `-W error` (before phase 1): 11,040 passed, 6 skipped, 3 xfailed, 1 failed (the static DailyMoth guard, fixed in
d122877). After phase 2 (759c560): **11,066 passed, 6 skipped, 3 xfailed, 0 failed**. The throughput fix (3652247) touched only the bank's
scripts, launchers and tests; those test files were rerun under `-W error` and pass.

## 5. Open risks

1. **Tier B specificity.** On ASLLRP the held-out AUC is at chance and precision at IoU 0.5 is 0.18 (0.33 on content glosses), against
   v3d's 0.47. Section 3 proposes a bank-dev go/no-go for Tier B and Tier A for every labelled word.
2. **Tier A reach.** Only 136 of the 1,423 new bankable lemmas have a v3d label.
3. **Dominant hand.** Per clip it flips; the corpus-level choice assumes one host; guest clips are now left out.
4. **Fallback clips** (792, 4% of rows) come from 224x224 crops with fewer solved forearms.
5. **Thresholds from a null.** The bounds come from random positive sets on bank-dev, not from labels. They control false entries, not
   yield; the fluent-signer audit of the top 100 words stays a precondition of any adoption read.
6. **Physical rules** (fingerspelling, point) are geometric constants fixed in code, not fitted on real spans.
7. **Single host**, licence (CC BY-NC 4.0), flattery through any DailyMoth-trained reader: as in the design, section 5. Candidate v7 stays
   opt-in and off.
8. `scripts/dm_bank_coverage.py` (design branch) still checks the pre-S0 count; report-only, not used by the bank.

## 6. Pod plan and cost (not launched; Runpod cpu5c 32 vCPU / 64 GB at $0.035 per vCPU-hour = $1.12/h; $6/h cap, CPU pods <= $2/h)

| Step | Where | Command | Time | Cost |
|---|---|---|---|---|
| S1 plan | Mac | `dm_bank_extract.py plan --store r2 --upload` (SHA-256 `4461ad00ab2d6582161122dbecdd72b63fedb1b3f949c6ad561b50025accca4d`) | 1 min | 0 |
| S1 extraction | 2 x cpu5c-32 (28 workers each), $2.24/h together | `COMMIT=<40-hex> PLAN_SHA=<sha> SHARD=k SHARDS=2 bash runpod/fleet/dm_bank_s1_launch.sh` for k = 0, 1 (smoke first: 4 episodes x 8 items, thresholds above) | 3.85 M frames at 12-15 frames/s per worker: 1.3-1.7 h each (the Mac ran the real path at 30 frames/s per process) | $3.0-4.5 |
| S1 merge | Mac | `dm_bank_extract.py merge --plan-sha256 <sha> --shards 2` (`DONE.json`, counts) | 10 min | 0 |
| Lemma plan | Mac | `dm_bank_spot.py lemmas --upload` (816 bank-dev lemmas, 2,184 bank-train) | 1 min | 0 |
| S2b | 1 x cpu5c-32, $1.12/h | `COMMIT=<40-hex> PLAN_SHA=<sha> LEMMAS_SHA=<sha> bash runpod/fleet/dm_bank_s2_launch.sh`: features (smoke: first episode), bank-dev spot with 40 size-matched nulls per band (smoke: 8 lemmas first), bank-train spot. Blocked until the S2 re-review; the bank-dev part first is proposed in section 3 | features ~15 min; ~3,300 spots x ~6-10 s (2.7 s per ASLLRP gloss on the Mac; clips about 2x longer) / 28 workers ~20 min | $0.7-1 |
| S2a Tier A (optional, word bank v1 with its audited fixes; not built here) | 1 x L40S | word bank v1's job on DailyMoth bank-train | 1-1.5 h | $1-2 |
| Assign, thresholds, gate | Mac | `dm_bank_spot.py assign --lemmas-sha256 <sha> [--tier-a]`, `dm_bank_build.py fit-thresholds`, `gate` | < 30 min | 0 |
| Leak check | Mac only | `dm_bank_build.py leak-check --secret-file <path>` | minutes | 0 |
| Build | Mac | `dm_bank_build.py build` | < 30 min | 0 |

Total before any read: about **$4-5.5** for S1 and S2b ($5-7.5 with Tier A), peak $2.24/h. Every stage is write-once and resumable. Nothing
here declares a read; pinning `DM_INDEX_SHA256`, a rule and a verdict is what would switch candidate v7 on.

## 7. Runbook after S1 (2026-12-31)

Run from a checkout of the launch commit, with the R2 environment loaded (`set -a; source ./.env.r2.local; set +a`). `COMMIT` is the
40-hex commit to bundle: 2059fa1017006079675ed4c991a00327c3d50cbe (the declaring commit) or any later commit of this branch that keeps
the declared bytes of `reports/dm_bank_tierb_rule.md` (sha 1231d0f2...) and `reports/dm_tier_a_gate_amendment.md` (sha 4348aa22...):
`spot`, `decide-tierb` and Tier A `validate` refuse any other bytes. Steps 1-8 behave the same at 2059fa1 and at bb2a4f9; **step 9
needs bb2a4f9 or later** (the assignment's `--tierb-decision-sha256`, so a dropped Tier B assigns Tier A's spans only). S1 plan: `P=4461ad00ab2d6582161122dbecdd72b63fedb1b3f949c6ad561b50025accca4d`.

1. **S1 merge** (after both shards): `python scripts/dm_bank_extract.py merge --store r2 --plan-sha256 $P --shards 2` (DONE.json).
2. **Lemma plan** (Mac; deterministic from S0's captions, computed 2026-12-31: `L=3c8075997c316d86bfe2d61f238447ff7a6fa63453312bbacbe52a286f5d3fad`;
   816 bank-dev lemmas, 2,184 bank-train): `python scripts/dm_bank_spot.py lemmas --store r2 --upload`. It must print sha256 $L.
3. **S2b on bank-dev**: done at bb3e46e (section 3d).
4. **Thresholds**: done, `T=20501d55c22ef842d52d86e1f227d875eb220c59553a5fbc34663d79f910e944`.
5. **Tier B verdict**: done, keep, `V=34d14d0dc64f0d7cc8097faccbd31b79da3391a3c763b6810db8523fbc74a91c`.
6. **Tier A plan**: not needed (section 3c: the validation chose no gate; Tier A does not run).
7. **Tier A run**: not run (it refuses without a chosen gate).
8. **Bank-train spot**: done at 79c94a7 (section 3e). Command used (1 x cpu5c-32, 16 workers; smoke of 8 lemmas with the memory check):
   `PHASE=bank-train COMMIT=<40-hex, this commit or later> PLAN_SHA=$P LEMMAS_SHA=$L TIERB_SHA=$V bash runpod/fleet/dm_bank_s2_launch.sh`.
9. **Assignment**: done (section 3e). Command: `python scripts/dm_bank_spot.py assign --store r2 --split bank-train --shards 1
   --lemmas-sha256 $L --tierb-decision-sha256 $V --tier-a-absent-validation-sha256 5f48838b50c77711b1bb53b5fd681d3e06aa843a21521504d95cac818704264c`
   (Tier B only; with Tier A it would be `--tier-a-sha256 $TA`). If step 5 dropped Tier B, the assignment refuses with "no bank".
10. **Gate, leak check, build**: done (section 3e: G d6b0d240..., K af785489..., index 8e8a7c0f...). Commands: `python scripts/dm_bank_build.py gate --store r2 --thresholds-sha256 $T --tierb-decision-sha256 $V
    --shards 1` → `G`; `python scripts/dm_bank_build.py leak-check --store r2 --gate-sha256 $G --secret-file <path>` → `K`;
    `python scripts/dm_bank_build.py build --store r2 --gate-sha256 $G --leak-sha256 $K` → `index.json` sha (candidate v7's
    `DM_INDEX_SHA256`, pinned only after a declared read).
