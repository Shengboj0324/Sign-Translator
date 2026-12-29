# DRAFT, not declared: selection rule for the fresh held-out sets `dm70-fresh-v1` and `fleurs-devtest-fresh-v1`

**Status: DRAFT.**
- Not declared, not reviewed, nothing built.
- No instrument has read, and none may read, any sentence of these sets before declaration.
- Code: `scripts/dm70_fresh_set.py` (tests `tests/test_dm70_fresh_set.py`).
- Plan: `reports/research/fresh_eval_set_plan.md` §4.

**What this rule governs:**
- which sentences the sets hold;
- how they are drawn;
- what they must be disjoint from.

It does not decide any lever. Each later read declares its own question, margins and bootstrap against these pinned sets.

## 1. Sources

| Set | Source | Licence | Role |
|---|---|---|---|
| `dm70-fresh-v1-test` | DailyMoth-70h `test` manifest (Meta SSVP-SLT), unblurred clips | CC BY-NC 4.0, evaluation only | declared-read pool, 2,000 |
| `dm70-fresh-v1-dev` | DailyMoth-70h `val` manifest | CC BY-NC 4.0, evaluation only | development pool (lever work, probes), ≤ 1,000 |
| `fleurs-devtest-fresh-v1` | FLEURS-ASL devtest (`fleurs-asl-v1/metadata.json`, `d9eeeffa…`) | CC BY-SA 4.0, evaluation only | **report-only** unseen-signer stratum (coordinator, 2026-12-28) |

**Never used:**
- DailyMoth-70h `train` (not stored);
- FLEURS-ASL and FLORES dev (read);
- the 614 FLORES devtest texts of the G4 manifest (read by instrument v2: `reports/errata_flores_devtest_wording.md`).

**Store:**
- **Canonical for val and test: `acquisition/2026-10-17-v1/dailymoth-70h-v1/`.**
  - `MANIFEST.json` sha256 `3e5136e0a1c8712f69b7a3b9b1d8c4bb46bb75f7e2b38692205124e52a27608f`, written last on 2026-12-29.
  - It lists 6,980 objects: 2,789 val and 4,185 test clips (per-clip SHA-256 and size), 5 manifest TSVs and the manifests
    archive.
  - Both archive MD5s match the README. `verify` found 0 bad objects. No train clip is stored (41,412 train members were
    streamed through and discarded).
  - The builder reads the split TSVs only through this MANIFEST's per-object SHA-256
    (`manifests/dailymoth-70h/manifests/{val,test}.tsv`).
- **The full mirror `acquisition/2026-12-29-v1/dailymoth-70h-full/` (job `dm70-full`) overlaps it completely and is not
  canonical for evaluation.**
  - It stores the same archives whole: `manifests.tar.gz` and `unblurred_clips.tar.gz`, with the same MD5s, plus
    `raw_videos.tar.gz`.
  - So it **contains every val and test clip**, and in `raw_videos` **the full source video of all 278 evaluation episodes**.
  - Evaluation reads use only the canonical prefix.
- **Training use of DailyMoth (any prefix)** must go through the training-use rule in `signtranslator/data/dailymoth.py`
  (branch `data-needs-sources`, commit e8a6916, tests `tests/test_dailymoth_training_use.py`). It does three things:
  - `training_clips` drops every train clip whose episode, or broadcast day, is one of the 278 val/test episodes. That keeps
    20,491 of 41,412 train clips (35.59 h).
  - `assert_training_safe` refuses any training list that holds one.
  - `check_expected` stops a builder whose manifests differ.
- **Not yet covered by that module: `raw_videos.tar.gz`.** Raw videos are whole episodes, and their names carry no clip index.
  - A builder of raw-video segments must drop the raw video of every evaluation episode or day, and every segment cut from
    one.
  - The module's `episode_of` refuses a name without `-`. A raw-video builder therefore fails closed until a raw-video
    function and test are added; that is recorded for the data-needs branch.
- The sets are written once to `acquisition/2026-10-17-v1/youtube-asl-v1/round20/dm70-fresh-v1/inputs/<set>.json`, and
  their SHA-256 values are pinned here before declaration: **PENDING**.

## 2. Clip names, source videos and dates (fixed 2026-12-28 from the stored manifest names; no caption read by any model)

**The stored archive.**
- `manifests.tar.gz` holds `dailymoth-70h/manifests/{manifest,srt_data,train,val,test}.tsv`.
- The split files have **no header** and three columns: `video_name`, `duration` and `caption`.
- `manifest.tsv` holds all clips with that header.
- `srt_data.tsv` holds `video_name, start, end, caption` per source video.

**Clip names** have the form `<7-digit global index>-<source video>.mp4`, for example `0000006-2022.6.14.mp4`.
- The source video is the episode's posting date `Y.M.D`, with an optional segment suffix such as `_d`, `_top` or
  `_political`.
- `SOURCE_VIDEO_RE = ^\d{7}-(?P<video>\d{4}\.\d{1,2}\.\d{1,2}(?:_[A-Za-z0-9]+)*)\.mp4$`
- `DATE_RE = ^(?P<y>\d{4})\.(?P<m>\d{1,2})\.(?P<d>\d{1,2})(?:_|$)`

**Measured on the stored names:**

| Split | Clips | Source videos | Dates | Clips per video |
|---|---:|---:|---|---|
| val | 2,789 | 278 | 2022-02-01 to 2023-04-27 | median 10, max 19 |
| test | 4,185 | the same 278 | 2022-02-01 to 2023-04-27 | median 15, max 29 |
| train | 41,412 | 496 | 2021-01-04 to 2023-04-27 | holds the 278 too |

- Every val/test name matches the pattern.
- Val and test share no clip but share every video. The set builder treats them as one video population: dev and test are
  **caption-disjoint, not video-disjoint**.
- Before exclusions, the cap that supplies 2,000 test clips is **k = 8** per video; for 1,000 dev clips it is k = 4.

**Caption fragments: decided by the coordinator on 2026-12-28 (option A, plus a report-only stratum).**
- DM70 clips are SRT caption segments, so most are fragments of a sentence.
- Only **642 of 4,185 test** captions (450 of 2,789 val) are complete sentences by the rule below. Fragments cannot be
  rejoined from val and test, because neighbouring segments fall in train.
- **Decision set (`natural`):** every eligible caption, fragments included, as in the OpenASL reads. The draw is §5's 2,000
  test clips (k = 8 before exclusions). Every declared decision on these sets is made on `natural`.
- **Report-only stratum (`complete_sentence`):** the drawn records whose caption is a complete sentence. The code applies
  `complete_sentence`:
  - an optional opening quote or bracket, then a capital letter or digit;
  - at the end, `.`, `!` or `?`, optionally followed by a closing quote or bracket.

  This is a **flag on the drawn records**, not a second draw: it changes no draw, and no decision rests on it. Its size is
  roughly 15% of the set, about 300 test clips, counted and stored with the set.

**Val and test are caption-disjoint, not episode-disjoint.** They share all 278 episodes.
- **`dm70-fresh-v1-dev` (val) is a development pool only.** Levers may be explored, debugged and probed on it.
- **Nothing read on test may be tuned on val.** The following are fixed without reference to any val read: margins,
  thresholds, lever settings, k, filters, and the choice between arms or variants. The one exception is a read rule that
  declares in advance a development step on val whose outcome is then frozen before the test read; that rule must disclose
  that dev and test share episodes.
- A result on val is never reported as held-out evidence.

## 3. Eligibility (`eligible`, in this order; text and manifest metadata only)

1. non-empty caption;
2. one row per normalised text (`round20_lib.text_key`), the first in manifest order;
3. **not excluded** (§4): neither exact nor near any excluded text;
4. 3–40 tokens;
5. clip length 1.0–20.0 s (`duration`, or `end_time − start_time`).

Every reason is counted and stored with the set.

## 4. Exclusions (`exclusions`, `NearIndex`): exact, one token edit (both ≥ 4 tokens), or word 5-gram Jaccard ≥ 0.8

**Text sources, each pinned by SHA-256 in the code:**
- r10, r14b and r19. r10 holds every How2Sign record of every partition, so D20, C20, the reserve, the 1,000 and the 300 are
  covered **without opening the reserve**.
- The UWB YouTube-ASL translations: instrument v1's pretraining text.
- All of OpenASL v1.0.
- The ASL STEM Wiki manifest.
- The G4 manifest.
- FLORES dev and devtest. These apply to DM70; the FLEURS stratum uses every source except FLORES devtest, since these are
  its own texts.
- The ASLLRP English pairs.

**Every set an earlier declared read used:**
- D20, C20 and the rater draw, opened for texts only, hashed and never printed;
- the stacked set; the modality set; the timed natural and changed sets; T* natural, changed and capped;
- the meaning pack's natural, changed, names and clock strata;
- the lexical-miss set; the L-confirm set.

`tests/test_dm70_fresh_set.py` checks that these pins equal the ones those reads hold.

Near-duplicates are **dropped**, not just reported.

## 5. Draw (`choose_k`, `draw`)

- **Test:**
  - order the eligible rows by SHA-256(`dm70-fresh-v1|` + clip name);
  - take at most **k** per source video, the first **2,000**;
  - k is the smallest value from 1 to 20 whose cap supplies 2,000, computed from per-video eligible counts alone;
  - if none does, take every eligible row at k = 20, and the shortfall is stated.
- **Dev:** the same with salt `dm70-fresh-v1|dev`, at most 1,000, on `val` (k = 4 before exclusions). A development pool only
  (§2).
- **Complete-sentence stratum:** not drawn. It is the flagged subset of each drawn set, report only (§2).
- **FLEURS stratum:** every eligible devtest clip, ordered by SHA-256(`fleurs-devtest-fresh-v1|` + example id). Expected 332
  texts / 448 clips; the set records whether that held. Not capped: units are interpreter and document clusters.

## 6. Video and signer checks (`video_checks`; the build refuses on any failure)

- Every drawn DM70 clip's source video is posted on or after **2022-02-01**. Every YouTube video the project trained on was
  uploaded on or before 2022-01-05; the dates of all 2,922 stored records were checked on 2026-12-28.
- A source id with the shape of a YouTube id must be in none of these: YouTube-ASL's ID list, YouTube-SL-25's metadata,
  OpenASL's `yid`s, or the `video_id`s of r10, r14b and r19.
- **Signers:** DM70 is marked `seen_signer: true`. Its host appears in 182 Daily Moth videos of the generator's data
  (2015-12 to 2021-07) and in v1's UWB pretraining. No DM70 result may be reported as an unseen-signer result. FLEURS is
  `seen_signer: false`.

## 7. Quality filter (after extraction, before any read)

- A drawn clip whose extracted states have hand presence < 0.5 is refused. It is replaced by the next clip in the same
  hashed order under the same cap (`draw(..., refused=...)`).
- The extraction uses the YouTube monocular recipe with its pins.
- Refusals and replacements are counted and stored, and the final set is pinned after this step.
- **No instrument output enters the filter.**

## 8. The store guard (`GuardedStore`)

- **Reads allowed:** the pinned sources, the DM70 manifests and `MANIFEST.json`, the FLEURS metadata, and this prefix.
- **Reads refused:** any key naming a reserve, How2Sign test or c00; every clip, state, draw, cache, consensus, log and
  verdict of any read.
- **Writes:** only under this prefix, write-once.

## 9. Limits, stated before any read

- **DM70:**
  - one news programme (one host, some guests);
  - a seen signer;
  - the same register as OpenASL;
  - pretrained text components may have seen similar news text;
  - clustered by video, so later reads bootstrap over videos.
- **FLEURS stratum:**
  - small;
  - out of domain (Wikinews, Wikivoyage, Wikibooks; median ~25 tokens);
  - fingerspelling-heavy;
  - report only.
- The fingerspelling grader has read FLEURS letter landmarks; no meaning instrument has read these texts.

## 10. Before declaration (checklist)

1. DM70 `MANIFEST.json` stored and verified; its SHA pinned in §1 and the code.
2. `SOURCE_VIDEO_RE` and `DATE_RE` are fixed, and the fragment question is decided: option A plus a report-only
   complete-sentence stratum (§2).
3. Dry build: counts only, sets not uploaded.
4. Independent review of this rule, the code and the counts.
5. Extraction and quality filter (§7).
6. Sets uploaded write-once, SHAs pinned.
7. Declaration commit.
