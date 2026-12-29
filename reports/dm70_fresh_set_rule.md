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
- DM70 sits under `acquisition/2026-10-17-v1/dailymoth-70h-v1/`. `MANIFEST.json` is pinned here once acquired:
  **PENDING**.
- The sets are written once to `acquisition/2026-10-17-v1/youtube-asl-v1/round20/dm70-fresh-v1/inputs/<set>.json`, and
  their SHA-256 values are pinned here before declaration: **PENDING**.

## 2. Fixed before the build, from the stored manifests only (PENDING)

Both items are fixed from clip and video **names** alone, recorded here with the commit that fixes them, before `build`
runs. Until then `build` refuses.

1. **`SOURCE_VIDEO_RE`:** the clip-name pattern whose `video` group names the clip's source video, as in the manifests
   and the segment-timestamp file.
2. **`DATE_RE` (or a pinned name-to-date table from the manifests archive):** each source video's posting date.

If the stored manifests do not identify a posting date for every val/test source video, the set is **not built**. The
plan's date argument (paper: val/test videos posted after January 2022) is then put to the coordinator. It is not assumed.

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
- **Dev:** the same with salt `dm70-fresh-v1|dev`, at most 1,000, on `val`.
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
2. `SOURCE_VIDEO_RE` and `DATE_RE` fixed from names (§2).
3. Dry build: counts only, sets not uploaded.
4. Independent review of this rule, the code and the counts.
5. Extraction and quality filter (§7).
6. Sets uploaded write-once, SHAs pinned.
7. Declaration commit.
