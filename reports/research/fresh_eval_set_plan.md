# A fresh held-out evaluation source: inventory, candidates and build plan (2026-12-28)

**Status: plan only.** Nothing was downloaded, extracted, trained or read by any instrument. Every figure below comes from
repository files, R2 listings and dataset metadata (counts only). How2Sign test, c00, C20, the reserve and the rater draw were
not opened. FLORES devtest and FLEURS-ASL texts were counted but not printed or read by any model.

**Update (2026-12-28, coordinator decisions).**
- **DailyMoth-70h val/test:** acquisition approved, relayed by the coordinator. The job is built:
  - `scripts/acquire_dm70.py` and `runpod/fleet/acquire_dm70.sh`;
  - target `acquisition/2026-10-17-v1/dailymoth-70h-v1/`, write-once, `MANIFEST.json` last.
  - **Not launched yet.** Two open points:
    - `https://dl.fbaipublicfiles.com/robots.txt` reads "User-agent: * / Disallow: /". The publisher's README and download
      script point users to these exact files. The job fetches two named files once and crawls nothing, but the robots
      question needs an explicit decision.
    - The owner's go must reach this job directly.
- **FLEURS-ASL devtest:** adopted as a report-only unseen-signer stratum (332 texts).
- **STEM Wiki:** not now. **YouTube-SL-25:** deferred.
- **Erratum:** `reports/errata_flores_devtest_wording.md`.
- **Selection rule DRAFT:** `reports/dm70_fresh_set_rule.md`; code `scripts/dm70_fresh_set.py`.

**Update (2026-12-29, after review 1 of the rule).** The claim the DM70 sets support is: fresh text; fresh videos posted after
every current training video; a seen host; dev and test disjoint by ISO week.
- Dev and test are now split by hashed ISO week (review 2), not by the publisher's val/test labels, which share all 278 episodes.
- All DailyMoth train captions are excluded.
- C20 and the rater draw are matched only through keyed-hash copies.

See the rule draft for the details.

## 0. Summary

- **The OpenASL pool is out of fresh videos, not out of captions.** About 14,500 eligible OpenASL captions are still unread,
  but all of them sit in the ~806 videos the lexical-miss and L-confirm reads already sampled. Another draw from it would be
  "fresh captions, same videos" again.
- **How2Sign has nothing left.** Val (c01/c03/c05) is fully used, by D20, C20, the reserve, the rater draw, the 1,000 and the
  300, and v1's fine-tuning lists hold most of it. Train (c02/c04) trained the models. Test and c00 are never read.
- **Recommended primary source: DailyMoth-70h val + test** (Meta SSVP-SLT; CC BY-NC 4.0; 2,789 + 4,185 clips; video and
  English text).
  - Its val/test clips come only from videos posted after January 2022. Every YouTube video the project trained on was
    uploaded on or before 2022-01-05 (checked on all 2,922 stored video records).
  - It is the same news register as the OpenASL reads, so it keeps continuity with them.
  - It is a public download with no sign-in and no terms page, but it is **not in R2**. The download (about 5.2 GB of clips and
    3.8 MB of manifests) waits for the owner's go.
  - **Limitation:** the main signer, The Daily Moth's host, is a seen signer. The channel has 182 videos in the generator's
    YouTube data and is in instrument v1's UWB pretraining. So it supports "fresh text, fresh videos", not "unseen signers".
- **Recommended second source: FLEURS-ASL devtest**, as an **unseen-signer stratum** (5 Certified Deaf Interpreters who are
  in no training set).
  - It is already in R2 (CC BY-SA 4.0).
  - It is small: 332 texts (448 signer clips) that no meaning instrument has read, or 845 texts if the 614 that instrument
    v2's G4 gate read are allowed.
  - It spends the FLORES devtest split, which earlier rules held back. That is an **owner decision**.
- **A hygiene correction found while counting.** `reports/stacked_read_rule.md` §3 and `reports/modality_read_rule.md` §2 say
  that FLORES devtest is "held back / never read by an instrument". That is not exact.
  - The cross-domain manifest that instrument v2's G4 gate read (`2m-flores-asl-v1/manifest.json`, `cd78068d…`, 1,253
    records) holds **639 dev and 614 devtest** clips.
  - G4 ran with no `--flores-clips` limit (`runpod/fleet/state_back_translator.sh` line 116), so it read all of them as real,
    blank and mismatched.
  - Instrument **v1** has not read devtest, and no generated form has been read on it. Only 398 devtest texts are untouched
    by every meaning instrument.
  - The existing exclusions are not weakened, because every read already excludes all devtest texts. Only the wording is
    wrong.
- **A large unseen-signer option, blocked on a consent ruling: ASL STEM Wiki outside v2's manifest.** 20,258 texts, 15,263
  of them 3–40 tokens, from 37 interpreters that v1 and the generator never saw. It is already in R2. The owner's
  2026-10-30 note limits it to "recognition/translation instruments only, never the generator". Whether generating from its
  English for an evaluation fits that consent is the **owner's ruling**.
- **Cost of building the set:** under $10 of compute and about 1–1.5 days including review. The declared reads themselves
  cost what earlier reads did (about $130–195 for 32 draws on ~2,400 sentences).

## 1. Inventory: every sentence set a declared read has used, and what remains

### 1.1 How2Sign (val signer groups c01/c03/c05; train c02/c04; test and c00 forbidden)

| Set | Size | Pin / source | Status |
|---|---:|---|---|
| The 300 | 300 | rounds 14–15 | read many times; v1-read |
| The 1,000 | 1,000 | rounds 14–20 (Phase B) | read many times; "never used for selection", now not counted |
| D20 (development) | 500 | `round20/d20.json`, `d311703b…` (`vocab_gate.D20`) | the standing development set (W3, W5, tok-rt, a10, comp-a and more) |
| D20 pilot (rater pilot) | 60 of D20 | `draw.json` `pilot` | rater pilot |
| C20 (confirmation) | 1,000 | `round20/c20.json`, `24ac16f2…` | **spent**: read once 2026-10-31, BLEU 2.400, M1 not met |
| Rater draw | 260 | `rater-read-1/.../index.json`, `1fec2287…` | never rendered or shown publicly; not read here |
| Reserve | ≤ 562 | never opened (stores refuse any key naming a reserve) | **unread; kept for one final fresh claim** |
| Other val rows | ~1,000 | r10 val records | the docs say no row is instrument-fresh outside D20, the rater draw, C20 and the reserve |
| How2Sign test / `heldout_official` / c00 (signer 9) | 3,111 | — | **never read** (forbidden) |
| How2Sign train c02/c04 | 18,289 texts | r10 | training text for v1, its parent and the generator |

Contamination already on record (`docs/NEXT_PHASE_PLAN.md`):
- v1's fine-tuning lists hold 234 of D20's clips and 455 of C20's.
- The withdrawn NMM measurement read the head and brow motion of 1,834 validation-signer clips, a superset of the reserve,
  but no score.

### 1.2 OpenASL v1.0 captions (text only, CC BY-NC-ND 4.0; `openasl-v1.0.tsv`, `e7e1559b…`)

Eligibility, used by every read: drop the 71,289 rows in YouTube-ASL or project videos, drop repeated or excluded texts, keep
3–40 tokens.

| Read | Set name | Sentences | Per video | SHA-256 |
|---|---|---:|---:|---|
| Modality read | `openasl-modal-unread` | 600 | 2 | `e1d6c3a8…` |
| Timed read, natural / changed | `openasl-unread-pool` | 800 / 370 | 2 | `790dc77d…` / `8620e222…` |
| T* read, natural / changed / capped | `openasl-unread-pool-2` | 800 / 300 / 100 | 2 | `6c94f800…` / `ce33751d…` / `3344a1fb…` |
| Meaning pack: natural / changed / names / clock | `openasl-unread-pool-3` | 800 / 831 / 150 / 22 | 2 | `abbb5511…` / `600f175b…` / `11fa2a4f…` / `56db9a10…` |
| Lexical-miss read | `openasl-unread-pool-4` | 2,400 | 3 | `91267fa2…` |
| L-confirm read | `openasl-unread-pool-5` | 2,216 | 3 | `f0b43dab…` |

**What remains:**
- At L-confirm's dry run the pool held 16,760 eligible captions. After its 2,216, about **14,500 unread captions** remain.
- Every one of them is in a video an earlier read already sampled: L-confirm took every video the remainder had, 806 of
  them, and 793 of those were shared with the lexical-miss read.
- So no fresh *videos* remain in OpenASL outside YouTube-ASL.
- OpenASL inside YouTube-ASL is excluded for good. Instrument v1 was pretrained on the UWB YouTube-ASL keypoints with their
  English (323,978 clips), and YouTube captions trained the generator.

### 1.3 FLORES-200 (2M-Flores-ASL video, Meta, CC BY-SA 4.0; FLEURS-ASL video, Google, CC BY-SA 4.0)

| Split | Texts | Read by | Remaining |
|---|---:|---|---|
| dev | 997 unique (999 rows) | 638 by instrument v2's G4 gate (real, blank, mismatched); 359 by the stacked read (`ffc1449c…`; generated forms, v1) | **none** |
| devtest | 1,012 unique (1,016 rows) | **614 by instrument v2's G4 gate** (see §0); fingerspelling L1 read letter landmarks of some 2M-Flores and all FLEURS clips (letters only) | **398 untouched by any meaning instrument**; all 1,012 untouched by v1 and by any generated read |

### 1.4 Other sentence sources already in the project

| Source | Status |
|---|---|
| YouTube-ASL (11,096 IDs; 2,922 extracted videos, 868 channels, uploads 2008-11 to 2022-01-05) | generator training; v1 pretraining (UWB); excluded |
| ASL STEM Wiki | instrument v2 trained on 33,274 manifest clips; 7,070 hold-out clips (P1, P2, P5, P10) reported by v2; v1 and the generator never saw it; every manifest text is already excluded from later reads |
| ASLLRP DAI 2 (2,407 utterances) | train 1,655 and val 413 (Jonathan) used for plans and segments; **test 339 (signer Ben) appears unread** |
| How2Sign-derived (SignAvatars) | no new text |
| Fingerspelling sets (FSboard, asl-fingerspelling-2023, GX, Route A) | letters and phrases, not sentence translation |

## 2. Candidate sources

Licences were checked against each dataset's own text where it exists in R2 or on the publisher's page (§6).

| # | Source | Licence (plain) | Size usable for a fresh set | Signer overlap with training / v1 | Domain vs How2Sign / OpenASL | Extraction needed | In R2? | Verdict |
|---|---|---|---|---|---|---|---|---|
| A | **DailyMoth-70h val + test** (Meta SSVP-SLT, ACL 2024) | **CC BY-NC 4.0**: non-commercial; attribution; derived from "a license agreement with TheDailyMoth's host". Public download, no sign-in, no terms page. | 2,789 val + 4,185 test clips (4.0 h + 6.0 h); videos posted Feb 2022–Apr 2023 | **Host seen**: The Daily Moth has 182 videos (2015-12 to 2021-07) in the generator's YouTube data and is in v1's UWB pretraining. The paper lists 11 signers in the raw data (guests). Videos disjoint by date. | News, the same register as OpenASL (which drew on TheDailyMoth) | Monocular state extraction (YouTube recipe) on a CPU pod, only for the real anchor and quality filter | **No** (owner action: download) | **Primary** |
| B | **FLEURS-ASL devtest** (Google, NAACL 2025) | **CC BY-SA 4.0** (share-alike; evaluation only, never training) | 845 devtest texts (about 1,110 clips) with FLEURS video; **332 texts / 448 clips** outside G4 | **None**: 5 CDIs, in no training set; v1 never read FLORES devtest | Wikinews/voyage/books: long (median 25 tokens and ~20 s on the fresh part), fingerspelling-heavy (769 of 1,110 devtest clips) | MediaPipe Holistic landmarks exist (`fleurs-asl-v1/derived/holistic-v1/`); states need the monocular pipeline | **Yes** (`acquisition/2026-10-17-v1/fleurs-asl-v1/`, 495 videos, 26.6 GB) | **Second: unseen-signer stratum** |
| B′ | 2M-Flores-ASL devtest (Meta) | **CC BY-SA 4.0** | 398 texts outside G4 (382 with 3–40 tokens); one interpreter (4 rows by a second) | Interpreter unseen in training; 614 devtest clips of the same interpreter were read by v2 at G4 | as B | **Already extracted** (`2m-flores-asl/extract-v2/`, 3,048 devtest objects) | **Yes** | Optional second real reference for B's texts |
| C | **ASL STEM Wiki**, sentences outside v2's manifest | **Microsoft Research Licence**: non-commercial research only; **no distribution** of data or modifications; use "consistent with the consent"; no "material or substantial portion" in publications. Owner note (2026-10-30): instruments only, never the generator. | 20,258 texts not equal to any manifest text (15,263 with 3–40 tokens); 4,516 rows by v2's hold-out interpreters | Unseen by v1 and the generator; v2 trained on 33 of the 37 interpreters | STEM Wikipedia: technical, fingerspelling-heavy, long (median 29 tokens, ~25 s) | Monocular states from the zip (201 GB) on a pod; `extract-v1` covers manifest clips only | **Yes** (`acquisition/2026-10-30-v1/asl-stem-wiki/`) | **Blocked on a consent ruling**; the largest unseen-signer option |
| D | YouTube-SL-25 `ase` rows outside YouTube-ASL and OpenASL | ID list: licence **not stated**; videos and captions under YouTube ToS | 5,212 videos (the `youtube-extra-asl-queue.txt` holds these plus 906 OpenASL-only videos) | Refreshed with "newer videos from accepted channels", so mostly the same channels as YouTube-ASL; channel check needs metadata | Mixed vlogs and news | Video **and** captions from YouTube, or captions plus DWPose 2D from SignVerse-2M (CC BY-NC 4.0, 599 GB, no channel field) | Metadata only | **Not now**: the home route has been blocked since 2026-11-02 by a "Sign in to confirm you're not a bot" check; no circumvention |
| E | OpenASL remainder | CC BY-NC-ND 4.0 | ~14,500 captions, all in already-read videos | Mostly Sign1News, TheDailyMoth and NAD: seen | News | Text only | Yes (TSV) | Last resort only ("fresh captions, same videos") |
| F | ASLLRP DAI 2 test (signer Ben) | DAI terms: research and education; no redistribution; commercial use needs permission; citations required | 339 utterances, short | Signer unseen; ASLLRP train/val trained the planner and generator | Constructed grammar sentences | Already extracted | Yes | Too small; v1 reads real ASLLRP at BLEU 0, so no real anchor. Possible grammar probe only |
| G | 2M-Belebele-ASL questions and answers | CC BY-SA 4.0 (2M-Belebele) | Not released: the card says the ASL part is "currently preparing for download" (contact listed) | Meta interpreters | Reading comprehension | — | No | Watch only |
| H | How2Sign (any split), SignAvatars | CC BY-NC 4.0 / CC BY-NC-SA 4.0 | 0 fresh | — | — | — | Yes | **None left** |
| I | ASL Citizen, Sem-Lex, WLASL, MS-ASL, PopSign, ASLLVD | various | isolated signs, no sentences; ASL Citizen's consent covers recognition only | — | — | — | Yes | Not sentence sources |
| J | UWB YouTube-ASL keypoints / translations | CC BY 4.0 | all YouTube-ASL | **v1 pretrained on it** | — | — | Yes | Excluded: not fresh to v1 |

Notes on A:
- The repository's 2026-10-22 note (`docs/NEXT_PHASE_PLAN.md`, research result 3) says DailyMoth-70h "needs licence agreements,
  which only the owner can sign". The current release does not:
  - the README states "DailyMoth-70h is released under a CC-BY-NC 4.0 license";
  - `scripts/download_dm70.sh` fetches four archives from `dl.fbaipublicfiles.com` with no gate;
  - archive sizes (HEAD only): `unblurred_clips.tar.gz` 5,198,903,564 B, `manifests.tar.gz` 3,753,921 B, `raw_videos.tar.gz`
    23,804,661,159 B.
- Use the **unblurred** clips. The blurred set blurs faces, which would destroy the non-manual channel.
- The underlying agreement is between Meta and TheDailyMoth's host. Evaluation inside a non-commercial research build is
  within CC BY-NC. Like How2Sign and OpenASL, it **excludes the set from any commercial build's evidence**.

## 3. Recommendation

1. **Primary: DailyMoth-70h test as the new declared-read pool, with DailyMoth-70h val as its development pool.** This
   replaces the OpenASL series. It gives fresh videos and fresh captions in the same register, and the val pool lets levers
   be developed without touching the test pool. That is the role D20 plays for How2Sign.
2. **Second: an unseen-signer stratum from FLEURS-ASL devtest.**
   - Tier 1: the 332 texts / 448 clips untouched by any meaning instrument.
   - Tier 2 (report only): the 513 texts G4 read with v2.
   - 2M-Flores devtest extracts serve as a second real reference for the same texts.
   - This is the only ready source that speaks to the release bar's "unseen signers" item. It is too small to carry a
     2,000-sentence test alone and is out of domain, so it is a **stratum**, not the main pool.
3. **Owner rulings that could enlarge the unseen-signer side later:** ASL STEM Wiki (consent scope) and YouTube-SL-25 (a
   download route).

## 4. Build plan: `dm70-fresh-v1` (~2,000 test captions) and `fleurs-devtest-fresh-v1`

### 4.1 Steps

| # | Step | Where | Reads any instrument? | Cost / time |
|---|---|---|---|---|
| 0 | **Owner go** for the download (A), and the ruling on spending FLORES devtest (B) | chat | no | — |
| 1 | Acquire `manifests.tar.gz` and `unblurred_clips.tar.gz` to private R2 `acquisition/2026-12-xx-v1/dailymoth-70h/` with provenance (URL, SHA-256, size, licence text, CC BY-NC note); MD5s checked against the README | CPU pod (`acquire_url_to_store.py`) | no | < $1, < 1 h |
| 2 | **Declare the selection rule** (`reports/dm70_fresh_set_rule.md`) before any set is built: text from the manifest only, the order and caps below, the hygiene list, the expected counts as ranges | Mac | no | review ~0.5 day |
| 3 | Build the sets from manifests (text and metadata only), write-once to `round20/dm70-fresh-v1/inputs/{dev,test}-set.json`, pin the SHAs in code, prove disjointness on R2 (§4.3) | Mac | no | minutes |
| 4 | Extract states for the drawn clips only (YouTube monocular recipe, same pins); apply the extraction-quality filter, fixed in step 2, in hashed order | CPU pod | no (MediaPipe only) | ~3 h of test video plus ~2 h of dev ≈ 20–30 core-hours; < $3 |
| 5 | Same for FLEURS devtest tier 1 (448 clips, ~2.5 h) from R2 videos; 2M-Flores tier 1 already extracted | CPU pod | no | < $2 |
| 6 | Independent review of the rule, the code and the counts; the set rule is then frozen. Each later read declares its own lever rule against these pins | — | no | ~0.5 day |

**Total:** under $10, about 1–1.5 days including two reviews.

### 4.2 Selection rule (to declare in step 2, unchanged after any read)

- **Pool (test):** DailyMoth-70h `test` manifest rows. **Pool (dev):** `val` rows. Never `train`: it shares the post-2022
  videos with test and val.
- **Eligibility, in order, text and metadata only:**
  1. non-empty English;
  2. one row per normalised text (`round20_lib.text_key`), the first in manifest order;
  3. **text exclusions** (§4.3);
  4. 3–40 tokens (`compositional.normalise`, as OpenASL);
  5. clip length 1–20 s, taken from the manifest timestamps.
- **Order:** SHA-256(`dm70-fresh-v1|` + clip id). Take the first **2,000** for test, with at most **k clips per source
  video**.
  - k is fixed in the rule from the manifest's video count alone: the smallest k that supplies 2,000. It is expected to be
    about 8–15, because the post-January-2022 subset is a few hundred videos at most.
  - If no k ≤ 20 supplies 2,000, take every eligible clip at k = 20 and state the number.
- **Dev:** the same rule on `val`, salt `dm70-fresh-v1|dev`, at most 1,000.
- **Quality, after the draw and before any read:** a clip whose extraction has hand presence < 0.5 (the STEM and 2M-Flores
  manifest rule) is dropped and replaced by the next in order. The replacement count is reported.
- **Strata, fixed now:**
  - `natural`: all of the above;
  - `fleurs-unseen`: FLEURS-ASL devtest clips whose text is outside the G4 manifest, ordered by
    SHA-256(`fleurs-devtest-fresh-v1|` + example id);
  - an optional `fleurs-g4` tier, report only.
- **Units for every later read:** the two-way bootstrap over draws and **source videos**, as in the lexical-miss reads.
  FLEURS is clustered by interpreter and document.

### 4.3 Hygiene: disjointness checks (all on R2, counts only; the build refuses on any non-zero line)

**Text: exact normalised match, and near-duplicates.** Near means one token of edit distance at ≥ 4 tokens, as in L-confirm,
plus a MinHash Jaccard ≥ 0.8 on word 5-grams. The text is checked against:
- r10 (all How2Sign partitions: covers D20, C20, the reserve, the 1,000 and the 300 without opening the reserve), r14b and
  r19;
- the **UWB `YT.translations.all.json`**, which is v1's pretraining text;
- the full OpenASL TSV;
- the ASL STEM manifest;
- the G4 manifest;
- FLORES dev and devtest (for the DM70 set);
- the ASLLRP English pairs;
- every read-set pin of §1, plus the rater export.

Exact matches are dropped. Near-duplicates are dropped too, unlike L-confirm's report-only treatment, because this set has to
be clean for "fresh text" claims.

**Video:**
- every DM70 source video must have a posting date ≥ 2022-02-01, from the manifest or its file names;
- if the manifests carry YouTube IDs, none may appear in YouTube-ASL's ID list, the YouTube-SL-25 metadata, OpenASL's
  `yid`s, or the `video_id`s of r10, r14b and r19;
- the build records how many DM70 test videos also appear in DM70 train (expected: many; harmless, since nothing trains on
  DM70).

**Signers:**
- DM70 is declared a **seen-signer** set, because its host is in the generator's data and in v1's pretraining. Guests are
  reported by count if the manifest names them.
- FLEURS interpreters must not appear in any training manifest; they don't, since FLEURS was never a training corpus.

**Instrument exposure:** a read of real DM70 states by v1 is a seen-signer read. The real-anchor figure is reported beside
FLEURS' unseen-signer anchor and is never pooled with it.

**Store guard:** the read prefix allows only its own pins. Keys naming the reserve, How2Sign test or c00 are refused (as
`modality_read.allowed`), and so are FLEURS and 2M-Flores dev keys.

### 4.4 Power and cost of later reads (from earlier designs, no new read)

- With 2,000 sentences in ~150–300 video clusters, the video-cluster SE is expected to fall between L-confirm's (806 videos)
  and the meaning pack's.
- The rule should run L-confirm's power simulation on the DM70 cluster structure, from stored variance components of
  earlier reads (already-read data only), before fixing any margin.
- Read cost scales with sentences × draws: about $130–195 for 32 draws, as in the stacked and L-confirm reads.

## 5. Owner actions (cannot be done autonomously here)

1. **Go/no-go for downloading DailyMoth-70h:** `unblurred_clips.tar.gz` (5.2 GB) and `manifests.tar.gz` (3.8 MB) from
   `dl.fbaipublicfiles.com/dailymoth-70h/`, CC BY-NC 4.0. No sign-in or terms page.
2. **Ruling on FLORES devtest:** may the 332-text tier-1 FLEURS stratum be spent now? It was described as held back for a
   final check; see §0 on the earlier wording.
3. **Ruling on ASL STEM Wiki consent scope:** may its English prompt the generator for evaluation, with its video read only by
   instruments? If yes, it is the largest unseen-signer pool (15,263 texts).
4. **YouTube-SL-25:** whether to retry the home route after the bot check (no cookies or sign-in on our side), or to fetch
   SignVerse-2M caption metadata (CC BY-NC 4.0; whether access is gated was not confirmed). Both are policy decisions.
5. **2M-Belebele-ASL questions and answers:** optionally ask Meta (the contact listed on the card) when it will be released.

## 6. Sources checked

- In R2:
  - `acquisition/2026-10-30-v1/2m-flores-asl/files/README.md` (licence: CC-BY-SA 4.0);
  - `.../openasl-v1/INDEX.json` (CC BY-NC-ND 4.0);
  - `.../signavatars/INDEX.json` (CC BY-NC-SA 4.0, How2Sign-derived);
  - `.../youtube-sl-25/INDEX.json` (licence of the list not stated);
  - `.../asl-stem-wiki/meta/use.txt` (Microsoft Research Licence Terms, quoted in §2) and `ASL_STEM_Wiki.zip.INDEX.json`
    (owner note);
  - `fleurs-asl-v1/metadata.json` and `fetched.jsonl`;
  - the G4 and STEM manifests;
  - `youtube-asl-v1/videos/*.json` headers (channel and upload date).
- Web:
  - DailyMoth-70h README and download script: https://github.com/facebookresearch/ssvp_slt and
    https://raw.githubusercontent.com/facebookresearch/ssvp_slt/main/scripts/download_dm70.sh;
  - split sizes and date rule: arXiv 2402.09611, Table 8 and Appendix B;
  - SignVerse-2M card: https://huggingface.co/datasets/SignerX/SignVerse-2M;
  - 2M-Belebele card: https://huggingface.co/datasets/facebook/2M-Belebele.
- Repository:
  - `docs/NEXT_PHASE_PLAN.md` (round 20 sets, the C20 verdict, release notes);
  - `docs/research/YOUTUBE_ASL_RESEARCH.md`;
  - the stacked, modality, timed, T*, meaning pack, lexical-miss and L-confirm rules and scripts;
  - `scripts/validate_state_back_translator.py` (G4);
  - `runpod/fleet/state_back_translator.sh`;
  - the YouTube home-route log (blocked 2026-11-02).
