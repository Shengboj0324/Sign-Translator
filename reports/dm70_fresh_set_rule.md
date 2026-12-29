# Selection rule for the fresh held-out sets `dm70-fresh-v1` and `fleurs-devtest-fresh-v1`

**Status: DECLARED 2026-12-29 12:38 UTC.**
- Declared after an independent review, two re-reviews and a final check, with the sets built and pinned (§1, §9c): test `e637ff87…`, dev `40af85a6…`, FLEURS stratum `95f3e82b…`.
- No instrument read any sentence, state or clip of these sets before this line. States exist only from the hand-presence extraction (extractor only).
- Code: `scripts/dm70_fresh_set.py` (tests `tests/test_dm70_fresh_set.py`).
- Plan: `reports/research/fresh_eval_set_plan.md` §4.

**What this rule governs:**
- which sentences the sets hold;
- how they are drawn;
- what they must be disjoint from.

It does not decide any lever. Each later read declares its own question, margins and bootstrap against these pinned sets.

**What the DM70 sets support:**
- fresh text;
- fresh videos, posted after every video the project's models trained on;
- a **seen host**;
- dev and test **disjoint by ISO week**, and so by day and episode too.

They do not support claims of unseen signers or of a new domain.

## 1. Sources

| Set | Source | Licence | Role |
|---|---|---|---|
| `dm70-fresh-v1-test` | DailyMoth-70h val + test clips (Meta SSVP-SLT, unblurred) on the **test days** (§2) | CC BY-NC 4.0, evaluation only | declared-read pool, **exactly 2,000** |
| `dm70-fresh-v1-dev` | the same pool on the **dev days** (§2) | CC BY-NC 4.0, evaluation only | development pool only, ≤ 1,000 |
| `fleurs-devtest-fresh-v1` | FLEURS-ASL devtest (`fleurs-asl-v1/metadata.json`, `d9eeeffa…`) | CC BY-SA 4.0, evaluation only | **report-only** unseen-signer stratum (coordinator, 2026-12-28) |

**Never used:**
- DailyMoth-70h `train` clips (not stored). Train captions serve only as an exclusion source (§4);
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
- **The sets are written once** to `acquisition/2026-10-17-v1/youtube-asl-v1/round20/dm70-fresh-v1/inputs/<set>.json`
  (2026-12-29, code `9820fbd`, `code_dirty` false) and pinned in `FINAL_SETS`:

  | Set | Sentences | SHA-256 |
  |---|---:|---|
  | `dm70-fresh-v1-test` | 2,000 | `e637ff87e81946c31630fd0ca0d0fb926396be580b8613a27a999fc935e7e369` |
  | `dm70-fresh-v1-dev` | 927 | `40af85a65c703633e087f5a99fbff59d7093bd0948c0e8cef7f12704a0c83737` |
  | `fleurs-devtest-fresh-v1` | 450 | `95f3e82b4c1653d6ef380275d30319175f07f2dbac140ab11c0752d20bf2a951` |

  - Extraction plan: `extraction/plan.json`, `8f5ee121…`.
  - Refusals: `extraction/refused.json` is empty, `4f53cda1…`.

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
- The publisher's val and test share all 278 episodes, so they are **not** used as the dev/test split.

**Dev and test are split by hashed ISO week (review 1, blocking item 1; review 2, item 2).**
- The val and test clips are pooled: 6,974 clips, 278 episodes, 276 days, 62 ISO weeks.
- Each ISO week of an episode's broadcast day (`YYYY-Www`, whatever the episode's suffix) goes to **test** when the first 8
  hex digits of SHA-256(`dm70-fresh-v1|weeks` + `|` + `YYYY-Www`) are below 0.8 × 2^32. Otherwise it goes to **dev**
  (`week_side`).
- Weeks rather than days, so that a story continued over consecutive broadcasts rarely sits on both sides.
- On the stored names (pinned by `test_split_counts_on_the_stored_names`, from `tests/data/dm70_eval_episodes.json`):

  | Side | Weeks | Days | Episodes | Clips (before exclusions) |
  |---|---:|---:|---:|---:|
  | test | 50 | 228 | 230 | 5,733 |
  | dev | 12 | 48 | 48 | 1,241 |

- **Adjacency:** all 12 dev weeks have a test week directly before or after. Week boundaries limit straddling stories but do
  not remove it: a story running over a weekend into the next week can still have one side in dev and the other in test.
  The dev∪test text deduplication (§3) removes repeated or near-repeated captions across that boundary.
- Before exclusions, the test cap that supplies 2,000 is k = 9 (pinned by the same test). Dev cannot reach 1,000 even at
  k = 20, so it takes every eligible clip at k = 20 and records the shortfall.
- **Optional, training side:** the training-use module (`signtranslator/data/dailymoth.py`, branch `data-needs-sources`)
  already excludes every train clip of an evaluation episode or day, which is what the evaluation needs.
  - Excluding the train clips of every **evaluation ISO week** as well would keep stories that straddle a week out of
    training too.
  - That is a stricter `excluded()` over `iso_week(day_of(episode))` against the weeks of the val and test episodes.
  - It is not required.

**Caption fragments: decided by the coordinator on 2026-12-28 (option A, plus a report-only stratum).**
- DM70 clips are SRT caption segments, so most are fragments of a sentence.
- Only 642 of the publisher's 4,185 test captions (450 of 2,789 val) are complete sentences by the rule below. Fragments
  cannot be rejoined, because neighbouring segments fall in train.
- **Decision set (`natural`):** every eligible caption, fragments included, as in the OpenASL reads. Every declared decision
  on these sets is made on `natural`.
- **Report-only stratum (`complete_sentence`):** the drawn records whose caption is a complete sentence:
  - an optional opening quote or bracket, then a capital letter or digit;
  - at the end, `.`, `!` or `?`, optionally followed by a closing quote or bracket.

  This is a flag on the drawn records, not a second draw: it changes no draw, and no decision rests on it.

**Dev is a development pool only.**
- Levers may be explored, debugged and probed on dev.
- **Nothing read on test may be tuned on dev.** The following are fixed without reference to any dev read: margins,
  thresholds, lever settings, k, filters, and the choice between arms or variants.
- The one exception is a read rule that declares in advance a development step on dev, whose outcome is then frozen before
  the test read.
- A dev result is never reported as held-out evidence.
- Dev and test share the host and the programme's format, but no ISO week.

## 3. Eligibility (`eligible`, in this order; text and manifest metadata only)

1. non-empty caption;
2. one row per normalised text (`round20_lib.text_key`), the first in manifest order;
3. **not excluded** (§4): matched by no excluded text under any of the four tests;
4. **dev only:** not equal or near any eligible test-day caption. A text in both pools is dropped from dev (`in_test_pool`);
5. 3–40 tokens;
6. clip length 1.0–20.0 s (`duration`).

Every reason is counted and stored with the set.

## 4. Exclusions (`Matcher`, `NearIndex`)

**Four tests.** A caption is dropped when, after normalisation (`round20_lib.text_key`), it matches any excluded text by:
- `exact`;
- `one-edit`: both have at least 4 tokens, and each is within one token deletion of a common sequence (`one_edit_keys`). That
  covers one substitution, insertion or deletion, an adjacent transposition, and a one-token shift at the two ends. It is
  wider than one Levenshtein edit, by design;
- `jaccard`: word 5-gram Jaccard ≥ 0.8;
- `containment`: the caption has at least 6 tokens and ≥ 0.8 of its 5-grams occur in one source text (reviewer's should-fix).

**Public text sources, each pinned by SHA-256 in the code:**
- r10, r14b and r19. r10 holds every How2Sign record of every partition, so the reserve, the 1,000 and the 300 are covered
  without opening the reserve.
- The UWB YouTube-ASL translations: instrument v1's pretraining text.
- All of OpenASL v1.0.
- The ASL STEM Wiki manifest.
- The G4 manifest.
- FLORES dev and devtest. These apply to DM70; the FLEURS stratum is matched before FLORES devtest joins the index.
- The ASLLRP English pairs.
- **Every DailyMoth caption outside val/test** (reviewer's blocking item 2; `dm70_train_texts`), taken from `train.tsv`, from
  `manifest.tsv` minus the val/test clips, and from `srt_data.tsv` minus one occurrence per val/test caption (a multiset
  difference).
- **Every set an earlier declared read used**, except the two protected sets below: D20; the stacked set; the modality set;
  the timed natural and changed sets; T* natural, changed and capped; the meaning pack's natural, changed, names and clock
  strata; the lexical-miss set; the L-confirm set.

**Protected sets: C20 and the rater draw, by keyed hashes only.**
- `protect` runs once. It reads the two pinned files and stores, under `dm70-fresh-v1/protected/`, every normalised text as a
  list of per-token HMAC-SHA-256 values (16 hex digits). The copies are sorted, with no other field.
- The secret is kept outside the repository (`--secret-file`; the code refuses a path inside it).
- `build` never opens the two files: the store guard refuses them even if they are listed among the public pins (tested).
  It hashes each caption's tokens with the same secret and runs all four tests on the hashed tokens. Per-token hashing keeps
  token equality, so the tests behave as on plain text.
- Reports give counts by reason only (`excluded_protected-*`).
- **Copies stored by `protect --upload` on 2026-12-29 and pinned** (`PROTECTED_COPIES`):
  - `dm70-fresh-v1/protected/c20.json`: 997 texts, sha256 `8a83f2052f4808cab59955e4e745a6232745e34af440fb663f50e37958fd2500`;
  - `dm70-fresh-v1/protected/rater-draw.json`: 260 texts, sha256 `3a341b6d0e8c9f23e7053ecc8168a5d9d1a05223a230b73d592d2980adef8059`.
- The secret is kept outside the repository, with a backup beside it and a private copy in the store. The path is held by
  the coordinator.
- r10 still holds every How2Sign text, these included, as in every earlier read. It carries no set labels.

**Notes on the secret and the hashed copies (review 2, item 4):**
- **Reproducing the sets needs the secret.**
  - The secret lives outside the repository, with a backup kept separately.
  - Without it, the protected-set tests cannot be re-run, and a rebuild cannot be checked byte for byte.
  - Losing it means re-running `protect` with a new secret, which gives new copies and new pins.
- **A set with zero `excluded_protected-*` counts** in both DM70 sets and the FLEURS stratum reproduces without the secret.
  Any caption the protected tests would have dropped was already dropped by an earlier test or never existed, so a rebuild
  with the protected index empty gives the same records. The counts are stored with each set, so this can be checked.
- **Never publish the hashed copies, and never share the secret.**
  - Per-token keyed hashing is deterministic: the same word always gives the same hash.
  - So the copies are a word-level substitution cipher. Token frequencies, sentence lengths and word patterns stay visible,
    and an English corpus of the same register could recover much of the text.
  - They protect the texts from the builder, not from an analyst. They stay in the private store.

`tests/test_dm70_fresh_set.py` checks that every pin equals the one its read holds, and an end-to-end build on a synthetic
store excludes one injected caption from every source (public, read sets, protected, DailyMoth train and SRT-only, FLORES
devtest).

**Memory**, measured 2026-12-29 by `measure-index` without r10: 826,723 texts, a 4.47 GB peak. With r10 and the DailyMoth
captions it is expected near 5–5.5 GB, so the Mac is enough (the reviewer's bound was 8 GB). The build keeps a single plain
index: FLORES devtest is added after the FLEURS stratum is drawn.

## 5. Draw (`choose_k`, `draw`)

- **Test:**
  - order the eligible test-week rows by SHA-256(`dm70-fresh-v1|` + clip name);
  - take at most **k** per episode, the first **2,000**;
  - **initial k:** the smallest value from 1 to 20 whose cap supplies 2,000 from the eligible rows, computed before the
    quality filter. `k_fallback` is true when no k ≤ 20 does;
  - **shortfall recovery** (review 2, item 1; `draw_exact`): if refusals (§7) leave fewer than 2,000, k is raised by exactly
    one and the draw is repeated in the same hashed order. Each step is recorded as `k_raised` (from k, to k, drawn before).
    This repeats until 2,000 are drawn or k = 20, and then the build fails;
  - **k changes in no other way.** `k_initial`, `k_final` and `k_raised` are stored, and a test checks that k is unchanged
    when refusals leave slack;
  - **the test set holds exactly 2,000, or the build fails.**
- **Dev:** the same on the dev-week rows, salt `dm70-fresh-v1|dev`, at most 1,000. Its k and shortfall are recorded.
- **Complete-sentence stratum:** not drawn; a flag (§2).
- **FLEURS stratum:** every eligible devtest clip, ordered by SHA-256(`fleurs-devtest-fresh-v1|` + example id). Expected **333
  texts / 450 clips**; the set records whether that held.
  - The plan's 332 / 448 matched FLEURS texts to 2M-Flores texts.
  - FLEURS' sentence for FLORES devtest id 32 has a shortened English (18 tokens against 42), so it matched nothing and was
    left out.
  - Its counterpart is outside G4 and its text near nothing excluded, so it is as fresh as the rest. The dry build found it
    (2 clips). Not capped: units are interpreter and document clusters.
- **Payload:** each set stores the code commit, whether the two scripts differ from that commit (`code_dirty`) and their
  SHA-256 (`code_sha256`). It also stores the week salt and share, the counts by reason, every pin and the protected copies'
  SHA-256.

## 6. Video and signer checks (`video_checks`; the build refuses on any failure)

- Every drawn DM70 episode is dated on or after **2022-02-01**. Every YouTube video the project trained on was uploaded on or
  before 2022-01-05; the dates of all 2,922 stored records were checked on 2026-12-28.
- **Scope of the date argument:** it holds against the project's own training videos. It is not established against the
  YouTube-ASL videos the project never downloaded, which are in instrument v1's UWB pretraining and whose upload dates are not
  held. Text exclusion covers their captions.
- **The YouTube-id check is vacuous for DailyMoth:** its episodes are named by date, never by YouTube id. It is kept only as a
  guard (`youtube_id_check: vacuous`).
- **Signers:** DM70 is marked `seen_signer: true`. Its host appears in 182 Daily Moth videos of the generator's data
  (2015-12 to 2021-07) and in v1's UWB pretraining. No DM70 result may be reported as an unseen-signer result. FLEURS is
  `seen_signer: false`.

## 7. Quality filter (after extraction, before any read)

- The first build (no refusals) fixes k and the drawn order.
- Clips are then extracted with the YouTube monocular recipe and its pins. A clip with hand presence < 0.5 is refused.
- The refused clip names are given to the build (`--refused refused.json`). Each refused clip is skipped without using its
  episode's cap, and the next clip in the same hashed order at the same k takes its place. If that leaves fewer than 2,000,
  §5's shortfall recovery applies.
- Replacement clips are extracted and filtered in turn, until the set is stable.
- Refusals are recorded (`refused_skipped`, `refused_in_pool`, `quality_filter.refused`). The test set must still hold
  exactly 2,000.
- **No instrument output enters the filter.**

**The job** (`scripts/dm70_extract.py`, tests `tests/test_dm70_extract.py`; launcher `runpod/fleet/dm70_extract_launch.sh`):
- **Input:** an extraction plan written once by `dm70_fresh_set.py plan --upload` (`dm70-fresh-v1/extraction/plan.json`, pinned by
  its SHA-256). It holds every eligible test and dev clip name and episode, in its set's hashed order, plus the stored clip keys
  and the FLEURS clips with their spans. It holds no caption, and the job needs no secret.
- **Each pass:**
  - redraw test (`draw_exact`: exactly 2,000, recorded k raises) and dev (`draw` at dev's k), skipping refused clips;
  - extract every drawn clip not yet extracted;
  - refuse a clip on an extraction failure or a hand presence below 0.5.
- **Stopping:** the passes repeat until one adds nothing. Then all FLEURS stratum clips are extracted (report only; no
  replacement).
- **Extractor:** the YouTube-ASL recipe (MediaPipe Tasks with ROI crops, models checked against their pinned SHA-256, arm
  recovery with upright chest and root). DailyMoth clips are read as stored (224 × 224, 24 fps). FLEURS clips are cut and
  re-encoded to 720p at 24 fps.
- **No instrument:** the job imports no instrument or reader. The test checks the import closure in a fresh interpreter, and
  checks the imports statically.
- **Writes**, once each, under `dm70-fresh-v1/extraction/`:
  - `reports|states|landmarks/{dm70,fleurs}/…`;
  - `refused.json`, the build's `--refused` input;
  - `log.json`, with every pass;
  - `DONE.json`, last. It holds the final test and dev clip lists' SHA-256 values, k and the refusals by cause.
- The final `build --refused refused.json` must reproduce the same test and dev lists. Both use the same rows and the same draw
  code.

## 8. The store guard (`GuardedStore`)

- **Reads allowed (build):** the public pins, the DM70 manifests through `MANIFEST.json`, the FLEURS metadata, and this
  prefix, including the hashed copies.
- **Reads refused (build):**
  - the protected sets' files;
  - any key naming a reserve, How2Sign test or c00;
  - the `dailymoth-70h-full` mirror;
  - every clip, state, draw, cache, consensus, log and verdict of any read.
- **`protect` mode** reads only the two protected pins.
- **Writes:** only under this prefix, write-once.

## 9. Limits, stated before any read

- **DM70:**
  - one news programme (one host, some guests);
  - a seen signer;
  - the same register as OpenASL;
  - pretrained text components may have seen similar news text;
  - clustered by episode and day, so later reads bootstrap over episodes;
  - the dev pool is small (12 weeks) and falls short of 1,000.
- **FLEURS stratum:**
  - small;
  - out of domain (Wikinews, Wikivoyage, Wikibooks; median ~25 tokens);
  - fingerspelling-heavy;
  - report only.
- The fingerspelling grader has read FLEURS letter landmarks; no meaning instrument has read these texts.

## 9b. Dry build (2026-12-29, code 14d023e, not uploaded, nothing pinned as final)

Run on the Mac with the secret. Counts only were printed; no caption, record or protected text was shown. Peak memory
5.13 GB, 40 s.

**Test (decision set):**
- **Sentences:** exactly 2,000, from 230 episodes on 228 days.
- **k:** initial and final k = 9; no fallback; no raise.
- **Eligible:** 5,143 of 5,733 clips.
- **Supply by cap:** k 8 gives 1,839, k 9 gives 2,067, k 10 gives 2,294, k 20 gives 4,278.
- **Slack at k = 9:** 67 clips. Hand-presence refusals above 67 raise k to 10 (§5), which supplies 227 more.
- **Dropped by reason:**

  | Reason | Clips |
  |---|---:|
  | repeated | 178 |
  | exact | 105 |
  | one-edit | 214 |
  | containment | 13 |
  | Jaccard | 0 |
  | tokens | 69 |
  | seconds | 11 |
  | protected | 0 |

- **Complete-sentence stratum:** 228 of the 2,000.

**Dev (development pool only):**
- **Sentences:** 927, from 48 episodes on 48 days (12 weeks); k = 20 with fallback; shortfall 73.
- **Eligible:** 1,130 of 1,241 clips.
- **Dropped by reason:**

  | Reason | Clips |
  |---|---:|
  | repeated | 26 |
  | exact | 30 |
  | one-edit | 35 |
  | containment | 2 |
  | equal or near a test-pool text | 2 |
  | tokens | 16 |

- **Complete-sentence stratum:** 117 of the 927.

**FLEURS stratum (report only):**
- 450 clips, 333 texts, 3 interpreters.
- 660 devtest clips read by G4; none excluded otherwise.
- The previous constant (332 / 448) did not match. It is corrected above.

**Protected sets:**
- **No caption was dropped by the protected tests alone** (`excluded_protected-*` = 0). Their texts are also in r10, which
  catches them first.
- So this build reproduces without the secret (§4).

**Exclusion sources (normalised texts):**

| Source | Texts |
|---|---:|
| UWB translations | 350,370 |
| r19 | 204,266 |
| r14b | 132,824 |
| r10 | 129,023 |
| OpenASL | 86,126 |
| DailyMoth train | 39,799 |
| STEM | 37,352 |
| ASLLRP English | 2,277 |
| G4 | 1,252 |
| FLORES devtest | 1,012 |
| FLORES dev | 997 |
| Earlier read sets | as pinned |

## 9c. Final build (2026-12-29, code 9820fbd, uploaded and pinned)

**Hand-presence extraction** (`extraction/DONE.json`):
- One pass. 2,927 DailyMoth clips (2,000 test, 927 dev) and 450 FLEURS clips were extracted.
- **No refusal**, by extraction failure or by hand presence < 0.5. k stayed at 9 with no raise; dev k is 20.

**The build:**
- Run with that empty `refused.json`.
- It reproduced the extraction's lists exactly: the test and dev clip-list SHA-256 equal `DONE.json`'s, and FLEURS has 450
  clips. The three sets were then uploaded once, and each stored object was re-read byte-identical.

**Final counts.** They equal §9b's dry build, since there were no refusals:

| | Test | Dev |
|---|---|---|
| Sentences | 2,000 | 927 |
| Episodes / days | 230 / 228 | 48 / 48 |
| k | 9 | 20 |
| Eligible clips | 5,143 of 5,733 | 1,130 of 1,241 |
| Excluded: exact / one-edit / containment | 105 / 214 / 13 | 30 / 35 / 2 |
| Excluded: protected | 0 | 0 |
| Repeated | 178 | 26 |
| Outside 3–40 tokens | 69 | 16 |
| Outside 1–20 s | 11 | 0 |
| Equal or near a test-pool text | — | 2 |
| Complete-sentence stratum | 228 | 117 |

- Dev falls 73 short of 1,000.
- **FLEURS:** 450 clips, 333 texts, 3 interpreters, 220 document videos; it matches the expected counts.

## 10. Before declaration (checklist)

1. Done: DM70 `MANIFEST.json` stored and verified, and its SHA pinned.
2. Done: `SOURCE_VIDEO_RE` and `DATE_RE` fixed, the fragment question decided (option A plus the report-only stratum), and
   the day split defined.
3. Re-review of this text and the code (review 1's blocking items 1–3 and should-fixes addressed).
4. Done: `protect` run with a secret outside the repository, and the copies' SHAs pinned.
5. Done: dry build, counts only, sets not uploaded (§9b).
6. Done: extraction and quality filter (§7, §9c): no refusal.
7. Done: sets uploaded write-once and their SHAs pinned (§1, §9c).
8. Declaration commit.
