# Review: `scripts/build_dm70_train_filtered.py` (DailyMoth-70h train filter), before its first run

**Latest: re-review of `4b28712`, §8 (2026-12-31 00:01 UTC). The build is safe to run; two privacy items outside the build
remain for the coordinator.**

## Fix status (branch `dm70-train-filter`, 2026-12-30; the build has still not run)

**Privacy note.** An earlier push of this work (branches `dm70-train-filter-review` and `dm70-train-filter-fix`) named the clips and
episodes of the caption hits, in this report and in a committed drop list. A clip one edit from a protected text reveals that text,
and a containment hit reveals a fresh-test member, so the identifiers must never be public. Both branches were deleted from the
(public) remote shortly after the push. This branch was rebuilt from `f8b858c` with squashed commits holding counts only. The commits
of the deleted branches may stay reachable by SHA on GitHub until it collects them.

- **B1 + B2 fixed.**
  - `dailymoth.caption_hits` / `caption_leak_check` now use the rule's own `dm70_fresh_set.NearIndex`: all four tests,
    containment in both directions, and the protected keyed-hash copies as an option.
  - A local step on the Mac, `scripts/dm70_train_caption_drops.py`, reads the secret by path. It writes the drop list: clip
    names and SRT row ids, no text, deterministic.
  - **The list is private.** It lives in `~/.sign-translator-ops/private/` (mode 600) and on R2 at
    `dailymoth.CAPTION_DROPS_KEY`, never in the repository. The repository pins only its SHA-256 (`CAPTION_DROPS_SHA256` =
    `4814fbf8…`) and its counts (`EXPECTED_CAPTION_DROPS`). Training reads refuse that key.
  - On real data it drops **2 clips + 2 SRT rows** (each hit appears once in `train.tsv` and once in `srt_data.tsv`). Checking
    the other direction (an evaluation text inside a longer caption) finds no further hit.
  - The pod build fetches the list by its pinned SHA-256, with no secret and no evaluation text. It checks the list against the
    manifests SHA and the SHA of the checked row ids. It records `caption_check` in `MANIFEST.json`, schema
    `dailymoth-train-filtered-2`: the list's key, its SHA-256 and the counts, never the names.
  - `GuardedFetch` refuses every filtered-prefix read unless that `MANIFEST.json` records the check.
  - Rechecking the rows to be written gives 0 hits over 40,780 captions.
- **D1 decided: ISO-week exclusion.** The build declares and checks the exclusion: `WEEK_EXCLUDED_EPISODES = ("2022.1.31",)`, 99 clips,
  0.15 h. This is a date rule, unrelated to any caption. Kept days must fall before 2022-01-31; the latest is 2022-01-28.
- **N1–N6 and N8 fixed. N7 partly done** after the first run's failure (§9): archives are downloaded with ranged resume and verified
  before they are opened. A rerun still re-reads every stored clip to compare bytes.
- **New expected counts:**

  | Count | Value |
  |---|---|
  | kept by episode, day and week | 20,392 clips, 35.44 h, 217 episodes |
  | raw videos | 217 kept, 279 refused |
  | written after the caption drops | **20,390 clips, 35.44 h, 20,390 SRT rows** |

  The R2 dry run (`--dry-run`, metadata only) gives exactly these counts, and the prefix is still empty.
- **Tests:** all 11 xfail markers are removed and every test passes with `-W error`. The fixtures are synthetic.
- **Mutants:** 58 of 67 are killed. The 9 survivors are all redundant second-line checks or equivalent mutants:
  - M02 and M27, as before;
  - M09 and M47, each the other's backup (M66 removes both and is killed);
  - M37 and M38 (M67, with M10, is killed);
  - M50: a string day compare is covered by the week check;
  - M51: a `..` path to the mirror must spell the mirror's name;
  - M65: `week_key` still rejects an impossible date.

**Verdict (2026-12-30 23:00 UTC): NOT safe to run yet.**
- Episode and day exclusion is correct. The R2 dry run confirms it on the real manifests, and 26 of 28 source mutants are killed
  (the 2 survivors are redundant second checks).
- The builder runs **no caption check at all**, and no loader does either (B1).
- On the real data, **2 kept captions match pinned evaluation text** (B2): 1 by containment against a pinned public set,
  1 by one edit against the protected keyed-hash copies. Identifiers are withheld (privacy note above).
- Outputs are write-once, so the clips and rows of those captions could not be removed after a run. Fix B1 and B2, and decide D1,
  **before** the first run.

Reviewed code: main `f8b858c` (last change to these files `ec01481`). `build_dm70_train_filtered.py` sha256 `7baa9818…`,
`dailymoth.py` `2ce6ec86…`. Also read: `guarded_datasets.py`, `data/dailymoth_eval_episodes.json`, `reports/dm70_fresh_set_rule.md`
(declared 2026-12-29 12:38 UTC) and `scripts/dm70_fresh_set.py` (its `NearIndex`, `Matcher` and protected copies).

**Not done, as instructed:**
- The build was not run.
- Nothing was written to R2.
- No video byte was read.
- No caption was printed. The secret was passed by path only.

## 1. R2 dry run (list and metadata only; counts printed, never texts)

**Inputs read:**
- `dailymoth-70h-full/raw/manifests.tar.gz` (3.75 MB, SHA-256 equal to the mirror `MANIFEST.json`);
- the mirror `MANIFEST.json`, `SOURCE.json` and `records/*.json`;
- the three pinned fresh sets (SHA-256 all equal the pins);
- the two protected copies, checked with the secret.

**Listings:**
- The mirror holds 9 objects: `raw_videos.tar.gz` (23.80 GB), `unblurred_clips.tar.gz` (5.20 GB) and `manifests.tar.gz`.
- `dailymoth-train-filtered/` is **empty**, so nothing has run.
- Clip members are laid out `dailymoth-70h/unblurred_clips/videos/<5-digit>/<clip>.mp4`, from the canonical val/test
  `MANIFEST.json`. There are no split directories.

| Check | Result |
|---|---|
| archive val/test episodes = frozen `dailymoth_eval_episodes.json` | yes (278) |
| `training_clips` summary | 41,412 train → **20,491 kept, 35.59 h, 218 episodes** = `EXPECTED` |
| `assert_training_safe` over all kept names | passes |
| clip names: not `CLIP` / not `SOURCE_VIDEO_RE` / zero-padded dates / multi-suffix / duplicates | 0 / 0 / 0 / 0 / 0 |
| kept clips on an evaluation day by **integer** date (independent of the string logic) | 0 |
| `manifest.tsv` vs the three splits | 48,386 each way; nothing outside the splits |
| `srt_data.tsv` | header present (`video_name, start, end, caption`); 48,386 rows, all 4 columns; 496 episodes, all parse, no path or suffix |
| raw videos allowed (from the 496 SRT episodes) | **218** = `EXPECTED_RAW_KEPT`; 278 refused |
| `srt_allowed.tsv` rows | 20,491 |
| latest kept day / earliest evaluation day | **2022-01-31 / 2022-02-01** |
| kept clips in an evaluation ISO week | **99 clips, 0.15 h, 1 episode (`2022.1.31`, test-side week 2022-W05)** |
| normalisation: `dailymoth.text_key` vs `round20_lib.text_key` | identical (same `normalise`) |

**Caption checks** (all kept `train.tsv` and SRT captions; texts never printed):

Counts only: the clips, episodes and the protected set hit are withheld.

| Test | the three pinned public sets | the protected copies (keyed) |
|---|---:|---:|
| exact / one-edit / Jaccard ≥ 0.8 | 0 | **1** (one-edit) |
| containment: eval text inside a train caption | 0 | 0 |
| containment: train caption inside an eval text | **1** | 0 |

- `dailymoth.caption_leak_check` passes on the same captions. It has no containment test and no protected sets, so it misses
  both hits.
- Each hit appears once in `train.tsv` and once in `srt_data.tsv`.
- Exact, one-edit and Jaccard are 0 against the fresh sets, by construction: the fresh sets were built excluding every
  DailyMoth caption outside val/test (rule §4). The rule's containment test runs only in one direction (eval candidate inside
  a source), so a short train fragment that sits inside a longer evaluation sentence was never excluded.

## 2. Blocking

### B1. No caption check before the captions are written, and none at read time

**Evidence:**
- `run()` writes `manifests/train_allowed.tsv` and `manifests/srt_allowed.tsv` (lines 129–136) with every kept caption.
- `caption_leak_check` is called only in tests (`grep`: no caller under `scripts/` or `signtranslator/`).
- `MANIFEST.json` only notes that captions "must also pass" it.
- `guard_key` lets every `dailymoth-train-filtered/manifests/*` read through.
- Test: `test_gap_no_caption_equal_or_near_a_pinned_eval_text_is_written` (strict xfail).

**Fix: the prefix must be caption-clean by construction.**
1. Before any write, test every kept `train.tsv` caption and every kept SRT caption with the **rule's own matcher**
   (`dm70_fresh_set.NearIndex` / `Matcher`: exact, one-edit, Jaccard, containment). Test them against:
   - the three `PINNED_EVAL_TEXT_KEYS` (SHA-checked);
   - the two `PROTECTED_COPIES` (keyed tokens, `key_id` checked).

   Check containment **in both directions**: index the eval texts and test each train caption, then index the train captions
   and test each eval text.
2. Drop every hit's clip bytes, its `train_allowed.tsv` row and its SRT row (match SRT rows by the same test on their own
   caption).
3. Record the dropped clip names and reasons (no text) and the set SHAs in `MANIFEST.json` (superseded by the fix: counts only;
   the names stay in the private drop list). Pin the expected count, 2 on
   today's data, the way `EXPECTED` pins 20,491. The pinned kept count then becomes 20,489 (check the hours).
4. **Keep the secret off the pod:**
   - Split the job. A local `plan` step on the Mac (`--secret-file`, path only) reads `manifests.tar.gz` (3.75 MB) and the
     pinned sets. It writes `dailymoth-train-filtered/plan/caption_excluded.json` once (clip names, reasons, input SHAs, no
     text), and its SHA-256 is pinned in the script.
   - The pod `build` reads only that plan, so it needs no secret and no evaluation text.
5. Make the read side refuse an unchecked prefix. `guard_key` (or the guarded datasets, once) should refuse any
   filtered-prefix read unless `MANIFEST.json` carries the `caption_check` block with the pinned plan SHA.

### B2. The caption test is incomplete: no containment, no protected sets

**Evidence:**
- See §1: 1 containment hit against a pinned public set and 1 one-edit hit against the protected copies on real data, both missed by
  `caption_leak_check`.
- `caption_leak_check` implements 3 of the rule's 4 tests (§4: exact, one-edit, Jaccard, **containment**) and never reads the
  keyed-hash copies.
- Tests: `test_gap_caption_leak_check_catches_an_eval_text_inside_a_longer_train_caption`,
  `test_gap_a_train_caption_contained_in_an_eval_text_is_dropped`, `test_gap_a_caption_near_a_protected_text_is_dropped`
  (all strict xfail).

**Fix:**
- Replace the body of `caption_leak_check` with `dm70_fresh_set.NearIndex` (one matcher, the declared thresholds). Add
  containment in both directions, and an optional `(protected NearIndex, secret)` pair as in `Matcher`.
- Today's 2 hits are then dropped by B1's plan.

## 3. Decide before the first run (write-once makes it final)

### D1. A kept episode shares an ISO week with the first evaluation day

**Evidence:**
- Episode `2022.1.31` (Monday; 99 clips, 0.15 h) is in ISO week 2022-W05, whose Tuesday 2022-02-01 is the first evaluation
  day and a **test**-side week.
- It is the broadcast immediately before the evaluation period. Stories continue across consecutive broadcasts, and rule §2
  names exactly this straddle.
- The day rule is met (0 clips on an evaluation day). Rule §2 calls the ISO-week exclusion "optional".

**Recommendation:**
- Exclude training clips and raw videos of every evaluation ISO week. The cost is 0.15 h of 35.59 h.
- Make the date boundary explicit as an independent invariant: every kept day < 2022-02-01, which holds today with a
  one-week margin after D1.

Once the run writes these objects, they cannot be withdrawn.

## 4. Non-blocking (evidence and fix)

| # | Finding | Evidence | Fix |
|---|---|---|---|
| N1 | The mirror archives' SHA-256 is never verified. `acquire_dm70.py` hashes its stream; this builder does not. | `test_gap_a_tampered_archive_is_refused` (xfail): a changed clip byte under the same name is written and `MANIFEST.json` follows | Wrap each body in a counting SHA-256 reader, drain to EOF, compare with the mirror `MANIFEST.json`'s `sha256`, and write `MANIFEST.json` only on equality. Record the three source SHA-256 values in the output `MANIFEST.json`. |
| N2 | `guard_key` compares raw strings. On a directory store (pod volume mirror), `dailymoth-train-filtered/../dailymoth-70h-full/…`, `./acquisition/…/dailymoth-70h-full/…` and `acquisition/2026-12-29-v1//dailymoth-70h-full/…` resolve to the mirror and pass the guard. | `test_gap_guarded_fetch_normalises_keys` (3 xfail cases; the store really returns the mirror bytes) | Normalise first (`posixpath.normpath`, strip leading `./` and `/`), refuse any `..` segment, and refuse any key containing `dailymoth-70h-full` or `dailymoth-70h-v1` anywhere (local caches included). |
| N3 | Day comparison is on strings: `2022.06.14` is not blocked when `2022.6.14` is an evaluation day. 0 such names exist today, so this is latent. | `test_gap_zero_padded_dates_are_blocked` (clip, raw and segment forms; xfail) | `day_of` should return `(y, m, d)` integers (as `dm70_fresh_set.video_date` does), and `_blocked` should compare those. |
| N4 | `train_allowed.tsv` rows have no runtime post-check, unlike `srt_allowed.tsv`. Mutant M10 (rows unfiltered) is killed only by a test. | §5 | Call `D.assert_names_training_safe([r[0] for r in train_rows])` before writing. |
| N5 | Duplicate member names are not refused. A second copy with other bytes stops the run (write-once), but whichever copy comes first is written. `acquire_dm70.py` refuses duplicates outright. | `test_a_duplicate_member_with_other_bytes_stops_the_build` | Keep a `seen` set per archive; refuse any repeat basename (clips) or episode (raw videos, any extension). |
| N6 | `MANIFEST.json` lacks code identity and caption-check fields. | — | Add the commit, `code_dirty`, the script SHA-256, the source archive SHA-256 values (N1), the row counts, and B1's `caption_check` block (plan SHA, set pins, drops by reason). |
| N7 | Restarting is expensive. Each archive is one GET (23.8 GB for raw videos) with no stream retry. A rerun re-downloads every stored object to compare bytes (≈ 12.7 GB, estimated by share: about 2.2 GB of clips and 10.5 GB of raw videos). | `open_object` uses `get_object(...)["Body"]`; `write_once` calls `store.get` | Run on a pod near R2. On resume, compare HEAD size plus a SHA-256 stored in object metadata (or a progress log) instead of re-downloading. Retry the whole stream on `_stream_errors()`. |
| N8 | `is_dailymoth` matches only `dailymoth` or `daily-moth`, so a record with corpus `dm70-…` and no source naming DailyMoth is not guarded. | `dailymoth.py:170` | Also match `dm70` and any `source` key under `FILTERED_PREFIX`. |

## 5. Tests and mutation run

**Tests:** `tests/test_dm70_train_filter_review.py`.
- It uses a synthetic store laid out like R2: the mirror's three archives with the real member layout, the three pinned set
  files at `PINNED_EVAL_TEXT_KEYS`, and keyed-hash protected copies made with a test secret.
- Every byte of an evaluation episode or day carries a marker.

**14 tests pass on the current code:**
- No evaluation byte appears in any output object.
- Clips and raw videos are byte-identical to their archive members.
- The manifest rows hold only allowed clips and episodes, and the SRT header is right.
- `MANIFEST.json` lists every object with its SHA-256 and size.
- Same-day siblings and suffix variants are excluded.
- A count mismatch or a foreign eval set writes nothing.
- `../`, absolute and nested-`..` member names stop the build.
- A symlinked allowed name is not followed (run returns 1, no `MANIFEST.json`).
- A duplicate member with other bytes stops the build.
- A raw-video shortfall or an AppleDouble raw member stops the build before `MANIFEST.json`.
- A write-once conflict stops the build.
- An interrupted run resumes to identical objects; a rerun is a no-op; a rebuilt `MANIFEST.json` differs only in
  `generated_utc`.

**11 strict-xfail `test_gap_*` cases:** B1, B2 (×3), N1, N2 (×3), N3 (×3). Each one was run with `--runxfail` to confirm it
fails for the stated reason. When a fix lands, its xfail turns into a failure, so the marker must then be removed.

**Mutation run:** `python tests/mutants_dm70_train_filter.py`. It applies 28 source mutants to the builder and `dailymoth.py`,
then runs this file and `tests/test_dailymoth_training_use.py` without the gap tests. **26 of 28 are killed.**

**The 2 survivors are equivalent while the first-line filter holds:**
- **M02** removes the per-clip `assert_training_safe`. It is redundant with the `name not in allowed` filter and the upfront
  `assert_training_safe(sorted(allowed))`. M04, which removes all three, is killed.
- **M27** removes the `srt_rows` blocked-episode post-check. It is redundant with the `kept_eps` filter. M11, which removes
  that filter, is killed.

**Killed mutants include:**
- the allowed-name filter removed; allowed = all train clips; raw refusal ignored;
- the day-level block removed in either place;
- the eval-set comparison, the missing-clip check and the raw-count check removed;
- unfiltered `train_allowed.tsv` or SRT rows;
- `write_once` overwriting; `..` allowed; symlinks followed;
- raw objects or the licence missing from `MANIFEST.json`;
- `expected` ignored; the clip-suffix parser broken; the `eval_set` SHA check removed; the mirror guard removed;
- caption Jaccard 0.9, caption one-edit removed, caption pin check removed;
- the raw parser accepting anything.

## 6. What is right

- The frozen 278-episode set is SHA-pinned and must equal the archive's own val/test episodes.
- The broadcast-day exclusion is applied to clips, raw videos and SRT rows.
- Counts are pinned (`EXPECTED`, 218 raw videos), and `MANIFEST.json` is written last and only when they hold.
- Member names are checked; only regular members are read; nothing is unpacked to disk.
- Writes are write-once with a byte comparison, so a rerun is idempotent.
- The guarded datasets wrap `fetch` for training partitions only, and the static tests bind every training entry point to
  them.

## 7. Order of work

1. B2: one matcher in `caption_leak_check` (containment in both directions, optional protected index).
2. B1: the local caption `plan` (secret on the Mac, by path), pinned by SHA-256, consumed by the pod build; `MANIFEST.json`
   `caption_check`; the read-side refusal.
3. D1: decide the ISO-week exclusion and the date invariant; re-pin the counts.
4. N1, N4, N5, N6 in the same change (all small). N2 and N3 in `dailymoth.py`.
5. Remove the xfail markers that now pass. Rerun the mutants, then this dry run (expected: 0 caption hits, the counts re-pinned).
   Then run the build once.

## 8. Re-review of the fixes (branch `dm70-train-filter` at `4b28712`; 2026-12-31 00:01 UTC)

**Verdict: the build is safe to run. Nothing blocks it.**
- B1 and B2 are closed, and D1 and N1–N6 and N8 are in place. N7 (cheap restart) is still open and does not block.
- Every check below passes on R2 with metadata only. The independent recheck finds 0 residual caption hits.

**Two privacy items remain outside the build (P1, P2).** They do not affect what the build writes. They are listed for the
coordinator and the owner, because the repository is public.

Identifiers are withheld throughout this section: no clip, no episode date of a hit, no caption token, no protected-set name,
and no SHA or run id that leads to the deleted material.

### 8.1 What was checked, and how

**R2 (counts and booleans printed only; no video byte, no caption, no clip name).** Secret by path.

| Check | Result |
|---|---|
| mirror `MANIFEST.json` equals the pin `MIRROR_MANIFEST` (`27d29a55…`) | yes |
| private file `~/.sign-translator-ops/private/…` and the R2 copy at `CAPTION_DROPS_KEY` both equal `CAPTION_DROPS_SHA256` (`4814fbf8…`) | yes, yes |
| private file mode / directory mode | 600 / 700 |
| `dm70_train_caption_drops.plan` rerun in memory reproduces the pinned SHA-256 byte for byte (deterministic) | yes |
| **independent recomputation** with my own code (the rule's `NearIndex`, both directions, protected copies with the secret) gives the same drop set | yes: same clips, same SRT ids (2 + 2) |
| residual hits over everything the build would write (20,390 train rows + 20,390 SRT rows) | **0** |
| `--dry-run` (the branch's own) | 20,392 kept / 35.44 h / 217 episodes; 99 clips week-excluded; 217 raw videos; drops 2 + 2; written **20,390 clips, 35.44 h, 20,390 SRT rows**; latest kept day 2022-01-28 |
| `dailymoth-train-filtered/` | still empty |

**Code, line by line:**
- **B1.** The pod build reads no evaluation text and no secret (tested, including a spy on every read). It loads the private list
  by its pinned SHA-256 and binds it to this build's inputs: the manifests SHA, the frozen eval-set SHA, the eval-set and
  protected-copy pins, the week list, and the count and SHA of the checked row ids. It refuses repeated, missing or non-kept
  ids. It drops the listed clips, `train.tsv` rows and SRT rows, and pins the counts before and after the drops.
- `MANIFEST.json` (schema `-2`) records `caption_check`, and `GuardedFetch` refuses every filtered-prefix read until that
  record checks out.
- **B2.** `caption_hits` uses the declared `NearIndex` (all four tests) in both directions, with the protected copies as keyed
  tokens. Forward-direction hits are reported only as `protected:<test>`, without the set's name.
- The reverse pass only visits evaluation texts that share a 5-gram with the caption. That loses nothing: exact, one-edit and
  Jaccard are symmetric, so the forward pass already catches them, and reverse containment needs at least 6 tokens, so the text
  always has 5-grams.
- **D1.** `_blocked` and `training_clips` exclude episode, day **and** ISO week, comparing integer dates. The build checks the
  declared week list exactly and the independent day bound (`KEPT_DAYS_BEFORE`).
- **N1–N6, N8:**
  - N1: each archive is hashed while streamed, drained, and compared with the pinned mirror `MANIFEST.json`.
  - N2: keys are normalised, `..` is refused, and mirror names are refused anywhere and in any letter case.
  - N3: days are compared as integers.
  - N4: the train rows are checked at run time.
  - N5: duplicate members are refused in all three archives.
  - N6: code identity, the source SHAs and the row counts are recorded.
  - N8: `dm70` labels are guarded too.

**Tests:**
- These five suites pass with `-W error`: `tests/test_dm70_train_filter_review.py`, `test_dailymoth_training_use.py`,
  `test_dm70_fresh_set.py`, `test_dm70_extract.py` and `test_acquire_dm70.py`.
- **Added by this re-review:**
  - `test_dotdot_through_a_symlink_is_refused`: on a directory store, `filtered/lnk/../raw/…` with `lnk` pointing into the
    mirror normalises to a harmless key but opens the mirror's archive. The `..` refusal stops it, so mutant M51 is no longer
    equivalent and is now killed.
  - `test_dropped_names_never_reach_an_output_object_or_the_log`: no dropped clip name or SRT id appears in any object the
    build writes, nor in its log.
  - `test_no_tracked_data_file_is_a_caption_drop_list`: no tracked JSON, JSONL, TSV or CSV file carries the list's kind.
  - `test_gap_a_rooted_filtered_key_is_still_checked`: strict xfail, R1 below.
  - The in-repository write probe now removes its file even when the guard is broken. Mutant M70 had left a probe file in
    `data/`; it was deleted.

**Mutants** (`python tests/mutants_dm70_train_filter.py`; 3 added: M68 reverse direction removed, M69 forward containment
removed, M70 in-repository write guard removed): **62 of 70 killed.**

The 8 survivors are redundant second checks or equivalent mutants. Each one's partner, or the combination, is killed:
- M02 and M27, as in §5;
- M09 and M47, which back each other up (M66 removes both and is killed);
- M37 and M38 (M67 removes both together with M10 and is killed);
- M50: a string day compare is a subset of the week check;
- M65: `week_key` still rejects an impossible date.

### 8.2 Privacy items (not build blockers; for the coordinator and the owner)

**P1. A committed test comment said which protected set was hit.**
- The fixture in `tests/test_dm70_train_filter_review.py` at `4b28712` annotated its synthetic one-edit caption with the
  protected set's name. It added that the R2 dry run found "one of each" of the last two kinds, which also points at which kind
  of public set held the containment hit.
- **Fixed in this commit:** the comment is neutral, and the synthetic fixture now puts a near text in both protected sets.
- **The text is still in `4b28712`'s history on the public branch.** Removing it needs a re-squash and a force-push of
  `dm70-train-filter`. That is the coordinator's call; I did not force-push.

**P2. GitHub still serves the deleted material by SHA.**
- The commits of the two deleted branches are still fetchable through the API, checked 2026-12-31. One of them holds the
  committed drop list with real clip names.
- Two Actions runs from those branches link to them, and their head-commit messages say which sets were hit. The run ids and
  SHAs were given to the coordinator outside this report.
- **Remediation** deletes public content, so it needs the owner's explicit go:
  1. cancel and delete the two runs (`gh run cancel <id>`; `gh run delete <id>`);
  2. ask GitHub Support to purge the unreachable commits and cached views of the public repository (it has 0 forks).
- My local review worktree and branch from the first pass still hold the identifiers. They are not on the remote. Deleting
  them locally is recommended.

### 8.3 Non-blocking, new

| # | Finding | Fix |
|---|---|---|
| R1 | A filtered-prefix key under another root skips the clip-name and `MANIFEST.json` checks: `sign-translator/acquisition/2026-12-29-v1/dailymoth-train-filtered/clips/<eval clip>` passes `guard_key`. A pod volume mirror under `/workspace/sign-translator/` produces exactly such keys. Mirror names are still refused anywhere. Test: `test_gap_a_rooted_filtered_key_is_still_checked` (strict xfail). | Find `dailymoth-train-filtered/` anywhere in the normalised key. Apply the name check to the part after it, and read `MANIFEST.json` at the same root. |
| R2 | The read-side `MANIFEST.json` check covers direct reads of the prefix only. A future extraction or segmentation job that turns filtered clips into states writes them elsewhere; training then reads those states, never the prefix. | That job must call `check_filtered_manifest` before its first read. Add it to the static check in `test_dailymoth_training_use.py` (every module reading `FILTERED_PREFIX` calls it). |
| R3 | The raw videos of the episodes that hold the 2 dropped captions are still written whole, so the signing of those 2 spans is in the raw bytes. Their text is not: both SRT rows are dropped. | Segmenters must cut only spans listed in `srt_allowed.tsv` (record this in `MANIFEST.json`'s note). Or drop those 2 raw videos as well (counts re-pinned). |
| R4 | `MANIFEST.json`'s `caption_check.counts_by_reason` copies reason keys that name the public set of the forward hit. It lives on private R2 and is counts only, but pod logs or later reports may quote it. | Record totals only (`dropped`), or reasons without set names. |
| R5 | N7 is unchanged: a restart re-downloads every stored object (about 12.7 GB). | As in §4. |

## 9. First run (2026-12-31): a dropped R2 read, not a truncated archive

**What happened.**
- The build ran on a CPU pod from `f1362a5`, from 00:04 to 00:35 UTC.
- It stopped in the clips pass with `tarfile.ReadError: unexpected end of data`, before its first progress line.
- At that point **1,044** clips were in `dailymoth-train-filtered/clips/`, with no `MANIFEST.json`.

**The archive is intact.** Checked from the Mac on 2026-12-31 (counts and offsets only):

| Check | Result |
|---|---|
| stored size of `unblurred_clips.tar.gz` | 5,198,903,564 B, equal to the mirror `MANIFEST.json` and to the publisher's size |
| full re-read from R2: SHA-256 | equal to the mirror `MANIFEST.json` |
| full re-read from R2: MD5 | equal to the publisher's published MD5 |
| tar walked to the end with the build's reader (`r|gz`) | no error; 48,386 regular members, equal to `manifest.tsv`'s rows |
| allowed clips present | all 20,390 |
| the 1,044 written clips vs their archive members | all 1,044 byte-identical |
| where the pod stopped | at the 1,045th allowed clip: regular member 2,251, about 244 MB into the archive (4.7%); that member read fine in the re-read |

**Verdict.** The R2 response body ended early, silently and part-way through, so tarfile saw the end of its data. This is a
transient transport failure. Nothing is truncated at the source, so no clip is unavailable and no refetch from the publisher is
needed.

**Fix** (`fetch_archive`):
- Each archive is copied to `--workdir` by ranged GETs.
- After a dropped, short or failed read, the copy resumes from the bytes already on disk, up to `DOWNLOAD_ATTEMPTS` = 8 tries
  with backoff.
- Size and SHA-256 are checked against the pinned mirror `MANIFEST.json` **before** tarfile opens the copy. A mismatch, or a body
  longer than the pinned size, deletes the copy and stops before any write.
- A verified copy from an earlier run is reused.
- Each copy is deleted after its pass unless `--keep-archives` is given. The free disk is checked first: 5.2 GB, then 23.8 GB,
  plus 1 GB.
- The tar-side SHA-256 check stays as a second check.

**Rerun.**
- The 1,044 clips already written stay where they are.
- `write_once` re-reads each one and requires it to be byte-identical to its verified archive member; the check above shows they
  are.
- **Launch with** `--workdir` on a disk with at least 25 GB free (for example the pod volume).

**Tests** (synthetic): `test_a_dropped_read_resumes_by_range_and_the_build_completes` covers the pod's silent early end, plus a
reset. It checks that the resume offsets are the bytes already held, never 0. Further tests cover:
- a persistent failure: stops before any write and keeps the partial copy for the next run;
- a corrupted resumed range: copy deleted, nothing written;
- an object longer than its pin: refused, no loop;
- a verified copy reused, and a bad copy replaced;
- too little disk;
- a rerun after a partial build: every pre-written clip is read back, and one with other bytes stops the build.

**Mutants** (`tests/mutants_dm70_train_filter.py`; M76–M83 are new): 68 of 78 are killed. All of the download mutants M76–M83 are
killed. The 10 survivors:
- the 8 redundant or equivalent ones named above;
- M39 and M40, the tar-side SHA-256 checks, now a second line behind the download check. M83 removes all three and is killed.

