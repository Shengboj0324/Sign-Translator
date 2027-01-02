# Avatar v3q handshape no-harm read against RC0 as it renders today (candidate v7)

Status: NOT DECLARED. Written 2027-01-02 for the coordinator, who declares it by replacing this status line with a `Declared YYYY-MM-DD HH:MM UTC` line and committing; the run refuses this file until then.

Code digest: `7161ca792def3cbe871ec1317ef0629f6ed76aa5a793628205d1447841e6158b`

Allocation SHA-256: `d1f2d9c31d4e0bfca7948353e7f6c826239b3f2bac959575928eb500baf9ea74`

rc0 arm key: `49c8103f83e0b3c28a411d294382ef8d85062ad0cf65152e9562dc5ad948127b`

v3q arm key: `beecf5faeb570c7aec50b02ac6c859f8bf23495a8d1edbeaab0c17e01ecf9ca6`

v3q rig identity: `13c821e9069501a05b8bcf452ca0c20c12a46a057a8565c5a2c7c3513d31579c`

## 0. Question and what adoption permits

**Candidate v3q.** Avatar v3 (skin-derived finger pivots, no hand fit, fixed thumb base) with every digit re-bound at
rest to MediaPipe's median real-hand bone ratios (`proportions="mp13"`, `signtranslator/avatar_v3/thumb.py`); the
harness arm `v3q` of `scripts/avatar_v3_render_transfer.py`, rendered by the `render_avatar_v3.py` pipeline (fill,
FILTER_V1, v3 retarget, collision on the check view, helpers, correctives; EEVEE bulk settings) through the v3-placed
selfie camera (`reports/avatar_v3_selfie_camera.json`, the pinned camera's intrinsics exactly). Its rig, scene and
exports are pinned by the v3q arm key and rig identity above (§1).

**Comparison arm: RC0 as it renders today.** Since the forearm read of 2027-01-02 (verdict `0001973a…`, ADOPT),
RC0's alias names **candidate v7**: RC0 v6's state path rendered with `forearm-roll-v1` after the collision correction
(`scripts/render_avatar_roll.py`, renderer digest `6e0caebd…`). The `rc0` arm is exactly that render path through the
pinned selfie camera: `fingerspelling_render_transfer.Avatar` with `render_avatar_roll.roll_correction()` (the harness
arm `today_roll`, the forearm read's v7 arm). It is not RC0 v6's renderer.

**Question.** Through the pinned phone-selfie grading camera, do v3q's rendered hands read as the intended letters
**no worse** than RC0's do today, with **no letter harmed**, on 15 FSboard persons that no reader and no avatar work
has read?

**Purpose.** v3q is a visual upgrade (a realistic hand and body). This read shows, before Deaf raters judge it, that
the upgrade does no harm to handshape readability. It does not ask v3q to fix RC0's letter merges (§6).

**Adoption permits one thing only:** the blinded, paired Deaf-rater comparison of RC0's avatar against v3q
(`docs/research/hand_redesign.md` §7 form, with its own bounds fixed before anyone rates). **The default avatar never
changes from this read alone.** RC0 v6's pinned avatar digest `5ea19db3…` and candidate v7's renderer digest
`6e0caebd…` are checked unchanged by the run; v3q is a new avatar version.

## 1. Frozen arms (pins)

| Pin | Value | Checked by |
|---|---|---|
| Code digest | header line | `avatar_v3q_read.code_digest()`: every tracked Python file under `scripts/` and `signtranslator/`, plus the JSON files in `CODE_FILES` (both cameras, the rig and hand-rig reports, the FSboard list, the allocation, RC0's candidate configs) |
| rc0 arm key | header line | SHA-256 of the harness's `arm_code("today_roll")`: every file RC0's render path and the forearm-roll fix depend on |
| v3q arm key | header line | SHA-256 of `arm_code("v3q")`: every v3 file, the hand-fit inputs, the Blender scene `avatar_v3_scene.blend` and the rig exports (`body`, `arms`, `hair`) outside the repository |
| v3q rig identity | header line | `avatar_v3.rig.rig_identity` of the built v3q rig (names, parents, rest, vertices, weights, faces, frame change, shapes) |
| RC0 avatar digests | `5ea19db3…` (v6), `6e0caebd…` (v7) | `rc_translate.avatar_code_digest()`, `avatar_v7_code_digest()` |
| Blender | 5.3.0, build hash 02f0899d78e3 | `render_avatar.blender_version` |

The development read (§5) ran with these same arm keys and rig (recorded in its summary): the scene `53cd645c…`, the
exports body `cd4b2b8a…`, arms `bd08cdd5…`, hair `17a4ac54…`, the v3 camera `fee1badc…` and RC0's `c4743e42…` (SHA-256 of
each camera without its placement notes).

## 2. Population: the 15 reserved FSboard persons

- **Pool:** the FSboard `daun_v3` validation/test persons of the approved, fetched list (`reports/fsboard_valtest_v1_list.json`,
  SHA-256 `1675d2e6…`; owner approval 2027-01-01 18:09 UTC; R2 `acquisition/2026-10-17-v1/fsboard-valtest-v1/`). CC BY 4.0.
  Route A's held-out persons: excluded from every L1 reader's training.
- **Allocation** (`reports/rc0_forearm_v7_allocation.json`, committed in 0b6920b at 20:51 UTC on 2027-01-01 from the list's
  metadata only, before any population byte was opened): the 15 persons of `reserved_avatar_v3` (7 validation, 8 test).
  The forearm read opened only its own half (its draw and run filter by the allocation). **Before declaration nothing
  has opened a byte of the reserved half**: no video, landmark, presence value or phrase.
- **Draw, made inside the run after declaration** (`avatar_v3q_read.draw`; landmark presence and length only, no reader).
  Per person, the list's clips in rank order (drawn 30, then the pool of 10). Each clip is cut to its annotated span
  ± 0.3 s (clipped to the video) and kept when the spelling hand is present on ≥ 85% of the annotated span's frames. The
  first **20** kept clips per person are drawn; a person with fewer than **10** kept clips is dropped. **If fewer than
  12 persons remain, the read does not run** (INVALID before rendering; no reader opens anything). The draw is stored once
  (`draw.json`) and its SHA-256 goes into the result.
- **A/A clips:** the 5 drawn clips first by SHA-256(`avatar-v3q-aa-v1:` + clip name).

## 3. Procedure (`avatar_v3q_read.py run --declared-sha <this file's SHA-256> --work-dir <dir>`)

1. **Refuses** unless: this file has the given SHA-256 and a `Declared` line in its first 4,000 bytes (and none of the
   markers of an undeclared text that `declared_rule` refuses); it pins this code digest, the allocation, both arm keys and the v3q rig identity; RC0's avatar digests are
   `5ea19db3…` and `6e0caebd…`; Blender is 5.3.0 (02f0899d78e3); the tree is clean; no result of this read is stored.
   The run uses the declaring commit's tree exactly (a separate checkout of that commit).
2. Writes the once-only R2 marker `training-runs/avatar-v3q-read/started.json` (commit, code digest, arm keys, Blender
   processes running, library versions). `--resume` continues only an interrupted read with no stored result: every
   render is redone and each resume writes a once-only `resumed-<n>.json`.
3. **Draws** (§2) after checking the FSboard MANIFEST names the approved list and every reserved video's size and MD5.
4. **Renders** both arms of every drawn clip, clip by clip, arm order alternating, then the clean extractor:
   - **One Blender process at a time** under the machine-wide lock `~/.sign-translator-ops/blender.lock.d` (mkdir = held,
     rmdir = released; other agents honour it). The process table is polled each second during a render; a render during
     which any other Blender ran is discarded and, after 60 s with no Blender on the machine (at most 2 h of waiting),
     rendered again (up to 3 times).
   - **Reproducible encode:** the H.264 encode runs with one encoder thread in both arms (`threads=1` added to the codec
     options; nothing else changed). Reason in §6.
   - A failed render is retried once. A second failure, a render still contended after 3 re-renders, or a render missing
     frames or its extraction makes the read **INVALID**. A stop request (SIGTERM) releases the lock and stops; it is never
     counted as a failed render.
5. **A/A:** after all renders, the 5 A/A clips are rendered again in both arms (their PNG frames kept on both renders).
   For every A/A clip and arm: **the encoded video, the extraction and the bundle's arrays must be identical** to the
   first render, and the decoded pixels of every frame identical **or** differing on at most **100 pixels by at most 2
   levels** per frame (measured on the kept frames). Otherwise the read is **INVALID**. Reason in §6.
6. **Reads** (only if 4–5 passed): frozen v2 aligns each source clip (CER ≤ 0.2); every letter is cropped at its
   v2-aligned span with margins of 3–10 frames (seed 20261231), kept when the source window has the spelling hand on
   ≥ 85% of frames; the same window is cut from each arm's extraction and from each arm's parity rig oracle
   (report-only). Frozen L1 v3 (`l1v3-a` epoch 106, SHA `6ff25828…`) reads source, both arms and both oracles (decides);
   frozen L1 v2 (`l1v2-a` epoch 116, SHA `516d83b3…`) reads each arm's whole render (full-clip CER, V2).
7. Applies §4 in code; writes `result.json` and `verdict.json` once to R2 `training-runs/avatar-v3q-read/`. Read once,
   never re-run. An INVALID or failed read is reported as such. Renders go to R2 `renders/avatar-v3q-read-<date>/` with an
   INDEX.json.

## 4. Decision

Per-person values, every person weighted equally; Student t one-sided 97.5% (`hand_transfer_test.t_bounds`, `harm_p`,
`holm`). **Adopt only if T1, T3 (T3a and T3b) and V2 all pass and nothing made the read INVALID.**

| Test | Quantity | Passes when |
|---|---|---|
| **T1** non-inferiority | per-person letter accuracy, v3q − rc0 (frozen L1 v3) | t **lower** bound ≥ **−0.02** |
| **T3a** confident per-letter harm | for every letter with ≥ 20 crops: per-person change in that letter's accuracy | no Holm-corrected (family α 0.025) confident harm below **−0.05** |
| **T3b** large per-letter drop | for every letter with ≥ 30 crops: that letter's accuracy change over its pooled crops, v3q − rc0 | no letter at or below **−0.15** |
| **V2** second reader | per-person change in frozen v2's full-clip CER, v3q − rc0 (higher is worse) | t **upper** bound ≤ **+0.02**. Missing readings or no bound: **INVALID** |

Also **INVALID**: fewer than 12 persons with crops; any clip that cannot be read.

**If the read is INVALID.** An INVALID found before any letter is read (the draw leaves fewer than 12 persons, render
failures, contention, the A/A) leaves no reader outcome seen: the reserved persons may serve a re-declared read with the
cause fixed and the failure reported (their landmark presence will have been read by the draw). An INVALID found after
reading (missing readings, fewer than 12 persons with crops, a clip that cannot be read) spends the reserved persons; no
FSboard validation/test person would then remain for a re-run.

**Report-only** (pre-declared; none decides):
- **T2, the named F064 merges** (S→A, E→N, M→N, O→N, D→L, Y→I, I→Y): per-person merge rate among crops of those
  intended letters, v3q − rc0, its t bounds, the per-merge counts, and whether the earlier bound (upper ≤ −0.35 × rc0's
  mean rate) would have passed;
- per-letter accuracy and confusions of both arms; per-letter precision for A, N, L, I, O, M, E, S, D, Y (T4);
- both arms' parity rig-oracle accuracy and the render − oracle gaps; source accuracy; v2's isolated-crop readings.

## 5. Development numbers and power

**Quiet development read** (`avatar_v3q_read.py dev`, 2027-01-02 10:04–11:41 UTC, commit 9a2a5fd; rt-v2 gate clips 1–40,
16 development persons, 508 crops; exactly §3's rendering and reading; `reports/avatar_v3q_dev_summary.json`, R2
`renders/avatar-v3q-dev-2027-01-02/`). Development persons were read by all earlier hand work and mp13 was chosen on them.

| | rc0 (RC0 today, v7) | v3q | v3q − rc0 |
|---|---|---|---|
| frozen L1 v3 accuracy [95% person bootstrap] | 0.821 [0.779, 0.849] | 0.854 [0.810, 0.880] | +0.033 [−0.008, +0.065] |
| T1: per-person t (16 persons) | | | mean +0.036, lower **−0.016** (passes) |
| T3a / T3b (rule bounds) | | | no harm (9 letters tested) / no drop (8 letters with ≥ 30 crops; Y has 10 crops, untested) |
| **V2**: frozen v2 full-clip CER (39 clips) | 0.046 | 0.059 | per-person mean +0.031, upper **+0.088: fails** |
| parity rig oracle accuracy (report-only) | 0.770 | 0.870 | |
| crops read differently | | | 81 of 508 |

- Source 0.951. Per letter (crops; rc0 → v3q): E (62) 0.63 → 0.85, R (44) 0.66 → 0.86, D (17) 0.35 → 0.47, A (42) 0.95 → 0.90,
  N (37) 0.95 → 0.89, I (32) 0.91 → 0.88, K (8) 0.88 → 0.75, **Y (10) 0.90 → 0.60** (Y→I 4).
- **T2 (report-only):** named-merge rate 0.107 → 0.076 per person (t mean −0.031, upper +0.015; the earlier bound −0.038
  would fail). E→N 9 → 0, S→A 6 → 4, D→L 2 → 4, Y→I 1 → 4, I→Y 1 → 1, O→N 1 → 1.
- **V2 detail:** of 39 clips, 25 have the same full-clip CER in both arms, 5 are better under v3q, 9 worse; the mean per-clip
  change is +0.013 (median 0), and one clip (person a72e) goes 0.077 → 0.462. MediaPipe finds the spelling hand slightly less
  often in v3q's renders (mean presence 0.982 vs 0.992; that clip 0.951 vs 0.988).
- Checks: every render complete; 1 render discarded for contention and redone; A/A (5 clips × 2 arms): RC0 identical in
  pixels, bundle, video and extraction; v3q identical in bundle, video and extraction, and within the pixel tolerance
  (3 clips with 1–2 frames differing by one pixel, one level).

**Power** (`avatar_v3q_read.py simulate`, `reports/avatar_v3q_power.json`, 1,000 repetitions per scenario). Persons drawn
with replacement from the forearm read's 14 FSboard persons (their real crops, letters and RC0 v7 readings); each person's
clips resampled to the stated count. **Null:** per crop the other arm's correctness equals RC0's except with the letter's
development discordance (pooled 0.136, shrunk per letter), and the arm labels are swapped at random, so each person's
expected change is 0. **Observed:** the null plus the development per-letter changes (shrunk, 10 pseudo-crops). **V2:** the
39 development per-clip CER changes resampled per clip (centred for the null; raw for observed). Harms: `shift` turns a
share of v3q's right reads wrong on every letter; a letter harm does so on one letter.

| Scenario (persons × clips) | adopt | T1 | T3a | T3b | V2 |
|---|---|---|---|---|---|
| **null, 15 × 20** | **0.817** | 0.876 | 1.000 | 0.990 | 0.941 |
| **observed development effect, 15 × 20** | **0.163** | 1.000 | 0.996 | 0.657 (Y fails 33%) | **0.260** |
| null, true −0.02 / −0.03 / −0.05 on every letter, 15 × 20 | 0.031 / 0.001 / 0.000 | 0.035 / 0.001 / 0 | | | |
| **Y loses 0.30** (as on development), 15 × 20 | **0.027** | 0.567 | 0.858 | **0.038** (Y caught 96%) | 0.925 |
| Y loses 0.15, 15 × 20 | 0.420 | 0.731 | 0.987 | 0.589 | 0.925 |
| E loses 0.15 / 0.30, 15 × 20 | 0.068 / 0.000 | | | | |
| V2: every clip's CER +0.01 / +0.02 / +0.03, 15 × 20 | 0.382 / 0.028 / 0.000 | | | | 0.443 / 0.030 / 0.000 |
| null, 15 × 15 / 15 × 10 / 12 × 10 (attrition) | 0.626 / 0.421 / 0.284 | 0.746 / 0.619 / 0.469 | | | 0.850 / 0.710 / 0.620 |
| Y loses 0.30, 15 × 10 / 12 × 10 | 0.076 / 0.105 | | | 0.231 / 0.508 | |

- **Design of T3b** (same file, rows `design: t3b_*`; chosen on the null and the Y-harm rows only). At 15 × 20, false fails
  under the null / Y drop of 0.30 caught: floor 15 crops, −0.15: 5.9% / 96%; floor 20: 3.3% / 96%; **floor 30: 1.0% / 96%**;
  floor 30, −0.20: 0.1% / 86%; floor 30, −0.10: 10.5% / 99%. **Without T3b a Y drop of 0.30 is adopted 46% of the time**
  (T3a catches it 14%).
- **20 clips per person** were chosen on this table: at 10 clips the null adopts only 42% and T3b catches the Y drop 77%.
- **Forecast.** Under the observed development effect the read adopts about 16%: T1 passes, but V2 fails about 74% and
  the Y drop fails T3b about 33%. **As declared, this read is more likely than not to not adopt v3q** unless v3q's
  full-clip v2 reading and Y do better on FSboard persons than on the development persons.
- Caveats: the forearm half's persons stand in for the reserved half; duplicated clips (20 drawn from 10 read) understate
  clip variety; the V2 distribution comes from 39 development clips, one of them an outlier.

## 6. Disclosure

- **Where this rule comes from.** It follows the earlier, undeclared text `reports/avatar_v3_declared_test_draft.md`
  (§5b, candidate v3q) and, for its mechanics, the declared forearm read `reports/rc0_forearm_v7_rule.md` (quiet serial
  rendering, one-thread encode, A/A, once-only R2 writes, full-clip V2). Changes from the earlier text:
  - **T2 became report-only, after development results were seen.** The earlier text required v3q to cut the named
    merges by 35% (superiority). On development persons v3q was non-inferior but did not cut them (Y→I rose 0 → 4), so
    under that text it could not pass. The coordinator decided (2027-01-02) that T2 is report-only, because this read's
    purpose is to show the visual upgrade does no harm to handshape readability before Deaf raters judge it; a merge fix
    is not what v3q claims. **This change was made after the development numbers for v3q had been seen, and it makes
    adoption easier.** To compensate, the per-letter harm guard was strengthened (T3b, next item), and T2's quantities and
    the earlier bound's outcome are still computed and reported.
  - **T3b was added, after development results were seen.** On development persons Y fell from 0.90 to 0.60 (10 crops;
    Y→I). The Holm test (T3a) cannot catch a drop of that size at this population's size (§5: Y has about 2–5 crops per
    person), so a letter could lose 30 points unnoticed. T3b fails the read on any letter with at least 30 crops whose pooled
    accuracy drops by 0.15 or more. Its floor and threshold were chosen from the power simulation (§5: false fails under the null, and
    detection of a Y-sized drop), not from v3q's development per-letter values. T3b makes adoption harder.
  - **V2 reads whole clips** (as the forearm read's V2): frozen v2 cannot read isolated letters (2–4% on development crops),
    so the earlier text's crop-level V2 could not fail for a real reason.
  - **The comparison arm is RC0 as it renders today** (candidate v7), not RC0 v6's renderer: the forearm read adopted v7
    on 2027-01-02 before this rule was written.
  - **Population.** The earlier text planned all 30 FSboard persons. The owner approved the fetch on 2027-01-01; the
    forearm read then took half (allocation committed before any byte was read) and reserved 15 for this read.
  - **The draw runs inside the declared run**, so no byte of the reserved persons (not even landmark presence) is opened
    before declaration. Consequence: the person and clip counts are not known at declaration; §5's attrition scenarios
    cover them, and fewer than 12 persons stops the read before any reader.
- **Reproducibility.** The run-to-run noise of earlier reads came from the H.264 encoder's frame threads (the forearm
  read, 2027-01-01: the same frames encoded twice decode to different pictures on 73 of 78 frames; one thread: byte
  identical). Both arms here encode with one thread. **New finding (development, 2027-01-02): v3's EEVEE render is not
  exactly pixel-reproducible.** RC0's arm re-rendered 5 of 5 A/A clips pixel-identical; v3q's differed on 3 of 5 clips,
  in 1–2 frames each, always frames 38–40, always a single pixel by a single level (of 921,600 pixels). The encoded
  videos and extractions were still byte-identical in every case. So the A/A keeps the forearm read's identity
  requirement on what the readers consume (video, extraction) and on the bundle, and tolerates at most 100 pixels by at
  most 2 levels per frame in the PNGs. This tolerance was set after seeing the development A/A and before any population
  byte was read. If such a pixel ever changes the encoded video, the A/A fails and the read is INVALID before any
  letter is read (the population is then still unread by any reader).
- **Development persons are not independent of v3q.** v3's camera and the mp13 proportions were chosen among several
  arms on the same 16 development persons, so development numbers are optimistic for v3q; the power simulation uses them
  only for the between-arm discordance (the null) and the observed-effect scenario.
- **The power base uses the forearm half.** The simulation draws FSboard-shaped persons from the forearm read's 14
  persons (their real crops, letters and RC0 v7 readings, `reports/rc0_forearm_v7_result.json`); those persons are
  already spent for avatar work and are not part of this read.
- **Two readers, both frozen**, neither trained or tuned here.
- **Fairness.** Both arms render the same source state. They differ in avatar, camera placement (each avatar's own face
  framing; same intrinsics) and EEVEE settings (RC0's own settings; v3's bulk settings). The source states carry no face
  channels, so both render a neutral face.
- **What a pass does not show.** Only fingerspelled letters through a phone-selfie camera are read. Lexical signs, the
  interpreter-frame product render, the face and appearance are not read by any instrument here; that is what the
  Deaf-rater comparison is for.
- **The reserved persons after this read** are read through an avatar and at source level; they can no longer serve as
  untouched L1 test persons. No FSboard validation/test person then remains unread.

## 7. Cost

Mac only, $0 compute (no pod). Development pace: 40 clips (both arms) in 83 minutes, about 2.1 minutes per clip with the
shared render lock; FSboard clips are the same length (164 vs 159 frames). The expected draw (about 14 persons × up to 20
clips, about 265 clips; §5) takes about 9–10 hours of rendering plus the A/A and the reading, longer if other agents
hold the lock. Renders (about 4 GB, most of it the A/A clips' kept PNG frames) go to R2 `renders/avatar-v3q-read-<date>/` with an INDEX.json.
