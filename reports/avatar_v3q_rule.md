# Avatar v3q handshape no-harm read against RC0 as it renders today (candidate v7)

Status: NOT DECLARED. PINS STALE since 3cd06f0 (coordinator 2027-01-02: do not declare; development fixes v3qc/v3qs/v3qt in progress; the candidate, pins, §5 and the power table must be re-frozen and re-reviewed before any declaration). Written 2027-01-02 for the coordinator. To declare: replace this whole line with one line of the exact form `Declared YYYY-MM-DD HH:MM UTC` (optionally followed by text), commit, and run from a checkout of that commit. The run refuses this file while this line (or the word "draft") is in its first 4,000 bytes.

Code digest: `3750206e9a04cfddd97e67d7934c7098ec1ee7a8bd2009ecdb65cb770fe90e31`

Allocation SHA-256: `d1f2d9c31d4e0bfca7948353e7f6c826239b3f2bac959575928eb500baf9ea74`

rc0 arm key: `16848ad3693153a8a37e708a506fe03625fba1a8f4aac4f04841d9dd8da3798f`

v3q arm key: `c04d4b642c15e6a548c271047cb15d464e45c47febe8a40bf53b996484da5d85`

v3q rig identity: `13c821e9069501a05b8bcf452ca0c20c12a46a057a8565c5a2c7c3513d31579c`

Library versions: `1a433f23bc406366b4da85af8f399e6cb1958511ef8e54924527ba0833d76600`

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
| rc0 arm key | header line | SHA-256 over the harness's `arm_code("today_roll")` (every file RC0's render path and the forearm-roll fix depend on) and the digest of RC0's MakeHuman intake (52 git-tracked asset files: meshes, rigs, textures, wardrobe) |
| v3q arm key | header line | SHA-256 over `arm_code("v3q")` (every v3 file, the hand-fit inputs, the Blender scene `avatar_v3_scene.blend` and the rig exports `body`, `arms`, `hair` outside the repository) and the digest of the avatar package's 211 PNG textures (the scene loads them by file path at render time; they are not packed into the .blend) |
| v3q rig identity | header line | `avatar_v3.rig.rig_identity` of the built v3q rig (names, parents, rest, vertices, weights, faces, frame change, shapes) |
| RC0 avatar digests | `5ea19db3…` (v6), `6e0caebd…` (v7) | `rc_translate.avatar_code_digest()`, `avatar_v7_code_digest()` |
| Blender | 5.3.0, build hash 02f0899d78e3 | `render_avatar.blender_version` |
| Library versions | header line | SHA-256 of the Blender, PyAV, FFmpeg libraries, MediaPipe, torch, numpy, Python and macOS versions (Blender 5.3.0, PyAV 18.0.0, MediaPipe 1.1.1, torch 2.13.0, numpy 2.5.1, Python 3.12.16, macOS 27.3.1): the development read's, exactly |

The development read (§5) ran with the same code parts of both arm keys (`arm_code` SHA-256 `49c8103f…` and `beecf5fa…`,
recorded in its summary; the asset digests were added to the keys after the review), the same rig and library versions: the scene `53cd645c…`, the
exports body `cd4b2b8a…`, arms `bd08cdd5…`, hair `17a4ac54…`, the v3 camera `fee1badc…` and RC0's `c4743e42…` (SHA-256 of
each camera without its placement notes).

## 2. Population: the 15 reserved FSboard persons

- **Pool:** the FSboard `daun_v3` validation/test persons of the approved, fetched list (`reports/fsboard_valtest_v1_list.json`,
  SHA-256 `1675d2e6…`; owner approval 2027-01-01 18:09 UTC; R2 `acquisition/2026-10-17-v1/fsboard-valtest-v1/`). CC BY 4.0.
  Route A's held-out persons: excluded from every L1 reader's training.
- **Allocation** (`reports/rc0_forearm_v7_allocation.json`, committed in 0b6920b at 20:51 UTC on 2027-01-01 from the list's
  metadata only, before any population byte was opened): the 15 persons of `reserved_avatar_v3` (7 validation, 8 test).
  The forearm read used only its own half (its draw and run filter by the allocation). **Before declaration no analysis
  and no reader has read any value of the reserved half** (no landmark, presence value, phrase or reading). Their bytes
  were handled only in bulk: the approved fetch downloaded the videos and extracted landmarks for all 30 persons, and the
  forearm read loaded FSboard's whole metadata files to look up its own phrases.
- **Draw, made inside the run after declaration** (`avatar_v3q_read.draw`; landmark presence and length only, no reader).
  Per person, the list's clips in rank order (drawn 30, then the pool of 10). Each clip is cut to its annotated span
  ± 0.3 s (clipped to the video) and kept when the spelling hand is present on ≥ 85% of the annotated span's frames. The
  first **20** kept clips per person are drawn; a person with fewer than **10** kept clips is dropped. **If fewer than
  12 persons remain, the read does not run** (INVALID before rendering; no reader opens anything). The draw is stored once
  (`draw.json`) and its SHA-256 goes into the result.
- **A/A clips:** the 5 drawn clips first by SHA-256(`avatar-v3q-aa-v1:` + clip name).

## 3. Procedure (`avatar_v3q_read.py run --declared-sha <this file's SHA-256> --work-dir <dir>`)

1. **Refuses** unless: this file has the given SHA-256, a line `Declared YYYY-MM-DD HH:MM UTC` in its first 4,000
   bytes, and neither "draft" nor "not declared" there; it pins this code digest, the allocation, both arm keys, the
   v3q rig identity and the library versions; RC0's avatar digests are `5ea19db3…` and `6e0caebd…`; Blender is 5.3.0
   (02f0899d78e3); the tree is clean; **HEAD is the commit that last changed this file** (the declaring commit; run from
   a separate checkout of it); no result of this read is stored; both frozen readers download and match their pinned
   SHA-256 (checked here, before anything starts, so a reader failure cannot strand 10 hours of renders).
2. Writes the once-only R2 marker `training-runs/avatar-v3q-read/started.json` (commit, code digest, arm keys, Blender
   processes running, library versions). `--resume` continues only an interrupted read with no stored result, and only
   if the stored marker's rule SHA-256, code digest, commit and arm keys equal the current ones; every render is redone
   and each resume writes a once-only `resumed-<n>.json`.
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
   frozen L1 v2 (`l1v2-a` epoch 116, SHA `516d83b3…`) reads each arm's whole render (full-clip CER, V2) for every clip
   whose source passed the alignment (a clip whose source v2 misreads, CER > 0.2, contributes neither crops nor V2).
7. Applies §4 in code; writes `result.json` and then `verdict.json` once to R2 `training-runs/avatar-v3q-read/`. Read
   once, never re-run. An INVALID or failed read is reported as such. If the run stops between the two writes, the
   verdict is written by hand from the stored result and the gap reported.
8. **By hand after the run** (no code does it): the renders are uploaded in full to R2 `renders/avatar-v3q-read-<date>/`
   with an INDEX.json (`scripts/store_local_files.py`).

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
`renders/avatar-v3q-dev-2027-01-02/`, INDEX.json, 4,354 files). Development persons were read by all earlier hand work and mp13 was chosen on them.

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
expected change is 0 and both arms share the person's own reading quality (the swap pulls each letter's accuracy towards
1/2 by half its discordance, e.g. Y 0.886 → 0.80, E 0.64 → 0.61; harms are scaled to that). **Observed:** the null plus
the development per-letter changes (shrunk, 10 pseudo-crops). **V2:** the 39 development per-clip CER changes resampled
per clip (centred for the null; raw for observed). **Person spread:** a per-person random change of v3q's accuracy,
N(0, σ), and of its CER change, N(0, σ₂), i.e. persons differing in how much v3q helps or hurts them. Development
estimates, beyond crop sampling: **σ ≈ 0.053–0.060, σ₂ ≈ 0.08** (method of moments: the per-person mean gain's variance,
after removing each letter's development change, minus the variance crop sampling alone gives, 0.0089 − 0.0060; the
reviewer's estimate 0.060; the CER change 0.0117 − 0.0050; 16 persons with 1–10 clips; both very noisy, and possibly
inflated by clip effects in persons with 1–2 clips, though no clip-level excess was detectable). The table is given at
no spread, half the estimate and the estimate.

| Scenario, 15 persons × 20 clips | adopt, σ = 0 | adopt, σ = 0.03, σ₂ = 0.04 | adopt, σ = 0.053, σ₂ = 0.08 |
|---|---|---|---|
| **null: v3q exactly as readable as RC0** | **0.817** (T1 0.876, V2 0.941) | **0.177** (T1 0.447, V2 0.413) | **0.029** (T1 0.234, V2 0.161) |
| **observed development effect** | **0.144** (T1 1.000, T3b 0.589: Y fails 40%, V2 0.260) | 0.045 | 0.031 |
| true −0.02 / −0.03 / −0.05 on every letter | 0.022 / 0.001 / 0.000 | 0.012 / 0.001 / 0.000 | 0.001 / 0.001 / 0.000 |
| **Y 0.80 → 0.50** (the development drop) | **0.012** (T3b catches Y 98.6%) | 0.006 | 0.001 |
| Y 0.80 → 0.65 | 0.362 (Y caught 49%) | 0.077 | 0.016 |
| E loses 0.15 / 0.30 | 0.057 / 0.000 | 0.011 / 0.000 | 0.003 / 0.000 |
| V2: every clip's CER +0.01 / +0.02 / +0.03 | 0.382 / 0.028 / 0.000 | 0.054 / 0.011 / 0.002 | 0.016 / 0.005 / 0.002 |

| Null, fewer clips or persons (attrition) | σ = 0 | σ = 0.03 | σ = 0.053 |
|---|---|---|---|
| 15 × 15 | 0.626 | 0.150 | 0.031 |
| 15 × 10 | 0.420 | 0.105 | 0.021 |
| 12 × 10 | 0.284 | 0.069 | 0.014 |

- **Design of T3b** (rows `design: t3b_*`, σ = 0, chosen on the null and the Y-drop rows). At 15 × 20, false fails under
  the null / Y 0.80 → 0.50 caught: floor 15 crops, −0.15: 6.1% / 98.6%; floor 20: 3.5% / 98.6%; **floor 30: 1.0% /
  98.6%**; floor 30, −0.20: 0.1% / 93.8%; floor 30, −0.10: 11.6% / 99.9%. **Without T3b the Y drop is adopted 40% of
  the time** (T3a catches it 19%).
- **20 clips per person** were chosen on this table: at 10 clips the null adopts 42% (σ = 0) and T3b catches the Y drop
  79.5%. More clips cannot remove person spread; only more persons could, and there are no more.
- **The read can fail a harmless v3q.** If persons really differ in v3q's effect as much as the development estimate,
  a v3q exactly as readable as RC0 is adopted about 3% of the time (18% at half the estimate), mostly through V2 and
  T1. A NOT ADOPTED verdict is then weak evidence of harm. For the modelled harms of −0.02 and larger on every letter and
  letter drops of 0.30, false adoption stays at most 2.2% in every spread setting. Smaller single-letter harms can pass:
  at σ = 0, Y 0.80 → 0.65 is adopted 36% and E −0.15 5.7%.
- **Forecast.** Under the observed development effect the read adopts about 3–14%, depending on the spread: T1 passes
  (0.91–1.00), but V2 fails (passes 0.05–0.26) and the Y drop fails T3b about 40%. **As declared, this read will most
  likely not adopt v3q.**
- Caveats: the forearm half's persons stand in for the reserved half; duplicated clips (20 drawn from 10 read) understate
  clip variety; the V2 distribution comes from 39 development clips, one of them an outlier (0.077 → 0.462).

## 6. Disclosure

- **Where this rule comes from.** It follows the earlier, undeclared text `reports/avatar_v3_declared_test_draft.md`
  (§5b, candidate v3q) and, for its mechanics, the declared forearm read `reports/rc0_forearm_v7_rule.md` (quiet serial
  rendering, one-thread encode, A/A, once-only R2 writes, full-clip V2). Changes from the earlier text:
  - **T2 became report-only, after development results were seen.** The earlier text required v3q to cut the named
    merges by 35% with confidence (superiority). On development persons v3q was non-inferior but did not meet that: on
    the earlier text's read the named merges did not fall; on this rule's development read their rate fell 0.107 → 0.076
    (E→N 9 → 0) but not with confidence (upper bound +0.015 against −0.038), while D→L and Y→I rose. So under that text
    it would almost surely fail. The coordinator decided (2027-01-02) that T2 is report-only, because this read's
    purpose is to show the visual upgrade does no harm to handshape readability before Deaf raters judge it; a merge fix
    is not what v3q claims. **This change was made after the development numbers for v3q had been seen, and it makes
    adoption easier.** To compensate, the per-letter harm guard was strengthened (T3b, next item), and T2's quantities and
    the earlier bound's outcome are still computed and reported.
  - **T3b was added, after development results were seen.** On development persons Y fell from 0.90 to 0.60 (10 crops;
    Y→I). The Holm test (T3a) cannot catch a drop of that size at this population's size (§5: Y has about 2–5 crops per
    person), so a letter could lose 30 points unnoticed. T3b fails the read on any letter with at least 30 crops whose
    pooled accuracy drops by 0.15 or more. It was designed to catch a drop the size of v3q's development Y drop (0.30)
    with about 1% false fails when the arms do not differ (§5 design rows). The development run's code had a floor of
    15 crops; after the first power run the floor was raised to 30, which lowers false fails (6.1% → 1.0%) and so is
    easier for v3q than a floor of 15, while a Y-sized drop is caught equally often (98.6%). T3b as a whole makes adoption
    harder.
  - **V2 changed both its input and its logic.** Input: whole clips (as the forearm read's V2), because frozen v2
    cannot read isolated letters (2–4% on development crops), so the earlier text's crop-level V2 could not fail for a
    real reason. Logic: the earlier text failed only on confident harm (crop accuracy's upper bound below −0.02); here
    v3q must show non-inferiority (the CER change's upper bound ≤ +0.02), the declared forearm read's form. This form was
    in this read's code before its development run, but the earlier thumb-branch development numbers were known. **It
    makes adoption harder, and it is the condition v3q fails on development persons** (§5).
  - **The minimum population fell from 24 persons to 12**, because the population was halved (next items); the power
    table covers 12 persons.
  - **The comparison arm is RC0 as it renders today** (candidate v7), not RC0 v6's renderer: the forearm read adopted v7
    on 2027-01-02 before this rule was written.
  - **Population.** The earlier text planned all 30 FSboard persons. The owner approved the fetch on 2027-01-01; the
    forearm read then took half (allocation committed before any byte was read) and reserved 15 for this read.
  - **The draw runs inside the declared run**, so no value of the reserved persons (not even landmark presence) is read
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
- **Every arm read on the 16 development persons (a running list; each is a selection on the same data, so every
  development number here is optimistic, and the declared read on fresh persons is the real test).** Letter accuracy
  on the 40 development clips (RC0 v6 0.827 / 0.817; RC0 v7 0.821):
  - avatar v3 branch, rounds 1-3 (2026-12/2027-01-01): v3 package pivots 0.594; + d1 hand fit 0.463; skin pivots
    0.778; skin pivots + d1 fit 0.740; skin pivots with the forearm-roll fix (round 3) 0.780. `skin_mcp` (v3m) was
    checked geometrically only, never letter-read.
  - branch avatar-v3-thumb (2027-01-01): v3t (movable thumb base, exploratory batch); v3q (mp13; 0.852 exploratory,
    0.860 and 0.860 quiet); v3uq (movable-skin base + mp13, 0.821 quiet). v3r (dev40) and v3u were rendered but cut
    before any read.
  - this branch (2027-01-02; one Blender at a time, one-thread encode; all renders in R2): v3q re-measured 0.854;
    v3qc (mp13c digit lengths + shifted camera) 0.827; **v3qs (mp13 + shifted camera) 0.866, the candidate since the
    coordinator's decision of 2027-01-02**; v3qt (mp13t thumb-scaled + shifted camera) 0.821; v3qh (mp13, camera
    matching RC0's hand position and size) 0.850; v3qy (v3qs + thumb aim after the collision correction) 0.858; v3qz
    (thumb aim before it) renders byte-identical to v3qy. The shifted camera and the digit calibrations were set on the
    8 rt-v1 calibration clips (never letter-read; 5 of their 7 persons are development persons); the choice among arms
    was made on the development letter reads.
- **Independent review** (2027-01-02, one reviewer given only the code and this rule): GO WITH FIXES; re-review of the
  fixes: GO (three wording nits, applied). Applied: T3b
  compares whole counts (a difference of float means missed exact −0.15 drops); the power simulation gained the person
  spread (the table without it was much too optimistic for T1 and V2) and harm labels on the post-swap accuracy; the
  arm keys cover RC0's MakeHuman intake and the v3 package textures (loaded by path at render time); both readers are
  fetched and checked before the start marker; `--resume` must match the started read; the guard also refuses "not
  declared" and requires HEAD to be the declaring commit; the library versions are pinned; this section's wording on V2,
  T3b, the minimum persons and the population's bytes. No bound was changed by the review.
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
