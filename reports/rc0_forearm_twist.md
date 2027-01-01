# RC0 forearm twist: investigation, fix, and adoption path

Branch `rc0-forearm-twist`, started 2027-01-01 15:06 UTC from origin/main e8d5389. RC0 itself is unchanged: RC0 v6, avatar
digest `5ea19db3…`, and the v4/v5/v6 pin files are byte-identical (tested). The fix is opt-in and sits outside RC0's avatar
code closure. It was not declared and not merged.

## 1. The defect (confirmed)

`signtranslator/avatar_render/retarget.py` (`retarget_state`) gives `lowerarm02` half of the hand's twist about the
forearm axis:

```python
angle = _twist_about(relative, np.array([0., 1., 0.]))          # 2 * atan2(p, w)
share = _expmap(np.array([0., 1., 0.]) * (FOREARM_TWIST_SHARE * angle)[:, None])
```

- SciPy's `Rotation.as_quat()` is not canonicalised, so `w` can be negative. `2·atan2(p, w)` then returns θ ± 360° for
  the same roll.
- The hand is still posed by its own world rotation, but `lowerarm02` receives θ/2 ± 180°.
- The distal forearm skin is turned half a turn the wrong way. It collapses to a pinched, candy-wrapper wrist.
- Which frames are hit depends on the quaternion's sign, so the forearm also snaps by 180° between neighbouring frames.

**Reproduction.** On the ten RC0 v6 demo states (`renders/rc0-demo-v6-2027-01-01/`, SHA-checked), **115 of 1,392
side-frames (8.3%)** have |θ| > 180°. This matches the avatar v3 agent's count exactly. The count is measured on the
filled and filtered state, which is the one the render uses; the raw state gives 113.

## 2. How large it is on development outputs

**Development set.** `dm70-fresh-v1-dev` (927 development captions, R2
`round20/dm70-fresh-v1/inputs/dm70-fresh-v1-dev.json`), composed by `rc_translate.py translate --config rc0
--require-switch --no-render --missing fail`. **429 states** were composed (36,082 frames). The other 498 captions
needed a word that no stored cache holds; they were skipped rather than generated on CPU.

- This selects captions whose words are all cached. The defect depends on the hand motion, not on the caption.
- The demo rate (8.3%) and the development rate (8.35%) agree.
- Texts are not stored or committed anywhere. Nothing from How2Sign test or c00, the rater draw or the protected sets
  was read.

| | demo (10) | dev (429) |
|---|---|---|
| side-frames | 1,392 | 72,164 |
| long way round (RC0 gives 180° extra) | **115 (8.3%)** | **6,025 (8.35%)**: left 4,760 (13.2%), right 1,265 (3.5%) |
| states with at least one long-way frame | 10 of 10 have a long-way or out-of-range frame | 326 of 429 |
| anatomical roll outside −80°..+87° | 123 | 10,233 (14.2%) |
| frames the fix changes (long way or out of range) | 169 | 11,691 (16.2%), in 381 of 429 states |
| frame-to-frame `lowerarm02` jumps > 30°: RC0 → fixed | 39 → 4 | 1,934 → 336 |

- Long-way frames cluster at large rolls: 4,567 of the 6,025 are also out of range. SciPy makes `w` negative when the
  roll is large.
- The 336 jumps that remain have two sources:
  - the generated hand itself turning fast;
  - a roll re-entering the range from the other end.

**Fingerspelling clips.** These are the rt-v2 gate clips 1–40, the development clips of the render-transfer letter
read, run through RC0's production path without rendering. They have 12,728 side-frames: 7 are long-way, 563 are out of
range, and 565 are changed. 24 of 40 clips change. On letters, the fix acts mostly through the range limit, at
pronation just past −80°. The figures are the same under the pre-review and final limit rules.

## 3. Is it visible, and what does it change?

**Visible: yes.** Demo clips v1-08, v1-02 and v1-09 were rendered with RC0 (`render_avatar.py`) and with the fix
(`render_avatar_roll.py`), on the same Mac and with the same Blender 5.3.0.

- **The local RC0 frames are pixel-identical to the stored production demo frames** (v1-08, 5 frames checked).
- On every frame where the fix leaves the roll alone, the fixed render is **pixel-identical** to RC0's: 67/104,
  37/68 and 42/58 frames. The exception is v1-09 frame 0, where 1 pixel differs by 1 level (EEVEE first-frame noise;
  the roll is unchanged there).
- The changed frames are 37, 31 and 15. Each differs in at most 3,553, 4,103 and 4,242 pixels (more than 8 levels, out
  of 768 × 768), all on the forearm, wrist, sleeve cuff and heel of the hand.
- On those frames RC0 draws a pinched, collapsed wrist, sometimes with the skin turned inside out at the cuff. The
  fixed render draws a normal forearm.
- Side-by-side frames and videos: R2 `renders/rc0-forearm-twist-2027-01-01/` (§7).

**Joint positions: unchanged.** The fix runs after RC0's collision correction (§4). On all 10 demo and 429 development
states:

- every joint position of the drawn skeleton is equal within **3.6e-13 mm**. This includes the render's arm and hand
  points (shoulders, elbows, wrists and the 21 hand points per hand, as `retarget.rest_landmarks` defines them);
- **the only bones whose world rotation changes are `lowerarm02.L/R`**, turned about their own axis. Every bone direction,
  `lowerarm02`'s included, is unchanged;
- the only local rotations that change are those of `lowerarm02` and `wrist`; the wrist's world rotation is kept.

Why this holds:

- the wrist head lies on `lowerarm02`'s axis (off-axis offset 5e-17 units);
- `lowerarm02` has one child, the wrist, which is driven in world space;
- the collision correction never sees the fix.

**Skin: changed.** Skinned vertices weighted to `lowerarm02` move by up to **41 mm**. That is 305 body vertices per side
that move more than 1 mm, in 8,595 of 36,082 development frames. These vertices are:

- the forearm, the wrist and the sleeve cuff (150 top vertices per side);
- 69 body vertices per side whose dominant bone is a hand bone, near the wrist and the thumb base (weight at most
  0.474).

**What the instruments read:**

- **The back-translator (v1, 48 FK points), the state-to-text reader and the recognisers read the generated state.**
  `rc_translate` saves the state, with its SHA-256, before it starts the renderer. The fix runs inside the renderer and
  writes no state. **Their inputs are byte-identical.** The same holds for every state-level guard: BLEU,
  comprehension, negation, the wrist span, timing and the wrist guards.
- **The render's own checks:**
  - direction errors and acceptance read bone directions, which are unchanged;
  - the mirror checks read joint positions, which are unchanged;
  - the collision correction's moves are unchanged, because it runs on RC0's pose.
- **Hands covered by the body after correction.** This is a report-only figure. 60 of the collision field's hand
  vertices carry `lowerarm02` weight, so it moves slightly: the frames with any covered hand vertex go from **323 to
  329** of 36,082 development frames, and the mean covered share from 0.0889% to 0.0890%. The wrapper records these on
  the fixed pose.
- **The render-transfer letter read** (MediaPipe on rendered hands, frozen L1 v3) reads pixels, and those pixels
  change near the wrist. It is the only automatic instrument whose input changes. See §5.

## 4. The fix

`signtranslator/avatar_roll/forearm_roll.py` (`forearm-roll-v1`) works per side and frame by frame:

1. **Nearest equivalent roll.** `wrap(θ)` in [−180°, 180°). θ values already in range are kept bit for bit. There is
   no cumulative unwrap, so no drift.
2. **Anatomical limit.** The roll is taken in anatomical terms:
   - supination is positive; the right arm is + about elbow → wrist and the left is mirrored;
   - zero is "thumb up" relative to the rig's elbow hinge;
   - the rig's rest hand sits at **−9.1445°**, computed from the rest geometry; a test checks it against the palm
     direction.

   The roll is then limited to −80..+87°, B152's range as in avatar v3. A frame inside the range keeps its own roll. An
   excursion holds the end it left by, meaning the end crossed the shorter way round from the last in-range roll. A
   clip that starts outside takes the end nearer on the circle. Avatar v3 holds the end nearer the last in-range value;
   the two rules differ only after a single-frame jump of more than 83.5°, which happens on 6 of 72,164 development
   side-frames.
3. `lowerarm02` gets 0.5 of that roll, RC0's share.

**Placement: after the collision correction.** The correction reads hand vertices, and some of those carry `lowerarm02`
weight. Applied before the correction, the fix would move drawn joints by up to **34.1 mm**, on 2,226 development
frames in 129 states (7.6 mm on demo v1-02).

- Applied after the correction, it turns `lowerarm02` by half of (θ_fixed − θ_RC0), using the θ that RC0 applied on
  the uncorrected retarget.
- The correction swings `lowerarm01` and `lowerarm02` together and keeps the wrist's world rotation. So the drawn
  forearm-to-hand twist can differ from the θ used: by 0° at the median, 0.98° at p95 and 9.5° at most, on the demo.
  Each render records it (`drawn_minus_source_twist_deg_*`).

**Entry point.** `scripts/render_avatar_roll.py` runs `render_avatar.py`'s `main` unchanged, with two differences:

- `collision.apply_correction` is followed by the fix;
- the render options gain `forearm_roll`, so the settings hash and `verification.json` name the fix.

Blender runs RC0's frozen `render_avatar.py`. `avatar_v3_render_transfer.py` gains a development arm `today_roll`
(RC0's path plus the fix, scoped with `roll_correction()`).

**Tests.** `tests/test_avatar_roll.py` has 27 tests, all passing under `-W error`. They cover:

- wrap at ±180° and multiples;
- the limit: inside frames bit for bit, holding through ±180°, re-entry from the other side, a big single-frame jump, a
  clip starting outside, NaN, and agreement with v3 when no jump passes the midpoint;
- in-range θ bit for bit, θ ± 360° mapping to the same plan, and a 20,000-frame random walk without drift;
- RC0's θ reproduced bit for bit (a spy on `_twist_about`);
- only the roll channel changing, on synthetic fast pronation, a roll through the wrap, a static in-range roll, a static
  roll near 180° and rest;
- the after-correction placement, on a hand pushed into the torso with a flexed wrist, so the correction moves it and
  changes the drawn twist;
- the wrapper equalling the correction followed by the fix;
- the source guard: the same clock and sample id but another motion is refused;
- the sign convention checked against the palm (supination turns the palm up);
- RC0's closure and pins untouched.

**Mutation tests.** 13 of 13 mutants are killed:

- removing the wrap;
- removing the limit;
- nearest end always;
- v3's hold rule;
- a weak source guard;
- writing all frames;
- a wrong sign;
- a cumulative unwrap;
- no rest offset;
- the wrist local not updated;
- the wrapper without a source;
- the fix applied before the correction;
- dropping the fixed-pose measures.

**Suites.** The avatar and RC0 suites pass under `-W error` (finished 17:12 UTC): 565 passed, 1 skipped, 0 failed. They
cover 23 files: `test_avatar_*` (fixes, retarget, roll, v2, v2_fitting, v3), `test_render_avatar`, `test_render_pool`,
`test_generation_stream_render`, `test_fingerspelling_render_transfer`, `test_hand_transfer*`, `test_rc0_*` and
`test_rc_translate*`.

## 5. Render-transfer letters (development read, not an adoption read)

Command: `avatar_v3_render_transfer.py run --arms today,today_roll --clips 40`, run 16:00–16:58 UTC on the final code.
It covered the rt-v2 gate clips 1–40 (16 development persons, 508 crops), read by frozen L1 v3 and v2. R2:
`renders/rc0-forearm-twist-2027-01-01-rt-dev/`. Summary: `reports/rc0_forearm_roll_rt_dev_summary.json`.

| Arm | v3 reader accuracy [95% person CI] | rig oracle |
|---|---|---|
| source | 0.951 | |
| today (RC0) | 0.815 [0.774, 0.842] | 0.787 |
| today_roll (fix) | 0.819 [0.778, 0.844] | 0.784 |
| **today_roll − today** | **+0.004 [−0.005, +0.011]** | 8 of 508 crops read differently |

**No harm is visible at development scale.** This is development data, not an adoption read.

**Finding: the selfie-path render is not reproducible between harness runs.** Today's arm is the same code and the same
states as avatar v3's round 3 `today` arm, yet:

- it reads **0.815 here and 0.827 in round 3**. 9 of 508 crops read differently, a paired difference of **−0.012
  [−0.024, −0.004]**. The interval excludes zero with no code change;
- on a clip where the fix changes no frame, the two arms' motions are bit-identical and their rig oracles equal, yet
  their videos differ on 93 of 98 frames (up to 44 levels after H.264);
- that clip's bundle, rendered twice in a row by one Blender process at a time (another agent's 2 Blender processes
  running meanwhile), gave **98 of 98 identical PNG frames**.

So the variation comes from the rendering environment, not from the geometry or a seed. It appeared when 4 Blender
processes rendered at once (the harness's 2 workers plus another agent's 2). GPU contention in EEVEE is suspected; the
cause is not proven.

Consequences:

- **The fix's effect on letters, 8 crops changed, is no larger than the renderer's own run-to-run variation, 9 crops.**
- A paired read on 16 persons can show a confident ±1-point difference from noise alone. Any declared render-transfer
  read, avatar v3's included, needs quiet rendering plus an A/A reproducibility check (the rule draft §3).

## 6. Adoption path

**Plain statement.** The fix leaves every input of every state-reading instrument unchanged, byte for byte. It also leaves
every drawn joint position and bone direction unchanged (float tolerance). It changes only the rendered pixels of the
forearm, wrist, cuff and heel of the hand, on the frames whose roll it changes. So:

- **No re-read is needed** for the back-translator, comprehension, negation, BLEU, the wrist span, timing or any wrist
  guard. Their inputs are identical.
- **The render's acceptance and mirror checks are unchanged** by construction. They are recomputed at freeze as
  mechanical invariants.
- **What remains:**
  - the render-transfer letter read, because hand pixels near the wrist change;
  - human raters, who see the repaired forearm.

**Lightest valid path.** This is drafted in `reports/rc0_forearm_roll_rule_draft.md` and not declared.

1. Freeze RC0 candidate v7 = RC0 v6 (config unchanged) rendered by `render_avatar_roll.py`. `rc_translate` needs a
   configuration whose `avatar` block names that entry point and the new closure digest (seeds `render_avatar_roll.py`,
   `avatar_render/`, `avatar_roll/`). RC0 v6 stays pinned at `5ea19db3`.
2. Check the mechanical invariants at the frozen commit (§3's joint, bone and pixel identities).
3. Run one declared paired no-harm read on render-transfer letters. It renders quietly (one Blender process on the
   machine, or at least no concurrent Blender beyond one), and an A/A reproducibility check on a subset comes first
   (§5 finding). The read covers:
   - N1: non-inferiority, margin 0.02;
   - N2: Holm per-letter harm at −0.05;
   - V2: the second reader;
   - invariants checked in code before any letter is read.
   The population is the fresh FSboard persons (blocked on owner approval) or, lighter, rt-v2 gate clips 41–200 with
   the reuse disclosed.
4. If it passes, v7 replaces v6. If no population can be used, the defect stays in RC0 and is disclosed in the model
   card.

## 7. R2

- **`renders/rc0-forearm-twist-2027-01-01/`** (private; `INDEX.json`; 533 files, 442 MB):
  - full renders of demo v1-08, v1-02 and v1-09, RC0 and fixed (frames, bundle, verification, video);
  - `figures/`: side-by-side videos and the nine largest-change frame comparisons;
  - `pixel_summary.json`.
- **`renders/rc0-forearm-twist-2027-01-01-rt-dev/`** (private; `INDEX.json`; 641 files, 206 MB): the §5 development
  read's 80 selfie renders, with extractions, rig oracles and `result_full.json` (per-crop reads).

No state, caption or text of the development captions was stored; the dm70 dev states were composed in scratch and
deleted.

## 8. Review

One independent adversarial reviewer saw the code and the numbers only. It found **0 blockers, 2 should-fix and 5 minor**:

- **S1 (fixed).** The after-correction test never moved a hand. A hand-in-torso test with a flexed wrist now makes the
  correction act. The source guard now requires the wrist world rotations to match. Wrapper equality is tested.
- **S2 (fixed).** The hold rule picked the end nearer the last in-range roll, not the end the roll left by. It now
  uses the end crossed the shorter way, which changes 6 development side-frames. The docstrings now say which rule
  is used.
- **M3 (fixed).** The collision record's "after" measures describe the pre-fix pose. The wrapper now adds penetration,
  covered hands and cover by the other limb on the fixed pose.
- **M4 (measured).** The drawn twist differs from the θ used by up to 9.5°, with a p95 of 0.98°, and each render records
  it.
- **M5 (fixed).** A geometric sign test was added.
- **M6 (fixed).** The docstring now defines the 69 and 60 vertex counts.
- **M7 (fixed).** A NaN test for `roll_plan` was added.
