# Avatar v3 thumb work: running report

Branch `avatar-v3-thumb` from `main` e8d5389 (avatar v3 merged opt-in, not adopted). Times are UTC.
Builder's report only: nothing here is adopted or declared. **Every letter number below is read on the 40
DEVELOPMENT clips of the letter read (16 persons, 508 crops), which earlier hand work and every v3 round have read.**
No FSboard val/test file and no held-out person was read.

## Log

- 15:06: read the binding rules, the v3 build report, design note, rig, retarget, renderer, harness and tests.
- 15:09: **reproduction.** The round-3 development renders were restored from R2
  `renders/avatar-v3-2027-01-01/dev-render-transfer-r3/` and re-read by the harness (no re-render): today 0.827,
  v3 0.780, v3 − today −0.047 [−0.096, −0.016], oracle gaps −0.039 / −0.041. Identical to round 3.
- 15:13–15:20: **oracle-tip parity** (step 1) implemented and validated (below).
- 15:16–15:31: **per-joint, per-letter diagnosis** (step 2) on the round-3 renders (below).
- 15:31–15:36: movable thumb base and two proportion switches implemented, tested, committed (4115732).
- 15:36: development batch 1 started (today resumed; v3, v3t, v3q, v3r rendered from scratch). R2: renders/avatar-v3-thumb-2027-01-01/ (INDEX.json; parts exploratory-batch1, determinism-serial, quiet-q1, quiet-q2b); results training-runs/avatar-v3/dev/thumb-2027-01-01/.

## 1. Oracle-tip parity

**Problem (second review, S5).** The rig oracle put every fingertip 0.2 units along the last bone, on both rigs. On
today's rig that lands 3–5 mm inside the fingertips (pinky 1 mm past). On v3 it lands 2 mm (index) to 5 mm (pinky)
past the tips and 10 mm short of the thumb tip.

**Fix.** One rig-agnostic rule, `avatar_v3.hands.mesh_tip_offsets`: the fingertip is the vertex whose dominant skin
weight is the last bone and which lies furthest along that bone's rest y, carried rigidly by the bone
(`TIP_FRACTION` = 1.0 of the offset). RC0's MakeHuman tips use its drawn body faces only: the helper tights and skirt
reach past the fingers and would otherwise be picked.
- Today's mesh-tip offsets along the finger: 0.251, 0.234, 0.241, 0.254, 0.191 dm (thumb…pinky).
- v3's: 0.297, 0.182, 0.197, 0.181, 0.148 dm.
- `oracle_tip.npz` is written next to every render. For today's stored renders it is recomputed from the same
  motion (`avatar_v3_render_transfer.py oracles`). **Validation:** the recomputed 0.2-unit oracle equals the stored
  `oracle.npz` to 5.8e-8 (today) and 5.9e-8 (v3) of the picture on all 40 clips, so the recompute is the render's
  own motion.
- The harness reads both definitions with `--tip-oracle`: `<arm>_oracle` (old) and `<arm>_oracle_tip` (parity).

**Re-measure on the same 40 clips** (batch 1: today's round-3 renders resumed, v3 re-rendered on this branch's
code; 16:13):

| Arm | Render | Oracle, old tip | Oracle, parity tip | Gap (parity oracle − render) |
|---|---|---|---|---|
| today | 0.827 [0.785, 0.854] | 0.787 | 0.772 [0.730, 0.801] | −0.055 [−0.093, −0.026] |
| v3 | 0.774 [0.712, 0.809] | 0.740 | 0.760 [0.719, 0.804] | −0.014 [−0.050, +0.044] |

- **Render gap (unchanged by the oracle):** v3 − today −0.053 [−0.111, −0.014].
- **With parity, the rig-level gap nearly closes:** the oracles are 0.772 against 0.760 (old tip: 0.787 against
  0.740). The old tip flattered today's rig and penalised v3's.
- **v3's mesh now loses less to its own rig than today's does** (−0.014 against −0.055). So the remaining render
  gap is not explained by the rig's joint positions alone. It sits in how MediaPipe sees the rendered thumb, which is
  what §2's reader view shows.

**Render non-determinism (new finding).** v3's re-render has byte-identical bundles (posed vertices) to round 3 on
all 40 clips, but no video is identical. On one clip, 13% of pixels differ, mostly by 1–2 levels (max 59; 0.07% by
more than 8). After MediaPipe and the reader, **13 of 508 crops (2.6%) flip correctness** (0.780 → 0.774). Today's arm
was resumed, not re-rendered, so it shows no such noise here. **Single-render differences of about 1 point between
arms are within render noise.** The person-bootstrap CIs do not include this noise.

## 2. Diagnosis (round-3 renders, development)

Tool: `scripts/avatar_v3_hand_diag.py` (extended). Per frame where the source hand is seen (5,974 frames), three
views of each avatar against the source:
- **rig**: the rig's joints in 3D palm units (wrist → middle MCP), parity fingertips;
- **render**: MediaPipe on the stored render;
- **reader view**: the image plane exactly as the letter reader's features see it (`canonical_v2`: made a right
  hand, centred on the joint centroid, in the clip's centroid size). The reader uses only x and y, so this is the view
  that decides letters. (MediaPipe's z on renders is not comparable with the real clips': 3D render errors are
  inflated, 0.3–0.5 units, for both avatars.)

Per letter: frames inside each letter's v2-aligned core (no margins). Summary: `reports/avatar_v3_thumb_diag_r3.json`.

**Reader view, all frames (median error, centroid-size units):**

| Group | today render | v3 render | today oracle (parity) | v3 oracle (parity) |
|---|---|---|---|---|
| Thumb base (1) | 0.354 | **0.540** | 0.308 | 0.350 |
| Thumb MCP/IP | 0.268 | **0.435** | 0.266 | 0.447 |
| Thumb tip | 0.320 | **0.502** | 0.390 | 0.487 |
| Knuckles | 0.120 | 0.144 | 0.126 | 0.116 |
| PIP/DIP | 0.155 | 0.201 | 0.183 | 0.206 |
| Fingertips | 0.198 | 0.242 | 0.230 | 0.261 |

**The loss is the thumb.** v3's fingers are within 0.02–0.05 of today's; its thumb is 0.17–0.19 worse at every
point. In the reader's image, v3's thumb tip sits +0.38 units towards the radial side (today +0.13), so it lies too
far from the middle, ring and little fingertips (relation errors +0.10, +0.38, +0.49; today −0.05, +0.14, +0.20).

**Per letter (reader view; thumb-tip error and mean thumb-tip offset x):**

| Letter | frames | today tip err | v3 tip err | today tip x | v3 tip x |
|---|---|---|---|---|---|
| A | 92 | 0.19 | 0.29 | −0.07 | +0.23 |
| S | 82 | 0.29 | 0.52 | +0.18 | +0.45 |
| T | 123 | 0.22 | 0.30 | −0.02 | +0.26 |
| E | 157 | 0.51 | 0.64 | +0.24 | +0.49 |
| N | 76 | 0.22 | 0.27 | −0.06 | +0.22 |
| O | 91 | 0.38 | 0.63 | +0.27 | +0.50 |
| D | 36 | 0.52 | 0.85 | +0.40 | +0.65 |
| L | 70 | 0.17 | 0.26 | +0.01 | +0.28 |
| M | 16 | (too few frames) | | | |

The same +0.2–0.3 radial displacement of v3's thumb appears in every letter, whatever the shape: it is structural,
not a letter-specific pose error. It is what S→A (the thumb does not cross in front of the fingers), O unread (the
thumb does not meet the fingers), T→A and D→L/G need.

**Rig, 3D palm units (parity tips):**
- Thumb base (point 1): source mean (0.320, 0.120, 0.187); v3 (0.290, 0.255, 0.107); today (0.305, 0.279, 0.143).
  **Both rigs seat the thumb base 0.13–0.16 palm units (1.3–1.5 cm) too far from the wrist and less volar** than
  MediaPipe places it on real hands. MediaPipe sees the same on the renders (v3 render 0.229 distal, today 0.170).
- Segment lengths over the source (medians): v3 thumb 1→2 1.18, 2→3 0.98, tip 1.24; index 0.93, middle 0.86,
  ring 0.82, pinky 0.89. Today: thumb 0.69 / 1.26 / 1.02; fingers 0.75–0.86.
  **With parity tips, v3's fingers are not long** (the earlier 1.11–1.12 came from the 0.2-unit tip and the package
  pivots); its thumb is long (metacarpal +18%, tip segment +24%).
- In the reader view the chain lengths over the source are: v3 thumb 1→4 0.95, thumb base distance (0→1) 1.22,
  index 0.98, middle 0.96, ring 0.88, pinky 0.82. The rig and the reader disagree about the thumb's length. The
  displaced base changes how the thumb projects, so the base is the first thing to move.

## 3. What was built (all opt-in; defaults byte-identical)

`signtranslator/avatar_v3/thumb.py`, wired into `rig.build_rig(proportions=…)`, `render_avatar_v3.py`
(`--thumb-base`, `--proportions`) and the harness arms:

- **Movable thumb base** (`thumb_base="movable"`, arm `v3t`).
  - A state carries only rotations, so the thumb base it implies is what palm model v2 predicts from its recovered
    landmarks (`anatomical.state_target_hand`). The model was fitted on the 13 diagnostic persons, none of them a
    development person here.
  - Per frame, `thumb_01` (the CMC pivot, with the whole thumb and the thenar helper hanging from it) is translated
    in the hand's frame so its head lands on the prediction, in the rig's own palm frame and palm length. Rotations
    stay the direction copy's.
  - The shift is limited to 1.5 cm (`THUMB_BASE_MAX_DM`). **Disclosure:** this limit was set after the diagnosis had
    shown a mean offset of about 1.5 cm, as a bound near the thenar mound's extent; it was not tuned on letters.
  - On a demo state the median shift is 1.9–2.1 cm, so the limit binds on most frames. Skin shared with the hand (the
    thenar, the first web) stretches in proportion to its weights.
  - Forward kinematics gains optional per-bone translations (`thumb.forward_kinematics`). Without them it is exactly
    the production function (tested bit-equal).
- **Proportions, `mp13`** (arm `v3q`). Each digit's three segments (parity mesh tip for the last) are re-bound at rest
  to MediaPipe's median real-hand bone ratios (13 diagnostic persons, `reports/hand_transfer_bone_ratios.json`) times
  the rig's palm length.
  - Each vertex moves by the weight blend of its bones' rest-space scalings about their joints, along the segment.
    Pivots stay at the skin's bends; weights, faces and shapes are unchanged.
  - Factors (right hand): thumb 0.83 / 1.00 / 0.77; index 1.23 / 1.02 / 1.04; middle 1.26 / 1.16 / 1.13; ring
    1.24 / 1.21 / 1.21; pinky 1.08 / 1.17 / 1.10. The clip range is [0.75, 1.33].
  - **Caution:** the rig's MCP pivots are not MediaPipe's knuckle points, so mp13 asks for 8–26% longer fingers.
- **Proportions, `dev40`** (arm `v3r`). One factor per digit, the inverse of the reader-view chain ratio of the
  round-3 v3 renders: thumb 1.055, index 1.016, middle 1.047, ring 1.140, pinky 1.222. **Tuned on the development
  persons.**

Tests: `tests/test_avatar_v3_thumb.py` (11). They check:
- the default rig identity and binding equal main's;
- forward kinematics without translations is bit-equal to production;
- a translation moves only the thumb subtree;
- the re-bind is the identity when the targets are the rig's own;
- mp13 segments reach their targets, and vertices on no moved bone are unchanged;
- the re-bind definition holds per phalanx;
- the thumb base lands on the implied base inside the limit, is limited along the same direction outside it, and is
  zero for a non-finite target;
- mutants (sign flip, world/local frame swap, no limit) are caught;
- the parity definitions on both rigs.

`tests/test_avatar_v3.py` (20, including the RC0 digest `5ea19db3…` and pins) passes unchanged.

## 4. Development letter reads

### Batch 1, movable thumb base (read at 16:47 on the 40 clips; v3q and v3r still rendering)

| Arm | Render [95% person CI] | Oracle, parity tip | Gap (oracle − render) | Arm − today | Arm − v3 |
|---|---|---|---|---|---|
| today | 0.827 [0.785, 0.854] | 0.772 | −0.055 | | |
| v3 | 0.774 [0.712, 0.809] | 0.760 | −0.014 | −0.053 [−0.111, −0.014] | |
| **v3t** (movable base) | 0.789 [0.737, 0.820] | **0.819** [0.777, 0.847] | **+0.030** [+0.008, +0.056] | −0.037 [−0.086, −0.004] | +0.016 [0.000, +0.037] |

- **The rig now reads better than today's rig:** the parity oracle is 0.819 against 0.772 (+0.047 [+0.015, +0.081]).
  In 3D palm units the rig's thumb-base error falls from 0.172 to 0.046 and the thumb-tip error from 0.248 to 0.152.
- **The render keeps only a third of that gain** (+0.016 over v3, within about 1 point of render noise). For the
  first time the render reads *worse* than its own oracle (gap +0.030).
- The reader view locates the loss. MediaPipe on the render still sees the thumb base where it was: base error 0.49
  (v3 0.54), base offset y −0.30 (v3 −0.37); the thumb tip is still displaced radially (+0.41).
- **Cause:** B156 weights most of the thenar and the thumb's metacarpal skin to `hand`. Translating `thumb_01` moves
  the thumb from the MCP outwards and stretches the metacarpal skin, but does not move the base MediaPipe sees.
- Per letter (crops, today / v3 / v3t): E 0.63 / 0.79 / 0.85, N 0.95 / 0.89 / 0.92, B 1.00 / 0.81 / 0.88, I 0.94 /
  0.84 / 0.88. S 0.69 / 0.53 / 0.56, O 0.84 / 0.51 / 0.51, T 0.95 / 0.75 / 0.73 and D 0.41 / 0.12 / 0.12 are not
  repaired. M (8 crops) 0.88 / 0.75 / 0.38.
- Top v3t confusions: D→L 10, O→C 7, R→U 6, O→E 5, S→A 5, O unread 5.
- **Next (written while batch 1 renders; applied after it finishes, because no file a running render uses may
  change):** `thumb_base="movable_skin"` carries the thumb's metacarpal skin with the base. Three rest-space shape
  channels per side move each vertex by a mask: 1 on thumb skin, with a smooth falloff over hand skin within 1–3 cm of
  the CMC→MCP segment, excluding the finger phalanges. The radii were fixed before any read.


### Batch 1, proportions mp13 (read at 17:20; v3r still rendering)

| Arm | Render [95% person CI] | Oracle, parity tip | Gap | Arm − today | Arm − v3 |
|---|---|---|---|---|---|
| **v3q** (mp13 proportions) | **0.852** [0.807, 0.878] | 0.868 [0.827, 0.890] | +0.016 [−0.006, +0.039] | **+0.026** [−0.013, +0.054] | +0.079 [+0.048, +0.114] |

- **The MediaPipe-proportion re-bind closes the development gap.** It reads 2.6 points above today; the lower bound
  −0.013 clears the draft rule's −0.02 non-inferiority margin, but the interval still includes zero.
- Per letter (today / v3 / v3q): S 0.69 / 0.53 / 0.69, T 0.95 / 0.75 / 0.91, O 0.84 / 0.51 / 0.84, D 0.41 / 0.12 /
  0.47, M (8) 0.88 / 0.75 / 1.00, E 0.63 / 0.79 / 0.85, B 1.00 / 0.81 / 1.00.
- **New loss:** Y (10 crops) 0.90 / 1.00 / 0.60, with Y→I 4. N is 0.95 / 0.89 / 0.86.
- v3q confusions: R→U 7, S→A 4, S unread 4, Y→I 4, D→L 4, O unread 4.
- Started at 17:20: `v3uq` (movable_skin + mp13) in a second checkout of this branch with the movable_skin patch
  (`wt2`, frozen during its renders). `v3tq` (movable + mp13) is queued after batch 1.

### 17:15: batch 1 stopped, and all its renders reclassified as exploratory (render noise)

- **Coordinator's message (17:14).** Render-transfer reads are not reproducible when several Blender processes
  render at once. The forearm-twist agent read 0.815 against round 3's 0.827 for the same code and states, with no
  code change. One Blender at a time gave identical frames; GPU contention is suspected.
- **Batch 1 ran under exactly those conditions:** my 2 workers plus the forearm agent's 2, and from 16:59 my `wt2`
  renders too.
  - Its v3 arm, with byte-identical bundles to round 3, flipped 13 of 508 crops (§1). So **every batch-1 number
    above (v3, v3t, v3q) is exploratory.**
  - Today's arm there was round 3's renders (resumed), made under the same multi-Blender conditions as round 3.
  - The earlier gap (−0.047, and −0.053 here) may be inflated or deflated by run noise.
- **Actions:**
  - All render jobs were stopped by PID at 17:16 (the v3r, v3u and v3uq renders were unfinished and are discarded).
  - The harness now renders one Blender process at a time (`MAX_WORKERS = 1`, default `--workers 1`; 4d37499).
  - The movable_skin patch is applied to this worktree, so every arm renders from one code version.
  - **Determinism check first:** 5 clips × (today, v3q) rendered twice into separate work dirs, one Blender at a
    time. Identical videos are required before the quiet read.
  - Then **one quiet run**: today's baseline re-rendered by me, with v3 and the candidates in the same run.
- **Determinism check 1 (17:39–17:57; one Blender at a time through a lock, with a second worker's MediaPipe
  extraction beside it):** **FAILED.** On 5 clips × (today, v3q) the bundles were byte-identical, but 0 of 10 videos
  matched. On one clip, 93 of 98 frames differed (today: 8% of pixels, max 42 levels; v3q: 13%, max 39). So one
  Blender at a time is not enough while anything else of the harness runs beside it. (The first attempt, at 17:17,
  stopped early: today's renderer wrote no parity oracle. Fixed in 9a170c6.)
- The harness now holds the lock over render **and** extraction, with one worker (34af647).
  **Determinism check 2** (fully serial) started at 17:58.
- **Determinism check 2 (fully serial, 17:58–18:17): the videos are still not identical.** On 5 clips × (today,
  v3q), the bundles are identical, 0 of 10 videos are. Frames 0–4 match exactly, then 93 of 98 frames differ (today:
  8% of pixels, max 45 levels).
  - **Reads:** today 0 of 76 crops changed; v3q 3 readings changed and 2 of 76 flipped correctness (2.6%, the same
    rate as under contention).
  - One process outside this harness was busy on the machine throughout (a Homebrew-Python multiprocessing job in
    the main checkout, not mine), so outside GPU or CPU contention cannot be ruled out.
  - The pattern (identical first frames, then divergence) points to state inside the Blender session. **Serial
    rendering is necessary but not sufficient here.** The cause is not found.
- **Consequence for the measurement:** the quiet run (started 18:17, code 34af647, serial) renders today and v3q
  **twice** (work dirs q1, q2), so the run-to-run noise is measured on all 40 clips and both renders are reported. v3
  and v3uq are rendered once, in q1. The 5 clips from determinism check 2 were reused in q1/q2 (same code, same
  serial conditions).

## 5. Quiet development read (serial, code 34af647; today re-rendered in the same run)

### q1, today and v3q (read at 19:22, while v3 and v3uq render)

| Arm | Render [95% person CI] | Oracle, parity tip | Gap (oracle − render) |
|---|---|---|---|
| today (re-rendered, serial) | **0.817** [0.778, 0.848] | 0.770 | −0.047 [−0.091, −0.017] |
| v3q | **0.860** [0.818, 0.885] | 0.868 | +0.008 [−0.012, +0.033] |

- **v3q − today: +0.043 [0.000, +0.074]** (person bootstrap). With the rule's Student-t over 16 persons:
  **+0.033 [−0.009, +0.075]**.
- Rule forecast (`hand_transfer_test.decide`, the draft's bounds): **T1 passes** (lower −0.009 ≥ −0.02). **T2 fails**
  (merge-rate difference upper bound +0.010 against the required −0.35 × today's rate).
- **Today re-rendered serially reads 0.817, not round 3's 0.827.** That matches the forearm agent's 0.815 and
  supports the coordinator's suspicion: round 3's baseline was about 1 point high through run noise.
- Per letter (today / v3q): E 0.61 / 0.87, M (8) 0.75 / 1.00, D 0.35 / 0.47, G (7) 0.86 / 1.00; S 0.67 / 0.69,
  O 0.84 / 0.84; T 0.95 / 0.91, N 0.95 / 0.89, I 0.94 / 0.88, C 1.00 / 0.94; **Y (10) 0.90 / 0.60** (Y→I 4).
- Confusions: today R→U 15, E→N 9, D→G 6, E→O 5, S→A 5. v3q R→U 4, S→A 4, S unread 4, Y→I 4, D→L 4, O unread 4.

### q1, v3 baseline (read at 20:00)

| Arm | Render | Oracle, parity | Gap | Arm − today | v3q − arm |
|---|---|---|---|---|---|
| v3 (default) | 0.776 [0.716, 0.810] | 0.758 | −0.018 [−0.056, +0.043] | **−0.041** [−0.105, −0.003] (t: −0.065 [−0.129, −0.001]) | **+0.085** [+0.053, +0.120] |

- **The baseline gap under quiet rendering, in one run, is −0.041** (round 3: −0.047; batch 1: −0.053). It was
  slightly inflated, as the coordinator suspected.
- With parity tips, v3's rig is level with today's (0.758 against 0.770, −0.012 [−0.046, +0.037]). v3's mesh loses
  less to its rig than today's mesh does (gap difference +0.030 [−0.025, +0.109]).
- v3 per letter: S 0.50, T 0.77, O 0.49, D 0.06, B 0.81 (all below today); E 0.79, L 1.00, Y 1.00 (above).

### q1 complete (20:29): v3uq (movable_skin base + mp13)

| Arm | Render | Oracle, parity | Gap | Arm − today | Arm − v3 | t (rule) |
|---|---|---|---|---|---|---|
| v3uq | 0.821 [0.776, 0.849] | 0.866 | **+0.045** [+0.021, +0.084] | +0.004 [−0.043, +0.036] | +0.045 [+0.018, +0.075] | −0.010 [−0.060, +0.039] |

- **The movable base again helps the rig but not the render.** On top of mp13, the oracle is unchanged (0.866
  against 0.868), but the render falls 3.9 points below v3q. New confusions: O→E 8, A→S 5, O→C 4 (A 0.76, O 0.59).
  Carrying the metacarpal skin did not make MediaPipe see the moved base as the rig has it.
- **Conclusion for the thumb base:** on B156's mesh, a per-frame translation of the CMC (with or without skin
  carry) does not improve what the reader sees. v3t alone (exploratory batch 1): +0.016 over v3; v3uq: −0.039 under
  v3q. v3u alone was not measured: it was cut when the render protocol changed, and no quiet slot was left for it.
- **The candidate is v3q** (mp13 proportions, fixed thumb base).
- Power and draft update: `reports/avatar_v3_declared_test_draft.md` §5b (T1 passes 90–97% under the observed
  effect, T2 about 0%, adopt about 0%). Nothing is declared.

## 6. Independent adversarial review (18:20–18:26) and dispositions

A reviewer subagent was given only the code and the numbers (no conclusions). **Verdict:** the code does what the
branch claims. There is no sign, frame, unit or mirror error in the thumb translation, the re-bind is correct, and
the defaults are bit-equal. The reading of the numbers and the reproducibility story are another matter.

- **B1 (blocking for any claim): the v3q numbers do not support "closes the gap" as a finding.**
  - Render noise is not in the CIs, the winner was picked among several arms on the same 16 persons, and 16-cluster
    percentile intervals run narrow.
  - T2 and T3 had not been forecast, and Y→I rose.
  - **Accepted.** v3q is reported as an in-sample development result: non-inferior by the rule's T1 on the quiet
    read, T2 failing. The Student-t form and the rule forecast are reported next to the bootstrap, the quiet run
    re-renders today and v3q a second time, and the draft (§5b) says the rule would not adopt v3q.
- **B2 (blocking): a harness comment claimed serial rendering was verified deterministic; it is not.** Fixed after
  the quiet run (the file could not change while it rendered). The comment now states the measured noise.
- **S1:** resume could accept renders made under other conditions, and never re-checked the parity oracle. Fixed
  after the quiet run:
  - today's key now covers the harness and `hands.py`;
  - keys and `render_info.json` record the tip fraction, the worker count and the lock;
  - `render_info.json` records oracle hashes, and resume checks them. Older renders without them are refused.
  - The quiet run itself used fresh work dirs (q1, q2). The only renders reused were the 5 clips from determinism
    check 2, made with the same code under the same serial conditions.
- **S2:** movable_skin is exact only at rest and on hand-only skin. **Disclosed and tested:** exact on hand-only
  skin; under 5 mm on shared skin for a 60° CMC flexion at the full shift.
- **S3:** the thumb is moved after collision correction, and penetration is not re-checked. **Disclosed,
  unchanged:** the movable base is not in the candidate.
- **S4:** the 1.5 cm limit binds on most frames, so the "movable" base acts close to a fixed re-seat. Its target
  (MediaPipe landmark 1) is not the moved point (B156's CMC pivot), and the docstring contradicted the report. Fixed
  in the docstring; this is the likely reason the rig gains and the render does not.
- **S5:** the left-hand path was tested only through a fake, the parity test was tautological for v3, and
  `dataclasses.replace` was monkeypatched. Fixed:
  - a new test drives a real demo state through the production retarget and palm model v2 for **both hands**, with
    no fake;
  - the monkeypatch was replaced by a frozen dataclass.
  - The parity test stays definitional: both rigs use one function.
- **S6:** dev40 is tuned in-sample and mixes 2D ratios into a 3D factor. **Disclosed.** dev40 was never read
  quietly (batch 1 was cut), so no dev40 number is reported.
- **Minor, fixed:**
  - the lock directory is created;
  - `hand_transfer/compensation.py` is added to `render_avatar_v3.CODE_FILES`;
  - the check in `mp13_ratios` now also checks the person count (13 of the 14 diagnostic persons).
- **Minor, disclosed:**
  - the lock serializes this harness only;
  - the default `rig.record` gains two keys (identity and binding unchanged);
  - the thumb base uses the hand's frame, exact only while the metacarpals stay at rest, as they do;
  - the record's shift percentiles count frames with no prediction as zero.

## 7. Shared Blender lock (coordinator, 20:46) and the second render

- **Coordinator's message:** a second agent now renders for a declared read (forearm fix v7). Every Blender render
  must hold the shared lock `~/.sign-translator-ops/blender.lock.d` (atomic mkdir; one clip or a small batch per
  hold). FSboard val/test data must not be touched: half of it is reserved for avatar v3's declared read.
  - This branch never read or listed FSboard val/test.
- **The q2 render was stopped at 20:46** (25 today renders and 5 v3q renders done). It held only this harness's
  own lock, not the shared one, so it could have overlapped the other agent's renders. It is discarded.
- **The harness now uses the shared lock** (commit 90dc654): `blender_lock` is a mkdir-held directory with an
  `owner.json`. It is held over one clip's render and extraction, is never broken if another agent holds it, and is
  released on SIGTERM (workers turn SIGTERM into `SystemExit`). There is a test for exclusion and release.
  - The review's S1 and minor fixes are in the same commit. The key records the lock, workers and tip fraction;
    resume checks the oracle hashes.
  - The key fix in that commit first deleted the arm tables by mistake; this was caught by the tests and repaired
    before the commit was amended.
- **q1 (18:17–20:29) ran before the shared lock existed.** It rendered serially with respect to itself. Whether the
  other agent rendered during it is not known.
- **q2b** (fresh work dir, today and v3q, 40 clips, shared lock) started at 20:48: the second render of both arms.

### q2b: the second serial render of today and v3q (20:48–22:42, shared lock, code 90dc654)

| | today | v3q | v3q − today (bootstrap) | v3q − today (t, rule T1) |
|---|---|---|---|---|
| q1 | 0.817 [0.778, 0.848] | 0.860 [0.818, 0.885] | +0.043 [0.000, +0.074] | +0.033 [−0.009, +0.075] |
| q2b | 0.821 [0.785, 0.850] | 0.860 [0.814, 0.888] | +0.039 [−0.006, +0.072] | +0.027 [−0.013, +0.068] |
| **mean of both renders** | **0.819** [0.782, 0.848] | **0.860** [0.815, 0.886] | **+0.041 [−0.003, +0.072]** | **+0.030 [−0.010, +0.070]** |

- **Run-to-run noise on all 40 clips** (same code, serial): today 6 of 508 crops flip correctness (8 readings
  change), v3q 10 of 508 (12 change). Net: today q1 − q2b −0.004 [−0.014, +0.003]; v3q 0.000 [−0.011, +0.014]. The
  parity oracles barely move (0 and 1 flips): the noise is in the render.
- Rule forecast on q2b: T1 passes (lower −0.013), T2 fails (unchanged merges; Y→I 4).
- Per letter, consistent across both renders: v3q is better on E (+0.22–0.26), M, D, G; level on S and O; worse on
  Y (0.60 against 0.90, 10 crops), N (−0.05/−0.06), A (−0.02/−0.05), T, I and C.

## 8. Summary (22:45)

**Result (DEVELOPMENT persons only, in-sample, v3q chosen among several arms):**
- Under quiet serial rendering, with today re-rendered in the same runs, **v3 with the mp13 proportion re-bind
  (`v3q`) reads 0.860 against today's 0.819**.
  - Mean of two renders: +0.041 [−0.003, +0.072] (bootstrap); +0.030 [−0.010, +0.070] with the rule's Student-t.
  - It is non-inferior by the draft rule's T1 on both renders and fails T2 on both.
- **The default v3 reads 0.776** (−0.041 [−0.105, −0.003] against today in the same run; round 3 said −0.047).
- **This is not a finding for adoption.** The CI includes zero, the persons are development persons, and render noise
  is about 1–2% of crops per render.

**What changed (all opt-in; defaults and RC0 byte-identical, tested):**
- Oracle-tip parity on both rigs.
- A per-letter reader-view diagnosis tool.
- `proportions="mp13"` (and `dev40`).
- `thumb_base="movable"` and `"movable_skin"`.
- The harness: render noise measured, one worker under the shared Blender lock, stricter resume keys.

**What failed:**
- **The movable thumb base.** It halves the rig's thumb error and raises the parity oracle (v3t 0.819 against 0.760;
  v3uq 0.866), but the render does not follow. v3t reads +0.016 over v3 (exploratory). v3uq reads 0.821, 3.9 points
  below v3q. MediaPipe does not see B156's moved CMC as the moved landmark.
- **Deterministic rendering.** Even serial, videos from identical bundles differ after the first frames (cause not
  found).
- **v3q's Y regresses** (Y→I). **v3u alone and dev40 were not read quietly.**

**Next (for the coordinator):**
- If v3q is pursued:
  - a fresh pre-registered prerequisite draw with two renders per arm;
  - a decision on whether T2 (merge reduction) applies to a visual upgrade;
  - a look at Y/I (the mp13 pinky is 8–17% longer, the thumb 17–23% shorter).
- The mesh-level cause of the thumb-base failure: B156's thenar weights.
- Render non-determinism: Blender session state.
