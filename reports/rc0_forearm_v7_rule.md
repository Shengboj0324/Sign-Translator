# RC0 candidate v7 (RC0 v6 + forearm-roll-v1): paired no-harm read on render-transfer letters

Status: NOT YET DECLARED (independent review pending)

Code digest: `{{CODE_DIGEST}}`

Allocation SHA-256: `d1f2d9c31d4e0bfca7948353e7f6c826239b3f2bac959575928eb500baf9ea74`

Draw SHA-256: `{{DRAW_SHA}}`

## 0. Question and what adoption permits

**Candidate v7** is RC0 candidate v6 exactly (`configs/rc0/candidate_v6.json`, canonical SHA-256 `bd657e74…`, every field and
switch unchanged), rendered by `scripts/render_avatar_roll.py`: RC0's frozen `render_avatar.py` plus `forearm-roll-v1`
(`signtranslator/avatar_roll/forearm_roll.py`) after the collision correction. The fix turns `lowerarm02` about its own axis so
that it carries half of the nearest-equivalent forearm roll, limited to −80°..+87°, instead of RC0's value, which takes an
extra 180° on 8.35% of development side-frames.

`configs/rc0/candidate_v7.json` is an avatar overlay: base candidate v6 (by its canonical SHA-256), renderer entry
`scripts/render_avatar_roll.py`, renderer code digest `{{V7_DIGEST}}` (RC0's closure plus the three roll files), settings core
`{{V7_CORE}}` (RC0's settings plus the option `forearm_roll`), Blender 5.3.0 (02f0899d78e3), 768 px.

**Question.** Through the pinned phone-selfie grading camera, do candidate v7's rendered hands read as the intended letters
no worse than candidate v6's, on people no reader has read, with no letter confidently harmed?

**What the fix provably does not change** (tested at this commit; `reports/rc0_forearm_twist.md` §3):
- the generated state (the fix runs inside the renderer, after the state and its SHA-256 are saved). So the back-translator,
  the state-to-text reader, the recognisers, BLEU, comprehension, negation, the wrist span, timing and the wrist guards read
  byte-identical inputs. `rc_translate` with the overlay records candidate v6's configuration hash for the state;
- every drawn joint position and bone direction, and every other bone's world rotation. On RC0 v6's ten demo states, at
  this commit: all 10 pass, joints within 2.7e-15, bone directions within 1.3e-15, 152 of 696 frames changed
  (`reports/rc0_forearm_v7_demo_invariants.json`);
- every frame whose pose the fix leaves alone: its posed vertices are bit-identical, so its pixels are too.

So the only automatic instrument whose input changes is the render-transfer letter read (MediaPipe on the rendered hands,
read by frozen L1 v3). That is this read.

**Adoption permits one thing:** RC0's alias `rc0` names candidate v7 instead of v6 (a commit pinning this rule's SHA-256 and
the stored verdict's SHA-256 in `rc_translate.py`, `V7_RULE_SHA256` and `V7_VERDICT_SHA256`). RC0 v6, its pins and the avatar
digest `5ea19db3…` stay as they are; v7 is a new candidate with its own digest. Human raters are not part of this read.

## 1. Population: the forearm half of the FSboard validation/test persons

- **Pool:** the 30 FSboard `daun_v3` validation (15) and test (15) persons of the approved, fetched list
  (`reports/fsboard_valtest_v1_list.json`, SHA-256 `1675d2e6…`; owner approval 2027-01-01 18:09 UTC,
  `reports/fsboard_valtest_v1_approval.json`; R2 `acquisition/2026-10-17-v1/fsboard-valtest-v1/`, MANIFEST written 20:45:48
  UTC). CC BY 4.0. They are Route A's `heldout_persons`: excluded from every L1 reader's training and never read through an
  avatar.
- **Allocation** (committed in 0b6920b at 20:51 UTC, before any byte of the population was opened):
  `reports/rc0_forearm_v7_allocation.json`. The 30 persons ranked by SHA-256(`rc0-forearm-v7-allocation-v1:` + signer); the
  first 15 (8 validation, 7 test) are this read's; **the other 15 (7 validation, 8 test) are reserved, unread, for avatar v3's
  declared read.** This read opens no byte of the reserved half (the draw and the run filter by the allocation; a test
  checks it).
- **Draw** (`rc0_forearm_v7_read.py draw`; landmark presence and length only, no reader): per person, the list's clips in
  rank order (drawn 30, then the pool of 10). Each clip is cut to its annotated span ± 0.3 s (clipped to the video) and kept
  when the spelling hand is present on ≥ 85% of the annotated span's frames. The first **{{K}}** kept clips per person are
  drawn; a person with fewer than 10 kept clips is dropped; **the read runs only with ≥ 12 persons.** Result:
  **{{PERSONS}} persons**, {{CLIPS}} clips, {{FRAMES}} frames; 2b19 is dropped (6 kept of 40).
- **A/A clips:** the 5 drawn clips first by SHA-256(`rc0-forearm-v7-aa-v1:` + clip name), listed in the draw file.

## 2. Procedure (`rc0_forearm_v7_read.py run --declared-sha <this file's SHA-256>`)

1. **Refuses** unless: this file is declared (a `Declared` line in its first 4,000 bytes, as `declared_rule` checks) and has the given
   SHA-256; it pins the code digest, the allocation and the draw; RC0's avatar digest is still `5ea19db3…`; the tree is
   clean; the draw says it runs; the FSboard MANIFEST names the approved list and every drawn video's size and MD5 match.
2. Writes the once-only R2 marker `training-runs/rc0-forearm-v7-read/started.json` (commit, code digest, draw SHA, the
   Blender processes running) before any render.
3. **Renders** both arms of every drawn clip, clip by clip, arms in alternating order, through `fingerspelling_render_transfer.Avatar`
   (RC0's production path: fill, FILTER_V1, retarget, collision correction; v7 adds the fix), the pinned selfie camera, Blender
   5.3.0 EEVEE, and the selfie path's H.264 encode, then the clean extractor:
   - **One Blender process at a time.** Every Blender run holds the machine-wide atomic lock `~/.sign-translator-ops/blender.lock.d`
     (mkdir succeeds = held; rmdir when that render ends; other agents honour it). While it renders, the process table is
     polled each second; a render during which any other Blender process ran is discarded and re-rendered (up to 3 times).
   - **Reproducible encode.** The H.264 encode runs with one encoder thread (`threads=1` added to the codec options; every
     other setting unchanged, both arms alike). Reason in §5.
   - A failed render is retried once; a second failure, or a render still contended after 3 re-renders, makes the read
     **INVALID**.
4. **A/A:** the 5 A/A clips are rendered again in both arms after all renders. Every rendered frame's pixels and the bundle
   Blender reads must be byte-identical to the first render, or the read is **INVALID**. (Video and extraction identity are
   recorded.)
5. **Invariants, in code, on every clip, before any letter is read** (any failure: **INVALID**):
   - (a) motion: joint positions within 1e-9, bone directions within 1e-9; world rotations differ only at `lowerarm02.L/R`;
     local rotations only at `lowerarm02.L/R` and `wrist.L/R`;
   - (b) on every frame whose pose the fix leaves alone: every mesh's posed vertices in the two bundles are bit-identical,
     and so are the rendered frames' pixels; every other bundle array is identical, except `provenance` and the production
     camera's `camera.centre`/`camera.span` (the selfie camera replaces that camera);
   - (c) the two arms' rig oracles are equal within 1e-6 px;
   - (d) every v7 render carries the forearm-roll record (`forearm-roll-v1`).
6. **Reads** (only when 3–5 passed): frozen v2 aligns each source clip (CER ≤ 0.2); every letter is cropped at its v2-aligned
   span with margins of 3–10 frames (seed 20261231), kept when the source window has the hand on ≥ 85% of frames, and the same
   window is cut from each arm's extraction; frozen L1 v3 (`l1v3-a` epoch 106, SHA `6ff25828…`) reads the source and both
   arms (decides); frozen L1 v2 (`l1v2-a` epoch 116, SHA `516d83b3…`) reads each arm's whole render (full-clip CER, V2).
7. Applies §3 in code and writes `result.json` and `verdict.json` once to R2 `training-runs/rc0-forearm-v7-read/`. Read once,
   never re-run. A failed or invalid read is reported as such.

## 3. Decision

Student t on per-person values, one-sided 97.5%, every person weighted equally (`hand_transfer_test.t_bounds`, `harm_p`,
`holm`). **Adopt only if N1, N2 and V2 all pass and nothing in §2 made the read INVALID.**

| Test | Quantity | Passes when |
|---|---|---|
| **N1** | per-person letter-accuracy change, v7 − v6 (frozen L1 v3) | t lower bound ≥ **−0.02** |
| **N2** | for every letter with ≥ 20 crops: per-person change in that letter's accuracy | no Holm-corrected (family α 0.025) confident harm below **−0.05** |
| **V2** | second reader: per-person change in frozen v2's full-clip CER, v7 − v6 | t lower bound ≤ **+0.02** (no confident harm). Missing readings: **INVALID** |

Also **INVALID**: fewer than 12 persons with crops.

Report-only: the crops read differently between arms; per-letter confusions; source accuracy; v2's isolated-crop readings;
changed frames per clip; video and extraction identity in the A/A.

## 4. Power (quiet development read, development persons)

{{POWER}}

## 5. Disclosure

- **Where this rule comes from.** It follows the earlier, undeclared text `reports/rc0_forearm_roll_rule_draft.md` (the
  forearm-twist investigator's) and the adopted hand-transfer rule (`reports/hand_transfer_declared_test_draft.md`, declared
  2026-12-28: per-person Student t, Holm per-letter harm at −0.05). N1's margin (−0.02), N2 and the invariants are that text's.
  Changes, all made before any byte of the population was read:
  - **V2 reads whole clips.** The earlier text's V2 used frozen v2 on isolated letter crops. Frozen v2 cannot read isolated
    letters (about 2–4% accuracy on development crops; 73 of 508 development crops read differently between two renders
    of the same skeleton), so that V2 could not fail for a real reason. V2 here is frozen v2's full-clip CER, the second
    reader chosen on development evidence for the hand redesign (`reports/hand_redesign_declared_test_draft.md` §3.4:
    0.002 source CER on 39 clips; separates arms).
  - **The noise source was the encoder, not concurrent Blender processes.** `reports/rc0_forearm_twist.md` §5 put the
    run-to-run difference (9 of 508 crops; same code and states read 0.815 and 0.827) down to several Blender processes
    rendering at once. Measured here on 2027-01-01: the same bundle rendered three times by Blender, back to back or with
    other agents rendering in between, gives pixel-identical frames (78 of 78, twice); the same frames encoded three times by
    the selfie path's H.264 encode (`stream_render._encode_constant_rate`, libx264 under a VBV rate, default threads) decode
    to different pictures (73 of 78 frames differ between two encodes). With one encoder thread, three encodes are
    byte-identical, and the fidelity is the same (mean absolute error against the rendered frames 0.706 vs 0.707 levels).
    So this read encodes with one thread (both arms). The render lock is kept anyway (the coordinator's rule, and it keeps
    timings clean).
  - **PNG identity means pixel identity.** Blender writes a `Date` text chunk into every PNG, so file bytes always differ;
    the checks hash the decoded pixels.
  - **Population.** The earlier text offered the fresh FSboard persons or the reused rt-v2 gate clips 41–200; the owner chose
    FSboard (approval record). Half of it is kept unread for avatar v3 (§1).
- **Two readers, both frozen, neither trained or tuned here.** The fix was not chosen by any letter read: the range is
  B152's, the share RC0's, the rest roll the rig's geometry.
- **Development persons are not the population.** The development read (§4) used the 40 rt-v2 gate clips (16 competition
  persons read by earlier hand work). Its only use is the power simulation and the quiet-rendering evidence.
- **What a pass does not show.** Only fingerspelled letters through a phone-selfie camera are read. The interpreter-frame
  product render, lexical signs and the face are not read by any instrument; human raters have not seen the repaired forearm.
  The fix's visual benefit (the pinched wrist gone, `reports/rc0_forearm_twist.md` §3) is not what this read measures: it is
  a no-harm read.
- **FSboard validation persons after this read.** Fifteen of the thirty are read through the avatar and at source level (frozen
  v3 reads every source crop; frozen v2 aligns every source clip). They can no longer serve as untouched L1 test persons. The
  reserved fifteen stay unread.

## 6. Cost

Mac only, $0 compute (no pod). {{COST}}
