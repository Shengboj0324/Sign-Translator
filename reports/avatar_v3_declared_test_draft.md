# Avatar v3 handshape readability test: rule (DRAFT, NOT DECLARED)

Status: **DRAFT, NOT DECLARED.** Written 2027-01-01 by the avatar v3 builder. I may not declare it. It needs all
of the following first, and nothing in this file may be read as a declaration:

1. an independent adversarial review;
2. a frozen candidate (commit, code digest, rig and scene hashes);
3. the population fetched under a committed owner approval record;
4. the coordinator's declaration (`Declared YYYY-MM-DD HH:MM UTC` line, bundle frozen at the declaring commit).

The section numbers follow `reports/hand_transfer_declared_test_draft.md`. Its adopted form (the hand-transfer
adoption test, read once on 12-28) is reused wherever it applies, so this rule invents as little as possible.

## 0. What adoption means

**Question.** Through the pinned phone-selfie grading camera, the test asks two things of avatar v3's rendered hands,
on people that no hand-transfer, redesign, v2 or v3 work has read:

- **Overall:** they read as the intended letters no worse than today's RC0 avatar does (non-inferiority, margin
  0.02).
- **Merges:** they clearly reduce the named F064 merges (superiority).

Confident harm on any letter fails the test.

**Adoption permits one thing only:** the blinded, paired Deaf-rater comparison of RC0's avatar against v3
(`docs/research/hand_redesign.md` §7 form). That comparison has its own bounds, fixed before anyone rates. The
default avatar changes only if both pass. RC0's pinned avatar (digest `5ea19db3…`) is never changed; v3 is a new
avatar version.

**Arms.**

| Arm | What | Command |
|---|---|---|
| today (decides) | RC0 avatar, production path | `fingerspelling_render_transfer.Avatar` (render_avatar.py unchanged) |
| v3 | avatar v3, frozen: the harness arm `v3` (skin-derived finger pivots, the default; no hand fit unless frozen otherwise) | `avatar_v3_render_transfer.V3Avatar` (`render_avatar_v3.py` pipeline) |

Both arms render through the pinned selfie camera's intrinsics. v3's camera placement is frozen in
`reports/avatar_v3_selfie_camera.json`, calibrated on the rt-v1 calibration clips only. Both are re-extracted with
the clean extractor and read by frozen L1 v3 (decides) and frozen v2 (second reader).

## 1. Frozen candidate (placeholders filled at freeze)

| Item | Value |
|---|---|
| Commit | `<40-hex>` |
| Code digest | `<render_avatar_v3.code_digest()>` plus the harness files |
| Rig | `reports/avatar_v3_build.json`: rest / vertices / weights rounded SHA-256 `<…>` |
| Scene | `avatar_v3_scene.blend` SHA-256 `<…>` (R2 `avatar/v3/build-<tag>/`) |
| Package | zip `73867182…f97b`; the four source files pinned in `signtranslator/avatar_v3/assets.py` |
| Hand fit | `<none | frozen fit name>`. Chosen on development persons before freezing; never tuned on the population |
| Camera | `reports/avatar_v3_selfie_camera.json` SHA-256 `<…>` |
| Blender | 5.3.0 (hash 02f0899d78e3), EEVEE bulk settings |

**Prerequisite, before declaration (development persons only).**
- A fresh development draw must pass the render-versus-oracle gap check of `avatar_v2_render_transfer.py`: the
  difference of gaps within ±0.04.
- The draw is pre-registered like `reports/avatar_v2_render_prereq_fresh.md`, using clips no v3 iteration used.
- The check shows that the v3 mesh loses no more against its own rig than today's mesh does.
- **Both arms' oracles must put the fingertip at the same place relative to each rig's own mesh tip.** Today's
  harness uses 0.2 units along the last bone for both. On today's rig that lands 2–8 mm inside the finger; on v3
  (skin pivots) it lands 0–5 mm past the fingertips and about 10 mm short on the thumb (second review, S5). Before
  declaration, the oracle tip is redefined as a fixed fraction of each rig's last-joint-to-mesh-tip distance, with
  today's mesh tips computed as v3's are. Both definitions are reported.

## 2. Population

- **FSboard validation and test persons:** 30 persons, 1,200 files, 9.22 GB. Listed by
  `scripts/fsboard_valtest_fetch.py draw` from metadata only; list SHA `1675d2e6…`. CC BY 4.0.
- **Not fetched.** Fetching needs a committed owner approval record (the ask queued on 12-29). **No fresh
  population exists without it.** Every Route A test and dev person, fa10, the rt-v1/rt-v2 gate persons and the v2
  prerequisite's persons have been read by hand work.
- **Eligibility** as the hand-transfer test:
  - clips 1.5–8 s with at least 3 letters;
  - spelling-hand presence at least 85%;
  - a person enters only with at least 10 eligible clips;
  - at most 20 clips per person, drawn by SHA-256 of a salt fixed at declaration;
  - the test runs only if at least 24 persons remain.

## 3. Procedure

`avatar_v3_render_transfer.py` gains a `test` command (to be written at freeze). It:

1. refuses a dirty tree, a code digest other than §1's, or a draw SHA other than the declared one;
2. writes a once-only R2 start marker;
3. renders both arms (one retry per failed render; a second failure makes the read **INVALID**, reported as such);
4. extracts the landmarks;
5. crops letters exactly as the development read did: v2-aligned spans with CER at most 0.2, margins 3–10 with the
   declared seed, source-window presence at least 0.85, 12 Hz features;
6. reads with v3 and v2;
7. applies §4 in code;
8. writes the result once to R2. It is read once and never re-run.

## 4. Decision

Every bound is one-sided at 97.5%. **Adopt only if T1, T2, T3 and V2 all pass.** This is
`hand_transfer_test.decide` with these bounds; `scripts/avatar_v3_power.py` `BOUNDS` holds the same values.

| Test | Quantity | Passes when |
|---|---|---|
| **T1** | mean per-person accuracy gain, v3 − today (non-inferiority) | Student-t lower bound ≥ **−0.02** |
| **T2** | per-person merge-rate difference over the named merges S→A, E→N, M→N, O→N, D→L, Y→I, I→Y (per crop; v3 − today) | t upper bound ≤ **−0.35 × today's mean rate** |
| **T3** | for every letter with ≥ 20 crops: per-person change in that letter's accuracy | no Holm-corrected (family α 0.025) confident harm below **−0.05** |
| **V2** | second reader (frozen v2): per-person accuracy gain | t upper bound not below **−0.02**. **Missing second-reader readings make the read INVALID**, not a pass (`hand_transfer_test.decide` returns None for V2 without them) |

**Report-only:**
- per-letter precision against the source for A, N, L, I, O, M, E, S, D, Y (T4);
- the rig-oracle accuracy of both arms;
- the render − oracle gaps;
- the per-letter confusion tables.

## 5. Power and development numbers

**Development reads** (the 40 rt-v2 gate clips: 16 persons, 508 crops; development persons already read by hand work;
two rounds on them):

| Round | Arm | Accuracy | v3 − today [95% person CI] |
|---|---|---|---|
| 1 | v3, package pivots | 0.594 | −0.232 [−0.290, −0.184] |
| 1 | v3, package pivots, d1 fit | 0.463 | −0.364 [−0.417, −0.324] |
| 2 | v3, skin pivots (the current default) | 0.778 | −0.049 [−0.099, −0.018] |
| 2 | v3, skin pivots, d1 fit | 0.740 | −0.087 [−0.130, −0.041] |
| 3 (final code, forearm-roll fix) | **v3, skin pivots (the candidate)** | **0.780** | **−0.047 [−0.096, −0.016]** |

Today's avatar reads 0.827 and the source 0.951. Summaries are in `reports/avatar_v3_render_transfer_dev_summary.json`
and `reports/avatar_v3_render_transfer_dev2_summary.json`.

**Power** (`reports/avatar_v3_power_simulation.json`; round 3 v3 rows; 400 repetitions per scenario; clips
resampled within 16 development persons, who have 1–10 unique clips, median 2):

| Population | Adopt under the observed development effect | Adopt under the exchangeable null | T1 passes under the null |
|---|---|---|---|
| 24 persons × 10–20 clips | 0% | 0% | 13–14% |
| 30 persons × 10–20 clips | 0% | 0% | 13–15% |

- **Under the observed effect** T1 and T2 always fail: v3 is 5 points below today and its named merges rise. T3
  passes 24–58%.
- **Under the null** T2 guards against false adoption (0%).
- **T1's power at a true gain of 0 is bracketed, not known.**
  - With one swap per (simulated person, unique clip), a person drawn from a 1–2-clip development person keeps one
    sign across 10–20 draws. That overstates a real person's variance, since a real person has 10–20 distinct
    clips, so 13–15% is pessimistic.
  - The first version (one swap per drawn clip) understated the variance: 62–89%.
  - A real estimate needs development persons with ≥ 10 clips each.

**Conclusion: do not declare or run this test for the current v3** (round 3 forecast: T1 −0.067, lower bound −0.125;
T2 upper bound +0.060 against −0.013; no T3 harm). On development persons it would fail. A
future v3, for example one with a movable thumb base, must first clear the development forecast, then a fresh
pre-registered prerequisite, then the review, before the FSboard population is fetched.

### 5b. Candidate v3q (branch avatar-v3-thumb, 2027-01-01 evening; still DRAFT, NOT DECLARED)

**Candidate.** The harness arm `v3q` is v3 (skin pivots) with `proportions="mp13"`: every digit re-bound at rest to
MediaPipe's median real-hand bone ratios (13 diagnostic persons), with parity fingertips. There is no hand fit and the
thumb base is fixed. Code 34af647 (`signtranslator/avatar_v3/thumb.py`). The movable thumb base was tried alone and
combined with mp13 (`v3uq`). It improved the rig oracle but not the render (0.821 against v3q's 0.860), so it is not
part of the candidate. Details: `reports/avatar_v3_thumb.md`.

**Oracle-tip parity (the §1 prerequisite), now implemented.** Both arms' oracles use one rule on each rig's own mesh
tip (`avatar_v3.hands.mesh_tip_offsets`, `TIP_FRACTION` 1.0; RC0 uses body faces only). The old 0.2-unit tip is
still reported. With parity, today's oracle reads 0.770 and v3's 0.758 (old tip: 0.787 and 0.740).

**Development read, quiet** (serial rendering; today re-rendered in the same run; the 40 clips, 16 persons, 508
crops; development persons read by all earlier hand work, and mp13 was chosen among several arms on them):

| Arm | Render | v3q − today (bootstrap) | v3q − today (Student-t over persons) |
|---|---|---|---|
| today | 0.817 [0.778, 0.848] | | |
| v3 | 0.776 [0.716, 0.810] | | |
| **v3q** | **0.860** [0.818, 0.885] | **+0.043 [0.000, +0.074]** | **+0.033 [−0.009, +0.075]** |

- Forecast with §4's bounds: **T1 passes** (lower −0.009 ≥ −0.02). **T2 fails**: the named merges do not fall;
  Y→I rises from 0 to 4 crops (Y 0.90 → 0.60, 10 crops). T3 shows no confident harm.
- **Second serial render (q2b):** today 0.821, v3q 0.860. v3q − today +0.039 [−0.006, +0.072] (bootstrap), +0.027
  [−0.013, +0.068] (t); T1 passes, T2 fails.
- **Mean of the two renders:** today 0.819, v3q 0.860. v3q − today +0.041 [−0.003, +0.072], t +0.030 [−0.010,
  +0.070].
- Between the two renders, 6 (today) and 10 (v3q) of 508 crops flipped. Details in `reports/avatar_v3_thumb.md` §5
  and `reports/avatar_v3_thumb_dev_summary.json`.
- **Render noise is not in these intervals.** Serial renders of byte-identical bundles still differ. Between two
  serial renders, 2 of 76 v3q crops flipped (5 clips); under contention, 13 of 508 crops flipped.

**Power** (`avatar_v3_power.py --arm v3q` on the quiet read; 400 repetitions; development persons resampled, so
optimistic):

| Population | T1 passes (observed) | T2 passes (observed) | Adopt (observed) | Adopt (exchangeable null) | T1 passes (null) |
|---|---|---|---|---|---|
| 24 × 10 clips | 90.5% | 0.3% | 0.3% | 0% | 24% |
| 24 × 20 | 91.8% | 0% | 0% | 0% | 23% |
| 30 × 10 | 94.5% | 0% | 0% | 0% | 28% |
| 30 × 20 | 96.5% | 0% | 0% | 0% | 30% |

**Reading.** As written, the rule would not adopt v3q: it is non-inferior on development persons, but it does not
reduce the named merges that T2 requires. T2 was written for a merge-fixing candidate. Whether a visual upgrade that
reads no worse should face T2 is a question for the coordinator and owner. **The bounds are not changed here**, and
nothing is declared. Before any declaration, all of the following are still needed:
- a fresh pre-registered prerequisite draw;
- repeated renders (or a noise term) in the analysis;
- a decision on T2;
- an independent review;
- the owner-approved FSboard population.

## 6. Disclosure

- **Bounds.** T2, T3 and V2 copy the adopted hand-transfer rule.
  - T1 is a non-inferiority bound (−0.02), not that rule's superiority bound (+0.02). v3 is mainly a visual
    upgrade; its merge reduction is what T2 demands. This form was chosen after the adversarial review (finding 5)
    and before any v3 development number was read.
  - T2's merge list adds D→L, Y→I and I→Y, the F064 merges that are not thumb merges. That extension was chosen
    after seeing today's avatar's development confusions, not v3's.
- **Development persons are not independent of v3.** v3's camera and any hand fit were chosen on them, so the
  development power is optimistic.
- **Scope.** Only fingerspelled letters through a phone-selfie camera are tested. The interpreter-frame product
  render, lexical signs and the face are not tested.
- **Fairness.** The source states of the letter clips carry no face channels, so both arms render a neutral face.
  Both arms render with EEVEE, but today's arm uses RC0's own settings and v3 uses its bulk settings.
