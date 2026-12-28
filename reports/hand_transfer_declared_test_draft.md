# Hand-transfer ADOPTION test: rule

Status: DECLARED 2026-12-28 14:04 UTC (after an independent review, two re-reviews and a final check; no reader had read the test population's transfer before this line)

Code digest: `3fad3958a21d6427e1a1be8c48c7948260b322490605e81b15a93f8211e11a75`

Draw SHA-256: `67f4af849da3473da29d7912dd44934b04ae454ae377cdf32eaf0007808c686e`

## 0. What adoption means, and V4's scope

**Question.** Is the frozen fix V4 better than today's hand transfer, with no confident harm, on people no part of this
work has read?

**Adoption PERMITS one thing:** a blinded, paired Deaf-rater comparison of today against the fix.
- That comparison has its own no-worse bound, fixed in advance.
- **Adoption never switches the default by itself.** Today's transfer stays the default unless the rater comparison
  also passes.

**V4's scope:**
- **Covered:** retargeted motion, real (landmark-derived states) and generated (RC0 v4 states). The option is
  `scripts/render_avatar_ht.py --hand-transfer v4`, off by default.
- **Not covered:** authored fingerspelling, which is posed directly from authored hand points with the rig's own
  geometry. V4 is not applied to it and makes no claim about it.

**Launch condition.** The test starts only after:
1. the FSboard hold-out fetch has completed;
2. its `MANIFEST.json` has been verified;
3. this rule is declared.

## 1. Frozen fix (no further development rounds)

| Item | Value |
|---|---|
| Code | `signtranslator/hand_transfer/compensation.py`, SHA-256 `a2771685bd24064ce19f7e4380afffb45e18a10ba1571aff930f9874e99eb845`, pinned through the code digest. It sits **outside** the avatar package. |
| Variant | **V4**: `compensate_hand(thumb="chain", knuckles="yz")`, right hand, then left (mirrored model) |
| Palm model | `reports/hand_transfer_palm_model.json`, model SHA-256 `ffb871dbba0e2bd6fa6e4382448ebcd936d26bf03affe81e7f396aae492ffcc1` |
| Bone ratios | `reports/hand_transfer_bone_ratios.json` |
| Unchanged | fill, FILTER_V1, retarget, collision correction, the pinned selfie camera, the clean extractor, frozen v3 (decides), frozen v2 (alignment and second reader) |

**The move changed the file's bytes but not its logic.** Moving the fix out of the avatar package (c80ab45) changed
only its relative imports: `.retarget` and `.motion_quality` became `..avatar_render.retarget` and
`..avatar_render.motion_quality`, five lines in all. The logic is byte-for-byte the V4 that was frozen. The file's new
SHA-256 (`a2771685…`) is what the code digest pins.

**Implementation and the avatar code digest:**
- **Render wrapper:** `scripts/render_avatar_ht.py --hand-transfer {off,v4}`, default off.
  - It calls `render_avatar.main` unchanged.
  - For v4 it wraps `retarget_state` in its own process only.
  - It records the mode and the SHA-256 of the code, palm model and ratios in a `hand_transfer.json` sidecar.
- **Off:** the retarget is untouched, giving the same object and a byte-identical rig input bundle (tested).
- **`render_avatar.py` and the avatar package are byte-identical to `main`.**
  - The avatar code digest is `5ea19db3…`, equal to RC0's configured `avatar.code_digest`.
  - `tests/test_rc_translate*.py` pass on this branch.
  - RC0 v4's 177 pinned files are untouched (checked against `configs/rc0/candidate_v4_code_pins.json`).
- **The selfie-camera edit, which v3-R made inside `render_avatar.py` (digest `8328d227…`), is moved out too.**
  - It now lives in `scripts/render_avatar_selfie.py`, a Blender-side entry that runs `render_inside_blender`
    unchanged plus one guarded block.
  - The selfie renders (render transfer, grading) use it. A smoke render gives 720×1280.
  - **The block is inserted identically for both arms.** Today and fix render through the same Blender entry and the
    same camera, and differ only in the retargeted motion.
  - At merge time, the default renders' closure needs no re-pin.
- **The avatar closure is pinned.** `declared_rule` also requires `rc_translate.avatar_code_digest()` to equal RC0's
  `5ea19db370026a160479e92528543e839eb7f0bc209c30fe402c85fc5cb6ce64`. That covers `render_avatar.py` and the whole
  avatar closure: rigged, dqs, makehuman_*, state_rig, canonical_skeleton, multichannel and rotations.
- **The hold-out is verified before the marker:** the MANIFEST must list every video of the committed list, and each
  stored video must match the list's size and MD5 (`verify_holdout`).
- **The declared run's code digest** (`hand_transfer_test.CODE_FILES`) covers the full executed closure, including
  `fingerspelling_render_transfer_diag.py` and `fingerspelling_landmarks.py`:
  - the decision, draw and run code;
  - the fix with its palm model and ratios;
  - the readers and alignment (`fingerspelling_l1*.py`, `fingerspelling_v3.py`, `fingerspelling_ctc.py`, the v3r
    grade loader);
  - features and the cache;
  - the source → state → rig path (`fingerspelling_render_transfer.py`, `fingerspelling.py`, `video_landmarks.py`,
    `landmark_kinematics.py`, `retarget.py`, `motion_filter.py`, `collision.py`, `motion_quality.py`, `makehuman.py`);
  - the render pool and wrappers;
  - the extractor (`legacy_holistic_v3.py`, `fingerspelling_landmarks_v3.py`);
  - the camera JSON;
  - the L1 v3 config and the Route A split file;
  - the hold-out fetch and its list.

## 2. Data: 18 persons, none read by any transfer read

**Pool.** One source per person.

| Persons | Source | What read them before |
|---|---|---|
| **11 Route A test persons** | competition cache | v2's and v3's declared validations: G1/G1b, G2, G3a/G3a′, G3b/G3b′, G3c, G3e, G4/G4b, GI. These are source-level reads of their real landmarks, including the controls built from them. |
| **7 Route A dev persons** | competition cache | v2/v3 checkpoint choice only (dev CER). Neutral between the two arms. |
| **Competition participant 47** | competition cache | excluded from v2 training as unmapped; never trained on or read |
| **FSboard fa10** | FSboard, our extraction, `acquisition/2026-10-17-v1/fsboard-holdout-v1/` | absent from the competition data; never used |
| **FSboard e2ca** | the same FSboard extraction (participant 92 is not drawn) | very likely competition participant 92 (reviewer's check: 242 of 244 unique-phrase hits), which was excluded from training as unmapped; never trained on or read |

- **None of these persons has had any transfer read:** no rendering of their motion, no render-path crop.
- **Correction:** an earlier draft said e2ca was "absent from the competition data". That was wrong, and it is
  corrected here and in `reports/hand_transfer_test_population.json`.

**Draw:** `python scripts/hand_transfer_test.py draw`, committed as `reports/hand_transfer_test_draw.json` before
declaration. It runs after the hold-out manifest exists, because it reads the FSboard extraction's landmark presence.
It never runs a reader.
- **Per person:** 20 clips, ranked by SHA-256 of `"hand-transfer-adoption-v1:" + video name + ":" + clip`.
- **Eligibility:** rt-v2's rule (spelling hand present on at least 85% of frames, at least 3 letters, 1.5–8 s),
  read from landmarks only.
- **Fixed rule:**
  - A person with **fewer than 10 eligible clips is dropped.**
  - The test runs only if **at least 18 persons** remain; otherwise **it does not run**. `declared_rule` refuses
    too.
- **Size:** 360 clips, so 720 renders.
- **Cache persons, drawn now** (`reports/hand_transfer_test_draw_cache.json`; landmark presence only, no reader):
  - **17 persons have eligible clips**, with 21 to 818 each, so none is dropped.
  - **One Route A test person (b2d1) and one Route A dev person have no eligible clip** and drop out.
- **Hold-out verified** (2026-12-28, `verify_holdout`):
  - the MANIFEST lists all 1,727 videos of the committed list (list SHA `60f2b014…`);
  - every stored video matches the list's size and MD5, and every extraction exists.
- **Complete draw** (`reports/hand_transfer_test_draw.json`; landmark presence and length only, no reader):
  - **18 persons**, which meets the minimum of 18, so the test **runs**;
  - 360 clips, 20 per person;
  - the cache part is identical to the earlier cache-only draw.
- **fa10** has 288 eligible clips.
- **e2ca has no eligible clip** and drops out:
  - FSboard's clips carry rest margins, so in a check of 120 of its clips, 117 were longer than 8 s and 115 had hand
    presence below 0.85;
  - median length 12.5 s, median presence 0.61.
- **The draw file's SHA-256 is pinned above.**

## 3. Procedure (`hand_transfer_test.py run`, after declaration)

1. Write a once-only start marker before any render.
2. Render both arms of every drawn clip through the pinned selfie camera (render_pool, `--workers 4`), and re-extract
   cleanly.
3. **Crops:** every letter token at its v2-aligned span on the source.
   - Clips whose v2 reading has CER above 0.2 are skipped.
   - Margins of 3–10 frames, seed 20261231.
   - Kept only where the source window has the hand on at least 85% of frames.
4. Read the source, today and fix crops with v3 and with v2.
5. Write the result once to `training-runs/hand-transfer/adoption-v1/result.json`.

**Cost:** about 840 renders, roughly 6–7 hours on the Mac. $0.

## 4. Decision

Student-t on **per-person paired differences**: every person weighs the same, and there is no percentile bootstrap.
Every bound is one-sided at 97.5%. **Adopt only if T1, T2, T3 and V2 all pass.**

| Code | Measure | Bound |
|---|---|---|
| **T1** | mean per-person accuracy gain, fix − today | t lower bound ≥ **+0.02** |
| **T2** | per-person thumb-merge rate difference (S→A, E→N, M→N, O→N, T→A per crop; fix − today) | t upper bound ≤ **−0.35 × today's mean rate**. A difference, not a ratio, so a zero count is not a problem |
| **T3** | one confident-harm rule for every letter with ≥ 20 crops: per-person change in that letter's accuracy | harm is declared when a Holm-corrected one-sided t test (family alpha 0.025) rejects "change ≥ −0.05", that is, when its upper bound at the Holm level is below −0.05. **Any declared harm fails T3.** Every letter is reported. |
| **V2**, second reader | frozen v2 reads both arms: per-person accuracy change | fails when the t upper bound is below **−0.02** (confident overall harm). v2's per-letter results are reported. |

## 5. Report-only

- **T4, distance to an ideal transfer** (release-quality target, not an adoption criterion). For A, N, O, M, L and
  I: precision under today and under the fix, against the source landmarks on the same crops. **The gap to the
  source is shown first.**
- **Anatomy, both arms and both hands:**
  - thumb length against the rig's rest thumb;
  - joint-limit violations (flexion outside −30…100° at the finger MCP, 0…120° at the PIP, 0…95° at the DIP);
  - finger–finger and finger–thumb collision frames (segments within 0.12 dm).
- **Generated signing, no reader:** thumb-tip displacement on a fresh salted sample of 100 RC0 v4 word states (the
  100 development words excluded), today against the fix, **both hands**.
- **Left hand through the reader: unmeasured.** The transfer path spells with the avatar's right hand, and no
  left-hand spelling clip exists in this path. The left hand's compensation is measured only by the generated-signing
  displacement.

## 6. Disclosure

- **The fix was chosen on development data.** V4 was selected from about 15 variants over 6 runs on the 60
  development persons, plus the 14 persons the model was fitted on.
- **These bounds were set after those development results were seen.** That covers T3's form, T4's demotion to
  report-only, the Student-t design and the pool. T1 and T2's intent was set earlier, but their exact form here is new.
- **The draw is unread by any transfer read.** Earlier source-level reads of the test and dev persons are listed in §2.
- **Power.**
  - **The reviewer's variance-components estimate is about 0.6–0.7 adoption probability** (T1 about 64%, T2 about
    99%).
  - It assumes that the rig-oracle effect measured on development crops carries over to rendered crops. RT showed
    render and oracle agree within 0.004 CER.
  - Both that estimate and our simulation assumed about 21 persons. **The draw has 18,** so power is somewhat lower.
- **T3 can catch only large harm.** With 18 persons a letter's change must be clearly below −0.05 to be
  declared harm. **D, M and T**, the letters with the weakest development bounds, are reported prominently
  with their bounds.
- **T2 is measured against a mean over persons.** Its bound uses today's mean per-person thumb-merge rate, counted over
  all of a person's crops. A person with no S, E, M, O or T crop contributes a rate of 0.
- **Our own development power simulation** (`reports/hand_transfer_power_simulation.json`; the bounds were **not**
  tuned to it):
  - **Method:** random draws of 21 of the 72 development persons with crops, each person's clips resampled to 20, and
    the decision above.
  - **Adoption probability: 10.5%.** T1 passed 48%, T2 19%, T3 100%, V2 100%.
  - **Why it is pessimistic:** the median development person has only **2** distinct clips. Resampling them to 20
    keeps the noise of 2 clips, while the declared draw has 20 distinct clips per person.
  - **Sensitivity** (`reports/hand_transfer_power_sensitivity.json`, reported, not used to set anything):

    | Persons drawn from | Adoption probability |
    |---|---|
    | the 16 non-fit development persons with 4 or more distinct clips | **92%** |
    | all 24 persons with 4 or more clips | 96% |
    | all 60 non-fit persons | 8% |

    Power depends mainly on how much real data each person brings.
- **The forecast is uncertain**, and the test may reject V4.
- **Avatar code digest:** see §1. The renderer and its closure are byte-identical to `main`. The hand-transfer and
  selfie code sit outside the closure.
