# Hand redesign (avatar v2 hand rig; D3 thumb fits studied, not frozen) ADOPTION test: rule

Status: **DRAFT, NOT DECLARED** (2026-12-29).

**Frozen candidate (2026-12-29 11:50 UTC, coordinator's stopping rule): the v2 rig alone**
(`render_avatar_v2.py --avatar v2 --hand-fit off`: rebuilt joints and skin, the direction copy, no hand fit). The four
render-level variants are in `reports/avatar_v2_render_transfer_summary.json`.

**Not ready; plain v2 is a research candidate.** The pre-registered FRESH prerequisite run (2026-12-29 14:49 UTC;
40 new clips, 15 persons, 489 crops; R2 result `df74b869…`) **FAILED, validly**:
- the difference of gaps is +0.016, interval [−0.033, +0.061]; the upper end is over +0.04;
- on renders plain v2 led today (0.865 against 0.816; per-person +0.052, lower bound +0.014);
- per the pre-registration, nothing is tuned, the FSboard ask is not renewed, and the hand work moves to the Deaf-rater
  evidence first.

Earlier, on the iteration set, the prerequisite was also not met:
- **the frozen candidate:** difference of gaps +0.026, 95% interval [−0.000, +0.048]; the upper end is over +0.04;
- **the D3 fit variants failed clearly** (+0.071 to +0.087).

A declaration needs the prerequisite met first, on a fresh development draw (new clips, not the 40 used for the four
iterations), with no further tuning on those 40.

**Earlier result (d3cl) that set this off:**
- the v2 render loses 0.047 against its own rig oracle, while today's render gains 0.037;
- the difference of gaps is +0.085, 95% interval [+0.039, +0.143], outside ±0.04.

The coordinator's decision is that the prerequisite stays unchanged. The FSboard fetch ask is held until it passes
(`docs/research/hand_redesign.md`, progress log).
- Placeholders in `<…>` are filled when the design is frozen.
- Nothing in the population below has been fetched, extracted, rendered or read for this test.
- The counts come from FSboard's metadata JSON only.

Code digest: `<hand_transfer_test.code_digest(), CODE_FILES + the v2 files listed in §1>`

Draw SHA-256: `<reports/fsboard_valtest_v1_list.json>`. Today: `1675d2e6…`, drawn from metadata only by
`scripts/fsboard_valtest_fetch.py draw`.

## 0. What adoption means

**Question.** Does the frozen avatar v2 hand rig, with its frozen hand fit, read better than today's avatar? Today
means today's rig and transfer, and is the arm that decides. The test asks for no confident harm on any letter, on
people no part of the hand-transfer or redesign work has read.

**Adoption PERMITS one thing only:** the blinded, paired Deaf-rater comparison (`docs/research/hand_redesign.md` §7).
- That comparison has its own no-worse and preference bounds, fixed before anyone rates.
- **The default avatar changes only if both pass.**
- RC0's pinned avatar is never changed. v2 is a new avatar version.

**Arms:**

| Arm | Rig | Command |
|---|---|---|
| today (decides) | v1 | production path, nothing installed |
| design | v2 | `render_avatar_v2.install("v2", "<frozen fit>")` |
| V4 (report-only) | v1 | `render_avatar_ht.compensate(..., "v4")` |

**How every arm renders.** Through the pinned selfie camera (`fingerspelling_render_transfer.Avatar.render`, Blender
entry `render_avatar_selfie.py`), in spawn workers whose initializer installs that arm's wrappers, as
`scripts/avatar_v2_render_transfer.py` does. It is not the product camera of `render_avatar.py`. The worker module
and every file it imports are in the code digest.

## 1. Frozen design

| Item | Value |
|---|---|
| Rig build | `signtranslator/avatar_v2/hand_rig.py`, `axes.py`, `thumb_targets.py`; `scripts/avatar_v2_build.py`. Record `reports/avatar_v2_hand_rig.json`: config SHA `<…>`, rest and weights rounded SHAs `<…>`, axes, palm-model, ratio and thumb-model file SHAs `<…>` |
| Source assets | MakeHuman commit `a8bc2d54`, `base.obj` `8e761e66…`, `default.mhskel` `99f179bc…`, `default_weights.mhw` `0f3641d6…`; CC0 1.0 |
| Hand fit | **none** (`--hand-fit off`: the production direction copy on the v2 rig). The D3 fits (`d3cl`, `d3f`, `d3s`) were studied and not frozen: their rig-oracle gains do not reach the rendered mesh. |
| Render wrapper | `scripts/render_avatar_v2.py`. `render_avatar.py` and `signtranslator/avatar_render/` are byte-identical to `main`; RC0's avatar code digest is `5ea19db3…`; the 177 RC0 v4 pins are unchanged |
| Unchanged | fill, FILTER_V1, retarget, collision correction, the pinned selfie camera, the clean extractor, frozen v3 (decides), frozen v2 (alignment and second reader) |

**Prerequisite (development persons only, before declaration).** A render-transfer calibration of the v2 rig,
`scripts/avatar_v2_render_transfer.py run` (the four iterations used `--clips 40`; the single fresh run is
pre-registered in `reports/avatar_v2_render_prereq_fresh.md`):
- **Pairing:** every crop is read three ways (source, render and rig oracle) with identical windows. The oracle hand
  is the rig's joints projected through the same camera, inside the render's own extracted pose.
- **Pass:** the 95% person-bootstrap interval of the difference of gaps, (oracle − render) for the design minus
  (oracle − render) for today, lies within ±0.04.
- **Why ±0.04:** about 40 clips give about 500 paired crops (508 in the iterations). The interval has to say "the re-skinned mesh loses no
  more than today's mesh does", not settle a small effect.

## 2. Data: about 30 persons no reader has read through any avatar

**Population: FSboard's validation and test signers** (CC BY 4.0, Georg et al., arXiv 2407.15806). Counted from
`daun_v3-{validation,test}.json` metadata only.

| Split | Signers | Fingerspelling clips | Eligible clips per signer (≥ 3 letters, annotated span 1.5–8 s) | Earlier reads |
|---|---|---|---|---|
| validation | 15 | 12,022 | 176–717 (with `sensitiveContent` excluded); all 15 have ≥ 10 | **none found**: no recorded reader run used this split. l1v2-a and l1v3-a are Route A, and the Route B config `l1_v2b_draft` was never run. A landmark cache of FSboard's released landmarks exists in R2, unread. |
| test | 15 | 12,529 | 189–666 (with `sensitiveContent` excluded); all 15 have ≥ 10 | **source level only**: L1 v1's declared validation (2026-12-26) read the test split's FSboard-released landmarks, which are corrupted. **No transfer read.** |

**Videos.** Every one of the 30 has downloadable raw videos, so our own clean extractor can be used (FSboard's
released landmarks are corrupted, and the competition copy has the colour-channel bug).
- **Source:** the complete Kaggle listing of `googleai/fsboard`, taken 2026-12-25 with all 150,980 files listed
  (`~/.sign-translator-ops/fsboard/files.json`; log "DONE all 150980 1.452 TB").
- **Video folders:**

  | Folder | Files | Signers |
  |---|---|---|
  | `daun_v3/video_clips/daun_v3-validation/` | 12,022 | 15 |
  | `daun_v3/video_clips/daun_v3-test/` | 12,529 | 15 |
  | `daun_v3/video_clips/daun_v3-train/` | 70,699 | 94 |
  | `dmk_v3/video_clips/dmk_v3-train/` | 55,504 | 72 |

- **Per signer, the validation and test video counts equal the metadata clip counts exactly.** Validation runs from
  455 (ebdb) to 988 (661f); test from 285 (f602) to 1,133 (515f).
- **Correction to an earlier statement.** The declared L1 v2 rule (`reports/fingerspelling_instrument_rule_v2.md`, the
  Route B table) says the validation split has "no validation videos". The complete listing contradicts this. That
  rule is declared and is not edited here; an erratum is for its owner.
- **Before the draw**, the listing is re-checked for the drawn files only: each fetch either succeeds with size and MD5
  matching the metadata, or the clip is replaced by the next in that person's ranking (a fixed rule). A person who
  then has fewer than 10 kept clips is dropped.

**Fingerspelling-reader (L1) uses of these persons, checked 2026-12-29:**
- **L1 v1** read the FSboard test split's released landmarks once, as its in-domain test (2026-12-26). The v2 rule
  then retired that split for every L1 route.
- **L1 v2 and v3** ran Route A (competition data). The 30 are their `heldout_persons`: excluded from training and
  never read.
- **L1 v2's Route B** planned the FSboard validation split as its untouched in-domain test. Route B is a fallback that
  was never run, since v2 and v3 went Route A, and its stated premise ("no validation videos") is wrong.
- **The L1 v4 design** (`reports/fingerspelling_l1_v4_design.md`) tests on the Route A test persons, the 0bea G0
  videos and held-out asl-signs participants. It plans no read of FSboard validation or test persons; its FSboard
  mention is an identity heuristic over the competition reference set.
- **Therefore nothing L1-related still plans to read these 30 as untouched.**
- **Disclosed consequence:** this test reads them through the avatar *and* at source level (frozen v3 reads every
  source crop, for T4 and the alignment). Afterwards **the FSboard validation persons are no longer unread** and can
  never serve as an untouched L1 test set; Route B is retired with them.
- **Alternative, if the coordinator wants to keep the validation persons untouched for L1:** use the 15 test persons
  only. Power drops: about 57% for a declared gain of +0.042, about 84% for +0.05. Recommendation: use all 30.

**Checks against every held-out and used list:**
- Neither split overlaps FSboard train (117 signers: 94 in daun_v3 and 72 in dmk_v3, some in both).
- None of the 30 is mapped to a 2023 competition participant (all 114 mappings are FSboard train).
- None is on `exclude_signers` (competition 47, 92, 112, 159; FSboard 0ba8 for parity, 0bea for the G0 videos).
- None is in the adoption test's pool:
  - 11 Route A test and 7 Route A dev persons, all mapped to FSboard train;
  - participant 47, unmapped. `identity.json` records 0 unique-phrase hits of its 860 phrases against FSboard
    metadata, validation and test included;
  - fa10 and e2ca, FSboard train.
- None is among the rt-v1/rt-v2/diagnostic development persons (all competition participants).
- All 30 are exactly Route A's `heldout_persons`, which v2 and v3 excluded from training.

**Draw** (`scripts/fsboard_valtest_fetch.py draw` → `reports/fsboard_valtest_v1_list.json`, committed before
declaration; never runs a reader):
1. Per person, rank fingerspelling clips by SHA-256 of `"hand-redesign-v2-adoption:" + clipFilename`.
2. Keep metadata-eligible clips: at least 3 letters, annotated span 1.5–8 s, and `sensitiveContent` false (75 clips
   per split are flagged; they are never drawn).
3. Take the first 30 ("draw") and the next 10 ("pool"): 40 per person, 1,200 videos, 9.22 GB.
4. Fetch each video alone from Kaggle `googleai/fsboard`, checking size and MD5 against the metadata. Store it once in
   private R2 (`acquisition/2026-10-17-v1/fsboard-valtest-v1/`) and extract it with the clean v3 extractor, as
   `fsboard_holdout.py` does.
5. Keep a clip if the spelling hand is present on ≥ 85% of the frames of its **annotated span**. FSboard clips carry
   rest margins outside the span, so the span is the window. Landmarks only.
6. Keep the first 20 usable clips per person, in rank order. Drawn clips come first; pool clips replace any that
   fail the fetch check or the presence rule.
7. Drop a person with fewer than 10. **The test runs only with ≥ 24 persons.**
8. Size: up to 600 clips, about 1,800 renders (three arms with V4).

**If FSboard is ruled out, the alternatives:**

| Population | Persons available | Usable for | Notes |
|---|---|---|---|
| PopSign v1 test signers | 8 (47 signers in total; mirror in progress, about 45 of 1,317 archives) | a **handshape-level** test only: no fingerspelled letters, so the letter reader cannot decide | CC BY 4.0; its data card lists sign→English translation as an unsuitable use (we would only render and grade handshapes) |
| DailyMoth | unknown | **not suitable for letters**: unlabelled spans, news signing, licence unchecked | owner's OK needed for a new dataset |
| New consented recordings | as recruited | letters and handshapes on demand, the cleanest population | the consent form, an ethics check and fees; about 30 persons × 20 clips |

## 3. Procedure (after declaration)

1. Write a once-only start marker before any render.
2. Render all three arms of every drawn clip through the pinned selfie camera with `--workers 4`, then re-extract
   cleanly. Each render covers the annotated span plus 0.3 s each side, and keeps the source's own timestamps.
   Alignment and crop windows are computed on the FULL source clip in source time, so the crop windows apply to the
   render unchanged.
3. Crop every letter token at its v2-aligned span on the source (CER ≤ 0.2, margins 3–10 frames, seed 20261231). Keep
   a crop only if the source window has the hand on at least 85% of frames.
4. Read source, today and design with frozen v3 (decides).
   - **Second reader: frozen v2's full-clip CER**, chosen on development evidence (`scripts/second_reader_eval.py`;
     the 40 rt-v2 clips and 508 crops of the render-transfer check). Frozen v2 reads every whole source clip and every
     whole render; CER is against the prompt, computed exactly as `hand_transfer_test.align` computes the source CER.

   | Candidate | Source reading | Today | v2 + d3cl | Verdict |
   |---|---|---|---|---|
   | frozen v2, isolated crops | ~3% accuracy | — | — | cannot read isolated letters (adoption-v1's V2 was vacuous) |
   | OpenFS `recognizer_fsboard`, isolated crops | 1.4% accuracy; 25% on the first decoded letter | — | — | a phrase model: hallucinates whole phrases from 4–14 frames (a T crop read as "travel at the speed of light") |
   | OpenFS `recognizer` (Chicago), isolated crops | not measured | — | — | our export left out the pose that its preprocessing checks (wrist above elbow), so it dropped every hand. It is the same phrase decoder; not pursued |
   | **frozen v2, full-clip CER** | **0.002 CER (39 clips)** | 0.046 | 0.060 | **reads whole clips well and separates the arms** |

   - **V2 bound:** the per-person change in full-clip CER, design − today, fails when its t lower bound exceeds +0.02
     (confident harm: the design's renders are read worse).
   - **Disclosure:** v2 is also the aligner. Reading a render's whole clip is a separate read of different input
     (the render, not the source).
5. Write the result once to `training-runs/hand-transfer/redesign-v2-adoption/result.json`.

**Cost.** Mac only, $0. About 1,800 renders (about 14 h), plus 1,200 video fetches and extractions (about 4 h).

## 4. Decision: `hand_transfer_test.decide` for T1–T3; V2 replaced (§3.4)

`decide`'s own V2 uses isolated-crop second readings, which frozen v2 cannot make. Here V2 is the full-clip CER test
of §3.4, computed alongside `decide`.

Student-t on per-person paired differences; every bound one-sided at 97.5%. **Adopt only if T1, T2, T3 and V2 all
pass.**

| Code | Measure | Bound |
|---|---|---|
| **T1** | mean per-person accuracy gain, design − today | t lower bound ≥ +0.02 |
| **T2** | per-person thumb-merge rate difference (S→A, E→N, M→N, O→N, T→A) | t upper bound ≤ −0.35 × today's mean rate |
| **T3** | per letter with ≥ 20 crops: Holm-corrected one-sided t test of "change ≥ −0.05" | any declared harm fails. `decide()` lists D, M and T as prominent. **A is also reported prominently** (it was harmed on development data before D3). |
| **V2** | second reader: frozen v2 full-clip CER on whole renders (§3.4), per-person change design − today | fails when the t lower bound exceeds +0.02 |

## 5. Report-only

- **T4:** precision of A, N, O, M, L and I for today, the design and the source.
- **Named pairs:** per-person confusion rates with bounds for E↔O, D↔L, T↔A, S↔A, P↔K and Y↔I.
- **V4** against today and against the design.
- **Mesh and anatomy, both arms:**
  - hand faces collapsing or stretching (area ratio < 0.3 or > 2.5);
  - worst edge stretch;
  - finger–finger collisions;
  - limit violations on the calibrated axes.
- **Generated signing:** a fresh 100-word RC0 v4 sample, both hands. Thumb-tip displacement from the target hand,
  and the mesh checks.

## 6. Disclosure

- **The design was chosen on development data:** the 60 rt-v1/rt-v2 persons and the 14 fit persons. That took four
  development rounds with about 30 stage variants (`docs/research/hand_redesign.md` §5 and the progress log).
- The palm model v2, the thumb relations and the hinge axes were fitted on the fit persons only.
- **Render-level iterations on the same 40 rt-v2 development clips** (16 persons; the render-transfer prerequisite
  set), counted:
  1. v2 + d3cl;
  2. plain v2 (rig only);
  3. v2 + d3f (d3cl + skin floor);
  4. at most one more variant.
- **Coordinator's stopping rule:** stop after d3f plus at most one more. If the prerequisite still fails, freeze plain
  v2 (rig only) as the candidate. The ±0.04 bound is unchanged. Choosing among these on that set makes its
  prerequisite reading optimistic, which is one more reason the declared test uses fresh persons.
- **The code digest must include the v2 build record and every input it pins** (`reports/avatar_v2_hand_rig.json`,
  `configs/avatar_v2/*.json`, the palm model, the ratios), because `avatar_v2_build.load_v2` trusts the record.
- **Power,** from the adoption test's per-person SD of 0.037:
  - with 30 persons the observed gain must be at least about +0.034;
  - a declared gain of +0.042 (development +0.07 × V4's shrinkage of 0.6) passes T1 with about 89% probability (about 80% at the minimum of 24 persons); V4's declared +0.032 would pass with about 40%.
- **What has read these persons:** the FSboard test persons were read at source level once (L1 v1, corrupted released
  landmarks); the validation persons never. **This test is a transfer read with the frozen v3 reader, plus that
  reader's source-level read of the same crops. It ends the validation persons' unread status for any future L1
  version** (§2).
