# Avatar hand transfer: status

**The problem.** When a real hand pose (landmark-derived state, or a generated state) is moved onto the avatar's rig,
different handshapes become hard to tell apart. Read through the fingerspelling reader on the render path:
- S turns into A;
- E, M and O turn into N;
- D turns into L;
- I and Y are confused.

**This affects every generated word,** not only fingerspelling, because the same retargeting carries all signing.

## Diagnosis (development data only)

**Material:** isolated-letter crops of 200 render-transfer clips from 60 persons. They were read by the frozen v3
reader on the rig's posed hand, without rendering.

**What the transfer gets right:**
- The retarget carries every finger bone's **direction** exactly (to 3e-15).
- The collision correction changes nothing.
- No finger joint limits are applied.
- The MediaPipe-to-rig joint mapping is correct.

**Where the loss comes from:** the rig's **rigid palm.** MediaPipe's palm points move with the handshape, and the
rig's do not.
- **Thumb base.** It sits lower in real hands and moves as the thumb crosses the palm. It causes S→A, E/M/O→N, T→A and
  half of E→O.
- **Knuckle arch.** It causes D→L and R→U.
- **Bone lengths.** The rig's finger proximal bones are much shorter than MediaPipe's (index 0.26 against 0.41 of the
  wrist-to-middle-knuckle length). They cost about 0.05 accuracy and cause Y→I.

## The fix: V4 (opt-in, never the default)

**What it does** (`signtranslator/hand_transfer/compensation.py`, outside the avatar package):
1. A ridge model predicts the palm offsets from what a state carries, namely the bone directions. It was fitted on 14
   development persons; on held-out persons R² is 0.40.
2. V4 places the whole thumb chain from the predicted thumb base.
3. It arches the knuckles while keeping their sideways spread exactly.
4. It applies to the right hand, then the left through the mirrored model.

**Renders:** `scripts/render_avatar_ht.py --hand-transfer v4`.
- `render_avatar.py` and the avatar code closure are unchanged.
- RC0's avatar code digest stays `5ea19db3…`.
- With the option off the rig input bundle is byte-identical.

**Development results** (crop accuracy; source landmarks 0.935):

| Measure | Today | V4 |
|---|---|---|
| Crop accuracy, 60 non-fit persons | 0.781 | 0.834 |
| Thumb merges | 56 | 7 |
| Thumb-tip displacement, 100 generated RC0 v4 words | 0.21 | 0.08 |

## Declared adoption test

**Declared** 2026-12-28 14:04 UTC. Rule `reports/hand_transfer_declared_test_draft.md`, SHA `406eabaa…`.

**Population:** 18 persons no transfer work had read:
- 10 Route A test persons;
- 6 Route A dev persons;
- competition participant 47;
- FSboard fa10.

**Run:** 360 clips, 720 renders (today and fix), 5,534 letter crops.

**Verdict: NOT ADOPTED.** V4 stays opt-in. There is no rater comparison, and the default transfer is unchanged.

| Test | Result | Bound | Verdict |
|---|---|---|---|
| T1, per-person accuracy gain | +0.032 (0.767 → 0.805), lower bound +0.0135 | ≥ +0.02 | FAIL |
| T2, thumb-merge rate difference | −0.026, upper bound −0.019 | ≤ −0.014 | pass |
| T3, confident harm per letter (Holm) | none declared (T −0.089, p 0.044; O −0.092, p 0.067) | — | pass |
| V2, second reader | −0.006, upper bound +0.001 | not below −0.02 | pass |

**Report-only** (render precision with V4 against the source):

| Letter | V4 | Source |
|---|---|---|
| L | 0.72 | 0.99 |
| N | 0.82 | 0.98 |
| M | 0.90 | 0.98 |
| O | 0.89 | 0.96 |
| A | 0.92 | 0.99 |
| I | 0.93 | 0.95 |

- **Generated words:** thumb displacement right 0.209 → 0.085, left 0.215 → 0.070.
- **Collisions:** collision frames 52% → 39%.

**Private R2:**

| Item | Key |
|---|---|
| Result | `training-runs/hand-transfer/adoption-v1/result.json`, SHA `1500434a…` |
| Start marker | `training-runs/hand-transfer/adoption-v1/started.json` |
| Renders, both arms | `renders/hand-transfer-test-v1/{today,fix}/`, INDEX.json in each and at the top |
| Hold-out videos and extractions (FSboard e2ca, fa10) | `acquisition/2026-10-17-v1/fsboard-holdout-v1/` (MANIFEST verified) |
| Development renders | `renders/hand-transfer-dev/`, `renders/hand-transfer-dev-v2/` |

**Correction (2026-12-29): the V2 check was vacuous.**
- The second reader, frozen v2, cannot read isolated-letter crops. It was never trained on isolated or held letters;
  v3 added them.
- In this test it read today's crops at 0.029 and the fix's at 0.025 (per-letter means in `decision.V2.per_letter`),
  so "V2 pass" checked nothing.
- **The NOT ADOPTED verdict stands:** it rests on T1.
- Later rules need a second reader that reads isolated crops (`reports/hand_redesign_declared_test_draft.md` §3).

## Next options

1. **A rig whose palm can follow the hand:** movable thumb base (CMC) and knuckle arch in the avatar itself, rather
   than compensation after the fact.
2. **Contact-aware fitting for E/O and D:** fingertips resting on the thumb versus meeting it. Both development
   variants tried so far had no effect.
3. **Finger bone lengths:** the rig's are much shorter than human proportions, which drives the I/Y confusion.
4. **Any new fix needs a fresh unread population.** All Route A test/dev persons and fa10 are now read. e2ca has no
   clip eligible under the current rule.

## Correction (2026-12-29)

`scripts/hand_transfer_diag.py` `cache_states` picked each generated word's state by sorting the pick sizes as text, so "8" sorted after "16" and the best-of-8 state was used instead of the product's best-of-16 for words whose cache holds both. This affects only report-only numbers: the development measure of thumb displacement on 100 generated RC0 v4 words, the development demo renders, and the adoption test's report-only generated-signing measure. The adoption decision (T1-T3, V2) read letter crops from real clips and did not use these states. The picker now takes the largest pick numerically.

## Redesign (2026-12-29, development only)

`docs/research/hand_redesign.md` holds the literature, a rig audit, a root-cause plan per merge, three ranked designs,
a draft declared-test template and the development numbers.

**Measured on the rig oracle, non-fit persons:**
- Rotation-only fixes on today's rig are capped at about V4's level:
  - D1 (`signtranslator/hand_transfer/anatomical.py`, `scripts/render_avatar_hand.py --hand-redesign d1`) reads 0.831
    against V4's 0.834;
  - even a fit to the true source positions reads only 0.826.
- Rebuilding the rig's joint placement, D2 (preview only, needs a re-rigged mesh), reads 0.852, against 0.781 today.
  It fixes E → O, D → L and the L/O precision.
- A and R stay open.

**Avatar v2 built (2026-12-29, development).**
- The hand rig is rebuilt: knuckle pivots at MediaPipe proportions inside the unchanged CC0 mesh, calibrated hinge
  axes, re-skinned with thumb-web smoothing (`signtranslator/avatar_v2/`).
- On rendered video (40 development clips) the v2 rig alone reads 0.876, against today's 0.825, and its mesh deforms
  better than today's.
- The D3 thumb fits gained on the rig oracle (up to 0.884) but not on the mesh: O was read as E.
- **The render-transfer prerequisite is not met.** The single pre-registered fresh run (40 new clips) gave a
  difference of gaps of +0.016, interval [−0.033, +0.061]: FAIL, as pre-registered.
- On those renders v2 still read 0.865 against today's 0.816 (A fell from 0.97 to 0.79).
- **Plain v2 is a research candidate.** The hand work now waits on the Deaf-rater handshape check's evidence.
- The draft declared test (30 FSboard validation and test persons) is `reports/hand_redesign_declared_test_draft.md`.
