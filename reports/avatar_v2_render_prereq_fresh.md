# Avatar v2 render-transfer prerequisite on a FRESH draw: pre-registration

Status: **PRE-REGISTERED**, committed before any render of these clips (2026-12-29 UTC). Development data.
- It runs **once**. A once-only R2 marker
  (`training-runs/hand-transfer/redesign-dev-v1/render-prereq-fresh/started.json`) is written before the first render,
  and a second start is refused.
- **Nothing is tuned afterwards, whatever the result** (coordinator's decision, 2026-12-29).
- The result is written once to R2 (`.../render-prereq-fresh/result.json`). The verdict is computed in code
  (`prerequisite` in the result).

## Candidate (frozen)

| Item | Value |
|---|---|
| Path | `scripts/render_avatar_v2.py` `install("v2", "off")`: the avatar v2 hand rig with the production direction copy and no hand fit |
| Build record | `reports/avatar_v2_hand_rig.json` |
| Config SHA | `397f3894e9db2ee79570bf2027023be7a1cb5185efa27b6e12df4089bf4575f9` |
| Rest frames (rounded) SHA | `2590b53f9d5d02f12684b3a9afa9bd2645aa8889b3409ad94f8ffae717f32070` |
| Weights (rounded) SHA | `642a95441210a101d465af03de86d58ca6de0ea9e8314c29e2e66a80374244c6` |
| Today's arm | v1, nothing installed |

**Code.** The whole tree is pinned by **the git commit that adds this file**. The run refuses a dirty tree and records
`git rev-parse HEAD` in its marker and its result. That covers the crops, alignment, readers, oracle, extractor and the
today path, not only the v2 files. For reference, SHA-256 of `avatar_v2_render_transfer.CODE` at pre-registration:

| File | SHA-256 |
|---|---|
| `scripts/avatar_v2_render_transfer.py` | `b593625be17451000cf2fc10850ac22ff542dba0307780b2015f51eedb37d9d1` |
| `scripts/render_avatar_v2.py` | `4ab93df6741c74374eaf2f60e5521c2f9bc6789db77168f9b449bb061a164c1a` |
| `scripts/avatar_v2_build.py` | `ba7cc8851a70b0cecb12cc3a27b5fd6b322e28df4b55b1a82bcdbded9c174292` |
| `signtranslator/hand_transfer/anatomical.py` | `4bf23ea8fe1c6ebab7d7c20c21e03db82927d48c8c905741e360d928218f1e1f` |
| `signtranslator/hand_transfer/palm_model_v2.py` | `6b045c0dc3a7a0280a2bbb566558063dd272ba36f7f2e9e42719f4482c1e4fbb` |
| `signtranslator/avatar_v2/hand_rig.py` | `e95150759b5b47695044e3dea1fa03cc2c7d11edda561698e4abc8d3e403d970` |
| `signtranslator/avatar_v2/axes.py` | `eb42f58d2edd7672d481fa891a81eab6590c8dc0fae62878f554d56cd12b3436` |
| `signtranslator/avatar_v2/thumb_targets.py` | `e835ef8765c12bf310f58ff29a6f3b13e3f3d451f11c39aee1db810c168832c5` |
| `reports/avatar_v2_hand_rig.json` | `fa5dfd78b308a8cdc9dbb87d53bff54398f3519fd32b522dd25094c0e795e539` |

## Draw

`reports/avatar_v2_render_prereq_fresh_draw.json`, SHA-256 `813f1c201b174ab0c4088a7f8ec3dc6427e3c710fef27995816d4c128a622ea5`. The run refuses any other file, and refuses
unless the rt-v2 selection file's SHA equals the draw's `selection_sha256`.
- **Pool:** rt-v2 gate entries 100–199. No hand-transfer or redesign run used them; every run took the first 100 (the
  diagnosis, the development stages) or the first 40 (the four render iterations, the second-reader study). An
  independent review checked every stored result.
- **Order:** SHA-256 of `"avatar-v2-render-prereq-fresh-v1:" + video_name`; the first 40.
- **Persons:** 15, all non-fit development persons; none is among the 14 diagnostic persons or the 44 rt-v1 persons.
  12 of them also appear among the iteration set's 16 persons, but none of the clips do.
- **Eligibility:** the gate's own rule (≥ 3 letters, 1.5–8 s, spelling hand present ≥ 85%).
- **Earlier reads**, all with today's avatar in v3-R (2026-12-28):
  - the rt-v2 gate read each clip's render;
  - GI-R read one isolated letter per clip from those renders.

  **v2 has never been rendered on them.**
- **Today's arm is rendered afresh in a new work directory.** The v3-R renders and their oracles are not reused, and
  today's gap on these clips was not computed before this file was committed.

## Procedure (exact)

```
set -a; source .env.r2.local; set +a
python scripts/avatar_v2_render_transfer.py run \
    --draw reports/avatar_v2_render_prereq_fresh_draw.json \
    --draw-sha256 813f1c201b174ab0c4088a7f8ec3dc6427e3c710fef27995816d4c128a622ea5 \
    --fit off --workers 4 \
    --split-dir <the Route A split files> \
    --work-dir <a NEW empty directory> --out <result.json>
```

- **Split files** (fetched with `fingerspelling_l1_v2.py fetch-split`, SHA-checked by it):
  - `signer_map` `c1d624b8…`
  - `exclude_signers` `7af939f6…`
  - `exclude_prompt_hashes` `bbc87d8e…`
  - `heldout_persons` `2c2de3a0…`
  - `identity` `cbf99016…`
- **Blender:** 5.3.0.
- **Rendering and reading are exactly as in the four iterations:**
  - selfie camera, clean re-extraction;
  - v2-aligned letter crops (CER ≤ 0.2, margins 3–10, seed 20261231, source presence ≥ 0.85);
  - frozen v3 reads the source, both renders and both rig oracles on identical crops.
- **Failures:**
  - each render that fails is retried once, automatically;
  - after a crash, the run may be continued **only** in the same work directory with `--resume` (finished renders are
    kept, checked against their `render_info.json`);
  - if any render still fails after its retry, the result is **INVALID**, reported as such, and not re-run.

## Bound (unchanged from the iterations)

Let `lo`, `hi` be the 95% person-bootstrap interval (2,000 resamples of persons, seed 1, `person_bootstrap`) of the
difference of gaps:

    (oracle − render) for v2  −  (oracle − render) for today

computed per crop and unrounded.

**PASS if and only if `lo ≥ −0.04` and `hi ≤ +0.04`.** Otherwise FAIL.

**Disclosed design facts:**
- **The two oracles differ in fingertip definition:** today's uses the fixed 0.2 dm tip; v2's uses its mesh
  fingertips. So part of any difference of gaps is the oracle definition, not the mesh. The prerequisite is defined
  on these oracles as they are, unchanged since the iterations.
- **Expected precision:** on the iteration set, 16 persons gave an interval width of about 0.048. A PASS therefore
  needs a mean difference of roughly ±0.016 or less; plain v2's mean there was +0.026.

## What follows

- **PASS:** finish the declared-test draft (`reports/hand_redesign_declared_test_draft.md`): population, second
  reader (frozen v2 full-clip CER), disclosures including the four iterations and this run. The FSboard download ask
  then goes back to the owner.
- **FAIL or INVALID:** write it up and keep plain v2 as a research candidate. The hand work moves to the Deaf-rater
  handshape check's evidence first.
