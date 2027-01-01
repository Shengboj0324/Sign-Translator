# Avatar v3: inventory and design note

Started 2027-01-01 10:04 UTC on branch `avatar-v3`. Build log and numbers: `reports/avatar_v3_build.md`.

Avatar v3 is an **opt-in** avatar version built from the owner's own game avatar package. It changes nothing in RC0:
`scripts/render_avatar.py`, `signtranslator/avatar_render/` and the RC0 avatar closure (digest `5ea19db3…`) stay
byte-identical, and the RC0 candidate pins (v4 177, v5 185, v6 8 files) are untouched. Nothing here is adopted by
its builder. Adoption needs a declared test on people never used before and, in the end, Deaf signers.

## 1. Inputs

The owner's package is `Avatar_Package_2026-12-31.zip`, SHA-256 `73867182…f97b`, 1,068,542,156 bytes. It is stored
privately in R2 at `avatar/owner-package/Avatar_Package_2026-12-31.zip`. After upload it was read back and matched
byte for byte. It is extracted read-only at `~/.sign-translator-ops/avatar-pkg/Avatar_Package_2026-12-31/`.
**None of its files is committed.** Derived binaries go to R2 `avatar/v3/…` and to `~/.sign-translator-ops/avatar-v3/`.

Files used, with their SHA-256 from the package's own `MANIFEST.csv`:

| Role | Package path | SHA-256 |
|---|---|---|
| Body, face rig, eyes (the owner's choice) | `04_blender_sources/faces_B192_M3_final/Civilian_F/SK_Human_Civilian_F_B192.blend` | `264822c4…` |
| The same body as FBX (cross-check) | `01_faces/B192_final/bodies_M3/export/SK_Human_Civilian_F_B192.fbx` | `185bc571…` |
| Hands and forearms, 194-bone rig | `04_blender_sources/hands_B156_M3_final/SK_B156_F_FPArms.blend` | `8e0fb1d8…` |
| Hair (grey bob, M4 locks) | `01_faces/B192_final/hair/M4_locks/SK_Gear_B192_Civilian_F_Locks.fbx` | `e71ebeb9…` |
| Hair fibre atlas | `01_faces/B192_final/hair/M4_locks/T_B192_Fibre.png` | `dee69706…` |
| Skin D, N, ORM, Utility | `01_faces/skin_textures/B93_v11_skin_and_hair_masks/T_B32_Civilian_{FLight_D,N,ORM,Utility}.png` | `fa935858…`, `2ace7344…`, `e420c633…`, `6ec6c669…` |
| Eyes, mouth, lashes, brows, scalp | `B32_eyes/*`, `B44_mouth_brows_lashes/*`, `T_B46_*`, `T_B25_Roots_D` | as in the manifest |
| Hand normals (OpenGL, +Y) | `02_hands/B156_final_hands/maps/T_B156_{Open,Curl}_N.png` | `77038cad…`, `e0db84dc…` |

The Civilian_F blend names 34 images by Windows absolute paths. Of the 23 distinct images, 17 are in the package.
Missing: the clothing textures `T_B27_Civilian_{D,N,ORM}` and `T_B21_{Twill_N,Twill_ORM,Civilian_Dust}`, which are
replaced anyway by the plain dark top, and the skin detail `T_SkinPores_D`. Without that detail, Blender's
missing-texture magenta mixes into the skin and turns it pink, so the pore detail node is bypassed.

**Character.** Civilian_F per the package's `M3/cast.json`: an older woman (65), fair tone, blue iris, straight
brows, a grey bob (hair colour linear RGB 0.306/0.282/0.257). She is fictional; the briefs state that no likeness,
scan or photo texture was used. Identity preset, applied once as the import notes say: Head_Broad, Nose_Convex,
Ear_Projecting and Ridge_Low at 0.62. Relaxed lid aperture (`neutral_blink`): 0.19.

**Licence.** The owner approved use. The package's skeleton and body shells derive from Epic's UE5 mannequin
(`SKM_Manny`, per the package's `gen_humans.py`), which is under the Unreal Engine EULA. **This is a pre-release
lawyer item and does not block building.** The faces start from MakeHuman hm08 (CC0). The render HDRI, if used,
is Poly Haven (CC0).

## 2. The package's rigs, read from the files

All of the following was measured by `scripts/avatar_v3_export.py` (inside Blender 5.3.0) and
`signtranslator/avatar_v3/assets.py`, not taken from the docs.

- **Body**: 15,812 vertices and 28,312 polygons. Material slots: Skin_Face, Cloth_Top, Cloth_Bottom, Boots,
  Hair_Face (scalp roots, brows, lashes), Eyes, Eye_Wet, Mouth. There are two UV sets and one corner colour
  attribute (`Col`, the hair and lash flags). The body has 112 shape keys and a 162-bone skeleton. The skeleton has
  several roots (`pelvis`, `ik_*`, `interaction`, `center_of_mass`); the game-only bones carry no skin weight.
  The character faces −Y, the signer's left is +X, and she is 1.818 m tall. She wears a long-sleeved jacket whose
  cuff ends about 3 cm past the wrist joint, over an inner shirt.
- **B156 female first-person arms**: 19,816 vertices; material slots Cloth_Top (a sleeve), Gear (the cuff) and
  Skin; 37 shape keys; a 194-bone skeleton. The skeleton is the body's list without the two eye joints, plus 34
  helpers. **The upper-arm, elbow and wrist positions are identical to Civilian_F's to 1e-5 m.** So the arms were
  built on the same reference, and no re-binding of the forearm is needed. Bones that differ:
  - the two forearm twist pivots, moved 6.2 mm and 3.6 mm (B152's oblique twist line);
  - every metacarpal and finger bone, moved 4.6–46 mm and re-oriented. The redesigned B148/B156 hand has a deep
    thumb CMC inside the thenar mound, re-seated knuckles and longer fingers.
- **Hair**: 12,044 vertices, rigid on `head`, with a 160-bone subset of the skeleton.

## 3. Our motion representation, and where each part goes

A canonical state (`signtranslator/pose/multichannel.py`) stores, per frame:
- 6D local rotations from swing IK. Body: Pelvis (world), Chest, upper arms, forearms, hands (wrists) and legs.
  Each hand (`left_hand`, `right_hand`): 15 finger-bone rotations, Thumb1–3 and Index…Pinky 1–3, rooted at the palm
  frame;
- `head_rotation` (world);
- `face`: 52 MediaPipe/ARKit blendshape scores, plus `blink`;
- left and right gaze vectors;
- `root_translation`, `head_translation` and `contact`, which no avatar renders.

The v3 retarget (`signtranslator/avatar_v3/retarget.py`) keeps the production method of `avatar_render/retarget.py`
unchanged. The project's own landmark IK is run on the v3 rest skeleton. That gives each canonical joint's
reference world frame. Each driven bone then gets `G_b = Δ_j Rest_b` with `Δ_j = W_j W_ref_jᵀ`. So every canonical
bone direction is reproduced exactly, whatever the proportions. The bone table:

| v3 bones | Driver | Note |
|---|---|---|
| `pelvis` | Pelvis (world) | root |
| `spine_01`, `_02`, `_03` | slerp Pelvis→Chest at 0.25, 0.5, 0.75 | as MakeHuman's spine05…03 |
| `spine_04`, `spine_05` | Chest | the clavicles hang from `spine_05`, so the measured chest frame reaches the shoulders |
| `neck_01`, `neck_02` | slerp Chest→Head at 1/3, 2/3 | |
| `head` | Head (world) | |
| `clavicle_*`, scapula/pectoral helpers | rest relation | **lost:** no shoulder-girdle channel (shrug) |
| `upperarm_l/r` | UpperArm + elbow-hinge twist | twist is chosen, not observed (as today) |
| `upperarm_twist_0*`, correctives | rest relation to `upperarm` | |
| `lowerarm_l/r` | Forearm (swing onto the hinge) | |
| `lowerarm_twist_02` / `_01` | 0.33 / 0.67 of the forearm-to-hand twist about the forearm axis | B152's split (today: 0.5 on one bone) |
| `hand_l/r` | Hand | |
| `wrist_inner` | the hand's roll about the forearm axis, no bend | B152 §Driving 3 |
| `wrist_outer` | rest relation to `hand` | B152 |
| `wrist_vol/dor` | rest relation to `lowerarm_twist_01` | flexion/extension drivers unspecified in the package |
| `thumb_01…03` | Thumb1…3 | `thumb_01` spans CMC→MCP = MediaPipe points 1→2 |
| `index/middle/ring/pinky_01…03` | Index…Pinky 1…3 | |
| `*_metacarpal` | rest relation to `hand`, or the fit (§5) | the knuckle arch |
| `*_01_half`, `*_02_half`, `thumb_02_half` | half the child joint's rest-relative rotation | B148 helpers.csv |
| `web_*` | slerp of the two neighbours' world deltas at ½ | B148 helpers.csv |
| `thenar`, `hypothenar` | rest relation | load translation is game-side |
| legs, feet | rest | waist-up framing |
| `eye_L/R` | gaze where valid, else eyeLook* | rigid eyes |

**Face → 56 AU shapes (opt-in, `--face au`).** The mapping is MediaPipe→FACS:

| MediaPipe | AU shape |
|---|---|
| browInnerUp | AU_BrowInnerUp_L/R |
| browOuterUp{L,R} | AU_BrowOuterUp_{L,R} |
| browDown{L,R} | AU_BrowDown |
| cheekSquint | AU_CheekSquint |
| eyeSquint | AU_LidTighten |
| noseSneer | AU_NoseSneer |
| mouthUpperUp | AU_UpperLipRaise |
| mouthSmile | AU_LipCornerPull |
| mouthDimple | AU_Dimple |
| mouthFrown | AU_LipCornerDepress |
| mouthLowerDown | AU_LowerLipDepress |
| mouthShrugLower | AU_ChinRaise |
| mouthShrugUpper | AU_LipShrugUpper |
| mouthPucker | AU_LipPucker |
| mouthFunnel | AU_LipFunnel |
| mouthStretch | AU_LipStretch |
| mouthPress | AU_LipPress |
| mouthRoll{Upper,Lower} | AU_LipRoll{Upper,Lower} |
| mouthLeft/Right | AU_MouthLeft/Right |
| jawOpen | AU_JawDrop and AU_LipsPart |
| jawForward | AU_JawForward |
| jawLeft/Right | AU_JawLeft/Right |
| cheekPuff | AU_CheekPuff |
| eyeBlink (mean of both eyes) | Blink |
| eyeWide (mean of both eyes) | LidsWide |

The six correctives are the product of their parents, as in the game. Scores use today's clip-median baseline. The
face is off by default, so the default v3 render has the relaxed neutral face.

## 4. Where today's renderer loses information

The confirmation read on 12-28 (F064) found 92% on real hands against 74% on avatar renders. The merges were
S→A, E/M/O→N, D→L and Y↔I. Hand-transfer diagnosis (`8124dfe`, `reports/hand_transfer_diagnosis.md`) traced them
to the retarget, not to rendering (the render adds 0.004–0.013):

1. **The palm is rigid and is not in the state.** The state stores finger-bone *directions* relative to the palm
   frame. Where the thumb base (MediaPipe point 1) and the knuckles (5, 9, 13, 17) sit comes from the rig. The thumb
   base causes S→A, E/M/O→N and T→A. The knuckle line causes D→L and R→U.
2. **Proportions.** The MakeHuman fingers are 11–20% short and the MCP pivots sit at the finger web. That causes Y↔I.
   Avatar v2 (D2) re-placed the joints: 0.825→0.876 on 40 development clips, but the fresh prerequisite failed
   (+0.016 [−0.033, +0.061]) and A→S opened.
3. **Thumb axial roll** (pronation with opposition) is not observed by swing IK, and no landmark constrains it.
4. **Twist** about every limb axis is chosen (elbow hinge, forearm share), not observed.
5. **Face.** MakeHuman's face units are bone rotations. Lip press, dimple, mouthClose and upper-lip shrug have no
   unit. v3's AU set has press, dimple and shrug. Still lost on v3: one-eye blink or wide (Blink and LidsWide are
   both eyes), one-sided cheek puff, tongue side, AU13 and AU27.
6. **Contacts** are not preserved: proportions differ and there is no contact model. This is unchanged in v3.

What v3 changes for the hands:
- (a) an anatomically redesigned hand (deep CMC, separate thumb MCP and IP, re-seated metacarpals, longer fingers),
  skinned with half-joint, web and palm helpers, a 0.67/0.33 twist split and wrist correctives;
- (b) **metacarpal bones that can move the knuckle line.** MakeHuman's metacarpals follow the hand rigidly in the
  production retarget;
- (c) a hand fit (§5) that places the rig's joints where the state's hand puts them, in palm units. The fit moves
  the thumb CMC and the ring and little metacarpals, so the two structural losses above can be addressed on this rig.

## 5. What must be built

1. `avatar_v3_export.py` (inside Blender): package files to a numpy archive (mesh, polygons, UVs, colours, weights,
   shape deltas, bones), read-only.
2. `signtranslator/avatar_v3/assets.py` and `rig.py`: the graft. Use Civilian_F for everything except the hand.
   Remove the body's own hand and forearm skin past a cut plane 80% of the way down the forearm, inside the sleeve.
   Add B156's Skin faces past 75% (the overlap stays hidden in the sleeve). The skeleton is Civilian_F's plus
   B156's helpers; B156's frames are used for every bone B156 has. Weights are normalised to a partition of unity,
   and game-only bones are dropped. Units are decimetres in the project frame (x = signer's left, y up, z facing),
   so the collision and motion-quality constants stay in their units.
3. Shape correctives: the identity preset once; neutral blink; B152's wrist set (PRON_UlnarHead, SUP_Flat,
   TWIST_Vol, WRIST_DTM_Ext/Flex, WRIST_Dev_U/R) on its smoothstep curves; B148_Oppose from the thumb CMC swing,
   saturated at 60° (RIG.md's trial limit, an assumption). The face AUs are opt-in.
4. `avatar_v3/retarget.py` (§3) and `avatar_v3/check_view.py`, an alias view. It exposes the v3 rig under
   MakeHuman's bone names, so the existing checks run on v3 unchanged: direction errors, lateral and structural
   handedness, shake and articulation, the collision measure and correction, and the anatomical hand fitter.
5. `avatar_v3_scene.py` (inside Blender) builds the render scene once: the package materials relinked to the
   package textures, the pore node bypassed, and Cloth_Top recoloured to one plain dark colour. Cloth_Bottom,
   boots and the inner shirt are dark too. The hair gets a fibre-atlas material, the hands a skin material matched
   to the face, and the scene has a neutral backdrop and soft 3-point lighting. `render_avatar_v3.py` poses every
   mesh in the project Python (as today), writes a bundle, and Blender sets vertex positions per frame. The bulk
   setting is EEVEE; the demo setting is EEVEE at high samples (Cycles optional). The camera is a fixed
   interpreter frame (waist up, the whole signing space), the same for every clip.
6. The checks and readings listed in `reports/avatar_v3_build.md`.

## 6. Risks

- **Licence** (above): a pre-release lawyer review.
- **Rig fidelity.** The package documents helper and corrective drivers only in part: wrist flexion helpers and Act_
  pose correctives are unspecified. v3 drives what is specified and leaves the rest at rest. **Check:** numpy
  skinning against Blender's own armature deformation on posed frames (`tests/test_avatar_v3.py`).
- **Seam.** The hand is a different mesh from the body. Under large forearm roll the B156 forearm could show
  through the sleeve, or the gap could open. **Check:** a sleeve-clearance measure on posed frames.
- **Domain shift for the reader.** The letter reader (frozen L1 v3) was trained on real selfie video. A more
  realistic hand may read better or worse, so it is measured on development people before any claim.
- **Render cost.** The mesh is about 3x today's vertex count and has textured PBR skin.
- **Fresh people for an adoption read.** All Route A test/dev persons and fa10 are read, and rt-v2 gate entries
  100–199 were used by the v2 prerequisite. The only unread fingerspelling population known is FSboard val/test
  (30 persons). Fetching it needs a committed owner approval record (queued ask of 12-29). **No adoption read can
  run without it.**
