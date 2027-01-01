# Avatar v3 build: running report

Branch `avatar-v3` from `main` c8b3caa. Design note: `docs/research/avatar_v3_design.md`. Times are UTC.
Builder's report only: nothing here is adopted. Every handshape number below is read on DEVELOPMENT people only.

## Log

- 2027-01-01 10:04: branch created. I read the package README, the memory notes, the v2/hand-transfer history and the render pipeline.
- 10:10: owner zip uploaded to private R2 `avatar/owner-package/Avatar_Package_2026-12-31.zip`, with a sidecar
  `….sha256`. Read back from R2 in full: 1,068,542,156 bytes, SHA-256 `738671820544b4d8bbecde344d52f3f309228e0a63c22f681888625525f9f97b`,
  matching the expected value.
- 10:07: `scripts/avatar_v3_export.py` read the Civilian_F blend and FBX, the B156 F arms blend and the Civilian_F
  locks FBX in Blender 5.3.0. Arm chain positions are identical between body and B156 to 1e-5 m. Hand bones differ
  by 4.6–46 mm (the redesigned hand). Body: 15,812 vertices, 112 shapes. Arms: 19,816 vertices, 37 shapes.
- 10:09: preview render of the unmodified blend. Skin renders pink: the missing `T_SkinPores_D` is magenta and
  mixes in. Clothing textures are missing, which does not matter because they are replaced. The jacket has long
  sleeves, with the cuff about 3 cm past the wrist.
- 10:20: rig graft built (`signtranslator/avatar_v3/rig.py`). 185 bones: 196 minus 11 game-only bones, none of
  which carries skin weight (checked). Body 13,849 vertices (1,963 hand and forearm skin vertices past 0.80 of the
  forearm removed), hands 15,047 vertices (B156 Skin past 0.75), hair 12,044 vertices. 149 shapes.
  - **Instrument check: numpy skinning against Blender's own armature deformation.** On a random pose of 25 bones
    plus 5 shapes, the median and p99 differences are: hands 0.00015 and 0.0004 mm, hair 0.0003 mm, body 0.0001 mm
    median. Body p99 is 2.1 mm and max 2.5 mm, **all on sleeve vertices weighted to the two forearm twist pivots**,
    which the graft moves to B156's positions (6.2 and 3.6 mm away). That is intended, so the sleeve pivots with the
    hand's forearm.
  - Two bugs were caught by this check before any render. The body blend is saved in REST pose position (Blender
    ignored the pose), and the package's arm bones carry Unreal's orientation (x along the limb), so rest frames
    are re-oriented to y = head → next joint. Skinning does not change; `frame_change` is recorded.
- 10:24: v3 retarget (`avatar_v3/retarget.py`) is the production method. On a generated demo state, the direction
  errors are 0.0000° median and max 1.2e-6° for every arm, thumb and finger bone; head 0.0°.
  - **FINDING, RC0 renderer (not changed here):** the production forearm twist share
    (`avatar_render/retarget.py`, `_twist_about`) takes `2·atan2(p, w)` from SciPy quaternions, which are not
    canonicalised, so the angle can leave (−180°, 180°]. `lowerarm02` then gets half of the long way round, an extra
    180° twist of the distal forearm. On the ten RC0 v6 demo states, **115 of 1,392 frames (8.3%)** have
    |twist| > 180°. v3 wraps the angle. Reported to the coordinator. The RC0 avatar digest must not change, so this
    is for an RC0 owner decision.
- 10:27: scene builder (`scripts/avatar_v3_scene.py`) and build driver (`scripts/avatar_v3_build.py`). In the scene,
  every part's remaining vertices equal the rig's rest vertices (max 0.0 m for body and hands, 7e-8 m for hair).
  Missing images: only the six clothing textures and `T_SkinPores_D`, all replaced or bypassed.
- 10:30: `scripts/render_avatar_v3.py` end to end, on demo sentence v1-04 (73 frames, bulk 768 px):
  - RC0's acceptance thresholds pass, with 0.0° median errors;
  - the rendered raised-left-arm mirror probe passes (100% of the above-head foreground on the viewer's right);
  - the lateral and structural handedness checks pass;
  - re-rendering frame 0 in a second process is bit-identical;
  - no hand leaves the frame in signing space (the left hand hangs below the frame on 11 of 14 rest frames);
  - the render took 25 s: 6.5 s Python (3.8 s collision), 16.4 s Blender (0.23 s per frame).
- (Times above were corrected against the clock at 10:32; the first draft of this log had them up to 55 min ahead.)
