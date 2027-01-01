# Avatar v3 build: running report

Branch `avatar-v3` from `main` c8b3caa. Design note: `docs/research/avatar_v3_design.md`. Times are UTC.
Builder's report only: nothing here is adopted. Every handshape number below is read on DEVELOPMENT people only.

## Log

- 2027-01-01 10:04: branch created. I read the package README, the memory notes, the v2/hand-transfer history and the render pipeline.
- 10:12: owner zip uploaded to private R2 `avatar/owner-package/Avatar_Package_2026-12-31.zip`, with a sidecar
  `….sha256`. Read back from R2 in full: 1,068,542,156 bytes, SHA-256 `738671820544b4d8bbecde344d52f3f309228e0a63c22f681888625525f9f97b`,
  matching the expected value.
- 10:15: `scripts/avatar_v3_export.py` read the Civilian_F blend and FBX, the B156 F arms blend and the Civilian_F
  locks FBX in Blender 5.3.0. Arm chain positions are identical between body and B156 to 1e-5 m. Hand bones differ
  by 4.6–46 mm (the redesigned hand). Body: 15,812 vertices, 112 shapes. Arms: 19,816 vertices, 37 shapes.
- 10:20: preview render of the unmodified blend. Skin renders pink: the missing `T_SkinPores_D` is magenta and
  mixes in. Clothing textures are missing, which does not matter because they are replaced. The jacket has long
  sleeves, with the cuff about 3 cm past the wrist.
