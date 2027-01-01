"""Build avatar v3's derived assets from the owner's package (reproducible; nothing is written into the package or git).

    avatar_v3_build.py [--blender PATH] [--force] [--upload]

1. ``scripts/avatar_v3_export.py`` (inside Blender) reads the four package files named in
   ``signtranslator.avatar_v3.assets.SOURCES`` into ``~/.sign-translator-ops/avatar-v3/export/<key>.npz``
   (skipped when present, unless ``--force``); each archive records its source's SHA-256, checked on load.
2. ``signtranslator.avatar_v3.rig.build_rig`` grafts the hands; the rig's record (input hashes, part sizes, rounded
   content hashes) is written to ``reports/avatar_v3_build.json``.
3. ``scripts/avatar_v3_scene.py`` (inside Blender) builds the render scene ``~/.sign-translator-ops/avatar-v3/scene/
   avatar_v3_scene.blend``. Its remaining vertices are then checked against the rig's rest vertices, part by part,
   in order (max difference recorded; refused above 1e-5 m).
4. ``--upload`` stores the export archives, the scene and its rest check in private R2 ``avatar/v3/build-<hash>/``
   with an INDEX.json (bytes, SHA-256), re-read after writing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
WORK = Path.home() / ".sign-translator-ops" / "avatar-v3"
SCENE = WORK / "scene" / "avatar_v3_scene.blend"
SCENE_REST = WORK / "scene" / "avatar_v3_scene_rest.npz"
RECORD = ROOT / "reports" / "avatar_v3_build.json"
#: The look (linear RGB). Cloth: RC0's plain dark top colour (render_avatar.TOP, sRGB 0.13/0.16/0.23), matte.
CLOTH_SRGB = (0.13, 0.16, 0.23)
CLOTH_ROUGHNESS = 0.92
HAIR_LINEAR = (0.306, 0.282, 0.257)          # the cast's hairLinear (package M3/cast.json, Civilian_F)
HAIR_VALUE_GAIN = 0.8
HAIR_ALPHA_THRESHOLD = 0.35
HAND_NORMAL_STRENGTH = 0.6
BROW_GREY_FRACTION = 0.5
FACE_TEXTURE = "01_faces/skin_textures/B93_v11_skin_and_hair_masks/T_B32_Civilian_FLight_D.png"
HAND_TEXTURE = "02_hands/B148_hand_redesign/artfiles/m3/maps/T_B148_Field_D.png"


def srgb_to_linear(values):
    import numpy as np
    v = np.asarray(values, dtype=np.float64)
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def hand_tint(package: Path) -> list:
    """Per-channel factor bringing the hand pigment's mean (linear) to the face texture's mean (linear)."""
    import numpy as np
    from PIL import Image
    means = []
    for rel in (FACE_TEXTURE, HAND_TEXTURE):
        with Image.open(package / rel) as im:
            means.append(srgb_to_linear(np.asarray(im.convert("RGB"), dtype=np.float64) / 255.).reshape(-1, 3).mean(0))
    return (means[0] / means[1]).tolist()


def run_blender(blender: Path, script: str, args: list) -> None:
    done = subprocess.run([str(blender), "--background", "--factory-startup", "--python-exit-code", "1", "--python",
                           str(ROOT / "scripts" / script), "--", *map(str, args)], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"{script} failed:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None) -> int:
    import numpy as np
    from signtranslator.avatar_v3.assets import C, EXPORT_DIR, METRES_TO_UNITS, PACKAGE_DIR, SOURCES
    from signtranslator.avatar_v3.rig import build_rig
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--blender", type=Path, default=DEFAULT_BLENDER)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument("--upload-only", action="store_true",
                        help="store the existing build (record, exports, scene) in R2 without rebuilding; refuses if "
                             "the scene or an export differs from the record")
    args = parser.parse_args(argv)
    if args.upload_only:
        record = json.loads(RECORD.read_text())
        if file_sha(SCENE) != record["scene"]["blend_sha256"]:
            raise SystemExit("the scene on disk is not the recorded build")
        for k, sha in record["exports"].items():
            if file_sha(EXPORT_DIR / f"{k}.npz") != sha:
                raise SystemExit(f"export {k} is not the recorded build")
        record["r2"] = upload(record)
        RECORD.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
        print(json.dumps(record["r2"]))
        return 0
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    for key, (rel, digest, _, kind) in SOURCES.items():
        src = PACKAGE_DIR / rel
        if file_sha(src) != digest:
            raise SystemExit(f"{rel}: package file is not the pinned one")
        out = EXPORT_DIR / f"{key}.npz"
        if out.exists() and not args.force:
            continue
        out.unlink(missing_ok=True)
        run_blender(args.blender, "avatar_v3_export.py", [src, out] + (["--fbx"] if kind == "fbx" else []))
    rig = build_rig()
    SCENE.parent.mkdir(parents=True, exist_ok=True)
    spec = dict(package=str(PACKAGE_DIR), body=SOURCES["body"][0], body_object=SOURCES["body"][2],
                arms=SOURCES["arms"][0], arms_object=SOURCES["arms"][2], hair=SOURCES["hair"][0],
                body_faces=rig.source_faces["body"].tolist(), hands_faces=rig.source_faces["hands"].tolist(),
                cloth_linear=srgb_to_linear(CLOTH_SRGB).tolist(), cloth_roughness=CLOTH_ROUGHNESS,
                hand_tint_linear=hand_tint(PACKAGE_DIR), hand_normal_strength=HAND_NORMAL_STRENGTH,
                hair_linear=list(HAIR_LINEAR), hair_value_gain=HAIR_VALUE_GAIN,
                hair_alpha_threshold=HAIR_ALPHA_THRESHOLD, brow_grey_fraction=BROW_GREY_FRACTION, out_blend=str(SCENE), out_rest=str(SCENE_REST))
    spec_path = SCENE.parent / "scene_spec.json"
    spec_path.write_text(json.dumps(spec, indent=1))
    for p in (SCENE, SCENE_REST):
        p.unlink(missing_ok=True)
    run_blender(args.blender, "avatar_v3_scene.py", [spec_path])
    shift = np.asarray(rig.record["origin_shift_units"])
    checks = {}
    with np.load(SCENE_REST) as scene_rest:
        for part in ("body", "hands", "hair"):
            a, b = rig.parts[part]
            expected = rig.rest_vertices.numpy()[a:b]
            got = scene_rest[part] @ C.T * METRES_TO_UNITS + shift
            if got.shape != expected.shape:
                raise SystemExit(f"scene {part}: {got.shape[0]} vertices, rig {expected.shape[0]}")
            checks[part] = float(np.abs(got - expected).max() / METRES_TO_UNITS)
            if checks[part] > 1e-5:
                raise SystemExit(f"scene {part}: vertices differ from the rig by {checks[part]} m")
        missing = sorted(str(x) for x in scene_rest["missing"])
    record = dict(rig.record, scene=dict(blend=str(SCENE).replace(str(Path.home()), "~"), spec_sha256=file_sha(spec_path),
                                         rest_max_difference_m=checks, images_missing=missing,
                                         cloth_srgb=CLOTH_SRGB, hair_linear=HAIR_LINEAR,
                                         hand_tint_linear=spec["hand_tint_linear"]),
                  exports={k: file_sha(EXPORT_DIR / f"{k}.npz") for k in SOURCES})
    record["scene"]["blend_sha256"] = file_sha(SCENE)
    if args.upload:
        record["r2"] = upload(record)
    RECORD.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps(dict(parts=record["parts"], scene=record["scene"]["rest_max_difference_m"],
                          missing=missing, r2=record.get("r2")), indent=1))
    return 0


def upload(record: dict) -> dict:
    """Export archives, scene and spec to private R2 ``avatar/v3/build-<12 hex>/`` with INDEX.json, re-read."""
    import boto3
    import os
    from signtranslator.avatar_v3.assets import EXPORT_DIR, SOURCES
    files = {f"export/{k}.npz": EXPORT_DIR / f"{k}.npz" for k in SOURCES}
    files.update({"scene/avatar_v3_scene.blend": SCENE, "scene/avatar_v3_scene_rest.npz": SCENE_REST,
                  "scene/scene_spec.json": SCENE.parent / "scene_spec.json"})
    tag = hashlib.sha256(json.dumps({k: file_sha(p) for k, p in files.items()}, sort_keys=True).encode()).hexdigest()[:12]
    prefix = f"avatar/v3/build-{tag}"
    client = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"])
    bucket = os.environ["R2_BUCKET"]
    index = {}
    for name, path in files.items():
        data = Path(path).read_bytes()
        client.put_object(Bucket=bucket, Key=f"{prefix}/{name}", Body=data)
        back = client.get_object(Bucket=bucket, Key=f"{prefix}/{name}")["Body"].read()
        if hashlib.sha256(back).hexdigest() != hashlib.sha256(data).hexdigest():
            raise SystemExit(f"R2 holds other bytes for {name}")
        index[name] = dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    body = json.dumps(dict(files=index, rig=record.get("rest_rounded_sha256"), note="avatar v3 derived binaries; "
                           "derived from the owner's package (private; not for redistribution)"), indent=1).encode()
    client.put_object(Bucket=bucket, Key=f"{prefix}/INDEX.json", Body=body)
    return dict(prefix=prefix, files=len(index), bytes=sum(v["bytes"] for v in index.values()))


if __name__ == "__main__":
    raise SystemExit(main())
