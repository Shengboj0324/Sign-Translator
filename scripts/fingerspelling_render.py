"""Render the authored manual alphabet (``signtranslator/generation/fingerspelling.py``) for review, and archive it.

    fingerspelling_render.py stills --out-dir NEW_DIR [--resolution 1536] [--spec v3]
    fingerspelling_render.py words --out-dir NEW_DIR [--words BOB ZOE JAZZ ...] [--spec v3]
    fingerspelling_render.py upload --out-dir DIR [--prefix renders/fingerspelling-authored-v3] [--spec v3]   (R2_*)

``--spec`` picks the alphabet (``fingerspelling.use_spec``): ``v3`` (default, the module's own) or ``v2`` (the five
letters v3 changed put back and the double-Z unit off: reproduces ``renders/fingerspelling-authored-v2``'s spec SHA).

**stills**: one state holding the 26 letters' static poses (one frame each, J and Z at their start) is retargeted,
corrected and skinned exactly as ``render_avatar.py`` does (``retarget_state``, ``apply_correction``,
``pose_and_bundle``; the same EEVEE settings, camera and assets), and Blender renders every frame. The motion filter is
not run: it acts between frames, and these frames are 26 unrelated static poses (a long hold of each would converge to
the same picture). A hand close-up is cut from every frame around the drawn right hand (the rig's own hand vertices,
projected by the fixed orthographic camera), and the 26 close-ups are tiled into ``alphabet_sheet.png``. With v3 the
state also holds movement frames (:data:`MOVEMENT_STILLS`: J's middle and end, Z's corners and end, the double Z's
start and end), tiled into ``movement_sheet.png``: a still of J or Z at its start shows only I or a pointing hand.

**words**: each word is spelled by ``fingerspelling.spell`` and rendered by ``render_avatar.py`` itself, unchanged (its
filter, correction, verification and video), from the state saved beside it. A strip of hand close-ups at the middle
of every letter's hold is cut from the rendered frames.

**upload** writes the whole directory once under the prefix with ``INDEX.json`` (``render_avatar.archive_render``: every
file's bytes and SHA-256, re-read after each write), then reads every object back and checks it against the index.

No video goes into git; the out directory belongs in the scratchpad.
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
sys.path.insert(0, str(ROOT / "scripts"))

#: v3 stills of movement units along their paths (``fingerspelling.movement_key``): (unit, fraction of the path).
MOVEMENT_STILLS = (("J", 0.), ("J", .5), ("J", 1.), ("Z", 0.), ("Z", 1 / 3), ("Z", 2 / 3), ("Z", 1.), ("ZZ", 0.),
                   ("ZZ", 1 / 3), ("ZZ", 2 / 3), ("ZZ", 1.))
CROP_SOURCE_UNITS = 2.6          # close-up side, rig source units (decimetres): the hand plus a margin
CROP_PIXELS = 384
#: Movement stills share one wider box per unit (centred on the unit's start), so the path shows across the tiles.
MOVEMENT_CROP_SOURCE_UNITS = 3.4


def _rig_bits():
    from render_avatar import INTAKE
    from signtranslator.avatar_render.makehuman import load_makehuman_rig
    rig = load_makehuman_rig(INTAKE / "makehuman")
    names = rig.bone_names
    hand = [i for i, b in enumerate(names) if b.endswith(".R") and (b.startswith("finger") or b.startswith("metacarpal")
                                                                      or b == "wrist.R")]
    dominant = rig.weights.detach().cpu().numpy().argmax(1)
    import numpy as np
    return rig, np.flatnonzero(np.isin(dominant, hand))


def _crop(image, vertices, resolution: int, *, side: float = CROP_SOURCE_UNITS):
    """A square close-up of the right hand: centred on the drawn ``vertices`` (or any vertices whose median should be
    the centre), ``side`` rig units wide, resized."""
    import numpy as np
    from PIL import Image
    from render_avatar import frame, project
    centre, span = frame()
    pixels = project(vertices, centre, span, resolution)
    c = np.median(pixels, axis=0)
    half = side / span * resolution / 2
    box = tuple(int(round(v)) for v in (c[0] - half, c[1] - half, c[0] + half, c[1] + half))
    return Image.fromarray(image).crop(box).resize((CROP_PIXELS, CROP_PIXELS), Image.LANCZOS)


def _sheet(tiles, labels, columns: int, path: Path):
    from PIL import Image, ImageDraw
    rows = (len(tiles) + columns - 1) // columns
    w = h = CROP_PIXELS
    sheet = Image.new("RGB", (columns * w, rows * (h + 28)), (20, 22, 26))
    draw = ImageDraw.Draw(sheet)
    for k, (tile, label) in enumerate(zip(tiles, labels)):
        x, y = (k % columns) * w, (k // columns) * (h + 28)
        sheet.paste(tile, (x, y + 28))
        draw.text((x + 8, y + 6), label, fill=(235, 235, 235))
    sheet.save(path)


def stills(out_dir: Path, resolution: int, blender: Path) -> dict:
    import numpy as np
    from render_avatar import INTAKE, pose_and_bundle, read_png, run_blender, settings_sha256
    from signtranslator.avatar_render.collision import apply_correction, build_field
    from signtranslator.avatar_render.makehuman_eyes import load_makehuman_eyes
    from signtranslator.avatar_render.makehuman_face import load_makehuman_face_units
    from signtranslator.avatar_render.makehuman_mouth import load_makehuman_mouth
    from signtranslator.avatar_render.makehuman_wardrobe import body_corner_uvs, load_wardrobe
    from signtranslator.avatar_render.retarget import build_retarget_binding, retarget_state
    from signtranslator.generation import fingerspelling as fs
    out_dir.mkdir(parents=False, exist_ok=False)
    movement = MOVEMENT_STILLS if fs.DOUBLE_Z_UNIT else ()
    state = fs.alphabet_state(movement_frames=movement)
    state_sha = state.save(out_dir / "alphabet_state.npz")
    rig, hand_vertices = _rig_bits()
    face_units = load_makehuman_face_units(INTAKE / "makehuman-face", rig)
    wardrobe = load_wardrobe(INTAKE / "makehuman-system-assets", rig)
    attachments = {"eyes": load_makehuman_eyes(INTAKE / "makehuman-eyes", rig),
                   **load_makehuman_mouth(INTAKE / "makehuman-mouth", rig), **wardrobe.attachments}
    binding = build_retarget_binding(rig)
    retargeted = retarget_state(rig, binding, state, allow_inferred=True, face_units=face_units)
    retargeted, collision = apply_correction(rig, build_field(rig, drawn=wardrobe.attachments), retargeted)
    _, body, _, bundle_sha = pose_and_bundle(
        rig, retargeted, attachments, out_dir / "bundle.npz", deleted_vertices=wardrobe.body_deleted_vertices,
        skin_uvs=lambda keep: body_corner_uvs(INTAKE / "makehuman", rig, keep), skin_texture=wardrobe.skin_texture,
        extra=dict(source=dict(kind="authored alphabet", sha256=state_sha)))
    run_blender(blender, out_dir / "bundle.npz", out_dir / "frames", resolution, out_dir / "blender.log")
    crops_dir = out_dir / "crops"
    crops_dir.mkdir()
    tiles = []
    for k, letter in enumerate(fs.LETTERS_AZ):
        image = read_png(out_dir / "frames" / f"frame-{k:06d}.png")
        tile = _crop(image, body[k][hand_vertices][:, :2], resolution)
        tile.save(crops_dir / f"{letter}.png")
        tiles.append(tile)
    _sheet(tiles, list(fs.LETTERS_AZ), 7, out_dir / "alphabet_sheet.png")
    movement_labels = [f"{u} at {f:.2f} of its path" for u, f in movement]
    if movement:
        mtiles, starts = [], {}
        for j, label in enumerate(movement_labels):
            k = len(fs.LETTERS_AZ) + j
            starts.setdefault(movement[j][0], k)                  # the unit's first (start) frame fixes its box
            image = read_png(out_dir / "frames" / f"frame-{k:06d}.png")
            tile = _crop(image, body[starts[movement[j][0]]][hand_vertices][:, :2], resolution,
                         side=MOVEMENT_CROP_SOURCE_UNITS)
            tile.save(crops_dir / f"move-{movement[j][0]}-{j:02d}.png")
            mtiles.append(tile)
        _sheet(mtiles, movement_labels, 4, out_dir / "movement_sheet.png")
    record = dict(kind="fingerspelling stills", spec_version=fs.SPEC_VERSION, spec_sha256=fs.spec_sha256(),
                  review_status=fs.REVIEW_STATUS, state_sha256=state_sha, bundle_sha256=bundle_sha,
                  resolution=resolution, frames=dict({L: k for k, L in enumerate(fs.LETTERS_AZ)},
                                                     **{lab: len(fs.LETTERS_AZ) + j
                                                        for j, lab in enumerate(movement_labels)}),
                  render_settings_sha256=settings_sha256(resolution, blender=blender),
                  motion_filter="not run: unrelated static poses, one per frame",
                  collision_correction={k: v for k, v in collision.items() if not isinstance(v, (list, dict))},
                  letters={L: dict(handshape=fs.handshape(L), orientation=fs.unit_spec(L)["orientation"],
                                   describes=fs.unit_spec(L)["describes"], doubt=fs.unit_spec(L)["doubt"],
                                   self_intersection=fs.collision_report(fs.hand_points(fs.handshape(L))),
                                   thumb_view_clearance_mm=[round(1000 * float(c), 2)
                                                            for c in fs.thumb_view_clearance(L)])
                           for L in list(fs.LETTERS_AZ) + (["ZZ"] if fs.DOUBLE_Z_UNIT else [])})
    (out_dir / "record.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
    return dict(out_dir=str(out_dir), frames=len(fs.LETTERS_AZ), state_sha256=state_sha)


def words(out_dir: Path, word_list, resolution: int, blender: Path) -> dict:
    import numpy as np
    from render_avatar import read_png
    from signtranslator.generation import fingerspelling as fs
    out_dir.mkdir(parents=False, exist_ok=False)
    rig, hand_vertices = _rig_bits()
    summary = {}
    for word in word_list:
        folder = out_dir / word
        folder.mkdir()
        spelled = fs.spell(word)
        sha = spelled.state.save(folder / "state.npz")
        (folder / "record.json").write_text(json.dumps(dict(spelled.record, window=spelled.window, state_sha256=sha),
                                                       indent=1, default=float) + "\n")
        completed = subprocess.run([sys.executable, str(ROOT / "scripts" / "render_avatar.py"), "--state",
                                    str(folder / "state.npz"), "--sha256", sha, "--out-dir", str(folder / "render"),
                                    "--allow-inferred", "--resolution", str(resolution), "--blender", str(blender)],
                                   capture_output=True, text=True)
        (folder / "render_stdout.txt").write_text(completed.stdout + completed.stderr)
        if completed.returncode:
            raise SystemExit(f"render_avatar.py failed for {word}; see {folder / 'render_stdout.txt'}")
        with np.load(folder / "render" / "bundle.npz", allow_pickle=False) as bundle:
            body = bundle["body.vertices"]
        tiles, labels = [], []
        for hold in spelled.record["holds"]:
            k = int(round((hold["lo"] + hold["hi"]) / 2))
            image = read_png(folder / "render" / "frames" / f"frame-{k:06d}.png")
            tiles.append(_crop(image, body[k][hand_vertices][:, :2], resolution))
            labels.append(f"{hold['letter']} (frame {k})")
        _sheet(tiles, labels, len(tiles), folder / "letters_strip.png")
        mtiles, mlabels = [], []                     # J, Z, ZZ: frames along the movement, not only its middle
        for hold in spelled.record["holds"]:
            if not hold["movement"]:
                continue
            span = fs.MOVEMENT_SECONDS[hold["movement"]] * fs.FPS
            for k in np.unique(np.round(np.linspace(hold["lo"], hold["lo"] + span, 6)).astype(int)):
                image = read_png(folder / "render" / "frames" / f"frame-{k:06d}.png")
                mtiles.append(_crop(image, body[hold["lo"]][hand_vertices][:, :2], resolution,
                                    side=MOVEMENT_CROP_SOURCE_UNITS))  # one box per movement: the path shows
                mlabels.append(f"{hold['letter']} (frame {k})")
        if mtiles:
            _sheet(mtiles, mlabels, 6, folder / "movement_strip.png")
        verification = json.loads((folder / "render" / "verification.json").read_text())
        summary[word] = dict(state_sha256=sha, frames=spelled.record["frames"], core=spelled.record["core"],
                             acceptance=verification["acceptance"]["passed"],
                             deterministic=verification["deterministic_rerender"])
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def upload(out_dir: Path, prefix: str) -> dict:
    import os
    from render_avatar import archive_render, code_commit
    from train_text_to_motion import make_store
    from signtranslator.generation import fingerspelling as fs
    store = make_store("r2")
    fields = dict(kind="authored fingerspelling renders (stills and words)", spec_version=fs.SPEC_VERSION,
                  spec_sha256=fs.spec_sha256(), review_status=fs.REVIEW_STATUS, code=code_commit(),
                  renderer="scripts/fingerspelling_render.py (stills), scripts/render_avatar.py (words)")
    result = archive_render(store, prefix, out_dir, fields)
    index = json.loads(store.get(f"{prefix.rstrip('/')}/INDEX.json"))
    bad = [name for name, f in index["files"].items()
           if hashlib.sha256(store.get(f"{prefix.rstrip('/')}/{name}")).hexdigest() != f["sha256"]]
    if bad:
        raise SystemExit(f"re-read mismatch: {bad[:5]}")
    del os
    return dict(result, reread=len(index["files"]), mismatched=0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("stills", "words", "upload"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--words", nargs="+", default=["BOB", "ZOE", "JAZZ"])
    parser.add_argument("--prefix", help="R2 prefix (default renders/fingerspelling-authored-<spec>)")
    parser.add_argument("--spec", choices=("v2", "v3"), default="v3")
    parser.add_argument("--blender", type=Path, default=Path("/Applications/Blender.app/Contents/MacOS/Blender"))
    args = parser.parse_args(argv)
    from signtranslator.generation import fingerspelling as fs
    with fs.use_spec(args.spec):
        if args.command == "stills":
            out = stills(args.out_dir, args.resolution or 1536, args.blender)
        elif args.command == "words":
            out = words(args.out_dir, args.words, args.resolution or 768, args.blender)
        else:
            out = upload(args.out_dir, args.prefix or f"renders/fingerspelling-authored-{args.spec}")
    print(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
