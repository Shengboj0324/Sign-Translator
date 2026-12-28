"""Blender-side entry for renders through the phone-selfie grading camera (instrument L1 v3-R, the hand-transfer work).

    blender --background --factory-startup --python scripts/render_avatar_selfie.py -- --inside-blender BUNDLE FRAMES RES 0|1

It runs ``render_avatar.render_inside_blender`` UNCHANGED except for one inserted block: when the bundle carries
``camera.selfie`` (``fingerspelling_render.add_selfie_camera``), the camera becomes the pinned perspective selfie camera
and the frame its 720 x 1280 portrait. The block is inserted into the function's source at run time after the line
that places the orthographic camera; the anchor must occur exactly once. ``render_avatar.py`` itself stays
byte-identical to the renderer RC0 pins (its avatar code closure and digest are untouched).
"""
from __future__ import annotations

import inspect
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

ANCHOR = "    camera.location = (float(x), -40., float(y))"
SELFIE_BLOCK = '''
    if "camera.selfie" in archive.files:
        # the phone-selfie perspective camera (scripts/fingerspelling_render.py SELFIE preset)
        selfie = json.loads(str(archive["camera.selfie"]))
        camera_data.type = "PERSP"
        camera_data.sensor_fit = "HORIZONTAL"
        camera_data.sensor_width = 36.
        camera_data.lens = float(selfie["lens_mm"])
        cx, cy, cz = selfie["location_source"]
        camera.location = (float(cx), -float(cz), float(cy))        # source (x, y, z) -> Blender (x, -z, y)
        scene.render.resolution_x, scene.render.resolution_y = int(selfie["width"]), int(selfie["height"])
'''


def selfie_render_function():
    """``render_avatar.render_inside_blender`` with the selfie block inserted after the camera placement."""
    import render_avatar as ra
    source = inspect.getsource(ra.render_inside_blender)
    lines = source.splitlines(keepends=True)
    hits = [i for i, line in enumerate(lines) if line.split("#")[0].rstrip() == ANCHOR]
    if len(hits) != 1:
        raise SystemExit(f"the selfie anchor occurs {len(hits)} times in render_inside_blender (expected 1)")
    patched = "".join(lines[: hits[0] + 1]) + SELFIE_BLOCK + "".join(lines[hits[0] + 1:])
    namespace = dict(vars(ra))
    exec(compile(patched, ra.__file__ + ":selfie", "exec"), namespace)
    return namespace["render_inside_blender"]


if __name__ == "__main__" and "--inside-blender" in sys.argv:
    args = sys.argv[sys.argv.index("--inside-blender") + 1:]
    selfie_render_function()(Path(args[0]), Path(args[1]), int(args[2]), args[3] == "1")
