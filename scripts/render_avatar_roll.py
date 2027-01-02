"""RC0's avatar render with the forearm roll fix (opt-in; :mod:`signtranslator.avatar_roll.forearm_roll`).

    render_avatar_roll.py  <every render_avatar.py argument>

Runs ``scripts/render_avatar.py``'s ``main`` unchanged, with two additions, so RC0's avatar code closure (digest ``5ea19db3``) and
every RC0 render stay exactly as they are:

- the collision correction (``collision.apply_correction``) runs as in RC0, on RC0's retarget, and its output then gets
  :func:`fix_forearm_roll` with the uncorrected retarget as ``source``: every joint stays where RC0 draws it (the correction never
  sees the fix), and only ``lowerarm02``'s roll about its own axis (and the wrist's local rotation, whose world rotation is kept)
  changes. The collision record gains ``forearm_roll`` (the fix's record) and the penetration, cover and cover-by-other-limb
  measures on the drawn, fixed pose (:func:`with_roll`);
- the render options (``render_options_for``) gain ``forearm_roll`` (version, range, share), so ``render_settings_sha256`` and
  ``verification.json`` name the fix.

Nothing else differs: the checks, Blender's scene and the encoder are RC0's. The record's ``direction_errors`` read the drawn
pose, whose bone directions the fix does not change.
"""
from __future__ import annotations

import contextlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def with_roll(correction):
    """``collision.apply_correction`` followed by :func:`fix_forearm_roll` on its output, with the uncorrected retarget as
    ``source``. The correction's own record (``after``, ``hidden_after``, ``cover_by_other_limb_after``, ...) describes the
    corrected pose before the fix, as RC0's; the record gains ``forearm_roll`` (the fix's record) and the same three measures on
    the drawn, fixed pose (``after_forearm_roll``, ``hidden_after_forearm_roll``, ``cover_by_other_limb_after_forearm_roll``):
    hand vertices near the wrist carry lowerarm02 weight, so those can differ slightly."""
    from signtranslator.avatar_render import collision
    from signtranslator.avatar_roll.forearm_roll import fix_forearm_roll

    def apply_correction(rig, field, retargeted, settings=None):
        corrected, record = correction(rig, field, retargeted, settings)
        fixed, roll = fix_forearm_roll(rig, corrected, source=retargeted)
        local = fixed.local_rotations
        return fixed, dict(record, forearm_roll=roll, after_forearm_roll=collision.penetration(rig, field, local),
                           hidden_after_forearm_roll=collision.hidden_from_front(rig, field, local),
                           cover_by_other_limb_after_forearm_roll=collision.covered_by_other_limb(rig, field, local))
    apply_correction.forearm_roll = True
    return apply_correction


@contextlib.contextmanager
def roll_correction():
    """Within the block, ``collision.apply_correction`` is :func:`with_roll`'s (for harnesses that render RC0's path and this arm
    in one process, e.g. ``avatar_v3_render_transfer.py``'s ``today_roll``); restored on exit."""
    _paths()
    from signtranslator.avatar_render import collision
    original = collision.apply_correction
    collision.apply_correction = with_roll(original)
    try:
        yield
    finally:
        collision.apply_correction = original


def options_with_roll(options: dict) -> dict:
    """``options`` (``render_avatar.render_options_for``'s) plus ``forearm_roll`` (version, range, share): the options this
    wrapper's renders hash, so ``rc_translate`` can compute candidate v7's settings hash without installing the wrapper."""
    _paths()
    from signtranslator.avatar_roll.forearm_roll import ROLL_RANGE_DEG, SHARE, VERSION
    return dict(options, forearm_roll=dict(version=VERSION, range_deg=list(ROLL_RANGE_DEG), share=SHARE))


def _paths() -> None:
    sys.path[:0] = [p for p in (str(ROOT), str(ROOT / "scripts")) if p not in sys.path]


def install() -> None:
    """Route ``render_avatar``'s correction and options through the fix for the rest of the process. Idempotent."""
    _paths()
    import render_avatar as ra
    from signtranslator.avatar_render import collision
    if getattr(collision.apply_correction, "forearm_roll", False):
        return
    options_for = ra.render_options_for

    def render_options_for(**kwargs):
        return options_with_roll(options_for(**kwargs))

    collision.apply_correction = with_roll(collision.apply_correction)
    ra.render_options_for = render_options_for


def main(argv=None) -> int:
    if "--inside-blender" in sys.argv:
        raise SystemExit("Blender runs render_avatar.py's frozen copy, never this wrapper")
    install()
    import render_avatar as ra
    return ra.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
