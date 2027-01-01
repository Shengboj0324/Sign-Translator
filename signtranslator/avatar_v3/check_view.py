"""The v3 rig under MakeHuman's bone names, so the existing checks (direction errors, handedness, shake and articulation,
the collision measure and correction, the anatomical hand fitter) run on v3 unchanged.

The view is the same rig (same parents, rest frames, vertices, weights, faces) with ``bone_names`` replaced. It is used
only to READ the pose and to let ``collision.apply_correction`` move the arm chain; posing and skinning always use the
rig itself (same bone order, so local rotations carry over index for index).

Mapping (``.L`` is the signer's left, ``_l`` in the package):
- ``pelvis`` -> ``root``; ``spine_01…05`` -> ``spine05…01`` (MakeHuman counts from the top); ``neck_01/02`` ->
  ``neck01/02``; ``head``; ``eye_L/R`` -> ``eye.L/R``;
- ``clavicle_l`` -> ``clavicle.L``; ``upperarm_l`` -> ``upperarm01.L``; ``upperarm_twist_01_l`` -> ``upperarm02.L``;
  ``lowerarm_l`` -> ``lowerarm01.L``; ``lowerarm_twist_01_l`` -> ``lowerarm02.L`` (the wrist-side twist bone, which
  ``collision.correct`` swings with the forearm); ``hand_l`` -> ``wrist.L``;
- ``thumb_0k`` -> ``finger1-k``; ``index…pinky_0k`` -> ``finger2…5-k``; ``index…pinky_metacarpal`` -> ``metacarpal1…4``;
- every other bone of a hand's subtree -> ``finger_<name>.L`` (so the collision module counts it as hand);
- ``thigh/calf/foot`` -> ``upperleg01/lowerleg01/foot``;
- any other ``_l``/``_r`` bone -> its name without the suffix plus ``.L``/``.R`` (the prefix decides the collision
  part: ``upperarm…``/``lowerarm…`` arm, ``clavicle…`` chest); unsided bones keep their names.
"""
from __future__ import annotations

from dataclasses import replace

from .rig import V3Rig

FINGER_NUMBER = {"thumb": 1, "index": 2, "middle": 3, "ring": 4, "pinky": 5}
METACARPAL_NUMBER = {"index": 1, "middle": 2, "ring": 3, "pinky": 4}


def mh_name_map(rig: V3Rig) -> dict:
    names = rig.bone_names
    index = rig.index()
    out = {"pelvis": "root", "head": "head", "eye_L": "eye.L", "eye_R": "eye.R"}
    out.update({f"spine_0{k}": f"spine0{6 - k}" for k in range(1, 6)})
    out.update({"neck_01": "neck01", "neck_02": "neck02"})
    for s, S in (("l", "L"), ("r", "R")):
        out.update({f"clavicle_{s}": f"clavicle.{S}", f"upperarm_{s}": f"upperarm01.{S}",
                    f"upperarm_twist_01_{s}": f"upperarm02.{S}", f"lowerarm_{s}": f"lowerarm01.{S}",
                    f"lowerarm_twist_01_{s}": f"lowerarm02.{S}", f"hand_{s}": f"wrist.{S}",
                    f"thigh_{s}": f"upperleg01.{S}", f"calf_{s}": f"lowerleg01.{S}", f"foot_{s}": f"foot.{S}"})
        for finger, k in FINGER_NUMBER.items():
            for seg in (1, 2, 3):
                out[f"{finger}_0{seg}_{s}"] = f"finger{k}-{seg}.{S}"
        for finger, k in METACARPAL_NUMBER.items():
            out[f"{finger}_metacarpal_{s}"] = f"metacarpal{k}.{S}"
        hand = {index[f"hand_{s}"]}
        for i, p in enumerate(rig.parents):
            if p in hand:
                hand.add(i)
        for i in sorted(hand):
            out.setdefault(names[i], f"finger_{names[i][:-2]}.{S}")
    for n in names:
        if n not in out:
            out[n] = f"{n[:-2]}.{n[-1].upper()}" if n.endswith(("_l", "_r")) else n
    mapped = [out[n] for n in names]
    if len(set(mapped)) != len(mapped):
        raise ValueError("the MakeHuman-name map is not one to one")
    return out


def mh_view(rig: V3Rig) -> V3Rig:
    m = mh_name_map(rig)
    return replace(rig, bone_names=tuple(m[n] for n in rig.bone_names))


__all__ = ["mh_name_map", "mh_view"]
