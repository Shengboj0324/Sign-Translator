"""Avatar v3 rig: Civilian_F's body with the B156 hands and forearms grafted on, as one skinned mesh in the project frame.

**Skeleton.** Civilian_F's 162 bones, minus the game-only bones (:data:`GAME_BONES`, no skin weight on any mesh,
checked), plus the 34 hand and wrist helpers of the B156 rig. Every bone the B156 rig has takes B156's rest frame:
the arm chain is identical to 1e-5 m in both files (checked, :data:`ARM_CHAIN_TOLERANCE`), and B156 re-seats the
forearm twist pivots and every metacarpal and finger. ``eye_L``/``eye_R`` exist only on the body. One root, ``pelvis``.
Bone order is topological.

**Mesh** (parts, in this order; one vertex array):
- ``body``: Civilian_F without its own hand and forearm skin past :data:`BODY_CUT` of the way from elbow to wrist
  (Skin_Face vertices of that arm, i.e. whose weight on that side's arm bones is at least half). The jacket sleeve and
  its cuff stay; the cut is inside the sleeve, whose cuff ends past the wrist.
- ``hands``: the B156 arms' Skin faces whose vertices all lie past :data:`ARM_CUT`; the overlap (0.75 to 0.80) stays
  inside the sleeve, so no gap can show.
- ``hair``: the Civilian_F grey bob locks, rigid on ``head``.
Faces whose vertices were all kept are kept; vertices no kept face uses are dropped. ``source_index[part]`` maps each
kept vertex to its index in the exported object, which is how the Blender scene (``scripts/avatar_v3_scene.py``)
deletes the same vertices and then checks its remaining coordinates against these.

**Weights.** Each part's own vertex-group weights, mapped by bone name, normalised per vertex (the exports are already
a partition of unity to 1e-6). **Shapes.** Every shape key of the body and the arms, restricted to kept vertices and
stored sparsely; the hair's build keys are not used (the import notes leave them at zero on the selected bodies).

:meth:`V3Rig.pose` has ``MakeHumanRig.pose``'s arithmetic (local rotation after the parent-relative rest transform,
full-influence linear blend skinning) plus shape deltas added before skinning; :func:`pose_frames` is its batched numpy
form used for rendering. Both are checked against Blender's own armature deformation (tests/test_avatar_v3.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json

import numpy as np
import torch

from .assets import Export, load_export, EXPORT_DIR

VERSION = "avatar-v3-rig-1"
GAME_BONES = ("center_of_mass", "ik_foot_root", "ik_foot_l", "ik_foot_r", "ik_hand_root", "ik_hand_gun", "ik_hand_l",
              "ik_hand_r", "interaction", "weapon_l", "weapon_r")
ARM_CHAIN = tuple(f"{b}_{s}" for s in "lr" for b in ("clavicle", "upperarm", "lowerarm", "hand"))
ARM_CHAIN_TOLERANCE = 1e-4               # decimetres (0.01 mm)
BODY_CUT, ARM_CUT = 0.80, 0.75           # fraction of the way from elbow to wrist
PARTS = ("body", "hands", "hair")
#: body material slots whose faces count as the drawn body surface (collision's "body" group); the rest are helpers
BODY_SURFACE_MATERIALS = ("Skin_Face", "Cloth_Top", "Cloth_Bottom", "Boots")
SIDES = (("l", 1.), ("r", -1.))


FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def chain_children(names) -> dict:
    """bone -> the joint its rest ``y`` is turned to point at (the MakeHuman convention: y runs head -> next joint)."""
    out = {"pelvis": "spine_01", "spine_01": "spine_02", "spine_02": "spine_03", "spine_03": "spine_04",
           "spine_04": "spine_05", "spine_05": "neck_01", "neck_01": "neck_02", "neck_02": "head"}
    for s in "lr":
        out.update({f"clavicle_{s}": f"upperarm_{s}", f"upperarm_{s}": f"lowerarm_{s}",
                    f"upperarm_twist_01_{s}": f"lowerarm_{s}", f"upperarm_twist_02_{s}": f"lowerarm_{s}",
                    f"lowerarm_{s}": f"hand_{s}", f"lowerarm_twist_01_{s}": f"hand_{s}",
                    f"lowerarm_twist_02_{s}": f"hand_{s}", f"hand_{s}": f"middle_01_{s}",
                    f"thumb_01_{s}": f"thumb_02_{s}", f"thumb_02_{s}": f"thumb_03_{s}",
                    f"thigh_{s}": f"calf_{s}", f"calf_{s}": f"foot_{s}", f"foot_{s}": f"ball_{s}"})
        for f in FINGERS[1:]:
            out.update({f"{f}_metacarpal_{s}": f"{f}_01_{s}", f"{f}_01_{s}": f"{f}_02_{s}", f"{f}_02_{s}": f"{f}_03_{s}"})
    return {k: v for k, v in out.items() if k in names and v in names}


def reorient(names, rest: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rest frames whose ``y`` points at the chain child (:func:`chain_children`), ``x`` the old ``x`` made orthogonal
    (the old ``z`` where the old ``x`` is nearly along the new ``y``). Other bones keep their frame. Returns the new rest
    (B, 4, 4) and ``Q`` (B, 3, 3) with ``new = old @ Q``: a local rotation ``L`` in the old frames is ``Qᵀ L Q`` in the new.

    The package's FBX-derived arm bones carry Unreal's orientation (x along the limb); the B156 fingers already run along
    y. Posing by world deltas (``G = Δ Rest``) does not depend on the choice; the checks that read a bone's ``y`` do."""
    index = {n: i for i, n in enumerate(names)}
    out = rest.copy()
    q = np.tile(np.eye(3), (len(names), 1, 1))
    for bone, child in chain_children(names).items():
        i = index[bone]
        old = rest[i, :3, :3]
        y = rest[index[child], :3, 3] - rest[i, :3, 3]
        y /= np.linalg.norm(y)
        x = old[:, 0] - (old[:, 0] @ y) * y
        if np.linalg.norm(x) < .3:
            x = old[:, 2] - (old[:, 2] @ y) * y
        x /= np.linalg.norm(x)
        new = np.stack((x, y, np.cross(x, y)), axis=1)
        out[i, :3, :3] = new
        q[i] = old.T @ new
    return out, q


def _arm_bones(names, parents, side: str) -> set[int]:
    """Indices of the upper arm's subtree (upper arm, forearm, hand and their helpers) of one side."""
    start = names.index(f"upperarm_{side}")
    out = {start}
    for i, p in enumerate(parents):
        if p in out:
            out.add(i)
    return out


def _forearm_fraction(points: np.ndarray, rest: np.ndarray, names, side: str) -> np.ndarray:
    """(V,) where each point projects on the elbow -> wrist line: 0 at the elbow, 1 at the wrist."""
    elbow = rest[names.index(f"lowerarm_{side}"), :3, 3]
    wrist = rest[names.index(f"hand_{side}"), :3, 3]
    axis = wrist - elbow
    return (points - elbow) @ axis / float(axis @ axis)


@dataclass(frozen=True)
class V3Rig:
    """One bound rest mesh in the project frame (decimetres); tensors float64 on CPU, as MakeHumanRig."""
    bone_names: tuple
    parents: tuple
    rest_vertices: torch.Tensor          # (V, 3)
    rest_globals: torch.Tensor           # (B, 4, 4)
    weights: torch.Tensor                # (V, B) partition of unity
    faces: tuple
    face_groups: tuple                   # per face: ("body",) for the drawn surface, else (part/material,)
    face_material: tuple                 # per face: "<part>:<material>"
    parts: dict                          # part -> (start, stop) vertex range
    part_faces: dict                     # part -> (start, stop) face range
    source_index: dict                   # part -> (n,) vertex index in the exported object
    source_faces: dict                   # part -> (m,) polygon index in the exported object, in face order
    shapes: dict                         # name -> ((K,) vertex indices, (K, 3) deltas)
    frame_change: np.ndarray | None = None   # (B, 3, 3) Q: rest = package rest @ Q (see reorient)
    record: dict = field(default_factory=dict)
    asset_commit: str = VERSION
    coordinate_units: str = "decimetres"

    # -- checks
    def validate(self) -> None:
        count = len(self.bone_names)
        if len(set(self.bone_names)) != count or len(self.parents) != count or self.parents[0] != -1:
            raise ValueError("bone names must be unique and the first bone the only root")
        if any(not 0 <= p < i for i, p in enumerate(self.parents[1:], 1)):
            raise ValueError("parents must precede children")
        v = self.rest_vertices.shape[0]
        if tuple(self.weights.shape) != (v, count) or tuple(self.rest_globals.shape) != (count, 4, 4):
            raise ValueError("tensor shapes do not match")
        if (self.weights < 0).any() or not torch.allclose(self.weights.sum(1), self.weights.new_ones(v), atol=1e-9, rtol=0):
            raise ValueError("weights must be a nonnegative partition of unity")
        rot = self.rest_globals[:, :3, :3]
        if not torch.allclose(rot.transpose(1, 2) @ rot, torch.eye(3, dtype=rot.dtype).expand_as(rot), atol=1e-6):
            raise ValueError("rest frames must be orthonormal")
        if not torch.allclose(torch.linalg.det(rot), rot.new_ones(count), atol=1e-6):
            raise ValueError("rest frames must be proper rotations")
        if len(self.faces) != len(self.face_groups) or any(min(f) < 0 or max(f) >= v for f in self.faces):
            raise ValueError("faces must reference the mesh")

    def index(self) -> dict:
        return {n: i for i, n in enumerate(self.bone_names)}

    def shape_matrix(self, names) -> tuple[np.ndarray, np.ndarray]:
        """Dense (S, V, 3) deltas of the named shapes (absent names raise)."""
        v = self.rest_vertices.shape[0]
        out = np.zeros((len(names), v, 3))
        for k, name in enumerate(names):
            idx, delta = self.shapes[name]
            out[k, idx] = delta
        return out

    # -- posing (MakeHumanRig.pose compatible)
    def pose(self, local_rotations: torch.Tensor, *, shape_weights: dict | None = None):
        from ..avatar_render.makehuman import PosedMesh
        from ..avatar_render.rigged import apply_lbs
        rest = self.rest_globals
        inverse_rest = torch.linalg.inv(rest)
        globals_ = []
        for i, parent in enumerate(self.parents):
            local = torch.eye(4, dtype=rest.dtype)
            local[:3, :3] = local_rotations[i]
            relative = rest[i] if parent == -1 else inverse_rest[parent] @ rest[i]
            globals_.append(relative @ local if parent == -1 else globals_[parent] @ relative @ local)
        posed = torch.stack(globals_)
        skin = posed @ inverse_rest
        base = self.rest_vertices.clone()
        for name, weight in (shape_weights or {}).items():
            if weight:
                idx, delta = self.shapes[name]
                base[torch.as_tensor(idx)] += float(weight) * torch.as_tensor(delta, dtype=base.dtype)
        return PosedMesh(apply_lbs(base, self.weights, skin), posed, skin)


def forward_kinematics(rig: V3Rig, local_rotations: np.ndarray) -> np.ndarray:
    """(T, B, 4, 4) globals from (T, B, 3, 3) locals (``motion_quality.forward_kinematics``'s arithmetic)."""
    from ..avatar_render.motion_quality import forward_kinematics as fk
    return fk(rig, local_rotations)


class Skinner:
    """Batched linear blend skinning with sparse weights (at most a few influences per vertex) and shape deltas."""

    def __init__(self, rig: V3Rig, shape_names=()):
        w = rig.weights.numpy()
        self.k = int((w > 0).sum(1).max())
        order = np.argsort(-w, axis=1)[:, :self.k]
        self.bones = order
        self.w = np.take_along_axis(w, order, axis=1)
        self.rest = rig.rest_vertices.numpy()
        self.inverse_rest = np.linalg.inv(rig.rest_globals.numpy())
        self.shape_names = tuple(shape_names)
        self.shapes = rig.shape_matrix(self.shape_names) if self.shape_names else np.zeros((0, len(self.rest), 3))

    def __call__(self, globals_: np.ndarray, shape_weights: np.ndarray | None = None) -> np.ndarray:
        """(T, V, 3) vertices from (T, B, 4, 4) globals and (T, S) shape weights (in ``shape_names`` order)."""
        skin = globals_ @ self.inverse_rest                              # (T, B, 4, 4)
        out = np.empty((len(globals_), len(self.rest), 3))
        for t in range(len(globals_)):
            base = self.rest if shape_weights is None or not len(self.shape_names) else \
                self.rest + np.einsum("s,svk->vk", shape_weights[t], self.shapes)
            m = np.einsum("vk,vkab->vab", self.w, skin[t][self.bones])   # (V, 4, 4)
            out[t] = np.einsum("vab,vb->va", m[:, :3, :3], base) + m[:, :3, 3]
        return out


def _normalised(weights: np.ndarray) -> np.ndarray:
    total = weights.sum(1, keepdims=True)
    if (total <= 0).any():
        raise ValueError("a vertex has no skin weight")
    return weights / total


#: finger pivots: "package" = B156's as exported; "skin" (the default since dev round 2) = PIP, DIP, thumb MCP and IP
#: re-seated where B156's own skin weights bend (see skin_pivots; B156's pivots sit 1-2 cm past the skin's bends);
#: "skin_mcp" = "skin" plus the four finger knuckles (MCP) by the same rule (development candidate)
PIVOTS = ("package", "skin", "skin_mcp")
FINGERS4 = ("index", "middle", "ring", "pinky")


def _chain(finger: str, s: str) -> list:
    """The polyline's joints, proximal first: metacarpal head, then the three joints (the thumb has no metacarpal)."""
    joints = [f"{finger}_0{q}_{s}" for q in (1, 2, 3)]
    return ([f"{finger}_metacarpal_{s}"] if finger != "thumb" else []) + joints


def reseated(mode: str) -> list:
    """The joints a pivot mode re-seats, as (finger, bone stem)."""
    out = [(f, f"{f}_0{k}") for f in FINGERS4 for k in (2, 3)] + [("thumb", "thumb_02"), ("thumb", "thumb_03")]
    if mode == "skin_mcp":
        out += [(f, f"{f}_01") for f in FINGERS4]
    return out if mode != "package" else []


def skin_pivots(names, parents, rest: np.ndarray, vertices: np.ndarray, weights: np.ndarray, hand_range,
                mode: str = "skin") -> dict:
    """Arc positions (along the finger's polyline from its first point, source units) where each re-seated joint bends
    on the skin.

    The polyline runs through the package's joint heads (the metacarpal head first, for the four fingers), extended
    along the last bone past the tip. Every hand vertex within 0.25 units of it, with more than half of its weight on
    the finger's chain, gets its rotation share for joint j: the summed skin weight of the bones that rotate with j's
    child side (j's bone and its descendants; a half-joint helper at j counts 1/2, as ``retarget.finish_pose`` gives it
    half the joint's rotation) over its weight on the chain. Binned in 0.01-unit arcs, the share rises from 0 to 1
    across the joint; the pivot goes where it crosses 1/2 (linear interpolation) between the previous joint and the
    tip, the crossing nearest the package pivot if there are several: the centre of the bend the artist's weights
    define. Returns {(side, bone stem): (arc, package arc)}."""
    index = {n: i for i, n in enumerate(names)}
    a, b = hand_range
    V, W = vertices[a:b], weights[a:b]
    children = {i: [j for j, p in enumerate(parents) if p == i] for i in range(len(names))}

    def subtree(i):
        out, stack = set(), [i]
        while stack:
            k = stack.pop()
            out.add(k)
            stack += children[k]
        return out
    out = {}
    for s in "lr":
        for finger, bone in reseated(mode):
            chain = _chain(finger, s)
            heads = rest[[index[n] for n in chain], :3, 3]
            fingerset = subtree(index[chain[0]])
            pts = np.vstack([heads, heads[-1] + 3. * (heads[-1] - heads[-2]) / np.linalg.norm(heads[-1] - heads[-2])])
            seg = np.diff(pts, axis=0)
            length = np.linalg.norm(seg, axis=1)
            cum = np.concatenate([[0.], np.cumsum(length)])
            rel = V[:, None, :] - pts[None, :-1]
            t = np.clip((rel * seg[None]).sum(-1) / length ** 2, 0., 1.)
            foot = pts[None, :-1] + t[..., None] * seg[None]
            d = np.linalg.norm(V[:, None, :] - foot, axis=-1)
            nearest = d.argmin(1)
            arc = cum[nearest] + t[np.arange(len(V)), nearest] * length[nearest]
            chainw = W[:, sorted(fingerset)].sum(1)
            moved = index[f"{bone}_{s}"]
            share = W[:, sorted(subtree(moved))].sum(1)
            half = f"{bone}_half_{s}"
            if half in index:
                share = share + .5 * W[:, index[half]]
            sel = (d.min(1) < .25) & (chainw > .5)
            u, r = arc[sel], share[sel] / chainw[sel]
            bins = np.arange(0., cum[len(heads) - 1] + 1e-9, .01)
            which = np.digitize(u, bins)
            prof = np.array([r[which == q].mean() if (which == q).any() else np.nan for q in range(1, len(bins))])
            centres = bins[:-1] + .005
            ok = np.isfinite(prof)
            centres, prof = centres[ok], prof[ok]
            j = chain.index(f"{bone}_{s}")
            package, lo = cum[j], cum[j - 1]
            cand = np.flatnonzero((centres[:-1] >= lo) & (prof[:-1] < .5) & (prof[1:] >= .5))
            if not len(cand):
                raise ValueError(f"{bone}_{s}: no half-share crossing on the skin")
            q = cand[np.argmin(np.abs(centres[cand] - package))]
            x = centres[q] + (.5 - prof[q]) / (prof[q + 1] - prof[q]) * (centres[q + 1] - centres[q])
            out[(s, bone)] = (float(x), float(package))
    return out


def build_rig(export_dir=EXPORT_DIR, *, body_cut: float = BODY_CUT, arm_cut: float = ARM_CUT,
              finger_pivots: str = "skin", proportions: str = "package", thumb_shapes: bool = False) -> V3Rig:
    """Graft the B156 hands onto Civilian_F (see the module doc). Deterministic; records every input hash.
    ``proportions``: "package" (the default: B156's lengths), or opt-in "mp13" / "dev40" (every digit's segments
    re-bound, ``avatar_v3.thumb.rebind_proportions``)."""
    from .thumb import PROPORTIONS
    if proportions not in PROPORTIONS:
        raise ValueError(f"proportions must be one of {PROPORTIONS}")
    body, arms, hair = (load_export(k, export_dir) for k in ("body", "arms", "hair"))
    bs, asx = body.skeleton, arms.skeleton
    for name in ARM_CHAIN:
        i, j = bs.names.index(name), asx.names.index(name)
        if np.abs(bs.rest[i, :3, 3] - asx.rest[j, :3, 3]).max() > ARM_CHAIN_TOLERANCE:
            raise ValueError(f"{name}: the arm chains differ between body and arms; the graft needs re-binding")
    if set(bs.names) - set(asx.names) != {"eye_L", "eye_R"}:
        raise ValueError("the body's skeleton is not the arms' minus the eye joints")
    for e in (body, arms, hair):
        used = np.flatnonzero(e.mesh.weights.sum(0) > 0)
        bad = [e.mesh.groups[g] for g in used if e.mesh.groups[g] in GAME_BONES]
        if bad:
            raise ValueError(f"{e.key}: game bones carry skin weight: {bad}")

    # skeleton: every bone of either, minus game bones; B156's frame where it has the bone
    parent_of = {n: (asx.names[p] if p >= 0 else None) for n, p in zip(asx.names, asx.parents)}
    parent_of.update({n: (bs.names[p] if p >= 0 else None) for n, p in zip(bs.names, bs.parents) if n not in parent_of})
    frame = {n: asx.rest[i] for i, n in enumerate(asx.names)}
    frame.update({n: bs.rest[i] for i, n in enumerate(bs.names) if n not in frame})
    keep = [n for n in parent_of if n not in GAME_BONES]
    names, placed = [], set()
    while len(names) < len(keep):
        ready = sorted(n for n in keep if n not in placed and (parent_of[n] is None or parent_of[n] in placed))
        if not ready:
            raise ValueError("cyclic or dangling hierarchy")
        names += ready
        placed.update(ready)
    if names[0] != "pelvis" or sum(parent_of[n] is None for n in names) != 1:
        raise ValueError("pelvis must be the only root after dropping the game bones")
    index = {n: i for i, n in enumerate(names)}
    parents = tuple(-1 if parent_of[n] is None else index[parent_of[n]] for n in names)
    rest = np.stack([frame[n] for n in names])
    # Blender stores bone matrices in float32: re-orthonormalise each rest rotation (nearest rotation, SVD polar)
    u, _, vt = np.linalg.svd(rest[:, :3, :3])
    proper = u @ vt
    orthonormalised = float(np.abs(proper - rest[:, :3, :3]).max())
    if orthonormalised > 1e-4 or (np.linalg.det(proper) < 0).any():
        raise ValueError(f"rest frames are not rotations (correction {orthonormalised})")
    rest[:, :3, :3] = proper
    rest, frame_change = reorient(names, rest)
    # origin at the pelvis height (MakeHuman's root sits there too), so the collision module's fixed bounds, which are
    # written for MakeHuman's source frame, hold the v3 torso and head
    shift = np.array([0., -rest[0, 1, 3], 0.])
    rest[:, :3, 3] += shift

    def keep_body():
        m = body.mesh
        material = m.vertex_material()
        skin = m.materials.index("Skin_Face")
        drop = np.zeros(len(m.rest_vertices), dtype=bool)
        w = m.weights / m.weights.sum(1, keepdims=True)
        for side, _ in SIDES:
            arm = _arm_bones(list(bs.names), list(bs.parents), side)
            arm_weight = w[:, [g for g, n in enumerate(m.groups) if bs.names.index(n) in arm]].sum(1)
            t = _forearm_fraction(m.rest_vertices, bs.rest, list(bs.names), side)
            drop |= (material == skin) & (arm_weight >= .5) & (t > body_cut)
        return ~drop

    def keep_arms():
        m = arms.mesh
        skin = m.materials.index("Skin")
        keep_v = np.zeros(len(m.rest_vertices), dtype=bool)
        for side, _ in SIDES:
            t = _forearm_fraction(m.rest_vertices, asx.rest, list(asx.names), side)
            sign = 1. if side == "l" else -1.
            keep_v |= (t > arm_cut) & (np.sign(m.rest_vertices[:, 0]) == sign)
        return keep_v, skin

    parts_v, parts_f, faces, groups, materials, source_index, weights_list, shape_parts = {}, {}, [], [], [], {}, [], []
    source_faces = {}
    offset = 0
    body_keep = keep_body()
    arm_keep, arm_skin = keep_arms()
    specs = (("body", body, body_keep, None), ("hands", arms, arm_keep, arm_skin),
             ("hair", hair, np.ones(len(hair.mesh.rest_vertices), dtype=bool), None))
    for part, e, vkeep, only_material in specs:
        m = e.mesh
        polys = m.polygons()
        fkeep = [i for i, p in enumerate(polys) if all(vkeep[v] for v in p)
                 and (only_material is None or m.polygon_material[i] == only_material)]
        used = np.unique(np.concatenate([np.asarray(polys[i]) for i in fkeep]))
        remap = -np.ones(len(m.rest_vertices), dtype=int)
        remap[used] = np.arange(len(used)) + offset
        f0 = len(faces)
        for i in fkeep:
            faces.append(tuple(int(remap[v]) for v in polys[i]))
            mat = m.materials[m.polygon_material[i]]
            materials.append(f"{part}:{mat}")
            groups.append(("body",) if (part == "hands" or (part == "body" and mat in BODY_SURFACE_MATERIALS))
                          else (f"{part}:{mat}",))
        parts_f[part] = (f0, len(faces))
        parts_v[part] = (offset, offset + len(used))
        source_index[part] = used
        source_faces[part] = np.asarray(fkeep, dtype=int)
        w = np.zeros((len(used), len(names)))
        for g, gname in enumerate(m.groups):
            if gname in index:
                w[:, index[gname]] += m.weights[used, g]
        weights_list.append(_normalised(w))
        if part != "hair":
            shape_parts.append((part, used, offset, m.shapes))
        offset += len(used)

    vertices = np.concatenate([body.mesh.rest_vertices[source_index["body"]],
                               arms.mesh.rest_vertices[source_index["hands"]],
                               hair.mesh.rest_vertices[source_index["hair"]]]) + shift
    shapes = {}
    for part, used, start, source in shape_parts:
        for name, delta in source.items():
            d = delta[used]
            nz = np.flatnonzero(np.abs(d).max(1) > 1e-9)
            if name in shapes:
                raise ValueError(f"shape {name} on two parts")
            shapes[name] = (nz + start, d[nz])
    weights_all = np.concatenate(weights_list)
    pivot_record = None
    if finger_pivots not in PIVOTS:
        raise ValueError(f"finger_pivots must be one of {PIVOTS}")
    if finger_pivots != "package":
        moves = skin_pivots(names, parents, rest, vertices, weights_all, parts_v["hands"], mode=finger_pivots)
        index_ = {n: i for i, n in enumerate(names)}
        pivot_record = {}
        package_heads = rest[:, :3, 3].copy()                  # every arc is on the package's own polyline
        for (s_, bone), (x, package) in sorted(moves.items()):
            finger = bone.split("_")[0]
            chain = _chain(finger, s_)
            heads = package_heads[[index_[n] for n in chain]]
            j = chain.index(f"{bone}_{s_}")
            cum = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(heads, axis=0), axis=1))])
            if not cum[j - 1] < x <= cum[j]:
                raise ValueError(f"{bone}_{s_}: re-seated pivot outside its own segment")
            seg = heads[j] - heads[j - 1]
            new = heads[j - 1] + (x - cum[j - 1]) / np.linalg.norm(seg) * seg
            shift_v = new - rest[index_[f"{bone}_{s_}"], :3, 3]
            for name in (f"{bone}_{s_}", f"{bone}_half_{s_}"):       # a half joint shares its joint's pivot
                if name in index_:
                    rest[index_[name], :3, 3] += shift_v
            pivot_record[f"{bone}_{s_}"] = dict(arc=x, package_arc=package, moved_units=float(np.linalg.norm(shift_v)))
        rest, q2 = reorient(names, rest)
        frame_change = frame_change @ q2
    proportion_record = None
    if proportions != "package":
        from .hands import mesh_tip_offsets
        from .thumb import DEV40_FACTORS, MP13C_SCALE, MP13T_SCALE, rebind_proportions
        a, b = parts_v["hands"]
        tips = mesh_tip_offsets(names, rest, vertices[a:b], weights_all[a:b],
                                {(s_, k): f"{f}_03_{s_}" for s_ in "lr" for k, f in enumerate(FINGERS)})
        rest, vertices, proportion_record = rebind_proportions(
            names, parents, rest, vertices, weights_all, tips, factors=DEV40_FACTORS if proportions == "dev40" else None,
            digit_scale={"mp13c": MP13C_SCALE, "mp13t": MP13T_SCALE}.get(proportions))
        if proportions == "mp13c" and set(MP13C_SCALE) != {"thumb", "index", "middle", "ring", "pinky"}:
            raise ValueError("mp13c needs a scale for every digit")
        rest, q3 = reorient(names, rest)
        frame_change = frame_change @ q3
        proportion_record["reorient_max_change"] = float(np.abs(q3 - np.eye(3)).max())
    if thumb_shapes:                 # opt-in: the movable thumb base's skin channels (avatar_v3.thumb)
        from .thumb import thumb_base_shapes
        extra = thumb_base_shapes(names, parents, rest, vertices, weights_all, parts_v["hands"])
        if set(extra) & set(shapes):
            raise ValueError("thumb-base shape names collide")
        shapes.update(extra)
    record = dict(version=VERSION, body_cut=body_cut, arm_cut=arm_cut, finger_pivots=finger_pivots,
                  pivots_reseated=pivot_record, proportions=proportions, proportions_rebound=proportion_record,
                  **({"thumb_shapes": True} if thumb_shapes else {}),
                  sources={e.key: dict(source_sha256=e.source_sha256, archive_sha256=e.archive_sha256)
                           for e in (body, arms, hair)},
                  parts={p: dict(vertices=int(b - a), faces=int(parts_f[p][1] - parts_f[p][0])) for p, (a, b) in parts_v.items()},
                  bones=len(names), shapes=len(shapes),
                  body_vertices_dropped=int((~body_keep).sum()), rest_orthonormalised_max=orthonormalised,
                  origin_shift_units=shift.tolist())
    rig = V3Rig(tuple(names), parents, torch.from_numpy(vertices), torch.from_numpy(rest),
                torch.from_numpy(weights_all), tuple(faces), tuple(groups), tuple(materials),
                parts_v, parts_f, source_index, source_faces, shapes, frame_change, record)
    rig.validate()
    record["rest_rounded_sha256"] = hashlib.sha256(np.round(rest, 9).tobytes()).hexdigest()
    record["vertices_rounded_sha256"] = hashlib.sha256(np.round(vertices, 9).tobytes()).hexdigest()
    record["weights_rounded_sha256"] = hashlib.sha256(np.round(rig.weights.numpy(), 9).tobytes()).hexdigest()
    return rig


def rig_identity(rig: V3Rig) -> str:
    """A content hash of the rig: names, parents, rest, vertices, weights (as ``makehuman_attachment._rig_identity``),
    and the faces, the frame change and every shape delta."""
    value = hashlib.sha256(json.dumps([rig.bone_names, rig.parents, rig.asset_commit, rig.coordinate_units,
                                       [list(f) for f in rig.faces]]).encode())
    for tensor in (rig.rest_vertices, rig.rest_globals, rig.weights):
        value.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    if rig.frame_change is not None:
        value.update(np.ascontiguousarray(rig.frame_change).tobytes())
    for name in sorted(rig.shapes):
        idx, delta = rig.shapes[name]
        value.update(name.encode() + np.ascontiguousarray(idx).tobytes() + np.ascontiguousarray(delta).tobytes())
    return value.hexdigest()


__all__ = ["V3Rig", "Skinner", "build_rig", "forward_kinematics", "rig_identity", "GAME_BONES", "BODY_CUT", "ARM_CUT",
           "PARTS", "VERSION", "chain_children", "reorient", "skin_pivots", "reseated", "PIVOTS"]
