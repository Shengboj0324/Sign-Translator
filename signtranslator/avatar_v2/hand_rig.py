"""Avatar v2 hand rig: the MakeHuman default rig with its hand joints rebuilt (design D2,
``docs/research/hand_redesign.md``). OPT-IN; outside ``signtranslator/avatar_render`` and RC0's avatar closure.

**Source.** The pinned MakeHuman assets (``base.obj``, ``default.mhskel``, ``default_weights.mhw``; SHA-256 checked by
``load_makehuman_rig``), CC0 1.0. The mesh is NOT changed: same vertices, same faces, same UVs. Only the hand bones'
rest frames (joint positions and axes) and the hand vertices' skin weights change. Everything is computed here, in
numpy, deterministically, from those assets and the parameters in :class:`HandRigConfig` (whose JSON and the source
hashes are recorded by :func:`provenance`).

**Joints** (each hand; the same rule mirrored for the left):
- **Finger MCP pivots** move from the finger web towards the wrist, along each metacarpal, until the finger's length
  (new MCP -> PIP -> DIP -> the mesh's fingertip) over the new wrist -> middle-MCP length equals MediaPipe's median
  ratio (``ratios``). The middle finger fixes the new palm length; the other fingers are solved against it. Their
  wrist -> MCP distances, which are not fitted, then land on MediaPipe's medians too (index 1.034 against 1.037, ring
  0.939 against 0.937, little 0.871 against 0.876): the mesh already has human proportions, the joints were misplaced.
- **PIP and DIP** are placed along the finger (the old joint polyline, then the mesh tip) at MediaPipe's median
  segment lengths from the new MCP; the fingertip is where the mesh ends.
- **Thumb**: the CMC stays where the rig has it (moving it to MediaPipe's median collapsed A into S, development
  round 1). MCP and IP are placed along the thumb at MediaPipe's median segment lengths from the CMC; the tip at the
  third, inside the mesh's thumb.
- **Axes**: each moved bone's rest ``y`` points at its next joint (the last bone at its tip); its ``x`` (the hinge
  axis the fitter flexes about) is the calibrated flexion axis when ``axes`` gives one (:mod:`.axes`), otherwise the
  rig's own ``x`` re-orthogonalised.

**Skin weights**: per vertex, the weight it gives a finger chain (the finger's metacarpal and three bones; the thumb's
three bones) is kept in total and redistributed along the chain by where the vertex projects onto the new joint
polyline, with the original rig's blend profile (a smooth step of half-width ``blend`` palm units centred on each
joint, measured on the original weights). Weights on every other bone, and every vertex without chain weight, are
unchanged (rows whose chain weights changed are renormalised, ~1e-16), except in the thumb web: there
:func:`smooth_web` averages each vertex's weights with its neighbours' a few times (``web_smoothing``), which spreads
the web's stretch under strong thumb poses. The result is a partition of unity.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
import json

import numpy as np
import torch

VERSION = "avatar-v2-hand-rig-1"
MC = {2: "metacarpal1", 3: "metacarpal2", 4: "metacarpal3", 5: "metacarpal4"}
BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20))


@dataclass(frozen=True)
class HandRigConfig:
    ratios: tuple                      # (20,) MediaPipe median bone length / wrist -> middle-MCP
    blend: float = 0.12                # skin blend half-width at each joint, palm units (measured on the original)
    axes: dict = field(default_factory=dict)   # bone (no side) -> (3,) hinge axis in its parent's anatomical frame
    sides: tuple = ("Right", "Left")
    # thumb-web skin smoothing: iterations of neighbour averaging over the vertices giving these bones > threshold
    web_smoothing: int = 3
    web_bones: tuple = ("finger1-1", "finger1-2", "finger1-3", "metacarpal1", "metacarpal2")
    web_threshold: float = 0.05
    version: str = VERSION

    def to_json(self) -> dict:
        d = asdict(self)
        d["ratios"] = [float(r) for r in self.ratios]
        d["axes"] = {k: [float(x) for x in v] for k, v in sorted(self.axes.items())}
        d["sides"] = list(self.sides)
        d["web_bones"] = list(self.web_bones)
        return d

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(n <= 1e-12):
        raise ValueError("degenerate direction")
    return v / n


def smoothstep(u: np.ndarray) -> np.ndarray:
    """0 for u <= -1, 1 for u >= 1, C1 cubic between (0.5 at u = 0)."""
    u = np.clip(u, -1., 1.)
    return 0.5 + 0.75 * u - 0.25 * u ** 3


def mesh_tip_reach(rig, bone: str) -> float:
    """The furthest mesh vertex dominated by ``bone`` along its rest axis, from its head (source units)."""
    index = {n: i for i, n in enumerate(rig.bone_names)}
    rest = rig.rest_globals.detach().cpu().numpy()
    v = rig.rest_vertices.detach().cpu().numpy()
    dom = rig.weights.detach().cpu().numpy().argmax(1)
    i = index[bone]
    return float(((v[dom == i] - rest[i, :3, 3]) @ _unit(rest[i, :3, 1])).max())


def _polyline_point(points: np.ndarray, arc: float) -> np.ndarray:
    """The point at arc length ``arc`` along the polyline (extrapolated along the last segment if beyond it)."""
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if np.any(seg <= 1e-12):
        raise ValueError("zero-length polyline segment")
    cum = np.concatenate([[0.], np.cumsum(seg)])
    k = int(np.clip(np.searchsorted(cum, arc, side="right") - 1, 0, len(seg) - 1))
    return points[k] + (arc - cum[k]) / seg[k] * (points[k + 1] - points[k])


def _bisect(fn, lo: float, hi: float, tol: float = 1e-12) -> float:
    flo = fn(lo)
    if flo * fn(hi) > 0 or not np.isfinite(flo):
        raise ValueError("no sign change: the proportion rule has no solution in range")
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        fm = fn(mid)
        if flo * fm <= 0:
            hi = mid
        else:
            lo, flo = mid, fm
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def relocate_joints(rig, ratios, side: str = "Right") -> dict:
    """New joint positions for one hand (source units): ``heads`` bone -> (3,), ``tips`` finger -> (3,) and
    ``shifts`` finger -> MCP shift along its metacarpal; see the module doc for the rule."""
    s = side[0]
    ratios = np.asarray(ratios, dtype=np.float64)
    index = {n: i for i, n in enumerate(rig.bone_names)}
    rest = rig.rest_globals.detach().cpu().numpy()
    head = lambda b: rest[index[f"{b}.{s}"], :3, 3].copy()                       # noqa: E731
    wrist = head("wrist")
    chain = {}
    for f in range(1, 6):
        pts = [head(f"finger{f}-{q}") for q in (1, 2, 3)]
        last = rest[index[f"finger{f}-3.{s}"]]
        pts.append(pts[-1] + mesh_tip_reach(rig, f"finger{f}-3.{s}") * _unit(last[:3, 1]))
        chain[f] = np.array(pts)
    mp_seg = {f: ratios[4 * (f - 1) + 1: 4 * (f - 1) + 4] for f in range(1, 6)}     # MCP->PIP, PIP->DIP, DIP->tip
    old_len = {f: float(np.linalg.norm(np.diff(chain[f], axis=0), axis=1).sum()) for f in range(1, 6)}

    def mcp(f, shift):
        return chain[f][0] - shift * _unit(rest[index[f"{MC[f]}.{s}"], :3, 1])
    # the middle finger fixes the new palm length: (old length + shift) / |wrist -> new MCP| = MediaPipe's total
    # shifts are searched in [1e-6, 1]: a knuckle may only move towards the wrist (a negative shift would fold the
    # finger polyline back and break the length formula); no solution there raises
    shift3 = _bisect(lambda x: (old_len[3] + x) / np.linalg.norm(mcp(3, x) - wrist) - mp_seg[3].sum(), 1e-6, 1.0)
    l09 = float(np.linalg.norm(mcp(3, shift3) - wrist))
    heads, tips, shifts = {}, {}, {3: shift3}
    for f in (2, 4, 5):
        shifts[f] = _bisect(lambda x: (old_len[f] + x) / l09 - mp_seg[f].sum(), 1e-6, 1.0)
    for f in (2, 3, 4, 5):
        poly = np.vstack([mcp(f, shifts[f]), chain[f]])
        arcs = np.cumsum(mp_seg[f]) * l09
        heads[f"finger{f}-1"] = poly[0]
        heads[f"finger{f}-2"] = _polyline_point(poly, arcs[0])
        heads[f"finger{f}-3"] = _polyline_point(poly, arcs[1])
        tips[f] = _polyline_point(poly, arcs[2])
    # thumb: CMC kept; MCP, IP and tip at MediaPipe's segment lengths along the thumb
    poly = chain[1]
    arcs = np.cumsum(mp_seg[1]) * l09
    heads["finger1-1"] = poly[0]
    heads["finger1-2"] = _polyline_point(poly, arcs[0])
    heads["finger1-3"] = _polyline_point(poly, arcs[1])
    tips[1] = _polyline_point(poly, arcs[2])
    _recentre(rig, heads, tips, s)
    return dict(heads=heads, tips=tips, shifts=shifts, l09=l09, wrist=wrist)


def _recentre(rig, heads: dict, tips: dict, s: str, band: float = 0.02, passes: int = 50, tol: float = 1e-10) -> None:
    """Move each interphalangeal joint (PIP, DIP; thumb MCP, IP) onto the centroid of the finger mesh's cross-section
    through it: the vertices mostly weighted to that finger's phalanges (original weights), weighted by a Gaussian of
    their distance (``band``, source units) from the plane through the joint that bisects its angle. The weighting is
    smooth so the iteration converges (to ``tol``). In place; MCPs and tips stay."""
    index = {n: i for i, n in enumerate(rig.bone_names)}
    verts = rig.rest_vertices.detach().cpu().numpy()
    w = rig.weights.detach().cpu().numpy()
    for f in range(1, 6):
        names = [f"finger{f}-{q}" for q in (1, 2, 3)]
        mine = verts[w[:, [index[f"{n}.{s}"] for n in names]].sum(1) > 0.5]
        for _ in range(passes):
            moved = 0.
            for k in (1, 2):
                prev = heads[names[k - 1]]
                nxt = heads[names[k + 1]] if k == 1 else tips[f]
                h = heads[names[k]]
                axis = _unit(_unit(h - prev) + _unit(nxt - h))            # the plane bisecting the joint angle
                g = np.exp(-(((mine - h) @ axis) / band) ** 2)
                if g.sum() < 3.:
                    continue
                d = (g[:, None] * mine).sum(0) / g.sum() - h
                d = d - (d @ axis) * axis                                # move within the plane only
                heads[names[k]] = h + d
                moved = max(moved, float(np.linalg.norm(d)))
            if moved < tol:
                break


def _anatomical_parent_frame(parent_dir: np.ndarray, palm_x: np.ndarray) -> np.ndarray:
    """Columns (x, y, z): y along the parent bone, x the palm's x made perpendicular to it, z = x × y."""
    y = _unit(parent_dir)
    x = _unit(palm_x - (palm_x @ y) * y)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def palm_x_axis(rest: np.ndarray, index: dict, s: str) -> np.ndarray:
    """The rig's rest palm x (index knuckle -> little knuckle reversed, i.e. towards the thumb), unit."""
    return _unit(rest[index[f"finger2-1.{s}"], :3, 3] - rest[index[f"finger5-1.{s}"], :3, 3])


#: Bones that may take a calibrated axis: the hinges. An MCP's calibration parent is wrist -> knuckle, not the rig's
#: metacarpal, and the thumb CMC is not a hinge.
HINGE_BONES = ("finger1-2", "finger1-3", *[f"finger{f}-{q}" for f in (2, 3, 4, 5) for q in (2, 3)])


def build_rest(rig, joints: dict, side: str, axes: dict | None = None) -> np.ndarray:
    """(B, 4, 4) rest globals with this hand's finger/thumb bones at ``joints`` (others unchanged)."""
    s = side[0]
    if axes and set(axes) - set(HINGE_BONES):
        raise ValueError(f"calibrated axes are only defined for hinges, not {sorted(set(axes) - set(HINGE_BONES))}")
    index = {n: i for i, n in enumerate(rig.bone_names)}
    rest = rig.rest_globals.detach().cpu().numpy().copy()
    palm_x = _unit(joints["heads"]["finger2-1"] - joints["heads"]["finger5-1"])     # the NEW knuckles' line
    flip = np.array([1., 1., -1.]) if side == "Left" else np.ones(3)
    for f in range(1, 6):
        names = [f"finger{f}-{q}" for q in (1, 2, 3)]
        targets = [joints["heads"][names[1]], joints["heads"][names[2]], joints["tips"][f]]
        for k, name in enumerate(names):
            i = index[f"{name}.{s}"]
            h = joints["heads"][name]
            y = _unit(targets[k] - h)
            axis = None
            if axes and name in axes:
                parent_dir = _unit(h - joints["heads"][names[k - 1]])           # hinges only: k >= 1
                frame = _anatomical_parent_frame(parent_dir, palm_x)
                axis = frame @ (np.asarray(axes[name], dtype=np.float64) * flip)
            x0 = rest[i, :3, 0] if axis is None else axis
            x = _unit(x0 - (x0 @ y) * y)
            if axis is not None and x @ rest[i, :3, 0] < 0:            # keep the rig's sign convention (+x flexes)
                x = -x
            rest[i, :3, :3] = np.stack([x, y, np.cross(x, y)], axis=1)
            rest[i, :3, 3] = h
    return rest


def _arc_projection(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Arc-length parameter of each point's nearest point on the polyline."""
    seg = np.diff(polyline, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    if np.any(lens <= 1e-12):
        raise ValueError("zero-length polyline segment")
    cum = np.concatenate([[0.], np.cumsum(lens)])
    best = np.full(len(points), np.inf)
    arc = np.zeros(len(points))
    for k in range(len(seg)):
        u = np.clip(((points - polyline[k]) @ seg[k]) / (seg[k] @ seg[k]), 0., 1.)
        d = np.linalg.norm(points - (polyline[k] + u[:, None] * seg[k]), axis=1)
        take = d < best
        best[take] = d[take]
        arc[take] = cum[k] + u[take] * lens[k]
    return arc


def reweight(rig, weights: np.ndarray, joints: dict, side: str, blend: float) -> np.ndarray:
    """Redistribute each finger chain's weight along its new joints (module doc). Returns new (V, B) weights."""
    s = side[0]
    index = {n: i for i, n in enumerate(rig.bone_names)}
    rest = rig.rest_globals.detach().cpu().numpy()
    verts = rig.rest_vertices.detach().cpu().numpy()
    out = weights.copy()
    width = blend * joints["l09"]
    for f in range(1, 6):
        bones = ([] if f == 1 else [MC[f]]) + [f"finger{f}-{q}" for q in (1, 2, 3)]
        ids = [index[f"{b}.{s}"] for b in bones]
        mass = weights[:, ids].sum(1)
        sel = np.nonzero(mass > 0)[0]
        if not len(sel):
            continue
        start = [] if f == 1 else [rest[ids[0], :3, 3]]
        poly = np.array(start + [joints["heads"][f"finger{f}-{q}"] for q in (1, 2, 3)] + [joints["tips"][f]])
        arc = _arc_projection(verts[sel], poly)
        cum = np.concatenate([[0.], np.cumsum(np.linalg.norm(np.diff(poly, axis=0), axis=1))])
        joint_arcs = cum[1:len(ids)] if f != 1 else cum[1:3]           # the joints between consecutive chain bones
        # S_j: share beyond joint j (0 proximal, 1 distal), monotone non-increasing in j
        steps = [np.ones(len(sel))]
        for a in joint_arcs:
            steps.append(np.minimum(smoothstep((arc - a) / width), steps[-1]))
        steps.append(np.zeros(len(sel)))
        share = np.stack([steps[j] - steps[j + 1] for j in range(len(ids))], 1)          # sums to 1
        out[np.ix_(sel, ids)] = share * mass[sel, None]
    return out


def smooth_web(rig, weights: np.ndarray, side: str, bones: tuple, threshold: float, iterations: int) -> np.ndarray:
    """Jacobi neighbour averaging (``w <- (w + mean of mesh neighbours) / 2``, every bone column) over the vertices that
    give ``bones`` of ``side`` more than ``threshold`` of their weight; other vertices are the fixed boundary. Each step
    averages partitions of unity, so the result is one. Spreads the thumb web's deformation over more skin (the
    development mesh check: worst edge stretch p90 5.1 -> 3.6 under the fitted thumb)."""
    if iterations <= 0:
        return weights
    s = side[0]
    index = {n: i for i, n in enumerate(rig.bone_names)}
    ids = [index[f"{b}.{s}"] for b in bones]
    region = np.nonzero(weights[:, ids].sum(1) > threshold)[0]
    neighbours = [set() for _ in range(len(weights))]
    for f in rig.faces:
        for a, b in zip(f, f[1:] + f[:1]):
            neighbours[a].add(b)
            neighbours[b].add(a)
    keep = [v for v in region if neighbours[v]]                   # a vertex with no edge keeps its weights
    region = np.asarray(keep, dtype=int)
    lists = [sorted(neighbours[v]) for v in region]
    out = weights.copy()
    for _ in range(iterations):
        new = out.copy()
        for v, n in zip(region, lists):
            new[v] = 0.5 * out[v] + 0.5 * out[n].mean(0)
        out = new
    return out


def build_hand_rig_v2(rig, config: HandRigConfig):
    """(the v2 MakeHumanRig, info): both hands rebuilt per ``config``; the mesh and every other bone unchanged."""
    rest = rig.rest_globals.detach().cpu().numpy().copy()
    weights = rig.weights.detach().cpu().numpy().copy()
    info = dict(version=config.version, config_sha256=config.sha256(), sides={})
    for side in config.sides:
        joints = relocate_joints(rig, config.ratios, side)
        side_rest = build_rest(rig, joints, side, config.axes)
        s = side[0]
        hand = [i for i, n in enumerate(rig.bone_names) if n.endswith(f".{s}") and n.startswith("finger")]
        rest[hand] = side_rest[hand]
        weights = reweight(rig, weights, joints, side, config.blend)
        weights = smooth_web(rig, weights, side, config.web_bones, config.web_threshold, config.web_smoothing)
        info["sides"][side] = dict(
            l09=joints["l09"], shifts={str(k): float(v) for k, v in joints["shifts"].items()},
            tip_lengths=[float(np.linalg.norm(joints["tips"][f] - joints["heads"][f"finger{f}-3"]))
                         for f in range(1, 6)])
    changed = np.any(weights != rig.weights.detach().cpu().numpy(), axis=1)      # renormalise changed rows only
    weights[changed] = weights[changed] / weights[changed].sum(1, keepdims=True)
    new = replace(rig, rest_globals=torch.from_numpy(rest).to(rig.rest_globals.dtype),
                  weights=torch.from_numpy(weights).to(rig.weights.dtype))
    new.validate()
    info["rest_sha256"] = hashlib.sha256(np.ascontiguousarray(rest).tobytes()).hexdigest()
    info["weights_sha256"] = hashlib.sha256(np.ascontiguousarray(weights).tobytes()).hexdigest()
    return new, info


def tip_lengths(info: dict, side: str = "Right") -> np.ndarray:
    """(5,) fingertip offsets along each last bone (source units) of a v2 hand, for oracle points."""
    return np.asarray(info["sides"][side]["tip_lengths"])


def provenance(config: HandRigConfig, info: dict) -> dict:
    """What a v2 render records: the source asset pins, the config and the built rig's hashes."""
    from ..avatar_render.makehuman import _ASSETS, ASSET_COMMIT
    return dict(version=config.version, source_asset_commit=ASSET_COMMIT,
                source_assets={k: v for k, v in _ASSETS.items()}, source_licence="CC0 1.0 (MakeHuman assets)",
                config=config.to_json(), config_sha256=config.sha256(), built=info)


__all__ = ["HandRigConfig", "build_hand_rig_v2", "relocate_joints", "build_rest", "reweight", "tip_lengths",
           "provenance", "smoothstep", "VERSION"]
