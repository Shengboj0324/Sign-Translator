"""Hand mesh deformation check of avatar arms over many states, without rendering (DEVELOPMENT; Mac).

    avatar_v2_mesh_check.py --work-dir DIR --out reports/avatar_v2_mesh_check.json [--words 30] [--clips 30]
                            [--split-dir DIR] [--fits d3,d3p1,d3lt]

States: a salted sample of generated RC0 v4 words (``hand_transfer_diag.cache_states``, a salt of its own) and the
first rt-v2 development gate clips. Each state is posed (skinned in Python exactly as the renderer does) for v1 today,
v1 V4, v2 plain and each v2 fit. Per arm, over the right hand's faces: the share of triangles collapsing (area < 0.3 of
rest) or stretching (> 2.5), the share of edges stretched beyond 2x, and the worst edge stretch, pooled over states
and as per-state maxima; and FLIPPED triangles (the posed normal against the rest normal carried by the triangle's
dominant bone). Edges are the faces' own boundaries (no fan diagonals). A fit name maps to
``render_avatar_v2.FIT_VARIANTS``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def hand_geometry(av, side: str = "R", select_from=None):
    """(triangles (fan-split faces), polygon edges (face boundaries, deduplicated), each triangle's dominant bone) of
    the faces whose vertices give a hand bone (wrist, metacarpals, fingers of ``side``) more than half their weight."""
    names = list(av.rig.bone_names)
    w = av.rig.weights.numpy()
    sel = w if select_from is None else np.asarray(select_from)       # the face set: one for every compared rig
    bones = ("finger", "metacarpal", "wrist")
    hand = [i for i, n in enumerate(names) if n.startswith(bones) and n.endswith(f".{side}")]
    faces = [f for f in av.rig.faces if sel[list(f)][:, hand].sum(1).max() > 0.5]
    tri = np.array([(f[0], f[i], f[i + 1]) for f in faces for i in range(1, len(f) - 1)])
    edges = np.unique(np.sort(np.array([(a, b) for f in faces for a, b in zip(f, f[1:] + f[:1])]), 1), axis=0)
    dominant = w[tri].sum(1).argmax(1)
    return tri, edges, dominant


def posed(av, motion, every: int = 1):
    """(T, V, 3) skinned vertices and (T, B, 3, 3) skin rotations, as the renderer skins (rig.pose)."""
    import torch
    verts, rots = [], []
    for t in range(0, len(motion.local_rotations), every):
        p = av.rig.pose(torch.from_numpy(np.ascontiguousarray(motion.local_rotations[t])))
        verts.append(p.vertices.numpy())
        rots.append(p.skin_transforms[:, :3, :3].numpy())
    return np.stack(verts), np.stack(rots)


def stretch_stats(av, verts: np.ndarray, rots: np.ndarray, geom) -> dict:
    """Over the hand's triangles and edges, all frames: collapsing (< 0.3 of rest area) or stretching (> 2.5)
    triangles, FLIPPED triangles (posed normal against the rest normal carried by the triangle's dominant bone), edges
    stretched beyond 2x, and the worst edge stretch."""
    tri, edges, dominant = geom
    rest = av.rig.rest_vertices.numpy()

    def normals(v):
        a, b, c = v[..., tri[:, 0], :], v[..., tri[:, 1], :], v[..., tri[:, 2], :]
        return np.cross(b - a, c - a)

    def lengths(v):
        return np.linalg.norm(v[..., edges[:, 0], :] - v[..., edges[:, 1], :], axis=-1)
    n_rest, n_posed = normals(rest), normals(verts)
    ratio = np.linalg.norm(n_posed, axis=-1) / np.maximum(np.linalg.norm(n_rest, axis=-1), 1e-12)
    expected = np.einsum("tkij,kj->tki", rots[:, dominant], n_rest)
    flipped = ((n_posed * expected).sum(-1) < 0) & (ratio > 1e-3)
    stretch = lengths(verts) / np.maximum(lengths(rest), 1e-12)
    return dict(bad_triangles=float(((ratio < 0.3) | (ratio > 2.5)).mean()), flipped_triangles=float(flipped.mean()),
                frames_with_flips=float(flipped.any(1).mean()), edges_over_2=float((stretch > 2).mean()),
                worst_edge=float(stretch.max()))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--words", type=int, default=30)
    ap.add_argument("--clips", type=int, default=30)
    ap.add_argument("--split-dir")
    ap.add_argument("--fits", default="d3")
    ap.add_argument("--every", type=int, default=2, help="pose every k-th frame")
    args = ap.parse_args(argv)
    import avatar_v2_demo as AD
    import fingerspelling_l1 as L1
    import fingerspelling_render_transfer as T
    import hand_transfer_diag as D
    import render_avatar_v2 as RV
    from render_avatar_ht import compensate
    from signtranslator.avatar_render.collision import apply_correction
    from signtranslator.avatar_render.motion_filter import FILTER_V1, fill_gaps, filter_state
    from signtranslator.avatar_render.retarget import retarget_state
    from signtranslator.pose.multichannel import MultichannelMotion
    store = L1.r2_store()
    v1, v2 = AD.Avatar("v1"), AD.Avatar("v2")
    RV._STATE["info"] = v2.info
    g1 = hand_geometry(v1)
    g2 = hand_geometry(v2, select_from=v1.rig.weights.numpy())       # the same faces as today's (same mesh)
    states = []
    if args.words:
        for w, path, sha in D.cache_states(store, list(D.RC0_V4_CACHES), args.words, Path(args.work_dir) / "states",
                                           salt="avatar-v2-mesh-check:"):
            states.append((f"word:{w}", MultichannelMotion.load(path, expected_sha256=sha)))
    if args.clips:
        T.configure("v2")
        c, names, _ = T.corpus(Path(args.split_dir))
        for item in json.loads(T.SELECTION_FILE.read_text())["gate"][: args.clips]:
            e = T.find(c, names, item)
            rec, pose, left, right = c.shards[e.shard].clip(e.clip)
            st, _ = T.source_state(dict(rec), np.asarray(pose), np.asarray(left), np.asarray(right),
                                   np.asarray(c.shards[e.shard].times(e.clip)), "mesh-check")
            states.append((f"devclip:{e.shard}:{e.clip}", st))
    fits = [f for f in args.fits.split(",") if f]
    pooled = {}
    per_state = {}
    for name, state in states:
        filled, _ = fill_gaps(state)
        filtered = filter_state(filled, FILTER_V1)
        m1 = retarget_state(v1.rig, v1.binding, filtered, allow_inferred=True, face_units=v1.face_units)
        m2 = retarget_state(v2.rig, v2.binding, filtered, allow_inferred=True, face_units=v2.face_units)
        arms = {"v1-today": (v1, g1, m1), "v1-V4": (v1, g1, compensate(v1.rig, m1, "v4")), "v2-plain": (v2, g2, m2)}
        for f in fits:
            arms[f"v2-{f}"] = (v2, g2, RV.fit_hands(v2.rig, m2, f))
        per_state[name] = {}
        for arm, (av, geom, m) in arms.items():
            m, _ = apply_correction(av.rig, av.field, m)
            s = stretch_stats(av, *posed(av, m, args.every), geom)
            per_state[name][arm] = s
            pooled.setdefault(arm, []).append(s)
        print(name, {a: round(s["worst_edge"], 2) for a, s in per_state[name].items()}, flush=True)
    summary = {arm: dict(bad_triangles_mean=float(np.mean([s["bad_triangles"] for s in v])),
                         flipped_triangles_mean=float(np.mean([s["flipped_triangles"] for s in v])),
                         frames_with_flips_mean=float(np.mean([s["frames_with_flips"] for s in v])),
                         edges_over_2_mean=float(np.mean([s["edges_over_2"] for s in v])),
                         worst_edge_median=float(np.median([s["worst_edge"] for s in v])),
                         worst_edge_p90=float(np.percentile([s["worst_edge"] for s in v], 90)),
                         worst_edge_max=float(np.max([s["worst_edge"] for s in v])),
                         states_worst_over_4=int(sum(s["worst_edge"] > 4 for s in v)))
               for arm, v in pooled.items()}
    Path(args.out).write_text(json.dumps(dict(states=len(states), every=args.every, summary=summary,
                                              per_state=per_state), indent=1) + "\n")
    for arm, s in summary.items():
        print(arm, {k: round(v, 4) for k, v in s.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
