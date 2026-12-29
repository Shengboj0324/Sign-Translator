"""Avatar v2 hand rig (D2) and D3 thumb targets: joints, axes, weights, posed mesh quality, provenance, isolation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def rigs():
    import sys
    for p in (str(ROOT), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        from render_avatar import INTAKE
        from signtranslator.avatar_render.makehuman import load_makehuman_rig
        rig = load_makehuman_rig(INTAKE / "makehuman")
    except Exception as error:                                       # rig assets absent on this machine
        pytest.skip(f"rig unavailable: {error!r}")
    import avatar_v2_build as B
    v2, info = B.load_v2(rig)
    return rig, v2, info


def _ratios():
    return np.asarray(json.loads((ROOT / "reports" / "hand_transfer_bone_ratios.json").read_text())["ratios"])


def _hand(rig, info, side):
    from signtranslator.avatar_v2.hand_rig import tip_lengths
    from signtranslator.hand_transfer.anatomical import HandSkeleton
    sk = HandSkeleton.from_rig(rig, side)
    sk.tip = tip_lengths(info, side)
    R = rig.rest_globals.numpy()[[sk.rig_index[n] for n in sk.names]]
    return sk, sk.points(R[None, :, :3, :3], R[None, :, :3, 3])[0]


def test_build_is_reproducible_and_matches_the_record(rigs):
    import avatar_v2_build as B
    rig, v2, info = rigs
    again, info2 = B.load_v2(rig)                                    # load_v2 also checks the recorded hashes
    assert info2["rest_sha256"] == info["rest_sha256"] and info2["weights_sha256"] == info["weights_sha256"]
    rec = json.loads(B.RECORD_FILE.read_text())
    assert rec["config_sha256"] == info["config_sha256"]
    assert rec["source_assets"]["makehuman/data/3dobjs/base.obj"].startswith("8e761e66")
    assert rec["axes_file_sha256"] == hashlib.sha256(B.AXES_FILE.read_bytes()).hexdigest()


def test_mesh_and_other_bones_are_unchanged(rigs):
    rig, v2, _ = rigs
    assert torch.equal(v2.rest_vertices, rig.rest_vertices) and v2.faces == rig.faces
    assert v2.bone_names == rig.bone_names and v2.parents == rig.parents
    moved = [i for i, n in enumerate(rig.bone_names) if n.startswith("finger")]
    keep = [i for i in range(len(rig.bone_names)) if i not in moved]
    assert torch.equal(v2.rest_globals[keep], rig.rest_globals[keep])
    import avatar_v2_build as B
    chain = [i for i, n in enumerate(rig.bone_names) if n.startswith(("finger", "metacarpal"))]
    other = [i for i in range(len(rig.bone_names)) if i not in chain]
    w0, w1 = rig.weights.numpy(), v2.weights.numpy()
    cfg = B.config()
    web = np.zeros(len(w0), dtype=bool)                               # the thumb-web smoothing region, both hands
    for s in "RL":
        ids = [list(rig.bone_names).index(f"{b}.{s}") for b in cfg.web_bones]
        web |= w0[:, ids].sum(1) > cfg.web_threshold
    assert 300 < web.sum() < 1200
    out = ~web
    assert np.allclose(w1[out][:, other], w0[out][:, other], atol=1e-12)   # weights on every other bone kept
    assert (w1 >= 0).all() and np.allclose(w1.sum(1), 1., atol=1e-12)
    assert np.allclose(w1[out][:, chain].sum(1), w0[out][:, chain].sum(1), atol=1e-12)   # chain totals kept
    untouched = (w0[:, chain].sum(1) == 0) & out
    assert np.array_equal(w1[untouched], w0[untouched])


@pytest.mark.parametrize("side", ["Right", "Left"])
def test_joints_have_mediapipe_proportions_and_the_thumb_base_stays(rigs, side):
    from signtranslator.hand_transfer.anatomical import BONES, to_palm
    rig, v2, info = rigs
    _, pts = _hand(v2, info, side)
    p = to_palm(pts[None])[0]
    ratios = _ratios()
    for k, (a, b) in enumerate(BONES):
        if a == 0 and b == 1:
            continue                                                  # the CMC is kept on purpose
        tol = 0.01 if a != 0 else 0.008
        assert abs(np.linalg.norm(p[b] - p[a]) - ratios[k]) < tol, (side, a, b)
    s = side[0]
    i = list(rig.bone_names).index(f"finger1-1.{s}")
    assert torch.equal(v2.rest_globals[i, :3, 3], rig.rest_globals[i, :3, 3])
    for f in (2, 3, 4, 5):                                            # knuckles moved towards the wrist only
        j = list(rig.bone_names).index(f"finger{f}-1.{s}")
        w = list(rig.bone_names).index(f"wrist.{s}")
        d0 = torch.linalg.vector_norm(rig.rest_globals[j, :3, 3] - rig.rest_globals[w, :3, 3])
        d1 = torch.linalg.vector_norm(v2.rest_globals[j, :3, 3] - v2.rest_globals[w, :3, 3])
        assert 0.03 < float((d0 - d1) / d0) < 0.15


def test_rest_frames_are_rotations_with_calibrated_hinge_axes(rigs):
    import avatar_v2_build as B
    from signtranslator.avatar_v2.hand_rig import _anatomical_parent_frame
    rig, v2, _ = rigs
    rest = v2.rest_globals.numpy()
    names = list(rig.bone_names)
    index = {n: i for i, n in enumerate(names)}
    cal = json.loads(B.AXES_FILE.read_text())["joints"]
    for side, flip in (("Right", np.ones(3)), ("Left", np.array([1., 1., -1.]))):
        s = side[0]
        palm_x = rest[index[f"finger2-1.{s}"], :3, 3] - rest[index[f"finger5-1.{s}"], :3, 3]
        palm_x = palm_x / np.linalg.norm(palm_x)
        for joint in B.HINGES:
            i = index[f"{joint}.{s}"]
            R = rest[i, :3, :3]
            assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and np.isclose(np.linalg.det(R), 1.)
            parent_dir = rest[i, :3, 3] - rest[rig.parents[i], :3, 3]
            axis = _anatomical_parent_frame(parent_dir, palm_x) @ (np.asarray(cal[joint]["axis"]) * flip)
            y = R[:, 1]
            want = axis - (axis @ y) * y
            want /= np.linalg.norm(want)
            if want @ rig.rest_globals.numpy()[i, :3, 0] < 0:          # the rig's own sign convention is kept
                want = -want
            assert R[:, 0] @ want > 1. - 1e-9, (side, joint)


def test_joints_lie_inside_the_finger_mesh(rigs):
    """Each interphalangeal joint lies deep inside its finger's cross-section: the 2D convex hull of the finger's
    vertices near the joint's bisecting plane, at least 40% as deep as the hull's own centre. Independent of the
    Gaussian-centroid rule that places the joints."""
    from scipy.spatial import ConvexHull
    rig, v2, _ = rigs
    verts = rig.rest_vertices.numpy()
    names = list(rig.bone_names)
    rest = v2.rest_globals.numpy()
    w0 = rig.weights.numpy()
    for f in (1, 2, 3, 4, 5):
        bones = [names.index(f"finger{f}-{q}.R") for q in (1, 2, 3)]
        mine = w0[:, bones].sum(1) > 0.5
        for q in (2, 3):                                              # PIP and DIP (thumb MCP and IP): tubular
            i, p = bones[q - 1], bones[q - 2]
            head = rest[i, :3, 3]
            axis = rest[p, :3, 1] + rest[i, :3, 1]                    # bisector of the joint angle
            axis /= np.linalg.norm(axis)
            ring = verts[mine & (np.abs((verts - head) @ axis) < 0.015)]
            u = np.cross(axis, [0., 0., 1.])
            u /= np.linalg.norm(u)
            v = np.cross(axis, u)
            pts = np.stack([(ring - head) @ u, (ring - head) @ v], 1)   # the joint at the origin
            hull = ConvexHull(pts)
            depth = -hull.equations[:, 2].max()                        # inside: n·x + c <= 0 for every edge
            centre = pts[hull.vertices].mean(0)
            centre_depth = -(hull.equations[:, :2] @ centre + hull.equations[:, 2]).max()
            assert depth > 0.4 * centre_depth, (f, q, depth, centre_depth)


def _face_quality(rig, local, faces):
    posed = rig.pose(local).vertices.numpy()
    rest = rig.rest_vertices.numpy()

    def area(v):
        out = []
        for f in faces:
            a, b, c = v[f[0]], v[f[1]], v[f[2]]
            out.append(np.linalg.norm(np.cross(b - a, c - a)))
        return np.asarray(out)
    return area(posed) / np.maximum(area(rest), 1e-12)


def test_a_fist_deforms_no_worse_than_today(rigs):
    """Every finger and thumb bone flexed 70 deg about its rest x: the share of hand faces collapsing (< 0.3 of their
    rest area) or stretching (> 2.5) is no larger on v2 than on today's rig (plus a small margin)."""
    from scipy.spatial.transform import Rotation
    rig, v2, _ = rigs
    names = list(rig.bone_names)
    local = torch.eye(3, dtype=torch.float64).repeat(len(names), 1, 1)
    for i, n in enumerate(names):
        if n.startswith("finger") and n.endswith(".R"):
            local[i] = torch.from_numpy(Rotation.from_euler("x", 70, degrees=True).as_matrix())
    hand = [i for i, n in enumerate(names) if n.startswith(("finger", "metacarpal")) and n.endswith(".R")]
    w = rig.weights.numpy()
    faces = [f for f in rig.faces if w[list(f)][:, hand].sum(1).max() > 0.5]
    q0, q1 = _face_quality(rig, local, faces), _face_quality(v2, local, faces)
    bad0 = np.mean((q0 < 0.3) | (q0 > 2.5))
    bad1 = np.mean((q1 < 0.3) | (q1 > 2.5))
    assert bad1 <= bad0 + 0.01, (bad0, bad1)


def test_weights_vary_smoothly_across_mesh_edges(rigs):
    rig, v2, _ = rigs
    names = list(rig.bone_names)
    chain = [i for i, n in enumerate(names) if n.startswith(("finger", "metacarpal"))]
    edges = set()
    for f in rig.faces:
        for a, b in zip(f, f[1:] + f[:1]):
            edges.add((min(a, b), max(a, b)))
    e = np.array(sorted(edges))
    w0, w1 = rig.weights.numpy()[:, chain], v2.weights.numpy()[:, chain]
    involved = (w1[e[:, 0]].sum(1) + w1[e[:, 1]].sum(1)) > 0
    jump0 = np.abs(w0[e[:, 0]] - w0[e[:, 1]]).max(1)[involved]
    jump1 = np.abs(w1[e[:, 0]] - w1[e[:, 1]]).max(1)[involved]
    assert np.percentile(jump1, 99) <= max(np.percentile(jump0, 99) * 1.25, 0.2), (np.percentile(jump0, 99),
                                                                                   np.percentile(jump1, 99))


def test_rc0_avatar_closure_and_pins_are_untouched():
    import sys
    for p in (str(ROOT), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import rc_translate
    assert rc_translate.avatar_code_digest() == "5ea19db370026a160479e92528543e839eb7f0bc209c30fe402c85fc5cb6ce64"
    pins = json.loads((ROOT / "configs" / "rc0" / "candidate_v4_code_pins.json").read_text())
    files = pins.get("files", pins)
    bad = [f for f, h in files.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
    assert len(files) == 177 and not bad
    for f in files:
        assert not f.startswith(("signtranslator/avatar_v2/", "signtranslator/hand_transfer/"))


def test_thumb_relations_are_invariant_and_mirror():
    from signtranslator.avatar_v2.thumb_targets import PAIRS, relations_from_points
    rng = np.random.default_rng(5)
    h = rng.normal(0, .4, (9, 21, 3))
    h[:, 9] = h[:, 0] + [0., 1., 0.]
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    r1 = relations_from_points(h)
    assert r1.shape == (9, 3 * len(PAIRS))
    assert np.allclose(r1, relations_from_points(2.2 * h @ q.T + 1.), atol=1e-9)
    mirrored = h * [-1., 1., 1.]                                      # a left hand: the mirror image
    assert np.allclose(relations_from_points(mirrored, "Left"), r1, atol=1e-9)


def test_web_smoothing_keeps_a_partition_and_is_deterministic(rigs):
    import avatar_v2_build as B
    from signtranslator.avatar_v2.hand_rig import smooth_web
    rig, _, _ = rigs
    cfg = B.config()
    w0 = rig.weights.numpy()
    a = smooth_web(rig, w0, "Right", cfg.web_bones, cfg.web_threshold, 3)
    b = smooth_web(rig, w0, "Right", cfg.web_bones, cfg.web_threshold, 3)
    assert np.array_equal(a, b) and (a >= 0).all() and np.allclose(a.sum(1), 1., atol=1e-12)
    names = list(rig.bone_names)
    ids = [names.index(f"{x}.R") for x in cfg.web_bones]
    outside = w0[:, ids].sum(1) <= cfg.web_threshold
    assert np.array_equal(a[outside], w0[outside])                    # only the web region changes
    assert np.array_equal(smooth_web(rig, w0, "Right", cfg.web_bones, cfg.web_threshold, 0), w0)


def test_fresh_prerequisite_draw_reproduces_and_avoids_every_used_clip(tmp_path, monkeypatch):
    import avatar_v2_render_transfer as R
    import fingerspelling_render_transfer as T
    monkeypatch.setattr(R, "FRESH_FILE", tmp_path / "draw.json")
    R.cmd_draw(type("A", (), {"n": 40})())
    made = json.loads((tmp_path / "draw.json").read_text())
    committed = json.loads((ROOT / "reports" / "avatar_v2_render_prereq_fresh_draw.json").read_text())
    assert made == committed
    T.configure("v2")
    gate = json.loads(T.SELECTION_FILE.read_text())["gate"]
    used = {it["video_name"] for it in gate[:100]}
    assert not used & {it["video_name"] for it in made["items"]} and len(made["items"]) == 40
