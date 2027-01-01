# DEVELOPMENT instrument check (no person data): avatar_v3_flat_hand_check.py ARMS(today,v3p,v3,v3m) WORK_DIR -> WORK_DIR/result.json
"""Flat palm-forward hand, fingers up, on today and v3, selfie camera; MediaPipe vs rig pivots (dev diagnostic)."""
import sys, json, numpy as np, shutil
sys.path.insert(0,'.'); sys.path.insert(0,'scripts')
from pathlib import Path
import fingerspelling_render_transfer as T
from fingerspelling_render import project_selfie
from avatar_v3_render_transfer import V3Avatar, cameras
from signtranslator.avatar_render.retarget_check import state_from_points
from signtranslator.avatar_render.motion_quality import forward_kinematics
from signtranslator.data_engineering.video_landmarks import R_ELBOW, R_SHOULDER, R_WRIST
W = Path(sys.argv[2]); shutil.rmtree(W, ignore_errors=True); W.mkdir(parents=True)
def flat_state(rest_fn, rig, frames=20):
    world, visible, hands = rest_fn(rig)
    world = world.copy(); sh = world[0, R_SHOULDER]
    up = np.linalg.norm(world[0, R_ELBOW] - sh); fo = np.linalg.norm(world[0, R_WRIST] - world[0, R_ELBOW])
    world[0, R_ELBOW] = sh + [0.35 * up, -0.75 * up, 0.55 * up]
    world[0, R_WRIST] = world[0, R_ELBOW] + [0., fo, 0.15 * fo]
    pts, f = hands["Right"]; rel = pts[0] - pts[0, 0]
    distal = rel[9] / np.linalg.norm(rel[9]); radial = rel[5] - rel[17]; radial -= radial @ distal * distal; radial /= np.linalg.norm(radial)
    volar = np.cross(radial, distal)                       # right hand
    src = np.stack((distal, volar, np.cross(distal, volar)), 1)
    dst = np.stack((np.array([0., 1., 0.]), np.array([0., 0., 1.]), np.cross([0., 1., 0.], [0., 0., 1.])), 1)
    hands = dict(hands); hands["Right"] = ((rel @ (dst @ src.T).T + world[0, R_WRIST])[None], f)
    rep = lambda a: np.repeat(a, frames, 0)
    return state_from_points(np.arange(frames) / 30., rep(world), rep(visible), {k: (rep(p), np.repeat(q, frames)) for k, (p, q) in hands.items()}, sample_id="flat")
cams = cameras(); res = {}
from signtranslator.avatar_render.retarget import rest_landmarks as mh_rest
from signtranslator.avatar_v3.retarget import rest_landmarks as v3_rest
import sys as _s
ARMS = {"today": lambda: T.Avatar(), "v3p": lambda: V3Avatar("off", "package"), "v3": lambda: V3Avatar("off", "skin"), "v3m": lambda: V3Avatar("off", "skin_mcp")}
for arm, av, rest_fn in [(a, ARMS[a](), mh_rest if a == "today" else v3_rest) for a in _s.argv[1].split(",")]:
    st = flat_state(rest_fn, av.rig)
    m, _ = av.motion(st)
    d = W / arm
    times = np.asarray(st.timestamps)
    av.render(m, cams[arm], d, Path("/Applications/Blender.app/Contents/MacOS/Blender"), times)
    T.extract([d / "render.mp4"], d / "hol", workers=1)
    p, l, r, w, h, t = T.hol_arrays(sorted((d / "hol").glob("*.npz"))[0])
    g = forward_kinematics(av.rig, m.local_rotations)
    joints = av.hand_points(g, "Right") if arm == "today" else av.hand_points(g, "Right")   # v3: mesh tips
    o = project_selfie(joints, cams[arm])
    best = None
    for hand in (np.asarray(l), np.asarray(r)):
        ok = np.isfinite(hand[:, :, :2]).all(axis=(1, 2))
        if ok.any():
            e = np.median(np.linalg.norm(hand[ok][:, :, :2] * [w, h] - o[ok], axis=-1), 0)
            if best is None or e[0] < best[0][0]: best = (e, ok.mean(), hand[ok][:, :, :2] * [w, h], o[ok])
    e, pres, ext, oo = best
    scale = np.median(np.linalg.norm(oo[:, 9] - oo[:, 0], axis=-1))
    # signed offset along the finger (towards the tip positive) of MP's PIP/DIP/tip vs the rig's
    along = {}
    for k, (b, c) in enumerate(((5, 8), (9, 12), (13, 16), (17, 20))):
        ax = oo[:, c] - oo[:, b]; ax /= np.linalg.norm(ax, axis=-1, keepdims=True)
        along[["index", "middle", "ring", "pinky"][k]] = [float(np.median(((ext[:, j] - oo[:, j]) * ax).sum(-1)) / scale) for j in (b + 1, b + 2, c)]
    res[arm] = dict(presence=float(pres), err_hand_units=(e / scale).round(3).tolist(), along_finger_pip_dip_tip=along)
    print(arm, json.dumps(res[arm]))
json.dump(res, open(W / "result.json", "w"), indent=1)
