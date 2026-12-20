# Timing of the monocular body against SignAvatars: forearm direction velocity, SignAvatars FK vs the stored monocular
# body rotations, lags -3..3 with a sub-frame parabola; and the wrist option's agreement with monocular and two-view
# wrists (geodesic angle between stored LeftHand/RightHand rotations). Usage: wristlag.py [N]
import sys, os, json
import numpy as np, torch
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [REPO, REPO + "/scripts"]
from pathlib import Path
from signtranslator.pose.multichannel import MultichannelMotion
from signtranslator.pose.rotations import rotation_6d_to_matrix
from signtranslator.data_engineering import signavatars as SA
from signtranslator.data_engineering.video_landmarks import Y_UP
W = os.environ.get("W3_DIR", "/private/tmp/claude-501/s/211360666117/scratchpad/w3/")  # local scratch; never R2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert import d20, MODEL_SHA
n = int(sys.argv[1]) if len(sys.argv) > 1 else 120
model = SA.SmplxHandModel.from_npz(Path(W + "smplx/SMPLX_NEUTRAL.npz"), expected_sha256=MODEL_SHA)
sa_index = json.load(open(W + "raw/sa/index.json")); st = json.load(open(W + "raw/states_index.json"))
rows = [json.loads(l) for f in sorted(os.listdir(W + "out/rows")) for l in open(W + "out/rows/" + f)]
shas = {r["sign"]: r["state_sha256"] for r in rows}
REST = {"Left": np.array([1., 0, 0]), "Right": np.array([-1., 0, 0])}
curves, angles = [], {"wrist_vs_mono": [], "wrist_vs_tv": [], "mono_vs_tv": []}


def mats(ch, label):
    k = ch.labels.index(label)
    v = np.where(ch.valid[:, k, None], ch.values[:, k], [1., 0, 0, 0, 1., 0])
    return rotation_6d_to_matrix(torch.from_numpy(np.ascontiguousarray(v, dtype=np.float64))).numpy(), ch.valid[:, k]


def geodesic(a, b):
    c = (np.trace(np.swapaxes(a, -1, -2) @ b, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


for r in d20()[::max(1, 500 // n)][:n]:
    s = r["sign"]
    mono = MultichannelMotion.load(Path(W + f"raw/mono/{s}.npz"), expected_sha256=st[s]["mono"]["sha256"])
    tv = MultichannelMotion.load(Path(W + f"raw/tv/{s}.npz"), expected_sha256=st[s]["tv"]["sha256"])
    wr = MultichannelMotion.load(Path(W + f"states/fingers_wrist/{s}.npz"), expected_sha256=shas[s]["fingers_wrist"])
    clip = SA.read_clip(open(W + f"raw/sa/{s}.pkl.bin", "rb").read(), expected_sha256=sa_index[s]["sha256"])
    co = np.concatenate((clip.smplx[:, 159:169], clip.smplx[:, 169:179]), 1)
    pos, _, _ = SA.forward(model, SA.full_pose(clip.unsmooth_smplx, model), co)
    pos = pos @ Y_UP.T
    T = len(mono.timestamps)
    k = np.searchsorted(mono.timestamps, tv.timestamps)
    for side, (e, w) in (("Left", (18, 20)), ("Right", (19, 21))):
        a = pos[:, w] - pos[:, e]; a /= np.linalg.norm(a, axis=1, keepdims=True)
        fw, ok = SA._body_world(mono.channels["body"], f"{side}Forearm")
        b = fw @ REST[side]
        va, vb = np.diff(a, axis=0), np.diff(b, axis=0)
        okv = ok[1:] & ok[:-1]
        c = {}
        for lag in range(-3, 4):
            x, y, m = (va[:len(va) - lag], vb[lag:], okv[lag:]) if lag >= 0 else (va[-lag:], vb[:len(vb) + lag], okv[:len(okv) + lag])
            if m.sum() < 12:
                c = None; break
            x, y = x[m] - x[m].mean(0), y[m] - y[m].mean(0)
            c[lag] = float((x * y).sum() / np.sqrt((x ** 2).sum() * (y ** 2).sum()))
        if c:
            curves.append(c)
        Rw, okw = mats(wr.channels["body"], f"{side}Hand")
        Rm, okm = mats(mono.channels["body"], f"{side}Hand")
        Rt, okt = mats(tv.channels["body"], f"{side}Hand")
        both = okw & okm
        if both.sum():
            angles["wrist_vs_mono"].append(float(np.median(geodesic(Rw[both], Rm[both]))))
        Rw_t, okw_t = Rw[k], okw[k]
        bt = okw_t & okt
        if bt.sum():
            angles["wrist_vs_tv"].append(float(np.median(geodesic(Rw_t[bt], Rt[bt]))))
        mt = okm[k] & okt
        if mt.sum():
            angles["mono_vs_tv"].append(float(np.median(geodesic(Rm[k][mt], Rt[mt]))))
mean = {l: float(np.mean([c[l] for c in curves])) for l in range(-3, 4)}
best = max(mean, key=mean.get)
y0, y1, y2 = mean[best - 1], mean[best], mean[best + 1]
out = dict(clips=n, hands=len(curves), forearm_velocity_curve={k: round(v, 4) for k, v in mean.items()}, peak=best,
           subframe_peak=round(best + .5 * (y0 - y2) / (y0 - 2 * y1 + y2), 3),
           note="x = SignAvatars unsmoothed forearm direction velocity, y = monocular; positive lag means monocular trails",
           wrist_median_geodesic_deg={k: dict(median=round(float(np.median(v)), 1), n=len(v)) for k, v in angles.items()})
json.dump(out, open(W + "out/wristlag.json", "w"), indent=1)
print(json.dumps(out, indent=1))
