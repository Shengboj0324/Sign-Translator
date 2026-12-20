# W3 conventions check on one clip (default 1mrUTikYY-c_0-11, D20): our SMPL-X forward kinematics of SignAvatars against
# its own projected keypoints (pred_2d), per hand-block assignment, hand-mean convention, PCA or full, and stream.
# Also derives the fingertip vertices from the skinning weights and compares them with the smplx package ids.
import sys, numpy as np
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from signtranslator.data_engineering import safe_pickle as S
W = os.environ.get("W3_DIR", "/private/tmp/claude-501/s/211360666117/scratchpad/w3/")  # local scratch; never R2
z = np.load(W + "smplx/SMPLX_NEUTRAL.npz", allow_pickle=False)
parents = z["kintree_table"][0].astype(int); parents[0] = -1
vt = z["v_template"].astype(np.float64); Wt = z["weights"].astype(np.float64)
J = z["J_regressor"].astype(np.float64) @ vt
# derived fingertips: vertices skinned mostly to each distal joint, farthest along the distal bone
distal = {"L": dict(index=27, middle=30, pinky=33, ring=36, thumb=39), "R": dict(index=42, middle=45, pinky=48, ring=51, thumb=54)}
recalled = dict(L=dict(thumb=5361, index=4933, middle=5058, ring=5169, pinky=5286), R=dict(thumb=8079, index=7669, middle=7794, ring=7905, pinky=8022))
tips = {}
for s in "LR":
    for fname, j in distal[s].items():
        bone = J[j] - J[parents[j]]; bone /= np.linalg.norm(bone)
        cand = np.flatnonzero(Wt.argmax(1) == j)
        proj = (vt[cand] - J[j]) @ bone
        v = int(cand[proj.argmax()])
        tips[(s, fname)] = v
        print(s, fname, "derived", v, "recalled", recalled[s][fname], "dist mm", round(1000 * float(np.linalg.norm(vt[v] - vt[recalled[s][fname]])), 1))

def rodrigues(aa):
    th = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = aa / np.maximum(th, 1e-12)
    K = np.zeros(aa.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * K @ K

posedirs = z["posedirs"].astype(np.float64)
def forward(full, verts):
    R = rodrigues(full); T = len(R)
    G = np.zeros((T, 55, 4, 4)); G[..., 3, 3] = 1
    for j in range(55):
        p = parents[j]
        L = np.zeros((T, 4, 4)); L[:, :3, :3] = R[:, j]; L[:, 3, 3] = 1; L[:, :3, 3] = J[j] - (J[p] if p >= 0 else 0)
        G[:, j] = L if p < 0 else G[:, p] @ L
    joints = G[:, :, :3, 3]
    feat = (R[:, 1:] - np.eye(3)).reshape(T, -1)
    vp = vt[verts][None] + np.einsum("vcp,tp->tvc", posedirs[verts], feat)
    Gr = G.copy(); Gr[:, :, :3, 3] -= np.einsum("tjab,jb->tja", G[:, :, :3, :3], J)
    A = np.einsum("vj,tjab->tvab", Wt[verts], Gr)
    v = np.einsum("tvab,tvb->tva", A[..., :3, :3], vp) + A[..., :3, 3]
    return joints, v

OP = ["thumb", "index", "middle", "ring", "pinky"]   # OpenPose finger order
def hand21(joints, v, s):
    base = 25 if s == "L" else 40
    order = dict(index=0, middle=1, pinky=2, ring=3, thumb=4)
    pts = [joints[:, 20 if s == "L" else 21]]
    for k, fname in enumerate(OP):
        b = base + 3 * order[fname]
        pts += [joints[:, b], joints[:, b + 1], joints[:, b + 2], v[:, 5 * (s == "R") + k]]
    return np.stack(pts, 1)

verts = [tips[("L", f)] for f in OP] + [tips[("R", f)] for f in OP]
signs = sys.argv[1:] or ["1mrUTikYY-c_0-11-rgb_front"]
for sign in signs:
    d = S.load(open(W + f"raw/sa/{sign}.pkl.bin", "rb").read())
    for stream in ("smplx", "unsmooth_smplx"):
        x = d[stream].astype(np.float64); T = len(x)
        transl = d["smplx"][:, 179:182].astype(np.float64)
        for assign in ("A:66=L", "B:66=R"):
            for mean in ("none", "add"):
                for pca in (False, True):
                    b1, b2 = x[:, 66:111], x[:, 111:156]
                    lh, rh = (b1, b2) if assign.startswith("A") else (b2, b1)
                    if pca:
                        lh, rh = lh @ z["hands_componentsl"], rh @ z["hands_componentsr"]
                    if mean == "add":
                        lh, rh = lh + z["hands_meanl"], rh + z["hands_meanr"]
                    full = np.zeros((T, 55, 3))
                    full[:, 0] = x[:, 0:3]; full[:, 1:22] = x[:, 3:66].reshape(T, 21, 3); full[:, 22] = x[:, 156:159]
                    full[:, 25:40] = lh.reshape(T, 15, 3); full[:, 40:55] = rh.reshape(T, 15, 3)
                    joints, v = forward(full, verts)
                    out = []
                    for s, k0 in (("L", 64), ("R", 85)):
                        P = hand21(joints, v, s) + transl[:, None]
                        uv = d["focal"][:, None] * P[..., :2] / P[..., 2:3] + d["princpt"][:, None]
                        e_pred = np.linalg.norm(uv - d["pred_2d"][:, k0:k0 + 21], axis=-1)
                        e_det = np.linalg.norm(uv - d["2d"][:, k0:k0 + 21, :2], axis=-1)
                        out.append(f"{s}: pred {np.median(e_pred):6.2f} (wrist {np.median(e_pred[:, 0]):5.2f}, tips {np.median(e_pred[:, [4, 8, 12, 16, 20]]):6.2f}) det {np.median(e_det):6.2f}")
                    print(sign[:22], stream[:8], assign, f"mean={mean:4s} pca={pca!s:5s}", " | ".join(out))
