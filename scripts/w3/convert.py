# W3 converter + per-clip measures over D20. Local only: reads the scratch copies fetched by fetch.py (hash-checked),
# writes states and per-clip rows under scratch w3/. Usage: convert.py SHARD SHARDS [N]
import sys, os, json, hashlib
import numpy as np
REPO = os.environ.get("W3_REPO", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [REPO, REPO + "/scripts"]
from pathlib import Path
from signtranslator.pose.multichannel import MultichannelMotion
from signtranslator.data_engineering import signavatars as SA
import hand_motion_compare as H

W = os.environ.get("W3_DIR", "/private/tmp/claude-501/s/211360666117/scratchpad/w3/")  # local scratch; never R2
W1 = "/private/tmp/claude-501/s/211360666117/scratchpad/w1/data/h2s/"
MODEL_SHA = "376021446ddc86e99acacd795182bbef903e61d33b76b9d8b359c2b0865bd992"
VARIANTS = {"fingers": dict(stream="smplx", wrist=False), "fingers_unsmoothed": dict(stream="unsmooth_smplx", wrist=False),
            "fingers_wrist": dict(stream="smplx", wrist=True)}
LAGS = range(-3, 4)


def d20():
    recs = json.load(open(W1 + "d20.json"))["records"]
    assert all(r["signer_component"] in ("c01", "c03", "c05") for r in recs) and len(recs) == 500
    return recs


def bends_of(state, side):
    values, mask = H.hand_channel(state, side, False)
    whole = mask.all(axis=1)
    b = H.bends(H.matrices(values, mask), False)
    b[~whole] = np.nan
    return b                                   # (T, 15) radians, NaN where the hand is not whole


def corr(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 12:
        return None
    a, b = a[ok], b[ok]
    if a.std() < 1e-9 or b.std() < 1e-9:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def pair_measures(x, y):
    """x, y (T, 15) bends on the same frames. Per-joint temporal r (mean over joints), mean abs diff (deg), the
    clip-average handshape r across the 15 joints, frames used."""
    ok = np.isfinite(x).all(1) & np.isfinite(y).all(1)
    if ok.sum() < 12:
        return None
    rs = [corr(x[ok, j], y[ok, j]) for j in range(15)]
    rs = [r for r in rs if r is not None]
    mx, my = x[ok].mean(0), y[ok].mean(0)
    return dict(r=float(np.mean(rs)) if rs else None, mad_deg=float(np.degrees(np.abs(x[ok] - y[ok]).mean())),
                shape_r=corr(mx, my), frames=int(ok.sum()), mean_x_deg=float(np.degrees(mx.mean())),
                mean_y_deg=float(np.degrees(my.mean())))


def lag_curve(x, y):
    """Pooled per-joint correlation of x[t] with y[t + lag], z-scored within joint; peak lag > 0 means y trails x."""
    out = {}
    for lag in LAGS:
        a, b = (x[:len(x) - lag], y[lag:]) if lag >= 0 else (x[-lag:], y[:len(y) + lag])
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        if ok.sum() < 12:
            return None
        aa, bb = a[ok] - a[ok].mean(0), b[ok] - b[ok].mean(0)
        den = np.sqrt((aa ** 2).sum(0) * (bb ** 2).sum(0))
        good = den > 1e-12
        out[lag] = float(((aa * bb).sum(0)[good] / den[good]).mean())
    return out


def speed(b, fps):
    d = np.abs(np.diff(b, axis=0))
    ok = np.isfinite(d).all(1)
    return float(np.degrees(d[ok].mean()) * fps) if ok.any() else None


def swapped(clip):
    from dataclasses import replace
    def sw(a):
        a = a.copy()
        left, right = a[:, 66:111].copy(), a[:, 111:156].copy()
        a[:, 66:111], a[:, 111:156] = right, left
        return a
    return replace(clip, smplx=sw(clip.smplx), unsmooth_smplx=sw(clip.unsmooth_smplx))


def reprojection(clip, model):
    """Median px between our FK of the unsmoothed fit and SignAvatars' own projection (pred_2d), per hand: 21 points
    (pred_2d 64-84 left, 85-105 right, OpenPose hand order = MediaPipe order)."""
    if clip.pred_2d is None or clip.pred_2d.shape[1] != 106:
        return None
    co = np.concatenate((clip.smplx[:, 159:169], clip.smplx[:, 169:179]), 1)
    pos, _, tips = SA.forward(model, SA.full_pose(clip.unsmooth_smplx, model), co)
    out = {}
    for side, k0 in (("Left", 64), ("Right", 85)):
        P = SA.hand_points(pos, tips, side) + clip.smplx[:, None, 179:182]
        uv = clip.focal[:, None] * P[..., :2] / P[..., 2:3] + clip.princpt[:, None]
        e = np.linalg.norm(uv - clip.pred_2d[:, k0:k0 + 21], axis=-1)
        out[side] = dict(median=float(np.median(e)), p90=float(np.percentile(e, 90)), tips=float(np.median(e[:, [4, 8, 12, 16, 20]])))
    return out


def main():
    shard, shards = int(sys.argv[1]), int(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    model = SA.SmplxHandModel.from_npz(Path(W + "smplx/SMPLX_NEUTRAL.npz"), expected_sha256=MODEL_SHA)
    sa_index = json.load(open(W + "raw/sa/index.json"))
    st_index = json.load(open(W + "raw/states_index.json"))
    for v in VARIANTS:
        os.makedirs(W + f"states/{v}", exist_ok=True)
    os.makedirs(W + "out/rows", exist_ok=True)
    recs = d20()[:n]
    rows = open(W + f"out/rows/{shard:02d}.jsonl", "w")
    for i, r in enumerate(recs):
        if i % shards != shard:
            continue
        sign = r["sign"]
        row = dict(sign=sign, group=r["signer_component"])
        mono = MultichannelMotion.load(Path(W + f"raw/mono/{sign}.npz"), expected_sha256=st_index[sign]["mono"]["sha256"])
        tv = MultichannelMotion.load(Path(W + f"raw/tv/{sign}.npz"), expected_sha256=st_index[sign]["tv"]["sha256"])
        raw = open(W + f"raw/sa/{sign}.pkl.bin", "rb").read()
        clip = SA.read_clip(raw, expected_sha256=sa_index[sign]["sha256"])
        T = len(mono.timestamps)
        fps = (T - 1) / (mono.timestamps[-1] - mono.timestamps[0])
        row.update(frames=T, sa_rows=len(clip.frame_index), fps=round(float(fps), 3),
                   contiguous=bool(np.array_equal(clip.frame_index, np.arange(len(clip.frame_index)))),
                   sa_left_flag=float(clip.left_valid.mean()), sa_right_flag=float(clip.right_valid.mean()))
        try:
            states = {v: SA.signavatars_state(mono, clip, model, **kw) for v, kw in VARIANTS.items()}
        except ValueError as error:
            row["refused"] = str(error)
            rows.write(json.dumps(row) + "\n"); rows.flush()
            continue
        shas = {}
        for v, (s, rep) in states.items():
            dst = Path(W + f"states/{v}/{sign}.npz")
            if dst.exists():
                dst.unlink()
            shas[v] = s.save(dst)
            if v == "fingers":
                row["report"] = rep
            elif v == "fingers_wrist":
                row["wrist_frames"] = {k: rep[k] for k in rep if k.endswith("wrist_frames")}
        row["state_sha256"] = shas
        # two-view frames on the monocular clock (exact timestamps)
        k = np.searchsorted(mono.timestamps, tv.timestamps)
        k = np.clip(k, 0, T - 1)
        exact = np.abs(mono.timestamps[k] - tv.timestamps) < 1e-6
        row["tv_frames"], row["tv_exact"] = len(tv.timestamps), bool(exact.all())
        k = k[exact]
        tv_idx = np.flatnonzero(exact)
        from dataclasses import replace as _replace
        flat = _replace(model, hands_mean={k: np.zeros(45) for k in model.hands_mean})
        row["reprojection"] = dict(verified=reprojection(clip, model), swapped=reprojection(swapped(clip), model), no_mean=reprojection(clip, flat))
        alt = dict(no_mean=SA.signavatars_state(mono, clip, flat)[0], swapped=SA.signavatars_state(mono, swapped(clip), model)[0])
        meas = {}
        for side in ("Left", "Right"):
            other = "Right" if side == "Left" else "Left"
            b = {v: bends_of(states[v][0], side) for v in ("fingers", "fingers_unsmoothed")}
            bm, bt_full = bends_of(mono, side), bends_of(tv, side)
            bt = np.full((T, 15), np.nan); bt[k] = bt_full[tv_idx]
            bt_other = np.full((T, 15), np.nan); bt_other[k] = bends_of(tv, other)[tv_idx]
            # the hand-mean convention check: SignAvatars without the hand mean (flat_hand_mean=True reading)
            m = dict(sa_tv=pair_measures(b["fingers"], bt), sa_mono=pair_measures(b["fingers"], bm),
                     mono_tv=pair_measures(bm, bt), sau_tv=pair_measures(b["fingers_unsmoothed"], bt),
                     sau_mono=pair_measures(b["fingers_unsmoothed"], bm),
                     sa_tv_swapped=pair_measures(b["fingers"], bt_other),
                     nomean_tv=pair_measures(bends_of(alt["no_mean"], side), bt),
                     swapblocks_tv=pair_measures(bends_of(alt["swapped"], side), bt),
                     lag_sa_mono=lag_curve(b["fingers_unsmoothed"], bm), lag_sa_tv=lag_curve(b["fingers_unsmoothed"], bt),
                     lag_mono_tv=lag_curve(bm, bt),
                     speed=dict(sa=speed(b["fingers"], fps), sau=speed(b["fingers_unsmoothed"], fps), mono=speed(bm, fps), tv=speed(bt, fps)),
                     whole=dict(sa=int(np.isfinite(b["fingers"]).all(1).sum()), mono=int(np.isfinite(bm).all(1).sum()), tv=int(np.isfinite(bt).all(1).sum())))
            meas[side] = m
            np.savez_compressed(W + f"out/bends_{sign}_{side}.npz", sa=b["fingers"].astype(np.float32), sau=b["fingers_unsmoothed"].astype(np.float32),
                                mono=bm.astype(np.float32), tv=bt.astype(np.float32))
        row["measures"] = meas
        rows.write(json.dumps(row) + "\n"); rows.flush()
        print(i, sign, "ok", flush=True)


if __name__ == "__main__":
    main()
