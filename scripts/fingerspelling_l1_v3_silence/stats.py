"""Part of the L1 v3 silence diagnosis (reports/fingerspelling_l1_v3_silence_diagnosis.md); paths point at the scratch work dir of 2026-12-27."""
"""Landmark-only statistics per dataset (no model reading): presence, hand scale vs face, wrist position vs face,
fps, duration, visible span, wrist speed, shape jitter, face found; and feature z-scores vs the v3 normaliser."""
import sys, json, io, hashlib
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
import numpy as np
import fingerspelling_l1 as L1, fingerspelling_l1_v3 as V3
from signtranslator.data_engineering import fingerspelling_features as FF, fsboard as FSB

store = L1.r2_store()
sets = V3.sets_manifest()
rng = np.random.default_rng(0)


def clip_stats(pose, left, right, w, h, times):
    pose, left, right = (np.asarray(a, dtype=np.float32) for a in (pose, left, right))
    t = len(pose)
    fps = float(1 / np.median(np.diff(times))) if times is not None and len(times) > 1 else 30.
    c = FF.canonical_v2(pose, left, right, w, h)
    face_found = FF.face_reference(FF._pixels(pose[:, :9], w, h))[1] is not None
    has = c["present"]
    idx = np.flatnonzero(has)
    span = (idx[-1] - idx[0] + 1) if len(idx) else 0
    wr = c["wrist"][has]
    sp = None
    if has.sum() > 3:
        d = np.linalg.norm(np.diff(c["wrist"], axis=0), axis=1)[has[1:] & has[:-1]]
        sp = float(np.median(d) * fps) if len(d) else None
    shape = c["hand"]
    st = np.linalg.norm(np.diff(shape, axis=0), axis=-1).mean(-1)[has[1:] & has[:-1]] if has.sum() > 3 else []
    x, _ = FF.features_v2(pose, left, right, w, h, fps, times=times, lowpass_hz=12.0)
    return dict(frames=t, fps=fps, seconds=t / fps, presence=float(has.mean()), span_s=span / fps,
                visible_s=float(has.sum() / fps), face_found=face_found,
                face_px_over_height=float(c["face_width"] / h), hand_over_face=float(c["hand_scale"] / c["face_width"]),
                wrist_x=float(np.median(wr[:, 0])) if len(wr) else None, wrist_y=float(np.median(wr[:, 1])) if len(wr) else None,
                wrist_speed_face_per_s=sp, shape_step=float(np.median(st) * fps / 30) if len(st) else None,
                image_aspect=float(w / h)), x


def from_shards(payloads, limit, kinds=None, study=None):
    out = []
    for b in payloads:
        sh = FSB.CachedShard.from_bytes(b)
        idx = list(range(len(sh.index["clips"])))
        rng.shuffle(idx)
        for i in idx:
            rec = sh.index["clips"][i]
            if kinds is not None and rec["video_name"].split(":")[-2] not in kinds:
                continue
            _, pose, left, right = sh.clip(i)
            out.append((pose, left, right, rec["width"], rec["height"], sh.times(i)))
            if len(out) >= limit:
                return out
    return out


def from_holistic(keys, limit):
    out = []
    for k in keys[:limit]:
        z = np.load(io.BytesIO(store.get(k)))
        h = z["holistic"].astype(np.float32)
        pose, left, right = FF.from_holistic_array(h)
        w, hh = (int(v) for v in z["size"])
        out.append((pose, left, right, w, hh, np.asarray(z["times"], dtype=np.float64)))
    return out


comp = sorted(k for k in store.list("acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/cache-v1/aslfs2023/train/") if k.endswith(".npz"))
g0 = sorted(k for k in store.list("acquisition/2026-10-17-v1/derived/fsboard-v1-g0video-holistic-v1/") if k.endswith(".npz"))
datasets = {
    "positives_competition_swapped": from_shards([store.get(k) for k in comp[:2]], 400),
    "neg_aslc_train_swapped": from_shards(V3.load_set(store, "aslc_train/swap", sets)[:3], 300, kinds=("whole",)),
    "neg_h2s_c02_swapped": from_shards(V3.load_set(store, "h2s_train_c02/swap", sets)[:2], 200),
    "g0_fsboard_clean_reads_fine": from_holistic(g0, 150),
    "gx_citation_clean": from_shards([store.get(sets["gx"]["key"])], 93),
    "fleurs_clean": from_shards([store.get(V2K) for V2K in ["acquisition/2026-10-17-v1/fleurs-asl-v1/derived/fingerspelling-gate-v1/sentences.npz"]], 300),
    "g5_asllrp_spans": from_shards([store.get(L1.G5_KEY)], 300),
    "flores2m_clean": from_shards([store.get(sets["flores2m"]["key"])], 224),
}
ck = __import__("torch").load(io.BytesIO(store.get("training-runs/fingerspelling-l1-v3/runs/l1v3-a/checkpoints/epoch-106.pt")), map_location="cpu", weights_only=False)
mean, std = ck["model"]["mean"].numpy(), ck["model"]["std"].numpy()
sl = FF.feature_slices_v2(21)
report = {}
for name, clips in datasets.items():
    rows, zs = [], []
    for c in clips:
        r, x = clip_stats(*c)
        rows.append(r)
        pres = x[:, sl["present"]][:, 0] > 0
        if pres.any():
            z = (x[pres] - mean) / std
            zs.append(dict(hand=float(np.mean(np.abs(z[:, sl["hand"]]) > 4)), wrist=float(np.mean(np.abs(z[:, sl["wrist"]]) > 4)),
                           wrist_z_mean=np.mean(z[:, sl["wrist"]], axis=0).tolist(),
                           hand_vel=float(np.mean(np.abs(z[:, sl["hand_velocity"]]) > 4))))
    def med(k):
        v = [r[k] for r in rows if r[k] is not None]
        return [round(float(np.percentile(v, q)), 3) for q in (25, 50, 75)] if v else None
    report[name] = dict(clips=len(rows), **{k: med(k) for k in ("fps", "seconds", "presence", "span_s", "visible_s",
        "face_px_over_height", "hand_over_face", "wrist_x", "wrist_y", "wrist_speed_face_per_s", "shape_step", "image_aspect")},
        face_found_share=float(np.mean([r["face_found"] for r in rows])),
        share_frames_z_gt4=dict(hand=float(np.mean([z["hand"] for z in zs])) if zs else None,
                                wrist=float(np.mean([z["wrist"] for z in zs])) if zs else None,
                                hand_velocity=float(np.mean([z["hand_vel"] for z in zs])) if zs else None),
        wrist_z_mean=np.mean([z["wrist_z_mean"] for z in zs], axis=0).round(2).tolist() if zs else None)
    print(name, json.dumps(report[name]), flush=True)
json.dump(dict(normaliser_wrist_mean=mean[sl["wrist"]].tolist(), normaliser_wrist_std=std[sl["wrist"]].tolist(), datasets=report),
          open(sys.argv[1], "w"), indent=1)
