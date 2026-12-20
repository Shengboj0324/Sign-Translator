# W2(a) step 2: per-frame view-invariant finger quantities for both views of each D20 clip, from the raw landmarks of
# extract_pair.py, through the pipeline's own solver (canonical_from_landmarks) and hand_motion_compare.py's functions.
# Usage: features.py SHARD SHARDS [--verify N]. Writes feat/<sign>.npz and data/feat_rows/<shard>.jsonl.
import sys, os, io, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
from signtranslator.data_engineering.video_landmarks import ClipLandmarks, canonical_from_landmarks, L_WRIST, R_WRIST, L_SHOULDER, R_SHOULDER
import hand_motion_compare as H
from evaluate_text_to_motion import at_rate

FILTERS = (("raw", None), ("6hz", 6.), ("3hz", 3.))

def load_clip(path):
    z = np.load(path, allow_pickle=False)
    T = len(z["times"])
    size = tuple(int(x) for x in z["image_size"])
    clip = ClipLandmarks(times=z["times"].astype(np.float64), pose_world=z["pose_world"].astype(np.float64),
                         pose_visibility=z["pose_visibility"].astype(np.float64), pose_image=z["pose_image"].astype(np.float64),
                         pose_found=z["pose_found"].astype(bool), hands_world=z["hands_world"].astype(np.float64),
                         hands_image=z["hands_image"].astype(np.float64), hands_found=z["hands_found"].astype(bool),
                         blendshapes=np.zeros((T, 0)), blendshape_names=(), face_matrix=np.tile(np.eye(4), (T, 1, 1)),
                         face_found=np.zeros(T, bool), roi=True, image_size=size if size != (0, 0) else None)
    return clip, z

def state_of(clip, sign):
    s, _ = canonical_from_landmarks(clip, sample_id=sign, source_id="how2sign_video_estimate", source_sha256="0" * 64,
                                    clock_id="x", inference_method="w2a")
    return s

def spread(R):
    az = []
    for f in range(1, 5):
        d = R[:, 3 * f, :, 1]
        az.append(np.arctan2(d[:, 0], d[:, 1]))
    return np.stack([np.abs(a - c) for a, c in zip(az[:-1], az[1:])], -1)

def per_hand(s, side):
    values, mask = H.hand_channel(s, side, False)
    whole = mask.all(axis=1)
    out = {"whole": whole}
    for name, hz in FILTERS:
        v = values if hz is None else (H.lowpassed(values, mask, hz) if whole.sum() >= 2 else values)
        R = H.matrices(v, mask)
        b = H.bends(R, False); b[~whole] = np.nan
        sp = spread(R); sp[~whole] = np.nan
        w = H.log_steps(R); ok = whole[:-1] & whole[1:]; w[~ok] = np.nan
        out[f"bend_{name}"] = b.astype(np.float32)
        out[f"spread_{name}"] = sp.astype(np.float32)
        out[f"step_{name}"] = w.astype(np.float32)
    row = H.hand_row(values, mask, side, False)
    return out, row

def main():
    shard, shards = int(sys.argv[1]), int(sys.argv[2])
    verify = int(sys.argv[sys.argv.index("--verify") + 1]) if "--verify" in sys.argv else 0
    os.makedirs(W2 + "feat", exist_ok=True); os.makedirs(W2 + "data/feat_rows", exist_ok=True)
    c = s3() if verify else None
    log = open(W2 + f"data/feat_rows/{shard:02d}.jsonl", "a")
    for i, r in enumerate(d20()):
        if i % shards != shard:
            continue
        sign = r["sign"]; side_name = sign.replace("-rgb_front", "-rgb_side")
        fp, sp_ = W2 + f"data/raw/front/{sign}.npz", W2 + f"data/raw/side/{side_name}.npz"
        if not (os.path.exists(fp) and os.path.exists(sp_)) or os.path.exists(W2 + f"feat/{sign}.npz"):
            continue
        row = dict(sign=sign, signer=r["signer_component"])
        arrays = {}
        states = {}
        for view, p in (("front", fp), ("side", sp_)):
            clip, z = load_clip(p)
            st = state_of(clip, sign)
            if view == "front" and verify and i // shards < verify:
                stored = np.load(io.BytesIO(c.get_object(Bucket=bucket(), Key=FRONT_STATES + sign + ".npz")["Body"].read()), allow_pickle=False)
                row["verify_from_file"] = {ch: float(np.abs(st.channels[ch].values - stored[f"{ch}.values"]).max()) for ch in ("left_hand", "right_hand")}
            st = at_rate(st, H.FPS)
            states[view] = st
            row[f"{view}_frames"] = int(len(st.timestamps))
            # wrist heights (y up, hip-centred metres) and side depth of each wrist/shoulder (MediaPipe z: smaller = nearer the camera)
            pw = clip.pose_world
            ok = clip.pose_found
            arrays[f"{view}_pose_found"] = ok
            arrays[f"{view}_wrist_y"] = np.where(ok[:, None], -pw[:, [L_WRIST, R_WRIST], 1], np.nan).astype(np.float32)
            arrays[f"{view}_wrist_z"] = np.where(ok[:, None], pw[:, [L_WRIST, R_WRIST], 2], np.nan).astype(np.float32)
            arrays[f"{view}_shoulder_z"] = np.where(ok[:, None], pw[:, [L_SHOULDER, R_SHOULDER], 2], np.nan).astype(np.float32)
            arrays[f"{view}_times"] = clip.times
            for side in ("Left", "Right"):
                feats, hrow = per_hand(st, side)
                for k, v in feats.items():
                    arrays[f"{view}_{side}_{k}"] = v
                row[f"{view}_{side}"] = hrow
        travel = {sd: H.arm_travel(states["front"], sd, False) for sd in ("Left", "Right")}
        rows_front = {sd: row["front_" + sd] for sd in ("Left", "Right")}
        row["dominant_front"] = H.dominant_of(rows_front, travel)
        row["travel_front"] = travel
        np.savez_compressed(W2 + f"feat/{sign}.npz", **arrays)
        log.write(json.dumps(row) + "\n"); log.flush()

if __name__ == "__main__":
    main()
