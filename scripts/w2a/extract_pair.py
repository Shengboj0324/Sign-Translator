# W2(a) step 1: MediaPipe (the project's front-view extractor, same models, same options) on D20 front and side clips.
# Usage: extract_pair.py SHARD SHARDS.  Writes data/raw/{front,side}/<sign>.npz (float32, every ClipLandmarks field)
# and data/log/<shard>.jsonl. Videos are fetched by ranged reads of the zip members, checked against the
# acquisition manifest's SHA-256, written to vid/<shard>/ and deleted after use.
import sys, os, io, json, time, hashlib, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from pathlib import Path
import numpy as np
from signtranslator.data_engineering.video_landmarks import (extract_clip, verify_models, canonical_from_landmarks,
                                                             inference_method, L_SHOULDER, R_SHOULDER)
import xclip

shard, shards = int(sys.argv[1]), int(sys.argv[2])
models = verify_models(Path(os.path.expanduser("~/.sign-translator-ops/models")))
recs = [r for i, r in enumerate(d20()) if i % shards == shard]
mem = members()
zips = {v: open_zip(v) for v in ("front", "side")}
c = s3(); B = bucket()
for v in ("front", "side"):
    os.makedirs(W2 + f"data/raw/{v}", exist_ok=True)
os.makedirs(W2 + "data/log", exist_ok=True)
vid = W2 + f"vid/{shard}"; os.makedirs(vid, exist_ok=True)
FIELDS = ("times", "pose_world", "pose_visibility", "pose_image", "pose_found", "hands_world", "hands_image", "hands_found", "face_found")

def save(clip, path, **extra):
    arrays = {k: np.asarray(getattr(clip, k)) for k in FIELDS}
    arrays = {k: (a.astype(np.float32) if a.dtype.kind == "f" and k != "times" else a) for k, a in arrays.items()}
    arrays["image_size"] = np.array(clip.image_size if clip.image_size else (0, 0))
    for k, a in extra.items():
        arrays[k] = np.asarray(a)
    np.savez_compressed(path, **arrays)

def shoulder_px(clip):
    size = np.array(clip.image_size, float)
    px = clip.pose_image * size
    s = np.linalg.norm(px[:, L_SHOULDER] - px[:, R_SHOULDER], axis=1)
    s[~clip.pose_found] = np.nan
    return s

log = open(W2 + f"data/log/{shard:02d}.jsonl", "a")
for r in recs:
    sign = r["sign"]; side_name = sign.replace("-rgb_front", "-rgb_side")
    if os.path.exists(W2 + f"data/raw/side/{side_name}.npz"):
        continue
    row = dict(sign=sign, signer=r["signer_component"])
    t0 = time.time()
    paths = {}
    for v, n in (("front", sign), ("side", side_name)):
        b = zips[v].read(mem[v][n]["name"])
        sha = hashlib.sha256(b).hexdigest()
        assert sha == mem[v][n]["sha256"], (v, n)
        row[f"{v}_sha256"] = sha
        paths[v] = Path(vid) / f"{v}.mp4"; paths[v].write_bytes(b)
    # the front bytes must be the ones the stored front state was made from
    payload = c.get_object(Bucket=B, Key=FRONT_STATES + sign + ".npz")["Body"].read()
    stored = np.load(io.BytesIO(payload), allow_pickle=False)
    meta = json.loads(str(stored["metadata"]))
    row["front_bytes_match_stored_state"] = meta["channels"]["right_hand"]["source_sha256"] == row["front_sha256"]
    front = extract_clip(paths["front"], models, roi=True, hand_scale=.9)
    sh = shoulder_px(front)
    fill = np.nanmedian(sh) if np.isfinite(sh).any() else 200.
    side_px = .9 * np.where(np.isfinite(sh), sh, fill)
    side = xclip.extract_clip(paths["side"], models, roi=True, hand_scale=.9, hand_side_px=side_px)
    # reproduction of the stored front state from this run (same solver and options as extract_video_states.py)
    state, rep = canonical_from_landmarks(front, sample_id=sign, source_id="how2sign_video_estimate", source_sha256=row["front_sha256"],
                                          clock_id="x", inference_method=inference_method())
    for ch in ("left_hand", "right_hand"):
        a, va = state.channels[ch].values, state.channels[ch].valid
        b, vb = stored[f"{ch}.values"], stored[f"{ch}.valid"]
        row[f"repro_{ch}"] = dict(frames=[int(len(a)), int(len(b))], valid_equal=float((va == vb).mean()) if va.shape == vb.shape else None,
                                  max_abs=float(np.abs(a - b)[va & vb].max()) if va.shape == vb.shape and (va & vb).any() else None,
                                  median_abs=float(np.median(np.abs(a - b)[va & vb])) if va.shape == vb.shape and (va & vb).any() else None)
    row["times_equal"] = bool(len(front.times) == len(side.times) and np.allclose(front.times, side.times))
    row["frames"] = [int(len(front.times)), int(len(side.times))]
    row["side_crop_px_median"] = float(np.median(side_px))
    save(front, W2 + f"data/raw/front/{sign}.npz", shoulder_px=sh)
    save(side, W2 + f"data/raw/side/{side_name}.npz", hand_side_px=side_px)
    for p in paths.values():
        p.unlink()
    row["seconds"] = round(time.time() - t0, 1)
    log.write(json.dumps(row) + "\n"); log.flush()
    print(json.dumps(row), flush=True)
os.rmdir(vid)
