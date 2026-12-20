# Hand box size (px) per view from stored Sapiens keypoints, 20 seeded D20 clips: does the side view see hands at the front's pixel size?
import sys, os, io, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
HAND21 = {"Left": (62, 45, 44, 43, 42, 49, 48, 47, 46, 53, 52, 51, 50, 57, 56, 55, 54, 61, 60, 59, 58),
          "Right": (41, 24, 23, 22, 21, 28, 27, 26, 25, 32, 31, 30, 29, 36, 35, 34, 33, 40, 39, 38, 37)}
c = s3(); B = bucket(); A = "acquisition/2026-10-17-v1/derived/full-v1/"
rows = []
for r in random.Random(2).sample(d20(), 20):
    row = {"sign": r["sign"]}
    for v in ("front", "side"):
        name = r["sign"].replace("-rgb_front", f"-rgb_{v}")
        z = np.load(io.BytesIO(c.get_object(Bucket=B, Key=A + f"how2sign-sapiens-{v}-v1/keypoints/{name}.npz")["Body"].read()), allow_pickle=False)
        P = z["points"].astype(float); C = z["confidence"].astype(float)
        row[f"{v}_frames"] = len(P)
        row[f"{v}_shoulder_px"] = float(np.median(np.linalg.norm(P[:, 5] - P[:, 6], axis=1)))
        for s in ("Left", "Right"):
            ix = list(HAND21[s]); ok = (C[:, ix] >= .3).all(1); xy = P[:, ix]
            size = np.maximum(np.ptp(xy[..., 0], 1), np.ptp(xy[..., 1], 1))
            row[f"{v}_{s}_box"] = float(np.median(size[ok])) if ok.any() else None
            row[f"{v}_{s}_ok"] = float(ok.mean())
    rows.append(row); print(json.dumps({k: (round(x, 2) if isinstance(x, float) else x) for k, x in row.items()}), flush=True)
json.dump(rows, open(W2 + "data/sapiens_boxes.json", "w"), indent=1)
