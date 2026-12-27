"""Part of the L1 v3 silence diagnosis (reports/fingerspelling_l1_v3_silence_diagnosis.md); paths point at the scratch work dir of 2026-12-27."""
"""v3 readings of TRAINING person 03ad's FSboard clips re-encoded at lower resolution / padded into a landscape canvas
(clean extraction). Training-side material only."""
import sys, json, io, glob, collections
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
import numpy as np, torch
import fingerspelling_l1 as L1, fingerspelling_l1_v3 as V3
from signtranslator.data_engineering import fingerspelling_features as FF
from signtranslator.models import fingerspelling_ctc as M
V = Path(sys.argv[1])
store = L1.r2_store()
ck = torch.load(io.BytesIO(store.get("training-runs/fingerspelling-l1-v3/runs/l1v3-a/checkpoints/epoch-106.pt")), map_location="cpu", weights_only=False)
model = M.FingerspellingCTC(M.CTCConfig(**ck["config"])).eval(); model.load_state_dict(ck["model"])
v2 = V3.load_v2_checkpoint(store, "cpu")
meta = {m["clipFilename"][:-4]: m["phrase"] for m in json.load(open(sys.argv[2]))}
by = collections.defaultdict(list)
for p in sorted(glob.glob(str(V / "hol" / "*.npz"))):
    var, base = Path(p).stem.split("__", 1)
    z = np.load(p)
    pose, left, right = FF.from_holistic_array(z["holistic"].astype(np.float32))
    w, h = (int(v) for v in z["size"])
    t = np.asarray(z["times"], dtype=np.float64)
    fps = float(1 / np.median(np.diff(t)))
    c = FF.canonical_v2(pose, left, right, w, h)
    x, _ = FF.features_v2(pose, left, right, w, h, fps, times=t, lowpass_hz=12.0)
    by[var].append((x, meta[base], float(c["hand_scale"]), float(c["present"].mean())))
res = {}
for var, rows in sorted(by.items()):
    xs, refs = [r[0] for r in rows], [L1.letters_only(r[1]) for r in rows]
    out = {}
    for tag, m in (("v3", model), ("v2", v2)):
        hy = [L1.letters_only(h) for h in V3.read_features(m, xs, "cpu")]
        out[tag] = dict(cer=round(M.cer(refs, hy), 3), empty_share=round(float(np.mean([len(h) == 0 for h in hy])), 3),
                        letters_per_clip=round(float(np.mean([len(h) for h in hy])), 2))
    res[var] = dict(clips=len(rows), hand_px_median=round(float(np.median([r[2] for r in rows])), 1),
                    presence=round(float(np.median([r[3] for r in rows])), 3), **out)
    print(var, json.dumps(res[var]), flush=True)
json.dump(res, open(sys.argv[3], "w"), indent=1)
