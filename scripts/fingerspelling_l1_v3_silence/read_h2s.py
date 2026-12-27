"""Part of the L1 v3 silence diagnosis (reports/fingerspelling_l1_v3_silence_diagnosis.md); paths point at the scratch work dir of 2026-12-27."""
"""v2 vs v3 on How2Sign c02 (training-side signers) sentences extracted clean: with capitalised names (likely
fingerspelled, unlabelled) vs without. Emission rates and name-term CER against a cross-sentence chance pairing."""
import sys, json, io, glob
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
import numpy as np, torch
import fingerspelling_l1 as L1, fingerspelling_l1_v2 as V2, fingerspelling_l1_v3 as V3
from signtranslator.data_engineering import fingerspelling_features as FF
from signtranslator.models import fingerspelling_ctc as M
D = Path(sys.argv[1])
store = L1.r2_store()
ck = torch.load(io.BytesIO(store.get("training-runs/fingerspelling-l1-v3/runs/l1v3-a/checkpoints/epoch-106.pt")), map_location="cpu", weights_only=False)
v3 = M.FingerspellingCTC(M.CTCConfig(**ck["config"])).eval(); v3.load_state_dict(ck["model"])
v2 = V3.load_v2_checkpoint(store, "cpu")
meta = {m["sentence"]: m for m in json.load(open(D / "meta.json"))}
xs, ms, secs = [], [], []
for p in sorted(glob.glob(str(D / "hol" / "*.npz"))):
    z = np.load(p); pose, left, right = FF.from_holistic_array(z["holistic"].astype(np.float32))
    w, h = (int(v) for v in z["size"]); t = np.asarray(z["times"], dtype=np.float64)
    x, _ = FF.features_v2(pose, left, right, w, h, float(1 / np.median(np.diff(t))), times=t, lowpass_hz=12.0)
    xs.append(x); ms.append(meta[Path(p).stem]); secs.append(float(t[-1] - t[0]))
res = {}
for tag, m in (("v2", v2), ("v3", v3)):
    hy = [L1.letters_only(r) for r in V3.read_features(m, xs, "cpu")]
    out = {}
    for grp, sel in (("named", [k for k, q in enumerate(ms) if q["named"]]), ("plain", [k for k, q in enumerate(ms) if not q["named"]])):
        let = [len(hy[k]) for k in sel]
        out[grp] = dict(sentences=len(sel), letters_per_s=round(sum(let) / sum(secs[k] for k in sel), 3),
                        share_emitting=round(float(np.mean([n > 0 for n in let])), 3))
    named = [k for k, q in enumerate(ms) if q["named"]]
    e = n = ce = cn = 0
    for i, k in enumerate(named):
        terms = [x.lower() for x in ms[k]["names"]]
        a, b = V2.term_errors(terms, hy[k]); e += a; n += b
        j = named[(i + 1) % len(named)]
        a, b = V2.term_errors(terms, hy[j]); ce += a; cn += b
    out["name_term_cer"] = round(e / max(1, n), 3); out["name_term_cer_chance"] = round(ce / max(1, cn), 3)
    res[tag] = out
    print(tag, json.dumps(out), flush=True)
json.dump(res, open(D / "read.json", "w"), indent=1)
