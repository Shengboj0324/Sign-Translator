"""Part of the L1 v3 silence diagnosis (reports/fingerspelling_l1_v3_silence_diagnosis.md); paths point at the scratch work dir of 2026-12-27."""
"""Landmark-only: does the slot choice pick the signing hand? Both-hands-visible share, and on frames with both hands
visible, the share where the CHOSEN hand is the higher one (fingerspelling hand is raised) and the more articulated."""
import sys, json, io
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
import numpy as np
import fingerspelling_l1 as L1, fingerspelling_l1_v3 as V3
from signtranslator.data_engineering import fingerspelling_features as FF, fsboard as FSB
store = L1.r2_store(); sets = V3.sets_manifest()


def stats(payloads, limit):
    rows = []
    for b in payloads:
        sh = FSB.CachedShard.from_bytes(b)
        for i, rec in enumerate(sh.index["clips"]):
            _, pose, left, right = sh.clip(i)
            left, right = np.asarray(left, np.float32), np.asarray(right, np.float32)
            slot = FF.dominant_slot_v2(left, right)
            ch, ot = (left, right) if slot == "left" else (right, left)
            pc, po = FF.present(ch), FF.present(ot)
            both = pc & po
            higher = float(np.mean(ch[both, 0, 1] < ot[both, 0, 1])) if both.sum() >= 5 else None
            rows.append(dict(both=float(both.mean()), chosen_pres=float(pc.mean()), other_pres=float(po.mean()), higher=higher,
                             art_chosen=FF.articulation(ch), art_other=FF.articulation(ot)))
            if len(rows) >= limit:
                return rows
    return rows

comp = sorted(k for k in store.list("acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/cache-v1/aslfs2023/train/") if k.endswith(".npz"))
src = {"TRAIN_pos": [store.get(comp[8])], "gx": [store.get(sets["gx"]["key"])],
       "fleurs": [store.get("acquisition/2026-10-17-v1/fleurs-asl-v1/derived/fingerspelling-gate-v1/sentences.npz")],
       "g5": [store.get(L1.G5_KEY)], "flores2m": [store.get(sets["flores2m"]["key"])]}
out = {}
for n, p in src.items():
    r = stats(p, 400)
    h = [x["higher"] for x in r if x["higher"] is not None]
    out[n] = dict(clips=len(r), both_visible_share=round(float(np.mean([x["both"] for x in r])), 3),
                  chosen_presence=round(float(np.mean([x["chosen_pres"] for x in r])), 3), other_presence=round(float(np.mean([x["other_pres"] for x in r])), 3),
                  clips_with_both=len(h), chosen_is_higher_share=round(float(np.mean(h)), 3) if h else None,
                  clips_chosen_lower_most_frames=int(sum(1 for x in h if x < 0.5)),
                  articulation_chosen_median=round(float(np.median([x["art_chosen"] for x in r])), 3),
                  articulation_other_median=round(float(np.nanmedian([x["art_other"] for x in r])), 3))
    print(n, json.dumps(out[n]), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
