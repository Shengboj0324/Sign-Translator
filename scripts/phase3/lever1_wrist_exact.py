"""Lever 1 wrist (report only): the @predicted material of every A5 draw re-rendered at each length model's frames
(rebuild_a5.py, the run's own render call), wrist speed (raw pooled, compositional_baseline.motion_rows) as the mean over
clips over real's mean on the same clips (stored per clip), mean over the 8 draws, per arm. Real-signer span 0.859-1.546.
Writes out/lever1_wrist_exact.json.
"""
from __future__ import annotations

import json

import numpy as np

from common import ARMS, DATA, DRAWS, OUT, write_json


def f(v):
    return np.array([np.nan if x is None else x for x in v], float)


def main():
    out = dict(span_raw_pooled=[.859, 1.546], arms={})
    for arm in ARMS:
        per = {}
        for d in DRAWS:
            j = json.loads((OUT / f"rebuild-draw{d}-{arm}.json").read_text())
            sh = {c["clip"]: c for c in json.loads((DATA / f"draw{d}-attempt1-{arm}-shard0.json").read_text())["clips"]}
            rows = [r for r in j["rows"] if not r.get("empty")]
            real = f([sh[r["clip"]]["motion"]["real"]["wrist_speed"] for r in rows])
            R = np.nanmean(real)
            per.setdefault("current_predicted", []).append(np.nanmean(f([r["wrist_pred"] for r in rows])) / R)
            per.setdefault("true_length_stored", []).append(np.nanmean(f([r["wrist_true"] for r in rows])) / R)
            for k in rows[0]["lever1"]:
                per.setdefault(k, []).append(np.nanmean(f([r["lever1"][k]["wrist"] for r in rows])) / R)
            per.setdefault("_real_abs", []).append(R)
        out["arms"][arm] = {k: dict(mean=float(np.mean(v)), per_draw=[float(x) for x in v]) for k, v in per.items()}
    write_json("lever1_wrist_exact.json", out)


if __name__ == "__main__":
    main()
