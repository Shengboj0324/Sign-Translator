"""Wrist composition research: summarise ``read_round2.py`` (report only; one draw, D20, nothing decided).

Per form, paired against the base on the same sentences: raw wrist speed (pooled, left, right; clip means) relative to the base and
projected onto the RC0 v5 ledger level; v1 likelihood margin over the blank at the form's own length; sentence-specific margin (own
minus deranged reference); recogniser v2 spotting (own-word recall, and own minus next-sentence recall as the declared guard reads
it). 2,000 sentence resamples, ``numpy.random.default_rng(0)``. Writes one JSON (refuses to overwrite)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from analyse import LEDGER, SPAN, speed

B = 2000


def ci(v):
    return [round(float(np.nanpercentile(v, 2.5)), 4), round(float(np.nanpercentile(v, 97.5)), 4)]


def main(out: Path, parts: list[Path]) -> int:
    if out.exists():
        raise SystemExit(f"{out} exists")
    rows = sorted((r for p in parts for r in json.loads(p.read_text())["rows"]), key=lambda r: r["clip"])
    n = len(rows)
    idx = np.random.default_rng(0).integers(0, n, size=(B, n))
    forms = list(rows[0]["ll"])
    res = dict(kind="wrist-comp-round2-summary", sentences=n, forms={})
    mb = np.array([r["ll"]["base"][0] - r["ll"]["base"][2] for r in rows])
    sb = np.array([r["ll"]["base"][0] - r["ll"]["base"][1] for r in rows])
    spot_ok = np.array([r["spot"]["base"]["own"]["recall"] is not None for r in rows])
    ob = np.array([r["spot"]["base"]["own"]["recall"] or 0. for r in rows])
    gb = ob - np.array([r["spot"]["base"]["other"]["recall"] or 0. for r in rows])
    for f in forms:
        x = {}
        x["length_vs_base"] = round(float(np.mean([r["lengths"][f] / r["frames"] for r in rows])), 4)
        for side in ("pooled", "left", "right"):
            v = np.array([speed(r["wrist_raw"][f], side) for r in rows])
            b0 = np.array([speed(r["wrist_raw"]["base"], side) for r in rows])
            rel = np.nanmean(v) / np.nanmean(b0)
            rr = np.nanmean(v[idx], 1) / np.nanmean(b0[idx], 1)
            x[side] = dict(level=round(float(np.nanmean(v)), 4), rel=round(float(rel), 4), rel_ci=ci(rr),
                           projected=round(float(LEDGER[side] * rel), 4), projected_inside=bool(SPAN[side][0] <= LEDGER[side] * rel <= SPAN[side][1]))
        m = np.array([r["ll"][f][0] - r["ll"][f][2] for r in rows]) - mb
        s = np.array([r["ll"][f][0] - r["ll"][f][1] for r in rows]) - sb
        o = np.array([r["spot"][f]["own"]["recall"] or 0. for r in rows]) - ob
        g = np.array([(r["spot"][f]["own"]["recall"] or 0.) - (r["spot"][f]["other"]["recall"] or 0.) for r in rows]) - gb
        x["margin_vs_base"] = round(float(m.mean()), 4)
        x["margin_vs_base_ci"] = ci(m[idx].mean(1))
        x["specific_vs_base"] = round(float(s.mean()), 4)
        x["specific_vs_base_ci"] = ci(s[idx].mean(1))
        x["spot_own_vs_base"] = round(float(o[spot_ok].mean()), 4)
        x["spot_guard_vs_base"] = round(float(g[spot_ok].mean()), 4)
        x["spot_guard_vs_base_ci"] = ci(np.array([g[spot_ok][j].mean() for j in np.random.default_rng(0).integers(0, spot_ok.sum(), size=(B, spot_ok.sum()))]))
        res["forms"][f] = x
    data = json.dumps(res, indent=1).encode()
    with open(out, "xb") as fh:
        fh.write(data)
    print(out, hashlib.sha256(data).hexdigest())
    for f, x in res["forms"].items():
        print(f, x["length_vs_base"], {s: (x[s]["rel"], x[s]["projected"]) for s in ("pooled", "left", "right")},
              "margin", x["margin_vs_base"], x["margin_vs_base_ci"], "spec", x["specific_vs_base"], x["specific_vs_base_ci"],
              "spot", x["spot_guard_vs_base"], x["spot_guard_vs_base_ci"])
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main(Path(sys.argv[1]), [Path(x) for x in sys.argv[2:]]))
