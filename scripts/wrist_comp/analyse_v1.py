"""Wrist composition research: summarise ``read_v1.py`` and ``spot.py`` (report only; one draw, D20, nothing decided).

Per form, paired against the base (RC0 v5 rebuilt) on the same sentences: v1's likelihood margin over the blank at the form's own
length (per-token log-likelihood of the own reference minus the blank's), the sentence-specific margin (own minus deranged
reference), and recogniser v2's own-word recall. Intervals: 2,000 sentence resamples, ``numpy.random.default_rng(0)``.
Writes one JSON (refuses to overwrite)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

B = 2000
BLANK = {"final_lengthen": "blank_final"}


def ci(v):
    return [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]


def main(out: Path, v1_parts: list[Path], spot_parts: list[Path]) -> int:
    if out.exists():
        raise SystemExit(f"{out} exists")
    rows = sorted((r for p in v1_parts for r in json.loads(p.read_text())["rows"]), key=lambda r: r["clip"])
    n = len(rows)
    idx = np.random.default_rng(0).integers(0, n, size=(B, n))
    forms = [f for f in rows[0]["ll"] if not f.startswith("blank")]
    margin = {f: np.array([r["ll"][f][0] - r["ll"][BLANK.get(f, "blank")][0] for r in rows]) for f in forms}
    spec = {f: np.array([r["ll"][f][0] - r["ll"][f][1] for r in rows]) for f in forms}
    res = dict(kind="wrist-comp-v1-summary", sentences=n, forms={})
    for f in forms:
        d = margin[f] - margin["base"]
        s = spec[f] - spec["base"]
        res["forms"][f] = dict(margin=round(float(margin[f].mean()), 4), margin_ci=ci(margin[f][idx].mean(1)),
                               margin_vs_base=round(float(d.mean()), 4), margin_vs_base_ci=ci(d[idx].mean(1)),
                               specific=round(float(spec[f].mean()), 4), specific_vs_base=round(float(s.mean()), 4),
                               specific_vs_base_ci=ci(s[idx].mean(1)))
    res["blank_final_minus_blank"] = round(float(np.mean([r["ll"]["blank_final"][0] - r["ll"]["blank"][0] for r in rows])), 4)
    if spot_parts:
        srows = sorted((r for p in spot_parts for r in json.loads(p.read_text())["rows"]), key=lambda r: r["clip"])
        srows = [r for r in srows if r["spot"]["base"]["recall"] is not None]
        m = len(srows)
        jdx = np.random.default_rng(0).integers(0, m, size=(B, m))
        res["spotting"] = dict(sentences=m, forms={})
        for f in srows[0]["spot"]:
            v = np.array([r["spot"][f]["recall"] for r in srows], float)
            d = v - np.array([r["spot"]["base"]["recall"] for r in srows], float)
            res["spotting"]["forms"][f] = dict(recall=round(float(v.mean()), 4), vs_base=round(float(d.mean()), 4), vs_base_ci=ci(d[jdx].mean(1)))
    data = json.dumps(res, indent=1).encode()
    with open(out, "xb") as fh:
        fh.write(data)
    print(out, hashlib.sha256(data).hexdigest())
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    k = a.index("--spot") if "--spot" in a else len(a)
    raise SystemExit(main(Path(a[0]), [Path(x) for x in a[1:k]], [Path(x) for x in a[k + 1:]]))
