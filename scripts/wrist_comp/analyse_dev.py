"""Summarise ``read_dev.py`` (second development set; report only). Per form against the base (RC0 v5), paired per draw and caption:
- wrist: each raw reading's mean (clip means per draw, then the mean over draws), the ratio to the base, its two-way interval (draws x
  videos, ``modality_read.resamples``/``twoway`` on the per-caption differences, 2,000 resamples, seed 0) and the per-draw ratios;
- with reads: v1 margin over the own-length blank, sentence-specific margin, spotting (own minus partner recall), each with its two-way
  interval and the planning inputs the power model needs (per-caption SD within a draw, per-draw SD, the within-video share);
- lengths.
Writes one JSON (refuses to overwrite)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]

from analyse import LEDGER, SPAN, speed  # noqa: E402

BOOT = 2000
SIDES = ("pooled", "left", "right")


def matrix(rows, draws, ids, f):
    """(draws x captions) array of f(row), NaN where missing."""
    pos = {d: k for k, d in enumerate(draws)}
    col = {i: k for k, i in enumerate(ids)}
    M_ = np.full((len(draws), len(ids)), np.nan)
    for r in rows:
        v = f(r)
        M_[pos[r["draw"]], col[r["i"]]] = np.nan if v is None else v
    return M_


def components(D, videos):
    """Planning inputs of a (draws x captions) difference: within-draw per-caption SD, per-draw SD of the means, and the within-video
    share of the caption variance (one-way ANOVA on the caption means over draws)."""
    sd = float(np.nanmean(np.nanstd(D, axis=1, ddof=1)))
    draw_sd = float(np.nanstd(np.nanmean(D, axis=1), ddof=1)) if D.shape[0] > 1 else float("nan")
    x = np.nanmean(D, axis=0)
    v = np.asarray(videos)
    groups = [x[v == g] for g in np.unique(v)]
    k = np.mean([len(g) for g in groups])
    msb = np.sum([len(g) * (g.mean() - x.mean()) ** 2 for g in groups]) / (len(groups) - 1)
    msw = np.sum([((g - g.mean()) ** 2).sum() for g in groups]) / (len(x) - len(groups))
    s2b = max((msb - msw) / k, 0.)
    rho = s2b / (s2b + msw) if s2b + msw > 0 else 0.
    return dict(sd=round(sd, 5), draw_sd=round(draw_sd, 5), rho=round(float(rho), 3))


def main(out: Path, parts: list[Path]) -> int:
    import modality_read as M
    if out.exists():
        raise SystemExit(f"{out} exists")
    rows, forms, reads = [], None, True
    for p in parts:
        d = json.loads(p.read_text())
        rows += d["rows"]
        forms = forms or list(d["forms"])
        reads = reads and not d["motion_only"]
        if not all(c[2] for c in d["checks"]):
            raise SystemExit(f"{p}: a base check failed")
    draws = sorted({r["draw"] for r in rows})
    ids = sorted({r["i"] for r in rows})
    vid = {r["i"]: r["video"] for r in rows}
    videos = [vid[i] for i in ids]
    rs = M.resamples(len(draws), videos, BOOT, seed=0)
    res = dict(kind="wrist-dev-summary", draws=draws, captions=len(ids), videos=len(set(videos)), reads=reads, forms={})
    base_lev = {}
    for s in SIDES:
        B = matrix(rows, draws, ids, lambda r, s=s: speed(r["wrist_raw"]["base"], s))
        base_lev[s] = float(np.nanmean(np.nanmean(B, axis=1)))
    res["base_level"] = {s: round(v, 4) for s, v in base_lev.items()}
    res["base_level_note"] = ("RC0 v5 on these 600 captions; the v5 ledger's level (1.623 / 1.697 / 1.549) is R+P+L on all 2,216 "
                              "captions of the same set at 32 draws")
    for f in forms:
        x = {}
        L = matrix(rows, draws, ids, lambda r, f=f: r["lengths"][f] / r["lengths"]["base"])
        x["length_vs_base"] = round(float(np.nanmean(L)), 4)
        x["identical_to_base"] = round(float(np.mean([r["same_as_base"].get(f, True) for r in rows])), 4) if f != "base" else 1.
        for s in SIDES:
            A = matrix(rows, draws, ids, lambda r, f=f, s=s: speed(r["wrist_raw"][f], s))
            B = matrix(rows, draws, ids, lambda r, s=s: speed(r["wrist_raw"]["base"], s))
            per_draw = np.nanmean(A, axis=1) / np.nanmean(B, axis=1)
            tw = M.twoway(A - B, rs, level=.025)
            rel = float(np.nanmean(np.nanmean(A, axis=1)) / base_lev[s])
            x[s] = dict(level=round(float(np.nanmean(np.nanmean(A, axis=1))), 4), rel=round(rel, 4),
                        rel_per_draw=[round(float(v), 4) for v in per_draw], rel_draw_sd=round(float(np.std(per_draw, ddof=1)), 4),
                        diff=tw["difference"], diff_ci=tw["ci95"], projected_not_ledger=round(LEDGER[s] * rel, 4),
                        projected_inside=bool(SPAN[s][0] <= LEDGER[s] * rel <= SPAN[s][1]),
                        dev_level_inside_by=round(SPAN[s][1] - float(np.nanmean(np.nanmean(A, axis=1))), 4))
        if reads and f != "base":
            g = {}
            g["margin"] = matrix(rows, draws, ids, lambda r, f=f: (r["ll"][f][0] - r["ll"][f][2]) - (r["ll"]["base"][0] - r["ll"]["base"][2]))
            g["specific"] = matrix(rows, draws, ids, lambda r, f=f: (r["ll"][f][0] - r["ll"][f][1]) - (r["ll"]["base"][0] - r["ll"]["base"][1]))

            def spot(r, f=f):
                a, b = r["spot"][f], r["spot"]["base"]
                if a["own"] is None or b["own"] is None:
                    return None
                return (a["own"] - (a["other"] or 0.)) - (b["own"] - (b["other"] or 0.))
            g["spotting"] = matrix(rows, draws, ids, spot)
            for k, D in g.items():
                tw = M.twoway(D, rs, level=.025)
                x[k] = dict(diff=tw["difference"], lower_adjusted=tw["lower_adjusted"], ci95=tw["ci95"], se=tw["se"],
                            per_draw=tw["per_draw"], **components(D, videos))
        res["forms"][f] = x
    data = json.dumps(res, indent=1).encode()
    with open(out, "xb") as fh:
        fh.write(data)
    print(out, hashlib.sha256(data).hexdigest())
    for f, x in res["forms"].items():
        line = f"{f:10s} len {x['length_vs_base']:.3f} " + " ".join(f"{s} {x[s]['rel']:.3f}±{x[s]['rel_draw_sd']:.3f}" for s in SIDES)
        if "margin" in x:
            line += " | " + " ".join(f"{k} {x[k]['diff']:+.4f} [{x[k]['ci95'][0]:+.4f},{x[k]['ci95'][1]:+.4f}]" for k in ("margin", "specific", "spotting"))
        print(line)
    print("base level", res["base_level"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), [Path(x) for x in sys.argv[2:]]))
