"""Wrist composition research, step 3: summarise ``decompose.py``'s rows (report only; no instrument, nothing decided).

Speeds follow ``keypoint_statistics.wrist_speed``: per clip, path over valid steps x 24 (pooled: both wrists' steps together), then
the mean over clips. Intervals: 2,000 resamples of sentences, ``numpy.random.default_rng(0)``, 2.5-97.5 percentiles; differences
are paired on the same sentences. Writes one JSON (refuses to overwrite).
"""
from __future__ import annotations

import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

FPS = 24.
SIDES = ("left", "right")
READ = ("pooled", "left", "right")
SPAN = dict(pooled=(0.85933, 1.54568), left=(0.90985, 1.61506), right=(0.79564, 1.60822))       # w5_variant_verdict.SPAN (raw)
LEDGER = dict(pooled=1.623013, left=1.697168, right=1.548859)                                     # wrist_drift_ledger_v5 latest
DELTA = dict(pooled=0.01716, left=0.01763, right=0.02031)                                         # the project-wide guard's delta
B = 2000


def speed(x, side):
    if side == "pooled":
        n = x["left"][1] + x["right"][1]
        return (x["left"][0] + x["right"][0]) * FPS / n if n else np.nan
    return x[side][0] * FPS / x[side][1] if x[side][1] else np.nan


def boot_mean(v, idx):
    v = np.asarray(v, float)
    return np.nanmean(v[idx], axis=1)


def ci(vals):
    return [round(float(np.nanpercentile(vals, 2.5)), 4), round(float(np.nanpercentile(vals, 97.5)), 4)]


def main(out_path: Path, parts: list[Path]) -> int:
    if out_path.exists():
        raise SystemExit(f"{out_path} exists")
    rows = []
    for p in parts:
        rows += [r for r in json.loads(p.read_text())["rows"] if not r.get("empty")]
    rows.sort(key=lambda r: r["clip"])
    rows = [r for r in rows if "real" in r]
    n = len(rows)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(B, n))
    out = dict(kind="wrist-comp-analysis", sentences=n, checks=dict(
        checked=sum("check_equal" in r for r in rows), equal=sum(bool(r.get("check_equal")) for r in rows),
        generated_words=sum(s == "generated_here" for r in rows for s in r["sources"])))

    # ---- levels -------------------------------------------------------------------------------------------------------------------
    lev = {}
    for rate in ("raw", "3hz"):
        for side in READ:
            real = np.array([speed(r["real"][rate], side) for r in rows])
            base = np.array([speed(r["variants"]["base"][rate], side) for r in rows])
            rb, bb = boot_mean(real, idx), boot_mean(base, idx)
            lev[f"{rate}/{side}"] = dict(real=round(float(np.nanmean(real)), 4), real_ci=ci(rb), base=round(float(np.nanmean(base)), 4),
                                        base_ci=ci(bb), ratio=round(float(np.nanmean(base) / np.nanmean(real)), 4), ratio_ci=ci(bb / rb))
    out["levels"] = lev
    out["length"] = dict(base_over_real=round(float(np.mean([r["frames"] / r["ref_frames"] for r in rows])), 4),
                         base_over_official=round(float(np.mean([r["frames"] / r["official_frames"] for r in rows])), 4))

    # ---- where the path is: regions of the composed sentence (raw) -----------------------------------------------------------------
    reg = {}
    for side in SIDES:
        tot = collections.Counter()
        steps = collections.Counter()
        for r in rows:
            for c, (pth, st) in r["sentence"]["raw"][side].items():
                tot[c] += pth
                steps[c] += st
        P, S = sum(tot.values()), sum(steps.values())
        reg[side] = {c: dict(path_share=round(tot[c] / P, 4), step_share=round(steps[c] / S, 4),
                             speed=round(tot[c] * FPS / steps[c], 4) if steps[c] else None) for c in tot}
        # counterfactual clip-mean speed if a region's path were removed (time kept): the share of the level each region carries
        for c in tot:
            v = []
            for r in rows:
                x = r["sentence"]["raw"][side]
                pth = sum(x[k][0] for k in x)
                st = sum(x[k][1] for k in x)
                v.append((pth - x[c][0]) * FPS / st if st else np.nan)
            reg[side][c]["mean_speed_without"] = round(float(np.nanmean(v)), 4)
    out["regions_raw"] = reg

    # ---- native vs placed cores (squeeze), per side ---------------------------------------------------------------------------------
    nat = {}
    for side in SIDES:
        npth = nst = ppth = pst = 0.
        for r in rows:
            for w in r["word_rows"]:
                for c in ("lead", "sign", "trail"):
                    npth += w["native"][side][c][0]
                    nst += w["native"][side][c][1]
            for c in ("lead", "sign", "trail"):
                ppth += r["sentence"]["raw"][side][c][0]
                pst += r["sentence"]["raw"][side][c][1]
        nat[side] = dict(native_core_speed=round(npth * FPS / nst, 4), placed_core_speed=round(ppth * FPS / pst, 4),
                         time_squeeze=round(nst / pst, 4), path_retention=round(ppth / npth, 4))
    sq = np.array([w["native_frames"] / max(w["planned"], 1) for r in rows for w in r["word_rows"]])
    nat["squeeze_per_word"] = dict(words=int(len(sq)), mean=round(float(sq.mean()), 3), geo=round(float(np.exp(np.log(sq).mean())), 3),
                                   p10=round(float(np.percentile(sq, 10)), 3), p50=round(float(np.median(sq)), 3),
                                   p90=round(float(np.percentile(sq, 90)), 3))
    out["native_vs_placed"] = nat

    # ---- sign types: left/right path in cores and joins --------------------------------------------------------------------------
    types = collections.defaultdict(lambda: dict(n=0, left=[0., 0], right=[0., 0], left_sign=[0., 0], right_sign=[0., 0]))
    for r in rows:
        for w in r["word_rows"]:
            t = types[w["type"]]
            t["n"] += 1
            for side in SIDES:
                for c in ("lead", "sign", "trail"):
                    t[side][0] += w["native"][side][c][0]
                    t[side][1] += w["native"][side][c][1]
                t[f"{side}_sign"][0] += w["native"][side]["sign"][0]
                t[f"{side}_sign"][1] += w["native"][side]["sign"][1]
    out["types"] = {k: dict(words=v["n"], native_left_speed=round(v["left"][0] * FPS / v["left"][1], 4),
                            native_right_speed=round(v["right"][0] * FPS / v["right"][1], 4),
                            left_over_right_sign_path=round(v["left_sign"][0] / v["right_sign"][0], 4))
                    for k, v in sorted(types.items())}
    jt = collections.defaultdict(lambda: dict(n=0, left_path=0., right_path=0., left_chord=0., right_chord=0., gap=0))
    for r in rows:
        for j in r["joins"]:
            key = "-".join(("1" if t == "one" else "2" if t == "two" else "?") for t in j["types"])
            x = jt[key]
            x["n"] += 1
            x["gap"] += j["gap"]
            for side in SIDES:
                x[f"{side}_path"] += j[side]["path"]
                x[f"{side}_chord"] += j[side]["chord"] or 0.
    tot_left = sum(x["left_path"] for x in jt.values())
    out["joins_by_types"] = {k: dict(joins=v["n"], mean_gap=round(v["gap"] / v["n"], 2), left_path_share=round(v["left_path"] / tot_left, 4),
                                     left_path_per_join=round(v["left_path"] / v["n"], 4), right_path_per_join=round(v["right_path"] / v["n"], 4),
                                     left_chord_per_join=round(v["left_chord"] / v["n"], 4))
                             for k, v in sorted(jt.items())}
    # left path in one-handed cores (placed): what a weak-hand hold removes inside cores
    one_core_left = 0.
    all_left = 0.
    for r in rows:
        all_left += sum(r["sentence"]["raw"]["left"][c][0] for c in ("join", "lead", "sign", "trail"))
    out["one_handed"] = dict(lex_share_of_words=round(float(np.mean([x for r in rows for x in r["one_handed"]["lex"]])), 4),
                             data_share_of_words=round(float(np.mean([x for r in rows for x in r["one_handed"]["data"]])), 4))

    # ---- margins: how much path, which direction -----------------------------------------------------------------------------------
    mt = dict(lead_rise=[], trail_fall=[], lead_dist=[], trail_dist=[])
    for r in rows:
        for w in r["word_rows"]:
            for side in SIDES:
                m = w["margin_travel"][side]
                if w["margins"][0]:
                    mt["lead_rise"].append(m["lead"])
                    mt["lead_dist"].append(m["lead_dist"])
                if w["margins"][1]:
                    mt["trail_fall"].append(-m["trail"])
                    mt["trail_dist"].append(m["trail_dist"])
    out["margin_travel"] = {k: dict(mean=round(float(np.mean(v)), 4), median=round(float(np.median(v)), 4),
                                    positive_share=round(float(np.mean(np.asarray(v) > 0)), 4)) for k, v in mt.items()}
    out["margin_travel"]["note"] = ("y up, shoulder widths, native core in the sentence's normalisation: lead_rise = wrist height gained "
                                    "over the lead margin (approach from below); trail_fall = height lost over the trail margin")

    # ---- per entry: left path carried (placed cores), top contributors ------------------------------------------------------------
    ent = collections.defaultdict(lambda: dict(n=0, native_left=0., native_right=0., steps=0, type=None))
    for r in rows:
        for w in r["word_rows"]:
            e = ent[w["entry"]]
            e["n"] += 1
            e["type"] = w["type"]
            e["native_left"] += sum(w["native"]["left"][c][0] for c in ("lead", "sign", "trail"))
            e["native_right"] += sum(w["native"]["right"][c][0] for c in ("lead", "sign", "trail"))
            e["steps"] += sum(w["native"]["left"][c][1] for c in ("lead", "sign", "trail"))
    top = sorted(ent.items(), key=lambda kv: -kv[1]["native_left"])[:25]
    out["top_left_path_entries"] = [dict(entry=k, uses=v["n"], type=v["type"], native_left_path=round(v["native_left"], 3),
                                         native_left_speed=round(v["native_left"] * FPS / max(v["steps"], 1), 3),
                                         left_over_right=round(v["native_left"] / max(v["native_right"], 1e-9), 3)) for k, v in top]

    # ---- variants: levels, paired differences, span, projection to the v5 ledger ---------------------------------------------------
    names = list(rows[0]["variants"])
    var = {}
    for name in names:
        if name == "rp_base":
            continue
        d = {}
        fr = np.array([r["variants"][name]["frames"] / r["frames"] for r in rows])
        d["length_vs_base"] = round(float(fr.mean()), 4)
        d["length_vs_real"] = round(float(np.mean([r["variants"][name]["frames"] / r["ref_frames"] for r in rows])), 4)
        for rate in ("raw", "3hz"):
            for side in READ:
                v = np.array([speed(r["variants"][name][rate], side) for r in rows])
                b0 = np.array([speed(r["variants"]["base"][rate], side) for r in rows])
                real = np.array([speed(r["real"][rate], side) for r in rows])
                diff = v - b0
                bd = boot_mean(diff, idx)
                rel = np.nanmean(v) / np.nanmean(b0)
                rr = boot_mean(v, idx) / boot_mean(b0, idx)
                x = dict(level=round(float(np.nanmean(v)), 4), x_real=round(float(np.nanmean(v) / np.nanmean(real)), 4),
                         diff=round(float(np.nanmean(diff)), 4), diff_ci=ci(bd), rel=round(float(rel), 4), rel_ci=ci(rr))
                if rate == "raw":
                    proj = LEDGER[side] * rel
                    x["projected_v5_level"] = round(float(proj), 4)
                    x["projected_inside_span"] = bool(SPAN[side][0] <= proj <= SPAN[side][1])
                    x["projected_v5_level_ci"] = [round(float(LEDGER[side] * q), 4) for q in ci(rr)]
                d[f"{rate}/{side}"] = x
        if "trimmed_frames" in rows[0]["variants"][name]:
            d["trimmed_frames_per_sentence"] = round(float(np.mean([r["variants"][name]["trimmed_frames"] for r in rows])), 2)
        var[name] = d
    out["variants"] = var
    # L on D20: R+P+L minus R+P on the sentences L changes (the ledger's L row was +0.005 left, -0.001 pooled, -0.007 right on its read)
    ch = [r for r in rows if "rp_base" in r["variants"]]
    if ch:
        jdx = np.random.default_rng(0).integers(0, len(ch), size=(B, len(ch)))
        lrow = dict(sentences=len(ch))
        for side in READ:
            dl = np.array([speed(r["variants"]["base"]["raw"], side) - speed(r["variants"]["rp_base"]["raw"], side) for r in ch])
            lrow[side] = dict(diff_changed=round(float(np.nanmean(dl)), 4), ci=ci(boot_mean(dl, jdx)),
                              diff_all=round(float(np.nansum(dl) / n), 4))
        out["l_on_d20"] = lrow
    data = json.dumps(out, indent=1).encode()
    with open(out_path, "xb") as f:
        f.write(data)
    print(out_path, hashlib.sha256(data).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), [Path(x) for x in sys.argv[2:]]))
