"""Wrist-guard history and the lexical-miss read's hand analysis. REPORT ONLY: decides, trains, reranks and selects nothing.

**1. History** (``history``): the six wrist span readings of the declared reads **before** the lexical-miss read (the stacked, timed, T* and
meaning pack reads; their stored per-draw shards, R2 ``round20/<read>/draws/draw<K>/run-draw<K>.json``, and their sets for the video of each
sentence). For each of their arm-against-base comparisons on the natural set (``COMPARISONS``) and each reading: the difference
(arm − base; the mean over draws of the mean over sentences), its two-way bootstrap SE (draws and videos, ``BOOT`` resamples), the SD of
the per-draw differences, the changed sentences and the SE carried per changed sentence (sigma_c = SE · n / sqrt(changed)); the correlation
of raw and 3 Hz per-sentence differences. The lexical-miss read is not opened here.

From these, the margin rule of ``reports/lexical_miss_confirm_rule.md`` section 5 is checked, never fitted: delta = ``MARGIN_FRACTION`` of
the real-signer span's width per raw reading; the predicted SE of a design with ``--changed`` of ``--n`` sentences changed, at the largest
sigma_c of the word-changing comparisons and of all comparisons; the per-reading pass probability at truth 0 (one-sided 97.5%); and which
historical comparison would have passed.

**2. Hands** (``hands``, data only): on the lexical-miss read's stored draws (its verdict stands; nothing here changes it), each natural
sentence L changes: the per-draw mean differences R+P+L − R+P of the raw left, right and pooled readings, against the number of signs L adds
that ASL-LEX 2.0 types as two-handed (any ``SignType.2.0`` but OneHanded) or one-handed, or that ASL-LEX does not hold. Group means and
an OLS fit with a video-cluster bootstrap.

    python scripts/wrist_guard_history.py fetch --dir D [--lexical-miss]
    python scripts/wrist_guard_history.py history --dir D --changed C --n N --output-file reports/wrist_guard_history.json
    python scripts/wrist_guard_history.py hands --dir D --asllex F --output-file reports/lexical_miss_wrist_hands.json
    python scripts/wrist_guard_history.py ledger --verdicts-dir V --output-file reports/wrist_drift_ledger.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

NOT_DECIDED = "report only: describes stored reads; decides, trains, reranks and selects nothing"
R20 = "acquisition/2026-10-17-v1/youtube-asl-v1/round20"
DRAWS = tuple(range(201, 233))
BOOT = 2000
MARGIN_FRACTION = .025
#: the earlier declared reads' arm-against-base comparisons (natural set), with whether the arm changes words (``word``) or timing only
COMPARISONS = {
    "stacked-read": [("B+V", "B", "word"), ("B+F+V", "B", "word")],
    "timed-vocab-read": [("B+F+Vt", "B", "word"), ("B+F+V", "B", "word"), ("B+F+t", "B", "timing"), ("B+F+Vt+M", "B+F+Vt", "word")],
    "timing-floor-cap-read": [("B+F+Vt*", "B+F+Vt", "timing"), ("B+F+Vt+floor", "B+F+Vt", "timing"), ("B+F+Vt+cap", "B+F+Vt", "timing")],
    "meaning-pack-read": [("R+P", "R", "word"), ("R+P+C", "R", "word"), ("R+P+S", "R", "word")],
}
SETS = {"stacked-read": ["fresh-set"], "timed-vocab-read": ["fresh-set", "changed-set"],
        "timing-floor-cap-read": ["fresh-set", "changed-set", "capped-set"], "meaning-pack-read": ["fresh-set", "changed-set", "names-set", "clock-set"],
        "lexical-miss-read": ["fresh-set"]}
READINGS = tuple((r, s) for r in ("raw", "3hz") for s in ("pooled", "left", "right"))


def span() -> dict:
    import w5_variant_verdict as W5
    return W5.SPAN


def margin(rate: str, side: str) -> float:
    lo, hi = span()[rate][side]
    return round(MARGIN_FRACTION * (hi - lo), 5)


def side_rule(base: float, lower: float, upper: float, bounds, delta: float) -> tuple[str, bool]:
    """The wrist guard's rule for one reading (``reports/lexical_miss_confirm_rule.md`` section 5): the base's side of the real-signer span
    ``bounds`` and whether the one-sided bounds of arm − base hold. Above the span: upper <= delta. Below: lower >= −delta. Inside: the
    arm's bounds stay within delta of the span, i.e. upper <= (hi − base) + delta and lower >= (lo − base) − delta."""
    lo, hi = bounds
    if base > hi:
        return "above", bool(upper <= delta)
    if base < lo:
        return "below", bool(lower >= -delta)
    return "inside", bool(upper <= (hi - base) + delta and lower >= (lo - base) - delta)


# ---- fetch ---------------------------------------------------------------------------------------------------------------------

def run_fetch(args) -> int:
    from train_text_to_motion import make_store
    store = make_store("r2")
    out = Path(args.dir)
    reads = list(COMPARISONS) + (["lexical-miss-read"] if args.lexical_miss else [])
    shas = {}
    for read in reads:
        (out / read).mkdir(parents=True, exist_ok=True)
        keys = {f"draw{k}.json": f"{R20}/{read}/draws/draw{k}/run-draw{k}.json" for k in DRAWS}
        keys.update({f"set-{n}.json": f"{R20}/{read}/inputs/{n}.json" for n in SETS[read]})
        for name, key in keys.items():
            p = out / read / name
            if not p.exists():
                p.write_bytes(store.get(key))
            shas[f"{read}/{name}"] = hashlib.sha256(p.read_bytes()).hexdigest()
    (out / "shas.json").write_text(json.dumps(shas, indent=1, sort_keys=True))
    print(json.dumps(dict(files=len(shas))), flush=True)
    return 0


# ---- history -----------------------------------------------------------------------------------------------------------------

def load(dirpath: Path, read: str) -> tuple[dict, dict]:
    shards = {k: json.loads((dirpath / read / f"draw{k}.json").read_bytes())["rows"] for k in DRAWS}
    video = {}
    for n in SETS[read]:
        for r in json.loads((dirpath / read / f"set-{n}.json").read_bytes())["records"]:
            video[r["id"]] = r.get("video") or r["id"]
    return shards, video


def reading(shards, k, i, form, rate, side) -> float:
    x = (shards[k][i]["forms"][form]["wrist"].get(rate) or {}).get(side)
    return np.nan if x is None else float(x)


def difference(shards, idx, a, b, rate, side) -> np.ndarray:
    return np.array([[reading(shards, k, i, a, rate, side) - reading(shards, k, i, b, rate, side) for i in idx] for k in DRAWS])


def comparison_stats(shards, video, a, b, *, boot: int) -> dict:
    import modality_read as M
    rows = shards[DRAWS[0]]
    idx = [i for i, r in enumerate(rows) if r.get("stratum", "natural") == "natural"]
    rs = M.resamples(len(DRAWS), [video.get(rows[i]["id"], rows[i]["id"]) for i in idx], boot)
    changed = int(sum(rows[i]["forms"][a]["words"] != rows[i]["forms"][b]["words"] or rows[i]["forms"][a]["frames"] != rows[i]["forms"][b]["frames"]
                      for i in idx))
    out = dict(n=len(idx), changed=changed, readings={})
    per_sentence = {}
    for rate, side in READINGS:
        D = difference(shards, idx, a, b, rate, side)
        t = M.twoway(D, rs, level=.025)
        upper = -M.twoway(-D, rs, level=.025)["lower_adjusted"]
        se = (t["ci95"][1] - t["ci95"][0]) / (2 * 1.959964)
        per_draw = np.nanmean(D, 1)
        base = float(np.nanmean([np.nanmean([reading(shards, k, i, b, rate, side) for i in idx]) for k in DRAWS]))
        out["readings"][f"{rate}/{side}"] = dict(difference=round(float(per_draw.mean()), 6), se=round(float(se), 6), base=round(base, 5),
                                                 lower=round(float(t["lower_adjusted"]), 6), upper=round(float(upper), 6),
                                                 draw_sd=round(float(per_draw.std(ddof=1)), 6),
                                                 sigma_changed=round(float(se * len(idx) / math.sqrt(changed)), 5) if changed else None)
        per_sentence[(rate, side)] = np.nanmean(D, 0)
    corr = {}
    for s in ("pooled", "left", "right"):
        x, y = per_sentence[("raw", s)], per_sentence[("3hz", s)]
        ok = np.isfinite(x) & np.isfinite(y) & ((x != 0) | (y != 0))          # changed sentences with both readings
        corr[s] = round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 4) if ok.sum() > 2 else None
    out["raw_3hz_correlation"] = corr
    return out


def phi(x: float) -> float:
    return .5 * (1 + math.erf(x / math.sqrt(2)))


def run_history(args) -> int:
    d = Path(args.dir)
    comps = {}
    for read, pairs in COMPARISONS.items():
        shards, video = load(d, read)
        for a, b, kind in pairs:
            comps[f"{read}: {a} vs {b}"] = dict(comparison_stats(shards, video, a, b, boot=args.boot), kind=kind)
            print(f"{read}: {a} vs {b}", flush=True)
    raw = [(s, margin("raw", s)) for s in ("pooled", "left", "right")]
    sig = {}
    for scope in ("word", "all"):
        sig[scope] = {s: max(c["readings"][f"raw/{s}"]["sigma_changed"] for c in comps.values()
                             if c["readings"][f"raw/{s}"]["sigma_changed"] is not None and (scope == "all" or c["kind"] == "word")) for s, _ in raw}
    # the design's base positions: the meaning pack read's R+P (RC0 v4's words, the latest earlier read with them) at its own frames
    mp_base = {sd: comps["meaning-pack-read: R+P vs R"]["readings"][f"raw/{sd}"]["base"]
               + comps["meaning-pack-read: R+P vs R"]["readings"][f"raw/{sd}"]["difference"] for sd, _ in raw}
    design = dict(base_from="the meaning pack read's R+P mean (R's mean + R+P − R), raw", base=mp_base)
    for scope in ("word", "all"):
        design[scope] = {}
        for sd, delta in raw:
            se = sig[scope][sd] * math.sqrt(args.changed) / args.n
            lo, hi = span()["raw"][sd]
            where, _ = side_rule(mp_base[sd], 0., 0., (lo, hi), delta)
            up_room = delta if where == "above" else (hi - mp_base[sd]) + delta if where == "inside" else math.inf
            lo_room = delta if where == "below" else (mp_base[sd] - lo) + delta if where == "inside" else math.inf
            p = (phi(up_room / se - 1.959964) if math.isfinite(up_room) else 1.) - (1. - phi(lo_room / se - 1.959964) if math.isfinite(lo_room) else 0.)
            design[scope][sd] = dict(sigma_changed=sig[scope][sd], predicted_se=round(se, 6), margin=delta, base_side=where,
                                     room_above=round(up_room, 5) if math.isfinite(up_room) else None,
                                     room_below=round(lo_room, 5) if math.isfinite(lo_room) else None,
                                     pass_probability_at_truth_0=round(max(0., p), 4))
    verdicts = {}
    for name, c in comps.items():
        verdicts[name] = {}
        for sd, delta in raw:
            r = c["readings"][f"raw/{sd}"]
            where, holds = side_rule(r["base"], r["lower"], r["upper"], span()["raw"][sd], delta)
            verdicts[name][sd] = dict(base=r["base"], base_side=where, difference=r["difference"], lower=r["lower"], upper=r["upper"],
                                      margin=delta, holds=holds)
    widths = {f"{r}/{s}": round(span()[r][s][1] - span()[r][s][0], 5) for r, s in READINGS}
    payload = dict(kind="wrist-guard-history", note=NOT_DECIDED, reads=list(COMPARISONS), excluded="the lexical-miss read (its result motivated the "
                   "redesign; none of its numbers are used here)", draws=list(DRAWS), bootstrap=args.boot, span=span(), span_widths=widths,
                   margin_fraction=MARGIN_FRACTION, margins={s: m for s, m in raw}, comparisons=comps, design=dict(n=args.n, changed=args.changed, **design),
                   historical_guard=verdicts,
                   inputs={k: v for k, v in json.loads((d / "shas.json").read_text()).items() if k.split("/")[0] in COMPARISONS}
                   if (d / "shas.json").exists() else None)
    Path(args.output_file).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    print(json.dumps(dict(margins=payload["margins"], design={k: {s: v["pass_probability_at_truth_0"] for s, v in x.items()}
                                                              for k, x in design.items() if k in ("word", "all")})), flush=True)
    return 0


# ---- the cumulative wrist-drift ledger ----------------------------------------------------------------------------------------

#: adopted levers in order, each with its declared verdict (key, SHA-256): the point change of each raw reading (its primary's wrist arm − base)
ADOPTED = (
    ("F (finger filter E)", f"{R20}/w2b-fingers/verdict.json", "7309f0d4bb8f845bf94aff04a84068302dd604d1362c1ecb763ff574d219e2cd", None),
    ("Vt (timed vocabulary fixes)", f"{R20}/timed-vocab-read/verdict.json",
     "09c0d858f26a6bd4b19ae29f4818468ad966333d3baf93d88f8f672ee790f1d8", ("B+F+Vt", "B")),
    ("T* (timing floor and cap)", f"{R20}/timing-floor-cap-read/verdict.json",
     "2a86ab5669fe62e800573e7e5f936937a478f7bc496bfe5403c338b05a80ecfe", ("B+F+Vt*", "B+F+Vt")),
    ("P (meaning pack: modality mapping)", f"{R20}/meaning-pack-read/verdict.json",
     "47a4347e0e225da94cdea6094e7b0da397f82574b9f4034ca6d532b0b8b6c1bf", ("R+P", "R")),
)


def ledger(verdicts: dict) -> dict:
    """The cumulative wrist drift of the adopted levers (``ADOPTED``, in order): per raw reading each lever's point change (its declared
    verdict's primary wrist means, arm − base, on that read's own sentences), the running sum, the latest level (the last lever's arm), its
    distance outside the real-signer span, and the release bar (every reading inside the span). Each read measured its change on its own
    set, so the sum is an approximation, stated."""
    rows, total = [], {s: 0. for s in ("pooled", "left", "right")}
    level = None
    for name, key, sha, decision in ADOPTED:
        raw = verdicts[key]
        if hashlib.sha256(raw).hexdigest() != sha:
            raise SystemExit(f"{key}: not the pinned verdict {sha}")
        v = json.loads(raw)
        if decision is None:
            rows.append(dict(lever=name, verdict=sha, change=None, note="finger channels only; the wrist readings were not part of its verdict"))
            continue
        w = (v.get("primary") or {}).get("wrist") or {}
        change = {s: round(w["arm"]["raw"][s] - w["base"]["raw"][s], 6) for s in total}
        for s in total:
            total[s] += change[s]
        level = {s: round(w["arm"]["raw"][s], 6) for s in total}
        rows.append(dict(lever=name, verdict=sha, decision=list(decision), change=change, cumulative={s: round(total[s], 6) for s in total},
                         arm_level=level, floor_passed=w.get("passes")))
    sp = span()["raw"]
    outside = {s: round(max(0., level[s] - sp[s][1], sp[s][0] - level[s]), 6) for s in total}
    return dict(kind="wrist-drift-ledger", note=NOT_DECIDED + "; updated at each adoption and reported in every future verdict", rows=rows,
                cumulative={s: round(total[s], 6) for s in total}, latest_level=level, span={s: list(sp[s]) for s in total},
                outside_span=outside, release_bar=dict(rule="every wrist reading inside the real-signer span (release bar, amended 11-01)",
                                                       met=all(v == 0 for v in outside.values())),
                caveat="each change was measured on its own read's sentences; the sum is an approximation")


def run_ledger(args) -> int:
    d = Path(args.verdicts_dir)
    verdicts = {key: (d / (key.split("/")[-2] + ".json")).read_bytes() for _, key, _, _ in ADOPTED}
    out = ledger(verdicts)
    Path(args.output_file).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(dict(cumulative=out["cumulative"], outside=out["outside_span"])), flush=True)
    return 0


# ---- hands -----------------------------------------------------------------------------------------------------------------------

def sign_types(asllex_raw: bytes) -> dict:
    """{entry: "two" | "one"}: ASL-LEX 2.0's SignType.2.0 per gloss form (EntryID and LemmaID); a gloss with both kinds is "mixed"."""
    import build_concept_map as BCM
    kinds = collections.defaultdict(set)
    for r in csv.DictReader(io.StringIO(asllex_raw.decode("latin-1"))):
        t = r.get("SignType.2.0") or ""
        if not t:
            continue
        k = "one" if t == "OneHanded" else "two"
        for f in ("EntryID", "LemmaID"):
            if BCM.gloss_form(r[f]):
                kinds[BCM.gloss_form(r[f])].add(k)
    return {e: (next(iter(v)) if len(v) == 1 else "mixed") for e, v in kinds.items()}


def run_hands(args) -> int:
    import lexical_miss_read as X
    import modality_read as M
    from signtranslator.generation import lexical_miss as L
    d = Path(args.dir)
    shards, video = load(d, "lexical-miss-read")
    texts = {r["id"]: r["text"] for r in json.loads((d / "lexical-miss-read" / "set-fresh-set.json").read_bytes())["records"]}
    store = X.open_store("r2")
    res = X.MPR.resources(store)
    types = sign_types(Path(args.asllex).read_bytes())
    rows = shards[DRAWS[0]]
    idx = [i for i, r in enumerate(rows) if r["forms"][X.ARM]["words"] != r["forms"][X.BASE]["words"]]
    feats = []
    for i in idx:
        lr = X.selection(texts[rows[i]["id"]], res, X.ARM)[0]
        added = [r["entry"] for r in lr if r.get("via") in L.VIAS]
        c = collections.Counter(types.get(e, "unknown") for e in added)
        feats.append(dict(two=c["two"], one=c["one"], other=c["mixed"] + c["unknown"], added=len(added)))
    vids = [video[rows[i]["id"]] for i in idx]
    out = dict(kind="lexical-miss-wrist-hands", note=NOT_DECIDED + "; the lexical-miss read's verdict stands", sentences=len(idx),
               sign_types="ASL-LEX 2.0 SignType.2.0 of each added entry's gloss (EntryID or LemmaID): two-handed = any type but OneHanded",
               added=dict(two=sum(f["two"] for f in feats), one=sum(f["one"] for f in feats), other=sum(f["other"] for f in feats)), readings={})
    X_ = np.array([[1., f["two"], f["one"], f["other"]] for f in feats])
    groups = {"only two-handed added": [k for k, f in enumerate(feats) if f["two"] and not f["one"] and not f["other"]],
              "only one-handed added": [k for k, f in enumerate(feats) if f["one"] and not f["two"] and not f["other"]],
              "mixed or unknown": [k for k, f in enumerate(feats) if not ((f["two"] and not f["one"] and not f["other"]) or
                                                                       (f["one"] and not f["two"] and not f["other"]))]}
    rng = np.random.default_rng(0)
    uv = sorted(set(vids))
    members = collections.defaultdict(list)
    for k, v in enumerate(vids):
        members[v].append(k)
    import warnings
    for side in ("left", "right", "pooled"):
        with warnings.catch_warnings():                    # a sentence whose readings are missing in every draw has no difference
            warnings.simplefilter("ignore", RuntimeWarning)
            y = np.nanmean(difference(shards, idx, X.ARM, X.BASE, "raw", side), 0)
        ok = np.isfinite(y)
        beta = np.linalg.lstsq(X_[ok], y[ok], rcond=None)[0]
        bs = []
        for _ in range(args.boot):
            pick = [k for v in rng.choice(uv, len(uv)) for k in members[v] if ok[k]]
            bs.append(np.linalg.lstsq(X_[pick], y[pick], rcond=None)[0])
        bs = np.array(bs)
        out["readings"][f"raw/{side}"] = dict(
            sentences_with_readings=int(ok.sum()), mean_difference=round(float(y[ok].mean()), 5),
            groups={g: dict(sentences=int(ok[ix].sum()), mean=round(float(np.nanmean(y[ix])), 5) if ok[ix].any() else None)
                    for g, ix in groups.items()},
            ols=dict(terms=["intercept", "per two-handed added sign", "per one-handed added sign", "per other added sign"],
                     coefficients=[round(float(b), 5) for b in beta],
                     ci95=[[round(float(np.percentile(bs[:, j], 2.5)), 5), round(float(np.percentile(bs[:, j], 97.5)), 5)] for j in range(4)]))
    del M
    Path(args.output_file).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({s: out["readings"][f"raw/{s}"]["ols"]["coefficients"] for s in ("left", "right")}), flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--dir", required=True)
    f.add_argument("--lexical-miss", action="store_true", help="also the lexical-miss read's draws (for hands only)")
    h = sub.add_parser("history")
    h.add_argument("--dir", required=True)
    h.add_argument("--changed", type=int, required=True)
    h.add_argument("--n", type=int, required=True)
    h.add_argument("--boot", type=int, default=BOOT)
    h.add_argument("--output-file", required=True)
    a = sub.add_parser("hands")
    a.add_argument("--dir", required=True)
    a.add_argument("--asllex", required=True, help="ASL-LEX 2.0 signdata.csv (080ecc3d...)")
    a.add_argument("--boot", type=int, default=BOOT)
    a.add_argument("--output-file", required=True)
    lg = sub.add_parser("ledger")
    lg.add_argument("--verdicts-dir", required=True, help="the adopted reads' verdict.json files, named <read>.json")
    lg.add_argument("--output-file", required=True)
    args = p.parse_args(argv)
    return dict(fetch=run_fetch, history=run_history, hands=run_hands, ledger=run_ledger)[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
