"""Measure the kinematics of negation headshakes and question brows on real How2Sign train signing (the NMM layer's
parameters, ``signtranslator.grammar.nmm_layer``).

**Data.** How2Sign's realigned **train** CSV only (no val, no test: D20, C20, the reserve and the 260 rater-draw
sentences are all drawn from val), every clip of fold component **c00 excluded**
(``fold-plan.json``'s ``sample_components``). States: ``derived/how2sign-video-estimate-v1`` (MediaPipe face
blendshapes and ``head_rotation``, the channels the renderer draws). Each sentence is classed by the layer's own English
rules (``nmm_layer.english_scopes``): negation, wh, yes/no (only sentences with exactly one marker type), or control
(no marker and no ``?``).

**Sample** (deterministic, before any state is read): every session (one recording, ``session_of``) holding a wh or
yes/no sentence, then sessions in SHA-256 order until ``--negation-clips`` negated sentences are in; in each chosen
session every marker sentence and up to ``--controls`` control sentences (SHA-256 order).

**Per clip** (streamed: a state is read, measured and dropped):

* head yaw and pitch (``grammar_motion.nmm.head_angles_deg``); headshakes by the project's detector
  (``oscillation_spans``: at least 3 extrema, successive extrema at least 6 degrees apart, half-cycles 0.1-0.6 s, on yaw
  smoothed at 8 Hz). For each headshake: peak-to-peak yaw (median over successive extrema), frequency
  (1 / (2 x median half-cycle)), duration, onset;
* the five brow coefficients' clip medians (raw, valid frames), and the clip's median pitch;
* the head's frame-to-frame acceleration: |second difference| of yaw after a Savitzky-Golay window 5, order 2 (the
  renderer's ``FILTER_V1`` head setting), p95 and maximum over the clip, and the maximum inside headshakes.

**Brow and pitch displacement** of a marker clip: its clip median minus its session's control baseline (the median of
the session's control clips' medians; sessions with fewer than 2 control clips dropped). The layer's delta per marker is
the median over marker clips; 95% intervals are cluster bootstraps over sessions (2,000 draws). Control clips' own
displacement (leave-one-out against their session's other controls) is reported beside it.

**Onset proxy.** How2Sign has no sign-level timing. The negated sign's time is taken as the trigger token's position
in the English times the clip's duration (linear alignment); the onset is the headshake's start minus that time (the
headshake nearest it). The same proxy on control clips' headshakes against a token drawn by hash is reported as the
proxy's null. ASL word order differs from English and interpreters lag, so this is a weak proxy.

Report only: nothing trains on it. ``python scripts/measure_nmm_kinematics.py --output reports/nmm_kinematics.json``
(store access needed; run under nice with one BLAS thread).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

CSV_KEY = "acquisition/2026-10-17-v1/how2sign-public/how2sign_realigned_train.csv"
STATES = "acquisition/2026-10-17-v1/derived/how2sign-video-estimate-v1"
PLAN = ROOT / "Sign Translator Stage Documentation/evidence/w1-fold-plan-2026-10-17/fold-plan.json"
EXCLUDED_COMPONENTS = ("c00",)
BROWS = ("browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight")
SG_WINDOW, SG_ORDER = 5, 2


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def classify(text: str) -> tuple[str, dict]:
    """(class, details): negation / wh / yes_no when exactly one marker type, control when none and no '?', else other."""
    from signtranslator.grammar.nmm_layer import english_scopes, tokenize
    scopes = english_scopes(text)
    kinds = {s.marker for s in scopes}
    n = len(tokenize(text))
    if not kinds:
        return ("control" if "?" not in text else "other"), dict(tokens=n)
    if len(kinds) > 1:
        return "other", dict(tokens=n)
    kind = kinds.pop()
    trig = [s.trigger for s in scopes if s.trigger is not None]
    return kind, dict(tokens=n, trigger=trig[0] if trig else None)


def choose(rows, negation_clips: int, controls: int):
    """(chosen rows with their class, sample record): the module docstring's sample rule."""
    from measure_grammar_on_how2sign import session_of
    by_session = {}
    for r in rows:
        kind, info = classify(r["SENTENCE"])
        r = dict(r, kind=kind, info=info)
        by_session.setdefault(session_of(r["SENTENCE_NAME"]), []).append(r)
    order = sorted(by_session, key=sha)
    chosen = [s for s in order if any(r["kind"] in ("wh", "yes_no") for r in by_session[s])]
    neg = sum(r["kind"] == "negation" for s in chosen for r in by_session[s])
    for s in order:
        if neg >= negation_clips:
            break
        if s in chosen or not any(r["kind"] == "negation" for r in by_session[s]):
            continue
        chosen.append(s)
        neg += sum(r["kind"] == "negation" for r in by_session[s])
    out = []
    for s in chosen:
        mine = by_session[s]
        out += [r for r in mine if r["kind"] in ("negation", "wh", "yes_no")]
        out += sorted((r for r in mine if r["kind"] == "control"), key=lambda r: sha(r["SENTENCE_NAME"]))[:controls]
    return out, dict(sessions=len(chosen), rule=f"every session with a wh or yes/no sentence, then sessions in sha256 "
                     f"order until {negation_clips} negated sentences; up to {controls} control sentences per session")


def savgol(x: np.ndarray, window: int = SG_WINDOW, order: int = SG_ORDER) -> np.ndarray:
    from scipy.signal import savgol_filter
    return savgol_filter(x, window, order, mode="interp") if len(x) >= window else x.copy()


def shake_details(yaw: np.ndarray, valid: np.ndarray, fps: float, spans) -> list[dict]:
    """Per detected headshake: peak-to-peak (median successive-extremum difference), frequency, duration, onset."""
    from signtranslator.grammar_motion.nmm import smooth
    a = smooth(yaw, valid, fps, hz=8.)
    d = np.diff(a)
    extrema = [t for t in range(1, len(d)) if valid[t] and np.sign(d[t]) != np.sign(d[t - 1]) and d[t] != 0]
    out = []
    for lo, hi in spans:
        e = [t for t in extrema if lo <= t < hi]
        if len(e) < 3:
            continue
        p2p = np.abs(np.diff(a[e]))
        half = np.diff(e) / fps
        out.append(dict(start_s=lo / fps, stop_s=hi / fps, duration_s=(e[-1] - e[0]) / fps, extrema=len(e),
                        peak_to_peak_deg=float(np.median(p2p)), max_peak_to_peak_deg=float(p2p.max()),
                        frequency_hz=float(1. / (2. * np.median(half)))))
    return out


def measure(store, row) -> dict:
    from signtranslator.grammar_motion.nmm import head_angles_deg, oscillation_spans
    key = f"{STATES}/states/{row['SENTENCE_NAME']}.npz"
    try:
        payload = store.get(key)
        with tempfile.TemporaryDirectory() as t:
            from signtranslator.pose.multichannel import MultichannelMotion
            p = Path(t) / "s.npz"
            p.write_bytes(payload)
            state = MultichannelMotion.load(p, expected_sha256=hashlib.sha256(payload).hexdigest())
    except Exception as error:                       # a missing or unreadable clip is counted, not fatal
        return dict(sample=row["SENTENCE_NAME"], error=type(error).__name__)
    ts = state.timestamps
    if len(ts) < 12:
        return dict(sample=row["SENTENCE_NAME"], error="short")
    fps = float(1. / np.median(np.diff(ts)))
    head, face = state.channels["head_rotation"], state.channels["face"]
    out = dict(sample=row["SENTENCE_NAME"], kind=row["kind"], info=row["info"], fps=fps, frames=len(ts),
               seconds=float(ts[-1] - ts[0] + 1. / fps))
    yaw, pitch, ok = head_angles_deg(head)
    if ok.mean() >= .8:
        yaw_f = np.interp(np.arange(len(yaw)), np.flatnonzero(ok), yaw[ok]) if not ok.all() else yaw
        spans = oscillation_spans(yaw, ok, fps)
        out["shakes"] = shake_details(yaw, ok, fps, spans)
        acc = np.abs(np.diff(savgol(yaw_f), 2))
        out["yaw_acc_p95"] = float(np.percentile(acc, 95))
        out["yaw_acc_max"] = float(acc.max())
        inside = [acc[max(0, a - 1):max(0, b - 1)] for a, b in spans if b - a > 2]
        out["yaw_acc_max_in_shake"] = float(max(x.max() for x in inside)) if inside and any(len(x) for x in inside) else None
        out["pitch_median"] = float(np.median(pitch[ok]))
    labels = list(face.labels)
    fv = face.valid.all(axis=1)
    if fv.mean() >= .8 and all(b in labels for b in BROWS):
        vals = face.values[fv, :, 0]
        out["brow_median"] = {b: float(np.median(vals[:, labels.index(b)])) for b in BROWS}
        out["brow_p75"] = {b: float(np.percentile(vals[:, labels.index(b)], 75)) for b in BROWS}
        inside = np.zeros(len(ts), bool)
        for s in out.get("shakes", []):
            inside[int(round(s["start_s"] * fps)):int(round(s["stop_s"] * fps))] = True
        inside &= fv
        if inside.sum() >= 3:
            sv = face.values[inside, :, 0]
            out["brow_in_shake"] = {b: float(np.median(sv[:, labels.index(b)])) for b in BROWS}
    return out


def cluster_ci(values, groups, stat=np.median, draws: int = 2000, seed: int = 0):
    """(stat, [lo, hi]) with a 95% cluster bootstrap over ``groups``."""
    values, groups = np.asarray(values, float), np.asarray(groups)
    if len(values) < 3:
        return (float(stat(values)) if len(values) else None), [None, None]
    uniq = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in uniq}
    rng = np.random.default_rng(seed)
    stats = []
    for _ in range(draws):
        pick = rng.choice(uniq, len(uniq))
        stats.append(stat(values[np.concatenate([idx[g] for g in pick])]))
    return float(stat(values)), [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def quantiles(x) -> list:
    return np.percentile(x, [5, 25, 50, 75, 95]).round(4).tolist() if len(x) else []


def summarise(results) -> dict:
    from measure_grammar_on_how2sign import auc, session_of
    ok = [r for r in results if "error" not in r]
    sess = lambda r: session_of(r["sample"])
    out = dict(clips=len(results), measured=len(ok), errors=len(results) - len(ok),
               by_kind={k: sum(r["kind"] == k for r in ok) for k in ("negation", "wh", "yes_no", "control")})
    # -- headshakes
    shakes = {k: [(sess(r), r, s) for r in ok if r["kind"] == k for s in r.get("shakes", [])]
              for k in ("negation", "control", "wh", "yes_no")}
    head = {}
    for k, items in shakes.items():
        if not items:
            continue
        g = [x[0] for x in items]
        head[k] = dict(headshakes=len(items), clips_with=len({x[1]["sample"] for x in items}),
                       clips=sum(r["kind"] == k and "shakes" in r for r in ok),
                       **{f: dict(zip(("median", "ci95"), cluster_ci([x[2][f] for x in items], g)),
                                  p5_25_50_75_95=quantiles([x[2][f] for x in items]))
                          for f in ("peak_to_peak_deg", "frequency_hz", "duration_s", "extrema")})
    rate = lambda k: [len(r["shakes"]) / r["seconds"] for r in ok if r["kind"] == k and "shakes" in r]
    head["association"] = dict(
        note="per clip headshakes per second, negated vs control sentences; AUC > 0.5: negated clips shake more",
        auc=auc(np.array(rate("negation")), np.array(rate("control"))),
        any_rate_negation=float(np.mean([r > 0 for r in rate("negation")])) if rate("negation") else None,
        any_rate_control=float(np.mean([r > 0 for r in rate("control")])) if rate("control") else None)
    # -- onset proxy
    onset = {}
    for k in ("negation", "control"):
        vals, g = [], []
        for r in ok:
            if r["kind"] != k or not r.get("shakes"):
                continue
            n = r["info"]["tokens"]
            trig = r["info"].get("trigger") if k == "negation" else int(sha(r["sample"]), 16) % max(n, 1)
            if trig is None or not n:
                continue
            t_sign = (trig + .5) / n * r["seconds"]
            best = min(r["shakes"], key=lambda s: abs(s["start_s"] - t_sign))
            vals.append(best["start_s"] - t_sign)
            g.append(sess(r))
        if vals:
            onset[k] = dict(clips=len(vals), **dict(zip(("median_s", "ci95"), cluster_ci(vals, g))),
                            p5_25_50_75_95=quantiles(vals))
    onset["note"] = ("headshake start minus the trigger's linearly aligned time; control: the same with a hashed token, "
                     "the proxy's null")
    # -- jitter reference (SG 5/2-filtered yaw, deg per frame^2)
    jitter = {}
    for f in ("yaw_acc_p95", "yaw_acc_max", "yaw_acc_max_in_shake"):
        v = [r[f] for r in ok if r.get(f) is not None]
        jitter[f] = dict(clips=len(v), p5_25_50_75_95=quantiles(v))
    # -- brows and pitch against session control baselines
    by_session = {}
    for r in ok:
        by_session.setdefault(sess(r), []).append(r)
    brows, pitch = {}, {}
    for k in ("negation", "wh", "yes_no", "control"):
        rows, groups, prows, pgroups = [], [], [], []
        for s, mine in by_session.items():
            ctrl = [r for r in mine if r["kind"] == "control" and "brow_median" in r]
            if len(ctrl) < 2:
                continue
            for r in mine:
                if r["kind"] != k or "brow_median" not in r:
                    continue
                pool = [c for c in ctrl if c is not r]
                if len(pool) < (2 if k != "control" else 1):
                    continue
                base = {b: np.median([c["brow_median"][b] for c in pool]) for b in BROWS}
                rows.append({b: r["brow_median"][b] - base[b] for b in BROWS}); groups.append(s)
                pc = [c["pitch_median"] for c in pool if "pitch_median" in c]
                if "pitch_median" in r and pc:
                    prows.append(r["pitch_median"] - float(np.median(pc))); pgroups.append(s)
        if rows:
            brows[k] = dict(clips=len(rows), sessions=len(set(groups)),
                            **{b: dict(zip(("median", "ci95"), cluster_ci([x[b] for x in rows], groups)),
                                       p25_50_75=np.percentile([x[b] for x in rows], [25, 50, 75]).round(4).tolist())
                               for b in BROWS})
            furrow = [(x["browDownLeft"] + x["browDownRight"]) / 2 for x in rows]
            raise_ = [(x["browInnerUp"] + x["browOuterUpLeft"] + x["browOuterUpRight"]) / 3 for x in rows]
            brows[k]["furrow_mean_of_down"] = dict(zip(("median", "ci95"), cluster_ci(furrow, groups)))
            brows[k]["raise_mean_of_up"] = dict(zip(("median", "ci95"), cluster_ci(raise_, groups)))
            brows[k]["_furrow"], brows[k]["_raise"] = furrow, raise_
        if prows:
            pitch[k] = dict(clips=len(prows), **dict(zip(("median_deg", "ci95"), cluster_ci(prows, pgroups))),
                            p25_50_75=np.percentile(prows, [25, 50, 75]).round(3).tolist())
    for k in ("negation", "control"):                 # brows during the clip's own headshakes, same baselines
        rows, groups = [], []
        for s, mine in by_session.items():
            ctrl = [r for r in mine if r["kind"] == "control" and "brow_median" in r]
            for r in mine:
                if r["kind"] != k or "brow_in_shake" not in r:
                    continue
                pool = [c for c in ctrl if c is not r]
                if len(pool) < 2:
                    continue
                base = {b: np.median([c["brow_median"][b] for c in pool]) for b in BROWS}
                rows.append({b: r["brow_in_shake"][b] - base[b] for b in BROWS}); groups.append(s)
        if rows:
            brows[f"{k}_in_headshake"] = dict(clips=len(rows), sessions=len(set(groups)), **{
                b: dict(zip(("median", "ci95"), cluster_ci([x[b] for x in rows], groups))) for b in BROWS})
    for k in ("negation", "wh", "yes_no"):
        if k in brows and "control" in brows:
            brows[k]["auc_vs_control"] = dict(
                furrow=auc(np.array(brows[k]["_furrow"]), np.array(brows["control"]["_furrow"])),
                raise_=auc(np.array(brows[k]["_raise"]), np.array(brows["control"]["_raise"])))
    for k in brows:
        brows[k].pop("_furrow", None); brows[k].pop("_raise", None)
    out.update(headshake=head, onset_proxy=onset, jitter_reference=jitter, brow_displacement=brows,
               pitch_displacement=pitch)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--negation-clips", type=int, default=1500)
    parser.add_argument("--controls", type=int, default=6)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0, help="first N chosen clips (a smoke)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--clips-output", type=Path, help="per-clip rows (JSON lines)")
    args = parser.parse_args(argv)
    from signtranslator.data.text_motion_dataset import R2Store
    store = R2Store(os.environ)
    raw = store.get(CSV_KEY)
    rows = list(csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"))
    components = json.loads(PLAN.read_text())["sample_components"]
    total = len(rows)
    rows = [r for r in rows if r["SENTENCE_NAME"] in components and components[r["SENTENCE_NAME"]] not in EXCLUDED_COMPONENTS]
    chosen, sample = choose(rows, args.negation_clips, args.controls)
    if args.limit:
        chosen = chosen[:args.limit]
    assert not any(components[r["SENTENCE_NAME"]] in EXCLUDED_COMPONENTS for r in chosen)
    print(f"{len(chosen)} clips from {sample['sessions']} sessions", flush=True)
    results, t0 = [], time.time()
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        for k, res in enumerate(pool.map(lambda r: measure(store, r), chosen)):
            results.append(res)
            if (k + 1) % 500 == 0:
                print(f"{k + 1}/{len(chosen)} {time.time() - t0:.0f}s", flush=True)
    summary = summarise(results)
    summary.update(kind="nmm-kinematics-v1", csv=dict(key=CSV_KEY, sha256=hashlib.sha256(raw).hexdigest(),
                                                      rows=total, kept_rows=len(rows)),
                   states=STATES, excluded_components=list(EXCLUDED_COMPONENTS), sample=sample,
                   partition="train", detector=dict(reversals=3, amplitude_deg=6., half_cycle_s=[.1, .6], smooth_hz=8.),
                   acceleration_filter=dict(savgol_window=SG_WINDOW, savgol_order=SG_ORDER))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=1, default=float) + "\n")
    if args.clips_output:
        args.clips_output.parent.mkdir(parents=True, exist_ok=True)
        args.clips_output.write_text("".join(json.dumps(r, default=float) + "\n" for r in results))
    print(json.dumps({k: summary[k] for k in ("by_kind", "headshake", "onset_proxy")}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
