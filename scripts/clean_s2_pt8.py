"""Clean retrain stage 2, pre-test PT8 (``reports/clean_retrain_s2_prep_bars.md``): guard N's limit and power.

Report only; trains and generates nothing; no instrument. Measures (``signtranslator/eval/nonmanual_activity.py``):
face-channel velocity RMS and blink events per second. C/W = ratio of the pooled means over entries, 95% interval by
paired entry bootstrap (10,000, seed 0).

Sibling pairs:
- (i) R16 step 10000 against W14b step 30000: each D20 entry's best-of-16 chosen sample (``chosen["16"]``) in the stored
  word caches. **The no-gains R16 cache (``cache-r16-nogains-r10``) has states but no ``index.json`` in the store**, so
  its chosen samples and their SHA-256 cannot be pinned; the gained caches ``cache-r16-r10`` and ``cache-w14b-r10`` are
  used for both arms instead. d2's accepted gains (``1437b965…``) scale body, left_hand and right_hand only, so the face
  and blink channels these measures read are the decoder's own (checked: ``--check-gains`` compares the W14b face and
  blink of entries whose gained and no-gains choices are the same sample).
- (ii) T-c′ against d2 pre-gain round trips of the same ASLLVD and RIT train clips (PT1's ``rows.json``), measured on
  the source clip's face / blink validity; per entry the mean over its clips.

Limit L0 = min(1.4, the largest max(hi, 1/lo) over both pairs and both measures). Power: P(N passes | C = W) at 600
entries x 16 samples, simulated from PT2's 16 W14b samples per entry (``--w14b-samples``): each simulated read draws 600
entries with replacement, and for each arm 16 samples with replacement from that entry's 16; both measures' paired
entry-bootstrap intervals (``--inner`` resamples) must lie inside [1/L, L]. If P < 0.90 at L0, L is raised to the
smallest value (grid 0.001) giving 0.90, capped at 1.4. Bar: such an L <= 1.4 exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.eval import nonmanual_activity as N  # noqa: E402

A = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/phase-a"
CACHES = {"R16": (f"{A}/cache-r16-r10/index.json", "37c61da10bef5d97c8fe78d15e6c4c2ba514242593195f04dc8933d21d7aaecd"),
          "W14b": (f"{A}/cache-w14b-r10/index.json", "d316d544b3a76099e6b5960a8c521ec57aa232f583379b09043b8ec17fc9756a")}
NOGAINS_W14B = (f"{A}/cache-w14b-nogains-r10/index.json", "507ee9cc8f436107863d203ec844e46114d55d7a053883f030d901b07c7f137b")
CAP = 1.4
POWER_BAR = .90
ENTRIES, SAMPLES = 600, 16
MEASURES = ("face_rms", "blink_rate")
FPS = 24.


def fetch_json(store, key, sha):
    raw = store.get(key)
    if hashlib.sha256(raw).hexdigest() != sha:
        raise SystemExit(f"{key}: SHA-256 differs from {sha}")
    return json.loads(raw)


def activity_of(store, cache, key, sha):
    from signtranslator.data_engineering.corpus_manifest import load_sample
    record = dict(sign=key, continuous=dict(status="converted", state_key=key, state_sha256=sha,
                                            available_channels=["face", "blink"]))
    state = load_sample(record, "continuous", cache=cache, fetch=store.get)
    return N.state_activity(state, FPS), state


def run_siblings(args) -> int:
    from signtranslator.data.text_motion_dataset import R2Store
    from signtranslator.data_engineering.corpus_manifest import ContentCache
    store = R2Store(os.environ)
    cache = ContentCache(Path(args.cache_dir), 300_000_000)
    idx = {arm: fetch_json(store, *CACHES[arm]) for arm in CACHES}
    rows = {arm: {e["entry"]: e["chosen"]["16"] for e in idx[arm]["entries"]} for arm in idx}
    shared = sorted(set(rows["R16"]) & set(rows["W14b"]))
    out = dict(caches={arm: dict(key=k, sha256=s, checkpoint=idx[arm]["settings"]["checkpoint_key"])
                       for arm, (k, s) in CACHES.items()}, entries={})
    started = time.time()
    for k, e in enumerate(shared):
        out["entries"][e] = {arm: activity_of(store, cache, rows[arm][e]["state_key"], rows[arm][e]["state_sha256"])[0]
                             for arm in ("R16", "W14b")}
        if (k + 1) % 100 == 0:
            print(f"{k + 1}/{len(shared)} entries, {time.time() - started:.0f} s", flush=True)
    if args.check_gains:
        nog = fetch_json(store, *NOGAINS_W14B)
        nrows = {e["entry"]: e["chosen"]["16"] for e in nog["entries"]}
        same, diffs = 0, []
        for e in shared[:args.check_gains]:
            if e in nrows and nrows[e]["index"] == rows["W14b"][e]["index"]:
                _, a = activity_of(store, cache, rows["W14b"][e]["state_key"], rows["W14b"][e]["state_sha256"])
                _, b = activity_of(store, cache, nrows[e]["state_key"], nrows[e]["state_sha256"])
                same += 1
                for ch in ("face", "blink"):
                    diffs.append(float(np.max(np.abs(a.channels[ch].values - b.channels[ch].values))))
        out["gains_check"] = dict(entries_same_sample=same, max_abs_face_blink_difference=max(diffs) if diffs else None,
                                  nogains_index=dict(key=NOGAINS_W14B[0], sha256=NOGAINS_W14B[1]))
    Path(args.output).write_text(json.dumps(out))
    print(json.dumps(dict(entries=len(shared), seconds=round(time.time() - started, 1),
                          gains_check=out.get("gains_check"))), flush=True)
    return 0


def per_eye_blink_rate(values, valid, fps: float = FPS) -> float | None:
    """PT2's (copy_share.nonmanual) blink definition: up-crossings of 0.5 counted per eye, averaged over the eyes, per
    second. Used only to compare with this module's two-eye-mean definition."""
    v = np.asarray(values, float).reshape(len(values), -1)
    ok = np.asarray(valid).reshape(len(values), -1).all(1)
    if len(v) == 0:
        return None
    pair = ok[1:] & ok[:-1]
    events = [int((pair & (v[:-1, k] < .5) & (v[1:, k] >= .5)).sum()) for k in range(v.shape[1])]
    return float(np.mean(events)) / (len(v) / fps)


def run_blink_definitions(args) -> int:
    """Both blink definitions on the stored W14b cache samples (the chosen best-of-16 per D20 entry)."""
    from signtranslator.data.text_motion_dataset import R2Store
    from signtranslator.data_engineering.corpus_manifest import ContentCache
    store = R2Store(os.environ)
    cache = ContentCache(Path(args.cache_dir), 300_000_000)
    idx = fetch_json(store, *CACHES["W14b"])
    mine, theirs, face_mine, face_theirs = [], [], [], []
    for e in idx["entries"]:
        c = e["chosen"]["16"]
        act, state = activity_of(store, cache, c["state_key"], c["state_sha256"])
        b = state.channels["blink"]
        mine.append(act["blink_rate"]); theirs.append(per_eye_blink_rate(b.values, b.valid))
        f = state.channels["face"]
        ok = np.asarray(f.valid).reshape(len(f.values), -1).all(1)
        v = np.asarray(f.values, float).reshape(len(f.values), -1)
        pair = ok[1:] & ok[:-1]
        face_mine.append(act["face_rms"])
        face_theirs.append(float(np.sqrt(np.mean(((v[1:] - v[:-1])[pair] * FPS) ** 2))) if pair.any() else None)
    m, t = np.array(mine, float), np.array(theirs, float)
    fm = np.array([x for x, y in zip(face_mine, face_theirs) if x is not None and y is not None])
    ft = np.array([y for x, y in zip(face_mine, face_theirs) if x is not None and y is not None])
    out = dict(states=len(m), blink_mean_two_eye_mean_signal=float(m.mean()), blink_mean_per_eye=float(t.mean()),
               blink_ratio_of_means=float(m.mean() / t.mean()), blink_correlation=float(np.corrcoef(m, t)[0, 1]),
               blink_identical_share=float(np.mean(np.isclose(m, t))),
               face_max_abs_difference=float(np.max(np.abs(fm - ft))) if len(fm) else None)
    Path(args.output).write_text(json.dumps(out, indent=1))
    print(json.dumps(out), flush=True)
    return 0


def pair_intervals(c_rows, w_rows) -> dict:
    """{measure: ratio_interval} of C/W from (entry, activity dict) rows."""
    out = {}
    for m in MEASURES:
        out[m] = N.ratio_interval(N.entry_means([(e, a[m]) for e, a in c_rows]), N.entry_means([(e, a[m]) for e, a in w_rows]))
    return out


def limit_from(intervals: dict) -> dict:
    """L0 = min(1.4, max over pairs and measures of max(hi, 1/lo))."""
    devs = {f"{p}/{m}": N.deviation(iv) for p, d in intervals.items() for m, iv in d.items()}
    raw = max(devs.values())
    return dict(deviations=devs, largest=raw, L0=min(CAP, raw))


def load_w14b_samples(path: str) -> dict[str, np.ndarray]:
    """{entry: (samples, 2) array of (face_rms, blink_rate)} from fork B's file: either {"entries": {entry: [rows]}} or
    {"rows": [{"entry", "face_rms", "blink_rate"}]} or a plain list of such rows. Samples with a None value are dropped."""
    data = json.loads(Path(path).read_text())
    rows = []
    if isinstance(data, dict) and isinstance(data.get("entries"), dict):
        for e, samples in data["entries"].items():
            rows += [dict(s, entry=e) for s in samples]
    elif isinstance(data, dict) and "rows" in data:
        rows = data["rows"]
    elif isinstance(data, dict):                  # fork B's file (clean_s2_pt2.py): {entry: [per-sample dicts]}
        for e, samples in data.items():
            rows += [dict(s, entry=e) for s in samples]
    else:
        rows = data
    out: dict[str, list] = {}
    for r in rows:
        face = r.get("face_rms", r.get("face_velocity_rms"))
        blink = r.get("blink_rate", r.get("blink_events_per_s"))
        if face is None or blink is None:
            continue
        out.setdefault(r["entry"], []).append((float(face), float(blink)))
    return {e: np.array(v) for e, v in sorted(out.items())}


def simulate_power(samples: dict[str, np.ndarray], *, entries: int = ENTRIES, per_entry: int = SAMPLES, sims: int = 1000,
                   inner: int = 2000, seed: int = 0) -> np.ndarray:
    """(sims,) the larger of the two measures' interval deviations max(hi, 1/lo) under C = W; N passes at limit L iff
    the value <= L."""
    rng = np.random.default_rng(seed)
    keys = list(samples)
    out = np.empty(sims)
    q = [.025, .975]
    for s in range(sims):
        pick = rng.integers(0, len(keys), size=entries)
        means = {}
        for arm in ("C", "W"):
            m = np.empty((entries, 2))
            for k, e in enumerate(pick):
                x = samples[keys[e]]
                m[k] = x[rng.integers(0, len(x), size=per_entry)].mean(0)
            means[arm] = m
        idx = rng.integers(0, entries, size=(inner, entries))
        worst = 0.
        for j in range(2):
            num, den = means["C"][idx, j].mean(1), means["W"][idx, j].mean(1)
            if (den <= 0).any():
                worst = float("inf")
                break
            lo, hi = np.quantile(num / den, q)
            worst = max(worst, hi, 1. / lo if lo > 0 else float("inf"))
        out[s] = worst
    return out


def decide_limit(worst: np.ndarray, L0: float) -> dict:
    """P(N passes | C = W) at L0; if below 0.90, the smallest L (grid 0.001) reaching 0.90, capped at 1.4."""
    p0 = float(np.mean(worst <= L0))
    if p0 >= POWER_BAR:
        return dict(L=round(L0, 4), power=p0, raised=False, passes=True)
    grid = np.round(np.arange(1., CAP + 1e-9, .001), 3)
    ok = [L for L in grid if L >= L0 and np.mean(worst <= L) >= POWER_BAR]
    if not ok:
        return dict(L=None, power_at_cap=float(np.mean(worst <= CAP)), power_at_L0=p0, raised=True, passes=False)
    L = float(ok[0])
    return dict(L=L, power=float(np.mean(worst <= L)), power_at_L0=p0, raised=True, passes=True)


def run_analyse(args) -> int:
    pt1 = json.loads(Path(args.pt1_rows).read_text())
    sib = json.loads(Path(args.siblings).read_text())
    rows = pt1["rows"]
    intervals = {
        "R16_vs_W14b": pair_intervals([(e, v["R16"]) for e, v in sib["entries"].items()],
                                      [(e, v["W14b"]) for e, v in sib["entries"].items()]),
        "Tc_prime_vs_d2": pair_intervals([(r["entry"], r["Tc_prime"]) for r in rows], [(r["entry"], r["d2"]) for r in rows]),
    }
    report_only = {
        "Tc_prime_vs_real": pair_intervals([(r["entry"], r["Tc_prime"]) for r in rows], [(r["entry"], r["real"]) for r in rows]),
        "d2_vs_real": pair_intervals([(r["entry"], r["d2"]) for r in rows], [(r["entry"], r["real"]) for r in rows]),
    }
    lim = limit_from(intervals)
    blink_zero = {arm: float(np.mean([v[arm]["blink_rate"] == 0 for v in sib["entries"].values()])) for arm in ("R16", "W14b")}
    blink_zero["Tc_prime"] = float(np.mean([r["Tc_prime"]["blink_rate"] == 0 for r in rows]))
    blink_zero["d2"] = float(np.mean([r["d2"]["blink_rate"] == 0 for r in rows]))
    blink_zero["real"] = float(np.mean([r["real"]["blink_rate"] == 0 for r in rows]))
    report = dict(kind="clean-retrain-s2-pt8", bars="reports/clean_retrain_s2_prep_bars.md (e72a41f) PT8",
                  sibling_caches=sib["caches"], gains_check=sib.get("gains_check"),
                  deviation_from_bar="pair (i) reads the gained caches cache-r16-r10 / cache-w14b-r10: the no-gains R16 "
                                     "cache has no index.json in the store (its chosen samples and SHA-256 cannot be "
                                     "pinned); d2's gains touch body and hands only, so face and blink are unchanged",
                  blink_scale="two eyes per frame, each in [0, 1] (MediaPipe blendshape-style weights); ASLLVD/RIT "
                              "real clips sampled 0.05-0.75",
                  intervals=intervals, report_only=report_only, share_of_states_with_no_blink_event=blink_zero,
                  limit=lim, tc_d2_clips=len(rows), sibling_entries=len(sib["entries"]))
    if args.blink_definitions and Path(args.blink_definitions).exists():
        report["power_input_blink_definition"] = dict(
            note="PT2's per-sample file (clean_s2_pt2.py, copy_share.nonmanual) counts blink up-crossings per eye and "
                 "averages them; this module counts up-crossings of the two-eye mean. The power simulation reads PT2's "
                 "values as they are (its face RMS is the same measure on all-valid generated frames). Both definitions "
                 "on the stored W14b cache samples:",
            comparison=json.loads(Path(args.blink_definitions).read_text()))
    if args.w14b_samples and Path(args.w14b_samples).exists():
        samples = load_w14b_samples(args.w14b_samples)
        started = time.time()
        worst = simulate_power(samples, sims=args.sims, inner=args.inner)
        report["power"] = dict(source=args.w14b_samples,
                               source_sha256=hashlib.sha256(Path(args.w14b_samples).read_bytes()).hexdigest(),
                               entries_in_source=len(samples), samples_per_entry=sorted({len(v) for v in samples.values()}),
                               simulated=dict(entries=ENTRIES, samples=SAMPLES, sims=args.sims, inner_bootstrap=args.inner),
                               worst_deviation_quantiles={str(q): float(np.quantile(worst, q)) for q in (.5, .8, .9, .95)},
                               seconds=round(time.time() - started, 1), **decide_limit(worst, lim["L0"]))
        report["decision"] = dict(passes=report["power"]["passes"], L=report["power"]["L"],
                                  rule="a limit L <= 1.4 with P(N passes | C = W) >= 0.90 at 600 x 16 exists")
    else:
        report["power"] = dict(computed=False, reason=f"PT2's W14b samples file {args.w14b_samples} not present")
        report["decision"] = dict(passes=None, L=None, note="power not computed: the bar cannot be judged")
    Path(args.output_file).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(dict(limit=lim, decision=report["decision"]), indent=1), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("siblings")
    s.add_argument("--cache-dir", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--check-gains", type=int, default=200)
    a = sub.add_parser("analyse")
    a.add_argument("--pt1-rows", required=True)
    a.add_argument("--siblings", required=True)
    a.add_argument("--w14b-samples")
    a.add_argument("--blink-definitions", help="the blink-definitions output (report)")
    a.add_argument("--sims", type=int, default=1000)
    a.add_argument("--inner", type=int, default=2000)
    a.add_argument("--output-file", required=True)
    b = sub.add_parser("blink-definitions")
    b.add_argument("--cache-dir", required=True)
    b.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    return dict(siblings=run_siblings, analyse=run_analyse, **{"blink-definitions": run_blink_definitions})[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
