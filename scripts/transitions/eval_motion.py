"""Held-out motion metrics of transitions: the learned model against the composition's linear join (crossfade) and
the minimum-jerk join, on real windows the model never saw (``build_windows.py``: How2Sign held-out videos, ASLLRP val
true between-sign transitions).

Every method fills the same gap between the same real context frames; the real gap frames are the reference.
Positions are the arm chain's forward kinematics (``transition_model.arm_points``), front-projected (x, y) and divided
by the nominal shoulder width (0.36 m), so they are in shoulder units as the project's wrist metrics are.

Per window, over the span from the last context frame before the gap to the first after it (n + 1 steps; jerk adds
one more real frame on each side):
- ``wrist_err``: mean wrist position error over the gap frames (shoulder units), both wrists;
- ``arm_err``: the same over elbows and wrists;
- ``finger_err``: mean geodesic angle error of the 30 finger rotations over valid gap frames (degrees);
- ``speed``: mean wrist speed (shoulder widths per second); reported as the ratio to real, pooled (sum of paths over
  sum of real paths) and as the mean |log ratio| per window;
- ``profile_r``: Pearson correlation of the wrist speed curve with real's (windows with n >= 4);
- ``jerk``: mean wrist jerk (third differences), reported as the pooled ratio to real;
- ``boundary``: the mean velocity jump at the two boundaries, |v(first gap step) - v(last context step)| + |v(first
  context step after) - v(last gap step)|.
Paired differences (learned minus linear, learned minus minimum-jerk) with 95% intervals by bootstrap over clips
(2,000 resamples, seed 0). Writes one JSON, refuses to overwrite.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]

SHOULDER = .36
FPS = 24.
METHODS = ("linear", "minimum_jerk", "learned")


def minimum_jerk_features(ctx_a, ok_a, ctx_b, ok_b, n: int) -> np.ndarray:
    """(n, JOINTS, 6) the quintic of ``composition_space.minimum_jerk_bridge`` on the modelled joints' features."""
    from signtranslator.generation.composition_space import quintic
    p0, p1 = ctx_a[-1].astype(np.float64), ctx_b[0].astype(np.float64)
    v0 = (p0 - ctx_a[-2]) * (ok_a[-1] & ok_a[-2])[..., None]
    v1 = (ctx_b[1] - p1) * (ok_b[1] & ok_b[0])[..., None]
    return quintic(p0, v0, p1, v1, n).astype(np.float32)


def project(values: np.ndarray) -> np.ndarray:
    from signtranslator.generation.compositional import _gram_schmidt
    v, _ = _gram_schmidt(values.astype(np.float64))
    return v.astype(np.float32)


def predictions(model, data: dict, batch: int = 256) -> dict:
    """{method: (W, G, JOINTS, 6)} projected gap features."""
    import torch
    from signtranslator.generation.transition_model import linear_features
    W, G = data["target"].shape[:2]
    out = {m: np.zeros_like(data["target"]) for m in METHODS}
    for w in range(W):
        n = int(data["n"][w])
        out["linear"][w, :n] = project(linear_features(data["ctx_a"][w, -1], data["ctx_b"][w, 0], n))
        out["minimum_jerk"][w, :n] = project(minimum_jerk_features(data["ctx_a"][w], data["ok_a"][w], data["ctx_b"][w],
                                                                   data["ok_b"][w], n))
    with torch.no_grad():
        for i in range(0, W, batch):
            sl = slice(i, min(W, i + batch))
            pred = model(torch.from_numpy(data["ctx_a"][sl]), torch.from_numpy(data["ok_a"][sl]),
                         torch.from_numpy(data["ctx_b"][sl]), torch.from_numpy(data["ok_b"][sl]),
                         torch.from_numpy(data["n"][sl].astype(np.int64))).numpy()
            out["learned"][sl] = project(pred)
    for w in range(W):
        n = int(data["n"][w])
        out["learned"][w, n:] = 0.
    return out


def points2d(values: np.ndarray) -> np.ndarray:
    """(..., JOINTS, 6) -> (..., 6, 2) arm chain positions in nominal shoulder units (front view)."""
    import torch
    from signtranslator.generation.transition_model import arm_points
    with torch.no_grad():
        p = arm_points(torch.from_numpy(values.astype(np.float32))).numpy()
    return p[..., :2] / SHOULDER


def geodesic(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from signtranslator.generation.motion_metrics import geodesic_degrees
    return geodesic_degrees(a.astype(np.float64), b.astype(np.float64))


def window_metrics(data: dict, gaps: dict) -> dict:
    """{method: {metric: (W,) per-window values}} plus "real" speed and jerk; NaN where a window can't be read."""
    from signtranslator.generation.transition_model import ARM_CHAIN, MODEL_BODY
    chain = [MODEL_BODY.index(j) for j in ARM_CHAIN]
    fingers = list(range(len(MODEL_BODY), len(MODEL_BODY) + 30))
    W = len(data["n"])
    names = ("wrist_err", "arm_err", "finger_err", "speed", "real_speed", "profile_r", "jerk", "real_jerk", "boundary",
             "real_boundary", "log_speed_ratio")
    out = {m: {k: np.full(W, np.nan) for k in names} for m in METHODS}
    for w in range(W):
        n = int(data["n"][w])
        a, b = data["ctx_a"][w], data["ctx_b"][w]
        oa, ob = data["ok_a"][w], data["ok_b"][w]
        tgt, okt = data["target"][w, :n], data["ok_t"][w, :n]
        # span: 2 context frames, gap, 2 context frames
        span_ok = np.concatenate([oa[-2:], okt, ob[:2]])[:, chain].all(-1)
        real_span = np.concatenate([a[-2:], tgt, b[:2]])
        pr = points2d(real_span)
        for m in METHODS:
            g = gaps[m][w, :n]
            span = np.concatenate([a[-2:], g, b[:2]])
            pg = points2d(span)
            gap_ok = span_ok[2:2 + n]
            if gap_ok.any():
                d = np.linalg.norm(pg[2:2 + n] - pr[2:2 + n], axis=-1)              # (n, 6)
                out[m]["wrist_err"][w] = d[gap_ok][:, 4:6].mean()
                out[m]["arm_err"][w] = d[gap_ok][:, 2:6].mean()
            fok = okt[:, fingers]
            if fok.any():
                out[m]["finger_err"][w] = geodesic(g[:, fingers], tgt[:, fingers])[fok].mean()
            if not span_ok.all():
                continue
            vg = np.diff(pg[:, 4:6], axis=0) * FPS                                    # (n + 3, 2, 2)
            vr = np.diff(pr[:, 4:6], axis=0) * FPS
            sg, sr = np.linalg.norm(vg, axis=-1), np.linalg.norm(vr, axis=-1)         # (n + 3, 2)
            inner = slice(1, n + 2)                                                    # the n + 1 steps of the gap
            out[m]["speed"][w] = sg[inner].mean()
            out[m]["real_speed"][w] = sr[inner].mean()
            out[m]["log_speed_ratio"][w] = np.log((sg[inner].mean() + 1e-3) / (sr[inner].mean() + 1e-3))
            if n >= 4:
                cg, cr = sg[inner].mean(1), sr[inner].mean(1)
                if cg.std() > 1e-9 and cr.std() > 1e-9:
                    out[m]["profile_r"][w] = np.corrcoef(cg, cr)[0, 1]
            jg = np.linalg.norm(np.diff(pg[:, 4:6], n=3, axis=0) * FPS ** 3, axis=-1)
            jr = np.linalg.norm(np.diff(pr[:, 4:6], n=3, axis=0) * FPS ** 3, axis=-1)
            out[m]["jerk"][w] = jg.mean()
            out[m]["real_jerk"][w] = jr.mean()
            out[m]["boundary"][w] = (np.linalg.norm(vg[1] - vg[0], axis=-1) + np.linalg.norm(vg[-1] - vg[-2], axis=-1)).mean()
            out[m]["real_boundary"][w] = (np.linalg.norm(vr[1] - vr[0], axis=-1) + np.linalg.norm(vr[-1] - vr[-2], axis=-1)).mean()
    return out


def summarise(per: dict, clip: np.ndarray, boot: int = 2000, seed: int = 0) -> dict:
    """Pooled summaries per method and paired differences with clip-bootstrap intervals."""
    clips = np.unique(clip)
    members = {c: np.flatnonzero(clip == c) for c in clips}

    def stats(m, idx):
        d = per[m]
        sp_ok = idx[~np.isnan(d["speed"][idx])]
        return dict(
            wrist_err=float(np.nanmean(d["wrist_err"][idx])), arm_err=float(np.nanmean(d["arm_err"][idx])),
            finger_err=float(np.nanmean(d["finger_err"][idx])),
            speed_ratio=float(np.nansum(d["speed"][sp_ok]) / np.nansum(d["real_speed"][sp_ok])),
            abs_log_speed=float(np.nanmean(np.abs(d["log_speed_ratio"][idx]))),
            profile_r=float(np.nanmean(d["profile_r"][idx])),
            jerk_ratio=float(np.nansum(d["jerk"][sp_ok]) / np.nansum(d["real_jerk"][sp_ok])),
            boundary_ratio=float(np.nansum(d["boundary"][sp_ok]) / np.nansum(d["real_boundary"][sp_ok])))
    all_idx = np.arange(len(clip))
    point = {m: stats(m, all_idx) for m in METHODS}
    rng = np.random.default_rng(seed)
    draws = {m: [] for m in METHODS}
    for _ in range(boot):
        pick = rng.choice(clips, len(clips))
        idx = np.concatenate([members[c] for c in pick])
        for m in METHODS:
            draws[m].append(stats(m, idx))
    out = dict(windows=int(len(clip)), clips=int(len(clips)), methods={})
    for m in METHODS:
        out["methods"][m] = {k: dict(value=round(v, 4), ci95=[round(float(np.quantile([d[k] for d in draws[m]], q)), 4)
                                                            for q in (.025, .975)]) for k, v in point[m].items()}
    out["paired"] = {}
    for base in ("linear", "minimum_jerk"):
        out["paired"][f"learned_minus_{base}"] = {
            k: dict(value=round(point["learned"][k] - point[base][k], 4),
                    ci95=[round(float(np.quantile([a[k] - b[k] for a, b in zip(draws["learned"], draws[base])], q)), 4)
                          for q in (.025, .975)]) for k in point["learned"]}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--model-sha256")
    p.add_argument("--windows", nargs="+", required=True, help="name=path.npz pairs")
    p.add_argument("--output-file", required=True)
    args = p.parse_args(argv)
    if Path(args.output_file).exists():
        raise SystemExit(f"{args.output_file} exists")
    import torch
    torch.set_num_threads(1)
    from signtranslator.generation.transition_model import load_model
    model = load_model(args.model, args.model_sha256)
    result = dict(kind="transition-motion-eval", model=args.model, model_sha256=args.model_sha256, sets={})
    for spec in args.windows:
        name, path = spec.split("=", 1)
        with np.load(path, allow_pickle=False) as z:
            data = {k: z[k] for k in ("ctx_a", "ok_a", "target", "ok_t", "ctx_b", "ok_b", "n", "clip")}
        gaps = predictions(model, data)
        per = window_metrics(data, gaps)
        result["sets"][name] = summarise(per, data["clip"])
        result["sets"][name]["gap_frames"] = dict(median=float(np.median(data["n"])), mean=float(np.mean(data["n"])))
        print(name, json.dumps({m: {k: v["value"] for k, v in s.items()} for m, s in result["sets"][name]["methods"].items()}),
              flush=True)
    tmp = Path(args.output_file).with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=1))
    os.replace(tmp, args.output_file)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
