"""Join headroom on D20 (report only, local CPU, R2 read-only): what do the composition's linear joins cost real signing?

For every D20 sentence with words, the stored a10 read (``round20/phase-a/a10-predicted-gains-r10-shard0.json``, the
official form's D20 read) holds the true-length plan of the composition: core and gap frames that tile the real clip
exactly (fitted plans have no lead or trail). This script lays that plan over the **real** sentence and replaces every
gap's frames by the composition's own join (``compositional.bridge``: linear on each channel's manifold, from the last
frame before the gap to the first after it), keeping every real frame outside the gaps. The difference real minus that
form is what linear joins cost when the cores are real: the most a perfect transition model could give back.

Forms read by back-translator v1 (``back-translator-kp2d-uwb-ft-v1``, the declared path, blocks of 32 as the run):
- ``real`` and ``blank``: anchors, checked against the stored per-clip likelihoods;
- ``joined_plan``: the composition's gaps at the plan's positions (primary);
- ``joined_plan_mj``: the same gaps, minimum-jerk joins (``composition_space.minimum_jerk_bridge``, the round-15 knob);
- ``joined_aligned``: each gap moved by up to ``--shift`` frames to where a straight line fits the real motion best
  (smallest wrist and hand error of the linear bridge), greedy left to right, windows kept apart by at least one frame.
  This favours the joins: the plan's positions ignore where real signs begin and end, so they also cut through signs,
  and the aligned form is the lower estimate.

Per clip: the v1 per-token likelihood of the own reference (and of a deranged reference, as the run stores), and the
beam-4 hypothesis of every joined form. Writes one JSON, refuses to overwrite. Never reads C20, the reserve, How2Sign
test or c00: D20 only (``comp_a_lib.require_d20``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]

FPS = 24.
O = "acquisition/2026-10-17-v1/youtube-asl-v1"
EVAL_MIX = f"{O}/round10-mixed-v1/manifest.json"
EVAL_MIX_SHA = "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"
STORED_SHARD = f"{O}/round20/phase-a/a10-predicted-gains-r10-shard0.json"
STORED_SHARD_SHA = "659b4f0050e19c0e27e5f924dc56f172ffe9d726330fc1246ebbe886b56cbc49"
TRANSLATOR_RUN = "back-translator-kp2d-uwb-ft-v1"
FORM = "core_crossfade"
HAND_POINTS = tuple(range(6, 48))
WRISTS = (4, 5)


# ---- pure logic ------------------------------------------------------------------------------------------------------

def plan_windows(cores, gaps) -> list[tuple[int, int]]:
    """[start, stop) of every gap of a lead- and trail-free plan, in frames from the clip's start."""
    out, t = [], 0
    for k, c in enumerate(cores):
        t += int(c)
        if k < len(gaps):
            out.append((t, t + int(gaps[k])))
            t += int(gaps[k])
    return out


def bridge_error(points: np.ndarray, valid: np.ndarray, start: int, stop: int) -> float:
    """Mean distance between the real points on [start, stop) and the straight line from frame start - 1 to frame stop
    (the linear join's path), over the wrists and hand points valid at both ends and inside."""
    a, b = start - 1, stop
    n = stop - start
    if n <= 0:
        return 0.
    w = (np.arange(n) + 1.) / (n + 1.)
    line = (1 - w)[:, None, None] * points[a][None] + w[:, None, None] * points[b][None]
    joints = list(WRISTS) + list(HAND_POINTS)
    ok = valid[start:stop][:, joints] & valid[a, joints][None] & valid[b, joints][None]
    if not ok.any():
        return 0.
    d = np.linalg.norm(points[start:stop][:, joints] - line[:, joints], axis=-1)
    return float(d[ok].mean())


def aligned_windows(windows, frames: int, points, valid, shift: int) -> list[tuple[int, int]]:
    """Each window moved by d in [-shift, shift] to its smallest ``bridge_error``, greedy left to right: a window starts
    at least one frame after the previous one stops, at frame 1 or later, stops at frame ``frames`` - 1 or earlier (so
    both endpoints are real frames) and leaves the next window room to start within its own range. Ties keep the
    smaller |d| (then the earlier). With no room left (a last core shorter than the shift), the window starts right
    after the previous one and is cut at the clip's last frame."""
    out, floor = [], 1
    for k, (a, b) in enumerate(windows):
        n = b - a
        nxt = windows[k + 1][0] if k + 1 < len(windows) else frames
        best = None
        for d in sorted(range(-shift, shift + 1), key=lambda x: (abs(x), x)):
            s, e = a + d, b + d
            if s < floor or e > frames - 1 or (k + 1 < len(windows) and e > nxt + shift - 1):
                continue
            err = bridge_error(points, valid, s, e) if n else 0.
            if best is None or err < best[0] - 1e-12:
                best = (err, s, e)
        if best is None:                                  # no room: start right after the previous one, never past the end
            s = floor
            e = min(s + n, frames - 1)
        else:
            _, s, e = best
        out.append((s, e))
        floor = e + 1
    return out


def windows_plan(windows, frames: int) -> dict:
    """The plan (cores and gaps, no lead or trail) whose gaps are ``windows``: every frame outside them is a core."""
    cores, gaps, t = [], [], 0
    for s, e in windows:
        if s < t:
            raise ValueError("windows overlap")
        cores.append(s - t)
        gaps.append(e - s)
        t = e
    cores.append(frames - t)
    return dict(cores=cores, gaps=gaps, lead=0, trail=0, frames=frames)


def joined(state, plan: dict, mode: str = "linear", model=None):
    """``state`` with every gap of ``plan`` replaced by the composition's join between the real frames around it
    (``compositional.render`` over the real clip cut at the plan: cores at their own length, so they are untouched).
    A zero-frame core (two gaps meeting) is merged into one gap."""
    from signtranslator.generation.compositional import render, take_frames
    cores, gaps = list(plan["cores"]), list(plan["gaps"])
    # merge empty cores (never at the ends: windows start at frame 1 and stop at frames - 1)
    while 0 in cores[1:-1]:
        k = cores.index(0, 1)
        gaps[k - 1:k + 1] = [gaps[k - 1] + gaps[k]]
        del cores[k]
    if cores[0] < 1 or cores[-1] < 1:
        raise ValueError("a join at the clip's edge")
    pieces, t = [], 0
    for k, c in enumerate(cores):
        pieces.append(take_frames(state, np.arange(t, t + c)))
        t += c + (gaps[k] if k < len(gaps) else 0)
    parts = dict(cores=pieces, transitions=[None] * (len(pieces) - 1), lead=(state, 0), trail=(state, len(state.timestamps) - 1))
    fitted = dict(cores=cores, gaps=gaps, lead=0, trail=0, frames=plan["frames"])
    if model is not None:                        # learned joins (transition_model.render_learned) between real cores
        from signtranslator.generation.transition_model import render_learned
        out = render_learned(parts, fitted, model, sample_id=f"joined-learned:{state.sample_id}")
    else:
        out = render(parts, fitted, bridge_mode=mode, sample_id=f"joined:{state.sample_id}")
    if len(out.timestamps) != len(state.timestamps):
        raise AssertionError("joined length")
    return out


def d20_records(store, cache_dir: Path) -> list[dict]:
    """D20's 500 manifest records (sign, text, continuous state key and SHA-256), checked against D20's pin and the
    evaluation mix exactly as the run checks them. The manifest is large (about 1.2 GB resident), so the first call
    saves the slice to ``cache_dir/d20-records.json`` (keyed by both pins) and later calls read it."""
    from comp_a_lib import D20_KEY, D20_SHA, check_d20_payload, require_d20
    require_d20(D20_KEY, D20_SHA)
    path = Path(cache_dir) / f"d20-records-{D20_SHA[:12]}-{EVAL_MIX_SHA[:12]}.json"
    if path.exists():
        return json.loads(path.read_text())
    from round20_lib import load_sentence_set
    from s2_lib import check_read_records, load_manifest_at
    manifest = load_manifest_at(store, EVAL_MIX, EVAL_MIX_SHA)
    raw = store.get(D20_KEY)
    if hashlib.sha256(raw).hexdigest() != D20_SHA:
        raise SystemExit("D20 differs from its pin")
    payload = json.loads(raw)
    check_d20_payload(payload)
    val = load_sentence_set(payload, manifest, EVAL_MIX, EVAL_MIX_SHA)[:500]
    check_read_records(val)
    out = [dict(sign=r["sign"], text=r["text"], continuous=dict(state_key=r["continuous"]["state_key"],
                                                                state_sha256=r["continuous"]["state_sha256"])) for r in val]
    path.write_text(json.dumps(out))
    return out


# ---- the run -----------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--clips", type=int, default=500)
    p.add_argument("--shift", type=int, default=6)
    p.add_argument("--block", type=int, default=32)
    p.add_argument("--infer-batch", type=int, default=8, help="states per forward pass (memory; the anchors are checked)")
    p.add_argument("--no-translate", action="store_true")
    p.add_argument("--records-only", action="store_true", help="only cache D20's records (one process, then exit)")
    p.add_argument("--model", help="a transition model: the joined forms are read with linear and learned joins")
    p.add_argument("--model-sha256")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--output-file", required=True)
    args = p.parse_args(argv)
    out_path = Path(args.output_file)
    if out_path.exists():
        raise SystemExit(f"{out_path} exists")
    import torch
    torch.set_num_threads(1)
    from comp_a_lib import D20_KEY, D20_SHA
    from evaluate_text_to_motion import at_rate, blanked, load_state
    import score_back_translation as sbt
    from signtranslator.data.keypoints2d import from_state, normalise
    from train_text_to_motion import make_store
    from tcommon import CachingStore, load_v1_lean
    store = CachingStore(make_store("r2"), Path(args.cache_dir))
    val = d20_records(store, Path(args.cache_dir))
    if args.records_only:
        return 0
    shard_raw = store.get(STORED_SHARD)
    if hashlib.sha256(shard_raw).hexdigest() != STORED_SHARD_SHA:
        raise SystemExit("the stored a10 shard differs from its pin")
    shard = json.loads(shard_raw)
    del shard_raw
    rows = {c["clip"]: c for c in shard["clips"]}
    texts = shard["texts"]
    perm = shard["reference_derangement"]
    if [v["sign"] for v in val] != shard["signs"]:
        raise SystemExit("D20 order differs from the stored read")
    kp = json.loads(store.get(f"training-runs/{TRANSLATOR_RUN}/best.json"))["checkpoint_key"]
    tmodel = None
    if args.model:
        from signtranslator.generation.transition_model import load_model
        tmodel = load_model(args.model, args.model_sha256)
    translator, kind = load_v1_lean(store, kp, Path(args.cache_dir))
    clips = list(range(args.start, min(500, args.start + args.clips)))
    result = dict(kind="transitions-join-headroom", settings=dict(vars(args), stored_shard=STORED_SHARD,
                  stored_shard_sha256=STORED_SHARD_SHA, translator=kp, d20=D20_KEY, d20_sha256=D20_SHA), clips=[])
    clock = time.time()
    for b0 in range(0, len(clips), args.block):
        group = clips[b0:b0 + args.block]
        names = ("real", "blank") + (("joined_plan", "joined_plan_learned", "joined_aligned", "joined_aligned_learned")
                                     if tmodel is not None else ("joined_plan", "joined_plan_mj", "joined_aligned"))
        forms = {k: [] for k in names}
        meta = []
        for i in group:
            row = rows[i]
            real = at_rate(load_state(store, val[i]["continuous"]["state_key"], val[i]["continuous"]["state_sha256"]), FPS)
            T = len(real.timestamps)
            plan = (row["plans"].get(FORM) or {}).get("round20")
            info = dict(clip=i, sign=row["sign"], frames=T)
            if plan is None or plan["fit"] != "fitted" or sum(plan["cores"]) + sum(plan["gaps"]) != T or T != row["frames_reference"]:
                info["skipped"] = "no fitted plan tiling the clip"
                meta.append(info)
                continue
            windows = plan_windows(plan["cores"], plan["gaps"])
            windows = [(s, e) for s, e in windows if e > s]
            if not windows or windows[0][0] < 1 or windows[-1][1] > T - 1:
                info["skipped"] = "no interior join"
                meta.append(info)
                continue
            pts, ok = from_state(real)
            pts = normalise(pts, ok, y_down=False, hands_local=False)
            aligned = aligned_windows(windows, T, pts, ok, args.shift)
            plan_p, plan_a = windows_plan(windows, T), windows_plan(aligned, T)
            forms["real"].append(real)
            forms["blank"].append(blanked([real])[0])
            forms["joined_plan"].append(joined(real, plan_p))
            forms["joined_aligned"].append(joined(real, plan_a))
            if tmodel is None:
                forms["joined_plan_mj"].append(joined(real, plan_p, "minimum-jerk"))
            else:
                forms["joined_plan_learned"].append(joined(real, plan_p, model=tmodel))
                forms["joined_aligned_learned"].append(joined(real, plan_a, model=tmodel))
            info.update(joins=len(windows), join_frames=int(sum(e - s for s, e in windows)),
                        error_plan=float(np.mean([bridge_error(pts, ok, s, e) for s, e in windows])),
                        error_aligned=float(np.mean([bridge_error(pts, ok, s, e) for s, e in aligned])),
                        moved=int(sum(a != b for a, b in zip(windows, aligned))))
            meta.append(info)
        live = [m for m in meta if "skipped" not in m]
        ids = [m["clip"] for m in live]
        if ids:
            own = {name: sbt.reference_log_likelihood(translator, kind, states, [texts[i] for i in ids],
                                                         batch=args.infer_batch)
                   for name, states in forms.items()}
            wrong = {name: sbt.reference_log_likelihood(translator, kind, states, [texts[perm[i]] for i in ids],
                                                           batch=args.infer_batch)
                     for name, states in forms.items() if name != "blank"}
            hyps = {}
            if not args.no_translate:
                for name in [f for f in forms if f.startswith("joined")] + (["real"] if b0 == 0 else []):
                    hyps[name] = sbt.translate(translator, kind, forms[name], batch=args.infer_batch)
            for k, m in enumerate(live):
                m["likelihood"] = {name: [own[name][k]["per_token"], (wrong[name][k]["per_token"] if name in wrong else None),
                                          own[name][k]["tokens"]] for name in forms}
                m["stored"] = {name: rows[m["clip"]]["likelihood"][name] for name in ("real", "blank")}
                m["hypotheses"] = {name: h[k] for name, h in hyps.items()}
                m["stored_real_hypothesis"] = rows[m["clip"]]["hypotheses"]["real"]
        result["clips"] += meta
        print(f"block {b0 // args.block}: {len(ids)} clips, {time.time() - clock:.0f} s, "
              f"rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB", flush=True)
    result["texts"] = {str(i): texts[i] for i in clips}
    result["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    tmp = out_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result))
    os.replace(tmp, out_path)
    print("done", out_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
