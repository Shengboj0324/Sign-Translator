"""Clean retrain stage 2, PT9 (reports/clean_retrain_s2_rule_bars.md, d2aa3fb): W's stage-2 form on the wrist research's
second development set, a measurement feeding PT6. Report only, local CPU; nothing is written to the store.

**Material:** ``wrist_comp/devset.subset(600)`` (600 captions of the L-confirm read's spent set, 220 videos) and dev draws
217-220 of stored W14b best-of-16 words (``devset.draw_words``). Nothing of S, the fresh news sets, FLEURS, C20, D20 or How2Sign val or
test is read.

**Forms:**
- ``control``: RC0 v6's form: the stored R+P+L words and T* frames (``devset.subset``), composed by
  ``wrist_comp.engine.compose_variant`` with FL0.1 (``{"freeze": {"left": 0.1}}``), finger filter 5 Hz order 4. Its raw
  wrist levels must reproduce the research's 1.522 / 1.526 / 1.518 within 0.002 (the bar), and its recomputed T* frames
  must equal the stored frames on every caption (this script's timing path, checked).
- ``w_clean``: the stage-2 read's W arm. R+P+L over r-clean (no gate-admitted word; L re-pointed over r-clean), T*
  frames under a clean bundle (r-clean vocabulary, the clean stage-2 model ``clean_s2_refits.fit_model_clean``, clean
  core fractions), FL0.1, the finger filter; the same stored words. A caption with a word absent from a draw's cache is
  left out of that draw and counted.

**Measures:** raw and 3 Hz wrist sums (``wrist_comp.decompose.both_rates``); for ``w_clean`` also instrument v1's
per-token likelihood of the own caption, the partner caption (``devset.derangement``) and the blank at the form's own
length. Writes one JSON of rows (refuses to overwrite); ``summarise`` turns it into levels, margins, two-way intervals
and the one-sample adjustment (D20 a0 against a4 n16).
"""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "transitions"), str(ROOT / "scripts" / "wrist_comp")]

FPS = 24.
FL01 = {"freeze": {"left": .1}}
CONTROL_LEVELS = {"pooled": 1.522, "left": 1.526, "right": 1.518}      # reports/wrist_composition_research.md section 0 (FL0.1, dev)
CONTROL_TOL = .002
TRANSLATOR_RUN = "back-translator-kp2d-uwb-ft-v1"
R20 = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/phase-a"
A0 = (f"{R20}/a0-w14b-r10.json", None)
A4 = (f"{R20}/a4-w14b-n16-r10.json", None)
SIDES = ("pooled", "left", "right")


def clean_views(b: dict, res: dict, r_clean: dict, model: dict, fractions: dict) -> tuple[dict, dict]:
    """(b, res) of the clean bundle: RC0 v6's views with the r-clean vocabulary, the clean stage-2 model (also the plan
    model: no admitted entry), clean core fractions, and every option's admitted vocabulary removed."""
    bc = dict(b, model=model, plan_model=model,
              fractions=dict(entries={k: tuple(v) for k, v in fractions["entries"].items()}, all=tuple(fractions["all"]),
                             clips=fractions["clips"]))
    opts = {k: (None if v is None else dict(v, extra_vocab=None)) for k, v in res["options"].items()}
    rc = dict(res, r10=dict(r_clean), vocab=dict(r_clean), admitted={}, options=opts,
              pack_options={k: dict(v, extra_vocab=None) for k, v in res["pack_options"].items()})
    return bc, rc


def form_frames(text: str, res: dict, b: dict) -> tuple[list, int]:
    """(R+P+L words, T* frames) of one caption under (b, res): the meaning pack read's official record and ``form_frames``
    rule on lexical_miss_read's R+P+L selection."""
    import lexical_miss_read as X
    import meaning_pack_read as MPR
    import modality_read as M
    import round15_stage2 as r2
    import timed_vocab_read as TV
    from signtranslator.generation import compositional_grammar as cg
    gr = float(cg.gap_ratio(b["model"]["timing"]))
    _, off, _ = M.selection(text, res["r10"], res["options"]["O"])
    official = dict(frames=TV.official_frames(b, text), n=len(off), w=round(TV.plan_weight(off, b, res), 6), words=list(off))
    _, words, groups = X.selection(text, res, "R+P+L")
    if any(g is not None for g in groups):
        raise SystemExit("a spelled word: spelling is off")
    if not words:
        return [], official["frames"]
    weights = [float(x) for x in r2.plan_words(list(words), b["plan_model"], res["vocab"])["weights"]]
    cores = MPR.sign_cores(words, b, res)
    return list(words), int(MPR.form_frames(official, words, groups, weights, gr, cores, timing="tstar")["frames"])


def run(args) -> int:
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    import torch
    torch.set_num_threads(1)
    import scripts.rc_translate as rc
    import stacked_read as S
    import devset as D
    import engine as E
    from decompose import both_rates
    from evaluate_text_to_motion import load_state
    from rc0_candidate_v5_check import bundle_v5
    from s2_lib import load_manifest_at
    from signtranslator.generation.composition_v2 import finger_filter_state
    from tcommon import CachingStore, load_v1_lean
    from train_text_to_motion import make_store
    from d20_plan import EVAL_MIX, EVAL_MIX_SHA
    import round15_stage2_fit as fit
    import clean_s2_refits as R
    config, bundle, _, rstore = bundle_v5(args.work_dir)
    b, res = rc.read_views(bundle)
    hz, order = config["finger_filter"]["hz"], config["finger_filter"]["order"]
    store = CachingStore(make_store("r2"), args.cache_dir)
    clean = R.manifest_at(store, *R.CLEAN_MIX)
    r_clean = R.clean_vocabulary(clean)
    model, _ = R.fit_model_clean(store, *R.CLEAN_MIX)
    if model["sha256"] != args.clean_model_sha256:
        raise SystemExit(f"the clean stage-2 model is {model['sha256']}, not {args.clean_model_sha256}")
    bc, rcl = clean_views(b, res, r_clean, model, fit.sign_fractions(clean, r_clean))
    del clean
    sub = D.subset(store, args.n)
    texts = [x["text"] for x in sub]
    partner = D.derangement(texts)
    plans, frame_mismatch = [], []
    for x in sub:                                      # text only: the timing path checked on the control first
        w0, f0 = form_frames(x["text"], res, b)
        if w0 != x["words"] or f0 != x["frames"]:
            frame_mismatch.append(x["i"])
        plans.append(form_frames(x["text"], rcl, bc))
    if frame_mismatch:
        raise SystemExit(f"the timing path does not reproduce the stored R+P+L words/frames on {len(frame_mismatch)} captions, "
                         f"e.g. {frame_mismatch[:5]}")
    print(json.dumps(dict(captions=len(sub), control_timing="reproduced", clean_empty=sum(not w for w, _ in plans))), flush=True)
    if not args.motion_only:
        import score_back_translation as sbt
        template = S.blank_template(rstore, load_manifest_at(rstore, EVAL_MIX, EVAL_MIX_SHA))
        kp = json.loads(store.get(f"training-runs/{TRANSLATOR_RUN}/best.json"))["checkpoint_key"]
        translator, kind = load_v1_lean(store, kp, args.cache_dir)
    rows, shas, started = [], {}, time.time()
    draws = [int(d) for d in args.draws.split(",")]
    for d in draws:
        words_d, shas[d] = D.draw_words(store, d)
        jobs = list(range(len(sub)))[args.start:args.start + args.count]
        for b0 in range(0, len(jobs), args.batch):
            group, built = jobs[b0:b0 + args.batch], []
            for i in group:
                x, (cw, cf) = sub[i], plans[i]
                need = sorted(set(x["words"]) | set(cw))
                missing = [e for e in need if e not in words_d]
                states = {e: load_state(rstore, *words_d[e]) for e in need if e in words_d}
                sid = f"round15-eval-core_crossfade@predicted:{x['i']}"
                compose = partial(E.compose_variant, margin=.1, sample_id=sid)
                meta = dict(draw=d, i=x["i"], id=x["id"], video=x["video"], missing=missing, rates={}, lengths={})
                out = {}
                if not set(x["words"]) - set(states):
                    st, _ = compose(b, res, states, x["words"], [None] * len(x["words"]), x["frames"], FL01)
                    out["control"] = finger_filter_state(st, hz, order=order)
                if cw and not set(cw) - set(states):
                    st, _ = compose(bc, rcl, states, cw, [None] * len(cw), cf, FL01)
                    out["w_clean"] = finger_filter_state(st, hz, order=order)
                for n, s in out.items():
                    meta["rates"][n] = both_rates(s)
                    meta["lengths"][n] = len(s.timestamps)
                meta["clean_words"], meta["clean_frames"] = len(cw), cf
                built.append((i, out, meta))
            if not args.motion_only:
                have = [(i, o["w_clean"]) for i, o, _ in built if "w_clean" in o]
                if have:
                    own = sbt.reference_log_likelihood(translator, kind, [s for _, s in have], [texts[i] for i, _ in have], batch=args.batch)
                    other = sbt.reference_log_likelihood(translator, kind, [s for _, s in have], [texts[partner[i]] for i, _ in have],
                                                         batch=args.batch)
                    blank = sbt.reference_log_likelihood(translator, kind, [S.blank_of(template, len(s.timestamps)) for _, s in have],
                                                         [texts[i] for i, _ in have], batch=args.batch)
                    ll = {i: [a["per_token"], c["per_token"], z["per_token"]] for (i, _), a, c, z in zip(have, own, other, blank)}
                    for i, _, m in built:
                        if i in ll:
                            m["ll"] = ll[i]
            rows += [m for _, _, m in built]
            print(f"draw {d}: {b0 + len(group)} of {len(jobs)}, {time.time() - started:.0f} s", flush=True)
    data = json.dumps(dict(kind="clean-s2-pt9-rows", n=args.n, draws=draws, cache_shas=shas, clean_model=model["sha256"],
                           motion_only=args.motion_only, r_clean_entries=len(r_clean), rows=rows)).encode()
    with open(args.output, "xb") as f:
        f.write(data)
    print(args.output, hashlib.sha256(data).hexdigest(), flush=True)
    return 0


# ---- summary ---------------------------------------------------------------------------------------------------------

def level_matrix(rows, form: str, rate: str, side: str, draws, ids) -> np.ndarray:
    """(draws x captions) per-clip wrist speed (NaN where missing), ``analyse.speed``'s definition."""
    pos, col = {d: k for k, d in enumerate(draws)}, {i: k for k, i in enumerate(ids)}
    M_ = np.full((len(draws), len(ids)), np.nan)
    for r in rows:
        x = (r["rates"].get(form) or {}).get(rate)
        if x is None:
            continue
        if side == "pooled":
            n = x["left"][1] + x["right"][1]
            v = (x["left"][0] + x["right"][0]) * FPS / n if n else np.nan
        else:
            v = x[side][0] * FPS / x[side][1] if x[side][1] else np.nan
        M_[pos[r["draw"]], col[r["i"]]] = v
    return M_


def level(M_: np.ndarray) -> float:
    """The mean over draws of the mean over captions (analyse_dev's level)."""
    return float(np.nanmean(np.nanmean(M_, axis=1)))


def twoway_mean_interval(M_: np.ndarray, videos, boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """2.5 / 97.5 percentiles of the level under resampling draws and videos (captions kept with their video)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(videos)
    groups = [np.flatnonzero(v == g) for g in np.unique(v)]
    out = []
    for _ in range(boot):
        dr = rng.integers(0, M_.shape[0], M_.shape[0])
        cols = np.concatenate([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        out.append(level(M_[np.ix_(dr, cols)]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def one_sample_adjustment(store) -> dict:
    """D20's paired a0 (one sample) and a4 n16 (best of 16), same words and seeds: the pooled wrist ratio a0 / a4 and the
    likelihood margin difference a4 - a0 (their reports' figures)."""
    out = {}
    for name, (key, _) in (("a0", A0), ("a4", A4)):
        raw = store.get(key)
        d = json.loads(raw)
        out[name] = dict(key=key, sha256=hashlib.sha256(raw).hexdigest(), wrist=d["motion"]["core_crossfade"]["wrist_speed"])
    out["wrist_ratio_a0_over_a4"] = out["a0"]["wrist"] / out["a4"]["wrist"]
    out["margin_a4_minus_a0"] = .048          # docs/NEXT_PHASE_PLAN.md "Round 20 A4 complete": +0.048 [+0.026, +0.072]
    return out


def summarise(rows_file: Path, out: Path) -> int:
    if out.exists():
        raise SystemExit(f"{out} exists")
    from signtranslator.data.text_motion_dataset import R2Store
    from w5_variant_verdict import SPAN
    d = json.loads(rows_file.read_text())
    rows = d["rows"]
    draws = sorted({r["draw"] for r in rows})
    ids = sorted({r["i"] for r in rows})
    vid = {r["i"]: r["video"] for r in rows}
    videos = [vid[i] for i in ids]
    res = dict(kind="clean-s2-pt9", bars="reports/clean_retrain_s2_rule_bars.md (d2aa3fb) PT9", rows_sha256=hashlib.sha256(
        rows_file.read_bytes()).hexdigest(), draws=draws, captions=len(ids), videos=len(set(videos)), clean_model=d["clean_model"],
        missing_caption_draws=sum(bool(r["missing"]) for r in rows), forms={})
    for form in ("control", "w_clean"):
        f = res["forms"][form] = dict(levels={}, intervals={}, inside_span={})
        for rate in ("raw", "3hz"):
            for s in SIDES:
                M_ = level_matrix(rows, form, rate, s, draws, ids)
                lv = level(M_)
                lo, hi = twoway_mean_interval(M_, videos)
                f["levels"][f"{rate}/{s}"] = round(lv, 4)
                f["intervals"][f"{rate}/{s}"] = [round(lo, 4), round(hi, 4)]
                f["inside_span"][f"{rate}/{s}"] = bool(SPAN[rate][s][0] <= lv <= SPAN[rate][s][1])
        f["caption_draws"] = int(sum(form in r["rates"] for r in rows))
    ctrl = res["forms"]["control"]["levels"]
    res["control_check"] = dict(recorded=CONTROL_LEVELS, tolerance=CONTROL_TOL, measured={s: ctrl[f"raw/{s}"] for s in SIDES},
                                passes=all(abs(ctrl[f"raw/{s}"] - CONTROL_LEVELS[s]) <= CONTROL_TOL for s in SIDES))
    with_ll = [r for r in rows if "ll" in r]
    if with_ll:
        pos, col = {dd: k for k, dd in enumerate(draws)}, {i: k for k, i in enumerate(ids)}
        MG, SP = np.full((len(draws), len(ids)), np.nan), np.full((len(draws), len(ids)), np.nan)
        for r in with_ll:
            own, other, blank = r["ll"]
            MG[pos[r["draw"]], col[r["i"]]] = own - blank
            SP[pos[r["draw"]], col[r["i"]]] = own - other
        res["w_clean_margin"] = dict(level=round(level(MG), 4), interval=[round(x, 4) for x in twoway_mean_interval(MG, videos)],
                                     per_caption_sd=round(float(np.nanmean(np.nanstd(MG, axis=1, ddof=1))), 4),
                                     draw_sd=round(float(np.nanstd(np.nanmean(MG, axis=1), ddof=1)), 4))
        res["w_clean_specific"] = dict(level=round(level(SP), 4), interval=[round(x, 4) for x in twoway_mean_interval(SP, videos)])
    adj = one_sample_adjustment(R2Store(os.environ))
    res["one_sample_adjustment"] = adj
    wl = res["forms"]["w_clean"]["levels"]
    res["w_clean_one_sample_estimate"] = dict(
        wrist={k: round(v * adj["wrist_ratio_a0_over_a4"], 4) for k, v in wl.items()},
        margin=round(res["w_clean_margin"]["level"] - adj["margin_a4_minus_a0"], 4) if with_ll else None,
        note="best-of-16 words adjusted to one sample: wrist x (a0 / a4 pooled, applied to every side and rate), margin - "
             "(a4 - a0) on D20; an adjustment, not a measurement")
    out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(dict(control=res["control_check"], w_clean=res["forms"]["w_clean"]["levels"],
                          estimate=res["w_clean_one_sample_estimate"], margin=res.get("w_clean_margin"))), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, default=600)
    r.add_argument("--draws", default="217,218,219,220")
    r.add_argument("--start", type=int, default=0)
    r.add_argument("--count", type=int, default=10 ** 6)
    r.add_argument("--batch", type=int, default=8)
    r.add_argument("--motion-only", action="store_true")
    r.add_argument("--clean-model-sha256", default="31d7e8fb02c3e3bbdbb8174af668efc3c025f9d5db2b1c0f18f5f496ff738ed2")
    r.add_argument("--work-dir", type=Path, default=Path.home() / ".cache/sign-translator/rc")
    r.add_argument("--cache-dir", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    s = sub.add_parser("summarise")
    s.add_argument("--rows", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    a = ap.parse_args(argv)
    return run(a) if a.cmd == "run" else summarise(a.rows, a.output)


if __name__ == "__main__":
    raise SystemExit(main())
