"""Clean retrain stage 2, PT10 (reports/clean_retrain_s2_pt10_bars.md, 6cf97c6): W14b's one-sample margin, measured on
PT9's development set with the stage-2 read's own sampling. Report only, Mac CPU; nothing is written to the store.

Subcommands:
- ``control``: regenerate the first 5 entries of the draw-217 stacked cache at their stored chosen-16 seeds and seconds;
  a sample reproduces if the relative L2 difference of body and hand values is <= 1e-3; >= 4 of 5 must.
- ``run``: per draw (911-914), one W14b sample per needed entry (seed ``draw_seed(entry, d)``, r-clean seconds, guidance
  1.5, temperatures, d2's accepted gains and the generator's post-processing: ``round20_word_cache``'s per-sample path),
  then PT9's W-clean composition (``clean_s2_pt9``: R+P+L over r-clean, T* under the clean bundle with
  ``EMPTY_DENSITY`` 1.1818, FL0.1, finger filter) and instrument v1's own / partner / blank likelihoods and wrist sums.
- ``summarise``: levels and intervals (PT9's summary functions), then the power simulation with the measured means
  (no adjustment) and the decision of the bar.
"""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "transitions"), str(ROOT / "scripts" / "wrist_comp")]

FPS = 24.
DRAWS = (911, 912, 913, 914)
W14B = ("training-runs/tokens-rvq-d0b-prior-r14b-w14b/checkpoints/step-00030000.pt",
        "0a689471fc6ea90277ba29fd96650119e404da6ccc63907978b9e3edaa71e563")
W14B_MIX_SHA = "710a3941dce4abf099a336705203a719f441c8cac5847b0e59ed7679d515eb7d"
D2_GAINS_SHA = "1437b965490ba5dd41b61e3411fb807615cc2431c9a775c8d88d51899c895f45"
GUIDANCE = 1.5
TEMPERATURE = {"body": 1.1, "left_hand": 1.1, "right_hand": 1.1, "face": 1.0}
CONTROL_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/stacked-read/caches/draw217/index.json"
CONTROL_N, CONTROL_NEED, CONTROL_TOL = 5, 4, 1e-3
TRANSLATOR_RUN = "back-translator-kp2d-uwb-ft-v1"
KS = (16, 24, 32)
BAR = .80
SHIFT = -.025                           # the plan's forecast median of C - W


def load_w14b(store):
    """(sample, post) of W14b with d2's accepted gains, as ``round20_word_cache.run`` loads it (CPU)."""
    from evaluate_text_to_motion import load_generator
    from exposure_diagnostic import make_post
    if hashlib.sha256(store.get(W14B[0])).hexdigest() != W14B[1]:
        raise SystemExit("W14b is not 0a689471")
    _, _, sample = load_generator(store, W14B[0], W14B_MIX_SHA, "cpu", temperature=TEMPERATURE, decoder_gains=True)
    return sample, make_post(sample.decoder_gains)


def one_sample(sample, post, entry: str, seconds: float, seed: int):
    """One word sample exactly as ``round20_word_cache.sample_entry_readers`` generates each sample."""
    from signtranslator.generation.motion_rvq import generate_rvq_motion
    from signtranslator.pose.resample import resample_motion
    raw, _ = generate_rvq_motion(sample.prior, sample.tokenizer, [entry], fps=FPS, durations=[seconds], guidance=GUIDANCE,
                                 temperature=TEMPERATURE, seed=seed, return_codes=True)
    return post(resample_motion(raw[0], FPS))


def relative_l2(a, b, channels=("body", "left_hand", "right_hand")) -> float:
    """||a - b|| / ||b|| over the named channels' values (same length required)."""
    num = den = 0.
    for c in channels:
        x, y = np.asarray(a.channels[c].values, float), np.asarray(b.channels[c].values, float)
        if x.shape != y.shape:
            return float("inf")
        num += float(((x - y) ** 2).sum()); den += float((y ** 2).sum())
    return float(np.sqrt(num / den)) if den > 0 else float("inf")


def control_passes(diffs, need: int = CONTROL_NEED, tol: float = CONTROL_TOL) -> bool:
    return sum(d <= tol for d in diffs) >= need


def run_control(args) -> int:
    import torch
    torch.set_num_threads(1)
    from signtranslator.data.text_motion_dataset import R2Store
    from evaluate_text_to_motion import load_state
    store = R2Store(os.environ)
    sample, post = load_w14b(store)
    rows = json.loads(store.get(CONTROL_KEY))["entries"][:CONTROL_N]
    out = []
    for r in rows:
        c = r["chosen"]["16"]
        mine = one_sample(sample, post, r["entry"], float(r["seconds"]), int(c["seed"]))
        theirs = load_state(store, c["state_key"], c["state_sha256"])
        out.append(dict(entry=r["entry"], seed=c["seed"], relative_l2=relative_l2(mine, theirs)))
        print(json.dumps(out[-1]), flush=True)
    res = dict(kind="clean-s2-pt10-control", key=CONTROL_KEY, rows=out, tolerance=CONTROL_TOL, need=CONTROL_NEED,
               passes=control_passes([x["relative_l2"] for x in out]))
    Path(args.output).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(dict(passes=res["passes"])), flush=True)
    return 0


def run(args) -> int:
    if Path(args.output).exists():
        raise SystemExit(f"{args.output} exists")
    import torch
    torch.set_num_threads(1)
    import scripts.rc_translate as rc
    import stacked_read as S
    import devset as D
    import engine as E
    import round15_stage2_fit as fit
    import clean_s2_refits as R
    import clean_s2_pt9 as P9
    from decompose import both_rates
    from rc0_candidate_v5_check import bundle_v5
    from s2_lib import load_manifest_at
    from round20_lib import draw_seed
    from signtranslator.generation.composition_v2 import finger_filter_state
    from tcommon import CachingStore, load_v1_lean
    from train_text_to_motion import make_store
    from d20_plan import EVAL_MIX, EVAL_MIX_SHA
    import score_back_translation as sbt
    config, bundle, _, rstore = bundle_v5(args.work_dir)
    b, res = rc.read_views(bundle)
    hz, order = config["finger_filter"]["hz"], config["finger_filter"]["order"]
    store = CachingStore(make_store("r2"), args.cache_dir)
    clean = R.manifest_at(store, *R.CLEAN_MIX)
    r_clean = R.clean_vocabulary(clean)
    model, _ = R.fit_model_clean(store, *R.CLEAN_MIX)
    if model["sha256"] != args.clean_model_sha256:
        raise SystemExit(f"the clean stage-2 model is {model['sha256']}")
    bc, rcl = P9.clean_views(b, res, r_clean, model, fit.sign_fractions(clean, r_clean))
    del clean
    sub = D.subset(store, args.n)
    texts = [x["text"] for x in sub]
    partner = D.derangement(texts)
    with R.clean_empty_density():
        plans = [P9.form_frames(x["text"], rcl, bc) for x in sub]
    sample, post = load_w14b(rstore)
    template = S.blank_template(rstore, load_manifest_at(rstore, EVAL_MIX, EVAL_MIX_SHA))
    kp = json.loads(store.get(f"training-runs/{TRANSLATOR_RUN}/best.json"))["checkpoint_key"]
    translator, kind = load_v1_lean(store, kp, args.cache_dir)
    rows, started = [], time.time()
    needed = sorted({w for cw, _ in plans for w in cw})
    gen_seconds = {}
    for d in [int(x) for x in args.draws.split(",")]:
        t0 = time.time()
        words = {e: one_sample(sample, post, e, float(r_clean[e]), draw_seed(e, d)) for e in needed}
        gen_seconds[d] = round(time.time() - t0, 1)
        print(f"draw {d}: {len(words)} entries generated in {gen_seconds[d]} s", flush=True)
        idx = [i for i, (cw, _) in enumerate(plans) if cw]
        for b0 in range(0, len(idx), args.batch):
            group, built = idx[b0:b0 + args.batch], []
            for i in group:
                x, (cw, cf) = sub[i], plans[i]
                st, _ = E.compose_variant(bc, rcl, {e: words[e] for e in set(cw)}, cw, [None] * len(cw), cf, P9.FL01, margin=.1,
                                          sample_id=f"round15-eval-core_crossfade@predicted:{x['i']}")
                st = finger_filter_state(st, hz, order=order)
                built.append((i, st, dict(draw=d, i=x["i"], id=x["id"], video=x["video"], missing=[], clean_words=len(cw),
                                          clean_frames=cf, rates={"w_clean": both_rates(st)}, lengths={"w_clean": len(st.timestamps)})))
            sts = [s for _, s, _ in built]
            own = sbt.reference_log_likelihood(translator, kind, sts, [texts[i] for i, _, _ in built], batch=args.batch)
            other = sbt.reference_log_likelihood(translator, kind, sts, [texts[partner[i]] for i, _, _ in built], batch=args.batch)
            blank = sbt.reference_log_likelihood(translator, kind, [S.blank_of(template, len(s.timestamps)) for s in sts],
                                                 [texts[i] for i, _, _ in built], batch=args.batch)
            for (_, _, m), a, c, z in zip(built, own, other, blank):
                m["ll"] = [a["per_token"], c["per_token"], z["per_token"]]
            rows += [m for _, _, m in built]
        print(f"draw {d} done, {time.time() - started:.0f} s", flush=True)
    data = json.dumps(dict(kind="clean-s2-pt10-rows", n=args.n, draws=args.draws, clean_model=model["sha256"], generation_seconds=gen_seconds,
                           empty_density=R.CLEAN_EMPTY_DENSITY, entries=len(needed), empty_captions=sum(not cw for cw, _ in plans),
                           rows=rows)).encode()
    with open(args.output, "xb") as f:
        f.write(data)
    print(args.output, hashlib.sha256(data).hexdigest(), flush=True)
    return 0


def decide(per_k: list[dict], bar: float = BAR, bound: float = 130.) -> dict:
    """The bar's decision: K = 16 if its P >= bar; else the smallest K in (24, 32) with P >= bar within the bound; else STOP."""
    by_k = {r["draws"]: r for r in per_k}
    if by_k[16]["joint"] >= bar:
        return dict(outcome="PROCEED", draws=16)
    for k in (24, 32):
        if k in by_k and by_k[k]["joint"] >= bar and by_k[k]["usd_upper"] <= bound:
            return dict(outcome="PROCEED", draws=k, note="the rule moves to this K")
    return dict(outcome="STOP", draws=None)


def summarise(args) -> int:
    import clean_s2_pt6 as P6
    import clean_s2_pt9 as P9
    if Path(args.output).exists():
        raise SystemExit(f"{args.output} exists")
    rows = []
    for p in args.rows:
        rows += json.loads(Path(p).read_text())["rows"]
    tmp = Path(args.output).with_suffix(".rows.json")
    tmp.write_text(json.dumps(dict(rows=rows, clean_model=json.loads(Path(args.rows[0]).read_text())["clean_model"])))
    draws = sorted({r["draw"] for r in rows})
    ids = sorted({r["i"] for r in rows})
    vid = {r["i"]: r["video"] for r in rows}
    videos = [vid[i] for i in ids]
    lv, iv = {}, {}
    for rate in ("raw", "3hz"):
        for s in P9.SIDES:
            M_ = P9.level_matrix(rows, "w_clean", rate, s, draws, ids)
            lv[f"{rate}/{s}"] = round(P9.level(M_), 4)
            iv[f"{rate}/{s}"] = [round(x, 4) for x in P9.twoway_mean_interval(M_, videos)]
    pos, col = {d: k for k, d in enumerate(draws)}, {i: k for k, i in enumerate(ids)}
    MG, SP = np.full((len(draws), len(ids)), np.nan), np.full((len(draws), len(ids)), np.nan)
    for r in rows:
        own, other, blank = r["ll"]
        MG[pos[r["draw"]], col[r["i"]]] = own - blank
        SP[pos[r["draw"]], col[r["i"]]] = own - other
    margin = dict(level=round(P9.level(MG), 4), interval=[round(x, 4) for x in P9.twoway_mean_interval(MG, videos)],
                  per_caption_sd=round(float(np.nanmean(np.nanstd(MG, axis=1, ddof=1))), 4),
                  draw_sd=round(float(np.nanstd(np.nanmean(MG, axis=1), ddof=1)), 4))
    specific = dict(level=round(P9.level(SP), 4), interval=[round(x, 4) for x in P9.twoway_mean_interval(SP, videos)])
    measured = dict(w_clean_one_sample_estimate=dict(margin=margin["level"], wrist=lv), w_clean_specific=dict(level=specific["level"]))
    est_power = P6.run_round2(Path(args.pt6_rows), measured, sims=args.sims, seed=0, entries=821, w2=1., n_guard=1.,
                              adjust_specific=False)
    per_k = [dict(draws=r["draws"], joint=r["joint"], A=r["A"], WA=r["WA"], G1=r["G1"], G2=r["G2"], G3_own=r["G3_own"],
                  P_parity=r["P_parity"], usd_upper=r["usd_upper"]) for r in est_power["rows"]]
    shifted = P6.p_a_at(Path(args.pt6_rows), measured, margin["level"] + SHIFT, KS, sims=args.sims)
    from scipy import stats
    sd_entries = json.loads(Path(args.pt2).read_text())["checkpoints"]["w14b"]["copy_share"]["sd_entries"]
    w2_rho = {}
    for rho in (.5, .3):
        se = sd_entries * math.sqrt(2 * (1 - rho)) / math.sqrt(600)
        w2_rho[str(rho)] = float(stats.norm.cdf(.05 / se - 1.959964))
    sensitivity = {f"rho {k}": dict(w2=round(v, 4), joint={str(r["draws"]): round(r["joint"] * v, 4) for r in per_k})
                   for k, v in w2_rho.items()}
    out = dict(kind="clean-s2-pt10", w2_sensitivity=sensitivity, bars="reports/clean_retrain_s2_pt10_bars.md (6cf97c6)", draws=draws, captions=len(ids),
               videos=len(set(videos)), margin=margin, specific=specific, wrist_levels=lv, wrist_intervals=iv,
               power=per_k, p_A_at_W_minus_0025=shifted, decision=decide(per_k),
               inputs=dict(w2=1., n_guard=1., entries=821, captions=P6.S_CAPTIONS, simulated=P6.SIM_CAPTIONS))
    Path(args.output).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    tmp.unlink()
    print(json.dumps({k: out[k] for k in ("margin", "specific", "wrist_levels", "power", "p_A_at_W_minus_0025", "decision")}), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("control"); c.add_argument("--output", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, default=600)
    r.add_argument("--draws", required=True)
    r.add_argument("--batch", type=int, default=8)
    r.add_argument("--clean-model-sha256", default="31d7e8fb02c3e3bbdbb8174af668efc3c025f9d5db2b1c0f18f5f496ff738ed2")
    r.add_argument("--work-dir", type=Path, default=Path.home() / ".cache/sign-translator/rc")
    r.add_argument("--cache-dir", type=Path, required=True)
    r.add_argument("--output", required=True)
    s = sub.add_parser("summarise")
    s.add_argument("--rows", nargs="+", required=True)
    s.add_argument("--pt6-rows", required=True, help="clean_s2_pt6.py extract's directory")
    s.add_argument("--sims", type=int, default=4000)
    s.add_argument("--pt2", default="reports/clean_retrain_s2_pt2.json")
    s.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    return dict(control=run_control, run=run, summarise=summarise)[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
