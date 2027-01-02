"""Clean retrain stage 2b, the G2 development read (reports/clean_retrain_s2b_devread_bars.md): the stopped stage-2
clean leg 1 (step 20000) as C against W14b as W on the spent development set, under recogniser v2's leg rule, one
sample per entry per draw, draws 911-926; spotting scored as own recall (M1) and own minus next-caption recall (M2).

``draw --draw D``: one draw, both arms (generation, composition, spotting), written once to ``<prefix>/draw<D>.json``.
``summarise``: reads every draw, runs the controls, the analysis and the decision rule of the bar file, writes the
report. ``--limit N`` (a smoke): the first N captions, under a smoke prefix only."""
from __future__ import annotations

import argparse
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

PREFIX = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/clean-prior-s2b/devread"
DRAWS = tuple(range(911, 927))
C_KEY = ("training-runs/tokens-rvq-clean-s2-p0-l11c/checkpoints/step-00020000.pt",
         "843b8a715a486b059a53df1ce793bd4781d9e41bd206c9cac191877a040080a8")
FPS = 24.
KS = (24, 32, 40, 48, 56, 64)
BAR = .80
UPPER_Q = .20                                   # the one-sided upper 80% bound of the per-draw SD
F_OTHER = {16: .968, 24: .979, 32: .985}        # A · G1 · G3 own · WA, stage 2's PT10 rows; 0.985 for K > 32
W1 = W2 = N_GUARD = 1.
SPOT_FLOOR = -.02
PTL2_W_RULE = {911: .5042, 912: .4868, 913: .5513, 914: .5278}
CONTROL_TOL = .01
CODE_FILES = ("scripts/clean_s2b_devread.py", "signtranslator/eval/v2_leg_rule.py", "scripts/clean_prior_s2_read.py",
              "scripts/clean_s2_pt9.py", "scripts/clean_s2_refits.py", "scripts/wrist_comp/engine.py", "scripts/sentence_word_spotting.py")


class _Args:
    smoke = 1                                   # load_arm's pins are the declared read's C (leg 2); this C is the stopped leg 1
    c_key, c_sha256, c_mix_sha256 = C_KEY[0], C_KEY[1], None


def code_digest() -> str:
    h = hashlib.sha256()
    for rel in CODE_FILES:
        h.update(rel.encode()); h.update(hashlib.sha256((ROOT / rel).read_bytes()).digest())
    return h.hexdigest()


def next_index(n: int) -> list[int]:
    return [(i + 1) % n for i in range(n)]


def run_draw(args) -> int:
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    import clean_prior_s2_read as R
    import clean_s2_refits as RF
    import clean_s2_pt9 as P9
    import devset as D
    import engine as E
    import round15_compose_eval as CE
    import sentence_word_spotting as sws
    import validate_sign_recognizer as vsr
    from evaluate_text_to_motion import at_rate
    from round20_lib import draw_seed
    from signtranslator.data.text_motion_dataset import R2Store
    from signtranslator.eval import v2_leg_rule as L
    from signtranslator.generation.composition_v2 import finger_filter_state
    if args.draw not in DRAWS:
        raise SystemExit(f"draw {args.draw} is not one of the development draws {DRAWS[0]}-{DRAWS[-1]}")
    if args.limit and "/smoke" not in args.prefix:
        raise SystemExit("a limited run writes under a smoke prefix only")
    store = R2Store(os.environ)
    key = f"{args.prefix}/draw{args.draw}.json"
    if store.exists(key):
        raise SystemExit(f"{key} exists (write-once)")
    t0 = time.time()
    config, bc, rcl, r_clean, clean, rstore = R.clean_bundle(store, args.work_dir)
    del clean
    hz, order = config["finger_filter"]["hz"], config["finger_filter"]["order"]
    sub = D.subset(store, 600)
    with RF.clean_empty_density():
        plans = [P9.form_frames(x["text"], rcl, bc) for x in sub]
    with L.leg_rule_v2():
        recogniser, labels, _ = vsr.load_model(rstore, "sign-recognizer-v2", args.device)
    if not isinstance(recogniser, L.LegRuleRecognizer):
        raise SystemExit("recogniser v2 is not under the leg rule")
    index = {g: k for k, g in enumerate(labels)}
    spot = [sws.sentence_labels(x["text"], set(labels)) for x in sub]
    idx = [i for i, (cw, _) in enumerate(plans) if cw and spot[i]]
    if args.limit:
        idx = idx[:args.limit]
    nxt = next_index(len(idx))
    needed = sorted({w for i in idx for w in plans[i][0]})
    arms = {"C": R.load_arm(rstore, "C", _Args(), args.device), "W": R.load_arm(rstore, "W", _Args(), args.device)}
    gains = {a: g for a, (_, g, _) in arms.items()}
    rows = [dict(i=sub[i]["i"], video=sub[i]["video"], words=len(spot[i])) for i in idx]
    seconds = {}
    for a, (sample, _, post) in arms.items():
        t1 = time.time()
        words = {e: R.word_sample(sample, post, e, float(r_clean[e]), draw_seed(e, args.draw))[0] for e in needed}
        for k, i in enumerate(idx):
            cw, cf = plans[i]
            st, _ = E.compose_variant(bc, rcl, {e: words[e] for e in set(cw)}, cw, [None] * len(cw), cf, P9.FL01, margin=.1,
                                      sample_id=f"round15-eval-core_crossfade@predicted:{sub[i]['i']}")
            st = at_rate(finger_filter_state(st, hz, order=order), CE.FPS)
            pred = sws.window_predictions(recogniser, st, args.device, windows=CE.SPOT["windows"], hop=CE.SPOT["hop"], k=CE.SPOT["top_k"])
            own = sws.score_form([pred], [spot[i]], index)[0]["recall"]
            other = sws.score_form([pred], [spot[idx[nxt[k]]]], index)[0]["recall"]
            rows[k][a] = dict(own=own, next=other, frames=len(st.timestamps))
        seconds[a] = round(time.time() - t1, 1)
        print(f"draw {args.draw} arm {a}: {len(needed)} entries, {len(idx)} captions in {seconds[a]} s", flush=True)
    out = dict(kind="clean-s2b-devread-draw", draw=args.draw, captions=len(idx), entries=len(needed), leg_rule=L.RULE_ID,
               c_key=C_KEY[0], c_sha256=C_KEY[1], gains=gains, code_digest=code_digest(), seconds=seconds,
               total_seconds=round(time.time() - t0, 1), device=args.device, limit=args.limit, rows=rows)
    payload = json.dumps(out, sort_keys=True).encode()
    store.put(key, payload)
    if hashlib.sha256(store.get(key)).hexdigest() != hashlib.sha256(payload).hexdigest():
        raise SystemExit(f"{key} does not read back")
    print(key, hashlib.sha256(payload).hexdigest(), flush=True)
    return 0


def upper_sd(s: float, n: int, q: float = UPPER_Q) -> float:
    """The one-sided upper (1 - q) bound of an SD estimated with n - 1 degrees of freedom."""
    from scipy import stats
    return s * math.sqrt((n - 1) / stats.chi2.ppf(q, n - 1))


def f_other(k: int) -> float:
    return F_OTHER.get(k, F_OTHER[32] if k > 32 else F_OTHER[16])


def analyse(draws: list[dict], sims: int = 4000) -> dict:
    """Controls, both metrics' components and power, M2's validity and the decision (bar file sections 3-5)."""
    import clean_s2_pt6 as P6
    draws = sorted(draws, key=lambda d: d["draw"])
    ks = [d["draw"] for d in draws]
    base = draws[0]["rows"]
    videos = [r["video"] for r in base]
    n = len(base)
    out = dict(draws=ks, captions=n, videos=len(set(videos)), metrics={}, checks={})
    # completeness and the arms' frame counts
    complete = all([r["i"] for r in d["rows"]] == [r["i"] for r in base] for d in draws)
    missing = sum(r[a]["own"] is None or r[a]["next"] is None for d in draws for r in d["rows"] for a in ("C", "W"))
    frames_differ = sum(r["C"]["frames"] != r["W"]["frames"] for d in draws for r in d["rows"])
    out["checks"].update(all_draws=ks == list(DRAWS), same_captions=complete, missing=missing, frames_differ=frames_differ,
                         leg_rule=all(d.get("leg_rule") == "v2-leg-rule-v1" for d in draws),
                         one_c=len({(d["c_key"], d["c_sha256"]) for d in draws}) == 1,
                         one_code_digest=len({d["code_digest"] for d in draws}) == 1)
    w_m1 = {d["draw"]: float(np.mean([r["W"]["own"] for r in d["rows"]])) for d in draws}
    control = {k: dict(here=round(w_m1[k], 4), ptl2=v, ok=abs(w_m1[k] - v) <= CONTROL_TOL) for k, v in PTL2_W_RULE.items() if k in w_m1}
    out["checks"]["control"] = control
    out["checks"]["passes"] = bool(out["checks"]["all_draws"] and complete and not missing and not frames_differ and out["checks"]["leg_rule"]
                                   and out["checks"]["one_c"] and out["checks"]["one_code_digest"]
                                   and len(control) == 4 and all(c["ok"] for c in control.values()))
    score = {"M1": lambda x: x["own"], "M2": lambda x: x["own"] - x["next"]}
    arm = {}
    for m, f in score.items():
        A = {a: np.array([[f(r[a]) for r in d["rows"]] for d in draws], float) for a in ("C", "W")}
        arm[m] = A
        Dm = A["C"] - A["W"]
        dk = Dm.mean(1)
        s = float(dk.std(ddof=1))
        s80 = upper_sd(s, len(ks))
        comp = P6.components(Dm, videos)
        sg = math.sqrt(max(s80 ** 2 - comp["sigma_e"] ** 2 / n, 0.))
        sg_point = math.sqrt(max(s ** 2 - comp["sigma_e"] ** 2 / n, 0.))
        res = dict(c_mean=float(A["C"].mean()), w_mean=float(A["W"].mean()), difference=float(Dm.mean()),
                   per_draw_difference=[round(float(x), 5) for x in dk], per_draw_sd=s, per_draw_sd_upper80=s80,
                   components=comp, sigma_g_used=sg, sigma_g_point=sg_point, power={})
        for k in KS:
            for tag, g in (("upper80", sg), ("point", sg_point)):
                rng = np.random.default_rng(0)
                c = dict(mu=0., sigma_c=comp["sigma_c"], icc=comp["icc"], sigma_g=g, sigma_e=comp["sigma_e"])
                p = P6.p_two_way_lower_above(P6.simulate_reads(c, P6.SIM_CAPTIONS, k, sims, rng), SPOT_FLOOR)
                res["power"].setdefault(str(k), {})[f"G2_{tag}"] = round(p, 4)
            pw = res["power"][str(k)]
            pw["joint"] = round(pw["G2_upper80"] * f_other(k) * W1 * W2 * N_GUARD, 4)
            pw["joint_point"] = round(pw["G2_point"] * f_other(k) * W1 * W2 * N_GUARD, 4)
        res["k"] = next((k for k in KS if res["power"][str(k)]["joint"] >= BAR), None)
        out["metrics"][m] = res
    # M2's validity (bar section 5), per arm
    val = {}
    for a in ("C", "W"):
        own = np.array([[r[a]["own"] for r in d["rows"]] for d in draws], float)
        nx = np.array([[r[a]["next"] for r in d["rows"]] for d in draws], float)
        m1, m2 = own.mean(0), (own - nx).mean(0)
        val[a] = dict(own=float(own.mean()), next=float(nx.mean()), v1=bool(nx.mean() <= .5 * own.mean()),
                      corr=float(np.corrcoef(m1, m2)[0, 1]), v2=bool(np.corrcoef(m1, m2)[0, 1] >= .7))
    d1, d2 = out["metrics"]["M1"]["difference"], out["metrics"]["M2"]["difference"]
    v3 = bool(np.sign(d1) == np.sign(d2) or (abs(d1) < .01 and abs(d2) < .01))
    out["m2_validity"] = dict(arms=val, v3=v3, valid=bool(all(v["v1"] and v["v2"] for v in val.values()) and v3))
    # the decision
    k1, k2 = out["metrics"]["M1"]["k"], out["metrics"]["M2"]["k"]
    choose_m2 = out["m2_validity"]["valid"] and k2 is not None and (
        k1 is None or k2 < k1 or (k2 == k1 and out["metrics"]["M2"]["power"][str(k2)]["joint"] > out["metrics"]["M1"]["power"][str(k1)]["joint"]))
    metric = "M2" if choose_m2 else "M1"
    k = out["metrics"][metric]["k"]
    if not out["checks"]["passes"]:
        out["decision"] = dict(outcome="VOID", reason="a control or completeness check failed")
    elif k is None:
        out["decision"] = dict(outcome="STOP", metric=metric, reason="no K <= 64 reaches the bar")
    else:
        out["decision"] = dict(outcome="PROCEED", metric=metric, k=k, joint=out["metrics"][metric]["power"][str(k)]["joint"])
    return out


def run_summarise(args) -> int:
    from signtranslator.data.text_motion_dataset import R2Store
    store = R2Store(os.environ)
    draws = [json.loads(store.get(f"{args.prefix}/draw{d}.json")) for d in DRAWS if store.exists(f"{args.prefix}/draw{d}.json")]
    out = dict(kind="clean-s2b-devread", bars="reports/clean_retrain_s2b_devread_bars.md", prefix=args.prefix,
               sources={f"draw{d['draw']}": hashlib.sha256(store.get(f"{args.prefix}/draw{d['draw']}.json")).hexdigest() for d in draws},
               seconds={d["draw"]: d["total_seconds"] for d in draws}, **analyse(draws, args.sims))
    Path(args.output).write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    print(json.dumps(dict(decision=out["decision"], checks=out["checks"], validity=out["m2_validity"]), default=float))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--draw", type=int, required=True)
    d.add_argument("--limit", type=int, default=0)
    d.add_argument("--device", default="cuda")
    d.add_argument("--prefix", default=PREFIX)
    d.add_argument("--work-dir", type=Path, default=Path.home() / ".cache/sign-translator/rc")
    s = sub.add_parser("summarise")
    s.add_argument("--prefix", default=PREFIX)
    s.add_argument("--sims", type=int, default=4000)
    s.add_argument("--output", default="reports/clean_retrain_s2b_devread.json")
    a = ap.parse_args(argv)
    return dict(draw=run_draw, summarise=run_summarise)[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
