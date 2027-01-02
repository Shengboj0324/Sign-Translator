"""Clean retrain stage 2b, PT-L2 (reports/clean_retrain_s2b_pretest_bars.md): W's recogniser-v2 readings with and
without the leg rule, measurement only (no bar), Mac CPU, nothing written to the store.

``run --draws 911,912``: per draw, one W14b sample per entry (the stage-2 read's ``load_arm("W")`` and
``word_sample``: d2's accepted gains, guidance 1.5, temperatures, seed ``draw_seed(entry, draw)``, r-clean seconds) for
the W read's entries (r-clean entries with a v2 label) and PT10's development set's words; then
- W1's input: v2 top-5 of every W-read entry's sample, rule off and on;
- G2's input: PT9's W-clean composition of each development caption (as PT10 and the stage-2 read compose:
  ``compose_variant`` at FL0.1, finger filter) and v2 own-word spotting recall (the read's windows, hop and top-k),
  rule off and on.
``summarise``: G2 components per form (``clean_s2_pt6.components``) and W1's mean top-5, pooled per-sample variance
and per-entry SD per form."""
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
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "transitions"), str(ROOT / "scripts" / "wrist_comp")]

FPS = 24.
DEV_DRAWS = (911, 912, 913, 914)


class _Args:
    smoke = 0
    c_key = c_sha256 = c_mix_sha256 = None


def run(args) -> int:
    if Path(args.output).exists():
        raise SystemExit(f"{args.output} exists")
    import torch
    torch.set_num_threads(1)
    import clean_prior_s2_read as R
    import clean_s2_refits as RF
    import clean_s2_pt9 as P9
    import devset as D
    import engine as E
    import round15_compose_eval as CE
    import sentence_word_spotting as sws
    import validate_sign_recognizer as vsr
    from evaluate_text_to_motion import at_rate
    from round20_lib import draw_seed, entry_label
    from signtranslator.data.text_motion_dataset import R2Store
    from signtranslator.eval import v2_leg_rule as L
    from signtranslator.eval import copy_share as CS
    from signtranslator.eval import nonmanual_activity as N
    from signtranslator.generation.composition_v2 import finger_filter_state
    from tcommon import CachingStore
    from train_text_to_motion import make_store
    draws = [int(x) for x in args.draws.split(",")]
    if not set(draws) <= set(DEV_DRAWS):
        raise SystemExit(f"draws must be PT10's development draws {DEV_DRAWS}")
    store = R2Store(os.environ)
    cstore = CachingStore(make_store("r2"), args.cache_dir)
    config, bc, rcl, r_clean, clean, rstore = R.clean_bundle(store, args.work_dir)
    del clean
    hz, order = config["finger_filter"]["hz"], config["finger_filter"]["order"]
    sub = D.subset(cstore, args.n)
    with RF.clean_empty_density():
        plans = [P9.form_frames(x["text"], rcl, bc) for x in sub]
    sample, gains, post = R.load_arm(rstore, "W", _Args(), "cpu")
    recogniser, labels, _ = vsr.load_model(rstore, "sign-recognizer-v2", "cpu")
    ruled = L.LegRuleRecognizer(recogniser).eval()
    index = {g: k for k, g in enumerate(labels)}
    w_entries = sorted(e for e in r_clean if entry_label(e, labels))
    needed = sorted({w for cw, _ in plans for w in cw})
    todo = sorted(set(w_entries) | set(needed))
    idx = [i for i, (cw, _) in enumerate(plans) if cw]
    spot_words = [sws.sentence_labels(x["text"], set(labels)) for x in sub]
    print(json.dumps(dict(captions=len(sub), nonempty=len(idx), w_entries=len(w_entries), needed=len(needed), generate=len(todo))), flush=True)
    out = dict(kind="clean-s2b-ptl2-rows", draws=draws, n=args.n, w_entries=len(w_entries), gains=gains, rows=[], words={},
               invariance_checked=0)
    started = time.time()
    for d in draws:
        t0 = time.time()
        words = {e: R.word_sample(sample, post, e, float(r_clean[e]), draw_seed(e, d))[0] for e in todo}
        print(f"draw {d}: {len(words)} samples in {time.time() - t0:.0f} s", flush=True)
        states = [at_rate(words[e], FPS) for e in w_entries]
        y = torch.tensor([index[entry_label(e, labels)] for e in w_entries])
        with torch.no_grad():
            hits = {f: (vsr.logits_of(m, states, "cpu").topk(5, dim=1).indices == y[:, None]).any(1).int().tolist()
                    for f, m in (("plain", recogniser), ("rule", ruled))}
        out["words"][str(d)] = {e: [hits["plain"][k], hits["rule"][k]] for k, e in enumerate(w_entries)}
        for e in w_entries[:10]:                       # the rule never reaches the other readings (real samples)
            st = words[e]
            a, b = st, L.apply_to_state(st)
            assert CS.copy_features(a).tobytes() == CS.copy_features(b).tobytes()
            assert json.dumps(N.state_activity(a, FPS)) == json.dumps(N.state_activity(b, FPS))
            assert json.dumps(CE.span_readings(a), sort_keys=True) == json.dumps(CE.span_readings(b), sort_keys=True)
            out["invariance_checked"] += 1
        for i in idx:
            x, (cw, cf) = sub[i], plans[i]
            st, _ = E.compose_variant(bc, rcl, {e: words[e] for e in set(cw)}, cw, [None] * len(cw), cf, P9.FL01, margin=.1,
                                      sample_id=f"round15-eval-core_crossfade@predicted:{x['i']}")
            st = at_rate(finger_filter_state(st, hz, order=order), CE.FPS)
            row = dict(draw=d, i=x["i"], video=x["video"], words=len(spot_words[i]))
            for f, m in (("plain", recogniser), ("rule", ruled)):
                pred = sws.window_predictions(m, st, "cpu", windows=CE.SPOT["windows"], hop=CE.SPOT["hop"], k=CE.SPOT["top_k"])
                row[f] = sws.score_form([pred], [spot_words[i]], index)[0]["recall"]
            out["rows"].append(row)
        print(f"draw {d} done, {time.time() - started:.0f} s", flush=True)
    data = json.dumps(out).encode()
    with open(args.output, "xb") as f:
        f.write(data)
    print(args.output, hashlib.sha256(data).hexdigest(), flush=True)
    return 0


def summarise(args) -> int:
    import clean_s2_pt6 as P6
    rows, words = [], {}
    for p in args.rows:
        d = json.loads(Path(p).read_text())
        rows += d["rows"]
        words.update(d["words"])
    draws = sorted({r["draw"] for r in rows})
    ids = sorted({r["i"] for r in rows if r["words"]})
    vid = {r["i"]: r["video"] for r in rows}
    pos, col = {d: k for k, d in enumerate(draws)}, {i: k for k, i in enumerate(ids)}
    out = dict(kind="clean-s2b-ptl2", bars="reports/clean_retrain_s2b_pretest_bars.md PT-L2 (no bar)", draws=draws,
               captions=len(ids), videos=len({vid[i] for i in ids}), G2={}, W1={})
    for f, k in (("plain", "plain"), ("rule", "rule")):
        M = np.full((len(draws), len(ids)), np.nan)
        for r in rows:
            if r["i"] in col and r[k] is not None:
                M[pos[r["draw"]], col[r["i"]]] = r[k]
        out["G2"][f] = {k2: (round(v, 5) if isinstance(v, float) else v) for k2, v in P6.components(M, [vid[i] for i in ids]).items()}
        out["G2"][f]["missing"] = int(np.isnan(M).sum())
    entries = sorted(next(iter(words.values())))
    for f, k in (("plain", 0), ("rule", 1)):
        H = np.array([[words[str(d)][e][k] for d in draws] for e in entries], float)      # (entries, draws)
        p = H.mean(1)
        n = H.shape[1]
        out["W1"][f] = dict(entries=len(entries), samples_per_entry=n, mean_top5=round(float(p.mean()), 4),
                            pooled_sample_variance=round(float(np.mean(p * (1 - p) * n / (n - 1))), 5),
                            entry_sd=round(float(p.std(ddof=1)), 4))
    Path(args.output).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--n", type=int, default=600)
    r.add_argument("--draws", required=True)
    r.add_argument("--work-dir", type=Path, default=Path.home() / ".cache/sign-translator/rc")
    r.add_argument("--cache-dir", type=Path, required=True)
    r.add_argument("--output", required=True)
    s = sub.add_parser("summarise")
    s.add_argument("--rows", nargs="+", required=True)
    s.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    return dict(run=run, summarise=summarise)[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
