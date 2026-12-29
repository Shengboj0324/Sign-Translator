"""Wrist research on the second development set (``devset.py``: 600 OpenASL captions of the spent L-confirm set, 220 videos, dev
draws 217–232), report only, local CPU. Every form is composed by ``engine.compose_variant`` (the base checked bit for bit against
``meaning_pack_read.compose_at`` on each draw's first sentences), finger filter on (RC0's output), and measured:
- the raw wrist sums (``decompose.whole``: pooled, left, right);
- unless ``--motion-only``: instrument v1's per-token likelihood of the own caption, of the partner caption (``devset.derangement``)
  and of the blank at the form's own length; recogniser v2's spotting of the own and of the partner caption's words (the declared
  guard's definition, own minus next-sentence recall, one definition for every form: review N2).
Writes one JSON (refuses to overwrite)."""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import resource
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "transitions"), str(Path(__file__).resolve().parent)]

FPS = 24.
TRANSLATOR_RUN = "back-translator-kp2d-uwb-ft-v1"
RECOGNISER = "sign-recognizer-v2"
SPOT = dict(windows=(.6, .9, 1.2), hop=.1, top_k=5)          # round15_compose_eval.SPOT
FORM_SETS = {
    "motion": {"base": None, "A1": {"trim": .2}, "A2": {"trim": .2, "final": 1.67}, "FL0": {"freeze": {"left": 0.}},
               "FB0.2": {"freeze": {"left": .2, "right": .2}}, "A1+FL0": {"trim": .2, "freeze": {"left": 0.}},
               "JD1.5": {"join_v": 1.5}, "JD2": {"join_v": 2.}, "JD2.5": {"join_v": 2.5}, "JD3": {"join_v": 3.},
               "A1+JD2.5": {"trim": .2, "join_v": 2.5}},
    # chosen after the motion-only pass above (motion only, no instrument), before any read of this material
    "read": {"base": None, "A1": {"trim": .2}, "A2": {"trim": .2, "final": 1.67}, "FL0": {"freeze": {"left": 0.}},
             "FL0.1": {"freeze": {"left": .1}}, "A1+FL0": {"trim": .2, "freeze": {"left": 0.}},
             "A1+JD2.5": {"trim": .2, "join_v": 2.5}},
}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=600)
    p.add_argument("--draws", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=10 ** 6)
    p.add_argument("--forms", required=True, help="a FORM_SETS name, or a JSON object {name: variant}")
    p.add_argument("--motion-only", action="store_true")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--check", type=int, default=3)
    p.add_argument("--work-dir", type=Path, default=Path.home() / ".cache/sign-translator/rc")
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    forms = FORM_SETS[args.forms] if args.forms in FORM_SETS else json.loads(args.forms)
    if "base" not in forms or forms["base"]:
        raise SystemExit("the forms need the base (variant None)")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    import meaning_pack_read as MPR
    import scripts.rc_translate as rc
    import stacked_read as S
    import devset as D
    import engine as E
    from decompose import whole
    from evaluate_text_to_motion import at_rate, load_state
    from rc0_candidate_v5_check import bundle_v5
    from s2_lib import load_manifest_at
    from signtranslator.generation.composition_v2 import finger_filter_state
    from signtranslator.generation import wrist_composition as WC
    from tcommon import CachingStore, load_v1_lean
    from train_text_to_motion import make_store
    from d20_plan import EVAL_MIX, EVAL_MIX_SHA
    config, bundle, _, rstore = bundle_v5(args.work_dir)
    b, res = rc.read_views(bundle)
    hz, order = config["finger_filter"]["hz"], config["finger_filter"]["order"]
    store = CachingStore(make_store("r2"), args.cache_dir)
    sub = D.subset(store, args.n)
    texts = [x["text"] for x in sub]
    partner = D.derangement(texts)
    E.check_texts([x["text"] for x in sub], texts)
    if not args.motion_only:
        import score_back_translation as sbt
        import sentence_word_spotting as sws
        import validate_sign_recognizer as vsr
        template = S.blank_template(rstore, load_manifest_at(rstore, EVAL_MIX, EVAL_MIX_SHA))
        kp = json.loads(store.get(f"training-runs/{TRANSLATOR_RUN}/best.json"))["checkpoint_key"]
        translator, kind = load_v1_lean(store, kp, args.cache_dir)
        recogniser, labels, _ = vsr.load_model(rstore, RECOGNISER, "cpu")
        index = {g: k for k, g in enumerate(labels)}
    jobs = [(int(d), i) for d in args.draws.split(",") for i in range(len(sub))][args.start:args.start + args.count]
    rows, draw_cache, shas, checks = [], {}, {}, []
    for b0 in range(0, len(jobs), args.batch):
        group = jobs[b0:b0 + args.batch]
        built = []
        for d, i in group:
            if d not in draw_cache:
                draw_cache.clear()
                draw_cache[d], shas[d] = D.draw_words(store, d)
                checked = 0
            x = sub[i]
            states = {e: load_state(rstore, *draw_cache[d][e]) for e in sorted(set(x["words"]))}
            sid = f"round15-eval-core_crossfade@predicted:{x['i']}"
            cache = E.VariantCache(partial(E.compose_variant, b, res, states, margin=.1, sample_id=sid))
            out, recs = {}, {}
            for name, v in forms.items():
                st, rec = cache.get(x["words"], [None] * len(x["words"]), x["frames"], v)
                out[name], recs[name] = st, rec
            if sum(c[1] == d for c in checks) < args.check:
                theirs, _ = MPR.compose_at(b, res, states, x["words"], [None] * len(x["words"]), x["frames"], margin=.1, sample_id=sid)
                checks.append((i, d, WC.state_digest(theirs) == WC.state_digest(out["base"])))
            same_as_base = {n: WC.state_digest(s) == WC.state_digest(out["base"]) for n, s in out.items() if n != "base"}
            out = {n: finger_filter_state(s, hz, order=order) for n, s in out.items()}
            meta = dict(draw=d, i=i, id=x["id"], video=x["video"], frames=x["frames"],
                        lengths={n: len(s.timestamps) for n, s in out.items()}, wrist_raw={n: whole(s) for n, s in out.items()},
                        same_as_base=same_as_base, trimmed={n: r.get("trimmed_frames") for n, r in recs.items() if "trimmed_frames" in r})
            built.append((out, meta))
        if not args.motion_only:
            ll = {}
            for name in forms:
                st = [o[name] for o, _ in built]
                own = sbt.reference_log_likelihood(translator, kind, st, [texts[i] for _, i in group], batch=args.batch)
                wrong = sbt.reference_log_likelihood(translator, kind, st, [texts[partner[i]] for _, i in group], batch=args.batch)
                ll[name] = (own, wrong)
            keys = sorted({(k, m["lengths"][n]) for k, (_, m) in enumerate(built) for n in forms})
            bl = sbt.reference_log_likelihood(translator, kind, [S.blank_of(template, L) for _, L in keys],
                                              [texts[group[k][1]] for k, _ in keys], batch=args.batch)
            blank = {q: r["per_token"] for q, r in zip(keys, bl)}
            for k, (o, m) in enumerate(built):
                i = group[k][1]
                own_w, other_w = sws.sentence_labels(texts[i], set(labels)), sws.sentence_labels(texts[partner[i]], set(labels))
                m["ll"] = {n: [ll[n][0][k]["per_token"], ll[n][1][k]["per_token"], blank[(k, m["lengths"][n])]] for n in forms}
                m["spot"] = {}
                for n in forms:
                    pred = sws.window_predictions(recogniser, at_rate(o[n], FPS), "cpu", windows=SPOT["windows"], hop=SPOT["hop"],
                                                  k=SPOT["top_k"])
                    m["spot"][n] = dict(own=sws.score_form([pred], [own_w], index)[0]["recall"],
                                        other=sws.score_form([pred], [other_w], index)[0]["recall"])
        rows += [m for _, m in built]
        print(f"{b0 + len(group)} of {len(jobs)}, rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB", flush=True)
    if not all(c[2] for c in checks):
        raise SystemExit(f"the base differs from compose_at: {[c for c in checks if not c[2]]}")
    data = json.dumps(dict(kind="wrist-dev-read", forms=forms, motion_only=args.motion_only, n=args.n, cache_shas=shas,
                           checks=checks, rows=rows)).encode()
    with open(args.output, "xb") as f:
        f.write(data)
    print(args.output, hashlib.sha256(data).hexdigest(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
