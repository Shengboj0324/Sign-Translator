"""Wrist composition research, step 5 (report only, local CPU, D20 only): recogniser v2's word spotting (the declared reads' spotting
guard: own-word recall, round15_compose_eval's windows 0.6/0.9/1.2 s, hop 0.1 s, top 5) on the same forms as ``read_v1.py``, built
the same way (RC0 v5 at T* on D20, finger filter on). Writes one JSON (refuses to overwrite)."""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]

FPS = 24.
RECOGNISER = "sign-recognizer-v2"
SPOT = dict(windows=(.6, .9, 1.2), hop=.1, top_k=5)          # round15_compose_eval.SPOT
FORMS = ("base", "margin0", "trim0.1", "hold_lex", "hold_lex+trim0.1", "final_lengthen")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--generated-dir", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--clips", type=int, default=500)
    p.add_argument("--work-dir", type=Path, default=Path.home() / ".cache/sign-translator/rc")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    import torch
    torch.set_num_threads(1)
    import round15_stage2 as r2
    import scripts.rc_translate as rc
    import sentence_word_spotting as sws
    import validate_sign_recognizer as vsr
    from evaluate_text_to_motion import at_rate, load_state
    from rc0_candidate_v5_check import bundle_v5
    from round20_lib import cached_material
    from round20_word_cache import entry_hash
    from signtranslator.data.text_motion_dataset import DirectoryStore
    from signtranslator.generation.compositional import CORE_RULE, parts_from_pieces, render
    from signtranslator.generation.composition_v2 import finger_filter_state
    from signtranslator.generation import wrist_composition as WC
    from wrist_guard_history import sign_types
    from decompose import ASLLEX
    config, bundle, _, rstore = bundle_v5(args.work_dir)
    b, res = rc.read_views(bundle)
    hz, order = config["finger_filter"]["hz"], config["finger_filter"]["order"]
    types = sign_types(ASLLEX.read_bytes())
    recogniser, labels, _ = vsr.load_model(rstore, RECOGNISER, "cpu")
    index = {g: k for k, g in enumerate(labels)}
    plan_rows = json.loads(args.plan.read_text())["rows"]
    local = DirectoryStore(args.generated_dir)
    cores01 = partial(r2.sign_core, fractions=b["fractions"], margin=.1, tighten=False)
    cores00 = partial(r2.sign_core, fractions=b["fractions"], margin=0., tighten=False)
    rows = []
    stop = min(len(plan_rows), args.start + args.clips)
    for i in range(args.start, stop):
        pr = plan_rows[i]
        if "words" not in pr:
            continue
        words, frames = pr["words"], int(pr["frames"])
        states = {}
        for e in sorted(set(words)):
            if e in bundle["words"]:
                r = bundle["words"][e]
                states[e] = rc.load_word_state(rstore, r["state_key"], r["state_sha256"])
            else:
                r = json.loads((args.generated_dir / f"{entry_hash(e)}.json").read_text())
                states[e] = load_state(local, r["state_key"], r["state_sha256"])
        planned = r2.plan_words(list(words), b["plan_model"], res["vocab"])
        job = dict(mode="core_crossfade", words=list(words), generate=planned["generate"], targets=planned["targets"],
                   weights=planned["weights"], block="matched")
        material = cached_material(job, states, cores=cores01, rule=dict(CORE_RULE, margin=.1))
        plan = r2._fitted(job, range(len(words)), b["model"], frames / FPS)
        assert plan["frames"] == frames
        sid = f"round15-eval-core_crossfade@predicted:{i}"
        base = render(material["parts"], plan, sample_id=sid)
        pieces = []
        for w, s in zip(words, material["segments"]):
            w0 = cores00(w, states[w])
            cw, cok = WC.clip_wrists(states[w])
            lo, hi = WC.travel_trim_window(cw, cok, s["lo"], s["hi"], w0["lo"], w0["hi"], .1)
            pieces.append(dict(state=states[w], lo=lo, hi=hi))
        trim = render(parts_from_pieces(pieces), plan, sample_id=sid)
        lex1 = [types.get(w, "unknown") == "one" for w in words]
        forms = {"base": base,
                 "margin0": render(cached_material(job, states, cores=cores00, rule=dict(CORE_RULE, margin=0.))["parts"], plan,
                                   sample_id=sid),
                 "trim0.1": trim, "hold_lex": WC.weak_hand_hold(base, plan, lex1),
                 "hold_lex+trim0.1": WC.weak_hand_hold(trim, plan, lex1),
                 "final_lengthen": render(material["parts"], WC.final_lengthening(plan), sample_id=sid)}
        spot_words = sws.sentence_labels(pr["text"], set(labels))
        out = {}
        for f, st in forms.items():
            st = finger_filter_state(st, hz, order=order)
            pred = sws.window_predictions(recogniser, at_rate(st, FPS), "cpu", windows=SPOT["windows"], hop=SPOT["hop"],
                                          k=SPOT["top_k"])
            out[f] = sws.score_form([pred], [spot_words], index)[0]
        rows.append(dict(clip=i, spot_words=len(spot_words), spot=out))
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{stop}", flush=True)
    data = json.dumps(dict(kind="wrist-comp-spotting", recogniser=RECOGNISER, forms=FORMS, rows=rows)).encode()
    with open(args.output, "xb") as f:
        f.write(data)
    print(args.output, hashlib.sha256(data).hexdigest(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
