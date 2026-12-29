"""Wrist composition research, step 4b: the weak-hand hold's variants (held pose and strength), after step 4 found the
perseverating full hold costs v1 0.075 nats. Same build and read as ``read_v1.py``; also each form's raw wrist sums.

Step 4 (report only, local CPU, D20 only): instrument v1's likelihood of each sentence's own reference
and of a deranged one, for RC0 candidate v5 rebuilt on D20 and for the motion variants of ``decompose.py``, plus the blank at each
length. This is the local, undeclared simulation the evidence rule asks for before any declared read; it decides nothing.

Forms (all with RC0's finger filter, as the entry point outputs them): base (RC0 v5 at T*), margin0 (W5's V1 lever on this base, a
calibration against W5's declared read), trim0.1, hold_lex, hold_lex+trim0.1, final_lengthen; blanks at T* and at the lengthened
frames. The derangement is the stored a10 shard's (D20's own). Writes one JSON (refuses to overwrite).
"""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import resource
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "transitions")]

O = "acquisition/2026-10-17-v1/youtube-asl-v1"
STORED_SHARD = f"{O}/round20/phase-a/a10-predicted-gains-r10-shard0.json"
STORED_SHARD_SHA = "659b4f0050e19c0e27e5f924dc56f172ffe9d726330fc1246ebbe886b56cbc49"
TRANSLATOR_RUN = "back-translator-kp2d-uwb-ft-v1"
FPS = 24.
FORMS = ("base", "hold_lex", "hold_medoid", "hold_lex_half", "hold_medoid_half", "hold_medoid+trim0.1", "blank")


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--generated-dir", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--clips", type=int, default=500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--work-dir", type=Path, default=Path.home() / ".cache/sign-translator/rc")
    p.add_argument("--cache-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    import torch
    torch.set_num_threads(1)
    import round15_stage2 as r2
    import scripts.rc_translate as rc
    import score_back_translation as sbt
    import stacked_read as S
    from evaluate_text_to_motion import load_state
    from rc0_candidate_v5_check import bundle_v5
    from round20_lib import cached_material
    from round20_word_cache import entry_hash
    from signtranslator.data.text_motion_dataset import DirectoryStore
    from signtranslator.generation.compositional import CORE_RULE, parts_from_pieces, render
    from signtranslator.generation.composition_v2 import finger_filter_state
    from signtranslator.generation import wrist_composition as WC
    from tcommon import CachingStore, load_v1_lean
    from train_text_to_motion import make_store
    from wrist_guard_history import sign_types
    from decompose import ASLLEX, whole
    config, bundle, _, rstore = bundle_v5(args.work_dir)
    b, res = rc.read_views(bundle)
    hz, order = config["finger_filter"]["hz"], config["finger_filter"]["order"]
    types = sign_types(ASLLEX.read_bytes())
    store = CachingStore(make_store("r2"), args.cache_dir)
    raw = store.get(STORED_SHARD)
    if hashlib.sha256(raw).hexdigest() != STORED_SHARD_SHA:
        raise SystemExit("the stored a10 shard differs from its pin")
    shard = json.loads(raw)
    texts, perm = shard["texts"], shard["reference_derangement"]
    del raw, shard
    from s2_lib import load_manifest_at
    from d20_plan import EVAL_MIX, EVAL_MIX_SHA
    template = S.blank_template(rstore, load_manifest_at(rstore, EVAL_MIX, EVAL_MIX_SHA))
    kp = json.loads(store.get(f"training-runs/{TRANSLATOR_RUN}/best.json"))["checkpoint_key"]
    translator, kind = load_v1_lean(store, kp, args.cache_dir)
    plan_rows = json.loads(args.plan.read_text())["rows"]
    local = DirectoryStore(args.generated_dir)
    cores01 = partial(r2.sign_core, fractions=b["fractions"], margin=.1, tighten=False)
    cores00 = partial(r2.sign_core, fractions=b["fractions"], margin=0., tighten=False)

    def word_states(words):
        st = {}
        for e in sorted(set(words)):
            if e in bundle["words"]:
                r = bundle["words"][e]
                st[e] = rc.load_word_state(rstore, r["state_key"], r["state_sha256"])
            else:
                r = json.loads((args.generated_dir / f"{entry_hash(e)}.json").read_text())
                st[e] = load_state(local, r["state_key"], r["state_sha256"])
        return st

    def forms_of(i):
        pr = plan_rows[i]
        words, frames = pr["words"], int(pr["frames"])
        states = word_states(words)
        planned = r2.plan_words(list(words), b["plan_model"], res["vocab"])
        job = dict(mode="core_crossfade", words=list(words), generate=planned["generate"], targets=planned["targets"],
                   weights=planned["weights"], block="matched")
        material = cached_material(job, states, cores=cores01, rule=dict(CORE_RULE, margin=.1))
        plan = r2._fitted(job, range(len(words)), b["model"], frames / FPS)
        assert plan["frames"] == frames and [int(x) for x in plan["cores"]] == pr["plan_cores"]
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
        out = {"base": base, "hold_lex": WC.weak_hand_hold(base, plan, lex1),
               "hold_medoid": WC.weak_hand_hold(base, plan, lex1, source="medoid"),
               "hold_lex_half": WC.weak_hand_hold(base, plan, lex1, strength=.5),
               "hold_medoid_half": WC.weak_hand_hold(base, plan, lex1, source="medoid", strength=.5),
               "hold_medoid+trim0.1": WC.weak_hand_hold(trim, plan, lex1, source="medoid")}
        out = {k: finger_filter_state(v, hz, order=order) for k, v in out.items()}
        wr = {k: whole(v) for k, v in out.items()}
        out["blank"] = S.blank_of(template, frames)
        return out, dict(frames=frames, one_handed=sum(lex1), words=len(words), wrist_raw=wr)

    clips = [i for i in range(args.start, min(len(plan_rows), args.start + args.clips)) if "words" in plan_rows[i]]
    rows = []
    for b0 in range(0, len(clips), args.batch):
        group = clips[b0:b0 + args.batch]
        built = [forms_of(i) for i in group]
        res_ = {}
        for f in FORMS:
            st = [x[0][f] for x in built]
            own = sbt.reference_log_likelihood(translator, kind, st, [texts[i] for i in group], batch=args.batch)
            wrong = (sbt.reference_log_likelihood(translator, kind, st, [texts[perm[i]] for i in group], batch=args.batch)
                     if not f.startswith("blank") else [dict(per_token=None)] * len(group))
            res_[f] = (own, wrong)
        for k, i in enumerate(group):
            rows.append(dict(clip=i, **built[k][1],
                             ll={f: [res_[f][0][k]["per_token"], res_[f][1][k]["per_token"], res_[f][0][k]["tokens"]] for f in FORMS}))
        print(f"{b0 + len(group)} of {len(clips)}, rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB", flush=True)
    data = json.dumps(dict(kind="wrist-comp-v1-read-hold", translator=kp, forms=FORMS, rows=rows)).encode()
    with open(args.output, "xb") as f:
        f.write(data)
    print(args.output, hashlib.sha256(data).hexdigest(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
