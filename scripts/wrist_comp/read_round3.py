"""Wrist composition research, step 7: asymmetric travel trims (lead tau, trail tau) and tau 0.15, alone and with phrase-final
lengthening, after step 6 (read_round2.py, whose docstring follows). Step 6 (report only, local CPU, D20 only, one draw): the second set of forms, after steps 4-5 found
that the travel trim at 0.1 keeps v1 (+0.004 nats) but costs recogniser v2 3.6 spotting points, the weak-hand hold costs both, and
phrase-final lengthening keeps the margin and spotting but costs 0.02 of sentence-specific margin. Per sentence and form: the raw
wrist sums (``decompose.whole``), v1's likelihood of the own and the deranged reference, the blank at the form's length, and
recogniser v2's own-word and next-sentence-word recall. Built as ``read_v1.py`` builds (RC0 v5 at T*, finger filter on).

Forms: base; trim0.2; trim_lead0.1 (lead margins only); trim_lead0.2; final_hold (the sentence's last frame held for as many
frames as final lengthening adds); tempo1.07 (the whole sign-fitted plan at 1.07 x T*'s frames); trim0.2+final (final
lengthening on the trim0.2 parts). Writes one JSON (refuses to overwrite).
"""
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

O = "acquisition/2026-10-17-v1/youtube-asl-v1"
STORED_SHARD = f"{O}/round20/phase-a/a10-predicted-gains-r10-shard0.json"
STORED_SHARD_SHA = "659b4f0050e19c0e27e5f924dc56f172ffe9d726330fc1246ebbe886b56cbc49"
TRANSLATOR_RUN = "back-translator-kp2d-uwb-ft-v1"
RECOGNISER = "sign-recognizer-v2"
SPOT = dict(windows=(.6, .9, 1.2), hop=.1, top_k=5)
FPS = 24.
TEMPO = 1.07
FORMS = ("base", "trim0.15", "trim_l0.1_t0.2", "trim_l0.1_t0.2+final", "trim0.15+final")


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
    import sentence_word_spotting as sws
    import stacked_read as S
    import validate_sign_recognizer as vsr
    from evaluate_text_to_motion import at_rate, load_state
    from rc0_candidate_v5_check import bundle_v5
    from round20_lib import cached_material
    from round20_word_cache import entry_hash
    from s2_lib import load_manifest_at
    from signtranslator.data.text_motion_dataset import DirectoryStore
    from signtranslator.generation.compositional import CORE_RULE, parts_from_pieces, render
    from signtranslator.generation.composition_v2 import finger_filter_state
    from signtranslator.generation import wrist_composition as WC
    from tcommon import CachingStore, load_v1_lean
    from train_text_to_motion import make_store
    from d20_plan import EVAL_MIX, EVAL_MIX_SHA
    from decompose import whole
    config, bundle, _, rstore = bundle_v5(args.work_dir)
    b, res = rc.read_views(bundle)
    hz, order = config["finger_filter"]["hz"], config["finger_filter"]["order"]
    store = CachingStore(make_store("r2"), args.cache_dir)
    raw = store.get(STORED_SHARD)
    if hashlib.sha256(raw).hexdigest() != STORED_SHARD_SHA:
        raise SystemExit("the stored a10 shard differs from its pin")
    shard = json.loads(raw)
    texts, perm = shard["texts"], shard["reference_derangement"]
    del raw, shard
    template = S.blank_template(rstore, load_manifest_at(rstore, EVAL_MIX, EVAL_MIX_SHA))
    kp = json.loads(store.get(f"training-runs/{TRANSLATOR_RUN}/best.json"))["checkpoint_key"]
    translator, kind = load_v1_lean(store, kp, args.cache_dir)
    recogniser, labels, _ = vsr.load_model(rstore, RECOGNISER, "cpu")
    index = {g: k for k, g in enumerate(labels)}
    plan_rows = json.loads(args.plan.read_text())["rows"]
    n_all = len(plan_rows)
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
        wins = []
        for w, s in zip(words, material["segments"]):
            w0 = cores00(w, states[w])
            cw, cok = WC.clip_wrists(states[w])
            wins.append((w, s, w0, cw, cok))

        def trimmed(lead_tau, trail_tau):
            pieces = []
            for w, s, w0, cw, cok in wins:
                lo, _ = WC.travel_trim_window(cw, cok, s["lo"], s["hi"], w0["lo"], w0["hi"], lead_tau)
                _, hi = WC.travel_trim_window(cw, cok, s["lo"], s["hi"], w0["lo"], w0["hi"], trail_tau)
                pieces.append(dict(state=states[w], lo=lo, hi=hi))
            return parts_from_pieces(pieces)
        fplan = WC.final_lengthening(plan)
        added = fplan["frames"] - frames
        t15, tas = trimmed(.15, .15), trimmed(.1, .2)
        out = {"base": base, "trim0.15": render(t15, plan, sample_id=sid), "trim_l0.1_t0.2": render(tas, plan, sample_id=sid),
               "trim_l0.1_t0.2+final": render(tas, fplan, sample_id=sid), "trim0.15+final": render(t15, fplan, sample_id=sid)}
        out = {k: finger_filter_state(v, hz, order=order) for k, v in out.items()}
        lengths = {k: len(v.timestamps) for k, v in out.items()}
        wr = {k: whole(v) for k, v in out.items()}
        blanks = {n: S.blank_of(template, n) for n in sorted(set(lengths.values()))}
        return out, blanks, dict(frames=frames, lengths=lengths, wrist_raw=wr)

    clips = [i for i in range(args.start, min(n_all, args.start + args.clips)) if "words" in plan_rows[i]]
    rows = []
    for b0 in range(0, len(clips), args.batch):
        group = clips[b0:b0 + args.batch]
        built = [forms_of(i) for i in group]
        ll = {}
        for f in FORMS:
            st = [x[0][f] for x in built]
            own = sbt.reference_log_likelihood(translator, kind, st, [texts[i] for i in group], batch=args.batch)
            wrong = sbt.reference_log_likelihood(translator, kind, st, [texts[perm[i]] for i in group], batch=args.batch)
            ll[f] = (own, wrong)
        blank_ll = {}
        for k, i in enumerate(group):
            for n_, st in built[k][1].items():
                blank_ll[(k, n_)] = st
        keys = list(blank_ll)
        bl = sbt.reference_log_likelihood(translator, kind, [blank_ll[q] for q in keys], [texts[group[q[0]]] for q in keys],
                                          batch=args.batch)
        blank_by = {q: r["per_token"] for q, r in zip(keys, bl)}
        for k, i in enumerate(group):
            meta = built[k][2]
            spot_own = sws.sentence_labels(texts[i], set(labels))
            spot_next = sws.sentence_labels(texts[(i + 1) % n_all], set(labels))
            spots = {}
            for f in FORMS:
                pred = sws.window_predictions(recogniser, at_rate(built[k][0][f], FPS), "cpu", windows=SPOT["windows"],
                                              hop=SPOT["hop"], k=SPOT["top_k"])
                spots[f] = dict(own=sws.score_form([pred], [spot_own], index)[0], other=sws.score_form([pred], [spot_next], index)[0])
            rows.append(dict(clip=i, **meta, spot=spots,
                             ll={f: [ll[f][0][k]["per_token"], ll[f][1][k]["per_token"], blank_by[(k, meta["lengths"][f])]]
                                 for f in FORMS}))
        print(f"{b0 + len(group)} of {len(clips)}, rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB", flush=True)
    data = json.dumps(dict(kind="wrist-comp-round3", translator=kp, recogniser=RECOGNISER, forms=FORMS, rows=rows)).encode()
    with open(args.output, "xb") as f:
        f.write(data)
    print(args.output, hashlib.sha256(data).hexdigest(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
