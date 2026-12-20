"""W5 phase 2 preparation (report only, local, read-only; no instrument): the motion of the declared variants through the
real compose path, ``round15_compose_eval.render_round20`` with the run's own parsed options, before any read.

Arms, all W14b best of 16 (gains on, ``cache-w14b-r10``), r10, sign-fitted, ``core_crossfade@predicted`` on D20:
- ``official``: ``--core-margin 0.1`` (the official form; must equal the stored a10 shard's per-clip wrist speed and
  predicted frames on every clip, or the script stops);
- ``v1``: ``--core-margin 0``;
- ``v2``: ``--core-margin 0 --core-squeeze-cap 1.5``;
- ``v3``: ``--core-margin 0 --core-squeeze-cap 1.25``.
Each arm's options are parsed by ``round15_compose_eval.main``'s own parser and refusals (its ``run`` is replaced by a
capture), from a10's own run line. Per clip: the stored metric (``compositional_baseline.motion_rows``, as the run's
motion rows) of each arm's @predicted state and of the real clip, the plan's frames, gaps and core frames with each core's
native frames; and the cap's invariants are checked on every capped clip (no core squeezed by steps beyond the cap, gaps
equal to v1's, frames = v1's + the frames the cores gained, cores already within the cap unchanged).

Writes one JSON per clip range (refuses to overwrite); reads R2 only. ``--summary FILES``: the table (ratio to real on
the same clips, absolute raw pooled, length over the reference and over the official form).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

FPS = 24.
O = "acquisition/2026-10-17-v1/youtube-asl-v1"
A = f"{O}/round20/phase-a"
R10 = f"{O}/round10-mixed-v1/manifest.json"
R10SHA = "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"
D20 = f"{O}/round20/d20.json"
D20SHA = "d311703b748821822f65f8e65c5e6bd81422d5e16231171f0ab1ea54e185dabe"
MODEL = "42389ca48d48ac9923843557d66cd3e98c0faf0d5df54a3d5752ddb41f4e6f21"
CACHE = f"{A}/cache-w14b-r10/index.json"
CACHESHA = "d316d544b3a76099e6b5960a8c521ec57aa232f583379b09043b8ec17fc9756a"
STORED = f"{A}/a10-predicted-gains-r10-shard0.json"
STOREDSHA = "659b4f0050e19c0e27e5f924dc56f172ffe9d726330fc1246ebbe886b56cbc49"
FORM = "core_crossfade"
PREDICTED = f"{FORM}@predicted"
# a10's own run line (runpod/fleet/round20_phase_a.sh, phase a10, ARM=gains), the margin given per arm
A10 = (f"run --mix-key {R10} --mix-sha256 {R10SHA} --sentences-key {D20} --sentences-sha256 {D20SHA} --clips 500 "
       f"--selection stage1 --timing sign-fitted --expect-model-sha256 {MODEL} --likelihood --device cpu "
       f"--variants {FORM} --word-cache-key {CACHE} --word-cache-sha256 {CACHESHA} --word-cache-n 16 "
       f"--recognizer-run sign-recognizer-v2 --predicted-duration --expect-duration-model=-0.083,0.3691,18289")
ARMS = dict(official="--core-margin 0.1", v1="--core-margin 0", v2="--core-margin 0 --core-squeeze-cap 1.5",
            v3="--core-margin 0 --core-squeeze-cap 1.25")
SPAN_RAW_POOLED = (.859, 1.546)     # plan, "Real-signer wrist span, rerun with clips counted" (unreviewed; read by no rule)


def parsed(arm: str, tmp: Path):
    """The args object ``round15_compose_eval.run`` would receive for an arm (its own parser and refusals)."""
    import round15_compose_eval as ce
    seen = {}
    real_run = ce.run
    ce.run = lambda args: seen.setdefault("args", args) and {}
    try:
        argv = f"{A10} {ARMS[arm]}".split() + ["--store", f"dir:{tmp}", "--output-file", str(tmp / f"{arm}.json")]
        assert ce.main(argv) == 0
    finally:
        ce.run = real_run
    return seen["args"]


def check_cap(plan, base, native, cap):
    """The cap's invariants against the uncapped plan of the same margin (``base``)."""
    from signtranslator.generation.compositional_grammar import squeeze_floor
    assert plan["gaps"] == base["gaps"] and plan.get("lead", 0) == base.get("lead", 0) and plan.get("trail", 0) == base.get("trail", 0)
    added = sum(plan["cores"]) - sum(base["cores"])
    assert added >= 0 and plan["frames"] == base["frames"] + added == plan["squeeze_cap"]["frames_before"] + plan["squeeze_cap"]["frames_added"]
    for n, n0, N in zip(plan["cores"], base["cores"], native):
        assert n >= n0
        if n0 == 0:
            assert n == 0
            continue
        if N >= 2:
            assert (N - 1) / (n - 1) <= cap + 1e-12 if n > 1 else False, (N, n, cap)
        if N <= 1 or (n0 > 1 and (N - 1) / (n0 - 1) <= cap):
            assert n == n0, (N, n0, n, cap)               # already within the cap: unchanged
        else:
            assert n == squeeze_floor(N, cap)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--clips", type=int, default=500)
    p.add_argument("--output-file")
    p.add_argument("--summary", help="comma-separated output files of every range: print the table")
    args = p.parse_args(argv)
    if args.summary:
        return summary([f for f in args.summary.split(",") if f])
    if not args.output_file or Path(args.output_file).exists():
        raise SystemExit("give a new --output-file")
    import tempfile
    from functools import partial
    import round15_compose_eval as ce
    import round15_stage2 as r2
    import round15_stage2_fit as fit
    from compositional_baseline import motion_rows, shuffle_order
    from evaluate_text_to_motion import at_rate, load_state
    from round20_lib import cached_material, load_sentence_set
    from sentence_exposure_diagnostic import derangement
    from signtranslator.data_engineering.corpus_manifest import load_manifest
    from signtranslator.generation.composition_v2 import fit_duration_model, predicted_seconds
    from signtranslator.generation.compositional import CORE_RULE, crossfade_frames, isolated_corpora, training_vocabulary
    from train_text_to_motion import make_store
    tmp = Path(tempfile.mkdtemp(prefix="w5v-"))
    arms = {a: parsed(a, tmp) for a in ARMS}
    for a, x in arms.items():
        assert x.timing == "sign-fitted" and x.retime == "reference" and x.predicted_duration and x.word_cache_n == 16
    assert arms["official"].core_margin == .1 and arms["official"].core_squeeze_cap is None
    assert arms["v1"].core_margin == 0. and arms["v1"].core_squeeze_cap is None
    assert (arms["v2"].core_squeeze_cap, arms["v3"].core_squeeze_cap) == (1.5, 1.25)
    store = make_store("r2")

    def pinned(key, sha):
        b = store.get(key)
        if hashlib.sha256(b).hexdigest() != sha:
            raise SystemExit(f"{key} differs from its pin")
        return b
    with tempfile.TemporaryDirectory() as t:
        path = Path(t) / "m.json"; path.write_bytes(store.get(R10) + b"\n")
        manifest = load_manifest(path, expected_sha256=R10SHA)
    val = load_sentence_set(json.loads(pinned(D20, D20SHA)), manifest, R10, R10SHA)[:500]
    corpora = isolated_corpora(manifest)
    vocab = training_vocabulary(manifest, corpora)
    model, _ = fit.fit_model(fit.agc._store("r2"), R10, R10SHA, corpora)
    if model["sha256"] != MODEL:
        raise SystemExit(f"stage-2 model {model['sha256']}")
    fractions = fit.sign_fractions(manifest, vocab)
    duration = fit_duration_model(manifest)
    ce.check_duration_model(duration, "-0.083,0.3691,18289")
    index = {r["entry"]: r for r in json.loads(pinned(CACHE, CACHESHA))["entries"]}
    stored = {c["clip"]: c for c in json.loads(pinned(STORED, STOREDSHA))["clips"]}
    texts = [r["text"] for r in val]
    n = len(val)
    details, words1 = ce.stage1_selection(texts, vocab)
    plans = [r2.plan_words(w, model, vocab, rows=d) for w, d in zip(words1, details)]
    stop = min(n, args.start + args.clips)
    mine = list(range(args.start, stop))
    refs = {i: at_rate(load_state(store, val[i]["continuous"]["state_key"], val[i]["continuous"]["state_sha256"]), FPS) for i in mine}
    seconds = [float(refs[i].timestamps[-1] - refs[i].timestamps[0]) + 1 / FPS if i in refs else 1. for i in range(n)]
    orders = [shuffle_order(len(pl["entries"]), i, 0) for i, pl in enumerate(plans)]
    jobs = r2.plan_jobs([FORM], plans, derangement(n, 1), orders, seconds=seconds, vocab=vocab, timing="sign-fitted",
                        overlap=crossfade_frames(.15))
    states = {}
    rows = []
    for i in mine:
        job = jobs[(FORM, "", i)]
        st = stored[i]
        real = motion_rows([refs[i]], [refs[i]], FPS)[0]
        row = dict(clip=i, sign=val[i]["sign"], frames_reference=len(refs[i].timestamps),
                   real_wrist=real["wrist_speed"], stored_real_wrist=st["motion"]["real"]["wrist_speed"])
        if real["wrist_speed"] != st["motion"]["real"]["wrist_speed"] and not (real["wrist_speed"] is None is st["motion"]["real"]["wrist_speed"]):
            raise SystemExit(f"clip {i}: real wrist {real['wrist_speed']} against stored {st['motion']['real']['wrist_speed']}")
        if job is None:
            row["empty"] = True
            rows.append(row)
            continue
        for w in job["words"]:
            if w not in states:
                pick = index[w]["chosen"]["16"]
                states[w] = load_state(store, pick["state_key"], pick["state_sha256"])
        pred = predicted_seconds(duration, texts[i])
        out, plans_of, natives = {}, {}, {}
        for a, x in arms.items():
            cores = partial(r2.sign_core, fractions=fractions, margin=x.core_margin, tighten=x.tighten_cores)
            material = cached_material(job, states, cores=cores, rule=dict(CORE_RULE, margin=x.core_margin))
            state, plan = ce.render_round20(x, material, job, pred, model, vocab, order=None,
                                            sample_id=f"round15-eval-{FORM}@predicted:{i}", space=None)
            if len(state.timestamps) != plan["frames"]:
                raise SystemExit(f"clip {i} {a}: rendered length differs from the plan")
            natives[a] = [len(c.timestamps) for c in material["parts"]["cores"]]
            plans_of[a] = plan
            m = motion_rows([state], [refs[i]], FPS)[0]
            out[a] = dict(wrist=m["wrist_speed"], frames=plan["frames"], cores=list(plan["cores"]), gaps=list(plan["gaps"]),
                          native=natives[a], **({"squeeze_cap": plan["squeeze_cap"]} if "squeeze_cap" in plan else {}))
        # the official arm is the stored read, clip for clip
        so = st["motion"][PREDICTED]["wrist_speed"]
        if out["official"]["wrist"] != so:
            raise SystemExit(f"clip {i}: official wrist {out['official']['wrist']} against stored {so}")
        if out["official"]["frames"] != st["plans"][FORM]["predicted"]["frames"]:
            raise SystemExit(f"clip {i}: official frames {out['official']['frames']} against stored")
        # v1 is the official plan with margin-0 cores (the plan does not depend on the margin)
        assert plans_of["v1"]["cores"] == plans_of["official"]["cores"] and plans_of["v1"]["gaps"] == plans_of["official"]["gaps"]
        assert natives["v1"] == natives["v2"] == natives["v3"]
        for a, cap in (("v2", 1.5), ("v3", 1.25)):
            check_cap(plans_of[a], plans_of["v1"], natives["v1"], cap)
        row["arms"] = out
        rows.append(row)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{stop}", flush=True)
    data = json.dumps(dict(kind="w5-variant-motion", start=args.start, stop=stop, rows=rows)).encode()
    with open(args.output_file, "xb") as f:
        f.write(data)
    print(args.output_file, hashlib.sha256(data).hexdigest(), flush=True)
    return 0


def summary(files) -> int:
    rows = []
    for f in files:
        rows += json.loads(Path(f).read_text())["rows"]
    rows.sort(key=lambda r: r["clip"])
    if [r["clip"] for r in rows] != list(range(len(rows))):
        raise SystemExit("the ranges are not one contiguous set of clips")
    full = [r for r in rows if not r.get("empty")]
    real_all = np.mean([r["real_wrist"] for r in rows if r["real_wrist"] is not None])
    real_same = np.mean([r["real_wrist"] for r in full if r["real_wrist"] is not None])
    ref = sum(r["frames_reference"] for r in full)
    off = sum(r["arms"]["official"]["frames"] for r in full)
    out = dict(clips=len(rows), with_words=len(full), real_mean_all=round(float(real_all), 4), real_mean_same=round(float(real_same), 4))
    for a in ARMS:
        w = [r["arms"][a]["wrist"] for r in full if r["arms"][a]["wrist"] is not None]
        fr = sum(r["arms"][a]["frames"] for r in full)
        raised = [r["arms"][a]["squeeze_cap"]["cores_raised"] for r in full if "squeeze_cap" in r["arms"][a]]
        out[a] = dict(absolute_raw_pooled=round(float(np.mean(w)), 4), ratio_same_clips=round(float(np.mean(w) / real_same), 4),
                      ratio_stored_convention=round(float(np.mean(w) / real_all), 4), clips=len(w),
                      inside_span_raw_pooled=bool(SPAN_RAW_POOLED[0] <= np.mean(w) <= SPAN_RAW_POOLED[1]),
                      seconds_over_reference=round(fr / ref, 4), length_over_official=round(fr / off, 4),
                      **({"cores_raised": int(sum(raised)), "cores": int(sum(len(r["arms"][a]["cores"]) for r in full))} if raised else {}))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
