"""W5 split (report only, local, read-only): where does the official composition form's wrist speed come from?

Official form: W14b, best of 16 (v3d), gains on, r10 vocabulary, sign-fitted cores margin 0.1, core_crossfade@predicted, D20.
Rebuilt with the stored code path (as scripts/comp_a2_left_arm.py rebuilds a9, with the gains-on cache instead), checked
against the stored a10 shard's per-clip wrist_speed and against the rater-read-1 export's state hashes.

Per clip, per side (left, right, pooled = both wrists' steps together, as keypoint_statistics) and per rate (raw, 3 Hz):
- sentence: path and valid steps in cores (both frames in one core) and joins (every other step);
- native: the same cores (parts["cores"][k], exactly what render resamples) at their own length, in the sentence's
  normalisation (median shoulder midpoint and width of the composed sentence);
- real: the D20 reference clip, the metric's own view.
Then motion-only renders of candidate variants (no reader runs).

Writes one JSON (refuses to overwrite). Nothing is written to the store.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(os.path.expanduser("~/src/Sign-Translator"))
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from comp_a_lib import D20_KEY, D20_SHA, check_d20_payload, require_d20  # noqa: E402

FPS = 24.
O = "acquisition/2026-10-17-v1/youtube-asl-v1"
A = f"{O}/round20/phase-a"
EVAL_MIX = f"{O}/round10-mixed-v1/manifest.json"
EVAL_MIX_SHA = "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"
MODEL_SHA = "42389ca48d48ac9923843557d66cd3e98c0faf0d5df54a3d5752ddb41f4e6f21"
CACHE_KEY = f"{A}/cache-w14b-r10/index.json"
CACHE_SHA = "d316d544b3a76099e6b5960a8c521ec57aa232f583379b09043b8ec17fc9756a"
STORED_SHARD = f"{A}/a10-predicted-gains-r10-shard0.json"
STORED_SHARD_SHA = "659b4f0050e19c0e27e5f924dc56f172ffe9d726330fc1246ebbe886b56cbc49"
EXPORT_INDEX = f"{O}/round20/rater-read-1/w14b-n16-predicted/index.json"
EXPORT_SHA = "1fec2287838e34392b9c11ff821b1ccc76ac55f70c9b7e86fa75a4f97af34d06"
FORM = "core_crossfade@predicted"
SIDES = ("left", "right")
WRISTS = (4, 5)
REAL_D20_POOLED_RAW = .8778          # stored a10 shard: mean over 500 D20 real clips (recomputed below and checked)
SPAN_TOP_RAW_POOLED = 1.546          # plan, "Real-signer wrist span, rerun with clips counted" (2026-11-01 17:34 UTC)
SHORT_CORE = 8                        # planned core frames under which a word counts as short (1/3 s)


def keypoints_raw(state):
    from signtranslator.data.keypoints2d import from_state
    from evaluate_text_to_motion import at_rate
    return from_state(at_rate(state, FPS))


def frame_of(points, valid):
    both = valid[:, 0] & valid[:, 1]
    if not both.any():
        return None
    p = points.astype(np.float64)
    mid = np.median((p[both, 0] + p[both, 1]) / 2, axis=0)
    width = float(np.median(np.linalg.norm(p[both, 0] - p[both, 1], axis=-1)))
    return mid, max(width, 1e-6)


def wrists_in(points, valid, frame):
    """(T, 2, 2) wrist positions in shoulder units (y up), as keypoints2d.normalise with y_down=False."""
    if frame is None:                 # as keypoints2d.normalise: shoulders never seen -> all zeros (the metric then reads 0 on valid steps)
        return np.zeros((len(points), 2, 2)), valid[:, list(WRISTS)]
    mid, width = frame
    w = (points[:, list(WRISTS)].astype(np.float64) - mid) / width
    return w, valid[:, list(WRISTS)]


def steps(w, ok):
    """per side: (speed per step, valid mask) as the metric."""
    out = {}
    for j, side in enumerate(SIDES):
        good = ok[1:, j] & ok[:-1, j]
        out[side] = (np.linalg.norm(w[1:, j] - w[:-1, j], axis=-1) * FPS, good)
    return out


def region_sums(st, labels):
    """{side: {core: [path, steps], join: [path, steps]}}; path in shoulder widths (speed/FPS summed)."""
    a, b = labels[:-1], labels[1:]
    core = (a == b) & (a >= 0)
    out = {}
    for side, (sp, ok) in st.items():
        out[side] = dict(core=[float(sp[core & ok].sum() / FPS), int((core & ok).sum())],
                         join=[float(sp[~core & ok].sum() / FPS), int((~core & ok).sum())])
    return out


def whole(st):
    return {side: [float(sp[ok].sum() / FPS), int(ok.sum())] for side, (sp, ok) in st.items()}


def pooled_speed(w):
    """keypoint_statistics' wrist_speed from whole(): both wrists' steps together."""
    path = sum(v[0] for v in w.values())
    n = sum(v[1] for v in w.values())
    return path * FPS / n if n else None


def side_speeds(w):
    out = {s: (w[s][0] * FPS / w[s][1] if w[s][1] else None) for s in SIDES}
    out["pooled"] = pooled_speed(w)
    return out


def read_state(state, frame=None):
    points, valid = keypoints_raw(state)
    frame = frame or frame_of(points, valid)
    w, ok = wrists_in(points, valid, frame)
    return w, ok, frame


def plan_of(cores, gaps):
    return dict(cores=list(map(int, cores)), gaps=list(map(int, gaps)), lead=0, trail=0, fit="w5-variant",
                frames=int(sum(cores) + sum(gaps)), overlong=False, truncated_signs=0)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--clips", type=int, default=500)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--output-file", required=True)
    args = p.parse_args(argv)
    if Path(args.output_file).exists():
        raise SystemExit(f"{args.output_file} exists")
    from functools import partial
    from signtranslator.generation.composition_v2 import fit_duration_model, predicted_seconds, lowpass_state, frame_labels
    from signtranslator.generation import compositional_grammar as cg
    from signtranslator.generation.compositional import CORE_RULE, isolated_corpora, render, training_vocabulary
    from compositional_baseline import motion_rows
    from evaluate_text_to_motion import at_rate, load_state
    from round15_compose_eval import stage1_selection
    import round15_stage2 as r2
    import round15_stage2_fit as fit
    from round20_lib import cached_material, load_sentence_set
    from s2_lib import check_read_records, load_manifest_at
    from train_text_to_motion import make_store
    store = make_store("r2")
    require_d20(D20_KEY, D20_SHA)
    manifest = load_manifest_at(store, EVAL_MIX, EVAL_MIX_SHA)
    raw = store.get(D20_KEY)
    if hashlib.sha256(raw).hexdigest() != D20_SHA:
        raise SystemExit("D20 differs from its pin")
    payload = json.loads(raw)
    check_d20_payload(payload)
    val = load_sentence_set(payload, manifest, EVAL_MIX, EVAL_MIX_SHA)[:500]
    check_read_records(val)

    def pinned(key, sha):
        b = store.get(key)
        if hashlib.sha256(b).hexdigest() != sha:
            raise SystemExit(f"{key} differs from its pin")
        return json.loads(b)
    index = {r["entry"]: r for r in pinned(CACHE_KEY, CACHE_SHA)["entries"]}
    shard = pinned(STORED_SHARD, STORED_SHARD_SHA)
    stored_speed = {c["sign"]: (c["motion"].get(FORM) or {}).get("wrist_speed") for c in shard["clips"]}
    stored_real = {c["sign"]: c["motion"]["real"]["wrist_speed"] for c in shard["clips"]}
    stored_frames = {c["sign"]: ((c["plans"].get("core_crossfade") or {}).get("predicted") or {}).get("frames") for c in shard["clips"]}
    export = {r["sign"]: r for r in pinned(EXPORT_INDEX, EXPORT_SHA)["states"]}
    corpora = isolated_corpora(manifest)
    vocab = training_vocabulary(manifest, corpora)
    model, _ = fit.fit_model(fit.agc._store("r2"), EVAL_MIX, EVAL_MIX_SHA, corpora)
    if model["sha256"] != MODEL_SHA:
        raise SystemExit(f"stage-2 model {model['sha256']}")
    fractions = fit.sign_fractions(manifest, vocab)
    cores01 = partial(r2.sign_core, fractions=fractions, margin=.1, tighten=False)
    cores00 = partial(r2.sign_core, fractions=fractions, margin=0., tighten=False)
    rule01, rule00 = dict(CORE_RULE, margin=.1), dict(CORE_RULE, margin=0.)
    duration = fit_duration_model(manifest)
    if (duration["intercept"], duration["slope"], duration["records"]) != (-.083, .3691, 18289):
        raise SystemExit(f"duration model {duration}")
    ratio_g = cg.gap_ratio(model["timing"])
    texts = [r["text"] for r in val]
    details, words1 = stage1_selection(texts, vocab)
    cached_states = {}
    rows = []
    stop = min(len(val), args.start + args.clips)
    for i in range(args.start, stop):
        record = val[i]
        ref = at_rate(load_state(store, record["continuous"]["state_key"], record["continuous"]["state_sha256"]), FPS)
        ref_frames = len(ref.timestamps)
        rw, rok, _ = read_state(ref)
        real = {"raw": whole(steps(rw, rok))}
        rw3, rok3, _ = read_state(lowpass_state(ref, 3.))
        real["3hz"] = whole(steps(rw3, rok3))
        row = dict(clip=i, sign=record["sign"], ref_frames=ref_frames, real=real,
                   stored_real_speed=stored_real.get(record["sign"]))
        words = words1[i]
        if not words:
            row["empty"] = True
            rows.append(row)
            continue
        for w in words:
            if w not in cached_states:
                pick = index[w]["chosen"]["16"]
                cached_states[w] = load_state(store, pick["state_key"], pick["state_sha256"])
        plan_words = r2.plan_words(words, model, vocab, rows=details[i])
        job = dict(mode="core_crossfade", words=list(words), block="matched", weights=plan_words["weights"])
        material = cached_material(job, cached_states, cores=cores01, rule=rule01)
        pred = predicted_seconds(duration, record["text"])
        plan = cg.fitted_plan(job["weights"], ratio_g, pred)
        state = render(material["parts"], plan, sample_id=f"round15-eval-{FORM}:{i}")
        # checks against the stored read and the export
        rebuilt_speed = motion_rows([state], [ref], FPS)[0]["wrist_speed"]
        row["check"] = dict(stored_speed=stored_speed.get(record["sign"]), rebuilt_speed=rebuilt_speed,
                            stored_frames=stored_frames.get(record["sign"]), rebuilt_frames=plan["frames"])
        if record["sign"] in export:
            with tempfile.TemporaryDirectory() as t:
                sha = state.save(Path(t) / "s.npz")
            ex = export[record["sign"]]
            row["check"]["export_sha_equal"] = sha == ex["state_sha256"]
            row["check"]["export_lohi_equal"] = [(s["lo"], s["hi"]) for s in material["segments"]] == [(x["lo"], x["hi"]) for x in ex["words"]]
        labels = frame_labels(plan)
        sw, sok, frame = read_state(state)
        state3 = lowpass_state(state, 3.)
        sw3, sok3, _ = read_state(state3, frame)
        row["sentence"] = {"raw": region_sums(steps(sw, sok), labels), "3hz": region_sums(steps(sw3, sok3), labels)}
        # native cores, the sentence's normalisation; 3 Hz: the core low-passed at its own length
        native = {"raw": {s: [0., 0] for s in SIDES}, "3hz": {s: [0., 0] for s in SIDES}}
        per_word = []
        for k, core in enumerate(material["parts"]["cores"]):
            N = len(core.timestamps)
            wk = {}
            for rate, st in (("raw", core), ("3hz", lowpass_state(core, 3.) if N > 1 else core)):
                cw, cok, _ = read_state(st, frame)
                wh = whole(steps(cw, cok))
                for s in SIDES:
                    native[rate][s][0] += wh[s][0]
                    native[rate][s][1] += wh[s][1]
                wk[rate] = wh
            per_word.append(dict(word=words[k], native_frames=N, planned_frames=plan["cores"][k], weight=job["weights"][k],
                                 native=wk))
        row["native"] = native
        row["words"] = per_word
        row["plan"] = dict(frames=plan["frames"], cores=plan["cores"], gaps=plan["gaps"], scale=plan["scale"],
                           body_planned=plan["body_planned"], predicted_seconds=pred)
        # join endpoints: chord distance per side in the sentence (endpoints are kept by time_scale)
        chords = []
        start = 0
        for k in range(len(words) - 1):
            start += plan["cores"][k]
            a, b = start - 1, start + plan["gaps"][k]
            d = [float(np.linalg.norm(sw[b, j] - sw[a, j])) if sok[a, j] and sok[b, j] else None for j in range(2)]
            chords.append(d)
            start += plan["gaps"][k]
        row["chords"] = chords

        # ---- motion-only variants (no reader) ----
        N = [len(c.timestamps) for c in material["parts"]["cores"]]
        n = plan["cores"]
        g = plan["gaps"]
        variants = {}

        def measure(name, st, pl):
            w_, ok_, _ = read_state(st)
            out = {"raw": whole(steps(w_, ok_))}
            w3, ok3, _ = read_state(lowpass_state(st, 3.))
            out["3hz"] = whole(steps(w3, ok3))
            variants[name] = dict(frames=pl["frames"], **out)

        measure("official", state, plan)
        for cap in (1.0, 1.25, 1.5, 2.0):
            cores_v = [max(nk, int(np.ceil((Nk - 1) / cap)) + 1) for nk, Nk in zip(n, N)]
            pl = plan_of(cores_v, g)
            measure(f"cap_{cap}", render(material["parts"], pl, sample_id="w5"), pl)
        pl = plan_of(N, g)
        measure("all_native_cores", render(material["parts"], pl, sample_id="w5"), pl)
        for vname, vlim in (("vel_real", REAL_D20_POOLED_RAW), ("vel_spantop", SPAN_TOP_RAW_POOLED)):
            gv = []
            for gk, d in zip(g, chords):
                dd = max([x for x in d if x is not None], default=0.)
                gv.append(max(gk, int(np.ceil(dd * FPS / vlim)) - 1))
            pl = plan_of(n, gv)
            measure(vname, render(material["parts"], pl, sample_id="w5"), pl)
            cores_v = [max(nk, int(np.ceil((Nk - 1) / 1.5)) + 1) for nk, Nk in zip(n, N)]
            pl = plan_of(cores_v, gv)
            measure(f"cap_1.5+{vname}", render(material["parts"], pl, sample_id="w5"), pl)
        # short words: joins touching a short planned core get no gap weight; same total length (re-allocated) or removed
        short = [nk < SHORT_CORE for nk in n]
        wts = list(job["weights"])
        gaps_w = [ratio_g * (a + b) / 2 * (0. if (short[k] or short[k + 1]) else 1.) for k, (a, b) in enumerate(zip(wts[:-1], wts[1:]))]
        R = plan["frames"]
        out = cg.allocate(wts + gaps_w, R, [1] * len(wts) + [0] * (len(wts) - 1))
        pl = plan_of(out[:len(wts)], out[len(wts):])
        measure("short_nojoin_same_length", render(material["parts"], pl, sample_id="w5"), pl)
        gs = [0 if (short[k] or short[k + 1]) else gk for k, gk in enumerate(g)]
        pl = plan_of(n, gs)
        measure("short_nojoin_shorter", render(material["parts"], pl, sample_id="w5"), pl)
        gh = [gk // 2 for gk in g]
        pl = plan_of(n, gh)
        measure("all_gaps_halved_shorter", render(material["parts"], pl, sample_id="w5"), pl)
        out = cg.allocate(wts + [x / 2 for x in [ratio_g * (a + b) / 2 for a, b in zip(wts[:-1], wts[1:])]], R, [1] * len(wts) + [0] * (len(wts) - 1))
        pl = plan_of(out[:len(wts)], out[len(wts):])
        measure("all_gaps_halved_same_length", render(material["parts"], pl, sample_id="w5"), pl)
        m0 = cached_material(job, cached_states, cores=cores00, rule=rule00)
        measure("margin0_same_plan", render(m0["parts"], plan, sample_id="w5"), plan)
        row["variants"] = variants
        rows.append(row)
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{stop}", flush=True)
    data = json.dumps(dict(kind="w5-split-rows", start=args.start, stop=stop, rows=rows)).encode()
    with open(args.output_file, "xb") as f:
        f.write(data)
    print(args.output_file, hashlib.sha256(data).hexdigest(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
