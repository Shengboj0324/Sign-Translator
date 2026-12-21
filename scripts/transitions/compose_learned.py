"""Stage A of the local composition read: rebuild the official form on D20 and render it twice, with the composition's
linear joins and with a learned transition model (report only; local CPU, R2 read-only, no reader runs here).

The official form: W14b, best of 16 by v3d, gains on, r10 vocabulary, sign-fitted cores at margin 0.1,
``core_crossfade@predicted`` (stage-2 model 42389ca4, duration model (-0.083, 0.3691, 18289)). The rebuild is
``scripts/w5/w5_split.py``'s, which reproduced every stored a10 per-clip wrist speed exactly; here every clip's
linear render is checked again against the stored a10 shard (wrist speed, exact float equality, and frames), and the
learned render uses the same parts and plan (``transition_model.render_learned``), so only the joins differ.

Writes, per clip with words, ``<out-dir>/<clip>-linear.npz`` and ``<clip>-learned.npz`` (MultichannelMotion.save, no
pickle) and ``<out-dir>/index-<start>.json`` (checks, plans, motion rows of both forms). Stage B
(``read_composed.py``) reads them with back-translator v1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "w5"), str(Path(__file__).resolve().parent)]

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
FORM = "core_crossfade@predicted"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--clips", type=int, default=500)
    p.add_argument("--model", required=True)
    p.add_argument("--model-sha256", required=True)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--forms", default="linear,learned", help="comma list of linear, learned, minimum_jerk (the "
                   "round-15 bridge knob, compositional.render bridge_mode='minimum-jerk'); linear is always checked")
    args = p.parse_args(argv)
    forms = set(args.forms.split(","))
    if not forms <= {"linear", "learned", "minimum_jerk"}:
        raise SystemExit(f"unknown forms {forms}")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    index_path = out / f"index-{args.start}.json"
    if index_path.exists():
        raise SystemExit(f"{index_path} exists")
    import torch
    torch.set_num_threads(1)
    from functools import partial
    from comp_a_lib import D20_KEY, D20_SHA, check_d20_payload, require_d20
    from compositional_baseline import motion_rows
    from evaluate_text_to_motion import at_rate, load_state
    from round15_compose_eval import stage1_selection
    import round15_stage2 as r2
    import round15_stage2_fit as fit
    from round20_lib import cached_material, load_sentence_set
    from s2_lib import check_read_records, load_manifest_at
    from signtranslator.generation import compositional_grammar as cg
    from signtranslator.generation.composition_v2 import fit_duration_model, predicted_seconds
    from signtranslator.generation.compositional import CORE_RULE, isolated_corpora, render, training_vocabulary
    from signtranslator.generation.transition_model import load_model, render_learned
    from tcommon import CachingStore
    from train_text_to_motion import make_store
    tmodel = load_model(args.model, args.model_sha256)
    store = CachingStore(make_store("r2"), Path(args.cache_dir))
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
    stored = {c["sign"]: c for c in shard["clips"]}
    del shard
    corpora = isolated_corpora(manifest)
    vocab = training_vocabulary(manifest, corpora)
    model, _ = fit.fit_model(fit.agc._store("r2"), EVAL_MIX, EVAL_MIX_SHA, corpora)
    if model["sha256"] != MODEL_SHA:
        raise SystemExit(f"stage-2 model {model['sha256']}")
    fractions = fit.sign_fractions(manifest, vocab)
    cores01 = partial(r2.sign_core, fractions=fractions, margin=.1, tighten=False)
    rule01 = dict(CORE_RULE, margin=.1)
    duration = fit_duration_model(manifest)
    if (duration["intercept"], duration["slope"], duration["records"]) != (-.083, .3691, 18289):
        raise SystemExit(f"duration model {duration}")
    del manifest
    ratio_g = cg.gap_ratio(model["timing"])
    texts = [r["text"] for r in val]
    details, words1 = stage1_selection(texts, vocab)
    cached_states, rows = {}, []
    for i in range(args.start, min(len(val), args.start + args.clips)):
        record = val[i]
        words = words1[i]
        row = dict(clip=i, sign=record["sign"])
        if not words:
            row["empty"] = True
            rows.append(row)
            continue
        ref = at_rate(load_state(store, record["continuous"]["state_key"], record["continuous"]["state_sha256"]), FPS)
        for w in words:
            if w not in cached_states:
                pick = index[w]["chosen"]["16"]
                cached_states[w] = load_state(store, pick["state_key"], pick["state_sha256"])
        plan_words = r2.plan_words(words, model, vocab, rows=details[i])
        job = dict(mode="core_crossfade", words=list(words), block="matched", weights=plan_words["weights"])
        material = cached_material(job, cached_states, cores=cores01, rule=rule01)
        pred = predicted_seconds(duration, record["text"])
        plan = cg.fitted_plan(job["weights"], ratio_g, pred)
        linear = render(material["parts"], plan, sample_id=f"round15-eval-{FORM}:{i}")
        composed = dict(linear=linear)
        if "learned" in forms:
            composed["learned"] = render_learned(material["parts"], plan, tmodel, sample_id=f"learned-{FORM}:{i}")
        if "minimum_jerk" in forms:
            composed["minimum_jerk"] = render(material["parts"], plan, sample_id=f"mj-{FORM}:{i}", bridge_mode="minimum-jerk")
        motions = dict(zip(composed, motion_rows(list(composed.values()), [ref] * len(composed), FPS)))
        m_lin = motions["linear"]
        st = stored.get(record["sign"]) or {}
        stored_speed = ((st.get("motion") or {}).get(FORM) or {}).get("wrist_speed")
        stored_frames = (((st.get("plans") or {}).get("core_crossfade") or {}).get("predicted") or {}).get("frames")
        row.update(check=dict(stored_speed=stored_speed, rebuilt_speed=m_lin["wrist_speed"], stored_frames=stored_frames,
                              rebuilt_frames=plan["frames"],
                              exact=bool(stored_speed == m_lin["wrist_speed"] and stored_frames == plan["frames"])),
                   plan=dict(frames=plan["frames"], cores=plan["cores"], gaps=plan["gaps"], lead=plan["lead"],
                             trail=plan["trail"]),
                   motion=motions, words=list(words))
        for name, state in composed.items():
            row[f"{name}_sha256"] = state.save(out / f"{i}-{name}.npz")
        rows.append(row)
        if not row["check"]["exact"]:
            print(f"clip {i}: rebuild differs from the stored read {row['check']}", flush=True)
        if i % 25 == 0:
            print(f"clip {i} rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB", flush=True)
    payload = dict(kind="transition-compose-learned", settings=vars(args), stored_shard=STORED_SHARD,
                   stored_shard_sha256=STORED_SHARD_SHA, rows=rows,
                   peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
    tmp = index_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, index_path)
    print("done", index_path, f"exact {sum(r.get('check', {}).get('exact', False) for r in rows)} of "
          f"{sum('check' in r for r in rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
