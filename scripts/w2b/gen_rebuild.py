# W2(b): rebuild the official composition form (W14b, best of 16 by v3d, gains on, r10, sign-fitted cores margin 0.1,
# core_crossfade@predicted) for the D20 sentences that are NOT in the rater draw (rater-read-1 export, 260 sentences), exactly as
# scripts/w5/w5_split.py rebuilds it (checked there against every stored per-clip wrist speed and the export's state hashes; here
# against the stored a10 shard's per-clip wrist speed). Saves each composed state and its plan (cores, gaps) to data/gen/.
# Read-only on R2. Never reads C20, the reserve, How2Sign test or c00 (D20 is How2Sign train c01/c03/c05).
import argparse, hashlib, json, os, sys
from pathlib import Path
from functools import partial
import numpy as np

WT = os.path.expanduser("~/src/Sign-Translator/.claude/worktrees/agent-a5345fdb811ea148c")
sys.path[:0] = [WT, WT + "/scripts", WT + "/scripts/w5"]
import w5_split as W5
from comp_a_lib import D20_KEY, D20_SHA, check_d20_payload, require_d20

OUT = Path("/private/tmp/claude-501/s/211360666117/scratchpad/w2b/data/gen")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--clips", type=int, default=500)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    from signtranslator.generation.composition_v2 import fit_duration_model, predicted_seconds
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
    manifest = load_manifest_at(store, W5.EVAL_MIX, W5.EVAL_MIX_SHA)
    raw = store.get(D20_KEY)
    assert hashlib.sha256(raw).hexdigest() == D20_SHA
    payload = json.loads(raw)
    check_d20_payload(payload)
    val = load_sentence_set(payload, manifest, W5.EVAL_MIX, W5.EVAL_MIX_SHA)[:500]
    check_read_records(val)

    def pinned(key, sha):
        b = store.get(key)
        assert hashlib.sha256(b).hexdigest() == sha, key
        return json.loads(b)
    index = {r["entry"]: r for r in pinned(W5.CACHE_KEY, W5.CACHE_SHA)["entries"]}
    shard = pinned(W5.STORED_SHARD, W5.STORED_SHARD_SHA)
    stored_speed = {c["sign"]: (c["motion"].get(W5.FORM) or {}).get("wrist_speed") for c in shard["clips"]}
    rater = {r["sign"] for r in pinned(W5.EXPORT_INDEX, W5.EXPORT_SHA)["states"]}
    assert len(rater) == 260
    corpora = isolated_corpora(manifest)
    vocab = training_vocabulary(manifest, corpora)
    model, _ = fit.fit_model(fit.agc._store("r2"), W5.EVAL_MIX, W5.EVAL_MIX_SHA, corpora)
    assert model["sha256"] == W5.MODEL_SHA
    fractions = fit.sign_fractions(manifest, vocab)
    cores01 = partial(r2.sign_core, fractions=fractions, margin=.1, tighten=False)
    rule01 = dict(CORE_RULE, margin=.1)
    duration = fit_duration_model(manifest)
    assert (duration["intercept"], duration["slope"], duration["records"]) == (-.083, .3691, 18289)
    ratio_g = cg.gap_ratio(model["timing"])
    texts = [r["text"] for r in val]
    details, words1 = stage1_selection(texts, vocab)
    cached_states = {}
    stop = min(len(val), args.start + args.clips)
    log = open(OUT / f"index_{args.start}.jsonl", "a")
    for i in range(args.start, stop):
        record = val[i]
        assert record.get("signer_component") in ("c01", "c03", "c05"), record.get("signer_component")
        if record["sign"] in rater:
            continue
        words = words1[i]
        if not words:
            log.write(json.dumps(dict(clip=i, sign=record["sign"], empty=True)) + "\n"); continue
        for w in words:
            if w not in cached_states:
                pick = index[w]["chosen"]["16"]
                cached_states[w] = load_state(store, pick["state_key"], pick["state_sha256"])
        plan_words = r2.plan_words(words, model, vocab, rows=details[i])
        job = dict(mode="core_crossfade", words=list(words), block="matched", weights=plan_words["weights"])
        material = cached_material(job, cached_states, cores=cores01, rule=rule01)
        pred = predicted_seconds(duration, record["text"])
        plan = cg.fitted_plan(job["weights"], ratio_g, pred)
        state = render(material["parts"], plan, sample_id=f"round15-eval-{W5.FORM}:{i}")
        ref = at_rate(load_state(store, record["continuous"]["state_key"], record["continuous"]["state_sha256"]), W5.FPS)
        rebuilt = motion_rows([state], [ref], W5.FPS)[0]["wrist_speed"]
        sha = state.save(OUT / f"{i:03d}.npz")
        log.write(json.dumps(dict(clip=i, sign=record["sign"], text=record["text"], words=list(words), state_sha256=sha,
                                  plan=dict(cores=list(map(int, plan["cores"])), gaps=list(map(int, plan["gaps"])),
                                            lead=int(plan["lead"]), trail=int(plan["trail"]), frames=int(plan["frames"])),
                                  stored_wrist_speed=stored_speed.get(record["sign"]), rebuilt_wrist_speed=rebuilt,
                                  native_core_frames=[len(c.timestamps) for c in material["parts"]["cores"]])) + "\n")
        log.flush()
        print(i, flush=True)


if __name__ == "__main__":
    main()
