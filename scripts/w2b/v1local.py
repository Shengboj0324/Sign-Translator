# W2(b) step 4: instrument v1 (back-translator-kp2d-uwb-ft-v1, step 9000, EMA; sha 2e3ded3f...) on CPU, locally: the reference's
# teacher-forced log-likelihood per token (score_back_translation.reference_log_likelihood, the Round-20 selection metric) of
#   generated: the official composition form (gen_rebuild.py, 234 non-rater D20 sentences), raw and finger-filtered, and its blank;
#   real single-camera: the stored monocular D20 front states conformed as path_read builds real_monocular, raw and finger-filtered,
#   and the blank at its length.
# Own reference and a deranged one (rotation by half of the list) per form. Anchors: the generated raw form against the stored a10
# shard's per-clip likelihood (GPU), and real monocular raw against the stored W3 read's per-clip NLL (GPU).
# Usage: v1local.py START COUNT. Writes data/v1/part_START.json.
import os, sys, json, time, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import filt
from filt import FPS
import numpy as np
import torch
from dataclasses import replace

D = "/private/tmp/claude-501/s/211360666117/scratchpad/w2b/data/"
O = "acquisition/2026-10-17-v1/youtube-asl-v1"
FILTER_FORMS = json.loads(os.environ["W2B_FORMS"]) if os.environ.get("W2B_FORMS") else {"w": (1.9, 1), "e": (5.0, 4)}
TAG = os.environ.get("W2B_TAG", "part")


def finger(state, hz, order):
    from signtranslator.generation.composition_v2 import finger_filter_state
    return finger_filter_state(state, hz, order=order)


def main():
    start, count = int(sys.argv[1]), int(sys.argv[2])
    torch.set_num_threads(1)
    from train_text_to_motion import make_store
    from evaluate_text_to_motion import at_rate, load_state, blanked
    from signtranslator.pose.multichannel import MultichannelMotion
    from signtranslator.data.layout_adapter import conform
    from signtranslator.generation.keypoints_to_text_t5 import KeypointsToT5Config, build
    import score_back_translation as sbt
    import path_read as P
    store = make_store("r2")
    slim = torch.load(D.replace("data/", "v1/v1_slim.pt"), map_location="cpu", weights_only=False)
    assert slim["source"]["sha256"] == "2e3ded3fa5524371bdf0986c515ebdfffadb8040cb6cf94a67881c4a4326f5d8"
    model = build(KeypointsToT5Config.from_dict(slim["config"]), pretrained=False)
    model.load_state_dict(slim["ema"])
    model.eval()
    del slim
    idx = []
    import glob
    for f in sorted(glob.glob(D + "gen/index_*.jsonl")):
        idx += [json.loads(l) for l in open(f)]
    idx = sorted([r for r in idx if not r.get("empty")], key=lambda r: r["clip"])
    N = len(idx)
    wrong_of = {k: (k + N // 2) % N for k in range(N)}
    sel = list(range(start, min(N, start + count)))
    texts = [r["text"] for r in idx]
    # stored anchors
    shard = json.loads(store.get(f"{O}/round20/phase-a/a10-predicted-gains-r10-shard0.json"))
    stored_gen = {c["sign"]: (c.get("likelihood") or {}).get("core_crossfade@predicted") for c in shard["clips"]}
    w3 = json.loads(store.get(f"{O}/round20/w3-read/v1/form-real_monocular.json"))
    stored_mono = dict(zip(w3["signs"], [row[0] for row in w3["nll"]]))
    del shard, w3
    template = P.load_template(store)
    rows_mono = P.monocular_rows(store, [idx[k]["sign"] for k in sel])
    forms = {}
    gen = {}
    mono = {}
    for k in sel:
        r = idx[k]
        g = MultichannelMotion.load(D + f"gen/{r['clip']:03d}.npz", expected_sha256=r["state_sha256"])
        gen[k] = g
        row = rows_mono.get(r["sign"])
        if row and row.get("state_key") == P.state_key_of(r["sign"]) and row.get("state_sha256"):
            raw = load_state(store, row["state_key"], row["state_sha256"])
            mono[k] = at_rate(conform(raw, template), FPS)
    if TAG == "part":
        forms["gen_raw"] = gen
    for name, (hz, n) in FILTER_FORMS.items():
        forms[f"gen_{name}"] = {k: finger(s, hz, n) for k, s in gen.items()}
    if TAG == "part":
        forms["gen_blank"] = dict(zip(gen, blanked(list(gen.values()))))
    if TAG == "part":
        forms["mono_raw"] = mono
    for name, (hz, n) in FILTER_FORMS.items():
        forms[f"mono_{name}"] = {k: finger(s, hz, n) for k, s in mono.items()}
    if TAG == "part":
        forms["mono_blank"] = dict(zip(mono, blanked(list(mono.values()))))
    t0 = time.time()
    out = dict(start=start, count=count, sentences=N, rows={})
    for name, states in forms.items():
        ks = sorted(states)
        own = sbt.reference_log_likelihood(model, "keypoints", [states[k] for k in ks], [texts[k] for k in ks], batch=16)
        wrong = sbt.reference_log_likelihood(model, "keypoints", [states[k] for k in ks], [texts[wrong_of[k]] for k in ks], batch=16)
        for k, a, b in zip(ks, own, wrong):
            out["rows"].setdefault(str(k), dict(clip=idx[k]["clip"], sign=idx[k]["sign"]))[name] = [a["per_token"], b["per_token"], a["tokens"]]
        print(name, len(ks), f"{time.time() - t0:.0f}s", flush=True)
    for k in sel:
        row = out["rows"][str(k)]
        sg = stored_gen.get(idx[k]["sign"])
        row["stored_gen_own"] = sg[0] if sg else None
        row["stored_mono_nll"] = stored_mono.get(idx[k]["sign"])
    data = json.dumps(out)
    os.makedirs(D + "v1", exist_ok=True)
    open(D + f"v1/{TAG}_{start}.json", "w").write(data)
    print("done", hashlib.sha256(data.encode()).hexdigest()[:12], flush=True)


if __name__ == "__main__":
    main()
