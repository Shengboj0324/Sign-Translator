"""Clean retrain stage 2b, PT-L5 item 2 (reports/clean_retrain_s2b_pretest_bars.md): the control on L11c's free runs.
For L11c step 10000 and 20000, the exposure read's free runs (the pinned 60 words, each word's first clean-mix ASLLVD /
RIT clip for its length, seeds 9500 + 10n, guidance 1.5, d2's gains) are read by recogniser v2 four ways:
``plain`` (rule off), ``roundtrip`` (addendum 4's re-encode round trip to units and back, no reset), ``roundtrip_reset``
(addendum 4's leg reset in unit space) and ``module`` (the leg-rule recogniser on the plain states). Report only, Mac
CPU; the bar is decided in the report against the stored reads and the wrapper's reads."""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

RUNS = {"L11c 10k": ("training-runs/tokens-rvq-d0b-prior-r11-l11c/checkpoints/step-00010000.pt", .80),
        "L11c 20k": ("training-runs/tokens-rvq-d0b-prior-r11-l11c/checkpoints/step-00020000.pt", .7833)}
D2_GAINS = {"body": 1.1664, "left_hand": 1.2782, "right_hand": 1.2674}
CORPORA = ("asllvd-text-v1", "rit-text-r6")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output", required=True)
    ap.add_argument("--cache-dir", required=True)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    from signtranslator.data.text_motion_dataset import R2Store, TextMotionDataset
    from signtranslator.data.multichannel import collate_multichannel
    from signtranslator.data_engineering.corpus_manifest import ContentCache, load_manifest
    from signtranslator.eval import v2_leg_rule as L
    from signtranslator.generation.motion_rvq import MotionRVQ, RVQPrior, RVQPriorConfig, generate_rvq_motion
    from signtranslator.generation.text_to_motion import assemble_state, diffusion_targets, native_values, unit_to_raw
    from clean_s1c_freerun_test import leg_columns
    from exposure_diagnostic import make_post
    from train_motion_tokens import layout_template
    from validate_sign_recognizer import load_model, logits_of
    import clean_s2_refits as R
    store = R2Store(os.environ)
    started = time.time()
    with tempfile.TemporaryDirectory() as t:
        p = Path(t) / "m.json"; p.write_bytes(store.get(R.CLEAN_MIX[0]) + b"\n")
        manifest = load_manifest(p, expected_sha256=R.CLEAN_MIX[1])
    cache = ContentCache(Path(a.cache_dir), 2 * 2 ** 30)
    template = layout_template(manifest, "how2sign-two-view-text-v1", cache, store.get)
    data = TextMotionDataset(manifest, partition="train", cache=cache, fetch=store.get, max_seconds=20., fps=24., template=template)
    recogniser, labels, _ = load_model(store, "sign-recognizer-v2", "cpu")
    ruled = L.LegRuleRecognizer(recogniser).eval()
    index = {g: i for i, g in enumerate(labels)}
    pinned = [w["label"] for w in json.loads((ROOT / "reports/clean_retrain_s2_c1c2_words.json").read_text())["words"]]
    first = {}
    for k, r in enumerate(data.records):
        if r.get("corpus") in CORPORA and r.get("text"):
            lab = r["text"].upper().replace(" ", "")
            if lab in pinned and lab not in first:
                first[lab] = k
    y = torch.tensor([index[l] for l in pinned])
    post = make_post(D2_GAINS)
    out = dict(kind="clean-s2b-ptl5-control", bars="reports/clean_retrain_s2b_pretest_bars.md PT-L5 item 2", runs={})

    def top5(model, states):
        logits = logits_of(model, states, "cpu")
        hits = (logits.topk(5, dim=1).indices == y[:, None]).any(1)
        return round(float(hits.float().mean()), 4), hits.int().tolist()
    for rn, (key, stored) in RUNS.items():
        ck = torch.load(io.BytesIO(store.get(key)), map_location="cpu", weights_only=False)
        prior = RVQPrior(RVQPriorConfig.from_dict(ck["config"])); prior.load_state_dict(ck.get("ema") or ck["model"]); prior.eval()
        tok = MotionRVQ(prior.config.tokenizer); tok.load_state_dict(ck["tokenizer_state"]); tok.eval()
        cfg = prior.config.tokenizer.motion
        forms = {f: [] for f in ("plain", "roundtrip", "roundtrip_reset")}
        for n, lab in enumerate(pinned):
            text, real = data[first[lab]]
            frames = int(collate_multichannel([real]).frame_valid.shape[1])
            st = generate_rvq_motion(prior, tok, [text], fps=24., durations=[frames / 24.], guidance=1.5, seed=9500 + 10 * n)[0]
            forms["plain"].append(post(st))
            u = diffusion_targets(cfg, collate_multichannel([st]))[0].numpy()
            blank = collate_multichannel([real])
            for c in blank.channels.values():
                c.valid[:] = False
            neutral = diffusion_targets(cfg, blank)[0].numpy()[0]
            for f, reset in (("roundtrip", False), ("roundtrip_reset", True)):
                v = u.copy()
                if reset:
                    cols = leg_columns(cfg, list(real.channels["body"].labels))
                    v[:, cols] = neutral[cols]
                raw = unit_to_raw(cfg, torch.as_tensor(v)[None].double())
                native = native_values(cfg, {k2: x[0] for k2, x in raw.items()})
                forms[f].append(post(assemble_state(cfg, text, native, len(st.timestamps), 24., "s2b:0", "s2b-clock",
                                                    method="motion_tokens_v2")))
        res = {}
        for f, states in forms.items():
            res[f], res[f"{f}_hits"] = top5(recogniser, states)
        res["module"], res["module_hits"] = top5(ruled, forms["plain"])
        res["stored_free_run"] = stored
        out["runs"][rn] = res
        print(rn, {k: v for k, v in res.items() if not k.endswith("_hits")}, round(time.time() - started), flush=True)
    Path(a.output).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
