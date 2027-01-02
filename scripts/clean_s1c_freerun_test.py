"""Clean retrain stage 1c, addendum 4 (reports/clean_retrain_s1c_test_bars.md, 43d8034), report only: exposure's C1/C2
free-run read with and without the leg rule (body elements LeftThigh, LeftShin, RightThigh, RightShin reset to neutral
after decoding), for the clean leg-1 checkpoints and L11c, 60 pinned words, seeds 9500 + 10n, recogniser v2 top-5."""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import clean_s1c_fill_test as F  # noqa: E402

LEGS = ("LeftThigh", "LeftShin", "RightThigh", "RightShin")
RUNS = {"clean leg1 10k": ("training-runs/tokens-rvq-clean-s2-p0-l11c/checkpoints/step-00010000.pt", "T-c'", .4333),
        "clean leg1 20k": ("training-runs/tokens-rvq-clean-s2-p0-l11c/checkpoints/step-00020000.pt", "T-c'", .4833),
        "L11c 10k": ("training-runs/tokens-rvq-d0b-prior-r11-l11c/checkpoints/step-00010000.pt", "d2", .80),
        "L11c 20k": ("training-runs/tokens-rvq-d0b-prior-r11-l11c/checkpoints/step-00020000.pt", "d2", .7833)}


def leg_columns(cfg, labels) -> list[int]:
    """Unit columns of the body channel's leg elements."""
    from signtranslator.generation.text_to_motion import diffusion_layout
    offset, out = 0, []
    for name, _, elements, width in diffusion_layout(cfg):
        per = width // elements
        if name == "body":
            for e, lab in enumerate(labels):
                if lab in LEGS:
                    out += list(range(offset + e * per, offset + (e + 1) * per))
        offset += width
    return out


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
    from signtranslator.generation.motion_rvq import MotionRVQ, RVQPrior, RVQPriorConfig, generate_rvq_motion
    from signtranslator.generation.text_to_motion import assemble_state, diffusion_targets, native_values, unit_to_raw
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
    index = {g: i for i, g in enumerate(labels)}
    pinned = [w["label"] for w in json.loads((ROOT / "reports/clean_retrain_s2_c1c2_words.json").read_text())["words"]]
    first = {}
    for k, r in enumerate(data.records):
        if r.get("corpus") in F.CORPORA and r.get("text"):
            lab = r["text"].upper().replace(" ", "")
            if lab in pinned and lab not in first:
                first[lab] = k
    y = torch.tensor([index[l] for l in pinned])
    out = dict(kind="clean-s1c-freerun-test", bars="reports/clean_retrain_s1c_test_bars.md addendum 4 (43d8034)", runs={})
    for rn, (key, tname, stored) in RUNS.items():
        ck = torch.load(io.BytesIO(store.get(key)), map_location="cpu", weights_only=False)
        prior = RVQPrior(RVQPriorConfig.from_dict(ck["config"])); prior.load_state_dict(ck.get("ema") or ck["model"]); prior.eval()
        tok = MotionRVQ(prior.config.tokenizer); tok.load_state_dict(ck["tokenizer_state"]); tok.eval()
        cfg = prior.config.tokenizer.motion
        post = make_post(F.GAINS[tname])
        plain, fixed = [], []
        for n, lab in enumerate(pinned):
            text, real = data[first[lab]]
            frames = int(collate_multichannel([real]).frame_valid.shape[1])
            st = generate_rvq_motion(prior, tok, [text], fps=24., durations=[frames / 24.], guidance=1.5, seed=9500 + 10 * n)[0]
            plain.append(post(st))
            u = diffusion_targets(cfg, collate_multichannel([st]))[0].numpy()
            blank = collate_multichannel([real])
            for c in blank.channels.values():
                c.valid[:] = False
            neutral = diffusion_targets(cfg, blank)[0].numpy()[0]
            cols = leg_columns(cfg, list(real.channels["body"].labels))
            u[:, cols] = neutral[cols]
            raw = unit_to_raw(cfg, torch.as_tensor(u)[None].double())
            native = native_values(cfg, {k2: v[0] for k2, v in raw.items()})
            fixed.append(post(assemble_state(cfg, text, native, len(st.timestamps), 24., "s1c:0", "s1c-clock", method="motion_tokens_v2")))
        res = {}
        for f, v in (("free_run", plain), ("free_run_leg_rule", fixed)):
            logits = logits_of(recogniser, v, "cpu")
            res[f] = round(float((logits.topk(5, dim=1).indices == y[:, None]).any(1).float().mean()), 4)
        res["stored_free_run"] = stored
        out["runs"][rn] = res
        print(rn, res, round(time.time() - started), flush=True)
    Path(a.output).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
