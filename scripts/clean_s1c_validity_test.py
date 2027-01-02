"""Clean retrain stage 1c, the unobserved-frame test's addendum 2 (reports/clean_retrain_s1c_test_bars.md, 63e5e56):
validity attribution. From F0's decoded state, the real clip's validity is applied (``exposure_diagnostic.masked_like``'s
rule) to named channel groups only, and recogniser v2 reads each form. Report only, Mac CPU."""
from __future__ import annotations

import argparse
from dataclasses import replace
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

GROUPS = {"V_hands": ("left_hand", "right_hand"), "V_body": ("body", "head_rotation", "face", "blink")}


def masked_groups(state, real, names=None, never_only=False):
    """``masked_like`` restricted: channels in ``names`` (all if None) take the real clip's validity (zero payload where
    invalid); with ``never_only`` only channels absent from the real clip (or never valid there) are marked invalid."""
    def mask(c, valid):
        v = valid[..., None] if c.values.ndim == valid.ndim + 1 else valid
        return replace(c, valid=valid, values=np.where(v, c.values, 0.), observed=c.observed & valid,
                       confidence=np.where(valid, c.confidence, 0.))
    out = {}
    for n, c in state.channels.items():
        has = n in real.channels and real.channels[n].valid.shape == c.valid.shape
        never = not has or not bool(real.channels[n].valid.any())
        if never_only:
            out[n] = mask(c, np.zeros_like(c.valid)) if never else c
        elif names is None or n in names:
            out[n] = mask(c, real.channels[n].valid.copy() if has else np.zeros_like(c.valid))
        else:
            out[n] = c
    return replace(state, channels=out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output", required=True)
    ap.add_argument("--cache-dir", required=True)
    a = ap.parse_args(argv)
    import hashlib
    import torch
    torch.set_num_threads(1)
    from signtranslator.data.text_motion_dataset import R2Store, TextMotionDataset
    from signtranslator.data.multichannel import collate_multichannel
    from signtranslator.data_engineering.corpus_manifest import ContentCache, load_manifest
    from signtranslator.generation.compositional import make_decode
    from signtranslator.generation.motion_rvq import MotionRVQ, RVQPrior, RVQPriorConfig
    from signtranslator.generation.text_to_motion import diffusion_targets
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
    first, pool = {}, []
    for k, r in enumerate(data.records):
        if r.get("corpus") in F.CORPORA and r.get("text"):
            lab = r["text"].upper().replace(" ", "")
            if lab in pinned and lab not in first:
                first[lab] = k
            if lab in index:
                pool.append((hashlib.sha256(f"s1c-test|{r['sign']}".encode()).hexdigest(), k, lab))
    sets = {"W60": [(first[l], l) for l in pinned], "R300": [(k, lab) for _, k, lab in sorted(pool)[:300]]}
    out = dict(kind="clean-s1c-validity-test", bars="reports/clean_retrain_s1c_test_bars.md addendum 2 (63e5e56)", sets={})
    for set_name, items in sets.items():
        res = {}
        for name, key in F.CKPTS.items():
            ck = torch.load(io.BytesIO(store.get(key)), map_location="cpu", weights_only=False)
            prior = RVQPrior(RVQPriorConfig.from_dict(ck["config"]))
            tok = MotionRVQ(prior.config.tokenizer); tok.load_state_dict(ck["tokenizer_state"]); tok.eval()
            cfg = prior.config.tokenizer.motion
            decode = make_decode(tok, cfg, make_post(F.GAINS[name]))
            forms = {f: [] for f in ("F0", "V_all", "V_hands", "V_never", "V_body")}
            labs = []
            for k, lab in items:
                text, real = data[k]
                motion = collate_multichannel([real])
                frames = int(motion.frame_valid.shape[1])
                with torch.no_grad():
                    _, codes, _ = tok.quantize(tok.encode(diffusion_targets(cfg, motion)))
                    st = decode(codes, frames, text)
                forms["F0"].append(st)
                forms["V_all"].append(masked_groups(st, real))
                forms["V_never"].append(masked_groups(st, real, never_only=True))
                for g, names in GROUPS.items():
                    forms[g].append(masked_groups(st, real, names))
                labs.append(lab)
            y = torch.tensor([index[l] for l in labs])
            res[name] = {}
            for f, v in forms.items():
                logits = logits_of(recogniser, v, "cpu")
                res[name][f] = round(float((logits.topk(5, dim=1).indices == y[:, None]).any(1).float().mean()), 4)
            print(set_name, name, res[name], round(time.time() - started), flush=True)
        t = res["T-c'"]
        gap = t["V_all"] - t["F0"]
        res["T-c' gap closed by each group"] = {g: (round((t[g] - t["F0"]) / gap, 3) if gap else None)
                                                for g in ("V_hands", "V_never", "V_body")}
        out["sets"][set_name] = res
    w = out["sets"]["W60"]
    out["control_V_all_reproduces"] = all(abs(w[n]["V_all"] - .9333) <= .0171 for n in F.CKPTS)
    out["carries_the_gap"] = [g for g, v in w["T-c' gap closed by each group"].items() if v is not None and v >= .75]
    Path(a.output).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: out[k] for k in ("control_V_all_reproduces", "carries_the_gap")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
