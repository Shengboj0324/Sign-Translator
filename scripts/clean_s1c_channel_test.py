"""Clean retrain stage 1c, the unobserved-frame test's addendum 1 (reports/clean_retrain_s1c_test_bars.md, 8ce6ca0):
hypothesis 2, channels a word clip never observes. Report only, Mac CPU.

For T-c′ and d2 (as in ``clean_s1c_fill_test.py``), on W60 and R300: F0 reconstruction; F4 F0 with every channel the real
clip observes in no frame reset to its neutral value after decoding; F5 F4 then F1's interpolation; F6 F0 with only root
translation reset. Also the RMS of the decoded columns of never-observed channels against neutral, on reconstructions
and on free runs (W60 words, the exposure seeds)."""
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


def channel_columns(cfg) -> dict:
    from signtranslator.generation.text_to_motion import diffusion_layout
    offset, out = 0, {}
    for name, _, _, width in diffusion_layout(cfg):
        out[name] = list(range(offset, offset + width))
        offset += width
    return out


def reset_channels(unit: np.ndarray, neutral: np.ndarray, columns: dict, names) -> np.ndarray:
    """``unit`` with every column of the named channels set to the neutral value."""
    out = np.array(unit, dtype=np.float64, copy=True)
    for n in names:
        out[:, columns[n]] = neutral[columns[n]]
    return out


def never_observed(motion, names) -> list[str]:
    """Channels of the batch (one clip) with no valid cell in any frame."""
    out = []
    for n in names:
        c = motion.channels.get(n)
        if c is None or not bool((c.valid & motion.frame_valid[..., None]).any()):
            out.append(n)
    return out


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
    from signtranslator.generation.motion_rvq import MotionRVQ, RVQPrior, RVQPriorConfig, generate_rvq_motion
    from signtranslator.generation.text_to_motion import assemble_state, diffusion_targets, diffusion_valid, native_values, unit_to_raw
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
    models = {}
    for name, key in F.CKPTS.items():
        ck = torch.load(io.BytesIO(store.get(key)), map_location="cpu", weights_only=False)
        prior = RVQPrior(RVQPriorConfig.from_dict(ck["config"])); prior.load_state_dict(ck.get("ema") or ck["model"])
        tok = MotionRVQ(prior.config.tokenizer); tok.load_state_dict(ck["tokenizer_state"]); tok.eval()
        cfg = prior.config.tokenizer.motion
        models[name] = dict(prior=prior.eval(), tok=tok, cfg=cfg, post=make_post(F.GAINS[name]), cols=channel_columns(cfg))

    def to_state(m, unit, frames, text):
        raw = unit_to_raw(m["cfg"], torch.as_tensor(unit)[None].double())
        native = native_values(m["cfg"], {k: v[0] for k, v in raw.items()})
        return m["post"](assemble_state(m["cfg"], text, native, frames, 24., "s1c:0", "s1c-clock", method="motion_tokens_v2"))

    def read(states, labs):
        logits = logits_of(recogniser, states, "cpu")
        y = torch.tensor([index[l] for l in labs])
        return (logits.topk(5, dim=1).indices == y[:, None]).any(1).numpy()

    def neutral_of(m, real):
        blank = collate_multichannel([real])
        for ch in blank.channels.values():
            ch.valid[:] = False
        return diffusion_targets(m["cfg"], blank)[0].numpy()[0]

    out = dict(kind="clean-s1c-channel-test", bars="reports/clean_retrain_s1c_test_bars.md addendum 1 (8ce6ca0)", sets={})
    for set_name, items in sets.items():
        res, rms, missing_names = {}, {}, {}
        for name, m in models.items():
            forms = {f: [] for f in ("F0", "F4", "F5", "F6")}
            labs, dev = [], {}
            for k, lab in items:
                text, real = data[k]
                motion = collate_multichannel([real])
                frames = int(motion.frame_valid.shape[1])
                unit = diffusion_targets(m["cfg"], motion)[0]
                valid = diffusion_valid(m["cfg"], motion)[0].numpy()
                neutral = neutral_of(m, real)
                never = never_observed(motion, list(m["cols"]))
                missing_names[tuple(never)] = missing_names.get(tuple(never), 0) + 1
                with torch.no_grad():
                    _, codes, _ = m["tok"].quantize(m["tok"].encode(unit[None]))
                    dec = m["tok"].decode_codes(codes, frames)[0].numpy()
                f4 = reset_channels(dec, neutral, m["cols"], never)
                forms["F0"].append(to_state(m, dec, frames, text))
                forms["F4"].append(to_state(m, f4, frames, text))
                forms["F5"].append(to_state(m, F.interpolate(f4, valid | np.isin(np.arange(dec.shape[1]), [c for n in never for c in m["cols"][n]])[None, :].repeat(frames, 0)), frames, text))
                forms["F6"].append(to_state(m, reset_channels(dec, neutral, m["cols"], [n for n in never if n == "root_translation"]), frames, text))
                labs.append(lab)
                for n in never:
                    dev.setdefault(n, []).append(float(np.sqrt(np.mean((dec[:, m["cols"][n]] - neutral[m["cols"][n]]) ** 2))))
            res[name] = {f: round(float(read(v, labs).mean()), 4) for f, v in forms.items()}
            rms[name] = {n: round(float(np.mean(v)), 4) for n, v in dev.items()}
            print(set_name, name, res[name], rms[name], round(time.time() - started), flush=True)
        out["sets"][set_name] = dict(top5=res, rms_never_observed_vs_neutral=rms,
                                     never_observed_patterns={",".join(k): v for k, v in missing_names.items()})
    # free runs: how far generated never-observed channels sit from neutral (leg-1 prior: T-c'; W14b: d2)
    ck = torch.load(io.BytesIO(store.get(F.W14B)), map_location="cpu", weights_only=False)
    pw = RVQPrior(RVQPriorConfig.from_dict(ck["config"])); pw.load_state_dict(ck.get("ema") or ck["model"]); pw.eval()
    tw = MotionRVQ(pw.config.tokenizer); tw.load_state_dict(ck["tokenizer_state"]); tw.eval()
    free = {}
    for rn, tname, prior, tok in (("leg1 T-c'", "T-c'", models["T-c'"]["prior"], models["T-c'"]["tok"]), ("W14b d2", "d2", pw, tw)):
        m = models[tname]
        dev = {}
        for n, (k, lab) in enumerate(sets["W60"]):
            text, real = data[k]
            frames = int(collate_multichannel([real]).frame_valid.shape[1])
            st = generate_rvq_motion(prior, tok, [text], fps=24., durations=[frames / 24.], guidance=1.5, seed=9500 + 10 * n)[0]
            u = diffusion_targets(m["cfg"], collate_multichannel([st]))[0].numpy()
            neutral = neutral_of(m, real)
            for c in ("root_translation", "head_translation", "left_gaze", "right_gaze"):
                if c in m["cols"]:
                    dev.setdefault(c, []).append(float(np.sqrt(np.mean((u[:, m["cols"][c]] - neutral[m["cols"][c]]) ** 2))))
        free[rn] = {c: round(float(np.mean(v)), 4) for c, v in dev.items()}
        print("free run", rn, free[rn], flush=True)
    out["free_run_rms_vs_neutral"] = free
    w, r = out["sets"]["W60"]["top5"], out["sets"]["R300"]["top5"]
    r_gap = lambda f: (r["T-c'"][f] - r["T-c'"]["F0"]) / max(r["d2"]["F0"] - r["T-c'"]["F0"], 1e-9)   # noqa: E731
    best = max(F.gap_closed(w["T-c'"]["F4"]), F.gap_closed(w["T-c'"]["F5"]))
    out["decision"] = dict(w60_gap_closed={f: round(F.gap_closed(w["T-c'"][f]), 3) for f in ("F4", "F5", "F6")},
                           r300_gap_closed={f: round(r_gap(f), 3) for f in ("F4", "F5", "F6")},
                           d2_stable=abs(w["d2"]["F4"] - w["d2"]["F0"]) <= .05,
                           hypothesis2_confirmed=bool(best >= .75 and abs(w["d2"]["F4"] - w["d2"]["F0"]) <= .05),
                           inference_fix_sufficient=bool(F.gap_closed(w["T-c'"]["F4"]) >= .75 and r_gap("F4") >= .60),
                           seconds=round(time.time() - started))
    Path(a.output).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out["decision"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
