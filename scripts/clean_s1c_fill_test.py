"""Clean retrain stage 1c, the unobserved-frame test (reports/clean_retrain_s1c_test_bars.md, 336eb13). Report only, Mac
CPU; nothing is written to the store except the result under ``--output-key``'s local file.

For T-c′ (as embedded in the stage-2 leg-1 checkpoint) and d2 (as embedded in L11c step 20000), each clip of W60 and R300
is read by recogniser v2 (top-5 of its label) in four forms, all decoded "every frame valid" as generation decodes:
F0 reconstruction; F1 F0 with the real clip's unobserved cells interpolated over time (oracle mask); F2 the real clip's
unobserved cells interpolated before encoding; F3 F0 with decoded frames whose hand lies within eps of the neutral hand
interpolated (no oracle). Also: distances on unobserved frames, how often hands are unobserved, and F3's detection rate
on free runs of the leg-1 prior and W14b."""
from __future__ import annotations

import argparse
import hashlib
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

CKPTS = {"T-c'": "training-runs/tokens-rvq-clean-s2-p0-l11c/checkpoints/step-00020000.pt",
         "d2": "training-runs/tokens-rvq-d0b-prior-r11-l11c/checkpoints/step-00020000.pt"}
W14B = "training-runs/tokens-rvq-d0b-prior-r14b-w14b/checkpoints/step-00030000.pt"
GAINS = {"T-c'": {"body": 1.1431, "left_hand": 1.1536, "right_hand": 1.127},
         "d2": {"body": 1.1664, "left_hand": 1.2782, "right_hand": 1.2674}}
STORED_F0 = {"T-c'": .6333, "d2": .9167}
HANDS = ("left_hand", "right_hand")
CORPORA = ("asllvd-text-v1", "rit-text-r6")


def interpolate(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """(T, W) ``x`` with cells where ``ok`` is False replaced column by column by linear interpolation over time between
    the nearest True cells (held at the ends); a column with no True cell is left as it is."""
    out = np.array(x, dtype=np.float64, copy=True)
    t = np.arange(len(x))
    for c in range(x.shape[1]):
        m = ok[:, c]
        if m.any() and not m.all():
            out[~m, c] = np.interp(t[~m], t[m], out[m, c])
    return out


def neutral_distance(unit: np.ndarray, neutral: np.ndarray, cols) -> np.ndarray:
    return np.linalg.norm(unit[:, cols] - neutral[cols], axis=-1)


def detector_mask(unit: np.ndarray, neutral: np.ndarray, parts: dict, eps: dict) -> np.ndarray:
    """(T, W) True = keep: a hand's columns are dropped on frames where that hand lies within eps of neutral."""
    ok = np.ones(unit.shape, bool)
    for h in HANDS:
        cols = parts[h]
        near = neutral_distance(unit, neutral, cols) < eps[h]
        ok[np.ix_(near, cols)] = False
    return ok


def gap_closed(value: float, base: float = STORED_F0["T-c'"], top: float = STORED_F0["d2"]) -> float:
    return (value - base) / (top - base)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output", required=True)
    ap.add_argument("--r300", type=int, default=300)
    ap.add_argument("--cache-dir", required=True)
    a = ap.parse_args(argv)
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
        if r.get("corpus") in CORPORA and r.get("text"):
            lab = r["text"].upper().replace(" ", "")
            if lab in pinned and lab not in first:
                first[lab] = k
            if lab in index:
                pool.append((hashlib.sha256(f"s1c-test|{r['sign']}".encode()).hexdigest(), k, lab))
    w60 = [(first[l], l) for l in pinned]
    r300 = [(k, lab) for _, k, lab in sorted(pool)[:a.r300]]
    models = {}
    for name, key in CKPTS.items():
        ck = torch.load(io.BytesIO(store.get(key)), map_location="cpu", weights_only=False)
        prior = RVQPrior(RVQPriorConfig.from_dict(ck["config"])); prior.load_state_dict(ck.get("ema") or ck["model"])
        tok = MotionRVQ(prior.config.tokenizer); tok.load_state_dict(ck["tokenizer_state"]); tok.eval()
        models[name] = dict(prior=prior.eval(), tok=tok, cfg=prior.config.tokenizer.motion, post=make_post(GAINS[name]),
                            parts=dict(tok.config.part_slices()), tokenizer_sha=ck.get("tokenizer_sha256"))

    def to_state(m, unit, frames, text):
        raw = unit_to_raw(m["cfg"], torch.as_tensor(unit)[None].double())
        native = native_values(m["cfg"], {k: v[0] for k, v in raw.items()})
        return m["post"](assemble_state(m["cfg"], text, native, frames, 24., "s1c:0", "s1c-clock", method="motion_tokens_v2"))

    def read(states, labs):
        logits = logits_of(recogniser, states, "cpu")
        y = torch.tensor([index[l] for l in labs])
        return (logits.topk(5, dim=1).indices == y[:, None]).any(1).numpy()

    # eps: 1st percentile of observed real hand frames' distance to neutral (R300), per hand, in each tokenizer's unit space
    eps, neutral_of = {}, {}
    for name, m in models.items():
        d = {h: [] for h in HANDS}
        for k, _ in r300:
            text, real = data[k]
            motion = collate_multichannel([real])
            unit = diffusion_targets(m["cfg"], motion)[0].numpy()
            valid = diffusion_valid(m["cfg"], motion)[0].numpy()
            blank = collate_multichannel([real])
            for ch in blank.channels.values():
                ch.valid[:] = False
            neutral = diffusion_targets(m["cfg"], blank)[0].numpy()[0]
            neutral_of[(name, k)] = neutral
            for h in HANDS:
                cols = m["parts"][h]
                obs = valid[:, cols].all(1)
                d[h] += list(neutral_distance(unit[obs], neutral, cols))
        eps[name] = {h: float(np.percentile(d[h], 1)) for h in HANDS}
    out = dict(kind="clean-s1c-fill-test", bars="reports/clean_retrain_s1c_test_bars.md (336eb13)", eps=eps,
               tokenizers={n: m["tokenizer_sha"] for n, m in models.items()}, sets={})
    for set_name, items in (("W60", w60), ("R300", r300)):
        res, stats = {}, {}
        for name, m in models.items():
            forms = {f: [] for f in ("F0", "F1", "F2", "F3")}
            unobs = {h: dict(frames=0, total=0, rms_neutral=[], rms_interp=[], spans=[]) for h in HANDS}
            labs = []
            for k, lab in items:
                text, real = data[k]
                motion = collate_multichannel([real])
                frames = int(motion.frame_valid.shape[1])
                unit = diffusion_targets(m["cfg"], motion)[0]
                valid = diffusion_valid(m["cfg"], motion)[0].numpy()
                neutral = neutral_of.get((name, k))
                if neutral is None:
                    blank = collate_multichannel([real])
                    for ch in blank.channels.values():
                        ch.valid[:] = False
                    neutral = diffusion_targets(m["cfg"], blank)[0].numpy()[0]
                with torch.no_grad():
                    _, codes, _ = m["tok"].quantize(m["tok"].encode(unit[None]))
                    dec = m["tok"].decode_codes(codes, frames)[0].numpy()
                    filled_in = torch.as_tensor(interpolate(unit.numpy(), valid), dtype=torch.float32)
                    _, codes2, _ = m["tok"].quantize(m["tok"].encode(filled_in[None]))
                    dec2 = m["tok"].decode_codes(codes2, frames)[0].numpy()
                interp_real = interpolate(unit.numpy(), valid)
                forms["F0"].append(to_state(m, dec, frames, text))
                forms["F1"].append(to_state(m, interpolate(dec, valid), frames, text))
                forms["F2"].append(to_state(m, dec2, frames, text))
                forms["F3"].append(to_state(m, interpolate(dec, detector_mask(dec, neutral, m["parts"], eps[name])), frames, text))
                labs.append(lab)
                for h in HANDS:
                    cols = m["parts"][h]
                    miss = ~valid[:, cols].all(1)
                    u = unobs[h]
                    u["frames"] += int(miss.sum()); u["total"] += frames
                    if miss.any():
                        u["rms_neutral"].append(float(np.sqrt(np.mean((dec[miss][:, cols] - neutral[cols]) ** 2))))
                        u["rms_interp"].append(float(np.sqrt(np.mean((dec[miss][:, cols] - interp_real[miss][:, cols]) ** 2))))
                        run = 0
                        for x in list(miss) + [False]:
                            if x:
                                run += 1
                            elif run:
                                u["spans"].append(run); run = 0
            res[name] = {f: round(float(read(v, labs).mean()), 4) for f, v in forms.items()}
            stats[name] = {h: dict(unobserved_share=round(u["frames"] / max(u["total"], 1), 4),
                                   clips_with_unobserved=len(u["rms_neutral"]),
                                   rms_to_neutral=round(float(np.mean(u["rms_neutral"])), 4) if u["rms_neutral"] else None,
                                   rms_to_interpolation=round(float(np.mean(u["rms_interp"])), 4) if u["rms_interp"] else None,
                                   span_median=float(np.median(u["spans"])) if u["spans"] else None,
                                   span_p90=float(np.percentile(u["spans"], 90)) if u["spans"] else None) for h, u in unobs.items()}
            print(set_name, name, res[name], round(time.time() - started), flush=True)
        out["sets"][set_name] = dict(top5=res, unobserved=stats)
    # F3's detection rate on free runs (W60 words, exposure seeds): the leg-1 prior (T-c') and W14b (d2)
    runs = {"leg1 T-c'": ("T-c'", models["T-c'"]["prior"], models["T-c'"]["tok"]),}
    ck = torch.load(io.BytesIO(store.get(W14B)), map_location="cpu", weights_only=False)
    pw = RVQPrior(RVQPriorConfig.from_dict(ck["config"])); pw.load_state_dict(ck.get("ema") or ck["model"]); pw.eval()
    tw = MotionRVQ(pw.config.tokenizer); tw.load_state_dict(ck["tokenizer_state"]); tw.eval()
    runs["W14b d2"] = ("d2", pw, tw)
    det = {}
    for rn, (tname, prior, tok) in runs.items():
        m = models[tname]
        rates = {h: [] for h in HANDS}
        for n, (k, lab) in enumerate(w60):
            text, real = data[k]
            frames = int(collate_multichannel([real]).frame_valid.shape[1])
            st = generate_rvq_motion(prior, tok, [text], fps=24., durations=[frames / 24.], guidance=1.5, seed=9500 + 10 * n)[0]
            u = diffusion_targets(m["cfg"], collate_multichannel([st]))[0].numpy()
            neutral = neutral_of.get((tname, k))
            if neutral is None:
                blank = collate_multichannel([real])
                for ch in blank.channels.values():
                    ch.valid[:] = False
                neutral = diffusion_targets(m["cfg"], blank)[0].numpy()[0]
            for h in HANDS:
                rates[h].append(float((neutral_distance(u, neutral, m["parts"][h]) < eps[tname][h]).mean()))
        det[rn] = {h: round(float(np.mean(v)), 4) for h, v in rates.items()}
        print("free-run detection", rn, det[rn], flush=True)
    out["free_run_detection_rate"] = det
    w = out["sets"]["W60"]["top5"]; r = out["sets"]["R300"]["top5"]
    ctrl = all(abs(w[n]["F0"] - STORED_F0[n]) <= .0171 for n in STORED_F0)
    best = max(gap_closed(w["T-c'"]["F1"]), gap_closed(w["T-c'"]["F2"]))
    d2_ok = all(abs(w["d2"][f] - w["d2"]["F0"]) <= .05 for f in ("F1", "F2"))
    r_gap = lambda f: (r["T-c'"][f] - r["T-c'"]["F0"]) / max(r["d2"]["F0"] - r["T-c'"]["F0"], 1e-9)   # noqa: E731
    out["decision"] = dict(control_reproduces=ctrl, w60_gap_closed=dict(F1=round(gap_closed(w["T-c'"]["F1"]), 3),
                           F2=round(gap_closed(w["T-c'"]["F2"]), 3), F3=round(gap_closed(w["T-c'"]["F3"]), 3)),
                           r300_gap_closed={f: round(r_gap(f), 3) for f in ("F1", "F2", "F3")}, d2_stable=d2_ok,
                           cause_confirmed=bool(ctrl and best >= .75 and d2_ok),
                           inference_fix_sufficient=bool(ctrl and gap_closed(w["T-c'"]["F3"]) >= .75 and r_gap("F3") >= .60),
                           seconds=round(time.time() - started))
    Path(a.output).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out["decision"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
