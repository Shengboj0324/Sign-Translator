"""Clean retrain stage 1c, the unobserved-frame test's addendum 3 (reports/clean_retrain_s1c_test_bars.md, 30c41ac):
never-observed elements inside observed channels. F7: F0 with every unit column the real clip observes in no frame set to
neutral after decoding; F8: F7 then F1's interpolation. Also which body / head-rotation elements are never observed and
their decoded distance from neutral. Report only, Mac CPU."""
from __future__ import annotations

import argparse
import collections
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


def never_columns(valid: np.ndarray) -> np.ndarray:
    """(W,) True for unit columns with no observed cell in any frame."""
    return ~valid.any(0)


def reset_columns(unit: np.ndarray, neutral: np.ndarray, cols: np.ndarray) -> np.ndarray:
    out = np.array(unit, dtype=np.float64, copy=True)
    out[:, cols] = neutral[cols]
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
    from signtranslator.generation.motion_rvq import MotionRVQ, RVQPrior, RVQPriorConfig
    from signtranslator.generation.text_to_motion import (assemble_state, diffusion_layout, diffusion_targets, diffusion_valid,
                                                          native_values, unit_to_raw)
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
    out = dict(kind="clean-s1c-column-test", bars="reports/clean_retrain_s1c_test_bars.md addendum 3 (30c41ac)", sets={})
    for set_name, items in sets.items():
        res, elem = {}, {}
        for name, key in F.CKPTS.items():
            ck = torch.load(io.BytesIO(store.get(key)), map_location="cpu", weights_only=False)
            prior = RVQPrior(RVQPriorConfig.from_dict(ck["config"]))
            tok = MotionRVQ(prior.config.tokenizer); tok.load_state_dict(ck["tokenizer_state"]); tok.eval()
            cfg = prior.config.tokenizer.motion
            post = make_post(F.GAINS[name])
            layout, offset = [], 0
            for ch, kind, elements, width in diffusion_layout(cfg):
                per = width // elements
                layout += [(ch, e) for e in range(elements) for _ in range(per)]
                offset += width

            def to_state(unit, frames, text):
                raw = unit_to_raw(cfg, torch.as_tensor(unit)[None].double())
                native = native_values(cfg, {k2: v[0] for k2, v in raw.items()})
                return post(assemble_state(cfg, text, native, frames, 24., "s1c:0", "s1c-clock", method="motion_tokens_v2"))
            forms = {f: [] for f in ("F0", "F7", "F8")}
            labs, never_count, dist = [], collections.Counter(), collections.defaultdict(list)
            for k, lab in items:
                text, real = data[k]
                motion = collate_multichannel([real])
                frames = int(motion.frame_valid.shape[1])
                unit = diffusion_targets(cfg, motion)[0]
                valid = diffusion_valid(cfg, motion)[0].numpy()
                blank = collate_multichannel([real])
                for c in blank.channels.values():
                    c.valid[:] = False
                neutral = diffusion_targets(cfg, blank)[0].numpy()[0]
                with torch.no_grad():
                    _, codes, _ = tok.quantize(tok.encode(unit[None]))
                    dec = tok.decode_codes(codes, frames)[0].numpy()
                never = never_columns(valid)
                f7 = reset_columns(dec, neutral, never)
                forms["F0"].append(to_state(dec, frames, text))
                forms["F7"].append(to_state(f7, frames, text))
                forms["F8"].append(to_state(F.interpolate(f7, valid | never[None, :].repeat(frames, 0)), frames, text))
                labs.append(lab)
                for ce in sorted({layout[c] for c in np.flatnonzero(never)}):
                    if ce[0] in ("body", "head_rotation"):
                        never_count[f"{ce[0]}[{ce[1]}]"] += 1
                        cols = [c for c in range(len(layout)) if layout[c] == ce]
                        dist[f"{ce[0]}[{ce[1]}]"].append(float(np.sqrt(np.mean((dec[:, cols] - neutral[cols]) ** 2))))
            y = torch.tensor([index[l] for l in labs])
            res[name] = {}
            for f, v in forms.items():
                logits = logits_of(recogniser, v, "cpu")
                res[name][f] = round(float((logits.topk(5, dim=1).indices == y[:, None]).any(1).float().mean()), 4)
            elem[name] = {e: dict(clips=never_count[e], rms_vs_neutral=round(float(np.mean(dist[e])), 4)) for e in sorted(never_count)}
            print(set_name, name, res[name], round(time.time() - started), flush=True)
        out["sets"][set_name] = dict(top5=res, never_observed_elements=elem)
    w, r = out["sets"]["W60"]["top5"], out["sets"]["R300"]["top5"]
    r_gap = lambda f: (r["T-c'"][f] - r["T-c'"]["F0"]) / max(r["d2"]["F0"] - r["T-c'"]["F0"], 1e-9)   # noqa: E731
    best = max(F.gap_closed(w["T-c'"]["F7"]), F.gap_closed(w["T-c'"]["F8"]))
    out["decision"] = dict(w60_gap_closed={f: round(F.gap_closed(w["T-c'"][f]), 3) for f in ("F7", "F8")},
                           r300_gap_closed={f: round(r_gap(f), 3) for f in ("F7", "F8")},
                           d2_stable=abs(w["d2"]["F7"] - w["d2"]["F0"]) <= .05,
                           hypothesis3_confirmed=bool(best >= .75 and abs(w["d2"]["F7"] - w["d2"]["F0"]) <= .05),
                           inference_fix_sufficient=bool(F.gap_closed(w["T-c'"]["F7"]) >= .75 and r_gap("F7") >= .60))
    Path(a.output).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out["decision"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
