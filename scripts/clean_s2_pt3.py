"""Clean retrain stage 2, PT3 (reports/clean_retrain_s2_prep_bars.md): the decoder gains refitted for T-c′, and the
round-trip wrist speed they give against d2's with its accepted gains. Report only; nothing is written to R2.

- **Fit** (``fit_tokenizer_gains.py``'s procedure, its own functions): 300 How2Sign training clips drawn by
  ``random.Random(0).sample`` from the tokenizer's own manifest's How2Sign train records (T-c′: clean-tok-core-v1, whose
  How2Sign train is c02 only), each round-tripped (``tokenizer_recognisability_check.round_trip``, EMA weights), measured
  on the real clip's frames (``observed_like``); gains = clip(real / round-trip variation, 1, 1.5) for body and hands.
- **Control:** the same code on d2 over round3c-mixed-v1 (d2's own manifest, every training signer), beside d2's
  accepted gains ``1437b965…`` (report).
- **Measure:** the 300 c02 train clips of clean-tok-core-v1 with the smallest SHA-256(``clean-s2-pt3|`` + sign) outside
  the T-c′ fitting sample: pooled raw wrist speed (``keypoints2d`` normalised points, both wrists, steps valid in both
  frames, x 24, pooled over clips) of the real clips, d2's round trips with d2's accepted gains, and T-c′'s with the
  refitted gains (and without gains, report).
- **Bar:** pooled wrist speed(T-c′, refitted) <= 1.05 x pooled wrist speed(d2, accepted gains).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

ACQ = "acquisition/2026-10-17-v1"
TC = ("training-runs/tokens-rvq-clean-s1b-d2c/checkpoints/step-00002000.pt",
      "1e0b9e6b243ebacd49d52ebf882270606a27a1094341246613b368097a326f94")
D2 = ("training-runs/tokens-rvq-d0b-r3d-d2/checkpoints/step-00005000.pt",
      "021ee00a777261f915c2738efb671115c71eaf790f953ffc791931761dda08de")
D2_GAINS = ("training-runs/tokens-rvq-d0b-r3d-d2/decoder-gains-step-00005000.json",
            "1437b965490ba5dd41b61e3411fb807615cc2431c9a775c8d88d51899c895f45")
CLEAN_TOK = (f"{ACQ}/derived/clean-retrain-s1/clean-tok-core-v1/manifest.json",
             "22a79baacd04eb5a5805c75990c2a23f66982c0c54be9275b8396500261f79bd")
R3C = (f"{ACQ}/youtube-asl-v1/round3c-mixed-v1/manifest.json",
       "004bf6596a2330ee5f840bfeef0d233174f63d0602f72465b6c28a21078d00fd")
H2S = "how2sign-two-view-text-v1"
FPS = 24.
WRISTS = (4, 5)
BAR = 1.05
N = 300


def fit_sample(manifest: dict, n: int = N) -> list[dict]:
    """``fit_tokenizer_gains.main``'s sample: every How2Sign train record, ``random.Random(0).sample``."""
    records = [r for r in manifest["records"] if r.get("corpus") == H2S and r.get("partition") == "train"]
    return random.Random(0).sample(records, min(n, len(records)))


def measure_sample(manifest: dict, exclude: set, n: int = N) -> list[dict]:
    """The n c02 train records with the smallest SHA-256("clean-s2-pt3|" + sign), none in ``exclude``."""
    records = [r for r in manifest["records"] if r.get("corpus") == H2S and r.get("partition") == "train"
               and r.get("signer_component") == "c02" and r["sign"] not in exclude]
    return sorted(records, key=lambda r: hashlib.sha256(f"clean-s2-pt3|{r['sign']}".encode()).hexdigest())[:n]


def wrist_steps(state) -> tuple[float, int]:
    """(summed wrist speed, steps) of one state: ``keypoint_statistics``' wrist_speed terms (normalised 2D points, both
    wrists, frame pairs valid in both, x FPS), so pooled speed = sum / steps."""
    from signtranslator.data.keypoints2d import from_state, normalise
    from evaluate_text_to_motion import at_rate
    points, valid = from_state(at_rate(state, FPS))
    p = normalise(points, valid, y_down=False)
    total, count = 0., 0
    for w in WRISTS:
        ok = valid[1:, w] & valid[:-1, w]
        if ok.any():
            total += float((np.linalg.norm(p[1:, w] - p[:-1, w], axis=-1)[ok] * FPS).sum())
            count += int(ok.sum())
    return total, count


def pooled(rows) -> float:
    s, n = sum(r[0] for r in rows), sum(r[1] for r in rows)
    return s / n if n else float("nan")


def decide(tc: float, d2: float, bar: float = BAR) -> dict:
    ratio = tc / d2
    return dict(ratio=round(ratio, 4), bar=bar, passes=bool(np.isfinite(ratio) and ratio <= bar))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--local", action="append", default=[], help="KEY=PATH local copies (SHA-checked)")
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--limit", type=int, default=N)
    a = ap.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    from signtranslator.data.text_motion_dataset import R2Store
    from signtranslator.generation.motion_metrics import compare
    from evaluate_text_to_motion import at_rate, load_state
    from tokenizer_fidelity_check import observed_like
    from tokenizer_recognisability_check import round_trip
    import diagnose_tokenizer as dt
    import fit_tokenizer_gains as G
    from clean_s2_refits import OverlayStore, manifest_at
    if Path(a.output_file).exists():
        raise SystemExit(f"{a.output_file} exists (write-once)")
    store = OverlayStore(R2Store(os.environ), dict(x.split("=", 1) for x in a.local))
    started = time.time()

    def tokenizer(key, sha):
        if hashlib.sha256(store.get(key)).hexdigest() != sha:
            raise SystemExit(f"{key}: not {sha[:8]}")
        model, _ = dt.load_tokenizer(store, key)
        return model.eval()

    def real(r):
        return at_rate(load_state(store, r["continuous"]["state_key"], r["continuous"]["state_sha256"]), FPS)

    @torch.no_grad()
    def trip(model, state):
        return observed_like(round_trip(model, model.config.motion, state, FPS), state)

    def fit_gains(model, manifest):
        sample = fit_sample(manifest, a.limit)
        reals = [real(r) for r in sample]
        res = compare([trip(model, s) for s in reals], reals, G.CHANNELS)
        ratios = {c: float(res[c]["variation_ratio"]) for c in G.CHANNELS if c in res}
        return sample, dict(clips=len(sample), variation_ratios={c: round(v, 4) for c, v in ratios.items()},
                            gains=G.fit(ratios))

    tc_model, d2_model = tokenizer(*TC), tokenizer(*D2)
    clean_tok = manifest_at(store, *CLEAN_TOK)
    tc_sample, tc_fit = fit_gains(tc_model, clean_tok)
    print(json.dumps(dict(tc_fit=tc_fit, seconds=round(time.time() - started))), flush=True)
    d2_payload = store.get(D2_GAINS[0])
    if hashlib.sha256(d2_payload).hexdigest() != D2_GAINS[1]:
        raise SystemExit("d2's accepted gains are not 1437b965")
    d2_gains = json.loads(d2_payload)["gains"]
    measure = measure_sample(clean_tok, {r["sign"] for r in tc_sample}, a.limit)
    rows = dict(real=[], d2_gained=[], tc_refit=[], tc_nogains=[], d2_nogains=[])
    for r in measure:
        s = real(r)
        rows["real"].append(wrist_steps(s))
        t_d2, t_tc = trip(d2_model, s), trip(tc_model, s)
        rows["d2_nogains"].append(wrist_steps(t_d2))
        rows["d2_gained"].append(wrist_steps(G.apply_gains(t_d2, d2_gains)))
        rows["tc_nogains"].append(wrist_steps(t_tc))
        rows["tc_refit"].append(wrist_steps(G.apply_gains(t_tc, tc_fit["gains"])))
    speeds = {k: round(pooled(v), 4) for k, v in rows.items()}
    print(json.dumps(dict(speeds=speeds, seconds=round(time.time() - started))), flush=True)
    del clean_tok
    r3c = manifest_at(store, *R3C)
    _, d2_fit = fit_gains(d2_model, r3c)
    out = dict(kind="clean-s2-pt3", bar_file="reports/clean_retrain_s2_prep_bars.md",
               tokenizers=dict(tc=list(TC), d2=list(D2)), d2_accepted_gains=dict(key=D2_GAINS[0], sha256=D2_GAINS[1], gains=d2_gains),
               tc_refit=dict(tc_fit, manifest=list(CLEAN_TOK), fit_signs_sha256=hashlib.sha256(
                   "\n".join(sorted(r["sign"] for r in tc_sample)).encode()).hexdigest()),
               d2_control_refit=dict(d2_fit, manifest=list(R3C)),
               measure=dict(clips=len(measure), signs_sha256=hashlib.sha256("\n".join(r["sign"] for r in measure).encode()).hexdigest(),
                            pooled_wrist_speed=speeds,
                            ratios={k: round(speeds[k] / speeds["real"], 4) for k in speeds}),
               decision=decide(speeds["tc_refit"], speeds["d2_gained"]), seconds=round(time.time() - started))
    Path(a.output_file).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out["decision"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
