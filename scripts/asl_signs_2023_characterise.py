"""asl-signs against the L1 training positives (competition fingerspelling, swapped pipeline), landmarks only (no model):
layout, frame rate, hand presence, jitter step and high-frequency share (the extractor-match search's measures), hand
size against face, wrist position, and the linear capture probe of the v3 silence diagnosis (trained on v3's training
positives against its ASL Citizen and How2Sign negatives), extended with a probe trained positives-vs-asl-signs.

    asl_signs_2023_characterise.py --shards N --out reports/asl_signs_2023_characterisation.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))


def spelling(left, right):
    from signtranslator.data_engineering import fingerspelling_features as FF
    return left if FF.dominant_slot_v2(left, right) == "left" else right


def hf_share(x: np.ndarray) -> float | None:
    """Share of the step series' power above a quarter of the sampling rate (as the match search's hf_share)."""
    x = x - np.mean(x)
    if len(x) < 16:
        return None
    p = np.abs(np.fft.rfft(x)) ** 2
    cut = len(p) // 2
    return float(p[cut:].sum() / max(p[1:].sum(), 1e-12))


def clip_stats(pose, left, right, w, h, times) -> dict:
    from signtranslator.data_engineering import fingerspelling_features as FF
    pose, left, right = (np.asarray(a, dtype=np.float32) for a in (pose, left, right))
    c = FF.canonical_v2(pose, left, right, w, h)
    hand = np.asarray(spelling(left, right), dtype=np.float64)
    pres = np.isfinite(hand[..., :2]).all(axis=(1, 2))
    px = hand[..., :2] * np.array([w, h])
    rel = px - px[:, :1]
    scale = np.linalg.norm(rel[:, 5], axis=1)
    shape = rel / np.where(scale > 0, scale, np.nan)[:, None, None]
    step = np.linalg.norm(np.diff(shape, axis=0), axis=-1).mean(-1)
    ok = pres[1:] & pres[:-1] & np.isfinite(step)
    s = np.where(ok, step, np.nan)
    other = right if c["slot"] == "left" else left
    return dict(frames=len(pose), seconds=float(times[-1] - times[0]) if times is not None and len(times) > 1 else None,
                presence=float(pres.mean()), other_presence=float(FF.present(np.asarray(other)).mean()),
                jitter_step=float(np.nanmedian(s)) if ok.sum() > 5 else None,
                hf=hf_share(np.where(np.isnan(s), np.nanmean(s), s)) if ok.sum() > 16 else None,
                hand_over_face=float(c["hand_scale"] / c["face_width"]) if c["present"].any() else None,
                wrist_y_fw=float(np.median(c["wrist"][c["present"], 1])) if c["present"].any() else None)


def from_shards(payloads, limit, rng, kinds=None):
    from signtranslator.data_engineering import fsboard as FSB
    out = []
    for b in payloads:
        sh = FSB.CachedShard.from_bytes(b)
        idx = rng.permutation(len(sh.index["clips"]))
        for i in idx:
            rec = sh.index["clips"][i]
            if kinds and rec["video_name"].split(":")[-2] not in kinds:
                continue
            _, pose, left, right = sh.clip(i)
            out.append((pose, left, right, rec["width"], rec["height"], sh.times(i), rec["signer_id"]))
            if len(out) >= limit:
                return out
    return out


def summary(rows):
    def q(k):
        v = [r[k] for r in rows if r[k] is not None]
        return [round(float(np.percentile(v, p)), 3) for p in (25, 50, 75)] if v else None
    return {k: q(k) for k in ("seconds", "presence", "other_presence", "jitter_step", "hf", "hand_over_face", "wrist_y_fw")}


def main(argv=None) -> int:
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import torch
    from signtranslator.data_engineering import fingerspelling_features as FF
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    store = L1.r2_store()
    rng = np.random.default_rng(0)
    sets = V3.sets_manifest()
    comp = sorted(k for k in store.list("acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/cache-v1/aslfs2023/train/")
                  if k.endswith(".npz"))
    signs = sorted(k for k in store.list("acquisition/2026-10-17-v1/asl-signs-2023-v1/cache-v1/aslsigns/train/")
                   if k.endswith(".npz"))[: args.shards]
    src = dict(positives_competition_swapped=from_shards([store.get(k) for k in comp[20:23]], 600, rng),
               asl_signs=[c for k in signs for c in from_shards([store.get(k)], max(1, 1200 // len(signs)), rng)],
               neg_aslc_swapped=from_shards(V3.load_set(store, "aslc_train/swap", sets)[20:23], 500, rng, ("whole",)),
               neg_h2s_swapped=from_shards(V3.load_set(store, "h2s_train_c02/swap", sets)[8:10], 300, rng))
    out = dict(about=__doc__.split("\n\n")[0], sets={})
    feats = {}
    sl = FF.feature_slices_v2(21)
    for name, clips in src.items():
        rows, xs = [], []
        for pose, left, right, w, h, t, _ in clips:
            rows.append(clip_stats(pose, left, right, w, h, t))
            fps = float(1 / np.median(np.diff(t))) if t is not None and len(t) > 1 else 30.
            x, _ = FF.features_v2(pose, left, right, w, h, fps, times=t, lowpass_hz=12.0)
            x = x[x[:, sl["present"]][:, 0] > 0]
            if len(x) > 40:
                x = x[rng.choice(len(x), 40, replace=False)]
            xs.append(x)
        feats[name] = np.concatenate([x for x in xs if len(x)])
        out["sets"][name] = dict(clips=len(rows), **summary(rows))
        if name == "asl_signs":
            out["sets"][name]["participants"] = len({c[6] for c in clips})
        print(name, json.dumps(out["sets"][name]), flush=True)

    def probe(pos, negs, cols):
        X = np.concatenate([feats[pos][:, cols]] + [feats[n][:, cols] for n in negs])
        y = np.concatenate([np.zeros(len(feats[pos]))] + [np.ones(len(feats[n])) for n in negs])
        w = np.where(y == 0, .5 / (y == 0).mean(), .5 / (y == 1).mean())
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Xt, yt, wt = (torch.tensor(a, dtype=torch.float32) for a in ((X - mu) / sd, y, w))
        lin = torch.nn.Linear(Xt.shape[1], 1)
        opt = torch.optim.Adam(lin.parameters(), lr=.05)
        idx = rng.permutation(len(X))
        tr, te = idx[: int(.8 * len(X))], idx[int(.8 * len(X)):]
        for _ in range(300):
            opt.zero_grad()
            l = (torch.nn.functional.binary_cross_entropy_with_logits(lin(Xt[tr])[:, 0], yt[tr], reduction="none") * wt[tr]).mean()
            l.backward()
            opt.step()
        with torch.no_grad():
            acc = float(((lin(Xt[te])[:, 0] > 0).float() == yt[te]).float().mean())
            score = {n: float(torch.sigmoid(lin(torch.tensor((f[:, cols] - mu) / sd, dtype=torch.float32))[:, 0]).mean())
                     for n, f in feats.items()}
        return dict(heldout_accuracy=acc, mean_negative_probability=score)
    hand = np.r_[sl["hand"]]
    out["probe_v3_negatives_hand_shape"] = probe("positives_competition_swapped", ["neg_aslc_swapped", "neg_h2s_swapped"], hand)
    out["probe_asl_signs_vs_positives_hand_shape"] = probe("positives_competition_swapped", ["asl_signs"], hand)
    # content-matched capture probe: LEXICAL phone (asl-signs, class 0) against LEXICAL webcam/studio (ASL Citizen,
    # How2Sign, class 1): where the fingerspelling positives land says whose capture style they share
    out["probe_capture_lexical_phone_vs_webcam_studio"] = probe("asl_signs", ["neg_aslc_swapped", "neg_h2s_swapped"], hand)
    print(json.dumps({k: out[k] for k in out if k.startswith("probe")}), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
