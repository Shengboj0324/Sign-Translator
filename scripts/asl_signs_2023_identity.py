"""Could any asl-signs participant be one of L1's held-out persons? Participant ids cannot tell (asl-signs uses 4-5 digit
ids, the fingerspelling competition 0-254: different numbering). A landmark heuristic, no model: per person, the
median 2D proportions of the hand (20 bone lengths over the palm width, index MCP to pinky MCP; frames with the hand
facing the camera, palm width >= 0.6 x the person's maximum) and of the face (pose points 0-10 distances over the
eye span), from the competition cache (competition participants mapped to FSboard persons) and from asl-signs.
Calibrated by split halves of the same person against different persons; an asl-signs participant is flagged when
its nearest held-out person is closer than the 95th percentile of same-person distances.

    asl_signs_2023_identity.py --split-dir DIR --out reports/asl_signs_2023_identity.json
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

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19)]
FACE = [(0, 2), (0, 5), (2, 5), (0, 9), (0, 10), (9, 10), (7, 8), (3, 6)]


def frame_features(pose, left, right, w, h):
    """Per frame: hand ratios (20) for each present hand facing the camera, face ratios (8)."""
    out_h, out_f = [], []
    for hand in (left, right):
        a = np.asarray(hand, dtype=np.float64)[..., :2] * [w, h]
        ok = np.isfinite(a).all(axis=(1, 2))
        if ok.sum() < 5:
            continue
        a = a[ok]
        palm = np.linalg.norm(a[:, 5] - a[:, 17], axis=1)
        front = palm >= .6 * np.percentile(palm, 95)
        if front.sum() < 3:
            continue
        a, palm = a[front], palm[front]
        out_h.append(np.stack([np.linalg.norm(a[:, i] - a[:, j], axis=1) / palm for i, j in BONES], axis=1))
    p = np.asarray(pose, dtype=np.float64)[..., :2] * [w, h]
    ok = np.isfinite(p[:, :11]).all(axis=(1, 2))
    if ok.any():
        q = p[ok]
        span = np.linalg.norm(q[:, 2] - q[:, 5], axis=1)
        out_f.append(np.stack([np.linalg.norm(q[:, i] - q[:, j], axis=1) / span for i, j in FACE], axis=1))
    return out_h, out_f


def signature(clips):
    hs, fs = [], []
    for c in clips:
        a, b = frame_features(*c)
        hs += a
        fs += b
    if not hs or not fs:
        return None
    return np.concatenate([np.median(np.concatenate(hs), 0), np.median(np.concatenate(fs), 0)])


def main(argv=None) -> int:
    import fingerspelling_l1 as L1
    from signtranslator.data_engineering import fsboard as FSB
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--asl-shards", type=int, default=12)
    args = ap.parse_args(argv)
    sd = Path(args.split_dir)
    smap = json.loads((sd / "signer_map.json").read_text())
    held = set(json.loads((sd / "heldout_persons.json").read_text())) | {"fsboard:0ba8", "fsboard:0bea"}
    store = L1.r2_store()
    comp = sorted(k for k in store.list("acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/cache-v1/aslfs2023/train/")
                  if k.endswith(".npz"))
    route_test = lambda p: FSB.is_held_out(p, "aslfs2023-test-v1:", 0.1)     # noqa: E731  (v2/v3 Route A test persons)
    persons = {}
    for k in comp:
        sh = FSB.CachedShard.from_bytes(store.get(k))
        for i, rec in enumerate(sh.index["clips"]):
            who = smap.get(FSB.record_key(rec))
            if who is None:
                continue
            group = persons.setdefault(who, [])
            if len(group) < 40:
                _, pose, left, right = sh.clip(i)
                group.append((pose, left, right, rec["width"], rec["height"]))
    status = {p: ("held_out" if (p in held or route_test(p)) else "train") for p in persons}
    sig, halves = {}, {}
    for p, clips in persons.items():
        s = signature(clips)
        if s is not None:
            sig[p] = s
            a, b = signature(clips[0::2]), signature(clips[1::2])
            if a is not None and b is not None:
                halves[p] = (a, b)
    keys = sorted(sig)
    M = np.stack([sig[k] for k in keys])
    mu, sd_ = M.mean(0), M.std(0) + 1e-9
    z = lambda v: (v - mu) / sd_                                          # noqa: E731
    same = [float(np.linalg.norm(z(a) - z(b))) for a, b in halves.values()]
    diff = [float(np.linalg.norm(z(sig[a]) - z(sig[b]))) for i, a in enumerate(keys) for b in keys[i + 1:]]
    thr = float(np.percentile(same, 95))
    asl = {}
    shards = sorted(k for k in store.list("acquisition/2026-10-17-v1/asl-signs-2023-v1/cache-v1/aslsigns/train/")
                    if k.endswith(".npz"))[: args.asl_shards]
    for k in shards:
        sh = FSB.CachedShard.from_bytes(store.get(k))
        for i, rec in enumerate(sh.index["clips"]):
            group = asl.setdefault(rec["signer_id"], [])
            if len(group) < 60:
                _, pose, left, right = sh.clip(i)
                group.append((pose, left, right, rec["width"], rec["height"]))
    report = {}
    held_keys = [k for k in keys if status[k] == "held_out"]
    for pid, clips in sorted(asl.items()):
        s = signature(clips)
        if s is None:
            continue
        d = {k: float(np.linalg.norm(z(s) - z(sig[k]))) for k in keys}
        near = sorted(d, key=d.get)
        nh = min(held_keys, key=d.get)
        report[pid] = dict(clips=len(clips), nearest=near[0], nearest_status=status[near[0]], nearest_distance=d[near[0]],
                           nearest_held_out=nh, nearest_held_out_distance=d[nh], flagged=d[nh] <= thr)
    out = dict(method=__doc__.split("\n\n")[1], persons=len(keys), held_out_persons=len(held_keys),
               same_person_split_distance=dict(p50=float(np.median(same)), p95=thr),
               different_person_distance=dict(p5=float(np.percentile(diff, 5)), p50=float(np.median(diff))),
               asl_signs=report, flagged=[p for p, r in report.items() if r["flagged"]],
               note="aspect assumption for asl-signs: 480 x 640 (estimated); the face ratios use pose points only")
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: out[k] for k in ("persons", "held_out_persons", "same_person_split_distance",
                                          "different_person_distance", "flagged")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
