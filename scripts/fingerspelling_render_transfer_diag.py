"""Where does the render-transfer loss come from? (rt-v1's rig oracle lost CER 0.098.) NON-gate training clips only;
frozen v3 checkpoint; no rendering: every reading puts a hand shape at the source's own wrist and size, with the
source's own face, so the stages differ ONLY in the hand's shape.

    fingerspelling_render_transfer_diag.py persons --split-dir DIR      (writes the person split; commit before reading)
    fingerspelling_render_transfer_diag.py run     --split-dir DIR --out reports/fingerspelling_render_transfer_diag.json

Persons: Route A TRAIN persons of competition cache shards 00020-00059, minus rt-v1's 44 persons, split by
SHA-256(PERSON_SALT + person): fraction DIAG_FRACTION are diagnostic (this script), the rest are the only persons a
new render-transfer draw (rt-v2) may use.

Stages (``letters-only CER`` of v3 against the prompt; ``m`` = hand masked on the source's missing frames):
- S0 source landmarks;
- S1 proportion-only: every source bone re-scaled to the rig hand's proportions, directions kept (no IK, no rig);
- S2 state skeleton: the canonical state (the project's landmark IK on the source hand, authored arm placement),
  its own fixed proportions; S2m masked;
- S3 rig oracle: the state retargeted onto the avatar (production fill, filter, retarget, correction), the rig's
  posed hand joints; S3m masked; S3f without the motion filter;
- S3s: as S3 with the clip slowed to 3.5 letters/s.
Per clip also: spelling-hand presence, letter rate, hand-shape error per stage.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

PERSON_SALT = "l1v3r-persons-v2:"
DIAG_FRACTION = 0.3
SHARDS = (20, 60)
DIAG_N = 150
PERSONS_FILE = ROOT / "reports" / "fingerspelling_render_transfer_persons_v2.json"
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def diag_person(p: str) -> bool:
    return int(hashlib.sha256((PERSON_SALT + p).encode()).hexdigest()[:8], 16) < DIAG_FRACTION * 0x100000000


def corpus(split_dir: Path):
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v2 as V2
    cfg = L1.load_config(ROOT / "configs" / "fingerspelling" / "l1_v3_draft.json")
    d = V2.localise(cfg, split_dir)
    store = L1.r2_store()
    keys = sorted(k for k in store.list(L1.cache_prefix(d["studies"][0], "train", d.get("cache_root"))) if k.endswith(".npz"))
    sel = keys[SHARDS[0]:SHARDS[1]]
    c = L1.Corpus([store.get(k) for k in sel], {"train", "dev"}, d, stretch_max=cfg["augment"]["stretch"][1])
    return c, [k.rsplit("/", 1)[-1][:-4] for k in sel], d


def cmd_persons(args) -> int:
    import fingerspelling_render_transfer as T
    c, names, _ = corpus(Path(args.split_dir))
    rt1 = json.loads(T.SELECTION_FILE.read_text())
    used = {i["person"] for i in rt1["gate"] + rt1["calibration"]}
    persons = sorted({e.signer for e in c.entries if e.split == "train"} - used)
    out = dict(rule=dict(salt=PERSON_SALT, diag_fraction=DIAG_FRACTION, shards=f"aslfs2023 train cache {SHARDS[0]:05d}-{SHARDS[1] - 1:05d}",
                         excluded="rt-v1's gate and calibration persons"),
               rt_v1_persons=sorted(used), diagnostic=[p for p in persons if diag_person(p)],
               rt_v2_eligible=[p for p in persons if not diag_person(p)])
    PERSONS_FILE.write_text(json.dumps(out, indent=1) + "\n")
    print(len(out["diagnostic"]), len(out["rt_v2_eligible"]))
    return 0


def reproportion(hand: np.ndarray, ratios: np.ndarray) -> np.ndarray:
    """Each bone keeps its direction, its length becomes ratio x the clip's wrist->middle MCP length (frame-wise)."""
    out = np.full_like(hand, np.nan)
    ok = np.isfinite(hand).all(axis=(1, 2))
    h = hand[ok]
    unit = np.linalg.norm(h[:, 9] - h[:, 0], axis=-1)
    o = np.zeros_like(h)
    o[:, 0] = h[:, 0]
    for (i, j), r in zip(BONES, ratios):
        d = h[:, j] - h[:, i]
        n = np.linalg.norm(d, axis=-1, keepdims=True)
        o[:, j] = o[:, i] + d / np.where(n > 0, n, 1) * (r * unit)[:, None]
    out[ok] = o
    return out


def place(points_xy: np.ndarray, src_hand: np.ndarray, mirrored: bool, width: float, height: float) -> np.ndarray:
    """(T, 21, 2) hand points (image-like, y down, isotropic, any scale) placed at the source hand's wrist with its
    median size, in the source's normalised image coordinates (sized in PIXELS, so the aspect is kept); mirrored back
    when the source hand was mirrored. z = 0."""
    p = points_xy - points_xy[:, :1]
    if mirrored:
        p = p * np.array([-1., 1.])
    ok = np.isfinite(src_hand).all(axis=(1, 2))
    src = src_hand[..., :2] * np.array([width, height])
    size_src = np.median(np.linalg.norm(src[ok, 9] - src[ok, 0], axis=-1))
    size = np.median(np.linalg.norm(p[:, 9], axis=-1))
    wrist = np.where(ok[:, None], src[:, 0], np.nan)
    idx, good = np.arange(len(wrist)), np.flatnonzero(ok)
    for q in range(2):
        wrist[:, q] = np.interp(idx, good, wrist[good, q])
    out = (wrist[:, None] + p * (size_src / size)) / np.array([width, height])
    return np.concatenate([out, np.zeros(out.shape[:-1] + (1,))], axis=-1).astype(np.float32)


def run_clip(av, c, e, model, d, rig_ratios):
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.generation.canonical_skeleton import skeleton_positions
    rec, pose, left, right = c.shards[e.shard].clip(e.clip)
    times = c.shards[e.shard].times(e.clip)
    w, h = rec["width"], rec["height"]
    cc = FF.canonical_v2(pose, left, right, w, h)
    slot = cc["slot"]
    src = np.asarray(left if slot == "left" else right, dtype=np.float32)
    present = np.isfinite(src).all(axis=(1, 2))

    def feats(hand):
        l, r = (hand, np.full_like(hand, np.nan)) if slot == "left" else (np.full_like(hand, np.nan), hand)
        x, _ = FF.features_v2(pose, l, r, w, h, rec["fps"], times=times, lowpass_hz=d.get("lowpass_hz"))
        return x
    xs = {"S0": c.features(e)}
    px = src.astype(np.float64) * [w, h, w]
    xs["S1"] = feats((reproportion(px, rig_ratios) / [w, h, w]).astype(np.float32))
    state, dec = T.source_state(rec, pose, left, right, times, "diag")
    names, pos, _ = skeleton_positions(state)
    ix = [names.index("RightHand")] + [names.index(f"RightHand{f}{k}") for f in FINGERS for k in (1, 2, 3, 4)]
    sk = pos[:, ix]                                                       # y-up metres; image: (x, -y)
    s2 = place(np.stack([sk[..., 0], -sk[..., 1]], -1), src, cc["mirrored"], w, h)
    xs["S2"] = feats(s2)
    s2m = s2.copy()
    s2m[~present] = np.nan
    xs["S2m"] = feats(s2m)
    out = {}
    for tag, filt in (("S3", True), ("S3f", False)):
        motion, _ = av.motion(state, motion_filter=filt)
        g = forward_kinematics(av.rig, motion.local_rotations)
        rp = av.hand_points(g, "Right")
        s3 = place(np.stack([rp[..., 0], -rp[..., 1]], -1), src, cc["mirrored"], w, h)
        xs[tag] = feats(s3)
        if filt:
            s3m = s3.copy()
            s3m[~present] = np.nan
            xs["S3m"] = feats(s3m)
            out["shape_error"] = {}
            for k, arr in (("S2", s2), ("S3", s3)):
                out["shape_error"][k] = T.shape_error(src if slot == "left" else np.full_like(src, np.nan),
                                                      np.full_like(src, np.nan) if slot == "left" else src,
                                                      arr if slot == "left" else np.full_like(arr, np.nan),
                                                      np.full_like(arr, np.nan) if slot == "left" else arr, w, h, w, h)
    sp, sl_, sr, st, k = T.slowed(rec, pose, left, right, times, e.prompt, 3.5)
    state2, _ = T.source_state(dict(rec, fps=30.), sp, sl_, sr, st, "diag-slow")
    motion, _ = av.motion(state2)
    g = forward_kinematics(av.rig, motion.local_rotations)
    rp = av.hand_points(g, "Right")
    srcs = np.asarray(sl_ if slot == "left" else sr, dtype=np.float32)
    s3s = place(np.stack([rp[..., 0], -rp[..., 1]], -1), srcs, cc["mirrored"], w, h)
    l, r = (s3s, np.full_like(s3s, np.nan)) if slot == "left" else (np.full_like(s3s, np.nan), s3s)
    xs["S3s"], _ = FF.features_v2(sp, l, r, w, h, 30., times=st, lowpass_hz=d.get("lowpass_hz"))
    reads = dict(zip(xs, V3.read_features(model, list(xs.values()), "cpu")))
    seconds = float(times[-1] - times[0]) if len(times) > 1 else 0.
    out.update(ref=L1.letters_only(e.prompt), reads={k: L1.letters_only(v) for k, v in reads.items()},
               presence=float(present.mean()), letters_per_s=len(L1.letters_only(e.prompt)) / max(seconds, 1e-9),
               person=e.signer, stretch=k)
    return out


def cmd_run(args) -> int:
    import torch
    import fingerspelling_l1 as L1
    import fingerspelling_render_transfer as T
    from signtranslator.avatar_render.retarget import rest_landmarks
    from signtranslator.models import fingerspelling_ctc as M
    persons = json.loads(PERSONS_FILE.read_text())
    diag = set(persons["diagnostic"])
    c, names, d = corpus(Path(args.split_dir))
    pool = [e for e in c.entries if e.split == "train" and e.signer in diag
            and len(L1.letters_only(e.prompt)) >= 3]
    rng = np.random.default_rng(0)
    pool = [pool[i] for i in rng.permutation(len(pool))]
    store = L1.r2_store()
    blob = store.get(T.V3_CHECKPOINT_KEY)
    assert hashlib.sha256(blob).hexdigest() == T.V3_CHECKPOINT_SHA256
    ck = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
    model = M.FingerspellingCTC(M.CTCConfig(**ck["config"])).eval()
    model.load_state_dict(ck["model"])
    av = T.Avatar()
    _, _, rh = rest_landmarks(av.rig)
    p = rh["Right"][0][0]
    lengths = np.array([np.linalg.norm(p[j] - p[i]) for i, j in BONES])
    rig_ratios = lengths / lengths[8]
    rows = []
    for e in pool:
        rec = c.shards[e.shard].index["clips"][e.clip]
        if not (1.5 <= (rec["frames"] - 1) / rec["fps"] <= 8.0):
            continue
        try:
            rows.append(run_clip(av, c, e, model, d, rig_ratios))
        except ValueError:
            continue
        if len(rows) % 25 == 0:
            print(len(rows), flush=True)
        if len(rows) >= DIAG_N:
            break
    stages = list(rows[0]["reads"])
    refs = [r["ref"] for r in rows]
    res = dict(clips=len(rows), persons=len({r["person"] for r in rows}),
               cer={s: M.cer(refs, [r["reads"][s] for r in rows]) for s in stages},
               empty={s: float(np.mean([not r["reads"][s] for r in rows])) for s in stages},
               shape_error_median={k: float(np.nanmedian([r["shape_error"][k] for r in rows if r["shape_error"][k] is not None]))
                                   for k in ("S2", "S3")})
    for name, key, cuts in (("by_presence", "presence", (0., .6, .8, 1.01)), ("by_letter_rate", "letters_per_s", (0., 4.5, 6., 99.))):
        res[name] = {}
        for a, b in zip(cuts, cuts[1:]):
            sel = [r for r in rows if a <= r[key] < b]
            if sel:
                res[name][f"{a}-{b}"] = dict(clips=len(sel), **{s: M.cer([r["ref"] for r in sel], [r["reads"][s] for r in sel])
                                                                for s in ("S0", "S1", "S2", "S2m", "S3", "S3m")})
    res["rig_ratios"] = rig_ratios.round(3).tolist()
    Path(args.out).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: res[k] for k in ("clips", "persons", "cer", "empty", "shape_error_median")}, default=float))
    print(json.dumps({k: res[k] for k in ("by_presence", "by_letter_rate")}, default=float))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn in (("persons", cmd_persons), ("run", cmd_run)):
        c = sub.add_parser(name)
        c.add_argument("--split-dir", required=True)
        c.add_argument("--out")
        c.set_defaults(func=fn)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
