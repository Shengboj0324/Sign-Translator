"""Where does the avatar's hand transfer merge handshapes? (DEVELOPMENT only: rt-v1 and rt-v2 gate clips; no render;
frozen v3 reads isolated-letter crops of hand shapes placed at the source's own wrist and size.)

    hand_transfer_diag.py run --split-dir DIR --out reports/hand_transfer_diag.json [--clips 100] [--workers 4]
                              [--stages S0,S1,S2,S3,...]

Stages (each a (T, 21, 3) hand in the source's normalised image coordinates):
- S0  source landmarks;
- S1  proportion-only: source bone directions, rig bone lengths;
- S2  state skeleton: the project's swing IK on the source hand (fingerspelling.build_state), forward kinematics on
      the canonical skeleton;
- S3  rig oracle, production: fill, FILTER_V1, retarget (delta transfer onto the rig's rest pose), collision
      correction; the rig's posed hand joints;
- S3n rig without collision correction;
- S3t S3 with the thumb (points 1-4) taken from S1;
- S2t S2 with the thumb taken from S1;
- S1rp S1's bone vectors on the RIG's palm (wrist -> CMC/MCP offsets of S3); S3sp S3's bone vectors on the SOURCE
      palm (S1's offsets); S3tc S3 with only the thumb base (point 1) from S1 (thumb bone vectors kept);
- S4  candidate fix: hand_transfer.compensate_palm on S3 (palm offsets predicted from the state's bone directions by
      the development ridge model); S4d: the source's own palm offsets (upper bound of the compensation).
Crops: every letter token at its v2-aligned span (margins 3-10, seeded), source window presence >= 0.85.
Measures per stage: letters-only accuracy, per-letter accuracy and render-path precision, the named merges, and the
hand-shape error against S0 (wrist-relative, in wrist -> middle-MCP units; per finger tip).
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MERGES = (("s", "a"), ("e", "n"), ("m", "n"), ("o", "n"), ("d", "l"), ("y", "i"), ("i", "y"), ("z", "d"),
          ("e", "o"), ("t", "a"), ("r", "u"), ("k", "v"), ("p", "g"), ("x", "d"))
THUMB = [1, 2, 3, 4]
TIPS = dict(thumb=4, index=8, middle=12, ring=16, pinky=20)
SEED = 20261231
_AV = None
_RATIOS = None


def _init():
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    for p in (str(ROOT), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        os.nice(10)
    except OSError:
        pass


def _avatar():
    global _AV, _RATIOS
    if _AV is None:
        import fingerspelling_render_transfer as T
        from fingerspelling_render_transfer_diag import BONES
        from signtranslator.avatar_render.retarget import rest_landmarks
        _AV = T.Avatar()
        _, _, rh = rest_landmarks(_AV.rig)
        p = rh["Right"][0][0]
        lengths = np.array([np.linalg.norm(p[j] - p[i]) for i, j in BONES])
        _RATIOS = lengths / lengths[8]
    return _AV, _RATIOS


PALM_MODEL_FILE = ROOT / "reports" / "hand_transfer_palm_model.json"
RATIOS_FILE = ROOT / "reports" / "hand_transfer_bone_ratios.json"
#: Whole-hand variants (hand_transfer.compensate_hand options).
VARIANTS = {"V1": dict(thumb="chain"), "V2": dict(thumb="chain", fingers="position"),
            "V3": dict(thumb="chain", fingers="position", knuckles="yz"), "V4": dict(thumb="chain", knuckles="yz"),
            "V5": dict(thumb="base", knuckles="yz"), "V6": dict(thumb="base", fingers="position"),
            "V8": dict(thumb="chain", knuckles="yz", blend=0.5), "V9": dict(thumb="chain", knuckles="yz", thumb_lengths="rig"),
            "V12": dict(thumb="chain", knuckles="yz", contact=0.12), "V13": dict(thumb="chain", knuckles="yz", contact=0.2),
            "V10": dict(thumb="chain", knuckles="yz", blend=0.75), "V11": dict(thumb="chain", fingers="position", knuckles="yz",
                                                                                blend=0.75)}


def bone_ratios():
    return np.asarray(json.loads(RATIOS_FILE.read_text())["ratios"])
_MODEL = None


def palm_model():
    global _MODEL
    if _MODEL is None:
        from signtranslator.hand_transfer.compensation import PalmModel
        _MODEL = PalmModel.from_json(json.loads(PALM_MODEL_FILE.read_text())["model"])
    return _MODEL


def rig_hand(av, state, *, correction: bool = True, fix: str | None = None, source_dirs=None):
    """The rig's posed right-hand joints (T, 21, 3), production path; ``fix`` applies hand_transfer.aim_fingers."""
    from signtranslator.avatar_render.collision import apply_correction
    from signtranslator.avatar_render.motion_filter import FILTER_V1, fill_gaps, filter_state
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.avatar_render.retarget import retarget_state
    filled, _ = fill_gaps(state)
    filtered = filter_state(filled, FILTER_V1)
    motion = retarget_state(av.rig, av.binding, filtered, allow_inferred=True, face_units=av.face_units)
    if fix is not None:
        from signtranslator.hand_transfer import compensation as HT
        if fix == "model":
            motion = HT.compensate_palm(av.rig, motion, palm_model())
        elif fix == "thumb":                      # the thumb base only
            motion = HT.compensate_palm(av.rig, motion, palm_model(), points=(1,))
        elif fix == "source":                     # the source's own palm offsets (upper bound of the compensation)
            motion = HT.compensate_palm(av.rig, motion, palm_model(), offsets=HT.targets_from_points(source_dirs))
    if correction:
        motion, _ = apply_correction(av.rig, av.field, motion)
    g = forward_kinematics(av.rig, motion.local_rotations)
    return av.hand_points(g, "Right")


def stage_hands(job: dict) -> dict:
    """All stages of one clip, in the source's normalised image coordinates."""
    import fingerspelling_render_transfer as T
    from fingerspelling_render_transfer_diag import FINGERS, place, reproportion
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.generation.canonical_skeleton import skeleton_positions
    av, ratios = _avatar()
    rec, pose, left, right, times = job["rec"], job["pose"], job["left"], job["right"], job["times"]
    stages = job["stages"]
    w, h = rec["width"], rec["height"]
    cc = FF.canonical_v2(pose, left, right, w, h)
    slot = cc["slot"]
    src = np.asarray(left if slot == "left" else right, dtype=np.float32)
    out = dict(slot=slot, S0=src)
    px = src.astype(np.float64) * [w, h, w]
    s1 = (reproportion(px, ratios) / [w, h, w]).astype(np.float32)
    out["S1"] = s1
    state, _ = T.source_state(rec, pose, left, right, times, "diag")

    def placed(p3):
        return place(np.stack([p3[..., 0], -p3[..., 1]], -1), src, cc["mirrored"], w, h)
    if {"S2", "S2t"} & set(stages):
        names, pos, _ = skeleton_positions(state)
        ix = [names.index("RightHand")] + [names.index(f"RightHand{f}{k}") for f in FINGERS for k in (1, 2, 3, 4)]
        out["S2"] = placed(pos[:, ix])
    if {"S3", "S3t"} & set(stages):
        out["S3"] = placed(rig_hand(av, state))
    if "S3n" in stages:
        out["S3n"] = placed(rig_hand(av, state, correction=False))
    if "S4" in stages:
        out["S4"] = placed(rig_hand(av, state, fix="model"))
    vs = [v for v in stages if v in VARIANTS]
    if vs:
        from signtranslator.hand_transfer import compensation as HT
        from signtranslator.avatar_render.collision import apply_correction
        from signtranslator.avatar_render.motion_filter import FILTER_V1, fill_gaps, filter_state
        from signtranslator.avatar_render.motion_quality import forward_kinematics
        from signtranslator.avatar_render.retarget import retarget_state
        filled, _ = fill_gaps(state)
        base_motion = retarget_state(av.rig, av.binding, filter_state(filled, FILTER_V1), allow_inferred=True,
                                     face_units=av.face_units)
        for v in vs:
            m = HT.compensate_hand(av.rig, base_motion, palm_model(), bone_ratios(), **VARIANTS[v])
            m, _ = apply_correction(av.rig, av.field, m)
            out[v] = placed(av.hand_points(forward_kinematics(av.rig, m.local_rotations), "Right"))
    if "S4t" in stages:
        out["S4t"] = placed(rig_hand(av, state, fix="thumb"))
    if "S4d" in stages:
        local, _, _ = T.source_hand(rec, pose, left, right)
        out["S4d"] = placed(rig_hand(av, state, fix="source", source_dirs=local))
    for base in ("S3", "S2"):
        if f"{base}t" in stages and base in out:
            out[f"{base}t"] = graft_thumb(out[base], s1)
    if "S1rp" in stages:
        out["S1rp"] = rebuild(s1, out["S3"])
    if "S3sp" in stages:
        out["S3sp"] = rebuild(out["S3"], s1)
    if "S3tc" in stages:
        out["S3tc"] = rebuild(out["S3"], out["S3"], thumb_base_from=s1)
    return {k: v for k, v in out.items() if k == "slot" or k in stages or k == "S0"}


def graft_thumb(hand: np.ndarray, donor: np.ndarray) -> np.ndarray:
    """``hand`` with the thumb chain (points 1-4) of ``donor``, wrist-relative and scaled by wrist -> middle MCP."""
    out = hand.copy()
    s_h = np.linalg.norm(hand[:, 9, :2] - hand[:, 0, :2], axis=-1)
    s_d = np.linalg.norm(donor[:, 9, :2] - donor[:, 0, :2], axis=-1)
    k = np.where(s_d > 0, s_h / np.where(s_d > 0, s_d, 1), np.nan)[:, None, None]
    out[:, THUMB] = hand[:, :1] + (donor[:, THUMB] - donor[:, :1]) * k
    return out


PALM = (1, 5, 9, 13, 17)
CHAINS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def _unit2d(h):
    return np.linalg.norm(h[:, 9, :2] - h[:, 0, :2], axis=-1)[:, None, None]


def rebuild(chains_from: np.ndarray, palm_from: np.ndarray, thumb_base_from: np.ndarray | None = None) -> np.ndarray:
    """A hand with ``palm_from``'s wrist -> palm-point offsets (1, 5, 9, 13, 17) and ``chains_from``'s bone vectors
    along each finger, both in units of their own wrist -> middle-MCP length (2D), placed at ``chains_from``'s wrist and
    size. ``thumb_base_from``: only point 1 comes from it (everything else from ``chains_from``)."""
    uc = _unit2d(chains_from)
    out = chains_from.copy()
    if thumb_base_from is not None:
        ub = _unit2d(thumb_base_from)
        out[:, 1] = chains_from[:, 0] + (thumb_base_from[:, 1] - thumb_base_from[:, 0]) / ub[:, 0] * uc[:, 0]
    else:
        up = _unit2d(palm_from)
        for j in PALM:
            out[:, j] = chains_from[:, 0] + (palm_from[:, j] - palm_from[:, 0]) / up[:, 0] * uc[:, 0]
    for ch in CHAINS:
        for a, b in zip(ch[:-1], ch[1:]):
            out[:, b] = out[:, a] + (chains_from[:, b] - chains_from[:, a])
    return out


def shape_error(a: np.ndarray, b: np.ndarray) -> dict:
    """Median per-tip 2D error of b against a, wrist-relative, in wrist -> middle-MCP units of a."""
    ok = np.isfinite(a).all(axis=(1, 2)) & np.isfinite(b).all(axis=(1, 2))
    if not ok.any():
        return {}
    a2, b2 = a[ok, :, :2] - a[ok, :1, :2], b[ok, :, :2] - b[ok, :1, :2]
    unit = np.linalg.norm(a2[:, 9], axis=-1)[:, None]
    e = np.linalg.norm(a2 - b2, axis=-1) / unit
    return {k: float(np.median(e[:, j])) for k, j in TIPS.items()} | dict(all=float(np.median(e)))


def stage_stats(rows: list[dict]) -> dict:
    per = {}
    for ch in "abcdefghijklmnopqrstuvwxyz":
        mine = [r for r in rows if r["letter"] == ch]
        lab = [r for r in rows if r["read"] == ch]
        per[ch.upper()] = dict(n=len(mine), acc=(sum(r["read"] == ch for r in mine) / len(mine)) if mine else None,
                               labelled=len(lab), precision=(sum(r["letter"] == ch for r in lab) / len(lab)) if lab else None)
    return dict(n=len(rows), accuracy=float(np.mean([r["read"] == r["letter"] for r in rows])), per_letter=per,
                merges={f"{a}->{b}": sum(1 for r in rows if r["letter"] == a and r["read"] == b) for a, b in MERGES})


def diag_entries(c, n: int):
    """The fit persons' (14 diagnostic) eligible clips, rt-v2's rule, ranked by a salted hash."""
    import hashlib as _h
    import fingerspelling_l1 as L1
    from signtranslator.data_engineering import fingerspelling_features as FF
    persons = set(json.loads((ROOT / "reports" / "fingerspelling_render_transfer_persons_v2.json").read_text())["diagnostic"])
    ranked = sorted((e for e in c.entries if e.split == "train" and e.signer in persons
                     and len(L1.letters_only(e.prompt)) >= 3),
                    key=lambda e: _h.sha256(f"hand-transfer-fit-eval:{e.shard}:{e.clip}".encode()).hexdigest())
    out = []
    for e in ranked:
        rec = c.shards[e.shard].index["clips"][e.clip]
        sec = (rec["frames"] - 1) / rec["fps"] if rec["fps"] else 0.
        if not 1.5 <= sec <= 8.0:
            continue
        _, _, left, right = c.shards[e.shard].clip(e.clip)
        hand = left if FF.dominant_slot_v2(np.asarray(left), np.asarray(right)) == "left" else right
        if float(FF.present(np.asarray(hand)).mean()) < 0.85:
            continue
        out.append(e)
        if len(out) >= n:
            break
    return out


def cmd_run(args) -> int:
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    import fingerspelling_v3r_grade as G
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering import fingerspelling_v3 as F3
    stages = args.stages.split(",")
    store = L1.r2_store()
    v3 = G.load_reader(store)
    v2 = V3.load_v2_checkpoint(store, "cpu")
    rng = np.random.default_rng(SEED)
    crops, errors = [], collections.defaultdict(list)
    for version in args.sets.split(","):
        T.configure("v2" if version == "diag" else version)
        c, names, d = T.corpus(Path(args.split_dir))
        if version == "diag":
            entries = diag_entries(c, args.clips)
            sel = [dict(video_name=c.shards[e.shard].index["clips"][e.clip]["video_name"]) for e in entries]
        else:
            sel = json.loads(T.SELECTION_FILE.read_text())["gate"][: args.clips]
            entries = [T.find(c, names, i) for i in sel]
        aligned = V3.align_entries(v2, c, entries, "cpu")["entries"]
        jobs, metas = [], []
        for item, e in zip(sel, entries):
            a = aligned.get(f"{e.shard}:{e.clip}")
            if a is None or a["reading_cer"] > 0.2:
                continue
            rec, pose, left, right = c.shards[e.shard].clip(e.clip)
            times = c.shards[e.shard].times(e.clip)
            jobs.append(dict(rec=dict(rec), pose=np.asarray(pose), left=np.asarray(left), right=np.asarray(right),
                             times=np.asarray(times), stages=stages))
            metas.append((item, e, a))
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_init) as pool:
            results = list(pool.map(stage_hands, jobs, chunksize=1))
        for job, (item, e, a), res in zip(jobs, metas, results):
            rec, pose, times = job["rec"], job["pose"], job["times"]
            src = res["S0"]
            for st in stages:
                if st != "S0" and st in res:
                    errors[st].append(shape_error(src, res[st]))
            text = V3.token_text(e)
            for k in V3.letter_tokens(e):
                m_l, m_r = (int(rng.integers(3, 11)) for _ in range(2))
                lo, hi = F3.crop_window(a["spans"], k, k, m_l, m_r)
                t0, t1 = lo / FF.TARGET_FPS, hi / FF.TARGET_FPS
                xs = {}
                for st in stages:
                    hand = res[st]
                    l, r = (hand, np.full_like(hand, np.nan)) if res["slot"] == "left" else (np.full_like(hand, np.nan), hand)
                    cr = F3.crop_landmarks(pose, l, r, times, rec["fps"], t0, t1)
                    if cr is None:
                        break
                    if st == "S0":
                        hh = cr[1] if res["slot"] == "left" else cr[2]
                        if float(FF.present(np.asarray(hh)).mean()) < 0.85:
                            break
                    xs[st] = FF.features_v2(*cr[:3], rec["width"], rec["height"], float(rec["fps"]), times=cr[3],
                                            lowpass_hz=d.get("lowpass_hz"))[0]
                if len(xs) == len(stages):
                    crops.append(dict(person=e.signer, letter=text[k], set=version, clip=f"{version}:{e.shard}:{e.clip}",
                                      group="fit" if version == "diag" else "nonfit", x=xs))
        del c
        print(version, len(crops), flush=True)
    for st in stages:
        reads = V3.read_features(v3, [cr["x"][st] for cr in crops], "cpu")
        for cr, rd in zip(crops, reads):
            cr.setdefault("read", {})[st] = L1.letters_only(rd)
        if args.second_reader:
            reads2 = V3.read_features(v2, [cr["x"][st] for cr in crops], "cpu")
            for cr, rd in zip(crops, reads2):
                cr.setdefault("read_v2", {})[st] = L1.letters_only(rd)
    out = dict(clips_per_set=args.clips, sets=args.sets, crops=len(crops), persons=len({c0["person"] for c0 in crops}),
               groups={g: dict(crops=sum(c0["group"] == g for c0 in crops),
                               persons=len({c0["person"] for c0 in crops if c0["group"] == g})) for g in ("fit", "nonfit")},
               stages={}, by_group={})
    for grp in ("fit", "nonfit", "all"):
        sub = [c0 for c0 in crops if grp == "all" or c0["group"] == grp]
        if not sub:
            continue
        out["by_group"][grp] = {st: stage_stats([dict(letter=c0["letter"], read=c0["read"][st]) for c0 in sub])
                                for st in stages}
    for st in stages:
        rows = [dict(letter=c0["letter"], read=c0["read"][st]) for c0 in crops]
        per = {}
        for ch in "abcdefghijklmnopqrstuvwxyz":
            mine = [r for r in rows if r["letter"] == ch]
            lab = [r for r in rows if r["read"] == ch]
            per[ch.upper()] = dict(n=len(mine), acc=(sum(r["read"] == ch for r in mine) / len(mine)) if mine else None,
                                   labelled=len(lab), precision=(sum(r["letter"] == ch for r in lab) / len(lab)) if lab else None)
        merges = {f"{a}->{b}": sum(1 for r in rows if r["letter"] == a and r["read"] == b) for a, b in MERGES}
        err = errors.get(st, [])
        out["stages"][st] = dict(accuracy=float(np.mean([r["read"] == r["letter"] for r in rows])),
                                 empty=float(np.mean([not r["read"] for r in rows])), per_letter=per, merges=merges,
                                 shape_error={k: float(np.median([e0[k] for e0 in err if k in e0])) for k in
                                              (*TIPS, "all")} if err else None)
    out["per_crop"] = [dict(person=c0["person"], letter=c0["letter"], group=c0["group"], clip=c0["clip"], read=c0["read"],
                            **({"read_v2": c0["read_v2"]} if "read_v2" in c0 else {})) for c0 in crops]
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    for st in stages:
        s = out["stages"][st]
        print(st, round(s["accuracy"], 3), s["merges"], s["shape_error"])
    return 0


def cmd_fit(args) -> int:
    """Fit the palm-offset model on the 14 DIAGNOSTIC persons' clips (never in rt-v1/rt-v2/GI-R2/confirmatory/test):
    present frames of the source spelling hand, as render_transfer.source_hand builds it (y-up, mirrored right)."""
    import fingerspelling_render_transfer as T
    from signtranslator.hand_transfer import compensation as HT
    from signtranslator.data_engineering import fingerspelling_features as FF
    persons = json.loads((ROOT / "reports" / "fingerspelling_render_transfer_persons_v2.json").read_text())["diagnostic"]
    T.configure("v2")
    c, names, d = T.corpus(Path(args.split_dir))
    hands = {}
    for e in c.entries:
        if e.split != "train" or e.signer not in persons or len(hands.get(e.signer, [])) >= args.per_person:
            continue
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        cc = FF.canonical_v2(np.asarray(pose), np.asarray(left), np.asarray(right), rec["width"], rec["height"])
        raw = np.asarray(left if cc["slot"] == "left" else right)
        present = np.isfinite(raw).all(axis=(1, 2))
        if present.mean() < 0.85:
            continue
        try:
            local, _, _ = T.source_hand(rec, pose, left, right)
        except ValueError:
            continue
        hands.setdefault(e.signer, []).append(local[present])
    ps = sorted(hands)
    half = set(ps[::2])
    fit_a = HT.fit_palm_model([h for p in ps if p in half for h in hands[p]], alpha=args.alpha)
    held = [h for p in ps if p not in half for h in hands[p]]

    def r2(model, hs):
        x = np.concatenate([HT.features_from_points(h)[0] for h in hs])
        y = np.concatenate([HT.targets_from_points(h) for h in hs])
        ok = np.isfinite(x).all(1) & np.isfinite(y).all(1)
        pred = model.predict(x[ok])
        res = ((y[ok] - pred) ** 2).sum(0)
        tot = ((y[ok] - y[ok].mean(0)) ** 2).sum(0)
        return dict(r2_per_target=(1 - res / tot).round(3).tolist(), r2_mean=float(np.mean(1 - res / tot)),
                    rmse=float(np.sqrt(res.sum() / ok.sum() / y.shape[1])), frames=int(ok.sum()))
    model = HT.fit_palm_model([h for p in ps for h in hands[p]], alpha=args.alpha)
    out = dict(model=model.to_json(), model_sha256=model.sha256(), persons=len(ps), clips=sum(len(v) for v in hands.values()),
               frames=model.frames, alpha=args.alpha, fit_on="the 14 diagnostic persons (development only)",
               person_split_check=dict(fit_half=len(half), held_half=len(ps) - len(half), held_out=r2(fit_a, held)),
               targets=[f"point {p} {ax}" for p in HT.TARGET_POINTS for ax in "xyz"])
    PALM_MODEL_FILE.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "model"}))
    return 0


def intended_vs_rig(av, state, variant: str | None = None, side: str = "Right", both_hands: bool = False) -> dict:
    """Per frame, the right hand the state's rotations describe on a MediaPipe-like palm (the palm model's predicted
    offsets, rig bone lengths) against the rig's production hand and the palm-compensated hand: 3D tip errors in
    wrist -> middle-MCP units (no reading)."""
    from signtranslator.hand_transfer import compensation as HT
    from signtranslator.avatar_render.motion_filter import FILTER_V1, fill_gaps, filter_state
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.avatar_render.retarget import CANONICAL_REST, rest_landmarks, retarget_state
    filled, _ = fill_gaps(state)
    filtered = filter_state(filled, FILTER_V1)
    motion = retarget_state(av.rig, av.binding, filtered, allow_inferred=True, face_units=av.face_units)
    model = palm_model()
    if variant is None:
        comp = HT.compensate_palm(av.rig, motion, model, points=(1,))     # the first candidate: thumb base only
    else:
        comp = motion
        for sd in (("Right", "Left") if both_hands else (side,)):
            comp = HT.compensate_hand(av.rig, comp, model, bone_ratios(), side=sd, **VARIANTS[variant])
    rig = av.hand_points(forward_kinematics(av.rig, motion.local_rotations), side)
    rig_c = av.hand_points(forward_kinematics(av.rig, comp.local_rotations), side)
    _, _, rh = rest_landmarks(av.rig)
    rest = rh[side][0][0]
    w = motion.canonical.world
    frame = w[f"{side}Hand"]
    l09 = np.linalg.norm(rest[9] - rest[0])
    offs = (model.predict(HT.features_from_canonical(motion.canonical, side)).reshape(len(frame), 4, 3)
            * (np.array([1., 1., -1.]) if side == "Left" else 1.))           # the mirrored model for a left hand
    hand = np.zeros_like(rig)
    hand[:, 0] = rig[:, 0]
    hand[:, 9] = rig[:, 0] + frame[:, :, 1] * l09
    for k, pnt in enumerate(HT.TARGET_POINTS):
        hand[:, pnt] = rig[:, 0] + np.einsum("tij,tj->ti", frame, offs[:, k]) * l09
    ratio = dict(zip(HT.BONES, bone_ratios())) if variant is not None else None
    for finger, chain in zip(("Thumb", "Index", "Middle", "Ring", "Pinky"), CHAINS):
        for seg, (a, b) in enumerate(zip(chain[:-1], chain[1:]), 1):
            j = f"{side}Hand{finger}{seg}"
            length = ratio[(a, b)] * l09 if ratio else np.linalg.norm(rest[b] - rest[a])
            hand[:, b] = hand[:, a] + (w[j] @ CANONICAL_REST[j]) * length
    unit = np.linalg.norm(hand[:, 9] - hand[:, 0], axis=-1)[:, None]

    def err(x):
        e = np.linalg.norm((x - x[:, :1]) - (hand - hand[:, :1]), axis=-1) / unit
        return {k: float(np.median(e[:, j])) for k, j in TIPS.items()} | dict(
            thumb_tip_p90=float(np.percentile(e[:, 4], 90)), all=float(np.median(e)))
    return dict(frames=len(rig), production=err(rig), compensated=err(rig_c))


def cache_states(store, index_keys: list[str], n: int, work: Path, only=None, salt: str = "hand-transfer-generated:",
                 exclude=()) -> list[tuple[str, Path, str]]:
    """``n`` word states from RC0 v4's word caches (first cache holding an entry wins), ranked by a salted hash;
    each downloaded and checked against its recorded SHA-256."""
    import hashlib as _h
    chosen = {}
    for key in index_keys:
        idx = json.loads(store.get(key))
        for e in idx["entries"]:
            if e["entry"] in chosen or not e.get("chosen"):
                continue
            pick = e["chosen"][max(e["chosen"], key=int)]   # numeric: best-of-16, not text-sorted "8" (I062)
            chosen[e["entry"]] = (pick["state_key"], pick["state_sha256"])
    words = sorted((w0 for w0 in chosen if w0 not in set(exclude)),
                   key=lambda w0: _h.sha256(f"{salt}{w0}".encode()).hexdigest())[:n]
    if only is not None:
        words = [w0 for w0 in only if w0 in chosen]
    out = []
    work.mkdir(parents=True, exist_ok=True)
    for w0 in words:
        key, sha = chosen[w0]
        blob = store.get(key)
        if _h.sha256(blob).hexdigest() != sha:
            raise SystemExit(f"ALERT {key}: SHA-256 differs from the cache index")
        path = work / (_h.sha256(w0.encode()).hexdigest()[:16] + ".npz")
        path.write_bytes(blob)
        out.append((w0, path, sha))
    return out


RC0_V4_CACHES = ("acquisition/2026-10-17-v1/youtube-asl-v1/round20/phase-a/cache-w14b-r10/index.json",
                 "acquisition/2026-10-17-v1/youtube-asl-v1/round20/phase-b/cache-w14b-gains-val1000-n16/index.json")


def cmd_generated(args) -> int:
    """Generated RC0 v4 states (and, for scale, real development states) through intended_vs_rig."""
    import hashlib as _h
    import fingerspelling_render_transfer as T
    from signtranslator.pose.multichannel import MultichannelMotion
    import fingerspelling_l1 as L1
    av, _ = _avatar()
    rows = {}
    if args.words:
        for word, path, sha in cache_states(L1.r2_store(), list(RC0_V4_CACHES), args.words, Path(args.work_dir)):
            state = MultichannelMotion.load(path, expected_sha256=sha)
            rows[word] = dict(sha256=sha, **intended_vs_rig(av, state, args.variant))
    else:
        for path in sorted(Path(args.states).glob("*/candidate-v4/avatar.state.npz")):
            sha = _h.sha256(path.read_bytes()).hexdigest()
            state = MultichannelMotion.load(path, expected_sha256=sha)
            rows[path.parent.parent.name] = dict(sha256=sha, **intended_vs_rig(av, state, args.variant))
    real = []
    T.configure("v2")
    sel = json.loads(T.SELECTION_FILE.read_text())["gate"][: args.real]
    c, names, d = T.corpus(Path(args.split_dir))
    for item in sel:
        e = T.find(c, names, item)
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        times = c.shards[e.shard].times(e.clip)
        state, _ = T.source_state(rec, pose, left, right, times, "real")
        real.append(intended_vs_rig(av, state, args.variant))

    def pool(rs, key, field):
        return float(np.median([r[key][field] for r in rs]))
    summary = {grp: {key: {f: pool(rs, key, f) for f in ("thumb", "index", "middle", "ring", "pinky", "thumb_tip_p90", "all")}
                     for key in ("production", "compensated")}
               for grp, rs in (("generated_rc0_v4", list(rows.values())), ("real_rt_v2_dev", real))}
    out = dict(generated=rows, real_clips=len(real), summary=summary, variant=args.variant or "thumb base (compensate_palm)",
               source="RC0 v4 word caches (candidate_v4.json words.caches), salted sample" if args.words else "RC0 v4 demo states",
               note="3D tip error of the rig hand against the hand the state's rotations describe on a MediaPipe-like palm "
                    "(palm model offsets, rig bone lengths), wrist -> middle-MCP units; real clips are development (rt-v2)")
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(summary))
    return 0


def cmd_ratios(args) -> int:
    """MediaPipe's median bone proportions on the fit (14 diagnostic) persons' present source-hand frames."""
    import fingerspelling_render_transfer as T
    from signtranslator.hand_transfer import compensation as HT
    from signtranslator.data_engineering import fingerspelling_features as FF
    persons = json.loads((ROOT / "reports" / "fingerspelling_render_transfer_persons_v2.json").read_text())["diagnostic"]
    T.configure("v2")
    c, names, d = T.corpus(Path(args.split_dir))
    hands, count = [], collections.Counter()
    for e in c.entries:
        if e.split != "train" or e.signer not in persons or count[e.signer] >= args.per_person:
            continue
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        cc = FF.canonical_v2(np.asarray(pose), np.asarray(left), np.asarray(right), rec["width"], rec["height"])
        raw = np.asarray(left if cc["slot"] == "left" else right)
        present = np.isfinite(raw).all(axis=(1, 2))
        if present.mean() < 0.85:
            continue
        try:
            local, _, _ = T.source_hand(rec, pose, left, right)
        except ValueError:
            continue
        hands.append(local[present])
        count[e.signer] += 1
    r = HT.bone_ratios(hands)
    av, rig_r = _avatar()
    RATIOS_FILE.write_text(json.dumps(dict(ratios=r.tolist(), bones=[list(b) for b in HT.BONES], rig_ratios=rig_r.tolist(),
                                           persons=len(count), clips=len(hands), fit_on="the 14 diagnostic persons"),
                                      indent=1) + "\n")
    print(json.dumps(dict(ratios=np.round(r, 3).tolist(), rig=np.round(rig_r, 3).tolist())))
    return 0


FORECAST = dict(t1_gain_lower=0.02, t2_ratio_upper=0.65, t3_min_crops=20, t3_powered_crops=100, t3_lower=-0.05,
                t4_letters="ANOMLI", t4_margin=0.05, thumb_merges=(("s", "a"), ("e", "n"), ("m", "n"), ("o", "n"), ("t", "a")),
                reps=2000, seed=0)


def forecast(rows: list[dict], fix: str, today: str = "S3", source: str = "S0", f: dict = FORECAST) -> dict:
    """T1-T4 (reports/hand_transfer_declared_test_draft.md) on per-crop readings, bootstraps over persons."""
    persons = sorted({r["person"] for r in rows})
    by = {p: [r for r in rows if r["person"] == p] for p in persons}
    rng = np.random.default_rng(f["seed"])
    draws = [rng.integers(0, len(persons), len(persons)) for _ in range(f["reps"])]

    def acc(rs, st, letter=None):
        rs = [r for r in rs if letter is None or r["letter"] == letter]
        return (sum(r["read"][st] == r["letter"] for r in rs), len(rs))

    def merges(rs, st):
        return sum(1 for r in rs for a, b in f["thumb_merges"] if r["letter"] == a and r["read"][st] == b)

    def boot(fn):
        vals = []
        for d in draws:
            rs = [r for k in d for r in by[persons[k]]]
            v = fn(rs)
            if v is not None:
                vals.append(v)
        return vals
    gain = lambda rs: (acc(rs, fix)[0] - acc(rs, today)[0]) / max(len(rs), 1)                # noqa: E731
    t1 = boot(gain)
    m0, m1 = merges(rows, today), merges(rows, fix)
    t2 = boot(lambda rs: merges(rs, fix) / merges(rs, today) if merges(rs, today) else None)
    t3 = {}
    for ch in "abcdefghijklmnopqrstuvwxyz":
        n = sum(r["letter"] == ch for r in rows)
        if n < f["t3_min_crops"]:
            continue

        def diff(rs, ch=ch):
            a1, n1 = acc(rs, fix, ch)
            a0, _ = acc(rs, today, ch)
            return (a1 - a0) / n1 if n1 else None
        vals = boot(diff)
        lo, hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
        powered = n >= f["t3_powered_crops"]
        # >= 100 crops: the fix must show it costs at most 0.05 (lower bound); 20-99 crops: fail only on CONFIDENT harm
        passed = lo >= f["t3_lower"] if powered else hi >= f["t3_lower"]
        t3[ch.upper()] = dict(n=n, diff=diff(rows), lower=lo, upper=hi, rule="lower bound" if powered else
                              "confident harm only", passed=passed)

    def precision(rs, st, ch):
        lab = [r for r in rs if r["read"][st] == ch]
        return sum(r["letter"] == ch for r in lab) / len(lab) if lab else None
    t4 = {}
    for ch in f["t4_letters"].lower():
        pf, ps = precision(rows, fix, ch), precision(rows, source, ch)
        t4[ch.upper()] = dict(render=pf, today=precision(rows, today, ch), source=ps,
                              gap_to_source=None if pf is None or ps is None else ps - pf,
                              within_margin=pf is not None and ps is not None and pf >= ps - f["t4_margin"])
    return dict(
        T1=dict(gain=gain(rows), lower=float(np.percentile(t1, 2.5)), passed=float(np.percentile(t1, 2.5)) >= f["t1_gain_lower"]),
        T2=dict(today=m0, fix=m1, ratio=m1 / m0 if m0 else None, upper=float(np.percentile(t2, 97.5)) if t2 else None,
                passed=bool(t2) and float(np.percentile(t2, 97.5)) <= f["t2_ratio_upper"]),
        T3=dict(letters=t3, passed=all(v["passed"] for v in t3.values()), failing=[k for k, v in t3.items() if not v["passed"]]),
        T4_report_only=dict(letters=t4, outside_margin=[k for k, v in t4.items() if not v["within_margin"]]),
        decision=dict(adopt=None))


def cmd_forecast(args) -> int:
    d = json.loads(Path(args.result).read_text())
    out = {}
    for grp in ("nonfit", "fit"):
        rows = [r for r in d["per_crop"] if r["group"] == grp]
        if rows:
            out[grp] = {st: forecast(rows, st) for st in args.stages.split(",")}
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    for grp, v in out.items():
        for st, r in v.items():
            print(grp, st, "T1", round(r["T1"]["gain"], 3), round(r["T1"]["lower"], 3), r["T1"]["passed"],
                  "| T2", r["T2"]["fix"], "/", r["T2"]["today"], r["T2"]["passed"], "| T3 fail", r["T3"]["failing"],
                  "| T4 (report) gap to source", {k: round(x["gap_to_source"], 2) for k, x in r["T4_report_only"]["letters"].items()
                                                  if x["gap_to_source"] is not None})
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("run")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--clips", type=int, default=100)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--stages", default="S0,S1,S2,S2t,S3,S3n,S3t")
    c.add_argument("--sets", default="v1,v2")
    c.add_argument("--second-reader", action="store_true")
    c.set_defaults(func=cmd_run)
    c = sub.add_parser("generated")
    c.add_argument("--states")
    c.add_argument("--words", type=int, default=0)
    c.add_argument("--work-dir")
    c.add_argument("--variant")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--real", type=int, default=40)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_generated)
    c = sub.add_parser("forecast")
    c.add_argument("--result", required=True)
    c.add_argument("--stages", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_forecast)
    c = sub.add_parser("ratios")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--per-person", type=int, default=40)
    c.set_defaults(func=cmd_ratios)
    c = sub.add_parser("fit")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--per-person", type=int, default=40)
    c.add_argument("--alpha", type=float, default=1.0)
    c.set_defaults(func=cmd_fit)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
