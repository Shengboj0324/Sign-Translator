"""Hand redesign prototype, DEVELOPMENT numbers only (docs/research/hand_redesign.md, design D1 and the D2 preview).

    hand_redesign_dev.py run --split-dir DIR --out reports/hand_redesign_dev.json [--clips 100] [--workers 4]
                             [--stages S0,S3,V4,TGT,A1,...] [--sets v1,v2,diag] [--second-reader]
    hand_redesign_dev.py fit2    --split-dir DIR   (-> reports/hand_redesign_palm_model_v2.json; fit persons only)
    hand_redesign_dev.py summary --result reports/hand_redesign_dev.json --out reports/hand_redesign_dev_summary.json

Per-crop results (person ids, readings) are archived in private R2 (training-runs/hand-transfer/redesign-dev-v1/);
only the summaries are committed.

The same material, crops and frozen v3 reader as ``hand_transfer_diag.py run`` (rt-v1/rt-v2 gate clips = the 60
NON-FIT persons; ``diag`` = the 14 FIT persons the palm model and bone ratios were fitted on), with these stages added
(right hand; no render; collision correction applied where the output is renderable):

- TGT  the state's target hand itself (palm-offset model + state directions + MediaPipe proportions), read directly:
       the ceiling of any rig that realises it;
- A1   D1 on today's rig (rotation only, renderable): soft anatomical limits, thumb placed at TGT's thumb, knuckle
       arch (ring/little metacarpals), fingers pulled to the direction copy;
- A1c  A1 + thumb-tip relations with the contact switch (pairs closer than 0.15 pulled to near-contact);
- AP   D2 preview: a rebuilt skeleton (thumb CMC at MediaPipe's median point 1, MediaPipe proportions) driven by the
       direction copy (no fit); APc: only the CMC moved; APm: only the proportions; APr: CMC moved and the joints
       redistributed inside today's mesh finger lengths;
- A2   AP + the A1 fit; A2c AP + the A1c fit; A2r APr + the A1 fit;
- S3m  today's joints and direction copy with the fingertips at the mesh's ends (the oracle's are 0.2 dm along the
       last bone): separates fingertip length from joint placement;
- round 2 (palm model on all 15 bone directions, ``fit2``): TGT2 its target hand; A1v2 D1 on today's rig towards
       it (renderable); APmf2 / A2v2 the proportions / rebuilt previews fitted to it; APmv2 proportions with only the
       finger prior (no thumb or arch term); TGT1 / APmf1 with the source's TRUE palm offsets (oracle);
- A1o / A2o  oracle upper bounds: the today / rebuilt skeleton fitted to the SOURCE landmarks (positions, thumb,
       relations with contact; not deployable: generated states carry no positions).
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import hand_transfer_diag as D  # noqa: E402

NEW = ("TGT", "A1", "A1c", "AP", "APc", "APm", "APr", "A2", "A2c", "A2r", "A1o", "A2o", "A1t", "A2t", "A2a", "APmt",
       "APmc", "APmf", "S3m", "TGT1", "TGT2", "A1v2", "APmf1", "APmf2", "APmv2", "A2v2",
       "APff2", "APff2i", "APmf2i", "APmf2w")
CONTACT = 0.15
_SKEL = {}
#: stage -> (skeleton, fit options or None for the direction copy, target "tgt" or "src")
PLAN = {"A1": ("rig", {}, "tgt"), "A1c": ("rig", dict(w_relation=0.5, contact=CONTACT), "tgt"),
        "AP": ("rebuilt", None, None), "APc": ("cmc", None, None), "APm": ("proportions", None, None),
        "APr": ("redistributed", None, None),
        "A2": ("rebuilt", {}, "tgt"), "A2c": ("rebuilt", dict(w_relation=0.5, contact=CONTACT), "tgt"),
        "A2r": ("redistributed", {}, "tgt"),
        "A1o": ("rig", dict(w_abs=1.0, w_relation=0.5, contact=CONTACT, w_prior_fingers=0.02), "src"),
        "A2o": ("rebuilt", dict(w_abs=1.0, w_relation=0.5, contact=CONTACT, w_prior_fingers=0.02), "src"),
        # ablations: thumb term only, arch term only, proportions-only skeleton with the thumb term / with contact
        "A1t": ("rig", dict(w_arch=0.0), "tgt"), "A2t": ("rebuilt", dict(w_arch=0.0), "tgt"),
        "A2a": ("rebuilt", dict(w_thumb=0.0), "tgt"), "APmt": ("proportions", dict(w_arch=0.0), "tgt"),
        "APmc": ("proportions", dict(w_thumb=0.0, w_arch=0.0, w_relation=0.5, contact=CONTACT), "tgt"),
        "APmf": ("proportions", {}, "tgt"),
        # today's joints with the fingertips where the mesh ends (separates tip length from joint placement)
        "S3m": ("meshtip", None, None),
        # round 2: the palm model on all bone directions (tgt2), and the source's true palm offsets (tgt1, oracle)
        "A1v2": ("rig", {}, "tgt2"), "APmf2": ("proportions", {}, "tgt2"), "APmf1": ("proportions", {}, "tgt1"),
        "APmv2": ("proportions", dict(w_arch=0.0, w_thumb=0.0, w_prior_thumb=0.02), "tgt2"),
        "A2v2": ("rebuilt", {}, "tgt2"),
        # round 3: rebuilt finger joints only (the rig's thumb), the index knuckle in the arch, a weaker thumb pull
        "APff2": ("fingers", {}, "tgt2"), "APff2i": ("fingers", dict(arch_index=True), "tgt2"),
        "APmf2i": ("proportions", dict(arch_index=True), "tgt2"), "APmf2w": ("proportions", dict(w_thumb=0.3), "tgt2")}
TARGET_STAGES = {"TGT": "tgt", "TGT1": "tgt1", "TGT2": "tgt2"}
#: Avatar v2 (the rebuilt hand rig, signtranslator.avatar_v2): stage -> fit options (None: direction copy).
V2_STAGES = {"V2D": None, "V2F": {}, "V2T": dict(w_thumb=0.0, w_thumb_rel=1.0),
             "V2TA": dict(w_thumb=0.5, w_thumb_rel=1.0), "V2TL": dict(w_thumb=0.0, w_thumb_rel=1.0, w_limit_anat=3.0),
             "V2FL": dict(w_limit_anat=3.0),
             # mesh-stretch variants of V2T (render_avatar_v2.FIT_VARIANTS d3p1 / d3p3 / d3lt)
             "V2Tp1": dict(w_thumb=0.0, w_thumb_rel=1.0, w_prior_thumb=0.1),
             "V2Tp3": dict(w_thumb=0.0, w_thumb_rel=1.0, w_prior_thumb=0.3),
             "V2TLt": dict(w_thumb=0.0, w_thumb_rel=1.0, w_limit_anat=3.0, limits="thumb"),
             "V2Tc": dict(w_thumb=0.0, w_thumb_rel=1.0, max_dev=0.8),
             "V2Tcl": dict(w_thumb=0.0, w_thumb_rel=1.0, max_dev=0.8, w_limit_anat=3.0, limits="thumb"),
             "V2Tm": dict(w_thumb=0.0, w_thumb_rel=1.0, thumb_rel_fixed_fingers=False)}
NEW = NEW + tuple(V2_STAGES)
_V2 = {}


def v2_avatar():
    """The v2 rig with its own retarget binding, collision field and oracle skeleton (built once per process)."""
    if not _V2:
        import avatar_v2_build as B
        from render_avatar import INTAKE
        from signtranslator.avatar_render.collision import build_field
        from signtranslator.avatar_render.makehuman_face import load_makehuman_face_units
        from signtranslator.avatar_render.makehuman_wardrobe import load_wardrobe
        from signtranslator.avatar_render.retarget import build_retarget_binding
        from signtranslator.avatar_v2.hand_rig import tip_lengths
        from signtranslator.hand_transfer import anatomical as A
        av, _ = D._avatar()
        rig, info = B.load_v2(av.rig)
        wardrobe = load_wardrobe(INTAKE / "makehuman-system-assets", rig)
        skel = A.HandSkeleton.from_rig(rig, "Right")
        skel.tip = tip_lengths(info, "Right")
        skel.description["tip"] = "v2 mesh fingertips"
        cal = json.loads(B.AXES_FILE.read_text())["joints"]
        limits = tuple((j, tuple(d["axis"]), d["ranges"]["flexion_lo"], d["ranges"]["flexion_hi"],
                        d["ranges"]["sideways_lo"], d["ranges"]["sideways_hi"]) for j, d in sorted(cal.items()))
        _V2.update(rig=rig, info=info, binding=build_retarget_binding(rig),
                   face_units=load_makehuman_face_units(INTAKE / "makehuman-face", rig),
                   field=build_field(rig, drawn=wardrobe.attachments), skel=skel, limits=limits,
                   thumb=B.thumb_model())
    return _V2


def skeletons(rig):
    if not _SKEL:
        from signtranslator.hand_transfer import anatomical as A
        cmc = np.asarray(json.loads(D.PALM_MODEL_FILE.read_text())["model"]["mean_target"])[:3]
        ratios = D.bone_ratios()
        _SKEL["rig"] = A.HandSkeleton.from_rig(rig, "Right")
        _SKEL["meshtip"] = A.HandSkeleton.from_rig(rig, "Right", tip="mesh")
        _SKEL["rebuilt"] = A.HandSkeleton.from_rig(rig, "Right", cmc=cmc, proportions="mediapipe", ratios=ratios)
        _SKEL["cmc"] = A.HandSkeleton.from_rig(rig, "Right", cmc=cmc)
        _SKEL["proportions"] = A.HandSkeleton.from_rig(rig, "Right", proportions="mediapipe", ratios=ratios)
        _SKEL["fingers"] = A.HandSkeleton.from_rig(rig, "Right", proportions="mediapipe-fingers", ratios=ratios)
        _SKEL["redistributed"] = A.HandSkeleton.from_rig(rig, "Right", cmc=cmc, proportions="redistributed",
                                                         ratios=ratios, mesh_tips=A.mesh_finger_lengths(rig))
    return _SKEL


def stage_hands(job: dict) -> dict:
    import fingerspelling_render_transfer as T
    from fingerspelling_render_transfer_diag import place
    from signtranslator.avatar_render.collision import apply_correction
    from signtranslator.avatar_render.motion_filter import FILTER_V1, fill_gaps, filter_state
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.avatar_render.retarget import retarget_state
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.hand_transfer import anatomical as A
    stages = job["stages"]
    old = [s for s in stages if s not in NEW]
    out = D.stage_hands(dict(job, stages=sorted(set(old) | {"S0"})))
    mine = [s for s in stages if s in NEW]
    if not mine:
        return out
    av, _ = D._avatar()
    sk = skeletons(av.rig)
    rec, pose, left, right, times = job["rec"], job["pose"], job["left"], job["right"], job["times"]
    w, h = rec["width"], rec["height"]
    cc = FF.canonical_v2(pose, left, right, w, h)
    src = np.asarray(left if cc["slot"] == "left" else right, dtype=np.float32)

    def placed(p3):
        return place(np.stack([p3[..., 0], -p3[..., 1]], -1), src, cc["mirrored"], w, h)
    state, _ = T.source_state(rec, pose, left, right, times, "diag")
    filled, _ = fill_gaps(state)
    motion = retarget_state(av.rig, av.binding, filter_state(filled, FILTER_V1), allow_inferred=True,
                            face_units=av.face_units)
    targets = dict(tgt=A.state_target_hand(motion.canonical, D.palm_model(), D.bone_ratios(), "Right"))
    tgt = targets["tgt"]
    if any(PLAN.get(st, (0, 0, ""))[2] == "tgt2" for st in mine) or "TGT2" in mine:
        targets["tgt2"] = A.state_target_hand(motion.canonical, palm_model_v2(), D.bone_ratios(), "Right")
    if {"A1o", "A2o", "TGT1"} & set(mine) or any(PLAN.get(st, (0, 0, ""))[2] == "tgt1" for st in mine):
        from signtranslator.hand_transfer.compensation import targets_from_points
        local, _, _ = T.source_hand(rec, pose, left, right)
        n = min(len(local), len(tgt))
        src_palm = np.full_like(tgt, np.nan)
        src_palm[:n] = A.to_palm(local[:n])
        true_offsets = np.full((len(tgt), 12), np.nan)
        true_offsets[:n] = targets_from_points(local[:n])
        targets["src"] = src_palm
        targets["tgt1"] = A.state_target_hand(motion.canonical, None, D.bone_ratios(), "Right", offsets=true_offsets)
    info = {}

    def rig_points(m):
        m, _ = apply_correction(av.rig, av.field, m)
        return av.hand_points(forward_kinematics(av.rig, m.local_rotations), "Right")
    for st in [x for x in mine if x not in V2_STAGES]:
        if st in TARGET_STAGES:
            g = forward_kinematics(av.rig, motion.local_rotations)
            wid = av.index["wrist.R"]
            frame = g[:, wid, :3, :3] @ sk["rig"].palm_rest
            hand = targets[TARGET_STAGES[st]]
            out[st] = placed(g[:, wid, None, :3, 3] + np.einsum("tij,tkj->tki", frame, hand) * sk["rig"].l09)
            continue
        skel_name, opts, which = PLAN[st]
        skel = sk[skel_name]
        target = np.full_like(tgt, np.nan) if opts is None else targets[which]
        m, pts, inf = A.fit_motion(av.rig, motion, target, skel=skel, options=A.FitOptions(**(opts or {})))
        out[st] = placed(rig_points(m) if skel.renderable else pts)
        info[st] = inf
    v2s = [st for st in mine if st in V2_STAGES]
    if v2s:
        from signtranslator.avatar_render.collision import apply_correction as correct
        from signtranslator.avatar_v2.thumb_targets import predict_relations
        v2 = v2_avatar()
        m2 = retarget_state(v2["rig"], v2["binding"], filter_state(filled, FILTER_V1), allow_inferred=True,
                            face_units=v2["face_units"])
        tgt2 = A.state_target_hand(m2.canonical, palm_model_v2(), D.bone_ratios(), "Right")
        relations = predict_relations(v2["thumb"], m2.canonical, "Right")
        ids = [v2["skel"].rig_index[n] for n in v2["skel"].names]

        def v2_points(m):
            m, _ = correct(v2["rig"], v2["field"], m)
            g = forward_kinematics(v2["rig"], m.local_rotations)
            gh = g[:, ids]
            return v2["skel"].points(gh[:, :, :3, :3], gh[:, :, :3, 3])
        for st in v2s:
            opts = V2_STAGES[st]
            if opts is None:
                out[st] = placed(v2_points(m2))
                continue
            o = dict(opts)
            if o.get("w_limit_anat"):
                o["limits"] = (tuple(x for x in v2["limits"] if x[0] in ("finger1-2", "finger1-3"))
                               if o.get("limits") == "thumb" else v2["limits"])
            m, _, inf = A.fit_motion(v2["rig"], m2, tgt2, skel=v2["skel"], options=A.FitOptions(**o),
                                     relations=relations if o.get("w_thumb_rel") else None)
            out[st] = placed(v2_points(m))
            info[st] = inf
    out["fit_info"] = info
    return out


PALM_V2_FILE = ROOT / "reports" / "hand_redesign_palm_model_v2.json"


def fit_hands(split_dir: Path, per_person: int = 40) -> dict:
    """The 14 FIT persons' source hands, gathered exactly as hand_transfer_diag.cmd_fit does (present frames of the
    spelling hand as render_transfer.source_hand builds it; at most ``per_person`` clips; presence >= 0.85)."""
    import fingerspelling_render_transfer as T
    from signtranslator.data_engineering import fingerspelling_features as FF
    split = ROOT / "reports" / "fingerspelling_render_transfer_persons_v2.json"
    persons = json.loads(split.read_text())["diagnostic"]
    T.configure("v2")
    c, _, _ = T.corpus(Path(split_dir))
    hands = {}
    for e in c.entries:
        if e.split != "train" or e.signer not in persons or len(hands.get(e.signer, [])) >= per_person:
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
    return hands


def cmd_fit2(args) -> int:
    """Select and fit a palm-offset model on ALL finger bone directions (palm_model_v2) on the FIT persons only:
    candidates are compared by R² on the held-out half of the fit persons (the V4 model's split: every other person),
    the winner is refitted on all fit persons. The 60 non-fit development persons are never used here."""
    from signtranslator.hand_transfer import compensation as HT
    from signtranslator.hand_transfer import palm_model_v2 as P2
    hands = fit_hands(Path(args.split_dir), args.per_person)
    ps = sorted(hands)
    half = set(ps[::2])
    fit_h = [h for p in ps if p in half for h in hands[p]]
    held = [h for p in ps if p not in half for h in hands[p]]
    table = {}
    v1 = HT.fit_palm_model(fit_h, alpha=1.0)
    x = np.concatenate([HT.features_from_points(h)[0] for h in held])
    y = np.concatenate([HT.targets_from_points(h) for h in held])
    ok = np.isfinite(x).all(1) & np.isfinite(y).all(1)
    r = 1 - ((y[ok] - v1.predict(x[ok])) ** 2).sum(0) / ((y[ok] - y[ok].mean(0)) ** 2).sum(0)
    table["v1 ridge (V4's)"] = dict(r2_per_target=r.round(3).tolist(), r2_mean=float(r.mean()))
    for alpha in (1., 10., 100., 1000.):
        table[f"quad-ridge alpha={alpha:g}"] = P2.r2(P2.fit_quad_ridge(fit_h, alpha), held)
    for k in (8, 16, 32, 64):
        table[f"knn k={k}"] = P2.r2(P2.fit_knn(fit_h, k), held)
    quad = {k: v for k, v in table.items() if k.startswith("quad")}
    best = max(quad, key=lambda k: quad[k]["r2_mean"])
    alpha = float(best.split("=")[1])
    model = P2.fit_quad_ridge([h for p in ps for h in hands[p]], alpha)
    out = dict(model=model.to_json(), model_sha256=model.sha256(), chosen=best, persons=len(ps),
               clips=sum(len(v) for v in hands.values()), frames=model.frames,
               fit_on="the 14 diagnostic (FIT) persons only (development); selection on the held-out half of them",
               selection=table, note="kNN rows are reported for comparison; only the quadratic ridge is stored (a "
                                     "kNN model would have to ship its training frames)")
    PALM_V2_FILE.write_text(json.dumps(out) + "\n")
    for k, v in table.items():
        print(f"{k:22s} mean R2 {v['r2_mean']:.3f}  point-1 x,y,z {v['r2_per_target'][:3]}")
    print("chosen", best, "sha", model.sha256()[:12])
    return 0


_PALM_V2 = None


def palm_model_v2():
    global _PALM_V2
    if _PALM_V2 is None:
        from signtranslator.hand_transfer.palm_model_v2 import QuadRidgeModel
        _PALM_V2 = QuadRidgeModel.from_json(json.loads(PALM_V2_FILE.read_text())["model"])
    return _PALM_V2


KEY_LETTERS = "AEIKLMNOPSTDYRUV"
CONFUSIONS = (("s", "a"), ("t", "a"), ("e", "n"), ("m", "n"), ("o", "n"), ("e", "o"), ("d", "l"), ("y", "i"),
              ("i", "y"), ("r", "u"), ("k", "v"), ("p", "k"), ("p", "g"), ("t", "s"), ("o", "c"))


def summarise(result: dict, candidates=("V4", "A1", "AP", "APr", "APm", "A2", "A2r", "APmf", "A1v2", "APmf2", "APmv2",
                                        "A2v2", "APmf1", "APff2", "APff2i", "APmf2i", "APmf2w", "V2D", "V2F", "V2T",
                                        "V2TA", "V2TL", "V2FL", "V2Tp1", "V2Tp3", "V2TLt",
                                        "V2Tc", "V2Tcl", "V2Tm"),
              today: str = "S3") -> dict:
    """Development summary: per group (fit / non-fit / all) accuracy and named confusions per stage, per-letter
    accuracy and precision for the key letters, which letters are read as L, and the adoption decision
    (``hand_transfer_test.decide``, unchanged) of each candidate against today and against V4 (DEVELOPMENT forecast
    only: development persons have few clips each, so these bounds are wide)."""
    import hand_transfer_test as HTT
    # Frozen v2 cannot read isolated-letter crops (never trained on isolated or held letters; v3 added them): it reads
    # the SOURCE at ~0.05 here, and at ~0.03 on the adoption test's own 12 Hz path. Its readings are dropped (V2 is
    # reported as not measured).
    crops = [{k: v for k, v in c.items() if k != "read_v2"} for c in result["per_crop"]]
    stages = list(crops[0]["read"])
    out = dict(stages=stages, groups={}, decisions={},
               note="DEVELOPMENT only. Second-reader (v2) readings are dropped: frozen v2 cannot read isolated-letter "
                    "crops (~0.03-0.05 on the source); V2 is not measured.")
    for grp in ("nonfit", "fit", "all"):
        sub = [c for c in crops if grp == "all" or c["group"] == grp]
        g = dict(crops=len(sub), persons=len({c["person"] for c in sub}), accuracy={}, accuracy_v2={}, confusions={},
                 letters={}, read_as_l={})
        for st in stages:
            g["accuracy"][st] = float(np.mean([c["read"][st] == c["letter"] for c in sub]))
            if all("read_v2" in c for c in sub):
                g["accuracy_v2"][st] = float(np.mean([c["read_v2"][st] == c["letter"] for c in sub]))
            g["confusions"][st] = {f"{a}->{b}": sum(c["letter"] == a and c["read"][st] == b for c in sub)
                                   for a, b in CONFUSIONS}
            g["read_as_l"][st] = dict(sorted(collections.Counter(c["letter"] for c in sub if c["read"][st] == "l"
                                                                 and c["letter"] != "l").items()))
            for ch in KEY_LETTERS.lower():
                mine = [c for c in sub if c["letter"] == ch]
                lab = [c for c in sub if c["read"][st] == ch]
                g["letters"].setdefault(ch.upper(), {"n": len(mine)})[st] = dict(
                    acc=None if not mine else round(float(np.mean([c["read"][st] == ch for c in mine])), 3),
                    precision=None if not lab else round(float(np.mean([c["letter"] == ch for c in lab])), 3))
        out["groups"][grp] = g
        if g["persons"] < 2:
            continue
        for cand in candidates:
            if cand not in stages:
                continue
            for base in (today, "V4"):
                if base == cand or base not in stages:
                    continue
                rows = [dict(person=c["person"], letter=c["letter"],
                             read=dict(fix=c["read"][cand], today=c["read"][base], source=c["read"]["S0"]),
                             **({"read_v2": dict(fix=c["read_v2"][cand], today=c["read_v2"][base])}
                                if "read_v2" in c else {})) for c in sub]
                d = HTT.decide(rows)
                out["decisions"].setdefault(grp, {})[f"{cand} vs {base}"] = dict(
                    adopt=d["adopt"], T1=dict(gain=d["T1"]["mean"], lower=d["T1"]["lower"], passed=d["T1"]["passed"]),
                    T2=dict(upper=d["T2"]["upper"], bound=d["T2"]["bound"], passed=d["T2"]["passed"]),
                    T3=dict(harm=d["T3"]["harm"], passed=d["T3"]["passed"],
                            worst={k: round(v["mean"], 3) for k, v in
                                   sorted(d["T3"]["letters"].items(), key=lambda kv: kv[1]["mean"])[:4]}),
                    V2=dict(upper=d["V2"].get("upper"), passed=d["V2"]["passed"]))
    return out


def cmd_summary(args) -> int:
    result = json.loads(Path(args.result).read_text())
    out = summarise(result)
    out["source"] = dict(result=args.result, crops=result["crops"], persons=result["persons"], groups=result["groups"])
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    for grp, g in out["groups"].items():
        print(grp, g["crops"], "crops", g["persons"], "persons")
        print("  " + "  ".join(f"{k} {v:.3f}" for k, v in g["accuracy"].items()))
    for grp, ds in out["decisions"].items():
        for k, d in ds.items():
            print(grp, k, "adopt" if d["adopt"] else "no", "T1 gain", f'{d["T1"]["gain"]:+.4f}', "lower",
                  f'{d["T1"]["lower"]:+.4f}', "T2", d["T2"]["passed"], "T3 harm", d["T3"]["harm"], "worst",
                  d["T3"]["worst"])
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("run")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--clips", type=int, default=100)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--stages", default="S0,S3,V4,TGT,A1,A1c,AP,APc,APm,APr,A2,A2c,A2r,APmt,APmf,A1o,A2o")
    c.add_argument("--sets", default="v1,v2,diag")
    c.add_argument("--second-reader", action="store_true")
    c = sub.add_parser("fit2")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--per-person", type=int, default=40)
    c = sub.add_parser("summary")
    c.add_argument("--result", required=True)
    c.add_argument("--out", required=True)
    args = p.parse_args(argv)
    if args.cmd == "summary":
        return cmd_summary(args)
    if args.cmd == "fit2":
        return cmd_fit2(args)
    D.stage_hands = stage_hands          # the diagnostic run's workers call this module's stage function
    return D.cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
