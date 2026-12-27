"""Part of the L1 v3 silence diagnosis (reports/fingerspelling_l1_v3_silence_diagnosis.md); paths point at the scratch work dir of 2026-12-27."""
"""Shortcut tests with v3 (epoch 106) on TRAINING-side material only: competition TRAIN-split positives, transformed;
How2Sign c02 / ASL Citizen TRAIN negatives as splice context. No gate, GX, FLEURS or G5 data is read by the model."""
import sys, json, io
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
from pathlib import Path
import numpy as np, torch
import fingerspelling_l1 as L1, fingerspelling_l1_v2 as V2, fingerspelling_l1_v3 as V3
from signtranslator.data_engineering import fingerspelling_features as FF, fsboard as FSB
from signtranslator.models import fingerspelling_ctc as M

store = L1.r2_store()
cfg = L1.load_config('configs/fingerspelling/l1_v3_draft.json')
d = V2.localise(cfg, Path(sys.argv[2]))
ck = torch.load(io.BytesIO(store.get("training-runs/fingerspelling-l1-v3/runs/l1v3-a/checkpoints/epoch-106.pt")), map_location="cpu", weights_only=False)
model = M.FingerspellingCTC(M.CTCConfig(**ck["config"])).eval(); model.load_state_dict(ck["model"])
comp = sorted(k for k in store.list("acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/cache-v1/aslfs2023/train/") if k.endswith(".npz"))
corpus = L1.Corpus([store.get(k) for k in comp[2:4]], {"train"}, d, stretch_max=1.3)      # TRAIN split only
rng = np.random.default_rng(0)
ents = [corpus.entries[i] for i in rng.choice(len(corpus.entries), size=200, replace=False)]
sets = V3.sets_manifest()
h2s = FSB.CachedShard.from_bytes(V3.load_set(store, "h2s_train_c02/swap", sets)[3])
aslc = FSB.CachedShard.from_bytes(V3.load_set(store, "aslc_train/swap", sets)[7])
aslc_whole = [i for i, r in enumerate(aslc.index["clips"]) if r["video_name"].split(":")[-2] == "whole"]


def px(a, w, h):
    return np.asarray(a, dtype=np.float64)[..., :2] * np.array([w, h])


def face(pose, w, h):
    c, f = FF.face_reference(FF._pixels(np.asarray(pose)[:, :9], w, h))
    return c[:2], f


def to_frame(arr, w0, h0, c0, f0, w, h, c, f):
    """Landmarks of another video re-expressed in this clip's frame, aligned on the face (nose centre, face width)."""
    out = np.array(arr, dtype=np.float32)
    p = px(out, w0, h0)
    q = (p - c0) / f0 * f + c
    out[..., 0], out[..., 1] = q[..., 0] / w, q[..., 1] / h
    return out


def other(shard, i, w, h, c, f, frames):
    rec, pose, left, right = shard.clip(i)
    w0, h0 = rec["width"], rec["height"]
    c0, f0 = face(pose, w0, h0)
    n = min(frames, len(pose))
    a = slice(0, n)
    return [to_frame(x[a], w0, h0, c0, f0, w, h, c, f) for x in (pose, left, right)]


def envelope(pose, left, right, w, h, c, f, seconds, fps, visible: bool, down=3.5):
    """Rest -> start and end -> rest: the first/last hand shape travels from/to a low rest position (wrist `down` face
    widths below the nose), the pose held; hand visible or absent."""
    n = int(seconds * fps)
    slot = FF.dominant_slot_v2(left, right)
    hand = left if slot == "left" else right
    has = np.flatnonzero(FF.present(hand))
    def leg(k, to_rest):
        hp = px(hand[k], w, h)
        rest = hp - hp[0] + np.array([hp[0, 0], c[1] + down * f])
        s = np.linspace(0, 1, n)[:, None, None]
        path = (hp * (1 - s) + rest * s) if to_rest else (rest * (1 - s) + hp * s)
        hh = np.repeat(hand[k:k + 1], n, axis=0).astype(np.float32)
        hh[..., 0], hh[..., 1] = path[..., 0] / w, path[..., 1] / h
        if not visible:
            hh[:] = np.nan
        p = np.repeat(pose[k:k + 1], n, axis=0)
        o = np.full_like(hh, np.nan)
        return (p, hh, o) if slot == "left" else (p, o, hh)
    a, b = leg(has[0], False), leg(has[-1], True)
    if slot == "left":
        return [np.concatenate([a[i], x, b[i]]) for i, x in enumerate((pose, left, right))]
    return [np.concatenate([a[i], x, b[i]]) for i, x in ((0, pose), (2, left), (1, right))][:1] + \
        [np.concatenate([a[1], left, b[1]]), np.concatenate([a[2], right, b[2]])]


def read(xs):
    return V3.read_features(model, xs, "cpu")


res = {}
def score(name, xs, refs):
    hyps = read(xs)
    lo = [L1.letters_only(h) for h in hyps]
    res[name] = dict(cer=M.cer([L1.letters_only(r) for r in refs], lo), letters_per_clip=float(np.mean([len(x) for x in lo])),
                     empty_share=float(np.mean([len(x) == 0 for x in lo])))
    print(name, json.dumps(res[name]), flush=True)

variants = {k: [] for k in ("T0_as_trained", "T1_wrist_down_1.4fw", "T2_24fps", "T3a_rest_envelope_hand_visible",
                            "T3b_rest_envelope_hand_absent", "T4_inside_how2sign_signing", "T5_between_aslc_lexical_clips",
                            "T6_all_frames_visible_interpolated")}
refs = []
for k, e in enumerate(ents):
    rec, pose, left, right, times = V3.clip_landmarks(corpus, e)
    w, h, fps = rec["width"], rec["height"], rec["fps"]
    c, f = face(pose, w, h)
    tt = F = None
    refs.append(e.prompt)
    variants["T0_as_trained"].append(V3.features_of(corpus, rec, pose, left, right, times))
    sh = [np.array(a) for a in (pose, left, right)]
    for a in sh[1:]:
        a[..., 1] += 1.4 * f / h
    variants["T1_wrist_down_1.4fw"].append(V3.features_of(corpus, rec, sh[0], sh[1], sh[2], times))
    keep = np.unique(np.round(np.arange(0, len(pose), 30 / 24)).astype(int)); keep = keep[keep < len(pose)]
    t24 = keep / 30.0
    variants["T2_24fps"].append(V3.features_of(corpus, dict(rec, fps=24.0), pose[keep], left[keep], right[keep], t24))
    for name, vis in (("T3a_rest_envelope_hand_visible", True), ("T3b_rest_envelope_hand_absent", False)):
        p2, l2, r2 = envelope(pose, left, right, w, h, c, f, 0.8, fps, vis)
        variants[name].append(V3.features_of(corpus, rec, p2, l2, r2, np.arange(len(p2)) / fps))
    a1 = other(h2s, (2 * k) % len(h2s.index["clips"]), w, h, c, f, 60)
    a2 = other(h2s, (2 * k + 1) % len(h2s.index["clips"]), w, h, c, f, 60)
    cat = [np.concatenate([a1[i], x, a2[i]]) for i, x in enumerate((pose, left, right))]
    variants["T4_inside_how2sign_signing"].append(V3.features_of(corpus, rec, *cat, np.arange(len(cat[0])) / fps))
    b1 = other(aslc, aslc_whole[(2 * k) % len(aslc_whole)], w, h, c, f, 90)
    b2 = other(aslc, aslc_whole[(2 * k + 1) % len(aslc_whole)], w, h, c, f, 90)
    cat = [np.concatenate([b1[i], x, b2[i]]) for i, x in enumerate((pose, left, right))]
    variants["T5_between_aslc_lexical_clips"].append(V3.features_of(corpus, rec, *cat, np.arange(len(cat[0])) / fps))
    # presence like clean video: fill missing spelling-hand frames by linear interpolation of neighbours
    hand_name = FF.dominant_slot_v2(left, right)
    hh = np.array(left if hand_name == "left" else right)
    ok = FF.present(hh)
    if ok.sum() >= 2:
        idx = np.arange(len(hh)); good = np.flatnonzero(ok)
        for j in range(hh.shape[1]):
            for q in range(3):
                hh[:, j, q] = np.interp(idx, good, hh[good, j, q])
    l3, r3 = (hh, right) if hand_name == "left" else (left, hh)
    variants["T6_all_frames_visible_interpolated"].append(V3.features_of(corpus, rec, pose, l3, r3, times))
for name, xs in variants.items():
    score(name, xs, refs)
json.dump(res, open(sys.argv[1], "w"), indent=1)
