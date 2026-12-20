"""Lever 1, step 3 (report only): text-only sentence-length models fitted on How2Sign TRAIN only (never D20, C20, the reserve,
test or c00), measured on D20. Then the projection of each model's D20 lengths through step 2's dose-response (likelihood
margin and linearised BLEU, sentence-clustered bootstrap), and each model's wrist speed by per-clip log-log interpolation
between the stored predicted and true-length wrist speeds (the rebuild script renders the chosen model's lengths exactly).

Features (deployable, text only): tokens (compositional.normalise, the current model's input), characters, stage-1
selected-entry count, and the sum of the selected entries' typical isolated seconds (training_vocabulary medians).
Train: how2sign-two-view-text-v1 partition train (c02 17,945 records, c04 344). Writes out/lever1_length.json and
out/lever1_lengths.npz (per D20 clip predicted frames per model).
"""
from __future__ import annotations

import json

import numpy as np

from common import DATA, OUT, sha, write_json

MANIFEST_SHA = "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"
D20_SHA = "d311703b748821822f65f8e65c5e6bd81422d5e16231171f0ab1ea54e185dabe"
H2S = "how2sign-two-view-text-v1"
FPS = 24.


def features(texts, vocab):
    from signtranslator.generation.compositional import normalise
    from round15_compose_eval import stage1_selection
    _, words = stage1_selection(texts, vocab)
    tok = np.array([len(normalise(t)) for t in texts], float)
    ch = np.array([len(t) for t in texts], float)
    ent = np.array([len(w) for w in words], float)
    nat = np.array([sum(vocab[x] for x in w) for w in words], float)
    return dict(tokens=tok, chars=ch, entries=ent, native_seconds=nat)


def design(f, cols, log=False):
    X = [np.ones(len(f["tokens"]))]
    for c in cols:
        X.append(np.log1p(f[c]) if log else f[c])
    return np.stack(X, 1)


def fit(X, y, w=None):
    if w is not None:
        return np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    return np.linalg.lstsq(X, y, rcond=None)[0]


def measure(pred_s, true_s):
    pf = np.maximum(1, np.round(np.maximum(pred_s, .5) * FPS))      # as predicted_seconds' 0.5 s floor and the plan's rounding
    tf = true_s
    r = pf / tf
    return pf, dict(pooled_ratio=float(pf.sum() / tf.sum()), mean_per_clip_ratio=float(r.mean()), median_abs_log_ratio=float(np.median(np.abs(np.log(r)))),
                    mean_abs_log_ratio=float(np.mean(np.abs(np.log(r)))), mean_log_ratio=float(np.mean(np.log(r))), share_longer=float(np.mean(r > 1)))


def main():
    from signtranslator.generation.compositional import isolated_corpora, training_vocabulary
    from signtranslator.generation.composition_v2 import fit_duration_model, predicted_seconds
    if sha(DATA / "round10-mixed-v1__manifest.json") != MANIFEST_SHA or sha(DATA / "round20__d20.json") != D20_SHA:
        raise SystemExit("manifest or D20 differs from its pin")
    manifest = json.loads((DATA / "round10-mixed-v1__manifest.json").read_text())
    d20 = json.loads((DATA / "round20__d20.json").read_text())
    vocab = training_vocabulary(manifest, isolated_corpora(manifest))
    train = [r for r in manifest["records"] if r.get("corpus") == H2S and r.get("partition") == "train" and r.get("text")
             and (r.get("continuous") or {}).get("seconds")]
    assert all(r["signer_component"] in ("c02", "c04") for r in train)
    y = np.array([float(r["continuous"]["seconds"]) for r in train])
    grp = np.array([r["signer_component"] for r in train])
    ftr = features([r["text"] for r in train], vocab)
    bal = np.where(grp == "c02", 1. / (grp == "c02").sum(), 1. / (grp == "c04").sum())
    bal = bal / bal.mean()
    # D20: order and true frames from the stored A5 top10 draw 1 shard (frames_reference = the reference at 24 fps)
    shard = json.loads((DATA / "draw1-attempt1-top10-shard0.json").read_text())
    clips = sorted(shard["clips"], key=lambda c: c["clip"])
    by_sign = {r["sign"]: r for r in d20["records"]}
    texts = shard["texts"]
    assert [by_sign[c["sign"]]["text"] for c in clips] == texts
    true_f = np.array([c["frames_reference"] for c in clips], float)
    stored_pred = np.array([(c["plans"].get("core_crossfade") or {}).get("predicted", {}).get("frames", np.nan) for c in clips], float)
    signer = np.array([by_sign[c["sign"]]["signer_component"] for c in clips])
    fd = features(texts, vocab)
    dur = fit_duration_model(manifest)
    assert (dur["intercept"], dur["slope"], dur["records"]) == (-.083, .3691, 18289), dur
    out = dict(train=dict(records=len(train), c02=int((grp == "c02").sum()), c04=int((grp == "c04").sum()),
                          seconds_per_token=dict(c02=float(y[grp == "c02"].sum() / ftr["tokens"][grp == "c02"].sum()),
                                                 c04=float(y[grp == "c04"].sum() / ftr["tokens"][grp == "c04"].sum()))),
               d20=dict(clips=len(clips), signers={s: int((signer == s).sum()) for s in sorted(set(signer))},
                        seconds_per_token={s: float(true_f[signer == s].sum() / FPS / fd["tokens"][signer == s].sum()) for s in sorted(set(signer))}),
               current_model=dur, models={})
    preds = {}
    # M0: the current model (reproduces the stored predicted frames)
    p0 = np.array([predicted_seconds(dur, t) for t in texts])
    pf0, m0 = measure(p0, true_f)
    has = np.isfinite(stored_pred)
    out["current_model_reproduces_stored_frames"] = bool(np.array_equal(pf0[has], stored_pred[has]))
    preds["M0_current_tokens_c02dominated"] = p0
    # global scale fitted on TRAIN (sum true / sum predicted on train)
    p0tr = np.maximum(dur["intercept"] + dur["slope"] * ftr["tokens"], .5)
    scale_tr = y.sum() / p0tr.sum()
    preds["M0b_current_x_train_global_scale"] = p0 * scale_tr
    out["train_global_scale"] = float(scale_tr)
    specs = [("M1_tokens_signer_balanced", ["tokens"], False, bal),
             ("M2_tokens_c04_only", ["tokens"], False, (grp == "c04").astype(float)),
             ("M3_loglog_tokens", ["tokens"], True, None),
             ("M3b_loglog_tokens_signer_balanced", ["tokens"], True, bal),
             ("M4_linear_tokens_chars_entries_native", ["tokens", "chars", "entries", "native_seconds"], False, None),
             ("M4b_linear_4feat_signer_balanced", ["tokens", "chars", "entries", "native_seconds"], False, bal),
             ("M5_loglog_4feat", ["tokens", "chars", "entries", "native_seconds"], True, None),
             ("M5b_loglog_4feat_signer_balanced", ["tokens", "chars", "entries", "native_seconds"], True, bal),
             ("M6_loglog_4feat_c04_only", ["tokens", "chars", "entries", "native_seconds"], True, (grp == "c04").astype(float))]
    coefs = {}
    for name, cols, log, w in specs:
        X, Xd = design(ftr, cols, log), design(fd, cols, log)
        if log:
            b = fit(X, np.log(y), w)
            res = np.log(y) - X @ b
            ww = np.ones_like(y) if w is None else w
            smear = float(np.sum(ww * np.exp(res)) / ww.sum())          # mean-unbiased back-transform (train only)
            preds[name] = np.exp(Xd @ b) * smear
            coefs[name] = dict(cols=cols, log=True, coef=b.tolist(), smearing=smear)
        else:
            b = fit(X, y, w)
            preds[name] = Xd @ b
            coefs[name] = dict(cols=cols, log=False, coef=b.tolist())
    frames = {}
    for name, p in preds.items():
        pf, m = measure(p, true_f)
        m["per_signer_pooled_ratio"] = {s: float(pf[signer == s].sum() / true_f[signer == s].sum()) for s in sorted(set(signer))}
        out["models"][name] = dict(**m, **({"fit": coefs[name]} if name in coefs else {}))
        frames[name] = pf
    # NOT deployable, report-only references: the current model rescaled by D20's own pooled bias, and the true length
    frames["REF_current_rescaled_by_D20_pooled_bias_NOT_DEPLOYABLE"], m = measure(p0 / (pf0[has].sum() / true_f[has].sum()), true_f)
    out["models"]["REF_current_rescaled_by_D20_pooled_bias_NOT_DEPLOYABLE"] = m
    frames["REF_true_length_NOT_DEPLOYABLE"] = true_f.copy()
    out["models"]["REF_true_length_NOT_DEPLOYABLE"] = dict(pooled_ratio=1., mean_abs_log_ratio=0.)
    np.savez(OUT / "lever1_lengths.npz", names=np.array(list(frames)), frames=np.stack([frames[k] for k in frames]), true_frames=true_f, has_words=has)
    write_json("lever1_length.json", out)


if __name__ == "__main__":
    main()
