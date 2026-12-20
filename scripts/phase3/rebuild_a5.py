"""Rebuild one A5 draw's composed D20 forms locally (report only; R2 read-only, nothing written to the store; no reader runs).

Runs ``round15_compose_eval.run`` with the arm's own run line from runpod/fleet/comp_a5.sh (top10: BASE WORDS9 PREDICT
EXTRA + the extra cache; margin0: BASE WORDS9 PREDICT --comp-a-read), on CPU, captures every main and @predicted
composition from ``render_round20`` and stops before any reader loads (at the first ``motion_row`` of a real clip, which
comes after every form is rendered). Every clip is checked against the stored A5 shard: true-length and predicted wrist
speed (``compositional_baseline.motion_rows``, exact float equality), true-length frames, cores and gaps, predicted
frames. Any mismatch stops the script.

Writes (no pickle): <out>.npz with, for every clip with words, the @predicted form's v1-view points
(``keypoints2d.normalise(from_state(state), valid, y_down=False)``, float32) and validity, concatenated with offsets, and
the plan's frame labels; <out>.json with per-clip plans, the checks, and the wrist speed of the @predicted material
re-rendered at each lever-1 length model's frames (``render_round20``, the same call the run makes at predicted timing).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from common import DATA, OUT, REPO, sha

O = "acquisition/2026-10-17-v1/youtube-asl-v1"
A5 = f"{O}/round20/comp-a5"
R10 = f"{O}/round10-mixed-v1/manifest.json"; R10SHA = "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"
D20 = f"{O}/round20/d20.json"; D20SHA = "d311703b748821822f65f8e65c5e6bd81422d5e16231171f0ab1ea54e185dabe"
MODEL = "42389ca48d48ac9923843557d66cd3e98c0faf0d5df54a3d5752ddb41f4e6f21"
TOKENS = "reports/comp_a3_tokens.json"; TOKENSSHA = "c1105410ef8d502cfcf145768329fe1f72886106afdf83cd0474bfdd654cb776"
JOBFILE = "runpod/fleet/comp_a5.sh,runpod/fleet/comp_a5_chain.sh"
CACHE_DIR = DATA / "r2cache"
LEVER1_MODELS = ("M1_tokens_signer_balanced", "M4b_linear_4feat_signer_balanced", "M6_loglog_4feat_c04_only",
                 "REF_current_rescaled_by_D20_pooled_bias_NOT_DEPLOYABLE", "REF_true_length_NOT_DEPLOYABLE")


class Captured(Exception):
    pass


class ReadOnlyCachingStore:
    """R2, read-only: gets cached on local disk by key hash (content is SHA-checked by every caller that pins it)."""

    def __init__(self, inner):
        self.inner = inner

    def get(self, key, *a, **k):
        p = CACHE_DIR / hashlib.sha256(key.encode()).hexdigest()
        if p.exists():
            return p.read_bytes()
        b = self.inner.get(key, *a, **k)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(b)
        os.replace(tmp, p)
        return b

    def exists(self, key):
        return self.inner.exists(key)

    def put(self, *a, **k):
        raise RuntimeError("read-only: nothing is written to the store")


def argv_for(draw: int, arm: str, out_file: str) -> list[str]:
    def k(name):
        return f"{A5}/{name}"
    cache = k(f"draw{draw}-cache/attempt1/index.json")
    extra = k(f"draw{draw}-extra/attempt1/index.json")
    base = (f"run --mix-key {R10} --mix-sha256 {R10SHA} --sentences-key {D20} --sentences-sha256 {D20SHA} --clips 500 "
            f"--selection stage1 --timing sign-fitted --expect-model-sha256 {MODEL} --likelihood --device cpu --comp-a-job-file {JOBFILE}")
    words9 = (f"--variants core_crossfade --word-cache-key {cache} --word-cache-sha256 {sha(DATA / f'draw{draw}-cache__attempt1__index.json')} "
              f"--word-cache-n 16 --recognizer-run sign-recognizer-v2")
    predict = "--core-margin 0 --predicted-duration --expect-duration-model=-0.083,0.3691,18289"
    if arm == "margin0":
        tail = "--comp-a-read"
    else:
        tail = (f"--vocabulary-extra-file {TOKENS} --vocabulary-extra-sha256 {TOKENSSHA} --vocabulary-extra-top 10 "
                f"--word-cache-extra-key {extra} --word-cache-extra-sha256 {sha(DATA / f'draw{draw}-extra__attempt1__index.json')}")
    return f"{base} {words9} {predict} {tail} --output-file {out_file}".split()


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--draw", type=int, required=True)
    p.add_argument("--arm", choices=("top10", "margin0"), required=True)
    args = p.parse_args(argv)
    stem = OUT / f"rebuild-draw{args.draw}-{args.arm}"
    if Path(f"{stem}.json").exists():
        raise SystemExit(f"{stem}.json exists")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO)
    if sha(REPO / TOKENS) != TOKENSSHA:
        raise SystemExit(f"{TOKENS} differs from its pin")
    from signtranslator.data.text_motion_dataset import R2Store
    R2Store.put = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("read-only"))   # nothing is ever written to R2
    import train_text_to_motion as ttm
    real_make = ttm.make_store
    ttm.make_store = lambda spec: ReadOnlyCachingStore(real_make(spec)) if spec == "r2" else real_make(spec)
    import round15_compose_eval as ce
    import comp_a_lib
    cap = dict(forms={})
    real_render = ce.render_round20

    def render(a, material, job, secs, model, vocab, **kw):
        state, plan = real_render(a, material, job, secs, model, vocab, **kw)
        sid = kw.get("sample_id", "")
        if sid.startswith("round15-eval-core_crossfade:") or sid.startswith("round15-eval-core_crossfade@predicted:"):
            form, i = sid[len("round15-eval-"):].rsplit(":", 1)
            cap["forms"][(form, int(i))] = dict(state=state, plan=plan, material=material, job=job, secs=secs)
            cap["ctx"] = (a, model, vocab)
        return state, plan
    ce.render_round20 = render
    real_row = comp_a_lib.motion_row

    def row(state, plan=None, *rest):
        if plan is None:
            raise Captured()
        return real_row(state, plan, *rest)
    comp_a_lib.motion_row = row
    try:
        ce.main(argv_for(args.draw, args.arm, str(stem) + ".never-written.json"))
        raise SystemExit("the run ended without reaching the real clips' motion rows")
    except Captured:
        pass
    from compositional_baseline import motion_rows
    from signtranslator.data.keypoints2d import from_state, normalise
    from signtranslator.generation.composition_v2 import frame_labels
    from evaluate_text_to_motion import at_rate
    shard = sorted(json.loads((DATA / f"draw{args.draw}-attempt1-{args.arm}-shard0.json").read_text())["clips"], key=lambda c: c["clip"])
    ln = np.load(OUT / "lever1_lengths.npz")
    names = [str(n) for n in ln["names"]]
    a, model, vocab = cap["ctx"]
    rows, pts, val, lab, offs = [], [], [], [], [0]
    bad = []
    for c in shard:
        i = c["clip"]
        t, pr = cap["forms"].get(("core_crossfade", i)), cap["forms"].get(("core_crossfade@predicted", i))
        stored_pred = (c["plans"].get("core_crossfade") or {}).get("predicted")
        if t is None or pr is None:
            if stored_pred is not None:
                bad.append((i, "not rebuilt"))
            rows.append(dict(clip=i, empty=True))
            offs.append(offs[-1])
            continue
        wT = motion_rows([t["state"]], [t["state"]], 24.)[0]["wrist_speed"]
        wP = motion_rows([pr["state"]], [pr["state"]], 24.)[0]["wrist_speed"]
        st = c["plans"]["core_crossfade"]
        checks = dict(wrist_true=wT == c["motion"]["core_crossfade"]["wrist_speed"],
                      wrist_pred=wP == c["motion"]["core_crossfade@predicted"]["wrist_speed"],
                      frames_true=t["plan"]["frames"] == st["frames"],
                      cores_gaps_true=(list(t["plan"]["cores"]), list(t["plan"]["gaps"])) == (st["round20"]["cores"], st["round20"]["gaps"]),
                      frames_pred=pr["plan"]["frames"] == st["predicted"]["frames"])
        if not all(checks.values()):
            bad.append((i, checks))
        state = at_rate(pr["state"], 24.)
        points, valid = from_state(state)
        z = normalise(points, valid, y_down=False)
        labels = frame_labels(pr["plan"])
        assert len(labels) == len(z) == pr["plan"]["frames"], (len(labels), len(z), pr["plan"]["frames"])
        pts.append(z.astype(np.float32)); val.append(valid); lab.append(labels.astype(np.int16)); offs.append(offs[-1] + len(z))
        lever1 = {}
        for name, frames in zip(names, ln["frames"]):
            if name not in LEVER1_MODELS:
                continue
            f = int(frames[i])
            s2, p2 = real_render(a, pr["material"], pr["job"], f / 24., model, vocab, order=None,
                                 sample_id=f"round15-eval-core_crossfade@predicted:{i}", space=None)
            lever1[name] = dict(frames=p2["frames"], wrist=motion_rows([s2], [s2], 24.)[0]["wrist_speed"])
        rows.append(dict(clip=i, words=list(pr["job"]["words"]), plan_pred=dict(cores=list(pr["plan"]["cores"]), gaps=list(pr["plan"]["gaps"]),
                         lead=pr["plan"].get("lead", 0), trail=pr["plan"].get("trail", 0), frames=pr["plan"]["frames"]),
                         wrist_true=wT, wrist_pred=wP, lever1=lever1, checks=checks))
    if bad:
        raise SystemExit(f"{len(bad)} clips differ from the stored read: {bad[:3]}")
    np.savez(f"{stem}.npz", points=np.concatenate(pts), valid=np.concatenate(val), labels=np.concatenate(lab), offsets=np.array(offs))
    Path(f"{stem}.json").write_text(json.dumps(dict(draw=args.draw, arm=args.arm, argv=argv_for(args.draw, args.arm, "-"), rows=rows,
                                                    all_checks_pass=True, clips=len(rows)), default=float))
    print(f"{stem}.json", sha(f"{stem}.json")[:12], f"{stem}.npz", sha(f"{stem}.npz")[:12], "all checks pass", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
