"""Clean retrain stage 2: the stop/go read of the clean prior P0 against W14b (reports/clean_retrain_stage2_rule.md,
declared 2027-01-02 05:25 UTC; sections 2-5 and 7). Evaluation only: nothing trains, and no instrument chooses a word (one sample per entry per
draw). Every key under ``--prefix`` is written once.

Phases (one pod each; ``runpod/fleet/clean_prior_s2_read.sh``):
- ``entries``  text only: S (``clean_s2_pt5.draw_s``, pinned ``8eb2635c…``), each caption's shared R+P+L words and T*
  frames under the clean bundle (``EMPTY_DENSITY`` 1.1818), the empty captions, the W read's entries (r-clean entries
  with a recogniser-v2 label) and their copy references (clean-mix ASLLVD / RIT train clips).
- ``references ARM``  each reference clip's copy features, real and round-tripped through the arm's own tokenizer
  (pre-gain), for W2's per-arm thresholds.
- ``words ARM SHARD``  the W read: 16 samples per entry (sample j's seed ``draw_seed(entry, 325 + j)``); per sample v2's
  rank of the entry's label (post-gain state), copy features (pre-gain), face and blink activity (post-gain).
- ``sentences DRAW``  one sample per needed entry per arm (seed ``draw_seed(entry, DRAW)``, DRAW in 301-324), both arms
  composed in the shared form, read by ``timed_vocab_read.read_subsets`` (v1 hypothesis, own / deranged / blank
  likelihood, v2 recall own and next, the six span readings); the canary first.
- ``verdict``  every condition of the rule (``conditions``) and the outcome (``decide``), with the void checks.

``--smoke`` runs a phase on a handful of items, with ``--c-key`` free to name any rvq prior (no P0 exists yet), under a
``smoke/`` prefix; a smoke verdict is marked and decides nothing.
"""
from __future__ import annotations

import argparse
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "transitions"), str(ROOT / "scripts" / "wrist_comp")]

PROBE = "clean-prior-s2-read"
RULE = ROOT / "reports" / "clean_retrain_stage2_rule.md"
PREFIX = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/clean-prior-s2"
S_DRAWS = tuple(range(301, 325))          # K = 24 (the declared rule, section 2)
W_DRAWS = tuple(range(325, 341))          # the W read's 16 samples
S_SHA256 = "8eb2635c45f9366c268f66ea321c13c82f851ace2fe386ba5bd90541f37f0df2"
S_CAPTIONS = 1223
FPS = 24.
GUIDANCE = 1.5
TEMPERATURE = {"body": 1.1, "left_hand": 1.1, "right_hand": 1.1, "face": 1.0}
W14B = ("training-runs/tokens-rvq-d0b-prior-r14b-w14b/checkpoints/step-00030000.pt",
        "0a689471fc6ea90277ba29fd96650119e404da6ccc63907978b9e3edaa71e563")
W14B_MIX = "710a3941dce4abf099a336705203a719f441c8cac5847b0e59ed7679d515eb7d"
D2_GAINS = {"body": 1.1664, "left_hand": 1.2782, "right_hand": 1.2674}                 # 1437b965…
TC_PRIME = ("training-runs/tokens-rvq-clean-s1b-d2c/checkpoints/step-00002000.pt",
            "1e0b9e6b243ebacd49d52ebf882270606a27a1094341246613b368097a326f94")
REFITS = ROOT / "configs" / "clean_s2" / "refits_v1.json"
CLEAN_MODEL = "31d7e8fb02c3e3bbdbb8174af668efc3c025f9d5db2b1c0f18f5f496ff738ed2"
C_RUN = "tokens-rvq-clean-s2-p0-f12"                 # rule section 6: C is leg 2's last checkpoint, step 21000
C_KEY = f"training-runs/{C_RUN}/checkpoints/step-00021000.pt"
L1_INIT = "training-runs/tokens-rvq-clean-s2-p0-l11c/checkpoints/step-00020000.pt"
R_CLEAN_SHA = "770286eac0ce51647df2b3d1a2f2fa11868a31c6e53571641b5ce413d2b11717"
CODE_FILES = ("scripts/clean_prior_s2_read.py", "scripts/clean_s2_pt9.py", "scripts/clean_s2_refits.py", "scripts/clean_s2_pt5.py",
              "scripts/wrist_comp/engine.py", "scripts/timed_vocab_read.py", "signtranslator/eval/copy_share.py",
              "signtranslator/eval/nonmanual_activity.py", "configs/clean_s2/refits_v1.json", "reports/clean_retrain_stage2_rule.md")
CANARY_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/stacked-read/caches/draw217/index.json"
CANARY_TOL = 1e-3
ARMS = ("C", "W")
WORD_SAMPLES = 16

# ---- the rule's limits (section 4; every bound one-sided 97.5%) -------------------------------------------------------
LEVEL = .025
NI_MARGIN = -.024          # P, G3 paired
BLEU_FLOOR = -.50          # G1
SPOT_FLOOR = -.02          # G2
W1_FLOOR = -.05
W2_LIMIT = .05
N_LIMIT = 1.4
MISSING_ALL = .01          # void above 1% of non-empty caption-draws missing in either arm
MISSING_DRAW = .05         # void above 5% in any one draw
SPAN = {"raw": {"pooled": (.85933, 1.54568), "left": (.90985, 1.61506), "right": (.79564, 1.60822)},
        "3hz": {"pooled": (.72822, 1.36361), "left": (.77157, 1.39871), "right": (.67013, 1.28867)}}
BOOT = 10_000


# ---- generators ------------------------------------------------------------------------------------------------------

def code_digest() -> str:
    """SHA-256 over the read's own code and pinned inputs (``CODE_FILES``), recorded in every output."""
    h = hashlib.sha256()
    for rel in CODE_FILES:
        h.update(rel.encode()); h.update(hashlib.sha256((ROOT / rel).read_bytes()).digest())
    return h.hexdigest()


def c_run_checks(store, key: str) -> dict:
    """The rule's section-5 pins on C outside a smoke: the key is leg 2's step 21000, and its run.json carries a
    release-clean block over T-c′ on the clean mix, initialised from leg 1's step 20000."""
    import clean_s2_refits as R
    run = json.loads(store.get(f"training-runs/{C_RUN}/run.json"))
    rel = run.get("release") or {}
    out = dict(key_is_leg2_step21000=key == C_KEY, release_clean=bool(rel.get("release_clean")),
               tokenizer_is_t_c_prime=(rel.get("tokenizer") or {}).get("sha256") == TC_PRIME[1],
               manifest_is_clean_mix=run.get("manifest_sha256") == R.CLEAN_MIX[1],
               init_is_leg1_step20000=(rel.get("init") or {}).get("key") == L1_INIT,
               steps_21000=(run.get("args") or {}).get("steps") == 21000)
    out["passes"] = all(out.values())
    return out


def refit_gains() -> dict:
    cfg = json.loads(REFITS.read_text())
    g = cfg["decoder_gains"]
    if g["tokenizer_sha256"] != TC_PRIME[1]:
        raise SystemExit("the refitted gains are not T-c′'s")
    return dict(g["gains"])


def load_arm(store, arm: str, args, device: str):
    """(sample, gains, post) of one arm. W: W14b with d2's accepted gains (checked). C: ``--c-key`` with T-c′'s refitted
    gains (``configs/clean_s2/refits_v1.json``) applied explicitly; outside a smoke its embedded tokenizer must be T-c′
    and its manifest the clean mix."""
    from evaluate_text_to_motion import load_generator
    from exposure_diagnostic import make_post
    import clean_s2_refits as R
    if arm == "W":
        key, sha, mix = W14B[0], W14B[1], W14B_MIX
    else:
        key, sha, mix = args.c_key, args.c_sha256, (args.c_mix_sha256 or R.CLEAN_MIX[1])
    payload = store.get(key)
    if hashlib.sha256(payload).hexdigest() != sha:
        raise SystemExit(f"arm {arm}: {key} is not {sha[:8]}")
    if arm == "C" and not args.smoke:
        import io
        import torch
        saved = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)
        if saved.get("tokenizer_sha256") != TC_PRIME[1] or saved.get("manifest_sha256") != R.CLEAN_MIX[1]:
            raise SystemExit("arm C is not a prior over T-c′ on the clean mix")
        checks = c_run_checks(store, key)
        if not checks["passes"]:
            raise SystemExit(f"arm C fails the rule's pins: {checks}")
    # C's tokenizer (T-c′) has no accepted-gains file by design: load it as is (nothing applied), then post-process with
    # the refitted gains explicitly; W loads d2's accepted gains
    _, _, sample = load_generator(store, key, mix, device, temperature=TEMPERATURE, decoder_gains=True)
    if arm == "C" and sample.decoder_gains:
        raise SystemExit("arm C's tokenizer has accepted gains: the rule applies the refitted gains only")
    gains = dict(sample.decoder_gains or {}) if arm == "W" else refit_gains()
    if arm == "W" and {k: round(float(v), 4) for k, v in gains.items()} != D2_GAINS:
        raise SystemExit("arm W's gains are not d2's accepted 1437b965")
    return sample, gains, make_post(gains)


def word_sample(sample, post, entry: str, seconds: float, seed: int):
    """(post-gain state, pre-gain state) of one word, as ``round20_word_cache`` generates a sample."""
    from signtranslator.generation.motion_rvq import generate_rvq_motion
    from signtranslator.pose.resample import resample_motion
    raw, _ = generate_rvq_motion(sample.prior, sample.tokenizer, [entry], fps=FPS, durations=[seconds], guidance=GUIDANCE,
                                 temperature=TEMPERATURE, seed=seed, return_codes=True)
    pre = resample_motion(raw[0], FPS)
    return post(pre), pre


def canary(store, sample, post) -> dict:
    """W's generator regenerates the first stored draw-217 sample within ``CANARY_TOL`` (relative L2 of body and hands)."""
    from evaluate_text_to_motion import load_state
    import clean_s2_pt10 as P10
    row = json.loads(store.get(CANARY_KEY))["entries"][0]
    c = row["chosen"]["16"]
    mine, _ = word_sample(sample, post, row["entry"], float(row["seconds"]), int(c["seed"]))
    d = P10.relative_l2(mine, load_state(store, c["state_key"], c["state_sha256"]))
    return dict(entry=row["entry"], relative_l2=d, passes=bool(d <= CANARY_TOL))


# ---- the entries phase -------------------------------------------------------------------------------------------------

def clean_bundle(store, work_dir: Path):
    """(b, res) of the rule's shared form: RC0 v6's views with r-clean, the clean stage-2 model and fractions."""
    import scripts.rc_translate as rc
    import round15_stage2_fit as fit
    import clean_s2_refits as R
    import clean_s2_pt9 as P9
    from rc0_candidate_v5_check import bundle_v5
    config, bundle, _, rstore = bundle_v5(work_dir)
    b, res = rc.read_views(bundle)
    clean = R.manifest_at(store, *R.CLEAN_MIX)
    r_clean = R.clean_vocabulary(clean)
    model, _ = R.fit_model_clean(store, *R.CLEAN_MIX)
    if model["sha256"] != CLEAN_MODEL:
        raise SystemExit(f"the clean stage-2 model is {model['sha256']}")
    bc, rcl = P9.clean_views(b, res, r_clean, model, fit.sign_fractions(clean, r_clean))
    return config, bc, rcl, r_clean, clean, rstore


def run_entries(args) -> int:
    from signtranslator.data.text_motion_dataset import R2Store
    import clean_s2_refits as R
    import clean_s2_pt5 as P5
    import clean_s2_pt9 as P9
    import validate_sign_recognizer as vsr
    from round20_lib import entry_label
    store = R2Store(os.environ)
    config, bc, rcl, r_clean, clean, rstore = clean_bundle(store, args.work_dir)
    chosen, counts = P5.draw_s(store, P5.clean_texts(clean))
    payload = json.dumps([dict(id=f"openasl-{r['vid']}", text=r["raw-text"], video=r["yid"]) for r in chosen], sort_keys=True).encode()
    if hashlib.sha256(payload).hexdigest() != S_SHA256 or len(chosen) != S_CAPTIONS:
        raise SystemExit("S is not the pinned 1,223 captions")
    if args.smoke:
        chosen = chosen[:args.smoke]
    with R.clean_empty_density():
        plans = [P9.form_frames(r["raw-text"], rcl, bc) for r in chosen]
    _, labels, _ = vsr.load_model(rstore, "sign-recognizer-v2", "cpu")
    w_entries = sorted(e for e in r_clean if entry_label(e, labels))
    if args.smoke:
        w_entries = w_entries[:args.smoke]
    from signtranslator.generation.compositional import normalise
    refs = [dict(sign=r["sign"], corpus=r["corpus"], entry=" ".join(normalise(r["text"])), state_key=r["continuous"]["state_key"],
                 state_sha256=r["continuous"]["state_sha256"])
            for r in clean["records"] if r.get("corpus") in R.CLEAN_CORPORA and r.get("partition") == "train" and r.get("text")]
    refs = [x for x in refs if x["entry"] in set(w_entries)]
    out = dict(kind=f"{PROBE}-entries", smoke=bool(args.smoke), s_sha256=S_SHA256, empty_density=R.CLEAN_EMPTY_DENSITY,
               clean_model=CLEAN_MODEL, r_clean=r_clean,
               sentences=[dict(id=f"openasl-{r['vid']}", text=r["raw-text"], video=r["yid"], words=w, frames=f, empty=not w)
                          for r, (w, f) in zip(chosen, plans)],
               w_entries=w_entries, references=refs, counts=counts)
    put_once(store, f"{args.prefix}/inputs/entries.json", json.dumps(out, sort_keys=True).encode())
    print(json.dumps(dict(sentences=len(chosen), empty=sum(not w for w, _ in plans), w_entries=len(w_entries), references=len(refs))))
    return 0


def provenance(args) -> dict:
    """What every output records: C's key and SHA-256 (None in a W-only phase) and the code digest."""
    return dict(c_key=getattr(args, "c_key", None), c_sha256=getattr(args, "c_sha256", None), code_digest=code_digest())


def put_once(store, key: str, payload: bytes) -> str:
    if store.exists(key):
        raise SystemExit(f"{key} exists (write-once)")
    store.put(key, payload)
    if hashlib.sha256(store.get(key)).hexdigest() != hashlib.sha256(payload).hexdigest():
        raise SystemExit(f"{key} does not read back")
    return hashlib.sha256(payload).hexdigest()


def load_entries(store, prefix: str) -> dict:
    return json.loads(store.get(f"{prefix}/inputs/entries.json"))


# ---- references and the W read -----------------------------------------------------------------------------------------

def run_references(args) -> int:
    import torch
    from signtranslator.data.text_motion_dataset import R2Store
    from evaluate_text_to_motion import at_rate, load_state
    from tokenizer_recognisability_check import round_trip
    from signtranslator.eval import copy_share as CS
    store = R2Store(os.environ)
    ent = load_entries(store, args.prefix)
    sample, _, _ = load_arm(store, args.arm, args, args.device)
    tok = sample.tokenizer.to("cpu").eval()                  # round trips on CPU tensors (round_trip builds them on CPU)
    rows = {}
    with torch.no_grad():
        for r in ent["references"]:
            state = at_rate(load_state(store, r["state_key"], r["state_sha256"]), FPS)
            rt = round_trip(tok, tok.config.motion, state, FPS)
            rows[r["sign"]] = dict(real=CS.copy_features(state).round(5).tolist(), rt=CS.copy_features(rt).round(5).tolist())
    put_once(store, f"{args.prefix}/references/{args.arm}.json", json.dumps(dict(arm=args.arm, rows=rows, **provenance(args))).encode())
    return 0


def run_words(args) -> int:
    from signtranslator.data.text_motion_dataset import R2Store
    from signtranslator.eval import copy_share as CS
    from signtranslator.eval import nonmanual_activity as N
    from evaluate_text_to_motion import at_rate
    from round20_lib import draw_seed, entry_label
    import torch
    import validate_sign_recognizer as vsr
    store = R2Store(os.environ)
    ent = load_entries(store, args.prefix)
    sample, gains_of, post = load_arm(store, args.arm, args, args.device)
    recogniser, labels, _ = vsr.load_model(store, "sign-recognizer-v2", args.device)
    index = {g: k for k, g in enumerate(labels)}
    mine = [e for k, e in enumerate(ent["w_entries"]) if k % args.shards == args.shard]
    n = 2 if args.smoke else WORD_SAMPLES
    rows = []
    for e in mine:
        label = entry_label(e, labels)
        out = dict(entry=e, ranks=[], features=[], face_rms=[], blink_rate=[])
        for j in range(n):
            st, pre = word_sample(sample, post, e, float(ent["r_clean"][e]), draw_seed(e, W_DRAWS[j]))
            lp = torch.log_softmax(vsr.logits_of(recogniser, [at_rate(st, FPS)], args.device)[0].double(), 0)
            out["ranks"].append(int((lp > lp[index[label]]).sum()) + 1)
            out["features"].append(CS.copy_features(pre).round(5).tolist())
            act = N.state_activity(st, FPS)
            out["face_rms"].append(act["face_rms"]); out["blink_rate"].append(act["blink_rate"])
        rows.append(out)
    put_once(store, f"{args.prefix}/words/{args.arm}/shard-{args.shard}-of-{args.shards}.json",
             json.dumps(dict(arm=args.arm, shard=args.shard, shards=args.shards, rows=rows, smoke=bool(args.smoke),
                             gains=gains_of, **provenance(args))).encode())
    return 0


# ---- the sentence read --------------------------------------------------------------------------------------------------

def run_sentences(args) -> int:
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    from signtranslator.data.text_motion_dataset import R2Store
    from signtranslator.generation.composition_v2 import finger_filter_state
    import engine as E
    import stacked_read as S
    import timed_vocab_read as TV
    import clean_s2_pt9 as P9
    from s2_lib import load_manifest_at
    from d20_plan import EVAL_MIX, EVAL_MIX_SHA
    from round20_lib import draw_seed
    if args.draw not in S_DRAWS and not args.smoke:
        raise SystemExit(f"draw {args.draw} is not one of S's draws 301-324")
    store = R2Store(os.environ)
    ent = load_entries(store, args.prefix)
    config, bc, rcl, _, _, rstore = clean_bundle(store, args.work_dir)
    hz, order = config["finger_filter"]["hz"], config["finger_filter"]["order"]
    gens = {a: load_arm(store, a, args, args.device) for a in ARMS}
    can = canary(store, gens["W"][0], gens["W"][2])
    if not can["passes"]:
        raise SystemExit(f"CANARY FAILED: {can}")
    sents = ent["sentences"]
    todo = [i for i, s in enumerate(sents) if not s["empty"]]
    needed = sorted({w for i in todo for w in sents[i]["words"]})
    states = {}
    for a, (sample, _, post) in gens.items():
        words = {e: word_sample(sample, post, e, float(ent["r_clean"][e]), draw_seed(e, args.draw))[0] for e in needed}
        comp = [None] * len(sents)
        for i in todo:
            s = sents[i]
            st, _ = E.compose_variant(bc, rcl, {e: words[e] for e in set(s["words"])}, s["words"], [None] * len(s["words"]),
                                      s["frames"], P9.FL01, margin=.1, sample_id=f"round15-eval-core_crossfade@predicted:{i}")
            comp[i] = finger_filter_state(st, hz, order=order)
        states[a] = comp
    template = S.blank_template(rstore, load_manifest_at(rstore, EVAL_MIX, EVAL_MIX_SHA))
    reads = TV.read_subsets(store, states, {a: todo for a in ARMS}, [s["text"] for s in sents], args.device, template)
    rows = [dict(i=i, id=s["id"], video=s["video"], empty=s["empty"], **{a: reads[a][i] for a in ARMS}) for i, s in enumerate(sents)]
    put_once(store, f"{args.prefix}/sentences/draw{args.draw}.json",
             json.dumps(dict(kind=f"{PROBE}-sentences", draw=args.draw, canary=can, rows=rows, smoke=bool(args.smoke),
                             gains={a: g for a, (_, g, _) in gens.items()}, **provenance(args))).encode())
    return 0


# ---- the conditions and the decision --------------------------------------------------------------------------------------

def t_lower(draw_means: np.ndarray, level: float = LEVEL) -> float:
    from scipy import stats
    K = len(draw_means)
    return float(draw_means.mean() - stats.t.ppf(1 - level, K - 1) * draw_means.std(ddof=1) / math.sqrt(K))


def matrix(shards: list[dict], arm: str, field, idx) -> np.ndarray:
    """(draws x captions) of ``field(reading)`` for ``arm`` on captions ``idx``; NaN where a reading is missing."""
    out = np.full((len(shards), len(idx)), np.nan)
    for k, sh in enumerate(shards):
        rows = sh["rows"]
        for j, i in enumerate(idx):
            r = rows[i].get(arm)
            v = None if r is None else field(r)
            out[k, j] = np.nan if v is None else float(v)
    return out


def both_bounds(D: np.ndarray, rs) -> dict:
    """The two-way percentile bootstrap (``modality_read.twoway``) and the t interval over draw means of a (K, S) array."""
    import modality_read as M
    tw = M.twoway(D, rs, level=LEVEL)
    dm = np.nanmean(D, axis=1)
    return dict(mean=float(np.nanmean(dm)), two_way_lower=float(tw["lower_adjusted"]), two_way_ci95=tw["ci95"],
                t_lower=t_lower(dm))


def single_arm_interval(M_: np.ndarray, rs) -> tuple[float, float]:
    import modality_read as Mr
    tw = Mr.twoway(M_, rs, level=LEVEL)
    return tuple(tw["ci95"])


def missing_share(shards: list[dict], idx) -> dict:
    """Per arm: the share of non-empty caption-draws without a reading, overall and in the worst draw; ``overall`` and
    ``worst_draw`` are the larger arm's (the rule: "in either arm")."""
    per = {}
    for a in ARMS:
        per_draw = [(sum(1 for i in idx if sh["rows"][i].get(a) is None or sh["rows"][i][a].get("own") is None) / len(idx))
                    if idx else 0. for sh in shards]
        per[a] = dict(overall=float(np.mean(per_draw)) if per_draw else 0., worst_draw=float(max(per_draw)) if per_draw else 0.)
    return dict(overall=max(v["overall"] for v in per.values()), worst_draw=max(v["worst_draw"] for v in per.values()), per_arm=per)


def both_present(shards: list[dict], idx) -> np.ndarray:
    """(draws x captions) True where both arms have a reading: every sentence condition leaves a caption-draw out for
    both arms when either lacks it (rule section 4)."""
    out = np.zeros((len(shards), len(idx)), bool)
    for k, sh in enumerate(shards):
        for j, i in enumerate(idx):
            out[k, j] = all(sh["rows"][i].get(a) is not None and sh["rows"][i][a].get("own") is not None for a in ARMS)
    return out


def frames_differ(shards: list[dict], idx) -> int:
    """Caption-draws whose two arms were composed at different frame counts (a void check, rule section 5)."""
    n = 0
    for sh in shards:
        for i in idx:
            c, w = sh["rows"][i].get("C"), sh["rows"][i].get("W")
            if c is not None and w is not None and c.get("frames") != w.get("frames"):
                n += 1
    return n


def sentence_conditions(shards: list[dict]) -> dict:
    import modality_read as M
    rows0 = shards[0]["rows"]
    idx = [r["i"] for r in rows0 if not r["empty"]]
    videos = [rows0[i]["video"] for i in idx]
    rs = M.resamples(len(shards), videos, BOOT, seed=0)
    margin = lambda r: None if r.get("own") is None else r["own"] - r["blank_own"]            # noqa: E731
    specific = lambda r: None if r.get("own") is None else r["own"] - r["deranged"]          # noqa: E731
    spot = lambda r: None if r.get("recall") is None else r["recall"]                         # noqa: E731
    ok = both_present(shards, idx)
    mask = lambda M_: np.where(ok, M_, np.nan)                                               # noqa: E731
    mC, mW = mask(matrix(shards, "C", margin, idx)), mask(matrix(shards, "W", margin, idx))
    sC, sW = mask(matrix(shards, "C", specific, idx)), mask(matrix(shards, "W", specific, idx))
    pC, pW = mask(matrix(shards, "C", spot, idx)), mask(matrix(shards, "W", spot, idx))
    hyps = {a: [[(sh["rows"][i].get(a) or {}).get("hypothesis") or "" for i in idx] for sh in shards] for a in ARMS}
    refs = [rows0[i].get("text") or "" for i in idx]
    out = dict(captions=len(idx), empty=len(rows0) - len(idx), draws=len(shards), missing=missing_share(shards, idx),
               frames_differ=frames_differ(shards, idx),
               P=both_bounds(mC - mW, rs), A=both_bounds(mC, rs), W_margin=both_bounds(mW, rs),
               G3_own=both_bounds(sC, rs), G3_paired=both_bounds(sC - sW, rs), G2=both_bounds(pC - pW, rs))
    if all(refs):
        out["G1"] = M.twoway_bleu(hyps["C"], hyps["W"], refs, rs, level=LEVEL)
    wa = {}
    for rate in ("raw", "3hz"):
        for side in ("pooled", "left", "right"):
            for a in ARMS:
                M_ = mask(matrix(shards, a, lambda r, rate=rate, side=side: ((r.get("wrist") or {}).get(rate) or {}).get(side), idx))
                lv = float(np.nanmean(np.nanmean(M_, axis=1)))
                lo, hi = single_arm_interval(M_, rs)
                wa[f"{a}/{rate}/{side}"] = dict(level=lv, ci95=[lo, hi], span=list(SPAN[rate][side]),
                                                inside=bool(SPAN[rate][side][0] <= lo and hi <= SPAN[rate][side][1]))
    out["WA"] = wa
    return out


def word_conditions(words: dict, refs: dict, entries: dict) -> dict:
    """W1 (top-5, paired per entry), W2 (copy share, paired per entry, per-arm thresholds), N (face and blink ratios)."""
    from signtranslator.eval import copy_share as CS
    from signtranslator.eval import nonmanual_activity as N
    shared = sorted(set(words["C"]) & set(words["W"]))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(shared), size=(BOOT, len(shared)))

    def paired(values_c, values_w):
        d = np.array([values_c[e] - values_w[e] for e in shared])
        means = d[idx].mean(1)
        return dict(mean=float(d.mean()), lo=float(np.percentile(means, 2.5)), hi=float(np.percentile(means, 97.5)), entries=len(shared))
    top5 = {a: {e: float(np.mean([r <= 5 for r in words[a][e]["ranks"]])) for e in shared} for a in ARMS}
    by_entry = {}
    for r in entries["references"]:
        by_entry.setdefault(r["entry"], []).append(r)
    shares = {}
    thr = {}
    for a in ARMS:
        loo_in = {c: [] for c in ("asllvd-text-v1", "rit-text-r6")}
        for r in entries["references"]:
            x = refs[a]["rows"][r["sign"]]
            loo_in[r["corpus"]].append((r["entry"], np.asarray(x["real"]), np.asarray(x["rt"])))
        thr[a] = CS.thresholds(CS.loo_distances(loo_in))
        flags = {}
        for e in shared:
            ref = [(r["corpus"], np.asarray(refs[a]["rows"][r["sign"]]["real"])) for r in by_entry.get(e, [])]
            if ref:
                flags[e], _ = CS.copy_flags([np.asarray(f) for f in words[a][e]["features"]], ref, thr[a])
        shares[a] = CS.entry_shares(flags)
    copy_entries = sorted(set(shares["C"]) & set(shares["W"]))
    d2 = np.array([shares["C"][e] - shares["W"][e] for e in copy_entries])
    idx2 = rng.integers(0, len(copy_entries), size=(BOOT, len(copy_entries)))
    w2 = dict(mean=float(d2.mean()), hi=float(np.percentile(d2[idx2].mean(1), 97.5)), entries=len(copy_entries),
              c_share=float(np.mean([shares["C"][e] for e in copy_entries])), w_share=float(np.mean([shares["W"][e] for e in copy_entries])),
              thresholds=thr)
    nm = {}
    for m in ("face_rms", "blink_rate"):
        c = N.entry_means([(e, v) for e in shared for v in words["C"][e][m]])
        w = N.entry_means([(e, v) for e in shared for v in words["W"][e][m]])
        nm[m] = N.ratio_interval(c, w)
    return dict(W1=paired(top5["C"], top5["W"]), W2=w2, N=nm,
                W1_report=dict(c_median=float(np.median(list(top5["C"].values()))), w_median=float(np.median(list(top5["W"].values())))))


def decide(cond: dict) -> dict:
    """The rule's outcome (section 7) from the conditions (section 4) and the void checks (section 5)."""
    void = []
    if not cond.get("canaries_pass", False):
        void.append("a canary failed")
    if not cond.get("pins_pass", False):
        void.append("a pin failed")
    if cond.get("draws", 0) < len(S_DRAWS):
        void.append("fewer than the declared draws finished")
    miss = cond["missing"]
    if miss["overall"] > MISSING_ALL or miss["worst_draw"] > MISSING_DRAW:
        void.append("too many missing readings")
    if cond.get("frames_differ", 0):
        void.append("the arms' frame counts differ on some caption-draw")
    if not cond.get("words_complete", True):
        void.append("the word read does not cover every W-read entry in both arms")
    if void:
        return dict(outcome="VOID", void=void, checks={})
    c = {}
    c["P"] = cond["P"]["two_way_lower"] > NI_MARGIN and cond["P"]["t_lower"] > NI_MARGIN
    c["A"] = cond["A"]["two_way_lower"] > 0 and cond["A"]["t_lower"] > 0
    c["G1"] = cond["G1"]["lower_adjusted"] >= BLEU_FLOOR
    c["G2"] = cond["G2"]["two_way_lower"] > SPOT_FLOOR
    c["G3_own"] = cond["G3_own"]["two_way_lower"] > 0 and cond["G3_own"]["t_lower"] > 0
    c["G3_paired"] = cond["G3_paired"]["two_way_lower"] > NI_MARGIN and cond["G3_paired"]["t_lower"] > NI_MARGIN
    c["WA"] = all(v["inside"] for k, v in cond["WA"].items() if k.startswith("C/"))
    c["W1"] = cond["W1"]["lo"] > W1_FLOOR
    c["W2"] = cond["W2"]["hi"] <= W2_LIMIT
    c["N"] = all(v.get("lo") is not None and v.get("hi") is not None and v["lo"] >= 1 / N_LIMIT and v["hi"] <= N_LIMIT
                 for v in cond["N"].values())
    adequate = ("A", "G1", "G2", "G3_own", "WA", "W1", "W2", "N")
    if all(c[k] for k in adequate) and c["P"] and c["G3_paired"]:
        outcome = "GO-PARITY"
    elif all(c[k] for k in adequate):
        outcome = "GO-ADEQUATE"
    else:
        outcome = "STOP"
    return dict(outcome=outcome, void=[], checks=c, failed=[k for k, v in c.items() if not v])


def pin_checks(ent: dict, shards: list[dict], refs: dict, word_meta: dict, *, smoke: bool) -> dict:
    """The rule's section-5 pins, from what every output recorded: S, the clean stage-2 model, r-clean, the gains of both
    arms, one C (leg 2's step 21000 outside a smoke) in every output that loads C, and one code digest everywhere."""
    outputs = list(shards) + [refs[a] for a in ARMS] + [m for a in ARMS for m in word_meta[a]]
    c_outputs = list(shards) + [refs["C"]] + word_meta["C"]
    c_keys = {(o.get("c_key"), o.get("c_sha256")) for o in c_outputs}
    gains_c = [sh.get("gains", {}).get("C") for sh in shards] + [m.get("gains") for m in word_meta["C"]]
    gains_w = [sh.get("gains", {}).get("W") for sh in shards] + [m.get("gains") for m in word_meta["W"]]
    rc = hashlib.sha256(json.dumps(ent.get("r_clean", {}), sort_keys=True).encode()).hexdigest()
    out = dict(s_set=ent.get("s_sha256") == S_SHA256, stage2_model=ent.get("clean_model") == CLEAN_MODEL,
               r_clean=rc == R_CLEAN_SHA,
               gains_c=all(g is not None and {k: round(float(v), 4) for k, v in g.items()} == refit_gains() for g in gains_c),
               gains_w=all(g is not None and {k: round(float(v), 4) for k, v in g.items()} == D2_GAINS for g in gains_w),
               one_c=len(c_keys) == 1 and (smoke or next(iter(c_keys))[0] == C_KEY),
               one_code_digest=len({o.get("code_digest") for o in outputs}) == 1 and None not in {o.get("code_digest") for o in outputs})
    return out


def run_verdict(args) -> int:
    from signtranslator.data.text_motion_dataset import R2Store
    store = R2Store(os.environ)
    ent = load_entries(store, args.prefix)
    draws = [args.smoke_draw] if args.smoke else list(S_DRAWS)
    shards = []
    for d in draws:
        key = f"{args.prefix}/sentences/draw{d}.json"
        if store.exists(key):
            sh = json.loads(store.get(key))
            for r, s in zip(sh["rows"], ent["sentences"]):
                r["text"] = s["text"]
            shards.append(sh)
    cond = sentence_conditions(shards) if shards else dict(missing=dict(overall=1., worst_draw=1.))
    cond["draws"] = len(shards) if not args.smoke else len(S_DRAWS)
    cond["canaries_pass"] = bool(shards) and all(sh["canary"]["passes"] for sh in shards)
    words, refs = {}, {}
    for a in ARMS:
        words[a] = {}
        for key in store.list(f"{args.prefix}/words/{a}/"):
            for r in json.loads(store.get(key))["rows"]:
                words[a][r["entry"]] = r
        refs[a] = json.loads(store.get(f"{args.prefix}/references/{a}.json"))
    word_meta = {a: [json.loads(store.get(k)) for k in store.list(f"{args.prefix}/words/{a}/")] for a in ARMS}
    cond["words_complete"] = all(set(words[a]) == set(ent["w_entries"]) for a in ARMS)
    cond["pin_checks"] = pin_checks(ent, shards, refs, word_meta, smoke=bool(args.smoke))
    cond["pins_pass"] = all(cond["pin_checks"].values())
    cond.update(word_conditions(words, refs, ent))
    verdict = decide(cond)
    out = dict(kind=f"{PROBE}-verdict", smoke=bool(args.smoke), conditions=cond, verdict=verdict,
               rule_sha256=hashlib.sha256(RULE.read_bytes()).hexdigest())
    put_once(store, f"{args.prefix}/verdict.json", json.dumps(out, indent=1, sort_keys=True, default=float).encode())
    print(json.dumps(dict(verdict=verdict)), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("phase", choices=("entries", "references", "words", "sentences", "verdict"))
    ap.add_argument("--prefix", default=PREFIX)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--draw", type=int)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--c-key")
    ap.add_argument("--c-sha256")
    ap.add_argument("--c-mix-sha256", help="smoke only: the stand-in C's training mix")
    ap.add_argument("--smoke", type=int, default=0, help="a smoke on this many items (any C; a smoke/ prefix)")
    ap.add_argument("--smoke-draw", type=int, default=999)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--work-dir", type=Path, default=Path.home() / ".cache/sign-translator/rc")
    a = ap.parse_args(argv)
    if a.smoke and "/smoke" not in a.prefix:
        raise SystemExit("a smoke writes under a smoke prefix only")
    if not a.smoke and a.c_mix_sha256:
        raise SystemExit("--c-mix-sha256 is for a smoke only")
    if a.phase in ("references", "words") and not a.arm:
        raise SystemExit(f"{a.phase} needs --arm")
    if a.phase == "sentences" and a.draw is None:
        raise SystemExit("sentences needs --draw")
    if a.phase in ("references", "words", "sentences") and (a.arm == "C" or a.phase == "sentences") and not (a.c_key and a.c_sha256):
        raise SystemExit("arm C needs --c-key and --c-sha256")
    return dict(entries=run_entries, references=run_references, words=run_words, sentences=run_sentences,
                verdict=run_verdict)[a.phase](a)


if __name__ == "__main__":
    raise SystemExit(main())
