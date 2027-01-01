"""Clean retrain, stage 1: the stop/go check of the release-clean tokenizer against d2 (rule:
``reports/clean_retrain_stage1_rule.md``; report: ``reports/clean_retrain_stage1.md``).

**Question.** Does a tokenizer trained on the clean core only (How2Sign c02 + ASLLRP / DAI 2; no YouTube-ASL, 79% of
d2's hours) keep real signing as readable as d2 does? Both tokenizers round-trip the *same* real clips, and the
instruments read both. Nothing here trains; no instrument output feeds training, reranking or selection.

``read`` (GPU pod; writes ``read.json`` once):
- **Sentences:** D20-free (240 How2Sign val clips, signer groups c01/c03/c05; ``round20/release-audit/d20-free.json``,
  SHA-pinned; the set the release audit built for release-clean reads). Neither tokenizer trained on them; d2 selected its
  checkpoint on 2,048 How2Sign val clips that include 159 of them, which can only favour d2.
  Forms: ``real`` and ``blank`` (instrument controls), ``rt_d2`` and ``rt_clean``: the same nearest-valid-filled input
  (``tok_v1.nearest_input`` with d2's config, once) through each tokenizer's encoder, codes and decoder, no gains
  (``tok_v1``'s ``rt_nearest`` form). Instrument v1 (pinned by ``s2_lib``): beam-4 hypotheses and the teacher-forced
  token-mean NLL of the reference.
- **Canary (void condition):** ``real``, ``blank`` and ``rt_d2`` must reproduce the stored tok-probes-v1 reads of these
  240 clips (identical hypotheses >= 0.98, mean |ΔNLL| <= 0.001, ``tok_probes.CANARY``).
- **Words:** ASLLVD val and RIT val clips of the evaluation mix (round10-mixed-v1) whose Sign Bank gloss maps to exactly
  one class of recogniser v2 (the recognisability check's rule), each as ``real``, ``rt_d2`` and ``rt_clean``
  (``tokenizer_recognisability_check.round_trip``: reconstruction on observed frames, neutral fill elsewhere, no gains).
- **Channels:** mean reconstruction error per trained channel (``tokenizer_domain_check.channel_errors``) on D20-free's
  stored states and on the word clips' real states (the ASLLRP domain), for each tokenizer.
- **Report only:** code usage and perplexity per part and stage, wrist and hand statistics, per-signer-group reads.

``verdict`` (anywhere; writes ``verdict.json`` once) applies the declared rule to ``read.json`` (``decide``), and only
with the code that made the read (the code digests must match).
``--smoke-train N`` reads N How2Sign c02 train clips and N train words instead; such a read says ``declared_read``
false and ``verdict`` refuses it unless ``--smoke``.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

JOB_FILE = "runpod/fleet/clean_tok_s1.sh"
RULE_FILE = "reports/clean_retrain_stage1_rule.md"
O = "acquisition/2026-10-17-v1/youtube-asl-v1"
PREFIX = "acquisition/2026-10-17-v1/derived/clean-retrain-s1"
D20_FREE = (f"{O}/round20/release-audit/d20-free.json", "44bdb083c3ef5f865b704716e608d625d03f5293bc882e306722e75456d38b50")
D20_FREE_CLIPS = 240
CLEAN_MIX = (f"{PREFIX}/clean-tok-core-v1/manifest.json", "22a79baacd04eb5a5805c75990c2a23f66982c0c54be9275b8396500261f79bd")
D2_CONFIG_SHA = "26315a1ba53d000a356bd81d95178333b9a7d18b73821db6669fcf2f966563e4"
S8_CONFIG_SHA = "504361cc16b1b28328737dfb072046f7cbdb1b976b6c86dd3c017c40538abc44"
STORED = {"real": (f"{O}/tok-probes-v1/forms/form-real.json", "498dcb55529b225b095443b146af0a7c5fa2226012365446070e085d9df829a9"),
          "blank": (f"{O}/tok-probes-v1/forms/form-blank.json", "12aeebc3b9692f0825c86a170a8fb81b3f151ce05a9475e582f58b967c0d7bdb"),
          "rt_d2": (f"{O}/tok-probes-v1/forms/form-rt_nearest.json", "4577be5a56205038e97c6ff2b091015e9cf3a072f5f1ae40a7708c26819d2817")}
GLOSS_MAP = ("acquisition/2026-10-17-v1/derived/signbank-v1/asl-citizen-gloss-map.json",
             "db98b5915bf6fd51fb11b9401b43e66d55225fa54a9bd12dac253b3e26b15ed9")
RECOGNIZER = "sign-recognizer-v2"
RECOGNIZER_CHECKPOINT = ("training-runs/sign-recognizer-v2/checkpoints/step-00027000.pt",
                         "a126bf42c0fa4ce8a00e168efbe785668a9ee98600d1146e0d0503c087ba82fb")
PINS = ("clean_config_is_d2s", "clean_parent_config_is_s8s", "clean_is_best", "clean_release_clean", "clean_manifest",
        "recognizer_pinned", "clean_args_as_declared", "clean_init_is_parent_best")
# the trainer arguments each clean stage must have recorded (rule section 1; s8's and d2's run.json); smoke runs may differ
# only in SMOKE_FREE (step counts and intervals)
_COMMON_ARGS = dict(architecture="rvq", stage="tokenizer", fps=24., conform_to_corpus="how2sign-two-view-text-v1", hidden=512,
                    code_dim=128, codebook=512, stages=8, down_layers=0, base_blocks=4, batch_size=64, val_batches=32,
                    max_seconds=20., seed=0, clip=1., ema_decay=.999, quantizer_dropout=.5, skip_grad_spikes=0.,
                    velocity_cap=0., release_clean=True, manifest_sha256=CLEAN_MIX[1],
                    trained_channels="body,left_hand,right_hand,head_rotation,face,blink,root_translation,head_translation,left_gaze,right_gaze")
S8C_ARGS = dict(_COMMON_ARGS, steps=40000, lr=3e-4, warmup=1000, patience=5, val_every=1000, checkpoint_every=2000,
                codebook_follows_lr=False, velocity_weight=[], corpus_weight=[], init_key=None)
D2C_ARGS = dict(_COMMON_ARGS, steps=60000, lr=1.5e-4, warmup=500, patience=10, val_every=1000, checkpoint_every=2000,
                codebook_follows_lr=True, velocity_weight=["head_rotation=0.3", "head_translation=0.3"],
                corpus_weight=["how2sign-two-view-text-v1=2"])
SMOKE_FREE = ("steps", "val_every", "checkpoint_every", "manifest_sha256")
WORD_CORPORA = ("asllvd-text-v1", "rit-text-r6")
FORMS = ("real", "blank", "rt_d2", "rt_clean")
WORD_FORMS = ("real", "rt_d2", "rt_clean")
FPS = 24.

# ---- the declared rule (reports/clean_retrain_stage1_rule.md): fixed before any clean tokenizer exists --------------
MARGIN_NATS = -.024          # primary: lower 95% bound of mean(margin_clean - margin_d2) per clip, bootstrap and t
BLEU_MARGIN = -.50           # guard: corpus BLEU(clean) - BLEU(d2), point estimate
WORD_MARGIN = -.05           # guard: v2 top-5(clean) - top-5(d2), point estimate, on ASLLVD's words and on all words
CHANNEL_RATIO = 1.4          # guards: every channel's error(clean) / error(d2), on D20-free and on ASLLVD's words
                             # (calibrated on stored sibling tokenizers, rule section 4)
WORD_COUNTS = {"asllvd-text-v1": 411, "rit-text-r6": 141}   # the declared word read (void otherwise)
V1_TRAINED_GROUPS = ("c01", "c05")   # How2Sign groups in v1's fine-tuning list (c03: its selection pool); report split
MIN_WORDS = 500              # void below this many labelled word clips
BOOT, SEED = 10_000, 0
CANARY_IDENTICAL, CANARY_NLL = .98, .001


# ---- statistics (pure) -------------------------------------------------------------------------------------------------

def t_quantile_975(df: int) -> float:
    """The 0.975 quantile of Student's t (scipy when present; a Cornish-Fisher series otherwise, |error| < 1e-3 for df >= 5)."""
    try:
        from scipy.stats import t
        return float(t.ppf(.975, df))
    except ImportError:
        z = 1.959963984540054
        g1 = (z ** 3 + z) / 4
        g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
        g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384
        return z + g1 / df + g2 / df ** 2 + g3 / df ** 3


def mean_bounds(d, *, boot: int = BOOT, seed: int = SEED) -> dict:
    """Mean of per-clip differences with its 95% bootstrap percentile interval (clips resampled) and t interval."""
    d = np.asarray(d, np.float64)
    n = len(d)
    if n < 2 or not np.all(np.isfinite(d)):
        raise ValueError("need at least two finite differences")
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, n, size=(boot, n))].mean(1)
    sd = float(d.std(ddof=1))
    half = t_quantile_975(n - 1) * sd / math.sqrt(n)
    return dict(n=n, mean=float(d.mean()), sd=sd, bootstrap=[float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
                t=[float(d.mean() - half), float(d.mean() + half)])


def bleu_difference(hyp_a, hyp_b, refs, *, boot: int = BOOT, seed: int = SEED) -> dict:
    """Corpus BLEU of a minus b on the same references, with a paired bootstrap interval (sentences resampled)."""
    from signtranslator.eval import s0_metrics as M
    sa, sb = M.bleu_statistics(hyp_a, refs), M.bleu_statistics(hyp_b, refs)
    a, b = M.bleu_from_statistics(sa.sum(0)), M.bleu_from_statistics(sb.sum(0))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(refs), size=(boot, len(refs)))
    diffs = np.array([M.bleu_from_statistics(sa[i].sum(0)) - M.bleu_from_statistics(sb[i].sum(0)) for i in idx])
    return dict(a=float(a), b=float(b), difference=float(a - b), ci95=[float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))])


def canary(read_nll, read_hyps, stored_nll, stored_hyps) -> dict:
    identical = float(np.mean([a == b for a, b in zip(read_hyps, stored_hyps)]))
    gap = float(np.mean(np.abs(np.asarray(read_nll, np.float64) - np.asarray(stored_nll, np.float64))))
    return dict(identical=round(identical, 4), nll_mean_absolute_difference=round(gap, 6),
                reproduced=bool(identical >= CANARY_IDENTICAL and gap <= CANARY_NLL))


def primary_passed(bounds: dict) -> bool:
    """The primary condition: both 95% lower bounds strictly above the margin."""
    return bool(bounds["bootstrap"][0] > MARGIN_NATS and bounds["t"][0] > MARGIN_NATS)


def channel_ratios(errors: dict) -> tuple[dict, list]:
    """({channel: error(rt_clean) / error(rt_d2)}, problems): a channel missing from either arm, or a non-finite or
    non-positive d2 error, is a problem (the read is then void)."""
    d2, clean = errors.get("rt_d2") or {}, errors.get("rt_clean") or {}
    problems = [f"channel {k} missing for one arm" for k in sorted(set(d2) ^ set(clean))]
    ratios = {}
    for k in sorted(set(d2) & set(clean)):
        a, b = float(clean[k]), float(d2[k])
        if not (math.isfinite(a) and math.isfinite(b) and b > 0):
            problems.append(f"channel {k}: errors {a}, {b}")
        else:
            ratios[k] = a / b
    if not ratios:
        problems.append("no channel errors")
    return ratios, problems


def decide(read: dict, *, smoke: bool = False) -> dict:
    """The declared rule on one read (reports/clean_retrain_stage1_rule.md section 4). Pure: the same read gives the same
    verdict. Outcome GO only when the read is not void and every condition passes. A malformed read is VOID."""
    if not read.get("declared_read") and not smoke:
        raise SystemExit("a smoke read is never a verdict (use --smoke to exercise the rule)")
    try:
        return _decide(read)
    except (KeyError, TypeError, ValueError, IndexError) as error:
        return dict(kind="clean-tok-s1-verdict", outcome="VOID", void=[f"malformed read: {type(error).__name__}: {error}"],
                    direction_only=False, conditions=None, declared_read=bool(read.get("declared_read")),
                    read_sha256=read.get("_sha256"))


def _decide(read: dict) -> dict:
    void = []
    declared = bool(read.get("declared_read"))
    sentences, words = read["sentences"], read["words"]
    n = len(sentences["signs"])
    if declared and n != D20_FREE_CLIPS:
        void.append(f"{n} sentences, not D20-free's {D20_FREE_CLIPS}")
    for form, c in (read.get("canary") or {}).items():
        if not c.get("reproduced"):
            void.append(f"canary {form} not reproduced ({c})")
    if declared and set((read.get("canary") or {})) != {"real", "blank", "rt_d2"}:
        void.append("canary incomplete")
    if declared and len(words["labels"]) < MIN_WORDS:
        void.append(f"{len(words['labels'])} word clips, fewer than {MIN_WORDS}")
    counts = collections.Counter(words["corpora"])
    if declared and dict(counts) != WORD_COUNTS:
        void.append(f"word clips per corpus {dict(counts)}, not the declared {WORD_COUNTS}")
    lengths = {len(words["labels"]), len(words["corpora"])} | {len(words[k][f]) for k in ("top1", "top5") for f in WORD_FORMS}
    shape = []
    if len(lengths) != 1:
        shape.append(f"word fields of different lengths {sorted(lengths)}")
    if len({n, len(sentences["references"]), len(sentences["groups"])} | {len(sentences["hypotheses"][f]) for f in FORMS}) != 1:
        shape.append("sentence fields of different lengths")
    if shape:                           # nothing below can be computed clip by clip
        return dict(kind="clean-tok-s1-verdict", outcome="VOID", void=void + shape, direction_only=False, conditions=None,
                    declared_read=declared, read_sha256=read.get("_sha256"))
    pins = read.get("pins") or {}
    for name in PINS:
        if pins.get(name) is not True:
            void.append(f"pin {name} failed")
    nll = {f: np.asarray(sentences["nll"][f], np.float64) for f in FORMS}
    bad = [f for f in FORMS if len(nll[f]) != n or not np.all(np.isfinite(nll[f]))]
    if bad:
        void.append(f"non-finite or missing NLL in {bad}")
        return dict(kind="clean-tok-s1-verdict", outcome="VOID", void=void, direction_only=False, conditions=None,
                    declared_read=declared, read_sha256=read.get("_sha256"))
    real_over_blank = mean_bounds(nll["blank"] - nll["real"])
    if declared and not real_over_blank["bootstrap"][0] > 0:
        void.append("the instrument does not read real above blank")
    margins = {f: float(np.mean(nll["blank"] - nll[f])) for f in FORMS}
    primary = mean_bounds(nll["rt_d2"] - nll["rt_clean"])        # = margin_clean - margin_d2, clip by clip
    bleu = bleu_difference(sentences["hypotheses"]["rt_clean"], sentences["hypotheses"]["rt_d2"], sentences["references"])
    top5 = {f: np.asarray(words["top5"][f], bool) for f in WORD_FORMS}
    corpora = np.asarray(words["corpora"])
    asllvd = corpora == "asllvd-text-v1"
    word_all = mean_bounds(top5["rt_clean"].astype(float) - top5["rt_d2"].astype(float))
    word_asllvd = mean_bounds(top5["rt_clean"][asllvd].astype(float) - top5["rt_d2"][asllvd].astype(float))
    sentence_ratios, p1 = channel_ratios(read["channels"])
    word_ratios, p2 = channel_ratios(read["channels_words"]["asllvd-text-v1"])
    void += [f"D20-free {x}" for x in p1] + [f"words {x}" for x in p2]
    conditions = dict(
        primary_likelihood=dict(value=primary, margin=MARGIN_NATS, passed=primary_passed(primary)),
        bleu=dict(value=bleu, margin=BLEU_MARGIN, passed=bool(bleu["difference"] >= BLEU_MARGIN)),
        words_top5=dict(value=dict(all=word_all, asllvd=word_asllvd, clips=len(words["labels"]), asllvd_clips=int(asllvd.sum()),
                                   top5={f: float(top5[f].mean()) for f in WORD_FORMS}),
                        margin=WORD_MARGIN, passed=bool(word_all["mean"] >= WORD_MARGIN and word_asllvd["mean"] >= WORD_MARGIN)),
        channels_sentences=dict(value={k: round(v, 4) for k, v in sentence_ratios.items()}, limit=CHANNEL_RATIO,
                                passed=bool(sentence_ratios) and all(v <= CHANNEL_RATIO for v in sentence_ratios.values())),
        channels_words=dict(value={k: round(v, 4) for k, v in word_ratios.items()}, limit=CHANNEL_RATIO,
                            passed=bool(word_ratios) and all(v <= CHANNEL_RATIO for v in word_ratios.values())))
    passed = all(c["passed"] for c in conditions.values())
    outcome = "VOID" if void else ("GO" if passed else "STOP")
    direction_only = (outcome == "STOP" and primary["mean"] >= 0 and bleu["difference"] >= 0 and word_all["mean"] >= 0
                      and word_asllvd["mean"] >= 0 and conditions["channels_sentences"]["passed"]
                      and conditions["channels_words"]["passed"])
    groups = collections.defaultdict(list)
    for i, g in enumerate(sentences.get("groups") or []):
        groups[g].append(i)
        groups["v1-trained (c01+c05)" if g in V1_TRAINED_GROUPS else "v1-not-trained"].append(i)
    d = nll["rt_d2"] - nll["rt_clean"]
    return dict(kind="clean-tok-s1-verdict", outcome=outcome, void=void, direction_only=bool(direction_only),
                conditions=conditions, margins_over_blank=margins, real_over_blank=real_over_blank,
                report_only=dict(per_group={g: dict(n=len(ix), mean=float(d[ix].mean()),
                                                    real_over_blank=float(np.mean(nll["blank"][ix] - nll["real"][ix])))
                                            for g, ix in sorted(groups.items())},
                                 words_top1={f: float(np.mean(words["top1"][f])) for f in WORD_FORMS},
                                 domain_ratios={arm: {k: round(float(read["channels_words"]["asllvd-text-v1"][arm][k]) / float(read["channels"][arm][k]), 4)
                                                      for k in sorted(set(read["channels_words"]["asllvd-text-v1"].get(arm) or {}) & set(read["channels"].get(arm) or {}))
                                                      if float(read["channels"][arm][k]) > 0}
                                                for arm in ("rt_d2", "rt_clean")},
                                 channel_ratios_by_word_corpus={c: {k: round(v, 4) for k, v in channel_ratios(e)[0].items()}
                                                                for c, e in sorted(read["channels_words"].items())},
                                 words_by_corpus={c: {f: float(top5[f][corpora == c].mean()) for f in WORD_FORMS}
                                                  for c in sorted(set(words["corpora"]))}),
                declared_read=declared, read_sha256=read.get("_sha256"),
                rule=dict(margin_nats=MARGIN_NATS, bleu_margin=BLEU_MARGIN, word_margin=WORD_MARGIN, channel_ratio=CHANNEL_RATIO,
                          boot=BOOT, seed=SEED, min_words=MIN_WORDS))


# ---- the read (pod) ------------------------------------------------------------------------------------------------------

def check_sha(payload: bytes, sha: str, what: str) -> None:
    digest = hashlib.sha256(payload).hexdigest()
    if digest != sha:
        raise SystemExit(f"{what}: SHA-256 {digest}, expected {sha}")


def args_as_declared(recorded: dict, expected: dict, *, smoke: bool) -> list[str]:
    """The recorded trainer arguments that differ from the declared ones (names only)."""
    return sorted(k for k, v in expected.items() if not (smoke and k in SMOKE_FREE) and recorded.get(k) != v)


def clean_pins(store, key: str, sha: str, *, smoke: bool) -> dict:
    """The clean tokenizer's identity: its bytes; its run (manifest, release block, config equal to d2's, the declared
    arguments) and that it is its run's recorded best checkpoint; its init run (the s8 stage) likewise, with s8's config
    and arguments, and that the d2 stage started from the s8 stage's best checkpoint with that checkpoint's SHA-256."""
    check_sha(store.get(key), sha, key)
    run_name = key.split("/")[1]
    run = json.loads(store.get(f"training-runs/{run_name}/run.json"))
    best = json.loads(store.get(f"training-runs/{run_name}/best.json"))
    init = (run.get("release") or {}).get("init") or {}
    parent = json.loads(store.get(f"training-runs/{init['run']}/run.json")) if init.get("run") else {}
    parent_best = json.loads(store.get(f"training-runs/{init['run']}/best.json")) if init.get("run") else {}
    args, parent_args = dict(run.get("args") or {}), dict(parent.get("args") or {})
    args["manifest_sha256"], parent_args["manifest_sha256"] = run.get("manifest_sha256"), parent.get("manifest_sha256")
    differ = [f"d2c:{k}" for k in args_as_declared(args, D2C_ARGS, smoke=smoke)] + \
             [f"s8c:{k}" for k in args_as_declared(parent_args, S8C_ARGS, smoke=smoke)]
    init_ok = bool(parent_best.get("checkpoint_key") and args.get("init_key") == parent_best["checkpoint_key"]
                   and args.get("init_sha256") == hashlib.sha256(store.get(parent_best["checkpoint_key"])).hexdigest())
    manifest_ok = run.get("manifest_sha256") == CLEAN_MIX[1] and parent.get("manifest_sha256") == CLEAN_MIX[1]
    return dict(run=run_name, key=key, sha256=sha, init=init, args_differ=differ,
                clean_config_is_d2s=run.get("config_sha256") == D2_CONFIG_SHA,
                clean_parent_config_is_s8s=parent.get("config_sha256") == S8_CONFIG_SHA,
                clean_is_best=best.get("checkpoint_key") == key,
                clean_release_clean=bool((run.get("release") or {}).get("release_clean")) and bool((parent.get("release") or {}).get("release_clean")),
                clean_manifest=bool(manifest_ok or smoke), clean_args_as_declared=not differ, clean_init_is_parent_best=init_ok)


def sentence_records(store, smoke_train: int):
    import s2_lib as L
    from round20_lib import load_sentence_set
    manifest = L.load_manifest_at(store, L.EVAL_MIX, L.EVAL_MIX_SHA)
    if smoke_train:
        records = L.smoke_records(manifest, smoke_train)
        L.check_train_records(records, ("c02",))
        return manifest, records, False
    raw = store.get(D20_FREE[0])
    check_sha(raw, D20_FREE[1], D20_FREE[0])
    payload = json.loads(raw)
    if payload.get("set") != "D20-free":
        raise SystemExit("not the D20-free set")
    records = load_sentence_set(payload, manifest, L.EVAL_MIX, L.EVAL_MIX_SHA)
    L.check_read_records(records)
    return manifest, records, True


def word_records(store, manifest, labels: list[str], smoke_train: int) -> tuple[list[dict], list[str]]:
    """Val clips of ASLLVD and RIT (train clips in a smoke) whose Sign Bank gloss maps to exactly one v2 class."""
    raw = store.get(GLOSS_MAP[0])
    check_sha(raw, GLOSS_MAP[1], GLOSS_MAP[0])
    index = set(labels)
    to_class = collections.defaultdict(set)
    for gloss, m in json.loads(raw)["mapping"].items():
        if m["method"] == "exact" and gloss in index:
            for c in m["candidates"]:
                to_class[c].add(gloss)
    partition = "train" if smoke_train else "val"
    out, classes = [], []
    for corpus in WORD_CORPORA:
        rows = sorted((r for r in manifest["records"] if r.get("corpus") == corpus and r.get("partition") == partition),
                      key=lambda r: r["sign"])
        kept = [(r, next(iter(to_class[(r.get("gloss") or {}).get("label")])))
                for r in rows if len(to_class.get((r.get("gloss") or {}).get("label"), ())) == 1]
        if smoke_train:
            kept = kept[:smoke_train]
        out += [r for r, _ in kept]; classes += [c for _, c in kept]
    if any(r.get("partition") in ("test", "heldout_official") for r in out):
        raise SystemExit("a test clip reached the word read")
    return out, classes


def code_statistics(tokenizer, states) -> dict:
    """Per part and stage: distinct codes used and perplexity over every valid token of ``states`` (report only)."""
    import torch
    from signtranslator.data.multichannel import collate_multichannel
    from signtranslator.generation.text_to_motion import diffusion_targets
    parts = [p for p, _ in tokenizer.parts]
    stages = tokenizer.config.stages
    counts = np.zeros((len(parts), stages, tokenizer.config.codebook), np.int64)
    with torch.no_grad():
        for s in states:
            b = collate_multichannel([s])
            unit = diffusion_targets(tokenizer.config.motion, b)
            _, codes, _ = tokenizer.quantize(tokenizer.encode(unit))
            valid = tokenizer.token_valid(b.frame_valid)[0].numpy()
            c = codes[0].numpy()[valid]                                   # (K, stages * parts), stage-major
            for q in range(stages):
                for p in range(len(parts)):
                    np.add.at(counts[p, q], c[:, q * len(parts) + p], 1)
    out = {}
    for p, part in enumerate(parts):
        rows = []
        for q in range(stages):
            n = counts[p, q]
            prob = n[n > 0] / max(n.sum(), 1)
            rows.append(dict(used=int((n > 0).sum()), perplexity=round(float(np.exp(-(prob * np.log(prob)).sum())), 2)))
        out[part] = rows
    return out


def run_read(args) -> int:
    import torch
    import diagnose_tokenizer as dt
    import s2_lib as L
    import tok_probes as P
    import tok_v1 as T1
    from evaluate_text_to_motion import at_rate
    from signtranslator.data.layout_adapter import conform
    from signtranslator.data_engineering.corpus_manifest import ContentCache, load_sample
    from signtranslator.eval import provenance
    from tokenizer_domain_check import channel_errors
    from tokenizer_recognisability_check import round_trip
    from train_text_to_motion import make_store
    from validate_sign_recognizer import load_model, logits_of
    torch.set_num_threads(args.threads)
    out = Path(args.out_dir)
    if (out / "read.json").exists():
        raise SystemExit(f"{out / 'read.json'} exists (write-once)")
    digest = provenance.code_digest(extra_files=(JOB_FILE, RULE_FILE))
    store = make_store(args.store)
    started = time.time()
    pins = clean_pins(store, args.clean_key, args.clean_sha256, smoke=bool(args.smoke_train))
    d2 = L.load_tokenizer(store)
    clean, _ = dt.load_tokenizer(store, args.clean_key)
    clean = clean.eval()
    if clean.config.sha256() != d2.config.sha256() and not args.smoke_train:
        pins["clean_config_is_d2s"] = False
    manifest, records, declared = sentence_records(store, args.smoke_train)
    refs = L.load_states(store, records)
    texts, signs = [r["text"] for r in records], [r["sign"] for r in records]
    filled = [T1.nearest_input(s, d2) for s in refs]
    from evaluate_text_to_motion import blanked
    forms = dict(real=refs, blank=[blanked([s])[0] for s in refs],
                 rt_d2=[P.decoded_form("round_trip", f, d2, None) for f in filled],
                 rt_clean=[P.decoded_form("round_trip", f, clean, None) for f in filled])
    built = time.time()
    reader = P.load_reader(store, args)
    candidates = np.zeros((len(texts), 1), np.int64) + np.arange(len(texts))[:, None]
    hyps, nll = {}, {}
    for name in FORMS:
        raw = reader.read(forms[name], texts, candidates, group=args.nll_group)
        hyps[name], nll[name] = list(raw["hypotheses"]), [round(float(x), 6) for x in np.asarray(raw["nll"])[:, 0]]
    stored_check = {}
    if declared:
        for name, (key, sha) in STORED.items():
            payload = store.get(key)
            check_sha(payload, sha, key)
            stored = json.loads(payload)
            at = {s: i for i, s in enumerate(stored["signs"])}
            ix = [at[s] for s in signs]
            stored_check[name] = canary(nll[name], hyps[name], [stored["nll"][i][0] for i in ix], [stored["hypotheses"][i] for i in ix])
    read_done = time.time()
    # words: recogniser v2 on real and both round trips (the recognisability check's path)
    best_v2 = json.loads(store.get(f"training-runs/{RECOGNIZER}/best.json"))
    pins["recognizer_pinned"] = bool(best_v2.get("checkpoint_key") == RECOGNIZER_CHECKPOINT[0] and hashlib.sha256(
        store.get(RECOGNIZER_CHECKPOINT[0])).hexdigest() == RECOGNIZER_CHECKPOINT[1])
    recogniser, labels, _ = load_model(store, RECOGNIZER, args.device)
    wrecords, wclasses = word_records(store, manifest, labels, args.smoke_train)
    cache = ContentCache(Path(tempfile.gettempdir()) / "sign-translator-cache", 8 * 2 ** 30)
    template = load_sample(next(r for r in manifest["records"] if r.get("corpus") == L.H2S and r.get("partition") == "train"),
                           "continuous", cache=cache, fetch=store.get)
    wreal = [at_rate(conform(load_sample(r, "continuous", cache=cache, fetch=store.get), template), FPS) for r in wrecords]
    wforms = dict(real=wreal, rt_d2=[round_trip(d2, d2.config.motion, s, FPS) for s in wreal],
                  rt_clean=[round_trip(clean, clean.config.motion, s, FPS) for s in wreal])
    index = {g: i for i, g in enumerate(labels)}
    y = torch.tensor([index[c] for c in wclasses])
    top1, top5 = {}, {}
    for name in WORD_FORMS:
        top = logits_of(recogniser, wforms[name], args.device).topk(5, 1).indices.cpu()
        top1[name] = [bool(x) for x in (top[:, 0] == y)]
        top5[name] = [bool(x) for x in (top == y[:, None]).any(1)]
    errors = {name: channel_errors(tok, refs)[0] for name, tok in (("rt_d2", d2), ("rt_clean", clean))}
    errors_words = {c: {name: channel_errors(tok, [s for s, r in zip(wreal, wrecords) if r["corpus"] == c])[0]
                        for name, tok in (("rt_d2", d2), ("rt_clean", clean))}
                    for c in WORD_CORPORA if any(r["corpus"] == c for r in wrecords)}
    report = dict(
        kind="clean-tok-s1-read", declared_read=declared, code_digest=digest, environment=provenance.environment(),
        pins=pins, d2=dict(key=L.TOKENIZER, sha256=L.TOKENIZER_SHA, config_sha256=d2.config.sha256()),
        clean_config_sha256=clean.config.sha256(), instrument=reader.info, recognizer=RECOGNIZER, gloss_map=list(GLOSS_MAP),
        sentences=dict(set=list(D20_FREE) if declared else f"smoke:c02-train:{args.smoke_train}", signs=signs,
                       groups=[r.get("signer_component") for r in records], references=texts, hypotheses=hyps, nll=nll),
        canary=stored_check,
        words=dict(signs=[r["sign"] for r in wrecords], corpora=[r["corpus"] for r in wrecords], labels=wclasses,
                   top1=top1, top5=top5),
        channels=errors, channels_words=errors_words,
        report_only=dict(codes={name: code_statistics(tok, filled) for name, tok in (("d2", d2), ("clean", clean))},
                         motion={name: L.motion_statistics(forms[name], refs) for name in ("rt_d2", "rt_clean")},
                         hands={name: P.hand_statistics(forms[name], refs) for name in ("real", "rt_d2", "rt_clean")}),
        seconds=dict(build=round(built - started, 1), read=round(read_done - built, 1), total=round(time.time() - started, 1)))
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, sort_keys=True).encode()
    (out / "read.json").write_bytes(payload)
    print(json.dumps(dict(canary=stored_check, pins=pins, seconds=report["seconds"],
                          margins={f: round(float(np.mean(np.asarray(nll["blank"]) - np.asarray(nll[f]))), 4) for f in FORMS})), flush=True)
    if args.upload_key:
        if store.exists(args.upload_key):
            raise SystemExit(f"{args.upload_key} exists (write-once)")
        store.put(args.upload_key, payload)
    return 0


def run_verdict(args) -> int:
    from train_text_to_motion import make_store
    store = make_store(args.store)
    raw = store.get(args.read_key) if args.read_key else Path(args.read_file).read_bytes()
    read = json.loads(raw)
    read["_sha256"] = hashlib.sha256(raw).hexdigest()
    from signtranslator.eval import provenance
    digest = provenance.code_digest(extra_files=(JOB_FILE, RULE_FILE))
    if read.get("code_digest") != digest:
        raise SystemExit(f"the read was made by code {read.get('code_digest')}, this verdict's code is {digest}: refused")
    verdict = decide(read, smoke=args.smoke)
    verdict["read_key"], verdict["code_digest"] = args.read_key, digest
    verdict["rule_file_sha256"] = hashlib.sha256((ROOT / RULE_FILE).read_bytes()).hexdigest() if (ROOT / RULE_FILE).exists() else None
    text = json.dumps(verdict, indent=1, sort_keys=True)
    print(text)
    if args.output_key:
        if store.exists(args.output_key):
            raise SystemExit(f"{args.output_key} exists (write-once)")
        store.put(args.output_key, text.encode())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    read = sub.add_parser("read")
    read.add_argument("--store", default="r2")
    read.add_argument("--clean-key", required=True)
    read.add_argument("--clean-sha256", required=True)
    read.add_argument("--out-dir", required=True)
    read.add_argument("--upload-key")
    read.add_argument("--smoke-train", type=int, default=0)
    read.add_argument("--device", default="cpu")
    read.add_argument("--threads", type=int, default=8)
    read.add_argument("--nll-group", type=int, default=2)
    read.add_argument("--instrument-cache")
    verdict = sub.add_parser("verdict")
    verdict.add_argument("--store", default="r2")
    verdict.add_argument("--read-key")
    verdict.add_argument("--read-file")
    verdict.add_argument("--output-key")
    verdict.add_argument("--smoke", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return run_read(args) if args.command == "read" else run_verdict(args)


if __name__ == "__main__":
    raise SystemExit(main())
