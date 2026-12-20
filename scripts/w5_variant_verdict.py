"""W5 phase 2: the verdict of the multi-draw variant read on D20 (reports/w5_variant_rule_DRAFT.md; a DRAFT until it is stamped
and an independent review approves). Reads the stored merged ``round15_compose_eval.py`` reports of every declared draw (``DRAWS``:
fresh word draws 9 to 32 of the official recipe, W14b best of 16 by v3d, gains on), four arms per draw, their shards, and the
four pods' reproduction checks of the stored a10 read. Writes one JSON, write-once. Decides nothing beyond the rule below.

**Arms** (``ARMS``; each report's settings must be exactly these): official ``--core-margin 0.1``; v1 ``--core-margin 0``; v2
``--core-margin 0 --core-squeeze-cap 1.5``; v3 ``--core-margin 0 --core-squeeze-cap 1.25``; every other setting equal
(``round20_compare.check_pairable``), each draw's four arms from that draw's own cache (``word_cache.draw`` = the draw).

**Attempts** (as A5's): each draw has attempts 1-5 (``draw{K}-cache/attempt{A}``, ``draw{K}-attempt{A}-{arm}``), all with the
draw's own seeds; the verdict reads the one attempt holding all four merged arms, refuses a draw with none or two, and lists
every partial attempt it ignored (``ignored_partial_attempts``).
**Refused** (SystemExit, nothing written): a declared draw or arm missing, a draw named twice or two draws on one cache, a report
whose cache is not its draw's attempt, clip sets (ids and references, in order) not identical across every report, or the
reproduction check or environment check of a draw's pod and attempt missing or not exact.
**Void** (written, no arm adopted): a setting not as declared; real, blank or blank@predicted hypotheses or likelihoods not
identical across all reports (one environment).

**Per variant against the official form, over the K draws** (one-sided level ``ALPHA / 3``, Bonferroni over three; (b) and (c)
both required, an intersection-union test):
(a) wrist: on all six readings of the real-signer span (pooled, left, right; raw and 3 Hz: ``SPAN``, pinned to
    ``reports/wrist_by_signer.json`` sha ``SPAN_SHA``), the mean over draws of each draw's ``wrist_six`` mean of
    ``core_crossfade@predicted`` (``round15_compose_eval --wrist-span-read``, the span's own clip read) inside the span;
(b) likelihood margin (per sentence, likelihood per token minus that of the blank at the form's own length: ``blank@predicted``,
    a capped run's ``blank@capped``): the mean over draws and sentences of variant minus official; two-way percentile bootstrap
    (``BOOT`` resamples, seed 0: draws and sentences resampled independently, each resample's mean over its draws of the
    per-draw sentence mean): lower bound at ``ALPHA / 3`` above ``-LIK_MARGIN``;
(c) BLEU: per draw the corpus-BLEU difference variant minus official on the resampled sentences, averaged over the resampled
    draws; the same bootstrap and level: lower bound above ``-BLEU_MARGIN``;
(d) guard, as A5: recogniser v2's paired own-word recall difference, the same two-way bootstrap, 95% lower bound above
    ``SPOT_FLOOR``.
The t interval over the K per-draw means is reported for (b) and (c) and decides nothing; so is BLEU over the blank at the form's own
length (raw BLEU includes the gain a longer arm gets from a smaller brevity penalty).
A void verdict is written, then the script prints an ALERT line and exits 2.
**Choice:** among variants passing (a)-(d), least frames over all draws, then the higher likelihood-margin point estimate.
None passing: the official form stays.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

FORM = "core_crossfade@predicted"
BLANK_PREDICTED, BLANK_CAPPED = "blank@predicted", "blank@capped"
IDENTICAL_FORMS = ("real", "blank", BLANK_PREDICTED)
OUT = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/w5-variants"
D20_SHA = "d311703b748821822f65f8e65c5e6bd81422d5e16231171f0ab1ea54e185dabe"
CLIPS = 500
CACHE_N = 16
# the cache recipe every draw must hold (round20_word_cache.py settings), the official recipe
R10 = "acquisition/2026-10-17-v1/youtube-asl-v1/round10-mixed-v1/manifest.json"
W14B = "training-runs/tokens-rvq-d0b-prior-r14b-w14b/checkpoints/step-00030000.pt"
W14B_SHA = "0a689471fc6ea90277ba29fd96650119e404da6ccc63907978b9e3edaa71e563"
R14B_SHA = "710a3941dce4abf099a336705203a719f441c8cac5847b0e59ed7679d515eb7d"
RECIPE = dict(mix_key=R10, checkpoint_key=W14B, generator_mix_sha256=R14B_SHA, recognizer_run="sign-recognizer-v3d", samples=16,
              choose=[4, 8, 16])
ATTEMPTS = (1, 2, 3, 4, 5)
PODS = {0: 500, 1: 32, 2: 32, 3: 32}            # pod -> clips of its reproduction check against the stored a10 shard
ARMS = dict(official=(.1, None), v1=(0., None), v2=(0., 1.5), v3=(0., 1.25))
VARIANTS = ("v1", "v2", "v3")
DRAWS = tuple(range(9, 33))
# the rule's constants (reports/w5_variant_rule_DRAFT.md); changed only by the stamped declaration, before any read
# the real-signer span, exactly as stored ("Real-signer wrist span, rerun with clips counted", plan 2026-11-01 17:34 UTC):
# reports/wrist_by_signer.json real_signer_span.span, from scripts/wrist_by_signer.py at 5d38e92 (branch comp-a6)
SPAN_SHA = "78909b935eacb6f0ffd60ce76b330930e38bf914fd362e810f609ab9610b7abb"
SPAN = {"raw": {"pooled": (.85933, 1.54568), "left": (.90985, 1.61506), "right": (.79564, 1.60822)},
        "3hz": {"pooled": (.72822, 1.36361), "left": (.77157, 1.39871), "right": (.67013, 1.28867)}}
LIK_MARGIN = .015             # nats per token
BLEU_MARGIN = .5
SPOT_FLOOR = -.02
ALPHA = .025                  # one-sided, family-wise over the three variants
BOOT = 10000


def report_key(draw: int, attempt: int, arm: str, prefix: str = OUT) -> str:
    return f"{prefix}/draw{draw}-attempt{attempt}-{arm}-r10.json"


def cache_key(draw: int, attempt: int, prefix: str = OUT) -> str:
    return f"{prefix}/draw{draw}-cache/attempt{attempt}/index.json"


def check_key(pod: int, attempt: int, prefix: str = OUT) -> str:
    return f"{prefix}/pod{pod}-attempt{attempt}-check-reproduces.json"


def environment_key(pod: int, attempt: int, prefix: str = OUT) -> str:
    return f"{prefix}/pod{pod}-attempt{attempt}-check-environment.json"


def pod_of(draw: int) -> int:
    """The pod that runs a draw: pod p runs draws p+9, p+13, ... (runpod/fleet/w5_variants.sh)."""
    return (draw - 9) % 4


def margins(report: dict) -> np.ndarray:
    """Per sentence: likelihood of the form minus that of the blank at its own length (NaN where either is missing)."""
    pf = report["likelihood"]["per_form"]
    blank = BLANK_CAPPED if BLANK_CAPPED in pf else BLANK_PREDICTED
    return np.array([np.nan if a is None or b is None else a - b for a, b in zip(pf[FORM], pf[blank])], float)


def check_draws(draws) -> list[int]:
    draws = [int(d) for d in draws]
    if len(set(draws)) != len(draws):
        raise SystemExit(f"a draw is named twice: {sorted(draws)}")
    if sorted(draws) != sorted(DRAWS):
        raise SystemExit(f"the draws are not the declared {DRAWS[0]}..{DRAWS[-1]}: {sorted(draws)}")
    return sorted(draws)


def check_structure(reports: dict, checks: dict, attempts: dict) -> None:
    """Refuse: missing draws or arms, two draws on one cache, a cache not the draw's attempt, unequal clip sets, a pod's
    reproduction or environment check (for that draw's attempt) missing or not exact."""
    for k in DRAWS:
        missing = [a for a in ARMS if a not in reports.get(k, {})]
        if missing:
            raise SystemExit(f"draw {k}: no report of {missing}")
        if attempts.get(k) not in ATTEMPTS:
            raise SystemExit(f"draw {k}: no attempt named")
    caches = {}
    for k in DRAWS:
        for a, rep in reports[k].items():
            c = ((rep.get("settings") or {}).get("round20") or {}).get("word_cache") or {}
            if c.get("draw") != k:
                raise SystemExit(f"draw {k} {a}: its word cache is draw {c.get('draw')}")
            if not str(c.get("key", "")).endswith(f"/draw{k}-cache/attempt{attempts[k]}/index.json"):
                raise SystemExit(f"draw {k} {a}: its word cache {c.get('key')} is not attempt {attempts[k]}'s")
            caches.setdefault(c.get("sha256"), set()).add(k)
    shared = [sorted(v) for v in caches.values() if len(v) > 1]
    if shared:
        raise SystemExit(f"draws on one cache: {shared}")
    first = reports[DRAWS[0]]["official"]
    for k in DRAWS:
        for a, rep in reports[k].items():
            if rep.get("signs") != first.get("signs") or rep.get("references") != first.get("references"):
                raise SystemExit(f"draw {k} {a}: another clip set than draw {DRAWS[0]}'s")
    for k in DRAWS:
        pod, a = pod_of(k), attempts[k]
        clips = PODS[pod]
        c = checks.get((pod, a)) or {}
        r, e = c.get("check") or {}, c.get("environment") or {}
        if r.get("same") is not True or r.get("clips") != clips or r.get("form") != "core_crossfade":
            raise SystemExit(f"draw {k}: pod {pod} attempt {a}'s reproduction check of the stored a10 read ({clips} clips) is missing or not exact")
        if e.get("ok") is not True or e.get("clips") != clips:
            raise SystemExit(f"draw {k}: pod {pod} attempt {a}'s environment check ({clips} clips) is missing or not exact")


def check_recipe(k: int, cache: dict | None) -> list[str]:
    """The draw's cache index (``{"sha256", "settings"}``): the official recipe, gains on, this draw, D20."""
    if not cache:
        return [f"draw {k}: its cache index was not read"]
    st = cache.get("settings") or {}
    wrong = [f"draw {k} cache: {key} {st.get(key)!r} (declared {want!r})" for key, want in RECIPE.items() if st.get(key) != want]
    if st.get("no_decoder_gains"):
        wrong.append(f"draw {k} cache: decoded without gains")
    if st.get("draw") != k:
        wrong.append(f"draw {k} cache: draw {st.get('draw')}")
    if (st.get("sentences") or {}).get("sha256") != D20_SHA:
        wrong.append(f"draw {k} cache: not D20's entries")
    return wrong


def check_arm(k: int, name: str, report: dict, cache: dict | None = None) -> list[str]:
    s = report.get("settings") or {}
    r = s.get("round20") or {}
    margin, cap = ARMS[name]
    wrong = []
    if cache is not None and (r.get("word_cache") or {}).get("sha256") != cache.get("sha256"):
        wrong.append(f"draw {k} {name}: its word cache hash is not the stored cache index's")
    if s.get("core_margin") != margin:
        wrong.append(f"draw {k} {name}: core_margin {s.get('core_margin')} (declared {margin})")
    if r.get("core_squeeze_cap") != cap:
        wrong.append(f"draw {k} {name}: core_squeeze_cap {r.get('core_squeeze_cap')} (declared {cap})")
    cache = r.get("word_cache") or {}
    if cache.get("n") != CACHE_N or cache.get("no_decoder_gains"):
        wrong.append(f"draw {k} {name}: word cache n {cache.get('n')} (declared best of {CACHE_N}, gains on)")
    if not r.get("predicted_duration") or (r.get("sentences") or {}).get("sha256") != D20_SHA:
        wrong.append(f"draw {k} {name}: not D20 at predicted timing")
    if s.get("clips") != CLIPS or len(report.get("references") or ()) != CLIPS:
        wrong.append(f"draw {k} {name}: {s.get('clips')} clips, not {CLIPS}")
    if not r.get("wrist_span_read") or FORM not in (report.get("wrist_six") or {}):
        wrong.append(f"draw {k} {name}: no span read (--wrist-span-read)")
    if s.get("timing") != "sign-fitted" or r.get("retime") != "reference" or s.get("recognizer_run") != "sign-recognizer-v2":
        wrong.append(f"draw {k} {name}: timing, retime or recogniser not as declared")
    if FORM not in report.get("forms", {}):
        wrong.append(f"draw {k} {name}: no {FORM}")
    return wrong


def void_reasons(reports: dict, caches: dict) -> list[str]:
    from round20_compare import check_pairable
    wrong = [w for k in DRAWS for w in check_recipe(k, caches.get(k))]
    wrong += [w for k in DRAWS for name, rep in reports[k].items() for w in check_arm(k, name, rep, caches.get(k))]
    if wrong:
        return wrong
    ref = reports[DRAWS[0]]["official"]
    for k in DRAWS:
        off = reports[k]["official"]
        for name in VARIANTS:
            declared = ("core_margin",) + (("core_squeeze_cap",) if ARMS[name][1] is not None else ())
            try:
                check_pairable(reports[k][name], off, declared)
            except SystemExit as error:
                wrong.append(f"draw {k} {name}: {error}")
        for name, rep in reports[k].items():
            for f in IDENTICAL_FORMS:
                if rep["forms"][f]["hypotheses"] != ref["forms"][f]["hypotheses"]:
                    wrong.append(f"draw {k} {name}: {f} hypotheses differ (another environment)")
                if rep["likelihood"]["per_form"][f] != ref["likelihood"]["per_form"][f]:
                    wrong.append(f"draw {k} {name}: {f} likelihoods differ (another environment)")
    return wrong


def resamples(K: int, S: int, boot: int, seed: int = 0):
    """The two-way bootstrap's resamples: (draw indices (boot, K), sentence weights (boot, S)), drawn independently."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, K, (boot, K))
    sentences = rng.integers(0, S, (boot, S))
    weights = np.stack([np.bincount(row, minlength=S) for row in sentences]).astype(float)
    return draws, weights


def t_interval(per_draw: np.ndarray, level: float) -> dict:
    from scipy.stats import t
    K = len(per_draw)
    se = float(per_draw.std(ddof=1) / np.sqrt(K))
    q = float(t.ppf(1 - level, K - 1))
    return dict(se=round(se, 6), lower_adjusted=round(float(per_draw.mean()) - q * se, 6))


def twoway_mean(D: np.ndarray, *, boot: int, level: float, seed: int = 0) -> dict:
    """``D`` (K draws, S sentences; NaN where missing): the mean over draws of each draw's sentence mean, with the two-way
    percentile bootstrap: each resample takes K draws and S sentences with replacement, independently."""
    D = np.asarray(D, float)
    K, S = D.shape
    ok = np.isfinite(D)
    vals = np.where(ok, D, 0.)
    draws, w = resamples(K, S, boot, seed)
    num, den = vals @ w.T, ok.astype(float) @ w.T            # (K, boot): per-draw weighted sums
    per = num / den
    means = np.take_along_axis(per, draws.T, axis=0).mean(0)
    per_draw = np.nanmean(np.where(ok, D, np.nan), axis=1)
    point = float(per_draw.mean())
    return dict(difference=round(point, 6), lower_adjusted=round(float(np.percentile(means, 100 * level)), 6),
                ci95=[round(float(np.percentile(means, 2.5)), 6), round(float(np.percentile(means, 97.5)), 6)],
                se=round(float(means.std(ddof=1)), 6), draws=K, sentences=S, per_draw=[round(float(x), 6) for x in per_draw],
                t=t_interval(per_draw, level))


def twoway_bleu(hyps_a: list, hyps_b: list, refs, *, boot: int, level: float, seed: int = 0) -> dict:
    """Per draw k the corpus-BLEU difference a_k - b_k; the mean over draws, with the same two-way bootstrap (each resample's
    sentences weight every draw's statistics; its draws average them)."""
    from sentence_exposure_diagnostic import bleu_from_stats, bleu_stats
    A = np.stack([bleu_stats(h, refs) for h in hyps_a])          # (K, S, D)
    B = np.stack([bleu_stats(h, refs) for h in hyps_b])
    K, S = A.shape[:2]
    per_draw = np.array([bleu_from_stats(A[k].sum(0)) - bleu_from_stats(B[k].sum(0)) for k in range(K)])
    draws, w = resamples(K, S, boot, seed)
    means = np.empty(boot)
    for b in range(boot):
        sa, sb = np.einsum("s,ksd->kd", w[b], A), np.einsum("s,ksd->kd", w[b], B)
        diff = np.array([bleu_from_stats(sa[k]) - bleu_from_stats(sb[k]) for k in range(K)])
        means[b] = diff[draws[b]].mean()
    return dict(difference=round(float(per_draw.mean()), 4), lower_adjusted=round(float(np.percentile(means, 100 * level)), 4),
                ci95=[round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)],
                se=round(float(means.std(ddof=1)), 4), draws=K, per_draw=[round(float(x), 4) for x in per_draw],
                t=t_interval(per_draw, level))


def recalls(report: dict, shards) -> np.ndarray | None:
    from round20_compare import shard_recalls
    if shards is None:
        return None
    r = shard_recalls(report, shards, FORM)
    return None if r is None else np.array([np.nan if x is None else x for x in r], float)


def frames(report: dict) -> int:
    return int(sum(((r["plans"].get("core_crossfade") or {}).get("predicted") or {}).get("frames", 0) for r in report["per_clip"]))


def verdict(reports: dict, shards: dict, checks: dict, caches: dict, attempts: dict, *, boot: int = BOOT,
            declared: str | None = None) -> dict:
    """``reports`` / ``shards``: {draw: {arm: merged report / its shards}}; ``checks``: {(pod, attempt): {"check", "environment"}};
    ``caches``: {draw: {"sha256", "settings"}} of each draw's cache index; ``attempts``: {draw: the attempt read}."""
    check_structure(reports, checks, attempts)
    level = ALPHA / len(VARIANTS)
    out = dict(kind="w5-variant-verdict", declared=declared, form=FORM, draws=list(DRAWS),
               rule=dict(span=SPAN, span_sha256=SPAN_SHA, likelihood_margin=LIK_MARGIN, bleu_margin=BLEU_MARGIN,
                         spotting_floor=SPOT_FLOOR, alpha_one_sided=ALPHA, variants=len(VARIANTS), level_per_variant=level,
                         bootstrap=boot, resampling="two-way: draws and sentences, independently",
                         choice="least frames over all draws, then the higher likelihood margin"),
               attempts={str(k): attempts[k] for k in DRAWS},
               reproduction_checks={f"pod{p}-attempt{a}": dict(clips=(c.get("check") or {}).get("clips"),
                                                               main_hypotheses_differ=len((c.get("check") or {}).get("main_hypotheses_differ") or []),
                                                               environment_ok=(c.get("environment") or {}).get("ok"))
                                    for (p, a), c in checks.items()})
    void = void_reasons(reports, caches)
    if void:
        return dict(out, void=True, void_reasons=void, adopted=None, passed=[])
    refs = reports[DRAWS[0]]["official"]["references"]
    m_off = np.stack([margins(reports[k]["official"]) for k in DRAWS])
    f_off = sum(frames(reports[k]["official"]) for k in DRAWS)

    def six(arm):
        return {rate: {side: round(float(np.mean([reports[k][arm]["wrist_six"][FORM][rate][side] for k in DRAWS])), 5)
                       for side in SPAN[rate]} for rate in SPAN}

    def inside(value):
        return {rate: {side: bool(SPAN[rate][side][0] <= value[rate][side] <= SPAN[rate][side][1]) for side in SPAN[rate]} for rate in SPAN}

    def blank_hyps(rep):
        return rep["forms"][BLANK_CAPPED if BLANK_CAPPED in rep["forms"] else BLANK_PREDICTED]["hypotheses"]
    w_off = six("official")
    arms = {"official": dict(wrist_six=w_off, wrist_inside=inside(w_off), likelihood_margin=round(float(np.nanmean(m_off)), 6),
                             bleu_per_draw=[reports[k]["official"]["forms"][FORM]["bleu"] for k in DRAWS], frames=f_off)}
    passed = []
    for name in VARIANTS:
        m_v = np.stack([margins(reports[k][name]) for k in DRAWS])
        lik = twoway_mean(m_v - m_off, boot=boot, level=level)
        bleu = twoway_bleu([reports[k][name]["forms"][FORM]["hypotheses"] for k in DRAWS],
                           [reports[k]["official"]["forms"][FORM]["hypotheses"] for k in DRAWS], refs, boot=boot, level=level)
        rv = [recalls(reports[k][name], shards.get(k, {}).get(name)) for k in DRAWS]
        ro = [recalls(reports[k]["official"], shards.get(k, {}).get("official")) for k in DRAWS]
        spot = (twoway_mean(np.stack(rv) - np.stack(ro), boot=boot, level=.025)
                if all(x is not None for x in rv + ro) else None)
        guard_lb = spot["ci95"][0] if spot else None
        w = six(name)
        ins = inside(w)
        # report only: BLEU over the blank at the form's own length, against the official form's over its own
        own = twoway_bleu([reports[k][name]["forms"][FORM]["hypotheses"] for k in DRAWS],
                          [blank_hyps(reports[k][name]) for k in DRAWS], refs, boot=boot, level=level)
        own_off = twoway_bleu([reports[k]["official"]["forms"][FORM]["hypotheses"] for k in DRAWS],
                              [blank_hyps(reports[k]["official"]) for k in DRAWS], refs, boot=boot, level=level)
        checks_ = dict(wrist_inside_span=all(v for rate in ins.values() for v in rate.values()),
                       likelihood_non_inferior=bool(lik["lower_adjusted"] > -LIK_MARGIN),
                       bleu_non_inferior=bool(bleu["lower_adjusted"] > -BLEU_MARGIN),
                       spotting_guard=bool(guard_lb is not None and guard_lb > SPOT_FLOOR))
        f = sum(frames(reports[k][name]) for k in DRAWS)
        arms[name] = dict(checks=checks_, passes=all(checks_.values()), wrist_six=w, wrist_inside=ins,
                          bleu_over_own_length_blank=dict(report_only=True, variant=own["difference"], official=own_off["difference"],
                                                          difference=round(own["difference"] - own_off["difference"], 4)),
                          likelihood_margin=round(float(np.nanmean(m_v)), 6), likelihood_margin_vs_official=lik,
                          bleu_vs_official=bleu, spotting_vs_official=spot, spotting_guard_lower_bound=guard_lb,
                          frames=f, length_over_official=round(f / f_off, 4))
        if arms[name]["passes"]:
            passed.append(name)
    adopted = min(passed, key=lambda n: (arms[n]["frames"], -arms[n]["likelihood_margin_vs_official"]["difference"])) if passed else None
    return dict(out, void=False, arms=arms, passed=passed, adopted=adopted,
                outcome=(f"{adopted} becomes the official composition form" if adopted else "none passes: the official form stays"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--prefix", default=OUT, help="where the draws' reports and the pods' checks are stored")
    p.add_argument("--draws", default=f"{DRAWS[0]}-{DRAWS[-1]}", help="the declared draws: FIRST-LAST or a comma list")
    p.add_argument("--declared", required=True, help="the plan commit that declares the stamped rule")
    p.add_argument("--bootstrap", type=int, default=BOOT)
    p.add_argument("--store", default="r2")
    p.add_argument("--output-key")
    p.add_argument("--output-file")
    args = p.parse_args(argv)
    if not (args.output_key or args.output_file):
        p.error("give --output-key or --output-file")
    if "-" in args.draws and "," not in args.draws:
        a, b = (int(x) for x in args.draws.split("-"))
        draws = list(range(a, b + 1))
    else:
        draws = [int(x) for x in args.draws.split(",") if x]
    draws = check_draws(draws)
    from round20_compare import report_shards
    from train_text_to_motion import make_store
    store = make_store(args.store)
    if args.output_key and store.exists(args.output_key):
        raise SystemExit(f"{args.output_key} exists: refusing to overwrite")
    if args.output_file and Path(args.output_file).exists():
        raise SystemExit(f"{args.output_file} exists: refusing to overwrite")
    import hashlib
    if hashlib.sha256(store.get(W14B)).hexdigest() != W14B_SHA:
        raise SystemExit(f"{W14B} differs from its pin: the draws' generator is not the declared one")
    reports, shards, keys, attempts, caches, checks, partial = {}, {}, {}, {}, {}, {}, {}
    for k in draws:
        held = {a: [arm for arm in ARMS if store.exists(report_key(k, a, arm, args.prefix))] for a in ATTEMPTS}
        complete = [a for a, arms in held.items() if len(arms) == len(ARMS)]
        ignored = {a: arms for a, arms in held.items() if arms and len(arms) < len(ARMS)}
        if ignored:
            partial[str(k)] = {str(a): arms for a, arms in ignored.items()}
        if len(complete) != 1:
            raise SystemExit(f"draw {k}: {'no attempt holds' if not complete else f'attempts {complete} each hold'} all four arms")
        a = attempts[k] = complete[0]
        for arm in ARMS:
            key = report_key(k, a, arm, args.prefix)
            reports.setdefault(k, {})[arm] = json.loads(store.get(key))
            shards.setdefault(k, {})[arm] = report_shards(store, key, reports[k][arm], None)
            keys[f"{k}:{arm}"] = key
        raw = store.get(cache_key(k, a, args.prefix)) if store.exists(cache_key(k, a, args.prefix)) else None
        caches[k] = dict(sha256=hashlib.sha256(raw).hexdigest(), settings=json.loads(raw)["settings"]) if raw else None
        pod = pod_of(k)
        if (pod, a) not in checks:
            ck, ek = check_key(pod, a, args.prefix), environment_key(pod, a, args.prefix)
            checks[(pod, a)] = dict(check=json.loads(store.get(ck)) if store.exists(ck) else None,
                                    environment=json.loads(store.get(ek)) if store.exists(ek) else None)
    out = dict(verdict(reports, shards, checks, caches, attempts, boot=args.bootstrap, declared=args.declared), keys=keys,
               ignored_partial_attempts=partial)
    if partial:
        print(f"w5 verdict: partial attempts ignored (their merged arms): {json.dumps(partial)}", flush=True)
    data = json.dumps(out, indent=1).encode()
    if args.output_file:
        with open(args.output_file, "xb") as f:
            f.write(data)
    if args.output_key:
        store.put(args.output_key, data)
    print(json.dumps({k: out.get(k) for k in ("void", "void_reasons", "passed", "adopted", "outcome")}), flush=True)
    if out.get("void"):
        print(f"ALERT w5 verdict VOID: {'; '.join(out['void_reasons'][:5])}", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
