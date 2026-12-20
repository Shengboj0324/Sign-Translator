"""W5 phase 2: the verdict of the variant read on D20 (reports/w5_variant_rule_DRAFT.md; a DRAFT until the owner stamps it
and an independent review approves). Reads four stored merged reports of ``round15_compose_eval.py`` (official, v1, v2,
v3, all ``core_crossfade@predicted`` from the same word cache on one pod) and their shards. Writes one JSON, write-once.
Decides nothing beyond the rule below; every other number is report only.

**Arms** (``ARMS``: each report's settings must be exactly these): official ``--core-margin 0.1``; v1 ``--core-margin 0``;
v2 ``--core-margin 0 --core-squeeze-cap 1.5``; v3 ``--core-margin 0 --core-squeeze-cap 1.25``. Every other setting equal
(``round20_compare.check_pairable`` with only the declared differences), W14b best of 16 from ``cache-w14b-r10``, D20's 500.

**Void** (no arm adopted, the reason recorded): a setting not as declared; real, blank or blank@predicted hypotheses or
likelihoods not identical across the four reports (one pod, one environment); fewer than 500 clips.

**Per variant against the official form** (one-sided level ``ALPHA / 3`` for each of the three variants, Bonferroni; the
two instrument conditions are both required, an intersection-union test, so no further split):
(a) wrist: the merged report's mean raw pooled wrist speed of ``core_crossfade@predicted`` (``keypoint_statistics``,
    shoulder widths per second) inside ``SPAN`` (an exact property of the composed states; reported with all six
    readings elsewhere);
(b) likelihood margin, per sentence the reference log-likelihood per token minus that of the blank at the form's own
    length (``blank@predicted``; a capped run's ``blank@capped``); the mean paired difference variant - official,
    percentile bootstrap over sentences (``BOOT`` resamples, seed 0): lower bound at ``100 x ALPHA / 3`` percent above
    ``-LIK_MARGIN``;
(c) BLEU: the paired corpus-BLEU difference (``sentence_exposure_diagnostic``'s draws, seed 0, ``BOOT``): the same
    adjusted lower bound above ``-BLEU_MARGIN``;
(d) guard, as every Round 20 composition rule: recogniser v2's paired recall difference, 95% lower bound above
    ``SPOT_FLOOR`` (``round20_compare.spotting_guard``).
**Choice:** among variants passing (a)-(d), least length added over the official form (pooled frames), then the higher
likelihood-margin point estimate. None passing: the official form stays.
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
CACHE = dict(key="acquisition/2026-10-17-v1/youtube-asl-v1/round20/phase-a/cache-w14b-r10/index.json",
             sha256="d316d544b3a76099e6b5960a8c521ec57aa232f583379b09043b8ec17fc9756a", n=16)
D20_SHA = "d311703b748821822f65f8e65c5e6bd81422d5e16231171f0ab1ea54e185dabe"
CLIPS = 500
ARMS = dict(official=(.1, None), v1=(0., None), v2=(0., 1.5), v3=(0., 1.25))
VARIANTS = ("v1", "v2", "v3")
# the DRAFT rule's constants (reports/w5_variant_rule_DRAFT.md); changed only by the stamped declaration, before any read
SPAN = (.859, 1.546)          # raw pooled, "Real-signer wrist span, rerun with clips counted" (plan, 2026-11-01 17:34 UTC)
LIK_MARGIN = .020             # nats per token
BLEU_MARGIN = .5
SPOT_FLOOR = -.02
ALPHA = .025                  # one-sided, family-wise over the three variants
BOOT = 10000


def margins(report: dict) -> np.ndarray:
    """Per sentence: likelihood of the form minus that of the blank at its own length (NaN where either is missing)."""
    pf = report["likelihood"]["per_form"]
    blank = BLANK_CAPPED if BLANK_CAPPED in pf else BLANK_PREDICTED
    return np.array([np.nan if a is None or b is None else a - b for a, b in zip(pf[FORM], pf[blank])], float)


def check_arm(name: str, report: dict) -> list[str]:
    s = report.get("settings") or {}
    r = s.get("round20") or {}
    margin, cap = ARMS[name]
    wrong = []
    if s.get("core_margin") != margin:
        wrong.append(f"{name}: core_margin {s.get('core_margin')} (declared {margin})")
    if r.get("core_squeeze_cap") != cap:
        wrong.append(f"{name}: core_squeeze_cap {r.get('core_squeeze_cap')} (declared {cap})")
    cache = r.get("word_cache") or {}
    if (cache.get("key"), cache.get("sha256"), cache.get("n")) != (CACHE["key"], CACHE["sha256"], CACHE["n"]) or cache.get("no_decoder_gains"):
        wrong.append(f"{name}: word cache {cache.get('key')} n {cache.get('n')} (declared W14b best of 16, gains on)")
    if not r.get("predicted_duration") or (r.get("sentences") or {}).get("sha256") != D20_SHA:
        wrong.append(f"{name}: not D20 at predicted timing")
    if s.get("clips") != CLIPS or len(report.get("references") or ()) != CLIPS:
        wrong.append(f"{name}: {s.get('clips')} clips, not {CLIPS}")
    if s.get("timing") != "sign-fitted" or r.get("retime") != "reference" or s.get("recognizer_run") != "sign-recognizer-v2":
        wrong.append(f"{name}: timing, retime or recogniser not as declared")
    if FORM not in report.get("forms", {}):
        wrong.append(f"{name}: no {FORM}")
    return wrong


def void_reasons(reports: dict) -> list[str]:
    from round20_compare import check_pairable
    wrong = [w for name, rep in reports.items() for w in check_arm(name, rep)]
    if wrong:
        return wrong
    off = reports["official"]
    for name in VARIANTS:
        declared = ("core_margin",) + (("core_squeeze_cap",) if ARMS[name][1] is not None else ())
        try:
            check_pairable(reports[name], off, declared)
        except SystemExit as error:
            wrong.append(f"{name}: {error}")
        for f in IDENTICAL_FORMS:
            if reports[name]["forms"][f]["hypotheses"] != off["forms"][f]["hypotheses"]:
                wrong.append(f"{name}: {f} hypotheses differ from the official arm's (another environment)")
            if reports[name]["likelihood"]["per_form"][f] != off["likelihood"]["per_form"][f]:
                wrong.append(f"{name}: {f} likelihoods differ from the official arm's (another environment)")
    return wrong


def lower(values: np.ndarray, level: float) -> float:
    return float(np.percentile(values, 100 * level))


def paired_likelihood(a: np.ndarray, b: np.ndarray, *, boot: int, level: float) -> dict:
    ok = np.isfinite(a) & np.isfinite(b)
    d = (a - b)[ok]
    rng = np.random.default_rng(0)
    means = d[rng.integers(0, len(d), (boot, len(d)))].mean(1)
    return dict(difference=round(float(d.mean()), 5), lower_adjusted=round(lower(means, level), 5),
                ci95=[round(lower(means, .025), 5), round(lower(means, .975), 5)], n=int(len(d)),
                se=round(float(d.std(ddof=1) / np.sqrt(len(d))), 5))


def paired_bleu(hyps_a, hyps_b, refs, *, boot: int, level: float) -> dict:
    from sentence_exposure_diagnostic import _draws, bleu_from_stats, bleu_stats
    a, b = bleu_stats(hyps_a, refs), bleu_stats(hyps_b, refs)
    point = bleu_from_stats(a.sum(0)) - bleu_from_stats(b.sum(0))
    diffs = np.array([bleu_from_stats(a[i].sum(0)) - bleu_from_stats(b[i].sum(0)) for i in _draws(len(refs), 0, boot)])
    return dict(difference=round(float(point), 4), lower_adjusted=round(lower(diffs, level), 4),
                ci95=[round(lower(diffs, .025), 4), round(lower(diffs, .975), 4)], se=round(float(diffs.std(ddof=1)), 4))


def frames(report: dict) -> int:
    rows = report["per_clip"]
    return int(sum(((r["plans"].get("core_crossfade") or {}).get("predicted") or {}).get("frames", 0) for r in rows))


def verdict(reports: dict, shards: dict, *, boot: int = BOOT, declared: str | None = None) -> dict:
    from round20_compare import spotting_guard
    out = dict(kind="w5-variant-verdict", declared=declared, form=FORM,
               rule=dict(span_raw_pooled=list(SPAN), likelihood_margin=LIK_MARGIN, bleu_margin=BLEU_MARGIN,
                         spotting_floor=SPOT_FLOOR, alpha_one_sided=ALPHA, variants=len(VARIANTS),
                         level_per_variant=ALPHA / len(VARIANTS), bootstrap=boot,
                         choice="least length added over the official form, then the higher likelihood margin"))
    void = void_reasons(reports)
    if void:
        return dict(out, void=True, void_reasons=void, adopted=None, passed=[])
    level = ALPHA / len(VARIANTS)
    off = reports["official"]
    refs = off["references"]
    m_off = margins(off)
    f_off = frames(off)
    arms = {"official": dict(wrist_raw_pooled=off["motion"][FORM]["wrist_speed"],
                             wrist_ratio_to_real=off["motion_ratio_to_real"][FORM]["wrist_speed"],
                             likelihood_margin=round(float(np.nanmean(m_off)), 5), bleu=off["forms"][FORM]["bleu"],
                             frames=f_off, seconds_over_reference=off["predicted_timing"]["forms"][FORM]["seconds_over_reference"]["pooled"])}
    passed = []
    for name in VARIANTS:
        rep = reports[name]
        wrist = rep["motion"][FORM]["wrist_speed"]
        lik = paired_likelihood(margins(rep), m_off, boot=boot, level=level)
        bleu = paired_bleu(rep["forms"][FORM]["hypotheses"], off["forms"][FORM]["hypotheses"], refs, boot=boot, level=level)
        guard = spotting_guard(rep, FORM, off, FORM, shards.get(name), shards.get("official"), boot=1000)
        guard_lb = guard["difference"]["ci95"][0] if guard.get("available") else None
        checks = dict(wrist_inside_span=bool(wrist is not None and SPAN[0] <= wrist <= SPAN[1]),
                      likelihood_non_inferior=bool(lik["lower_adjusted"] > -LIK_MARGIN),
                      bleu_non_inferior=bool(bleu["lower_adjusted"] > -BLEU_MARGIN),
                      spotting_guard=bool(guard_lb is not None and guard_lb > SPOT_FLOOR))
        f = frames(rep)
        arms[name] = dict(checks=checks, passes=all(checks.values()), wrist_raw_pooled=wrist,
                          wrist_ratio_to_real=rep["motion_ratio_to_real"][FORM]["wrist_speed"],
                          likelihood_margin=round(float(np.nanmean(margins(rep))), 5), likelihood_margin_vs_official=lik,
                          bleu=rep["forms"][FORM]["bleu"], bleu_vs_official=bleu, spotting_guard=guard,
                          spotting_guard_lower_bound=guard_lb, frames=f, length_over_official=round(f / f_off, 4),
                          seconds_over_reference=rep["predicted_timing"]["forms"][FORM]["seconds_over_reference"]["pooled"])
        if arms[name]["passes"]:
            passed.append(name)
    adopted = min(passed, key=lambda n: (arms[n]["frames"], -arms[n]["likelihood_margin_vs_official"]["difference"])) if passed else None
    return dict(out, void=False, arms=arms, passed=passed, adopted=adopted,
                outcome=(f"{adopted} becomes the official composition form" if adopted else "none passes: the official form stays"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for name in ARMS:
        p.add_argument(f"--{name}", required=True, help=f"the {name} arm's merged report key (its shards: <key>-shard<s>.json)")
    p.add_argument("--declared", required=True, help="the plan commit that declares the stamped rule")
    p.add_argument("--bootstrap", type=int, default=BOOT)
    p.add_argument("--store", default="r2")
    p.add_argument("--output-key")
    p.add_argument("--output-file")
    args = p.parse_args(argv)
    if not (args.output_key or args.output_file):
        p.error("give --output-key or --output-file")
    from round20_compare import report_shards
    from train_text_to_motion import make_store
    store = make_store(args.store)
    if args.output_key and store.exists(args.output_key):
        raise SystemExit(f"{args.output_key} exists: refusing to overwrite")
    if args.output_file and Path(args.output_file).exists():
        raise SystemExit(f"{args.output_file} exists: refusing to overwrite")
    keys = {name: getattr(args, name) for name in ARMS}
    reports = {name: json.loads(store.get(k)) for name, k in keys.items()}
    shards = {name: report_shards(store, k, reports[name], None) for name, k in keys.items()}
    out = dict(verdict(reports, shards, boot=args.bootstrap, declared=args.declared), keys=keys)
    data = json.dumps(out, indent=1).encode()
    if args.output_file:
        with open(args.output_file, "xb") as f:
            f.write(data)
    if args.output_key:
        store.put(args.output_key, data)
    print(json.dumps({k: out.get(k) for k in ("void", "void_reasons", "passed", "adopted", "outcome")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
