"""ASL order against English order on ASLLRP: word-order, topic, wh, negation, conditional and NMM-span statistics,
and the corpus check of the opt-in ASL-order planner (``signtranslator/planning/asl_order.py``).

Measurement only (docs/research/grammar_redesign.md, section 2): nothing is trained, generated or read by an
instrument, and no declared read is involved. Mac only.

**Inputs** (read-only, local files; never uploaded, never committed: ASLLRP Data Terms of Use, research only, no
redistribution):
- ``--pairs-file``: ``derived/asllrp-dai2-v1/english-gloss-v1/pairs.json`` (``build_asllrp_english_gloss.py``): per
  utterance the English translation, the main-entry glosses, the dominant-hand surface tokens and the grammatical NMM
  spans (``markers``: tier, label, surface tokens ``token_start`` .. ``token_end - 1``);
- ``--utterances-file``: ``derived/signbank-v1/utterances.json``: the signs in time order with their frames.

**Partitions.** Train and val only (signer-disjoint: val Jonathan). **The test partition (Ben) is counted, never read**
(``asllrp_gloss_corpus.build_corpus`` drops it before any field is used). Rules are fitted on train; val is reported
beside it and fits nothing.

**Alignment** is round 15's (``asllrp_gloss_corpus.align``: each gloss's English forms matched one-to-one to the
English tokens, nearest to its proportional position). Its tokens split contractions (``don't`` -> do not); every
aligned token is mapped back to its source token in ``nmm_layer.tokenize``'s index space (``source_index``), the space
the planner works in.

**Output** (``--output-file``, write-once): aggregate statistics only. No English sentence, gloss sequence or utterance
id is written, so the report can be committed (``reports/asl_order_stats.json``).
"""
from __future__ import annotations

import argparse
import collections
import difflib
import json
import random
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import asllrp_gloss_corpus as agc  # noqa: E402
from signtranslator.grammar import nmm_layer  # noqa: E402
from signtranslator.planning import asl_order  # noqa: E402

SEED = 20261228
BOOTSTRAP = 2000

# ---- sign classes (main-entry glosses, handshape prefixes stripped) --------------------------------------------------

WH_SIGNS = {"WHAT", "WHERE", "WHO", "WHY", "HOW", "WHEN", "WHICH", "HOW-MANY", "HOW-MUCH", "FOR-FOR", "WHAT-FOR"}
NEG_SIGNS = {"NOT", "NONE/NOTHING", "NONE", "NOTHING", "#NO", "NO", "NEVER", "NOT-YET", "CANNOT", "CAN'T", "NOT+MUST",
             "DON'T-WANT", "DON'T-LIKE", "DON'T-KNOW", "NOT-MIND", "NONE/NOTHING+ONE"}
TIME_ANCHOR_SIGNS = {"TOMORROW", "YESTERDAY", "TODAY", "NOW", "PAST+NIGHT", "RECENT-PAST", "LONG-AGO", "PAST",
                     "NEXT-WEEK", "LAST-YEAR", "LAST-WEEK", "UP-TO-NOW", "LATER", "LATER_2", "MORNING", "MONDAY",
                     "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY", "EVERY-YEAR", "EVERYDAY",
                     "TONIGHT", "NEXT-YEAR", "ONE-WEEK", "TWO-WEEK", "AFTERNOON", "NIGHT", "EVERY-MONDAY", "BEFORE"}
ASPECT_SIGNS = {"FUTURE", "FINISH", "NOT-YET", "WILL"}
MODAL_SIGNS = {"MUST", "CAN", "SHOULD", "CANNOT", "NEED", "MAYBE"}
COND_SIGNS = {"#IF", "IF", "SUPPOSE", "#WHEN", "DURING/WHILE"}
_PREFIX = re.compile(r"^(?:\([^)]*\)(?:alt\.)?)+")


def base(gloss: str) -> str:
    return _PREFIX.sub("", gloss or "")


def sign_class(sign: dict) -> str:
    g = base(sign["gloss"])
    if g in WH_SIGNS or re.search(r"\\what\\", g, flags=re.I):
        return "wh"
    if g in NEG_SIGNS or "NEG" in g or re.search(r"\\(wave no|no more)\\", g):
        return "negation"
    if g in TIME_ANCHOR_SIGNS:
        return "time"
    if g in ASPECT_SIGNS:
        return "aspect"
    if g in MODAL_SIGNS:
        return "modal"
    if g in COND_SIGNS:
        return "conditional"
    if sign.get("category") == "index":
        return "index"
    return sign.get("category") or "lexical"


# ---- helpers ------------------------------------------------------------------------------------------------------------

def summary(values) -> dict | None:
    v = sorted(x for x in values if x is not None)
    if not v:
        return None
    q = lambda f: v[min(len(v) - 1, int(f * (len(v) - 1) + .5))]  # noqa: E731
    return dict(n=len(v), mean=round(statistics.fmean(v), 4), median=round(statistics.median(v), 4),
                p25=round(q(.25), 4), p75=round(q(.75), 4))


def share(k, n) -> dict:
    return dict(k=k, n=n, share=round(k / n, 4) if n else None)


def bootstrap_mean_ci(values, seed=SEED) -> list | None:
    v = list(values)
    if len(v) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(v, k=len(v))) for _ in range(BOOTSTRAP))
    return [round(means[int(.025 * BOOTSTRAP)], 4), round(means[int(.975 * BOOTSTRAP) - 1], 4)]


def source_index(text: str) -> list[int]:
    """For each ``agc.english_tokens`` token, the index of the ``nmm_layer.tokenize`` token it came from."""
    out = []
    for i, t in enumerate(agc.normalise(text)):
        if t in agc._IRREGULAR_NOT:
            out += [i, i]
            continue
        for suffix, _ in agc._CONTRACTIONS:
            if t.endswith(suffix) and len(t) > len(suffix):
                out += [i, i]
                break
        else:
            out.append(i)
    return out


def norm_surface(tok: str) -> str:
    t = tok.replace("_", "").replace('"', "").replace("\\", "")
    return re.sub(r"\s+", "", t)


def surface_to_signs(surface: list[str], signs: list[dict]) -> list[int | None]:
    """Each surface token's sign index (difflib matching of normalised labels), or None."""
    a = [norm_surface(t) for t in surface]
    b = [norm_surface(s.get("occurrence") or s["gloss"]) for s in signs]
    out: list[int | None] = [None] * len(a)
    for block in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_matching_blocks():
        for k in range(block.size):
            out[block.a + k] = block.b + k
    return out


def ranks(values):
    order = sorted(range(len(values)), key=lambda i: values[i])
    r = [0] * len(values)
    for k, i in enumerate(order):
        r[i] = k
    return r


# ---- per-utterance analysis -------------------------------------------------------------------------------------------

def analyse(rec: dict) -> dict:
    """Alignment, classes and marker geometry of one corpus record."""
    tokens = agc.english_tokens(rec["english"])
    src = source_index(rec["english"])
    forms = [agc.english_forms(s) for s in rec["signs"]]
    spans = agc.align_spans(tokens, forms)
    classes = [sign_class(s) for s in rec["signs"]]
    aligned = [i for i, sp in enumerate(spans) if sp is not None]
    eng_pos = {i: spans[i][0] for i in aligned}
    units = [asl_order.Unit(rec["signs"][i]["gloss"], src[spans[i][0]], src[spans[i][0] + spans[i][1] - 1])
             for i in aligned]
    s2s = surface_to_signs(rec["surface"], rec["signs"])
    markers = []
    for m in rec["markers"]:
        if m.get("token_start") is None:
            continue
        cov = [s2s[k] for k in range(m["token_start"], m["token_end"]) if k < len(s2s) and s2s[k] is not None]
        markers.append(dict(tier=m["tier"], label=m["label"], t0=m["token_start"], t1=m["token_end"],
                            signs=(min(cov), max(cov)) if cov else None))
    return dict(rec=rec, tokens=tokens, spans=spans, classes=classes, aligned=aligned, eng_pos=eng_pos, units=units,
                markers=markers, n_surface=len(rec["surface"]))


# ---- statistics ---------------------------------------------------------------------------------------------------------

def order_statistics(items) -> dict:
    taus, exact, conc, disc = [], 0, 0, 0
    by_collection = collections.defaultdict(list)
    for it in items:
        k = agc.kendall_tau([it["eng_pos"][i] for i in it["aligned"]])
        if k is None:
            continue
        taus.append(k[0])
        exact += k[2] == 0
        conc += k[1]
        disc += k[2]
        by_collection[it["rec"]["collection"]].append(k[0])
    return dict(utterances_with_2_aligned=len(taus), exact_english_order=share(exact, len(taus)),
                mean_tau=round(statistics.fmean(taus), 4) if taus else None, tau_ci95=bootstrap_mean_ci(taus),
                discordant_pairs=share(disc, conc + disc),
                aligned_sign_share=share(sum(len(i["aligned"]) for i in items), sum(len(i["classes"]) for i in items)),
                by_collection={c: dict(n=len(v), mean_tau=round(statistics.fmean(v), 4),
                                       exact=round(sum(t == 1 for t in v) / len(v), 4))
                               for c, v in sorted(by_collection.items())})


def class_shift_statistics(items) -> dict:
    """Per sign class: where the class sits in ASL (first / last sign) and, for aligned signs, its rank shift
    (ASL rank - English rank among the utterance's aligned signs; > 0 = later in ASL than in English)."""
    out = {}
    per = collections.defaultdict(lambda: dict(n=0, first=0, last=0, aligned=0, right=0, left=0, same=0, shifts=[],
                                               eng_first=0, eng_last=0))
    for it in items:
        n = len(it["classes"])
        asl_r = {i: r for i, r in zip(it["aligned"], ranks(it["aligned"]))}
        eng_r = {i: r for i, r in zip(it["aligned"], ranks([it["eng_pos"][i] for i in it["aligned"]]))}
        for i, c in enumerate(it["classes"]):
            d = per[c]
            d["n"] += 1
            d["first"] += i == 0
            d["last"] += i == n - 1
            if i in asl_r and len(it["aligned"]) >= 2:
                d["aligned"] += 1
                s = asl_r[i] - eng_r[i]
                d["shifts"].append(s)
                d["right" if s > 0 else "left" if s < 0 else "same"] += 1
                d["eng_first"] += eng_r[i] == 0
                d["eng_last"] += eng_r[i] == len(it["aligned"]) - 1
    for c, d in sorted(per.items()):
        a = d["aligned"]
        if not d["n"]:
            continue
        out[c] = dict(signs=d["n"], asl_first=share(d["first"], d["n"]), asl_last=share(d["last"], d["n"]),
                      aligned=a, moved_later=share(d["right"], a), moved_earlier=share(d["left"], a),
                      same_rank=share(d["same"], a), mean_rank_shift=round(statistics.fmean(d["shifts"]), 3) if a else None,
                      english_first_among_aligned=share(d["eng_first"], a),
                      english_last_among_aligned=share(d["eng_last"], a))
    return out


def is_question(text: str) -> bool:
    return nmm_layer.sentence_ends(text).get(len(nmm_layer.sentence_ends(text)) - 1) == "?"


def wh_statistics(items) -> dict:
    """Wh-signs in utterances whose English is a wh-question (``nmm_layer.english_scopes``): initial, final, doubled,
    medial; and the wh-sign in non-questions (because -> WHY, rhetorical)."""
    pattern, pattern_rit = collections.Counter(), collections.Counter()
    by_word = collections.defaultdict(collections.Counter)
    non_q = collections.Counter()
    for it in items:
        text = it["rec"]["english"]
        whq = any(s.marker == "wh" for s in nmm_layer.english_scopes(text))
        word = next((t.text.split("'")[0] for t in nmm_layer.tokenize(text) if nmm_layer.wh_word(t.text)), None)
        idx = [i for i, c in enumerate(it["classes"]) if c == "wh"]
        n = len(it["classes"])
        if whq:
            if not idx:
                key = "no_wh_sign"
            elif len(idx) >= 2 and idx[0] == 0 and idx[-1] == n - 1:
                key = "doubled_initial_and_final"
            elif idx[-1] == n - 1 and idx[0] != 0:
                key = "final_only"
            elif idx[0] == 0 and idx[-1] != n - 1:
                key = "initial_only"
            elif idx[0] == 0 and n == 1:
                key = "single_sign"
            else:
                key = "medial"
            pattern[key] += 1
            by_word[word][key] += 1
            if it["rec"]["collection"] == "rit-sentences":
                pattern_rit[key] += 1
        elif idx:
            has_because = "because" in it["tokens"]
            rhq = any(m["tier"] == "rhq question" for m in it["markers"])
            non_q["wh_sign_in_non_question"] += 1
            non_q["with_rhq_marker"] += rhq
            non_q["english_has_because"] += has_because
    because = [it for it in items if "because" in it["tokens"]]
    because_why = sum(any(base(it["rec"]["signs"][i]["gloss"]) == "WHY" for i in range(len(it["classes"])))
                      for it in because)
    because_rhq = sum(any(m["tier"] == "rhq question" for m in it["markers"]) for it in because)
    total = sum(pattern.values())
    return dict(english_wh_questions=total, patterns={k: share(v, total) for k, v in pattern.most_common()},
                patterns_by_english_wh_word={w: dict(c) for w, c in sorted(by_word.items(), key=lambda x: str(x[0]))},
                rit_sentences_patterns=dict(pattern_rit), non_questions=dict(non_q),
                because_sentences=len(because), because_signed_with_why=share(because_why, len(because)),
                because_with_rhq_marker=share(because_rhq, len(because)))


def marker_statistics(items) -> dict:
    """NMM spans per (tier, label): length in surface tokens and in seconds (first covered sign's start to last's
    end), coverage of the utterance, start / end position, and tier-specific geometry."""
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    counts = collections.Counter()
    utter_with = collections.Counter()
    for it in items:
        rec = it["rec"]
        seen = set()
        for m in it["markers"]:
            key = f"{m['tier']}|{m['label']}"
            counts[key] += 1
            seen.add(m["tier"])
            d = per[key]
            d["tokens"].append(m["t1"] - m["t0"])
            d["coverage"].append((m["t1"] - m["t0"]) / it["n_surface"])
            d["starts_first"].append(m["t0"] == 0)
            d["ends_last"].append(m["t1"] >= it["n_surface"])
            if m["signs"]:
                a, b = m["signs"]
                s0, s1 = rec["signs"][a].get("start"), rec["signs"][b].get("end")
                if s0 is not None and s1 is not None and s1 >= s0:
                    d["seconds"].append(s1 - s0)
                covered = it["classes"][a:b + 1]
                if m["tier"] == "negative":
                    d["holds_manual_negation"].append("negation" in covered)
                    neg_all = [i for i, c in enumerate(it["classes"]) if c == "negation"]
                    d["utterance_has_manual_negation"].append(bool(neg_all))
                    if neg_all and "negation" in covered:
                        first_neg = min(i for i in range(a, b + 1) if it["classes"][i] == "negation")
                        d["starts_before_manual_neg_signs"].append(first_neg - a)
                        d["continues_after_manual_neg_signs"].append(b - max(i for i in range(a, b + 1)
                                                                             if it["classes"][i] == "negation"))
                if m["tier"] == "wh question":
                    d["holds_wh_sign"].append("wh" in covered)
                    d["wh_sign_is_last_covered"].append(covered[-1] == "wh")
                if m["tier"] == "topic/focus":
                    d["holds_time_sign"].append("time" in covered)
                    d["holds_index"].append("index" in covered)
                if m["tier"] == "cond/when":
                    d["holds_conditional_sign"].append("conditional" in covered)
        for t in seen:
            utter_with[t] += 1
    out = {}
    for key, d in sorted(per.items()):
        row = dict(count=counts[key], tokens=summary(d["tokens"]), seconds=summary(d["seconds"]),
                   utterance_coverage=summary(d["coverage"]))
        for k, v in d.items():
            if k in ("tokens", "seconds", "coverage"):
                continue
            if v and isinstance(v[0], bool):
                row[k] = share(sum(v), len(v))
            else:
                row[k] = summary(v)
        out[key] = row
    return dict(per_marker=out, utterances=len(items),
                utterances_with_tier={k: share(v, len(items)) for k, v in sorted(utter_with.items())})


def topic_fronting(items) -> dict:
    """Topics (topic/focus tier, label ``topic``) whose signs come earlier in ASL than their English: a topic is
    *fronted* when some topic sign's English token follows some comment sign's English token."""
    n = fronted = with_both = 0
    for it in items:
        for m in it["markers"]:
            if m["tier"] != "topic/focus" or m["label"] != "topic" or not m["signs"]:
                continue
            n += 1
            a, b = m["signs"]
            topic = [it["eng_pos"][i] for i in it["aligned"] if a <= i <= b]
            comment = [it["eng_pos"][i] for i in it["aligned"] if i > b]
            if topic and comment:
                with_both += 1
                fronted += max(topic) > min(comment)
    return dict(topics=n, with_aligned_topic_and_comment=with_both, fronted_against_english=share(fronted, with_both))


def conditional_fronting(items) -> dict:
    """English conditionals ("if" / "when" clause; not questions): where the English puts the condition, and whether
    ASLLRP's cond/when span starts the utterance."""
    rows = collections.Counter()
    for it in items:
        text = it["rec"]["english"]
        toks = [t.text for t in nmm_layer.tokenize(text)]
        if is_question(text) or not any(t in ("if", "when", "whenever") for t in toks):
            continue
        first = next(i for i, t in enumerate(toks) if t in ("if", "when", "whenever"))
        content_before = [t for t in toks[:first] if t not in nmm_layer.OPENERS]
        eng = "english_condition_first" if not content_before else "english_condition_second"
        cond = [m for m in it["markers"] if m["tier"] == "cond/when"]
        asl = "no_cond_marker" if not cond else "asl_cond_initial" if min(m["t0"] for m in cond) == 0 else \
            "asl_cond_noninitial"
        rows[f"{eng}|{asl}"] += 1
    return dict(sorted(rows.items()))


def final_index(items) -> dict:
    """Utterances whose last sign is an index; of those, a copy of an earlier index of the same person (IX-1p ...
    IX-1p) -- the sentence-final pronoun copy no source quantifies (reports/ASL grammar and spatial reference.md)."""
    last = copy = 0
    for it in items:
        signs = it["rec"]["signs"]
        if not signs or it["classes"][-1] != "index":
            continue
        last += 1
        key = agc.index_key(signs[-1]["gloss"], signs[-1].get("occurrence", ""))
        copy += any(agc.index_key(s["gloss"], s.get("occurrence", "")) == key for s in signs[:-1])
    return dict(last_sign_is_index=share(last, len(items)), of_which_copy_of_earlier_index=share(copy, last))


def trigger_agreement(items) -> dict:
    """Sentence-level agreement of the English rules (``nmm_layer.english_scopes`` for negation / wh / yes-no;
    ``asl_order``'s conditional and topic cues) with ASLLRP's annotated markers."""
    tiers = dict(negation="negative", wh="wh question", yes_no="y/n question", conditional="cond/when")
    out = {}
    for marker, tier in tiers.items():
        tp = fp = fn = tn = 0
        for it in items:
            text = it["rec"]["english"]
            if marker == "conditional":
                predicted = bool(asl_order.conditional_clauses(nmm_layer.tokenize(text), text))
            else:
                predicted = any(s.marker == marker for s in nmm_layer.english_scopes(text))
            gold = any(m["tier"] == tier for m in it["markers"])
            tp += predicted and gold
            fp += predicted and not gold
            fn += gold and not predicted
            tn += not predicted and not gold
        out[marker] = dict(tp=tp, fp=fp, fn=fn, tn=tn,
                           precision=round(tp / (tp + fp), 4) if tp + fp else None,
                           recall=round(tp / (tp + fn), 4) if tp + fn else None)
    return out


# ---- the planner's corpus check -----------------------------------------------------------------------------------------

def tau_against_gold(order: list[int]) -> float | None:
    """Kendall tau of a permutation of the aligned signs (indices in ASL order) against the gold (ASL) order."""
    k = agc.kendall_tau(order)
    return None if k is None else k[0]


def planner_check(items, rules: asl_order.Rules) -> dict:
    """Oracle-lexical order test: the aligned gold signs, put in English order, reordered by the planner, compared
    with the signs' ASL order (Kendall tau). Isolates order from word choice: every unit is a real ASLLRP sign.
    Per rule: in utterances where only that rule moved something, how often tau rose, fell or stayed."""
    base_t, plan_t = [], []
    per_rule = collections.defaultdict(lambda: dict(fired=0, up=0, down=0, same=0, deltas=[]))
    exact_base = exact_plan = 0
    for it in items:
        if len(it["aligned"]) < 2:
            continue
        units_eng = sorted(range(len(it["units"])), key=lambda k: (it["eng_pos"][it["aligned"][k]], k))
        units = [it["units"][k] for k in units_eng]               # English order
        plan = asl_order.plan(it["rec"]["english"], units, rules=rules)
        english = [units_eng[k] for k in range(len(units))]       # gold-order index of each unit, English order
        reordered = [units_eng[k] for k in plan.order]
        tb, tp = tau_against_gold(english), tau_against_gold(reordered)
        base_t.append(tb)
        plan_t.append(tp)
        exact_base += tb == 1
        exact_plan += tp == 1
        moved = sorted({f.rule for f in plan.fired if f.moved})
        if "wh_final" in moved:
            word = next(t.text.split("'")[0] for t in nmm_layer.tokenize(it["rec"]["english"])
                        if nmm_layer.wh_word(t.text))
            per_rule["wh_final:" + word]["fired"] += 1
            per_rule["wh_final:" + word]["deltas"].append(tp - tb)
            per_rule["wh_final:" + word]["up" if tp - tb > 1e-9 else "down" if tp - tb < -1e-9 else "same"] += 1
        for r in moved:
            d = per_rule[r]
            d["fired"] += 1
            delta = tp - tb
            d["deltas"].append(delta)
            d["up" if delta > 1e-9 else "down" if delta < -1e-9 else "same"] += 1
    deltas = [b - a for a, b in zip(base_t, plan_t)]
    if not deltas:
        return dict(utterances=0)
    return dict(utterances=len(base_t), english_order_mean_tau=round(statistics.fmean(base_t), 4),
                planner_mean_tau=round(statistics.fmean(plan_t), 4), mean_delta=round(statistics.fmean(deltas), 4),
                delta_ci95=bootstrap_mean_ci(deltas), exact_english=share(exact_base, len(base_t)),
                exact_planner=share(exact_plan, len(base_t)),
                changed=share(sum(abs(d) > 1e-9 for d in deltas), len(deltas)),
                per_rule={r: dict(fired=d["fired"], tau_up=d["up"], tau_down=d["down"], tau_same=d["same"],
                                  mean_delta=round(statistics.fmean(d["deltas"]), 4),
                                  delta_ci95=bootstrap_mean_ci(d["deltas"]))
                          for r, d in sorted(per_rule.items())})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs-file", required=True)
    ap.add_argument("--utterances-file", required=True)
    ap.add_argument("--output-file", required=True)
    args = ap.parse_args(argv)
    out_path = Path(args.output_file)
    if out_path.exists():
        raise SystemExit(f"refusing to overwrite {out_path}")
    pairs = json.loads(Path(args.pairs_file).read_text())["pairs"]
    utterances = json.loads(Path(args.utterances_file).read_text())["items"]
    records, join = agc.build_corpus(utterances, pairs)
    if any(r["partition"] not in ("train", "val") for r in records):
        raise SystemExit("a record outside train/val reached the analysis")
    items = [analyse(r) for r in records]
    report = dict(
        schema="asl-order-stats-v1", seed=SEED, join_counts=join,
        note="ASLLRP train/val aggregates only (test counted, never read); no sentence, gloss sequence or id stored",
        planner=dict(version=asl_order.VERSION, rules_default=asl_order.Rules().as_dict(),
                     rules_all=asl_order.Rules.all_on().as_dict()))
    for part in ("train", "val"):
        sub = [i for i in items if i["rec"]["partition"] == part]
        report[part] = dict(
            utterances=len(sub), order=order_statistics(sub), classes=class_shift_statistics(sub),
            wh=wh_statistics(sub), markers=marker_statistics(sub), topic_fronting=topic_fronting(sub),
            conditional_fronting=conditional_fronting(sub), final_index=final_index(sub),
            trigger_agreement=trigger_agreement(sub),
            planner_default=planner_check(sub, asl_order.Rules()),
            planner_all_rules=planner_check(sub, asl_order.Rules.all_on()),
            planner_single_rules={name: planner_check(sub, asl_order.Rules.only(name))
                                  for name in asl_order.RULE_NAMES})
    out_path.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({p: dict(order=report[p]["order"]["exact_english_order"],
                              planner=report[p]["planner_default"].get("mean_delta")) for p in ("train", "val")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
