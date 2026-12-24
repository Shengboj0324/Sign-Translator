"""Meaning-trace diagnostic: how many meaning-critical items of a list of English texts each word plan keeps
(``signtranslator/planning/meaning_trace.py``). Pure counting: no model, no motion, no score.

    meaning_trace_report.py --how2sign-train --vocab-from-config configs/rc0/official.json --output out.json
    meaning_trace_report.py --texts texts.txt --vocab vocab.json --output out.json

**Selectors** (``SELECTORS``): ``official`` (``compositional.selection_details``, the rc_translate/round-15 path),
``official+nmm`` (the same plan with the NMM layer's scopes, ``nmm_layer.plan_scopes``), ``contractions``
(``vocabulary_expansion.expanded_selection(..., contractions=True)``) and ``contractions+digits``; on request
(``--selectors``) ``modality`` and ``contractions+modality`` (the modality mapping, ``map_modality``), whose output
adds the items' state reasons and the modality rows by rule and label.

**Texts.** Only non-evaluation text may be traced. ``--how2sign-train`` reads How2Sign's realigned *train* CSV and keeps
signer groups c02 and c04 only (``measure_nmm_kinematics.eligible`` / ``check_rows``, by the fold plan's components):
the validation signers c01, c03 and c05 (D20, C20, the rater draw and the reserve come from them) have rows inside that
CSV, and c00 is held out; any other row is refused before a text is read. ``--texts`` takes a file, one text per line:
the caller vouches that it holds no D20, C20, rater-draw, reserve or FLORES-stacked sentence. Texts are traced once each
(exact duplicates removed); the output holds counts only unless ``--examples`` asks for a few texts per cell.

**Version.** ``--trace-version v2`` traces with the meaning trace's version 2 (questions, suggestions and names
critical); the output then also counts suggestion and named-entity subtypes and the questions by how they were found
(question mark or inversion) and whether a statement follows them (``v2_questions``). The default is v1, as before.

**Vocabulary.** ``--vocab`` (a JSON object or list of entries) or ``--vocab-from-config`` (the configuration's mix
manifest from R2, ``compositional.training_vocabulary`` over its corpora, as ``rc_translate.build_bundle``;
``--vocab-cache`` keeps it).
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

SELECTORS = ("official", "official+nmm", "contractions", "contractions+digits", "modality", "contractions+modality")
#: selectors run by default (the modality ones only on request: ``--selectors``)
DEFAULT_SELECTORS = SELECTORS[:4]
KIND = "meaning-trace-report-v1"


def plan_rows(text: str, vocab, selector: str):
    """(rows, NMM scopes or None) of ``text`` under ``selector``."""
    from signtranslator.generation.compositional import KEPT, selection_details
    from signtranslator.generation.vocabulary_expansion import expanded_selection
    from signtranslator.planning.meaning_trace import nmm_scopes
    if selector in ("official", "official+nmm"):
        rows = selection_details(text, vocab)
        if selector == "official":
            return rows, None
        words = [r["entry"] for r in rows if r["kind"] in KEPT]
        return rows, nmm_scopes(text, rows, words) if words else []
    if selector == "contractions":
        return expanded_selection(text, vocab, contractions=True), None
    if selector == "contractions+digits":
        return expanded_selection(text, vocab, contractions=True, digits=True), None
    if selector == "modality":
        return expanded_selection(text, vocab, modality=True), None
    if selector == "contractions+modality":
        return expanded_selection(text, vocab, contractions=True, modality=True), None
    raise ValueError(f"unknown selector {selector}")


def summarise(texts, vocab, selectors=DEFAULT_SELECTORS, examples: int = 0, version: str = "v1") -> dict:
    """Counts per selector: item type x state, subtypes of negation, modality and number, the guard's verdicts, the
    critical items missing, conflicts, and the n't sentences (the audit's 5.5 measure: a sentence with an n't negation
    item, and whether every such negation is realised)."""
    from signtranslator.planning import meaning_trace as mt
    out = {}
    for sel in selectors:
        by_type = collections.defaultdict(lambda: collections.Counter(dict.fromkeys(mt.STATES, 0)))
        by_subtype = collections.defaultdict(lambda: collections.Counter(dict.fromkeys(mt.STATES, 0)))
        verdicts = collections.Counter()
        missing_kinds = collections.Counter()
        conflicts = collections.Counter()
        nt = collections.Counter(dict.fromkeys(("sentences", "all_realized", "any_missing", "any_uncertain"), 0))
        cells = collections.defaultdict(list)
        sentences_with_items = 0
        reasons = collections.Counter()
        mapping_rules = collections.Counter()
        v2_questions = collections.defaultdict(lambda: collections.Counter(dict.fromkeys(mt.STATES, 0)))
        subtype_types = ("negation", "modality", "number", "question") + (
            ("suggestion", "named_entity") if version == "v2" else ())
        for text in texts:
            rows, scopes = plan_rows(text, vocab, sel)
            for r in rows:
                if r.get("via") == "modality":
                    mapping_rules[f"{r['rule']}:{r['entry']}" + ("" if r["mapped"] else ":identity")] += 1
            tr = mt.meaning_trace(text, rows, scopes=scopes, selector=sel, version=version)
            verdicts[tr["guard"]["status"]] += 1
            sentences_with_items += any(it["critical"] for it in tr["items"])
            for it in tr["items"]:
                by_type[it["type"]][it["state"]] += 1
                if it.get("state_reason"):
                    reasons[f"{it['type']}:{it['state']}:{it['state_reason']}"] += 1
                if it["type"] in subtype_types:
                    key = f"{it['type']}:{it['subtype']}" + (f":{it['reading']}" if it["type"] == "modality" else "")
                    by_subtype[key][it["state"]] += 1
                if version == "v2" and it["type"] == "question":
                    v2_questions[f"{it['subtype']}:{it['detected']}:"
                                 f"{'followed' if it.get('followed_by_statement') else 'alone'}"][it["state"]] += 1
                if examples and len(cells[(it["type"], it["state"])]) < examples and it["critical"]:
                    cells[(it["type"], it["state"])].append(dict(text=text, item=it["text"]))
            for it in mt.critical_missing(tr):
                missing_kinds[it["type"] if it["subtype"] != "unit" else "unit"] += 1
            if version == "v2":
                for kind in sorted({it["type"] if it["subtype"] != "unit" else "unit" for it in mt.critical_missing(tr)}):
                    missing_kinds[f"sentences_with:{kind}"] += 1
            for c in tr["conflicts"]:
                conflicts[f"{c['type']}:{c['channel']}:{c['reason']}"] += 1
            negs = [it for it in tr["items"] if it["type"] == "negation" and it["subtype"] == "contraction"]
            if negs:
                nt["sentences"] += 1
                nt["all_realized"] += all(it["state"] == "realized" for it in negs)
                nt["any_missing"] += any(it["state"] == "missing" for it in negs)
                nt["any_uncertain"] += any(it["state"] == "uncertain" for it in negs)
        out[sel] = dict(
            sentences=len(texts), sentences_with_critical_items=sentences_with_items, guard=dict(sorted(verdicts.items())),
            items={t: dict(sorted(c.items())) for t, c in sorted(by_type.items())},
            subtypes={t: dict(sorted(c.items())) for t, c in sorted(by_subtype.items())},
            critical_missing=dict(sorted(missing_kinds.items())), conflicts=dict(sorted(conflicts.items())),
            nt_sentences=dict(sorted(nt.items())),
            **({"state_reasons": dict(sorted(reasons.items())), "modality_rows": dict(sorted(mapping_rules.items()))}
               if sel.endswith("modality") else {}),
            **({"v2_questions": {k: dict(sorted(c.items())) for k, c in sorted(v2_questions.items())}}
               if version == "v2" else {}),
            **({"examples": {f"{t}:{s}": v for (t, s), v in sorted(cells.items())}} if examples else {}))
    return out


# ---- inputs --------------------------------------------------------------------------------------------------------

def how2sign_train_rows(store) -> tuple[list[dict], list[dict], dict, bytes]:
    """(kept rows, all rows, components, raw CSV) of How2Sign's realigned train CSV: signer groups c02 and c04 only
    (module docstring); ``check_rows`` refuses any other row before a text is read."""
    from measure_nmm_kinematics import CSV_KEY, MEASURED_COMPONENTS, PLAN, check_rows, eligible, forbidden_components
    assert MEASURED_COMPONENTS == ("c02", "c04") and not set(MEASURED_COMPONENTS) & set(forbidden_components())
    raw = store.get(CSV_KEY)
    rows = list(csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"))
    components = json.loads(PLAN.read_text())["sample_components"]
    kept = eligible(rows, components)
    check_rows(kept, components)                    # refuses any row outside c02/c04 before a text is read
    return kept, rows, components, raw


def how2sign_train_texts(store) -> tuple[list[str], dict]:
    """How2Sign realigned train CSV texts of signer groups c02 and c04 only (module docstring), and their source."""
    from measure_nmm_kinematics import CSV_KEY, MEASURED_COMPONENTS
    kept, rows, components, raw = how2sign_train_rows(store)
    texts = [r["SENTENCE"] for r in kept]
    return texts, dict(csv_key=CSV_KEY, csv_sha256=hashlib.sha256(raw).hexdigest(), components=list(MEASURED_COMPONENTS),
                       csv_rows=len(rows), rows_kept=len(kept),
                       by_component=dict(sorted(collections.Counter(components[r["SENTENCE_NAME"]] for r in kept).items())))


def config_vocabulary(store, config_path: Path) -> tuple[dict, dict]:
    from s2_lib import load_manifest_at
    from signtranslator.generation.compositional import training_vocabulary
    v = json.loads(Path(config_path).read_text())["vocabulary"]
    manifest = load_manifest_at(store, v["mix_key"], v["mix_sha256"])
    vocab = training_vocabulary(manifest, tuple(v["corpora"]))
    return vocab, dict(mix_key=v["mix_key"], mix_sha256=v["mix_sha256"], corpora=list(v["corpora"]))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--texts", type=Path, help="one text per line (no evaluation text)")
    src.add_argument("--how2sign-train", action="store_true", help="How2Sign realigned train CSV, c02/c04 only (R2)")
    voc = p.add_mutually_exclusive_group(required=True)
    voc.add_argument("--vocab", type=Path, help="JSON object {entry: seconds} or list of entries")
    voc.add_argument("--vocab-from-config", type=Path, help="the configuration whose mix manifest gives the vocabulary (R2)")
    p.add_argument("--vocab-cache", type=Path, help="with --vocab-from-config: read it from here if present, else write it")
    p.add_argument("--selectors", default=",".join(DEFAULT_SELECTORS), help=f"of {', '.join(SELECTORS)}")
    p.add_argument("--limit", type=int, default=0, help="first N distinct texts (a smoke)")
    p.add_argument("--examples", type=int, default=0, help="up to N example texts per critical (type, state) cell")
    p.add_argument("--trace-version", default="v1", choices=("v1", "v2"), help="the meaning trace's version (default v1)")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    args.selectors = tuple(s for s in args.selectors.split(",") if s)
    bad = [s for s in args.selectors if s not in SELECTORS]
    if bad:
        p.error(f"unknown selectors {bad}")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists: refusing to overwrite")
    store = None
    if args.how2sign_train or args.vocab_from_config:
        from signtranslator.data.text_motion_dataset import R2Store
        store = R2Store(os.environ)
    if args.how2sign_train:
        texts, source = how2sign_train_texts(store)
    else:
        texts = [line.strip() for line in args.texts.read_text().splitlines() if line.strip()]
        source = dict(file=str(args.texts), sha256=hashlib.sha256(args.texts.read_bytes()).hexdigest())
    if args.vocab:
        loaded = json.loads(args.vocab.read_text())
        vocab = dict(loaded) if isinstance(loaded, dict) else {w: 1. for w in loaded}
        vsource = dict(file=str(args.vocab))
    elif args.vocab_cache and args.vocab_cache.exists():
        cached = json.loads(args.vocab_cache.read_text())
        vocab, vsource = cached["vocabulary"], dict(cached["source"], cache=args.vocab_cache.name)   # no local path
    else:
        vocab, vsource = config_vocabulary(store, args.vocab_from_config)
        if args.vocab_cache:
            args.vocab_cache.write_text(json.dumps(dict(source=vsource, vocabulary=vocab), sort_keys=True))
    vsource.update(entries=len(vocab), sha256=hashlib.sha256(json.dumps(sorted(vocab)).encode()).hexdigest())
    distinct = list(dict.fromkeys(texts))
    if args.limit:
        distinct = distinct[:args.limit]
    report = dict(kind=KIND, texts=dict(source, rows=len(texts), distinct_traced=len(distinct)), vocabulary=vsource,
                  selectors=summarise(distinct, vocab, args.selectors, args.examples, args.trace_version))
    from signtranslator.planning.meaning_trace import VERSIONS
    report["meaning_trace_version"] = VERSIONS[args.trace_version]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "x") as f:
        f.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    for sel, r in report["selectors"].items():
        print(f"{sel}: guard {r['guard']} critical missing {r['critical_missing']} conflicts {r['conflicts']} "
              f"n't {r['nt_sentences']}", flush=True)
    print(str(args.output), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
