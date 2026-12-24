"""Precision and recall of the meaning trace's name detectors (v2: ``proper_nouns.detect``; v1: the capitalisation rule)
on hand-labelled How2Sign c02/c04 train captions.

    meaning_trace_name_eval.py --labels reports/meaning_trace_v2_name_labels.json --output out.json

**Labels** (``--labels``): a list of ``{"sample", "sentence_name", "text_sha256", "entities"}``, each entity a token span
``[lo, hi]`` of ``meaning_trace.tokens_of``. The file holds no caption text and no name: the texts are read from
How2Sign's realigned train CSV on R2 (read-only), c02 and c04 rows only (``meaning_trace_report.how2sign_train_rows``,
which refuses any other signer group before a text is read), and each is checked against its SHA-256.

**Labelling scheme.** A name is a proper noun or proper adjective of a person (pets included), place (and the
nationality, language or place adjective: "Italian", "Atlantic salmon"), organisation, brand or product, title of a work,
day, month or holiday. Not names: common-noun acronyms (SUV, TV), letter and note names ("the C chord"), taxa, and named
moves, poses, recipes or software tools capitalised as labels ("Jump Kick", "Dandasana", "Quick Mask").

**Samples.** ``development``: 320 random distinct texts, labelled before the v2 detector was written; the detector's
lists were then written (from general knowledge, not from the sample) and two rules were fixed on it (closing
brackets, an all-caps sentence of two words). ``held_out``: 200 further random texts, labelled after that detector was
frozen; one rule (a Title Case mode, which hid the names of sentences such as "This is X at the Y Golf School.") was
removed after seeing the held-out errors, so the held-out figures after that change are not fully blind: the report
gives the frozen detector's held-out figures too (``FROZEN_HELD_OUT``).

**Headline**: the frozen detector's held-out scores (``FROZEN_HELD_OUT``, ``headline`` in the output): per name
precision 0.727 and recall 0.774, per token 0.865 and 0.692. The other figures were measured after tuning on the
samples and are secondary.

**Scores**: token level (a token inside a labelled name), entity level (exact span) and sentence level (a sentence
with a detected name and no labelled one: a false alarm of the guard).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

KIND = "meaning-trace-name-eval-v1"
#: the held-out sample's scores of the detector as frozen before the held-out labels were compared (with the Title
#: Case mode), measured once on 2026-12-23
FROZEN_HELD_OUT = dict(token=dict(tp=45, fp=7, fn=20), entity=dict(tp=24, fp=9, fn=7))


def _rates(c: dict) -> dict:
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    return dict(c, precision=round(tp / (tp + fp), 3) if tp + fp else None,
                recall=round(tp / (tp + fn), 3) if tp + fn else None)


def score(rows) -> dict:
    """``rows``: (text, labelled spans) pairs -> scores of the v2 and v1 detectors."""
    from signtranslator.planning import meaning_trace as mt
    from signtranslator.planning import proper_nouns as pn
    out = {}
    for name, detect in (("v2", lambda toks: pn.detect(toks)), ("v1", lambda toks: mt._named_entities(toks))):
        tok = dict(tp=0, fp=0, fn=0)
        ent = dict(tp=0, fp=0, fn=0)
        sent = dict(with_names=0, flagged=0, false_alarms=0, missed_all=0, sentences=0)
        for text, spans in rows:
            toks = mt.tokens_of(text)
            found = [(e["lo"], e["hi"]) for e in detect(toks)]
            gold = {j for a, b in spans for j in range(a, b + 1)}
            pred = {j for a, b in found for j in range(a, b + 1)}
            tok["tp"] += len(gold & pred)
            tok["fp"] += len(pred - gold)
            tok["fn"] += len(gold - pred)
            g, p = {tuple(s) for s in spans}, set(found)
            ent["tp"] += len(g & p)
            ent["fp"] += len(p - g)
            ent["fn"] += len(g - p)
            sent["sentences"] += 1
            sent["with_names"] += bool(spans)
            sent["flagged"] += bool(found)
            sent["false_alarms"] += bool(found) and not spans
            sent["missed_all"] += bool(spans) and not (gold & pred)
        out[name] = dict(token=_rates(tok), entity=_rates(ent), sentence=sent)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists: refusing to overwrite")
    from meaning_trace_report import how2sign_train_rows
    from signtranslator.data.text_motion_dataset import R2Store
    labels = json.loads(args.labels.read_text())
    kept, _, _, raw = how2sign_train_rows(R2Store(os.environ))
    text_of = {r["SENTENCE_NAME"]: r["SENTENCE"] for r in kept}
    samples = {}
    for lab in labels:
        text = text_of.get(lab["sentence_name"])
        if text is None or hashlib.sha256(text.encode()).hexdigest() != lab["text_sha256"]:
            raise SystemExit(f"{lab['sentence_name']}: not a c02/c04 train row with the labelled text")
        samples.setdefault(lab["sample"], []).append((text, lab["entities"]))
    report = dict(kind=KIND, labels=dict(file=str(args.labels), sha256=hashlib.sha256(args.labels.read_bytes()).hexdigest()),
                  csv_sha256=hashlib.sha256(raw).hexdigest(),
                  samples={k: dict(sentences=len(v), names=sum(len(s) for _, s in v), scores=score(v))
                           for k, v in sorted(samples.items())},
                  all=score([x for v in samples.values() for x in v]),
                  headline=dict(note="the v2 detector frozen before the held-out labels were compared; the other "
                                     "figures follow tuning on the samples and are secondary",
                                **{k: _rates(c) for k, c in FROZEN_HELD_OUT.items()}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "x") as f:
        f.write(json.dumps(report, indent=1, sort_keys=True) + "\n")
    for k, v in report["samples"].items():
        print(k, v["sentences"], "sentences", v["names"], "names", json.dumps(v["scores"]["v2"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
