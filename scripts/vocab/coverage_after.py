"""Phase 3 vocabulary: D20 coverage under the expansion options (reports/vocab_expansion.md section 3). Text only.

Read-only: local copies of R2 objects, each checked against its pin; no state, no instrument, nothing written to R2.
D20's texts come from ``round20/d20.json``; the official vocabulary is r10 (``round10-mixed-v1``, round 15's corpora,
2,378 entries); gate candidates are the entries of the generator's own training vocabulary (``round14b-mixed-v1``, every
isolated corpus it holds) that r10 lacks; the spelling lexicon is How2Sign *train* texts of the r10 mix (never val,
C20, the reserve, test or c00). Recogniser v2's label list says which candidates the gate can check at all (G0).

Free-fix targets must pass the gate's G1 on stored samples (v3d R5 >= 0.5 over the eight A5 draws of D20's r10 cache);
"we" (R5 0.133) does not. Tiers (each the official selection plus): free fixes (contractions, digits), with and
without that G1 restriction; free fixes + every candidate (no gate,
the ceiling); free fixes + labelled candidates only (the most the gate can admit); each of those + spelling (names
only, the default) and + spelling of names and rare words with no known gloss (r14b entries, ASL-LEX 2.0 entry and
lemma IDs; gloss lists only, no motion), all with the 12-letter sentence budget.

Usage: python scripts/vocab/coverage_after.py --r10 M --r14b M --d20 J --labels RUN.json --asllex CSV --a5 DIR --out OUT.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]

PINS = dict(r10="ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a",
            r14b="710a3941dce4abf099a336705203a719f441c8cac5847b0e59ed7679d515eb7d",
            d20="d311703b748821822f65f8e65c5e6bd81422d5e16231171f0ab1ea54e185dabe",
            labels="0dfd334b50f5f2cadc0e2857387e29e5f6b2916d9d279886c19e16692ab9a952",
            asllex="080ecc3de4b307a04dd9b2c2583c22bc623a5c731ab869d6e3905d4a3540fbd3")
H2S = "how2sign-two-view-text-v1"


def load(path: Path, pin: str):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise SystemExit(f"{path}: hash differs from its pin")
    return json.loads(raw)


A5_CACHE_PINS = {
    1: "b28be9113ccfef0bfe1c315b381a2d2cb2b1f404114f25e08f5c7d2671203120",
    2: "2465289c5a44a97890900f7f2d73e33c1414da9f6d221df902410b0717d6426b",
    3: "7519118cba5d5c2343433cf3d5c72af1b34ae75dd10ba91042ad13faa90a47de",
    4: "275ccf26c1767fb9c25e9558e38aac615996e8150b364e897d0caee755adb6a1",
    5: "f1a6b9c8ef3ba6ecd071308168ad094c6abb96cea47aec37a19c410d0dd380a9",
    6: "4340d317f345a675fdf5b1915903fb19a4d358ab260fdb8f523033613939b03c",
    7: "5bc94c6995da5fb87473fb1bc1adccae1ffc5ff0dcab64d4c8f0b48a8bac1569",
    8: "33d4cac4a9dc12b8ee3f917e16c17e810b7eb45d32eda817658548beb54beb21",
}


def stored_r5(a5: Path) -> dict:
    """{r10 entry: v3d R5 over the eight A5 draws' 16 samples each} for D20's labelled cached entries."""
    from signtranslator.generation.vocabulary_expansion import r5
    ranks = collections.defaultdict(list)
    for k, pin in A5_CACHE_PINS.items():
        for e in load(a5 / f"draw{k}-cache__attempt1__index.json", pin)["entries"]:
            if e.get("ranks"):
                ranks[e["entry"]] += e["ranks"]
    return {e: r5(v) for e, v in ranks.items()}


def label_of(entry: str, labels) -> str | None:
    words = entry.upper().split()
    for form in (" ".join(words), "".join(words), "-".join(words)):
        if form in labels:
            return form
    return None


# Labelled added entries the gate already refuses on stored v3d samples (scripts/vocab/stored_reads.py: A5's extra cache
# and A3 top30's; G1 or G2 fails): their removal is a projection, not the gate's result.
STORED_REFUSALS = frozenset({"or", "so", "you", "your", "at", "our", "way", "need"})


def tiers(texts, r10, candidates, labelled, lexicon, no_sign, fix_targets) -> dict:
    from signtranslator.generation.vocabulary_expansion import expanded_selection, expansion_statistics, words_and_groups
    raw = dict(contractions=True, digits=True)                                       # every official entry allowed
    free = dict(raw, fix_targets=fix_targets)                                       # targets passing G1 (stored R5)
    spell = dict(spelling=dict(lexicon=lexicon, no_sign=no_sign))                   # names only, 12-letter budget
    spell_rare = dict(spelling=dict(lexicon=lexicon, rare=True, no_sign=no_sign))   # + rare words with no known gloss
    refused = {e: v for e, v in labelled.items() if e not in STORED_REFUSALS}
    settings = {
        "official": {},
        "free_fixes_without_G1": raw,
        "free_fixes": free,
        "free_fixes+all_candidates (ceiling, no gate)": dict(free, extra_vocab=candidates),
        "free_fixes+labelled_candidates (most the gate can admit)": dict(free, extra_vocab=labelled),
        "free_fixes+labelled_candidates_minus_stored_refusals (projection)": dict(free, extra_vocab=refused),
        "free_fixes+spelling": dict(free, **spell),
        "free_fixes+labelled_candidates_minus_stored_refusals+spelling": dict(free, extra_vocab=refused, **spell),
        "free_fixes+labelled_candidates+spelling": dict(free, extra_vocab=labelled, **spell),
        "free_fixes+spelling_names_and_rare": dict(free, **spell_rare),
    }
    out = {}
    for name, opts in settings.items():
        details = [expanded_selection(t, r10, **opts) for t in texts]
        st = expansion_statistics(details)
        words = [words_and_groups(rows) for rows in details]
        n = len(texts)
        st["sentences"] = n
        st["sentence_touched_share"] = {k: round(v / n, 4) for k, v in st["sentences_touched"].items()}
        st["words_per_sentence"] = round(sum(len(w) for w, _ in words) / n, 3)
        spelled = [r for rows in details for r in rows if r["kind"] == "spelled"]
        if spelled:
            touched = [rows for rows in details if any(r["kind"] == "spelled" for r in rows)]
            st["spelling"] = dict(words=len(spelled), by_reason=dict(collections.Counter(r["reason"] for r in spelled)),
                                  letters=sum(len(r["letters"]) for r in spelled),
                                  letters_per_touched_sentence=round(sum(len(r["letters"]) for r in spelled) / len(touched), 2),
                                  examples=sorted({r["entry"] for r in spelled})[:40])
        gated = collections.Counter(r["entry"] for rows in details for r in rows if r.get("via") == "gated")
        if gated:
            st["gated_top"] = gated.most_common(25)
            st["gated_types"] = len(gated)
        fixes = collections.Counter((r["source"], r["entry"]) for rows in details for r in rows
                                    if r.get("via") in ("contraction", "number") and r["kind"] in ("exact", "fallback"))
        if fixes:
            st["free_fix_top"] = [[f"{s} -> {e}", c] for (s, e), c in fixes.most_common(20)]
        out[name] = st
    return out


def main(argv=None) -> None:
    from signtranslator.generation.compositional import ROUND15_CORPORA, isolated_corpora, normalise, training_vocabulary
    from signtranslator.generation.vocabulary_expansion import GATE, spelling_lexicon
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for a in ("r10", "r14b", "d20", "labels", "asllex"):
        p.add_argument(f"--{a}", required=True, type=Path)
    p.add_argument("--a5", required=True, type=Path, help="the eight A5 r10 cache indexes (draw<K>-cache__attempt1__index.json)")
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    m10, m14 = load(args.r10, PINS["r10"]), load(args.r14b, PINS["r14b"])
    d20 = load(args.d20, PINS["d20"])
    labels = set(load(args.labels, PINS["labels"])["labels"])
    if d20.get("set") != "D20" or len(d20["records"]) != 500:
        raise SystemExit("not D20")
    r10 = training_vocabulary(m10, ROUND15_CORPORA)
    r14 = training_vocabulary(m14, isolated_corpora(m14))
    if len(r10) != 2378 or len(r14) != 6150:
        raise SystemExit(f"vocabulary sizes {len(r10)}, {len(r14)}: not the declared 2,378 and 6,150")
    candidates = {e: s for e, s in r14.items() if e not in r10 and len(e) > 1}
    labelled = {e: s for e, s in candidates.items() if label_of(e, labels)}
    train = [r["text"] for r in m10["records"] if r.get("corpus") == H2S and r.get("partition") == "train"
             and r.get("text") and r.get("signer_component") != "c00"]
    lexicon = spelling_lexicon(train)
    raw = args.asllex.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PINS["asllex"]:
        raise SystemExit(f"{args.asllex}: hash differs from its pin")
    import csv
    import io
    import re
    gl = lambda x: " ".join(normalise(re.sub(r"_\d+$", "", x or "").replace("_", " ")))   # noqa: E731
    rows = list(csv.DictReader(io.StringIO(raw.decode("latin-1"))))
    no_sign = set(r14) | {gl(r["EntryID"]) for r in rows} | {gl(r["LemmaID"]) for r in rows}
    texts = [r["text"] for r in d20["records"]]
    r5 = stored_r5(args.a5)
    fix_targets = {e for e, v in r5.items() if v >= GATE["v3d_r5"]}
    report = dict(kind="phase3-vocab-coverage", set="D20", sentences=len(texts), r10_entries=len(r10),
                  r14b_entries=len(r14), candidates=len(candidates), labelled_candidates=len(labelled),
                  spelling_lexicon=dict(train_texts=len(train), words=len(lexicon["counts"])),
                  d20_tokens=sum(len(normalise(t)) for t in texts), tiers=tiers(texts, r10, candidates, labelled, lexicon, no_sign, fix_targets),
                  fix_targets=dict(rule=f"stored v3d R5 >= {GATE['v3d_r5']} over the 8 A5 draws (G1); unlabelled or "
                                   "uncached entries wait for the gate job", passing=len(fix_targets), measured=len(r5)),
                  no_sign_glosses=len(no_sign))
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    for name, st in report["tiers"].items():
        print(f"{name:58s} coverage {st['content_coverage']:.4f}  words/sentence {st['words_per_sentence']:6.2f}  "
              f"touched {st['sentence_touched_share']}")


if __name__ == "__main__":
    main()
