"""Build the concept map's candidate list and, from the committed curation, the concept map itself (lever L, DRAFT: no read declared).

The concept map sends an English word the vocabulary lacks to an existing vocabulary entry whose sign a lexical source attests as an English
translation of that word ("conference": MEETING, whose ASL Signbank entry lists "conference"; "community": CITY, whose ASL-LEX 2.0 entry
``community`` is the Signbank lemma CITY). It is built from lexical sources only. No reader, recogniser, back-translator or any evaluation
output is opened, and no sentence set is read: the candidate list depends on the two lexical files and the vocabulary alone.

**Inputs** (local copies of the private store's files, each checked against its pinned SHA-256; ``--data-dir``):
- ``asllex.csv``: ASL-LEX 2.0 ``signdata.csv`` (``ASLLEX``): EntryID, LemmaID, SignBankLemmaID (names of the sign);
  SignBankEnglishTranslations, DominantTranslation, NondominantTranslations (its English translations).
- ``asl.ecv``: the ASL Signbank public ELAN controlled vocabulary (``ECV``): each gloss (a name) and its DESCRIPTION (English keywords).
- ``r10.json``: the round-10 manifest (``R10``), whose round-15 isolated corpora give the 2,378 official entries.
- ``gate1.json``: vocabulary gate v1 (``GATE_V1``), whose 17 admitted entries join the official ones.

**Signs.** A sign is keyed by its Signbank lemma: ASL-LEX's SignBankLemmaID (else its LemmaID), the ECV gloss without its variant tag
(``CITYtap``, ``CITYtwist``: CITY). Its names are every gloss form either source gives it (normalised as the corpora write entries); its
translations are every comma- or semicolon-separated item of the translation fields.

**Candidates** (``candidates``): a pair (word, entry) when one sign has the entry among its names and the word among its translations, and
- the entry is a vocabulary entry (official or admitted), not a single letter, not a stop word;
- the word is one alphabetic token, not a vocabulary entry, not an ECV variant code (``ASKix`` written "askix"), not reached by the
  official inflection fallback (``inflection_candidates``),
  not a function, negation, modal or number word (``content_words``'s fixed lists: the modality mapping and the free fixes own those).
A word with candidates under one sign only gets that sign's entry (the entry equal to the sign's key if the vocabulary holds it, else the
shortest, then first); a word whose candidates fall under two or more signs is ``ambiguous`` and only the curation can choose. ``own_sign``
lists other signs that carry the word as a *name* (ASL has a sign of its own for the word, which the vocabulary lacks): the mapping then
substitutes an attested translation sign for it, and the curation must accept that knowingly.

**Curation** (``concept_map_curation_v1.json``, committed beside the table): one decision per candidate word, made from the candidate's
lexical evidence only, by the rubric in that file: accept (with the entry) when the attested sign carries the word's dominant English sense;
reject otherwise (a narrow or minor sense, a changed meaning, a grammatical word). ``table`` writes ``concept_map_v1.json``: the accepted
pairs with their evidence, and refuses when any candidate lacks a decision or a decision names an entry that is not a candidate.

    python scripts/build_concept_map.py candidates --data-dir D --output-file signtranslator/generation/concept_map_candidates_v1.json
    python scripts/build_concept_map.py table --candidates F --curation signtranslator/generation/concept_map_curation_v1.json \
        --output-file signtranslator/generation/concept_map_v1.json
    python scripts/build_concept_map.py table --candidates F --curation signtranslator/generation/concept_map_curation_v2.json \
        --output-file signtranslator/generation/concept_map_v2.json        (v2: the review of 2026-12-27; v1 kept for provenance)
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

KIND = "concept-map"
ASLLEX = ("acquisition/2026-10-17-v1/asl-lex-2.0/signdata.csv", "080ecc3de4b307a04dd9b2c2583c22bc623a5c731ab869d6e3905d4a3540fbd3")
ECV = ("acquisition/2026-10-17-v1/asl-signbank/ecv-snapshot-2026-10-18T040017Z/asl.ecv",
       "7f51c84d6e45029bf4464bceff3f4e53504d253746e8c350af4af9f650eb1044")
R10 = ("acquisition/2026-10-17-v1/youtube-asl-v1/round10-mixed-v1/manifest.json",
       "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a")
GATE_V1 = ("acquisition/2026-10-17-v1/youtube-asl-v1/round20/vocab-gate/gate.json",
           "cbbde6092a8b73ca2d135acd61cecb274f06f1bcc75b9959962ec7e351c0790d")
FILES = {"asllex.csv": ASLLEX, "asl.ecv": ECV, "r10.json": R10, "gate1.json": GATE_V1}
ASLLEX_NAMES = ("EntryID", "LemmaID", "SignBankLemmaID")
ASLLEX_TRANSLATIONS = ("SignBankEnglishTranslations", "DominantTranslation", "NondominantTranslations")
LICENCES = {"asl-lex-2.0": "ASL-LEX 2.0 database, CC BY-NC 4.0 (asl-lex.org); cite Sevcikova Sehyr et al. 2021 and Caselli et al. 2017",
            "asl-signbank-ecv": "ASL Signbank public ECV (aslsignbank.com, snapshot 2026-10-18T04:00:17Z); terms per aslsignbank.com"}
DECISIONS = ("accept", "reject")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_pinned(data_dir: Path) -> dict:
    out = {}
    for name, (key, pin) in FILES.items():
        raw = (data_dir / name).read_bytes()
        if sha256(raw) != pin:
            raise SystemExit(f"{name}: SHA-256 {sha256(raw)}, not the pinned {pin} ({key})")
        out[name] = raw
    return out


def gloss_form(gloss: str) -> str:
    """A gloss as the corpora write entries: ASL-LEX's ``_N`` suffix, a parenthesised prefix, the ECV's lower-case variant tag after an
    upper-case stem (``CITYtap``) and trailing digits removed; hyphens and underscores separate words; normalised."""
    from signtranslator.generation.compositional import normalise
    g = re.sub(r"\([^)]*\)", " ", gloss or "").strip()
    g = re.sub(r"_\d+$", "", g)
    if re.search(r"[A-Z]", g):
        g = re.sub(r"(?<=[A-Z0-9])[a-z]+$", "", g)
    g = re.sub(r"\d+$", "", g)
    return " ".join(normalise(g.replace("_", " ").replace("-", " ")))


def split_translations(field: str) -> list[str]:
    from signtranslator.generation.compositional import normalise
    return [t for t in (" ".join(normalise(x)) for x in re.split(r"[,;]", field or "")) if t]


def signs_of(asllex_raw: bytes, ecv_raw: bytes) -> dict:
    """{sign key: {names: {form: [sources]}, translations: {word: [sources]}}}; a source is ``asl-lex-2.0:<EntryID>:<field>`` or
    ``asl-signbank-ecv:<gloss>``."""
    signs = collections.defaultdict(lambda: dict(names=collections.defaultdict(set), translations=collections.defaultdict(set)))
    for r in csv.DictReader(io.StringIO(asllex_raw.decode("latin-1"))):
        key = gloss_form(r["SignBankLemmaID"]) or gloss_form(r["LemmaID"])
        if not key:
            continue
        s = signs[key]
        for f in ASLLEX_NAMES:
            if gloss_form(r[f]):
                s["names"][gloss_form(r[f])].add(f"asl-lex-2.0:{r['EntryID']}:{f}")
        for f in ASLLEX_TRANSLATIONS:
            for t in split_translations(r[f]):
                s["translations"][t].add(f"asl-lex-2.0:{r['EntryID']}:{f}")
    for e in ET.fromstring(ecv_raw).iter():
        if not e.tag.endswith("CVE_VALUE") or not e.text:
            continue
        key = gloss_form(e.text)
        if not key:
            continue
        s = signs[key]
        s["names"][key].add(f"asl-signbank-ecv:{e.text}")
        for t in split_translations(e.get("DESCRIPTION")):
            s["translations"][t].add(f"asl-signbank-ecv:{e.text}")
    return signs


def variant_codes(ecv_raw: bytes) -> frozenset:
    """ECV glosses written as one lower-case token with their variant tag (``ASKix``: askix, ``THURSDAYflick``: thursdayflick): database codes
    some descriptions repeat, not English words."""
    from signtranslator.generation.compositional import normalise
    out = set()
    for e in ET.fromstring(ecv_raw).iter():
        if e.tag.endswith("CVE_VALUE") and e.text:
            raw = " ".join(normalise(e.text.replace("-", "").replace("_", "")))
            if raw and raw != gloss_form(e.text).replace(" ", ""):
                out.add(raw)
    return frozenset(out)


def vocabulary(r10_raw: bytes, gate_raw: bytes) -> dict:
    """{entry: source}: the 2,378 official entries (``official``) and gate v1's admitted entries (``admitted``)."""
    from signtranslator.generation.compositional import ROUND15_CORPORA, training_vocabulary
    r10 = training_vocabulary(json.loads(r10_raw), ROUND15_CORPORA)
    if len(r10) != 2378:
        raise SystemExit(f"r10 holds {len(r10)} entries, not 2,378")
    gate = json.loads(gate_raw)
    if gate.get("void"):
        raise SystemExit("gate v1 is void")
    out = {e: "official" for e in r10}
    out.update({e: "admitted" for e in gate["admitted"] if e not in out})
    return dict(sorted(out.items()))


def excluded_word(w: str, vocab, codes=frozenset()) -> str | None:
    """Why a translation word cannot be a concept-map word, or None."""
    from signtranslator.eval import content_words as CW
    from signtranslator.generation.compositional import STOP_WORDS, inflection_candidates
    if " " in w or not w.isalpha() or not w.isascii():
        return "not one alphabetic token"
    if w in vocab:
        return "a vocabulary entry"
    if w in codes:
        return "an ECV variant code, not an English word"
    if any(len(c) > 1 and c in vocab for c in inflection_candidates(w)):
        return "the official inflection fallback reaches it"
    if w in STOP_WORDS or w in CW.FUNCTION_WORDS or w in CW.NEGATION_WORDS or w in CW.MODAL_WORDS:
        return "a function, negation or modal word"
    if CW.number_key(w) is not None:
        return "a number word"
    if len(w) < 2:
        return "one letter"
    return None


def candidates(signs: dict, vocab: dict, codes=frozenset()) -> dict:
    from signtranslator.generation.compositional import STOP_WORDS
    names_of = collections.defaultdict(set)
    for k, s in signs.items():
        for n in s["names"]:
            names_of[n].add(k)
    pairs = collections.defaultdict(lambda: collections.defaultdict(dict))      # word -> sign -> entry -> evidence
    for k, s in sorted(signs.items()):
        targets = sorted(n for n in s["names"] if n in vocab and len(n) > 1 and n not in STOP_WORDS)
        if not targets:
            continue
        for w, src in s["translations"].items():
            if excluded_word(w, vocab, codes):
                continue
            for e in targets:
                pairs[w][k][e] = dict(translation=sorted(src), name=sorted(s["names"][e]))
    out = {}
    for w in sorted(pairs):
        by_sign = pairs[w]
        options = []
        for k in sorted(by_sign):
            entries = sorted(by_sign[k], key=lambda e: (e != k, len(e.split()), len(e), e))
            options.append(dict(sign=k, entry=entries[0], also=entries[1:], vocabulary=vocab[entries[0]],
                                evidence=by_sign[k][entries[0]]))
        own = sorted(names_of.get(w, set()) - set(by_sign))
        out[w] = dict(options=options, ambiguous=len(options) > 1, own_sign=own)
    return out


def run_candidates(args) -> int:
    raw = read_pinned(Path(args.data_dir))
    vocab = vocabulary(raw["r10.json"], raw["gate1.json"])
    cands = candidates(signs_of(raw["asllex.csv"], raw["asl.ecv"]), vocab, variant_codes(raw["asl.ecv"]))
    payload = dict(kind=f"{KIND}-candidates", version=1, inputs={n: dict(key=k, sha256=p) for n, (k, p) in FILES.items()},
                   licences=LICENCES, vocabulary=dict(entries=len(vocab), sha256=sha256(json.dumps(sorted(vocab)).encode())),
                   counts=dict(words=len(cands), ambiguous=sum(c["ambiguous"] for c in cands.values()),
                               own_sign=sum(bool(c["own_sign"]) for c in cands.values())),
                   note="lexical sources only: no reader, recogniser or evaluation output; no sentence set", candidates=cands)
    data = json.dumps(payload, indent=1, sort_keys=True).encode() + b"\n"
    Path(args.output_file).write_bytes(data)
    print(json.dumps(dict(payload["counts"], sha256=sha256(data))), flush=True)
    return 0


def table(cands: dict, curation: dict) -> dict:
    """The accepted pairs, refusing a missing decision, an unknown word, or an accepted entry that is not one of the word's candidates;
    from version 2, also an accepted entry that is a modal or negation gloss (``lexical_miss.forbidden_target``: L never adds one)."""
    from signtranslator.generation.lexical_miss import forbidden_target
    decisions = curation["decisions"]
    missing = sorted(set(cands["candidates"]) - set(decisions))
    unknown = sorted(set(decisions) - set(cands["candidates"]))
    if missing or unknown:
        raise SystemExit(f"curation: {len(missing)} candidate words without a decision ({missing[:3]}), {len(unknown)} unknown ({unknown[:3]})")
    out = {}
    for w, d in sorted(decisions.items()):
        if d.get("decision") not in DECISIONS:
            raise SystemExit(f"{w}: decision {d.get('decision')!r}")
        if d["decision"] != "accept":
            continue
        opts = {o["entry"]: o for o in cands["candidates"][w]["options"]}
        if d.get("entry") not in opts:
            raise SystemExit(f"{w}: accepted entry {d.get('entry')!r} is not a candidate ({sorted(opts)})")
        if curation.get("version", 1) >= 2 and forbidden_target(d["entry"]):
            raise SystemExit(f"{w}: accepted entry {d['entry']!r} is a modal or negation gloss")
        o = opts[d["entry"]]
        out[w] = dict(entry=d["entry"], sign=o["sign"], vocabulary=o["vocabulary"], evidence=o["evidence"],
                      own_sign=cands["candidates"][w]["own_sign"], note=d.get("reason", ""))
    return out


def run_table(args) -> int:
    craw = Path(args.candidates).read_bytes()
    cands, cur = json.loads(craw), json.loads(Path(args.curation).read_bytes())
    if cur.get("candidates_sha256") != sha256(craw):
        raise SystemExit(f"the curation names candidates {cur.get('candidates_sha256')}, not {sha256(craw)}")
    entries = table(cands, cur)
    version = int(cur.get("version", 1))
    tag = cur.get("tag") or f"v{version}"
    payload = dict(kind=KIND, version=version, tag=tag, candidates_sha256=sha256(craw), curation_sha256=sha256(Path(args.curation).read_bytes()),
                   inputs=cands["inputs"], licences=cands["licences"], rubric=cur["rubric"], words=len(entries), entries=entries,
                   note="DRAFT lever L: no read declared; the map never replaces a matched token (lexical_miss.py)",
                   **({"changes": cur["changes"]} if "changes" in cur else {}))
    data = json.dumps(payload, indent=1, sort_keys=True).encode() + b"\n"
    Path(args.output_file).write_bytes(data)
    print(json.dumps(dict(words=len(entries), sha256=sha256(data))), flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--data-dir", required=True)
    c.add_argument("--output-file", required=True)
    t = sub.add_parser("table")
    t.add_argument("--candidates", required=True)
    t.add_argument("--curation", required=True)
    t.add_argument("--output-file", required=True)
    args = p.parse_args(argv)
    return dict(candidates=run_candidates, table=run_table)[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
