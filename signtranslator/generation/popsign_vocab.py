"""PS, the PopSign vocabulary fill (DRAFT lever: no read declared, nothing switched on anywhere; text and plans only).

PopSign ASL (v1.0: 250 signs; v2.1: 562 signs, 312 of them new; Deaf signers, CC BY 4.0) is a bank of isolated signs with dozens of
signers per sign. A content word RC0 leaves unsigned is sometimes a word PopSign signs ("cereal", "share", "juice"). ``fill_popsign``
gives such a word a PopSign entry, ``"popsign:<gloss>"``, which a composition would take from a **cached exemplar clip**, never from W14b,
which has no token for it. Its value is small and the exemplar route is blocked for now (``reports/research/dm_news_word_bank.md``,
appendix A: +0.6 points of content-word coverage on spent news captions, +1.0 on How2Sign train; the selfie framing shows one hand and
rarely the forearms, ``reports/popsign_framing_prototype.json``). The same pass, with another table, serves the news word bank.

**Licence discipline.** PopSign's data card lists continuous recognition and sign-to-English translation as unsuitable uses. PopSign
therefore only ever *produces* signing here: no reader, recogniser, back-translator or evaluation instrument is trained, tuned or
calibrated on it, and the quality gate that picks exemplars reads geometry only.

``fill_popsign(rows, text, table)`` is a pure, deterministic pass over a finished selection (RC0 v6's R+P+L rows). Like lever L
(``lexical_miss.map_misses``) it only replaces rows that are **unmatched**, single-token and carry no ``via``, so every sign the selection
already plans stays as it is and L keeps precedence. A replaced row is
``{"tokens": [t], "entry": "popsign:<gloss>", "kind": "exact" | "fallback", "via": "popsign", "source": t, "form": f, "gloss": g}``.

**Never filled** (lever L's guards, reused, not copied): names (``lexical_miss.protected_names``), the modal positions and spans, the fixed
phrases and the passive "done", L's ambiguous forms, stop words; and every gloss the curation does not class ``lexical`` (function words,
modal and negation glosses (the modality mapping owns NEED, MUST, HAVE-TO), name signs, child routines with no English word). A form two
lexical glosses claim is dropped unless the curation gives it to one of them. If the text's tokens do not line up, nothing is filled.

**Order per unmatched token t:** t itself; else its irregular lemma (``lexical_miss.IRREGULAR``: "brought": bring); else its regular
inflection candidates (``compositional.inflection_candidates``: "basements": basement). The first form of the table wins.

The curation (``popsign_curation_v1.json``) is a committed hand decision per gloss from the label and the PopSign (child vocabulary) sense
only; ``borderline_forms`` (homographs whose news or How2Sign sense differs: "train", "party", "present") are off by default and only enter
the report-only "with borderline" variant. Every form is a research hypothesis a fluent signer must confirm.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

from .compositional import STOP_WORDS, inflection_candidates, normalise
from . import lexical_miss as L

CURATION_FILE = Path(__file__).with_name("popsign_curation_v1.json")
CLASSES = ("lexical", "function", "modal_negation", "name", "no_word")
VIA = "popsign"
PREFIX = "popsign:"


@functools.lru_cache(maxsize=4)
def curation(path: str | None = None) -> dict:
    data = json.loads(Path(path or CURATION_FILE).read_text())
    if data.get("kind") != "popsign-curation" or data.get("version") != 1:
        raise ValueError(f"{path or CURATION_FILE}: not a PopSign curation")
    for g, e in data["entries"].items():
        if e["cls"] not in CLASSES:
            raise ValueError(f"{g}: unknown class {e['cls']!r}")
        if e["cls"] in ("name", "no_word") and (e["forms"] or e["borderline_forms"]):
            raise ValueError(f"{g}: a {e['cls']} gloss carries no forms")
    return data


def table(*, borderline: bool = False, path: str | None = None) -> dict[str, str]:
    """{English form: gloss} of the lexical glosses (with ``borderline``: their borderline forms too). A form claimed by two glosses is
    dropped (none is in curation v1; the check stays), as is any modal, negation or stop-word form."""
    claims: dict[str, set] = {}
    for g, e in curation(path)["entries"].items():
        if e["cls"] != "lexical":
            continue
        for f in list(e["forms"]) + (list(e["borderline_forms"]) if borderline else []):
            claims.setdefault(f, set()).add(g)
    return {f: next(iter(gs)) for f, gs in sorted(claims.items())
            if len(gs) == 1 and f not in STOP_WORDS and not L.forbidden_target(f) and f == " ".join(normalise(f))}


def entry_of(gloss: str) -> str:
    return PREFIX + gloss


def target(token: str, tab: dict[str, str]) -> tuple[str, str, str] | None:
    """(gloss, kind, the form that reached it) for one unmatched token, or None (module docstring's order)."""
    if token in L.AMBIGUOUS or token in STOP_WORDS:
        return None
    if token in tab:
        return tab[token], "exact", token
    lemma = L.IRREGULAR.get(token)
    for form in ([lemma] if lemma else []) + inflection_candidates(token):
        if form in tab:
            return tab[form], "fallback", form
    return None


def fill_popsign(rows, text, tab: dict[str, str], *, stop_words=STOP_WORDS, via: str = VIA, prefix: str = PREFIX) -> list[dict]:
    """``rows`` with PS applied (module docstring). ``via`` and ``prefix`` let another exemplar bank (the news word bank,
    ``scripts/dm_bank_coverage.py``) reuse the same pass and guards with its own table: ``tab`` maps an English form to a bank key."""
    from ..planning import meaning_trace as mt
    rows = list(rows)
    if not tab:
        return rows
    tokens = normalise(text)
    if sum(len(r["tokens"]) for r in rows) != len(tokens):
        raise ValueError("the rows do not cover the text's tokens")
    try:
        toks = mt.tokens_of(text)
    except ValueError:
        return rows
    names = L.protected_names(text, toks)
    if names is None or [t["text"] for t in toks] != tokens:
        return rows
    guarded = names | L.modal_positions(toks) | L.phrase_positions(tokens) | L.passive_positions(tokens)
    out, at = [], 0
    for r in rows:
        k, at = at, at + len(r["tokens"])
        if r["kind"] != "unmatched" or len(r["tokens"]) != 1 or "via" in r:
            out.append(r)
            continue
        t = r["tokens"][0]
        hit = None if (k in guarded or t in stop_words) else target(t, tab)
        if hit is None:
            out.append(r)
            continue
        gloss, kind, form = hit
        out.append(dict(tokens=[t], entry=prefix + gloss, kind=kind, via=via, source=t, form=form, gloss=gloss))
    return out


def statistics(rows, via: str = VIA) -> dict:
    return {via: sum(r.get("via") == via for r in rows)}


__all__ = ["CURATION_FILE", "CLASSES", "VIA", "PREFIX", "curation", "table", "entry_of", "target", "fill_popsign", "statistics"]
