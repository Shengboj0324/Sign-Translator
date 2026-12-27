"""L, the lexical-miss mapping (DRAFT lever: no read declared, nothing switched on anywhere).

A word the selection leaves unmatched is often a word the vocabulary *does* sign under another English form:
- **an irregular inflection** of an entry the official inflection fallback cannot reach ("said": SAY, "children": CHILD, "thought": THINK);
- **a concept** whose sign the vocabulary holds under another English gloss ("conference": MEETING, "community": CITY, "video": MOVIE),
  attested by a lexical source: the sign's ASL-LEX 2.0 or ASL Signbank entry lists the word among its English translations
  (``concept_map_v1.json``, built by ``scripts/build_concept_map.py`` from the lexical sources and a committed curation; no reader,
  recogniser or evaluation output was opened to build or curate it).

``map_misses(rows, text, vocab, ...)`` is a pure, deterministic pass over a finished selection (official, expanded or the meaning pack's).
It only replaces rows that are **unmatched**, single-token and carry no ``via`` (no contraction, number, modality or other mapped row is
touched), so every sign the selection already plans stays as it is. A replaced row keeps its token and becomes
``{"tokens": [t], "entry": e, "kind": "fallback", "via": "irregular" | "concept", "source": t, ...}``: the composition signs it like any
inflection fallback.

**Never mapped:**
- a token the text writes with a capital letter that does not start a sentence (a likely name: names belong to fingerspelling, S), unless
  most of the text's words are written all in capitals (no case evidence);
- a form of ``AMBIGUOUS`` ("left", "bit", "lives": a frequent other reading);
- a modal word or an inflection of one ("needs"), or a token inside a lexical modal span (``vocabulary_expansion._MODAL_WORDS``,
  ``lexical_modal_spans``: the modality mapping M owns those), a stop word, a function word of the concept map's exclusions;
- a target that is not allowed: a multi-letter entry of ``vocab`` or ``extra_vocab``, not a stop word, and, when ``targets`` is given, among
  ``targets`` or ``extra_vocab`` (the free fixes' discipline: an official entry may be reached by a fix only if it passes the gate's G1).
If the text's cased tokens do not line up with ``normalise``, nothing is mapped.

**Order per unmatched token t:** the irregular table (t's lemma, if allowed); else the concept map on t, then on t's irregular lemma, then on
t's regular inflection candidates (``compositional.inflection_candidates``: "conferences": conference: MEETING), the first allowed.

Every mapping is a research hypothesis a fluent signer must confirm, like the modality rules.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
import re

from .compositional import STOP_WORDS, inflection_candidates, normalise

CONCEPT_FILE = Path(__file__).with_name("concept_map_v1.json")
VIAS = ("irregular", "concept")

# ---- the irregular table -------------------------------------------------------------------------------------------------------
#: base -> its irregular past and past participle forms (standard English irregular verbs). A form listed under two bases, or one of
#: ``AMBIGUOUS``, is not used. Forms equal to the base ("put", "cut", "read") need nothing.
_VERBS = """
arise arose arisen | awake awoke awoken | bear bore borne | beat beat beaten | become became become | begin began begun | bend bent bent |
bet bet bet | bind bound bound | bite bit bitten | bleed bled bled | blow blew blown | break broke broken | breed bred bred |
bring brought brought | build built built | burn burnt burnt | buy bought bought | catch caught caught | choose chose chosen |
cling clung clung | come came come | creep crept crept | deal dealt dealt | dig dug dug | draw drew drawn | dream dreamt dreamt |
drink drank drunk | drive drove driven | eat ate eaten | fall fell fallen | feed fed fed | feel felt felt | fight fought fought |
find found found | flee fled fled | fling flung flung | fly flew flown | forbid forbade forbidden | forget forgot forgotten |
forgive forgave forgiven | freeze froze frozen | get got gotten | give gave given | go went gone | grind ground ground | grow grew grown |
hang hung hung | hear heard heard | hide hid hidden | hold held held | keep kept kept | kneel knelt knelt | know knew known |
lead led led | lean leant leant | leap leapt leapt | learn learnt learnt | leave left left | lend lent lent | lie lay lain | lose lost lost |
make made made | mean meant meant | meet met met | mistake mistook mistaken | overcome overcame overcome | pay paid paid |
prove proved proven | ride rode ridden | ring rang rung | rise rose risen | run ran run | say said said | see saw seen | seek sought sought |
sell sold sold | send sent sent | sew sewed sewn | shake shook shaken | shine shone shone | shoot shot shot | show showed shown |
shrink shrank shrunk | sing sang sung | sink sank sunk | sit sat sat | sleep slept slept | slide slid slid | sling slung slung |
speak spoke spoken | speed sped sped | spend spent spent | spin spun spun | spit spat spat | spring sprang sprung | stand stood stood |
steal stole stolen | stick stuck stuck | sting stung stung | stink stank stunk | stride strode stridden | strike struck struck |
string strung strung | strive strove striven | swear swore sworn | sweep swept swept | swim swam swum | swing swung swung |
take took taken | teach taught taught | tear tore torn | tell told told | think thought thought | throw threw thrown |
understand understood understood | undertake undertook undertaken | wake woke woken | wear wore worn | weave wove woven |
weep wept wept | win won won | wind wound wound | withdraw withdrew withdrawn | write wrote written
"""
#: singular -> irregular plural
_NOUNS = """
man men | woman women | child children | person people | foot feet | tooth teeth | mouse mice | goose geese | ox oxen |
knife knives | wife wives | life lives | half halves | shelf shelves | wolf wolves | thief thieves | leaf leaves | loaf loaves |
analysis analyses | crisis crises | thesis theses | hypothesis hypotheses | diagnosis diagnoses | criterion criteria |
phenomenon phenomena
"""
#: forms with a frequent other reading, never lemmatised and never looked up in the concept map: "left" (the direction), "bit" ("a bit"),
#: "lay" (lay and lie), "ground" (the noun), "bound", "wound" (the injury), "rose" (the flower), "bore", "lives" ("she lives": live),
#: "leaves" ("he leaves": leave), "shot" (a vaccine shot), "drunk" (the adjective), "people" (its own word), "spat".
AMBIGUOUS = frozenset("left bit lay ground bound wound rose bore lives leaves shot drunk people spat".split())


def _irregular_table() -> dict[str, str]:
    forms: dict[str, set] = {}
    for item in _VERBS.split("|"):
        base, *rest = item.split()
        for f in rest:
            if f != base:
                forms.setdefault(f, set()).add(base)
    for item in _NOUNS.split("|"):
        base, plural = item.split()
        forms.setdefault(plural, set()).add(base)
    return {f: next(iter(b)) for f, b in sorted(forms.items()) if len(b) == 1 and f not in AMBIGUOUS}


IRREGULAR = _irregular_table()


@functools.lru_cache(maxsize=4)
def concept_table(path: str | None = None) -> dict[str, str]:
    """{word: entry} of the committed concept map (``concept_map_v1.json``)."""
    data = json.loads(Path(path or CONCEPT_FILE).read_text())
    if data.get("kind") != "concept-map" or data.get("version") != 1:
        raise ValueError(f"{path or CONCEPT_FILE}: not the concept map v1")
    return {w: e["entry"] for w, e in data["entries"].items()}


# ---- cased tokens --------------------------------------------------------------------------------------------------------------

_CASED = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")
_APOSTROPHES = ("’", "‘", "ʼ", "â\u0080\u0099", "`")
_SENTENCE_END = set(".!?:;\"“”")


def name_like(text: str) -> list[bool] | None:
    """Per ``normalise`` token: written with a capital letter, not "I", not at a sentence start (the first token, or after . ! ? : ; or a
    quote). All False when most of the text's words of two letters or more are written all in capitals. None when the cased tokens do
    not line up with ``normalise``."""
    raw = text or ""
    for a in _APOSTROPHES:
        raw = raw.replace(a, "'")
    cased = []
    for m in _CASED.finditer(raw):
        before = raw[:m.start()].rstrip()
        cased.append((m[0], not before or before[-1] in _SENTENCE_END))
    if [w.lower() for w, _ in cased] != normalise(text):
        return None
    long_words = [w for w, _ in cased if len(w) > 1 and w.isalpha()]
    if long_words and sum(w.isupper() for w in long_words) * 2 > len(long_words):
        return [False] * len(cased)
    return [w[:1].isupper() and w.lower() != "i" and not start for w, start in cased]


def modal_positions(tokens: list[str]) -> set[int]:
    """Token positions of modal words (and their inflections: "needs", "needed") and of the lexical modal spans (gonna, going to + verb,
    be able to). Clause-free approximation: the whole sentence is one clause here, which only widens the guard."""
    from .vocabulary_expansion import _MODAL_WORDS, lexical_modal_spans
    toks = [dict(text=t, clause=0) for t in tokens]
    out = {k for k, t in enumerate(tokens) if t in _MODAL_WORDS or any(c in _MODAL_WORDS for c in inflection_candidates(t))}
    for s in lexical_modal_spans(toks):
        out.update(range(s["lo"], s["hi"] + 1))
    return out


# ---- the pass ------------------------------------------------------------------------------------------------------------------

def _allowed(vocab, extra_vocab, targets, stop_words):
    extra = extra_vocab or {}

    def ok(e: str | None) -> bool:
        if not e or len(e) < 2 or e in stop_words:
            return False
        if e in extra:
            return True
        return e in vocab and (targets is None or e in targets)
    return ok


def lexical_target(token: str, ok, *, irregular: bool = True, concepts: bool = True, table: dict | None = None) -> tuple[str, str, str] | None:
    """(entry, via, the form that reached it) for one unmatched token, or None (module docstring's order)."""
    if token in AMBIGUOUS:
        return None
    lemma = IRREGULAR.get(token) if irregular else None
    if lemma is not None and ok(lemma):
        return lemma, "irregular", lemma
    if not concepts:
        return None
    table = concept_table() if table is None else table
    for form in [token] + ([lemma] if lemma else []) + inflection_candidates(token):
        if form in table and ok(table[form]):
            return table[form], "concept", form
    return None


def map_misses(rows, text, vocab, *, extra_vocab=None, targets=None, irregular: bool = True, concepts: bool = True,
               table: dict | None = None, stop_words=STOP_WORDS) -> list[dict]:
    """``rows`` with L applied (module docstring). ``vocab``: the official entries; ``extra_vocab``: gate-admitted entries; ``targets``:
    None (any official entry) or the official entries a fix may sign."""
    rows = list(rows)
    if not (irregular or concepts):
        return rows
    names = name_like(text)
    if names is None:
        return rows
    tokens = normalise(text)
    if sum(len(r["tokens"]) for r in rows) != len(tokens):
        raise ValueError("the rows do not cover the text's tokens")
    modal = modal_positions(tokens)
    ok = _allowed(vocab, extra_vocab, targets, stop_words)
    out, at = [], 0
    for r in rows:
        k, at = at, at + len(r["tokens"])
        if r["kind"] != "unmatched" or len(r["tokens"]) != 1 or "via" in r:
            out.append(r)
            continue
        t = r["tokens"][0]
        if names[k] or k in modal or t in stop_words:
            out.append(r)
            continue
        hit = lexical_target(t, ok, irregular=irregular, concepts=concepts, table=table)
        if hit is None:
            out.append(r)
            continue
        entry, via, form = hit
        out.append(dict(tokens=[t], entry=entry, kind="fallback", via=via, source=t, form=form))
    return out


def lexical_statistics(rows) -> dict:
    """Counts of one selection's L rows."""
    return {v: sum(r.get("via") == v for r in rows) for v in VIAS}


__all__ = ["CONCEPT_FILE", "VIAS", "IRREGULAR", "AMBIGUOUS", "concept_table", "name_like", "modal_positions", "lexical_target",
           "map_misses", "lexical_statistics"]
