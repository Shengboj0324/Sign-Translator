"""L, the lexical-miss mapping (DRAFT lever: no read declared, nothing switched on anywhere).

A word the selection leaves unmatched is often a word the vocabulary *does* sign under another English form:
- **an irregular inflection** of an entry the official inflection fallback cannot reach ("said": SAY, "children": CHILD, "thought": THINK);
- **a concept** whose sign the vocabulary holds under another English gloss ("conference": MEETING, "community": CITY, "election": VOTE),
  attested by a lexical source: the sign's ASL-LEX 2.0 or ASL Signbank entry lists the word among its English translations
  (``concept_map_v2.json``, v1 kept for provenance; built by ``scripts/build_concept_map.py`` from the lexical sources and a committed curation; no reader,
  recogniser or evaluation output was opened to build or curate it).

``map_misses(rows, text, vocab, ...)`` is a pure, deterministic pass over a finished selection (official, expanded or the meaning pack's).
It only replaces rows that are **unmatched**, single-token and carry no ``via`` (no contraction, number, modality or other mapped row is
touched), so every sign the selection already plans stays as it is. A replaced row keeps its token and becomes
``{"tokens": [t], "entry": e, "kind": "fallback", "via": "irregular" | "concept", "source": t, ...}``: the composition signs it like any
inflection fallback.

**Never mapped** (each tested):
1. **Names.** A token in any of:
   - ``name_like``: written with a capital letter, not "I", not at a sentence start. Off when most of the text's words of two
     letters or more are written all in capitals: there is no case evidence then.
   - Any entity ``planning.proper_nouns.detect`` finds on ``meaning_trace.tokens_of(text)``: a speaker label, a capitalised run, a
     gazetteer word or phrase in any position and any case, a name after a title.
   - A token written with a capital letter at a sentence start whose lower-case form is a word of ``proper_nouns``' lexicon
     (``name_lexicon()``: its gazetteer, first names, surnames, brands and the proper-noun homographs such as rob, sue, joy, bill, will,
     mark). This is the lower-case lexicon check for sentence-initial names: "Rob said" keeps "Rob" unsigned.
2. **Fixed expressions and the passive.** "done" directly after a form of "be" (``AFTER_BE``, ``BE_FORMS``: "was done" is the
   passive, not FINISH); every token of a phrase of ``PHRASES`` ("make sure", "let me know", "let us", "plead guilty", "recall
   election", "on the other hand", "real estate", ...): the phrase means something its words do not.
3. **Modal words.** A modal word or an inflection of one ("needs"), and every token of a lexical modal span (``lexical_modal_spans``
   with the trace's clauses: gonna, going to + verb, be able to). The modality mapping M owns these.
4. **Ambiguous forms.** A form of ``AMBIGUOUS`` ("left", "bit", "lives": a frequent other reading).
5. **Stop words.**
6. **Disallowed targets.** A target that is not a multi-letter entry of ``vocab`` or ``extra_vocab``, or is a stop word, or is a modal or
   negation gloss (``MODAL_NEGATION``: L never adds a modal or a negation sign), or, when ``targets`` is given, is not among ``targets``
   or ``extra_vocab`` (the free fixes' discipline).

If the text's tokens do not line up with ``normalise`` or the meaning trace cannot tokenise it, nothing is mapped.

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

CONCEPT_FILE = Path(__file__).with_name("concept_map_v2.json")
CONCEPT_VERSIONS = (1, 2)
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
    """{word: entry} of a committed concept map (default ``concept_map_v2.json``; v1 is kept for provenance)."""
    data = json.loads(Path(path or CONCEPT_FILE).read_text())
    if data.get("kind") != "concept-map" or data.get("version") not in CONCEPT_VERSIONS:
        raise ValueError(f"{path or CONCEPT_FILE}: not a concept map")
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


def modal_positions(toks: list[dict]) -> set[int]:
    """Positions of modal words (and their inflections: "needs", "needed") and of the lexical modal spans (gonna, going to + verb,
    be able to), on the meaning trace's tokens (their clauses)."""
    from .vocabulary_expansion import _MODAL_WORDS, lexical_modal_spans
    out = {k for k, t in enumerate(toks) if t["text"] in _MODAL_WORDS or any(c in _MODAL_WORDS for c in inflection_candidates(t["text"]))}
    for s in lexical_modal_spans(toks):
        out.update(range(s["lo"], s["hi"] + 1))
    return out


#: entries L never signs: modal and negation glosses (L must not add a modal or a negation sign)
MODAL_NEGATION = frozenset("""can cannot could will would shall should must may might maybe perhaps future need ought gotta gonna
not no never none nothing nobody neither nor""".split())


def forbidden_target(entry: str) -> bool:
    return any(w in MODAL_NEGATION or w.endswith("n't") for w in entry.split())


#: fixed expressions whose tokens L never maps (the phrase means something its words do not); matched on normalised tokens. The last
#: lines are the in-context review's (``concept_map_curation_v2.json`` ``phrases_from_review``)
PHRASES = tuple(tuple(p.split()) for p in """
make sure|makes sure|made sure|making sure|for sure|sure enough|sure thing
let me know|let us know|let them know|let him know|let her know|let you know|let's|let us|let me|let alone|let go|let down
plead guilty|pleads guilty|pleaded guilty|pled guilty|plead not guilty|pleaded not guilty|pleading guilty
recall election|recall elections|recall vote|recall petition
on the other hand|on one hand|hand in hand|on hand|by hand|hands on|second hand|first hand|hand out|hand over|handed over|handed out
give a hand|lend a hand|out of hand
real estate|for real|real time
as a whole|on the whole|whole lot|a whole lot
well done|done deal|get done|got done
had better|you bet|by the way|in a way|no way
take place|took place|taking place|takes place
once again|over again|all over again
active duty|active shooter|ad hoc|aid package|apart from|as opposed to|at a loss|at all costs|at any cost|at hand
at length|at the moment|attend to|be sure to|birth control|book fair|cheer up|county fair|custom make
customs and border protection|dead heat|done well|emergency response|exhibit a|fair amount|feared dead|fight or flight
flight of stairs|for the moment|frankly speaking|fresh produce|generally speaking|gold rush|got the impression|hand in
heat wave|ice age|ill treatment|ill will|immune response|in labor|job fair|language delayed|let out|middle ages
overwhelming majority|penalty kick|pro choice|provided that|public relations|relief package|response team|rush hour
science fair|shout out|shoutout|significant other|so to speak|speaking of|state fair|stimulus package|stone age
strictly speaking|take advantage|takes advantage|taking advantage|thanks to|time zone|took advantage|trust fund
upper hand|went into labor
""".strip().replace("\n", "|").split("|"))


#: a word never mapped right after a form of "be" (directly preceded: "was done", "it's done" is the passive, not FINISH)
AFTER_BE = frozenset({"done"})
BE_FORMS = frozenset("""am is are was were be been being 's 're it's that's he's she's what's there's here's we're they're you're i'm
everything's""".split())


def passive_positions(tokens: list[str]) -> set[int]:
    return {k for k, t in enumerate(tokens) if t in AFTER_BE and k and tokens[k - 1] in BE_FORMS}


def phrase_positions(tokens: list[str]) -> set[int]:
    out = set()
    for k in range(len(tokens)):
        for ph in PHRASES:
            if tuple(tokens[k:k + len(ph)]) == ph:
                out.update(range(k, k + len(ph)))
    return out


@functools.lru_cache(maxsize=1)
def name_lexicon() -> frozenset:
    """``proper_nouns``' lexicon of proper-noun words (gazetteer, first names, surnames, brands, homographs), lower case."""
    from ..planning import proper_nouns as pn
    return frozenset(pn.GAZETTEER | pn.HOMOGRAPHS | pn.FIRST_NAMES | pn.SURNAMES | pn.BRANDS | {w for ph in pn.PHRASES for w in ph})


def protected_names(text: str, toks: list[dict]) -> set[int] | None:
    """Positions L leaves to names (module docstring, rule 1); None when the cased tokens do not line up."""
    from ..planning import proper_nouns as pn
    names = name_like(text)
    if names is None:
        return None
    out = {k for k, x in enumerate(names) if x}
    for e in pn.detect(toks):
        out.update(range(e["lo"], e["hi"] + 1))
    lex = name_lexicon()
    for k, t in enumerate(toks):
        surface = t.get("surface") or ""
        if surface[:1].isupper() and t["text"] in lex:
            out.add(k)
    return out


# ---- the pass ------------------------------------------------------------------------------------------------------------------

def _allowed(vocab, extra_vocab, targets, stop_words):
    extra = extra_vocab or {}

    def ok(e: str | None) -> bool:
        if not e or len(e) < 2 or e in stop_words or forbidden_target(e):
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
    from ..planning import meaning_trace as mt
    rows = list(rows)
    if not (irregular or concepts):
        return rows
    tokens = normalise(text)
    if sum(len(r["tokens"]) for r in rows) != len(tokens):
        raise ValueError("the rows do not cover the text's tokens")
    try:
        toks = mt.tokens_of(text)
    except ValueError:
        return rows
    names = protected_names(text, toks)
    if names is None or [t["text"] for t in toks] != tokens:
        return rows
    modal = modal_positions(toks)
    fixed = phrase_positions(tokens) | passive_positions(tokens)
    ok = _allowed(vocab, extra_vocab, targets, stop_words)
    out, at = [], 0
    for r in rows:
        k, at = at, at + len(r["tokens"])
        if r["kind"] != "unmatched" or len(r["tokens"]) != 1 or "via" in r:
            out.append(r)
            continue
        t = r["tokens"][0]
        if k in names or k in modal or k in fixed or t in stop_words:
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


__all__ = ["CONCEPT_FILE", "VIAS", "IRREGULAR", "AMBIGUOUS", "MODAL_NEGATION", "PHRASES", "concept_table", "name_like", "modal_positions",
           "forbidden_target", "phrase_positions", "passive_positions", "AFTER_BE", "BE_FORMS", "name_lexicon", "protected_names", "lexical_target", "map_misses", "lexical_statistics"]
