"""Content words of an English reference and whether a reader's English output recovers them (report-only diagnostics).

Used by ``scripts/evaluator_diagnostics.py``. Nothing here trains, reranks or selects: it counts words.

**Tokens** are ``compositional.normalise``'s (lower case, ``[a-z0-9]`` runs with internal apostrophes), so a reference token lines up
one to one with the sign plan's selection rows (``compositional.selection_details`` and the expansions built on it).

**Word classes** (context free, so a rough class: "work" is always the class its most frequent sense has):
- ``function``: the fixed list below (pronouns, determiners, prepositions, conjunctions, auxiliaries, wh-words, discourse and degree
  particles). Not counted.
- ``negation`` and ``modal``: fixed lists, reported beside the content classes and never in the content headline (the meaning pack acts on
  these, so they are kept apart).
- ``number``: digits and number words (cardinals and ordinals).
- ``name``: a token written with a capital in the reference, not at a sentence start, not "I", not a listed word; at a sentence start, a
  capitalised token the lexicon does not hold. Disabled for a reference whose words are mostly written all in capitals.
- ``noun``, ``verb``, ``adj``, ``adv``: the committed lexicon's class (``content_lexicon.json``: WordNet 3.0's most frequent part of speech
  by lemma counts, built by ``scripts/build_content_lexicon.py``).
- ``other``: an alphabetic token the lexicon does not hold (often a new word, a brand, a misspelling); counted as content.

**Recovery**: a reference content token is recovered by a hypothesis when its keys (the token, its lexicon lemmas, its number value) meet
the hypothesis's keys (every token, every lexicon lemma of each, number values of single tokens and of adjacent tens + units pairs).
"""
from __future__ import annotations

import functools
import json
from pathlib import Path
import re

from signtranslator.generation.compositional import normalise

LEXICON_FILE = Path(__file__).with_name("content_lexicon.json")
CONTENT_CLASSES = ("noun", "verb", "adj", "adv", "number", "name", "other")
EXTRA_CLASSES = ("negation", "modal")
POS_CLASS = {"n": "noun", "v": "verb", "a": "adj", "s": "adj", "r": "adv"}

PRONOUNS = """i me my mine myself you your yours yourself yourselves he him his himself she her hers herself it its itself we us our ours
ourselves they them their theirs themselves one's oneself y'all others someone somebody something anyone anybody anything everyone
everybody everything else""".split()
DETERMINERS = """a an the this that these those some any each every all both either another such what which whose whatever whichever
whoever whomever""".split()
PREPOSITIONS = """about above across after against along alongside amid among amongst around at before behind below beneath beside besides
between beyond by despite down during except for from in inside into like near of off on onto out outside over per since than through
throughout till to toward towards under underneath unlike until unto up upon via with within without""".split()
CONJUNCTIONS = """and or but so yet if because though although while whereas unless whether as once""".split()
AUXILIARIES = """am is are was were be been being do does did doing have has had having""".split()
WH_WORDS = """who whom where when why how""".split()
PARTICLES = """there here's there's very too just really well even only also actually anyway oh ok okay yes yeah yep um uh uhm hmm
hey hi hello please etc lot lots kind sort thing things stuff""".split()
# contractions that are pronoun or auxiliary combinations: function words (negated ones are in NEGATION)
CONTRACTIONS = """i'm i've i'll i'd you're you've you'll you'd he's he'll he'd she's she'll she'd it's it'll it'd we're we've we'll we'd
they're they've they'll they'd that's that'll that'd what's what're who's who'd who'll where's when's why's how's let's there're there'll
here're gonna wanna gotta y'know s t ve ll re d m""".split()          # the last: fragments of a contraction written with a space
NEGATION = """not no never nothing nobody none nowhere neither nor noone cannot can't won't don't doesn't didn't isn't aren't wasn't weren't
haven't hasn't hadn't shouldn't wouldn't couldn't mustn't needn't mightn't ain't shan't didn wasn weren isn aren doesn don couldn shouldn
wouldn haven hasn hadn mustn needn""".split()      # the last: "didn t" and the like, a contraction written with a space
MODALS = """can could will would shall should may might must ought""".split()
FUNCTION_WORDS = frozenset(PRONOUNS + DETERMINERS + PREPOSITIONS + CONJUNCTIONS + AUXILIARIES + WH_WORDS + PARTICLES + CONTRACTIONS)
NEGATION_WORDS = frozenset(NEGATION)
MODAL_WORDS = frozenset(MODALS)

UNITS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINALS = """first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth fourteenth fifteenth sixteenth
seventeenth eighteenth nineteenth twentieth thirtieth""".split()
SCALES = {"hundred": "100", "thousand": "1000", "million": "1000000", "billion": "1000000000", "trillion": "1000000000000"}
NUMBER_VALUE = {**{w: str(i) for i, w in enumerate(UNITS)}, **{w: str(20 + 10 * i) for i, w in enumerate(TENS)}, **SCALES}
ORDINAL_VALUE = {w: f"{i + 1}th" for i, w in enumerate(ORDINALS[:20])} | {"twentieth": "20th", "thirtieth": "30th"}
_ORDINAL_DIGITS = re.compile(r"^(\d+)(st|nd|rd|th)$")
_CASED = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)*")
_APOSTROPHES = ("’", "‘", "ʼ", "â\u0080\u0099", "`")
_SENTENCE_END = set(".!?:;\"“”")


@functools.lru_cache(maxsize=4)
def load_lexicon(path: str | None = None) -> dict:
    """{token: [pos, lemma, [other lemmas]]} and its header, from the committed file."""
    return json.loads(Path(path or LEXICON_FILE).read_text())


def number_key(token: str) -> str | None:
    """A number token's value as a digit string ("8", "eight" -> "8"; "3rd", "third" -> "3th"), else None."""
    if token.isdigit():
        return str(int(token)) if len(token) < 16 else token
    if token in NUMBER_VALUE:
        return NUMBER_VALUE[token]
    if token in ORDINAL_VALUE:
        return ORDINAL_VALUE[token]
    m = _ORDINAL_DIGITS.match(token)
    return f"{int(m[1])}th" if m else None


def cased_tokens(text: str) -> list[tuple[str, str, bool]]:
    """[(token, as written, at a sentence start)] for every ``normalise`` token of ``text``, in order. A token is at a sentence start when it
    is the first, or the nearest non-space character before it ends a sentence (. ! ? : ; or a quote)."""
    raw = text or ""
    for a in _APOSTROPHES:
        raw = raw.replace(a, "'")
    out = []
    for m in _CASED.finditer(raw):
        before = raw[:m.start()].rstrip()
        out.append((m[0].lower(), m[0], not before or before[-1] in _SENTENCE_END))
    toks = normalise(text)
    if [t for t, _, _ in out] != toks:
        raise ValueError(f"cased tokens do not line up with normalise on {text!r}")
    return out


def word_class(token: str, written: str, start: bool, lexicon: dict, *, names_on: bool = True) -> str:
    words = lexicon["words"]
    if token in NEGATION_WORDS:
        return "negation"
    if token in MODAL_WORDS:
        return "modal"
    if token in FUNCTION_WORDS:
        return "function"
    if number_key(token) is not None:
        return "number"
    capital = written[:1].isupper() and token != "i"
    if names_on and capital and (not start or token not in words):
        return "name"
    if token in words:
        return POS_CLASS[words[token][0]]
    if "'" in token:            # an unlisted contraction or possessive ("john's"): its head decides
        head = token.split("'")[0]
        if head in FUNCTION_WORDS:
            return "function"
        return POS_CLASS[words[head][0]] if head in words else "other"
    return "other" if token.isalpha() else "function"


def lemmas_of(token: str, lexicon: dict) -> tuple[str, list[str]]:
    """(the lexicon's lemma, its other candidate lemmas); a possessive or unlisted contraction takes its head's."""
    row = lexicon["words"].get(token)
    if row is None and "'" in token:
        head = token.split("'")[0]
        row = lexicon["words"].get(head)
        if row is None:
            return head, []
    return (row[1], list(row[2])) if row else (token, [])


def classify(text: str, lexicon: dict) -> list[dict]:
    """One row per ``normalise`` token: {i, token, cls, lemma, alts}. ``cls`` is a content class, an extra class, or "function"."""
    toks = cased_tokens(text)
    letters = [w for _, w, _ in toks if w.isalpha() and len(w) > 1]
    names_on = not letters or sum(w.isupper() for w in letters) / len(letters) <= .5       # not a caption written in capitals
    out = []
    for i, (t, w, start) in enumerate(toks):
        cls = word_class(t, w, start, lexicon, names_on=names_on)
        if cls == "number" and t.isdigit() and len(t) == 3 and i and toks[i - 1][0].isdigit() and t.startswith("0"):
            cls = "function"        # the "000" of "2,000" (normalise splits at the comma): part of the number before it
        lemma, alts = lemmas_of(t, lexicon)
        out.append(dict(i=i, token=t, cls=cls, lemma=lemma, alts=alts))
    return out


def unit_keys(row: dict) -> frozenset:
    """A reference token's keys: the token, its lemma and other candidate lemmas ("found": found, find), its number value."""
    keys = {row["token"], row["lemma"], *row.get("alts", ())}
    n = number_key(row["token"])
    if n is not None:
        keys.add("#" + n)
    return frozenset(keys)


def hypothesis_keys(hypothesis: str, lexicon: dict) -> frozenset:
    """Every key a hypothesis offers: each token, its lexicon lemmas, the number value of single tokens and of tens + units pairs."""
    toks = normalise(hypothesis)
    words = lexicon["words"]
    keys = set(toks)
    for t in toks:
        row = words.get(t)
        if row:
            keys.add(row[1])
            keys.update(row[2])
        if "'" in t:
            keys.add(t.split("'")[0])
        n = number_key(t)
        if n is not None:
            keys.add("#" + n)
    for a, b in zip(toks, toks[1:]):
        if a in TENS and b in UNITS[1:10]:
            keys.add("#" + str(int(NUMBER_VALUE[a]) + int(NUMBER_VALUE[b])))
    return frozenset(keys)


def recovered(row: dict, keys: frozenset) -> bool:
    return bool(unit_keys(row) & keys)


__all__ = ["CONTENT_CLASSES", "EXTRA_CLASSES", "FUNCTION_WORDS", "NEGATION_WORDS", "MODAL_WORDS", "LEXICON_FILE", "load_lexicon", "number_key",
           "cased_tokens", "word_class", "lemmas_of", "classify", "unit_keys", "hypothesis_keys", "recovered"]
