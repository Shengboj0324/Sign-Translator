"""A meaning trace for the word planner: which meaning-critical items of the English a word plan carries, and which it
loses (docs/NEXT_PHASE_PLAN.md, "Meaning guard"; the research audit's sections 5.5 and 8.1).

The official selector (``compositional.selection_details``) keeps only vocabulary entries, so a contraction's negation
disappears ("I don't have money" -> MONEY, "I can't go" -> GO) and the output looks complete. This module makes the loss
explicit. It is pure and deterministic: no model, no store, no randomness; the same text and plan give the same trace.

**Items** (``extract_items``; the tokens are ``compositional.normalise``'s, so they line up with the selection's rows):

* **negation**: ``not``/``cannot``, any ``n't`` form, ``never``, ``no`` (and "no one"), ``nobody``, ``nothing``,
  ``none``, ``nowhere``, ``neither``/``nor``, ``without`` (contracted forms included: "nobody's"). Not items (listed under
  ``not_items`` with the reason): a negation word inside a fixed phrase (``nmm_layer.IDIOMS``: "no problem", "not only",
  ...; "can't help but", "couldn't care less": ``NEGATION_IDIOMS``), the ``n't`` of a suggestion ("Why don't you go":
  ``SUGGESTIONS`` followed by a verb of ``SUGGESTION_VERBS``, with or without a question mark; with any other verb,
  "Why don't you like it?", the n't stays a negation item marked ``ambiguous``, at best uncertain), the "not" of
  a "why not" suggestion (the lexical WHY-NOT; signed as such it is no conflict), and in a
  question an ``n't`` auxiliary that opens its clause before a subject ("Isn't it nice?": it asks, it negates nothing;
  ``nmm_layer.question_auxiliaries``). Each negation records its scope: ``modal`` when it negates a modal (can't = not
  able; don't have to, needn't = no obligation), ``predicate`` otherwise (must not = prohibited to; won't; shouldn't),
  ``ambiguous`` for "may not". Negative-polarity words (hardly, barely, scarcely; "few" not after a/the/quite;
  "little" after very/so/too) are negation items of subtype ``negative_polarity``: never critical, uncertain unless
  signed.
* **modality**: can/could (ability), will/'ll/shall/won't (future), would/'d (conditional), must, have/has/had to
  (not "has to do with"), have got to, gotta, need(s) to, needn't (obligation), should/ought to/had better/'d better
  (advice), may/might (possibility). A modal after
  a determiner is a noun ("a can", "his will") and no item. Each records ``negated`` (the negation item attached to it)
  and its ``reading``: inability, prohibition (must not), no_obligation (don't have to, needn't), advice_against,
  negative_future, possibility_not, or the concept itself when affirmative.
* **question**: wh (the wh-word's span; a sentence ending in "?" with a wh-word that does not open with an auxiliary,
  as ``nmm_layer``), yes_no (the question's span, a final tag clause alone), negative_polar (an ``n't`` auxiliary that
  asks), and suggestion ("why don't you/we", "why not" + verb at a clause's start).
* **number**: digits, number words (consecutive ones are one item: "twenty five"), ordinals ("first", "22nd"),
  quantities (half, quarter, dozen, twice, double, triple, "a couple (of)", dozens, hundreds, thousands, millions), times (a ``:`` group, noon, midnight); a
  digit group joined by ``. , : /`` is one compound item (decimal, thousands, time, fraction). A unit right after a
  number (cups, minutes, dollars, pm, o'clock, ...) or a ``$ € £ ¥`` before it or ``%`` after it is its own item of
  subtype ``unit`` (``of``: the number's id). "one" after a determiner ("this one", "the one") is no item, nor is a
  clearly generic "one" (``generic_one``: "One should ...", "One must ...", "if/when one has/can ..."); when unsure
  ("One will be enough") it stays a number item, since over-flagging is the safer error.
* **named_entity**: a capitalised token that does not open its sentence and is not "I" or a discourse opener;
  consecutive ones are one entity ("New York"). A heuristic: How2Sign's capitalisation is noisy.
* **pronoun**: personal pronouns with a role: subject (I, he, she, we, they and their contractions), object (me, him,
  us, them), possessive (my, your, ...), reflexive; "you", "it" and "her" by position (``pronoun_role``).

**States** (``meaning_trace``), each item with its evidence (plan entries, NMM scopes, notes) and channels:

* ``realized``: a kept manual entry derived from the item's tokens carries it (a negation by a negation sign, a modal
  by a sign of its concept (``MODAL_SIGNS``), a number by number signs for every number token, a unit, pronoun or wh-word
  by any entry from its tokens, a name by fingerspelling), or an NMM scope covering a kept sign carries it: channel
  ``nmm``. A negation counts only the headshake its own trigger started (a second negation inside another's merged
  headshake is missing), and a headshake moved onto a sign outside its scope (``nearest_after``/``nearest_before``)
  makes it uncertain; wh or yes/no brows count for their question. A yes/no question has no manual sign: only the NMM realises it.
* ``licensed_omission``: only the documented allowlist ``LICENSED_OMISSIONS``. Articles, copulas, do-support and the
  infinitive "to" are never items (they carry no meaning-critical content), so the list holds the one pronoun case: an
  expletive "it" (extraposition "It's important to stir", weather "it's raining"), which ASL does not sign.
* ``uncertain``: something covers the item but the realisation is not established: a modal signed only by a sign the
  modality option mapped (``vocabulary_expansion.map_modality``; state reason ``mapped``, a negation over it then counts
  as signed), part of a number signed, a compound
  number signed without its separator ("2.5" as TWO FIVE), a modal token signed by a sign of another concept, a named
  entity signed by a lexical sign (it may be another sense: "Bill" as BILL), a symbol unit only matched by a sign
  elsewhere in the plan, a suggestion (no reviewed realisation exists), a negation signed while the modal it negates is
  lost ("don't have to go" as NOT GO reads "don't go").
* ``missing``: nothing carries it.

**Conflicts** (``conflicts``): a negation sign or headshake added where the English negates nothing: the ``n't`` of a
suggestion or an asking auxiliary signed as NOT ("Why don't you go" -> NOT GO turns a suggestion into a negation). A
suggestion so signed becomes critical and missing.

**Critical** (``critical``): every negation, every number and unit, and every modal except affirmative-or-negated
future and conditional (will, would: ASL carries tense by time signs and context; a negated "won't" stays critical through
its negation item). ``critical_missing`` lists the critical items in state ``missing``; ``guard`` gives the verdict
``incomplete`` (a critical item missing, or a conflict), ``uncertain`` (a critical item uncertain) or ``complete``.

**Version 2** (``version="v2"``; opt-in, the default stays v1 until reviewed; ``rc_translate.py --meaning-guard v2``).
Negation, modality, number and pronoun items, the not-items and the conflicts are v1's, unchanged; questions and names
are found anew, suggestions become their own type, and all three are critical (``V2_CRITICAL_TYPES``):

* **question** (``_v2_items``): with a question mark, v1's wh, yes_no, tag and negative_polar items, the opening
  auxiliary read after discourse openers *and greetings* ("Hello, have you ever ...?" is yes/no, not wh); without one,
  subject-auxiliary inversion at the sentence's start (``_inverted``: "Is the store open on Sunday", "Why do I want
  ..."; not the imperatives "Do this", "Do it again", "Have a look"; not an n't auxiliary: "Don't you worry"; not a
  conditional "Should you need help, call me.", "Had I known, ...", "Were it not for you, ..."), recorded as
  ``detected``. A question followed by a later statement in the same text is ``followed_by_statement``: it may be
  rhetorical ("So what do you do? You take ...") or real ("Do you have a car? I need a ride."), so when unmarked it is
  uncertain rather than missing, and stays critical. States: a wh-question is realised by its wh-sign (any position: ASL
  allows initial and final wh-signs) or wh brows; a yes/no, tag or negative-polar question only by yes/no brows (the
  NMM layer, ``--nmm``, which marks only sentences ending in "?") or a manual question marker that a planner adds as
  such (a row with ``via == QUESTION_MARKER_VIA``; the English word "question" signed QUESTION does not count). No
  planner adds one yet, so without ``--nmm`` every yes/no question is missing: the output reads as a statement.
* **suggestion** (``suggestions_v2``; subtypes ``SUGGESTION_SUBTYPES``): v1's "why don't you/we" + a suggestion verb
  and "why not" + a word, "let's" anywhere, "let us" (not "let us know"), a clause-initial "lets" before anything but a
  determiner or pronoun ("lets go"; "it lets you" is the verb), a clause-initial "how about" (not before a person),
  "shall we/I" and "would you mind". Its sentence gets no question item. Realised by a suggestion sign in the sentence
  (``SUGGESTION_SIGNS``: SUGGEST, SHOULD, RECOMMEND, LET'S), for "shall we" and "would you mind" also by yes/no brows
  (the ASL question form) and for "would you mind" by PLEASE; "why not" by the one sign WHY-NOT ("why not" entry), and
  uncertain as WHY then NOT. Missing when the suggestion's WHY or HOW is signed literally (WHY SIT DOWN reads as asking
  for a reason, whatever else is signed), when nothing carries it, or when its n't is signed as NOT (v1's conflict).
  A dropped "let's"/"let us" is uncertain instead (in How2Sign mostly narration filler: "let's take a look"), still
  critical, so the guard asks for review.
* **named_entity** (``proper_nouns.detect``; subtype: the evidence, ``speaker``, ``capitalised``, ``gazetteer`` or
  ``title``): capitalisation outside a sentence's start (tightened: no single letters, common acronyms, words after a
  quotation mark, colon or bracket), a small built-in gazetteer in any position and case (homographs such as "Bill" and
  "May" only when capitalised mid-sentence), speaker labels ("DAVID: ..."); an all-caps sentence uses the gazetteer
  only. Realised when fingerspelled, or signed by the name's own sign (``proper_nouns.SIGNED_PROPER``: days, months,
  countries and cities ASL signs, ...; not a homograph); any other sign over it is uncertain (BILL for "Bill" may be
  the noun; NEW for "New York" is part of it); nothing: missing, except a name found only by capitalisation, which is
  uncertain (that evidence is often a capitalised label: "Quick Mask", "Jump Kick"). Name detection on hand-labelled
  c02/c04 train captions, held-out sample with the detector frozen beforehand (the headline): per name precision
  0.727, recall 0.774; per token 0.865 and 0.692. After one rule was removed on seeing those errors (not blind): per
  token 0.896 and 0.923 held out, 0.776 and 0.949 on all 520 sentences.
  ``reports/meaning_trace_v2_name_eval.json`` (``scripts/meaning_trace_name_eval.py``).

Research only: the English parse is rule-based; fluent signers, not these rules, decide which realisations are acceptable.
"""
from __future__ import annotations

import re

from ..generation.compositional import normalise
from ..grammar import nmm_layer as nl

VERSION = "meaning-trace-v1"
VERSION_V2 = "meaning-trace-v2"
#: ``extract_items``/``meaning_trace``'s ``version`` -> the trace's version string (v1 stays the default)
VERSIONS = {"v1": VERSION, "v2": VERSION_V2}
TYPES = ("negation", "modality", "question", "number", "named_entity", "pronoun")
TYPES_V2 = TYPES + ("suggestion",)
STATES = ("realized", "licensed_omission", "uncertain", "missing")
CRITICAL_TYPES = ("negation", "modality", "number")
KEPT = ("exact", "fallback")          # compositional.KEPT
SPELLED = "spelled"                   # vocabulary_expansion's fingerspelled rows

# ---- lexicons ------------------------------------------------------------------------------------------------------

NEGATION_WORDS = nl.NEGATION_WORDS | frozenset({"neither", "nor", "without", "nowhere"})
#: negative-polarity words: items of type negation, subtype negative_polarity, never critical; "few" not after
#: a/the/quite, "little" only after very/so/too
NEGATIVE_POLARITY = frozenset({"hardly", "barely", "scarcely", "few", "little"})
#: fixed phrases whose n't negates nothing to be signed and whose modal is no modal: (tokens) -> reason
NEGATION_IDIOMS = (("can't", "help", "but"), ("cannot", "help", "but"), ("couldn't", "help", "but"),
                   ("couldn't", "care", "less"))
#: Entries that sign a negation (any entry whose words include one of these, or an n't form).
NEGATION_SIGNS = NEGATION_WORDS | frozenset({"not", "no", "none", "never", "nothing", "nobody", "cannot"})
DETERMINERS = frozenset({"a", "an", "the", "this", "that", "these", "those", "my", "your", "his", "her", "our",
                         "their", "its", "each", "every", "any", "another", "which", "some", "no", "free"})

#: modal lexeme -> concept (a negated form's negation is a negation item of its own)
MODALS = {
    "can": "ability", "could": "ability", "cannot": "ability", "can't": "ability", "couldn't": "ability",
    "will": "future", "shall": "future", "won't": "future", "shan't": "future",
    "would": "conditional", "wouldn't": "conditional",
    "must": "obligation", "mustn't": "obligation", "needn't": "obligation", "gotta": "obligation",
    "should": "advice", "shouldn't": "advice",
    "may": "possibility", "might": "possibility", "mightn't": "possibility",
}
#: contracted modal suffixes on a pronoun or noun ("I'll", "you'd")
MODAL_SUFFIXES = {"'ll": "future", "'d": "conditional"}
#: two-token modals: (first tokens, second token) -> concept ("have to", "ought to", "need to")
PHRASE_MODALS = {("have", "has", "had", "having"): ("to", "obligation"), ("need", "needs", "needed"): ("to", "obligation"),
                 ("ought",): ("to", "advice")}
NON_CRITICAL_MODALITY = frozenset({"future", "conditional"})
#: signs that carry each modal concept (an entry whose words include one of them)
MODAL_SIGNS = {
    "ability": frozenset({"can", "could", "able", "cannot", "can't"}),
    "future": frozenset({"will", "shall", "future", "won't", "later"}),
    "conditional": frozenset({"would", "if", "suppose"}),
    "obligation": frozenset({"must", "have to", "need", "needs", "necessary", "require", "should"}),
    "advice": frozenset({"should", "ought", "suggest", "recommend"}),
    "possibility": frozenset({"may", "might", "maybe", "possible", "perhaps", "probably"}),
}
#: negations that scope over the modal they attach to, by the modal's concept (can't: not able; don't have to: not
#: obliged); "may not" is ambiguous (not permitted, or possibly not)
NEGATION_OVER_MODAL = {"ability": "modal", "obligation": "predicate", "advice": "predicate", "future": "predicate",
                       "conditional": "predicate", "possibility": "predicate"}
READINGS = {("ability", True): "inability", ("obligation", True): "prohibition", ("advice", True): "advice_against",
            ("future", True): "negative_future", ("conditional", True): "conditional_not",
            ("possibility", True): "possibility_not"}

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen").split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
SCALES = ("hundred", "thousand", "million", "billion", "trillion")
CARDINAL_WORDS = frozenset(ONES + TENS) | frozenset(SCALES)
ORDINAL_WORDS = frozenset(("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
                           "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth "
                           "thirtieth fortieth fiftieth sixtieth seventieth eightieth ninetieth hundredth "
                           "thousandth millionth").split())
QUANTITY_WORDS = frozenset({"half", "quarter", "dozen", "twice", "thrice", "double", "triple", "dozens", "hundreds",
                            "thousands", "millions", "billions"})
TIME_WORDS = frozenset({"noon", "midnight"})
NUMBER_SIGN_WORDS = CARDINAL_WORDS | ORDINAL_WORDS | QUANTITY_WORDS | TIME_WORDS | frozenset({"couple"})
UNITS = frozenset((
    "percent per cent dollar dollars buck bucks cent cents penny pennies "
    "second seconds minute minutes hour hours day days week weeks month months year years decade decades "
    "inch inches foot feet yard yards mile miles meter meters metre metres centimeter centimeters millimeter "
    "millimeters kilometer kilometers cm mm km "
    "pound pounds lb lbs ounce ounces oz gram grams kilogram kilograms kg mg "
    "cup cups teaspoon teaspoons tablespoon tablespoons tsp tbsp gallon gallons quart quarts pint pints liter liters "
    "litre litres ml degree degrees times o'clock pm am").split())
SYMBOL_UNITS = {"$": "dollar", "€": "euro", "£": "pound", "¥": "yen", "%": "percent"}
SYMBOL_UNIT_SIGNS = {"dollar": frozenset({"dollar", "dollars", "money"}), "euro": frozenset({"euro", "euros", "money"}),
                     "pound": frozenset({"pound", "pounds", "money"}), "yen": frozenset({"yen", "money"}),
                     "percent": frozenset({"percent", "per cent"})}
#: verbs after which a clause-initial "one" is the generic pronoun ("One should ...", "When one has ...")
GENERIC_ONE_VERBS = frozenset({"has", "needs", "wants", "gets", "feels", "finds", "knows", "can", "could", "may",
                               "might", "should", "must", "ought"})
#: modals after which a clause-initial "one" is generic advice ("One should ...")
GENERIC_ONE_MODALS = frozenset({"should", "must", "ought", "shouldn't", "mustn't"})
ONE_AFTER = DETERMINERS | frozenset({"other", "little", "big", "new", "old", "good", "last", "next", "same", "right",
                                     "wrong", "only", "first", "small", "large", "red", "blue", "green", "white", "black"})

SUBJECT_PRONOUNS = frozenset({"i", "he", "she", "we", "they"})
OBJECT_PRONOUNS = frozenset({"me", "him", "us", "them"})
POSSESSIVE_PRONOUNS = frozenset({"my", "your", "his", "our", "their", "its", "mine", "yours", "ours", "theirs", "hers"})
REFLEXIVE_PRONOUNS = frozenset({"myself", "yourself", "himself", "herself", "itself", "ourselves", "yourselves",
                                "themselves"})
POSITIONAL_PRONOUNS = frozenset({"you", "it", "her"})
PRONOUN_BASES = SUBJECT_PRONOUNS | OBJECT_PRONOUNS | POSSESSIVE_PRONOUNS | REFLEXIVE_PRONOUNS | POSITIONAL_PRONOUNS
PREPOSITIONS = frozenset({"to", "for", "with", "at", "on", "in", "into", "from", "of", "about", "by", "over", "under",
                          "through", "around", "behind", "after", "before", "like", "than", "between", "onto", "toward",
                          "towards", "without", "against", "near", "off", "up", "down", "out"})
SUBJECT_AFTER = nl.CLAUSE_BREAK_WORDS | nl.COORDINATORS | nl.WH_WORDS | frozenset({"that", "when", "then", "where"})

#: The allowlist of licensed omissions: (type, rule, why). Nothing else may be omitted silently.
LICENSED_OMISSIONS = (
    ("pronoun", "expletive_it",
     "an expletive subject 'it' (extraposition: \"It's important to stir\"; weather: \"it's raining\") refers to "
     "nothing; ASL signs no dummy subject"),
)
WEATHER = frozenset({"rain", "rains", "raining", "snow", "snows", "snowing", "cold", "hot", "warm", "sunny", "windy",
                     "cloudy", "dark", "late", "early"})

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*", re.IGNORECASE | re.ASCII)
_APOSTROPHES = ("’", "‘", "ʼ", "â\u0080\u0099", "`")      # compositional._APOSTROPHES


# ---- tokens --------------------------------------------------------------------------------------------------------

def _apostrophised(text: str) -> str:
    text = text or ""
    for a in _APOSTROPHES:
        text = text.replace(a, "'")
    return text


def tokens_of(text: str) -> list[dict]:
    """``compositional.normalise``'s tokens of ``text``, each ``{"i", "text", "surface", "sentence", "clause",
    "before", "after"}``: the lower-case token, its surface form (None when the case cannot be recovered), its sentence
    and clause (``nmm_layer.tokenize``) and the characters between it and its neighbours (for ``$``, ``%`` and
    compound numbers)."""
    words = normalise(text)
    clauses = nl.tokenize(text)
    if [t.text for t in clauses] != words:
        raise ValueError("nmm_layer.tokenize and compositional.normalise disagree on this text")
    plain = _apostrophised(text)
    matches = list(_WORD.finditer(plain))
    aligned = [m.group().lower() for m in matches] == words
    out = []
    for k, w in enumerate(words):
        if aligned:
            m = matches[k]
            before = plain[matches[k - 1].end():m.start()] if k else plain[:m.start()]
            after = plain[m.end():matches[k + 1].start()] if k + 1 < len(matches) else plain[m.end():]
            surface = m.group()
        else:
            before = after = surface = None
        out.append(dict(i=k, text=w, surface=surface, sentence=clauses[k].sentence, clause=clauses[k].clause,
                        before=before, after=after))
    return out


def _base(token: str) -> str:
    return token.split("'")[0]


def is_negation_word(token: str) -> bool:
    """A negation trigger (``nmm_layer.is_negation_trigger``) or neither, nor, without, nowhere (contracted forms too)."""
    return nl.is_negation_trigger(token) or _base(token) in NEGATION_WORDS


def is_negation_entry(entry: str) -> bool:
    """A plan entry that signs a negation."""
    return any(w in NEGATION_SIGNS or w.endswith("n't") for w in (entry or "").split(" "))


def is_number_entry(entry: str) -> bool:
    """A plan entry that signs a number: number words or digits only."""
    words = (entry or "").split(" ")
    return bool(words) and all(w in NUMBER_SIGN_WORDS or w.isdigit() for w in words)


def modal_sign_concepts(entry: str) -> set[str]:
    """The modal concepts a plan entry signs."""
    e = entry or ""
    return {c for c, signs in MODAL_SIGNS.items() if e in signs or any(w in signs for w in e.split(" "))}


# ---- items ---------------------------------------------------------------------------------------------------------

def _item(kind: str, subtype: str, lo: int, hi: int, toks, **attrs) -> dict:
    return dict(type=kind, subtype=subtype, lo=lo, hi=hi, text=" ".join(t["text"] for t in toks[lo:hi + 1]), **attrs)


def _content(toks):
    return [t for t in toks if t["text"] not in nl.OPENERS]


def _clause_starts(sentence_toks) -> list[list[dict]]:
    """The content tokens of each clause of a sentence, in order."""
    return [_content([t for t in sentence_toks if t["clause"] == c]) for c in sorted({t["clause"] for t in sentence_toks})]


#: verbs after "had better" (with "'d better", anything but a determiner or possessive: "'d better + noun" is not
#: English); "I had better results" is no modal
BETTER_VERBS = frozenset({"be", "go", "get", "do", "have", "make", "take", "keep", "stay", "leave", "stop", "start",
                          "check", "call", "ask", "tell", "say", "come", "try", "use", "wait", "hurry", "watch", "eat",
                          "put", "give", "let", "look", "see", "find", "pay", "clean", "wash", "wear", "run", "turn",
                          "bring", "know", "think", "remember", "learn", "practice", "avoid", "listen", "help", "move"})


def _better_verb(toks, k: int, *, contracted: bool) -> bool:
    """Whether "better" at ``k`` makes "had better"/"'d better" a modal: a verb, "not" or the clause's end follows."""
    nxt = toks[k + 1]["text"] if k + 1 < len(toks) and toks[k + 1]["clause"] == toks[k]["clause"] else None
    if nxt is None or nxt == "not" or nxt in BETTER_VERBS:
        return True
    return contracted and nxt not in DETERMINERS and nxt not in POSSESSIVE_PRONOUNS


#: verbs typical of a "why don't you/we ..." suggestion; with any other verb the n't may be a real negation ("Why don't
#: you like it?") and stays an (uncertain) negation item
SUGGESTION_VERBS = frozenset({"go", "try", "come", "sit", "take", "use", "call", "ask", "start", "stop", "make", "check",
                              "get", "put", "give", "let", "look", "see", "wait", "join", "bring"})
SUGGESTION_ADVERBS = frozenset({"just", "all", "both", "now", "first", "then"})


def suggestions(toks) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(suggestions, unsure) token spans at a clause's start. A suggestion: "why don't you/we" + a verb of
    ``SUGGESTION_VERBS`` (adverbs such as "just" skipped), or "why not" + a following word. (The "not" of "why not" is
    the lexical WHY-NOT, which ASL signs too: it is no negation item and no conflict.) Unsure: "why don't you/we"
    + anything else ("Why don't you like it?"), whose n't stays a negation item, at best uncertain."""
    out, unsure = [], []
    for s in sorted({t["sentence"] for t in toks}):
        for clause in _clause_starts([t for t in toks if t["sentence"] == s]):
            words = tuple(t["text"] for t in clause[:3])
            if words in nl.SUGGESTIONS:
                rest = [t["text"] for t in clause[3:] if t["text"] not in SUGGESTION_ADVERBS]
                (out if rest and rest[0] in SUGGESTION_VERBS else unsure).append((clause[0]["i"], clause[2]["i"]))
            elif words[:2] == ("why", "not") and len(clause) >= 3:
                out.append((clause[0]["i"], clause[1]["i"]))
    return out, unsure


def pronoun_role(toks, k: int) -> str | None:
    """The role of token ``k`` if it is a pronoun (module docstring), else None."""
    t = toks[k]["text"]
    base = _base(t)
    if base not in PRONOUN_BASES:
        return None
    if base == "i" or (base in SUBJECT_PRONOUNS) or (t != base and base in POSITIONAL_PRONOUNS and base != "her"):
        return "subject"              # "I", "we", and contractions: "you're", "it's", "you'll"
    if base in OBJECT_PRONOUNS:
        return "object"
    if base in REFLEXIVE_PRONOUNS:
        return "reflexive"
    if base in POSSESSIVE_PRONOUNS:
        return "possessive"
    same = [u for u in toks if u["clause"] == toks[k]["clause"]]
    first = _content(same)
    nxt = toks[k + 1]["text"] if k + 1 < len(toks) and toks[k + 1]["clause"] == toks[k]["clause"] else None
    prev = toks[k - 1]["text"] if k and toks[k - 1]["clause"] == toks[k]["clause"] else None
    if base == "her":
        return "possessive" if nxt is not None and nxt not in PREPOSITIONS and nxt not in nl.COORDINATORS else "object"
    if first and first[0]["i"] == k:
        return "subject"
    if nxt is not None and (nl.is_auxiliary(nxt) or nxt in MODALS or nxt.endswith("n't")):
        return "subject"
    if prev is not None and (prev in SUBJECT_AFTER or nl.is_auxiliary(prev)):
        return "subject"
    return "object"


def _expletive_it(toks, k: int) -> bool:
    """An expletive "it" (``LICENSED_OMISSIONS``): "it is/it's/it was" then, in the same clause, "to" or "that" after
    an adjective, or a weather/time word right after the copula."""
    t = toks[k]["text"]
    clause = toks[k]["clause"]
    rest = [u["text"] for u in toks[k + 1:] if u["clause"] == clause]
    if t == "it's":
        after = rest
    elif t == "it" and rest and rest[0] in ("is", "was", "will", "would"):
        after = rest[1:] if rest[0] in ("is", "was") else rest[2:] if len(rest) > 1 and rest[1] == "be" else []
    else:
        return False
    if not after:
        return False
    if after[0] in WEATHER or (after[0] == "getting" and len(after) > 1 and after[1] in WEATHER):
        return True
    return len(after) >= 2 and after[0] not in DETERMINERS and ("to" in after[1:3] or "that" in after[1:3])


def _number_kind(token: str) -> str | None:
    if any(c.isdigit() for c in token):
        if re.fullmatch(r"[0-9]+", token):
            return "cardinal"
        if re.fullmatch(r"[0-9]+(st|nd|rd|th)", token):
            return "ordinal"
        return "other"
    if token in CARDINAL_WORDS:
        return "cardinal"
    if token in ORDINAL_WORDS:
        return "ordinal"
    if token in QUANTITY_WORDS:
        return "quantity"
    if token in TIME_WORDS:
        return "time"
    return None


def generic_one(toks, k: int) -> bool:
    """Token ``k`` ("one") is the generic pronoun, conservatively: at its clause's start (after openers) before a
    deontic modal ("One should ..."), or after "if"/"when" before a verb of ``GENERIC_ONE_VERBS`` ("when one has ...").
    Anything else ("One will be enough", "One can be enough") stays a number."""
    nxt = toks[k + 1]["text"] if k + 1 < len(toks) and toks[k + 1]["clause"] == toks[k]["clause"] else None
    prev = toks[k - 1]["text"] if k and toks[k - 1]["clause"] == toks[k]["clause"] else None
    if prev in ("if", "when"):
        return nxt in GENERIC_ONE_VERBS
    starts = prev is None or (prev in nl.OPENERS and all(u["text"] in nl.OPENERS for u in toks[:k]
                                                          if u["clause"] == toks[k]["clause"]))
    return starts and nxt in GENERIC_ONE_MODALS


def _numbers(toks) -> list[dict]:
    """Number items and their unit items (module docstring)."""
    out, k = [], 0
    n = len(toks)
    while k < n:
        t = toks[k]["text"]
        kind = _number_kind(t)
        prev = toks[k - 1]["text"] if k else None
        nxt = toks[k + 1]["text"] if k + 1 < n else None
        if kind is None and t == "couple" and (prev == "a" or nxt == "of"):
            kind = "quantity"                                       # "a couple (of)"
        if kind == "cardinal" and t == "one" and (prev in ONE_AFTER or nxt == "another"):
            kind = None                                             # "this one", "the one", "one another"
        if kind == "cardinal" and t == "one" and generic_one(toks, k):
            kind = None                                             # generic "one": "One should ...", "when one has"
        if kind == "ordinal" and t == "second" and (prev in ("a", "one") or (k and _number_kind(prev) == "cardinal")):
            kind = None                                             # "a second", "30 second(s)": a unit, not an ordinal
        if kind is None:
            k += 1
            continue
        lo = hi = k
        subtype = kind
        if t.isdigit():                                             # a compound written number: 2.5, 3:30, 1,000, 1/2
            while hi + 1 < n and toks[hi + 1]["text"].isdigit() and toks[hi]["after"] in (".", ",", ":", "/"):
                hi += 1
            if hi > lo:
                seps = {toks[j]["after"] for j in range(lo, hi)}
                subtype = "time" if seps == {":"} else "fraction" if seps == {"/"} else "compound"
        elif kind == "cardinal":                                    # "twenty five", "three hundred"
            while hi + 1 < n and toks[hi + 1]["text"] in CARDINAL_WORDS and toks[hi + 1]["clause"] == toks[hi]["clause"]:
                hi += 1
        elif t == "couple":
            hi = k
        number = _item("number", subtype, lo, hi, toks, compound=hi > lo and t.isdigit())
        if number["compound"]:
            number["text"] = "".join(toks[j]["text"] + (toks[j]["after"] if j < hi else "") for j in range(lo, hi + 1))
        before = toks[lo]["before"] or ""
        symbol = before.strip()[-1:] if before.strip() else ""
        units = []
        if symbol in SYMBOL_UNITS:
            units.append(dict(type="number", subtype="unit", lo=None, hi=None, text=symbol, unit=SYMBOL_UNITS[symbol],
                              anchor=lo))
        after = (toks[hi]["after"] or "")
        if after.lstrip().startswith("%"):
            units.append(dict(type="number", subtype="unit", lo=None, hi=None, text="%", unit="percent", anchor=hi))
        j = hi + 1
        if j < n and toks[j]["text"] in ("a", "p") and j + 1 < n and toks[j + 1]["text"] == "m":   # "5 p.m."
            units.append(_item("number", "unit", j, j + 1, toks, unit=toks[j]["text"] + "m"))
            j += 2
        elif j < n and toks[j]["text"] in UNITS and toks[j]["clause"] == toks[hi]["clause"] and not (
                toks[j]["text"] == "am" and subtype not in ("cardinal", "time")):
            units.append(_item("number", "unit", j, j, toks, unit=toks[j]["text"]))
            j += 1
        if any(u["unit"] in ("am", "pm", "o'clock") for u in units) and number["subtype"] == "cardinal":
            number["subtype"] = "time"
        out.append(number)
        for u in units:
            u["_of"] = number                                       # replaced by the number's id in extract_items
            out.append(u)
        k = max(hi + 1, j)
    return out


def _named_entities(toks) -> list[dict]:
    out, k = [], 0
    starts = {t["sentence"]: t["i"] for t in reversed(toks)}       # each sentence's first token
    while k < len(toks):
        t = toks[k]
        cap = (t["surface"] or "")[:1].isupper()
        if (not cap or starts[t["sentence"]] == k or _base(t["text"]) == "i" or t["text"] in nl.OPENERS
                or t["text"] in ("ok", "okay")):
            k += 1
            continue
        hi = k
        while (hi + 1 < len(toks) and (toks[hi + 1]["surface"] or "")[:1].isupper()
               and toks[hi + 1]["clause"] == t["clause"] and _base(toks[hi + 1]["text"]) != "i"):
            hi += 1
        out.append(_item("named_entity", "capitalised", k, hi, toks))
        k = hi + 1
    return out


# ---- v2: questions, suggestions, names -----------------------------------------------------------------------------

#: item types v2 makes critical
V2_CRITICAL_TYPES = ("question", "suggestion", "named_entity")
#: greetings skipped, as discourse openers are, before a question's first word ("Hello, have you ever ...?")
GREETINGS = frozenset({"hi", "hello", "hey"})
#: auxiliaries that open a yes/no question without a question mark, and the subjects each may take (``_inverted``)
INVERSION_AUX = frozenset({"is", "are", "was", "were", "am", "can", "could", "will", "would", "should", "shall", "may",
                           "might", "must", "do", "does", "did", "have", "has", "had"})
PERSONAL = frozenset({"i", "you", "he", "she", "it", "we", "they"})
#: auxiliaries whose inversion before a comma clause is a condition, not a question ("Should you need help, ...")
CONDITIONAL_AUX = frozenset({"should", "had", "were"})
SUBJECT_DETERMINERS = frozenset({"the", "a", "an", "this", "that", "these", "those", "my", "your", "his", "her", "our",
                                 "their", "its", "any", "some", "there"})
#: plan rows that mark a question manually (a QM sign): only rows a planner adds as such (``via``), never the English
#: word "question" signed as QUESTION
QUESTION_MARKER_VIA = "question_marker"
#: signs that carry a suggestion (an entry whose words include one): SUGGEST, SHOULD, RECOMMEND, LET'S
SUGGESTION_SIGNS = frozenset({"suggest", "suggestion", "should", "recommend", "let's", "lets"})
SUGGESTION_SUBTYPES = ("why_dont", "why_not", "lets", "how_about", "shall_we", "would_you_mind")
#: after "how about" these ask about a person ("And how about you?"): a question, not a suggestion
HOW_ABOUT_PERSONS = frozenset({"you", "him", "her", "them", "me", "us", "yourself"})


def _lead(sentence_toks) -> list[dict]:
    """The sentence's tokens from its first word that is not a discourse opener or a greeting."""
    for n, t in enumerate(sentence_toks):
        if t["text"] not in nl.OPENERS and t["text"] not in GREETINGS:
            return sentence_toks[n:]
    return []


def _inverted(lead) -> tuple[str, int] | None:
    """("yes_no" or "wh", the wh-word's index) of a sentence without a question mark that opens with subject-auxiliary
    inversion: an auxiliary then a subject ("Is the store open", "Do you want"; not the imperatives "Do this", "Do it
    again", "Have a look"), or a wh-word, an auxiliary and a subject ("Why do I want ...", "Where is the store"). A
    contracted n't auxiliary does not count ("Don't you worry"), nor a conditional inversion: "should", "had" or "were"
    opening a clause that a comma closes before the sentence goes on ("Should you need help, call me.", "Had I known,
    ...", "Were it not for you, ...")."""
    w = [t["text"] for t in lead[:3]]
    same = [t for t in lead[:3] if t["clause"] == lead[0]["clause"]] if lead else []
    if w and w[0] in CONDITIONAL_AUX:
        first = [t for t in lead if t["clause"] == lead[0]["clause"]]
        if len(first) < len(lead) and "," in (first[-1]["after"] or ""):
            return None
    if len(same) >= 2 and w[0] in INVERSION_AUX:
        subj = w[1]
        if w[0] == "do":
            ok = subj in ("i", "you", "we", "they")
        elif w[0] in ("have", "had"):
            ok = subj in PERSONAL - {"it"}
        else:
            ok = subj in PERSONAL or subj in SUBJECT_DETERMINERS
        return ("yes_no", lead[0]["i"]) if ok else None
    if len(same) >= 3 and nl.wh_word(w[0]) and "'" not in w[0] and nl.is_auxiliary(w[1]) and \
            (w[1] in ("do", "does", "did") or w[2] in PERSONAL or w[2] in SUBJECT_DETERMINERS):
        return "wh", lead[0]["i"]
    return None


def suggestions_v2(toks) -> list[tuple[str, int, int]]:
    """(subtype, first, last token) of each suggestion or indirect request (``SUGGESTION_SUBTYPES``): v1's "why don't
    you/we" + a suggestion verb and "why not" + a word (``suggestions``); "let's" anywhere, "let us" (not "let us
    know"), a clause-initial "lets" before anything but a determiner or pronoun ("lets go"; "it lets you" is the verb);
    a clause-initial "how about" (not before a person: "how about you?"), "shall we/I" and "would you mind"."""
    v1, _ = suggestions(toks)
    out = [("why_not" if toks[a + 1]["text"] == "not" else "why_dont", a, b) for a, b in v1]
    used = {i for _, a, b in out for i in range(a, b + 1)}
    for t in toks:
        k = t["i"]
        nxt = toks[k + 1]["text"] if k + 1 < len(toks) and toks[k + 1]["clause"] == t["clause"] else None
        if k in used:
            continue
        if t["text"] == "let's":
            out.append(("lets", k, k))
        elif t["text"] == "let" and nxt == "us" and not (k + 2 < len(toks) and toks[k + 2]["text"] == "know"):
            out.append(("lets", k, k + 1))
    for s in sorted({t["sentence"] for t in toks}):
        for clause in _clause_starts([t for t in toks if t["sentence"] == s]):
            w = [t["text"] for t in clause[:4]]
            if not w or clause[0]["i"] in used:
                continue
            a = clause[0]["i"]
            if w[0] == "lets" and len(w) > 1 and w[1] not in DETERMINERS and w[1] not in PRONOUN_BASES:
                out.append(("lets", a, a))
            elif w[:2] == ["how", "about"] and len(w) > 2 and w[2] not in HOW_ABOUT_PERSONS:
                out.append(("how_about", a, a + 1))
            elif w[:1] == ["shall"] and len(w) > 1 and w[1] in ("we", "i"):
                out.append(("shall_we", a, a + 1))
            elif w[:3] == ["would", "you", "mind"]:
                out.append(("would_you_mind", a, a + 2))
    return sorted(set(out), key=lambda x: x[1])


def _v2_items(text: str, toks) -> list[dict]:
    """v2's question, suggestion and named-entity items (module docstring, "Version 2")."""
    from . import proper_nouns as pn
    items: list[dict] = []
    ends = nl.sentence_ends(text)
    tokenized = nl.tokenize(text)
    sugg = suggestions_v2(toks)
    for kind, a, b in sugg:
        items.append(_item("suggestion", kind, a, b, toks, sentence=toks[a]["sentence"]))
    with_sugg = {toks[a]["sentence"] for _, a, _ in sugg}
    asked = []                                                  # (sentence, its question items)
    for s_ in sorted({t["sentence"] for t in toks}):
        if s_ in with_sugg:
            continue
        mine = [t for t in toks if t["sentence"] == s_]
        lead = _lead(mine)
        found: list[dict] = []
        if ends.get(s_) == "?":
            asking = nl.question_auxiliaries([u for u in tokenized if u.sentence == s_])
            lo, hi = mine[0]["i"], mine[-1]["i"]
            last = _content([t for t in mine if t["clause"] == mine[-1]["clause"]])
            tag = None
            if last and last[0]["clause"] != mine[0]["clause"] and nl.is_auxiliary(last[0]["text"]):
                tag = (min(t["i"] for t in mine if t["clause"] == mine[-1]["clause"]), hi)
            for a in sorted(asking):
                if tag is None or not tag[0] <= a <= tag[1]:
                    found.append(_item("question", "negative_polar", a, a, toks, detected="question_mark"))
            aux_first = bool(lead) and nl.is_auxiliary(lead[0]["text"])
            whs = [t for t in mine if nl.wh_word(t["text"])]
            if whs and not aux_first:
                found += [_item("question", "wh", t["i"], t["i"], toks, wh_word=t["text"], detected="question_mark")
                          for t in whs]
            elif tag is not None:
                found.append(_item("question", "tag", tag[0], tag[1], toks, detected="question_mark"))
            elif not asking:
                found.append(_item("question", "yes_no", lo, hi, toks, detected="question_mark"))
        elif lead:
            inv = _inverted(lead)
            if inv is not None and inv[0] == "yes_no":
                found.append(_item("question", "yes_no", mine[0]["i"], mine[-1]["i"], toks, detected="inversion"))
            elif inv is not None:
                found.append(_item("question", "wh", inv[1], inv[1], toks, wh_word=toks[inv[1]]["text"],
                                   detected="inversion"))
        if found:
            asked.append((s_, found))
            items += found
    sentences = sorted({t["sentence"] for t in toks})
    questions = {s_ for s_, _ in asked} | with_sugg
    for s_, found in asked:                                     # a later statement may answer it: rhetorical?
        if any(x > s_ and x not in questions for x in sentences):
            for it in found:
                it.update(followed_by_statement=True)
    for e in pn.detect(toks):
        items.append(_item("named_entity", e["source"], e["lo"], e["hi"], toks))
    return items


def extract_items(text: str, version: str = "v1") -> tuple[list[dict], list[dict], list[dict]]:
    """(items, not_items, tokens) of ``text`` (module docstring). Items are ordered by first token, then type; each
    has an ``id``. ``not_items``: negation words that are not negations, with the reason. ``version`` "v2" replaces
    the question and named-entity items by v2's and adds suggestion items (``_v2_items``); every other item is v1's."""
    if version not in VERSIONS:
        raise ValueError(f"unknown meaning-trace version {version!r}")
    toks = tokens_of(text)
    if not toks:
        return [], [], toks
    ends = nl.sentence_ends(text)
    idioms = nl.idiom_tokens(nl.tokenize(text))
    sugg, unsure = suggestions(toks)
    in_suggestion = {i for a, b in sugg for i in range(a, b + 1)}
    unsure_nt = {a + 1 for a, _ in unsure}                          # the n't of "why don't you <other verb>"
    idiom_nt = {k for k in range(len(toks)) for ph in NEGATION_IDIOMS
                if tuple(u["text"] for u in toks[k:k + len(ph)]) == ph}
    items: list[dict] = []
    not_items: list[dict] = []
    asking_all: set[int] = set()

    # questions
    tokenized = nl.tokenize(text)
    for s_ in sorted({t["sentence"] for t in toks}):
        mine = [t for t in toks if t["sentence"] == s_]
        mine_sugg = [(a, b) for a, b in sugg if toks[a]["sentence"] == s_]
        for a, b in mine_sugg:
            items.append(_item("question", "suggestion", a, b, toks))
        if ends.get(s_) != "?" or mine_sugg:
            continue
        content = _content(mine)
        asking = nl.question_auxiliaries([u for u in tokenized if u.sentence == s_])
        asking_all |= asking
        lo, hi = mine[0]["i"], mine[-1]["i"]
        last = _content([t for t in mine if t["clause"] == mine[-1]["clause"]])
        tag = None
        if last and last[0]["clause"] != mine[0]["clause"] and nl.is_auxiliary(last[0]["text"]):
            tag = (min(t["i"] for t in mine if t["clause"] == mine[-1]["clause"]), hi)
        for a in sorted(asking):
            if tag is None or not tag[0] <= a <= tag[1]:
                items.append(_item("question", "negative_polar", a, a, toks))
        aux_first = bool(content) and nl.is_auxiliary(content[0]["text"])
        whs = [t for t in mine if nl.wh_word(t["text"])]
        if whs and not aux_first:
            for t in whs:
                items.append(_item("question", "wh", t["i"], t["i"], toks, wh_word=t["text"]))
        elif tag is not None:
            items.append(_item("question", "tag", tag[0], tag[1], toks))
        elif not asking:
            items.append(_item("question", "yes_no", lo, hi, toks))

    # modality
    modals = []
    k = 0
    while k < len(toks):
        t = toks[k]["text"]
        prev = toks[k - 1]["text"] if k else None
        suffix = "'" + t.split("'", 1)[1] if "'" in t else None
        found = None
        if (t == "had" or t.endswith("'d")) and k + 1 < len(toks) and toks[k + 1]["text"] == "better" and \
                _better_verb(toks, k + 1, contracted=t != "had"):
            found = (k, k + 1, "advice", f"{t} better")             # had better, you'd better
        elif any(toks[k:k + len(ph)] and tuple(u["text"] for u in toks[k:k + len(ph)]) == ph for ph in NEGATION_IDIOMS):
            pass                                                    # "can't help but": no modal
        elif t in MODALS and prev not in DETERMINERS:               # not "a can", "his will"
            found = (k, k, MODALS[t], t)
        elif suffix in MODAL_SUFFIXES and _base(t) in PRONOUN_BASES | {"that", "there", "who"}:
            found = (k, k, MODAL_SUFFIXES[suffix], t)               # I'll, you'd
        else:
            for firsts, (second, concept) in PHRASE_MODALS.items():
                if t in firsts and k + 1 < len(toks) and toks[k + 1]["text"] == second and not (
                        k + 3 < len(toks) and toks[k + 2]["text"] == "do" and toks[k + 3]["text"] == "with"):
                    found = (k, k + 1, concept, f"{t} {second}")
                    break
            if found is None and t == "got" and k + 1 < len(toks) and toks[k + 1]["text"] == "to" and prev is not None \
                    and (prev in ("have", "has") or prev.endswith("'ve")):
                found = (k, k + 1, "obligation", "got to")          # have got to, I've got to
        if found is None:
            k += 1
            continue
        lo, hi, concept, lexeme = found
        modals.append(_item("modality", concept, lo, hi, toks, modal=lexeme, concept=concept,
                            via="phrase" if " " in lexeme and not lexeme.endswith(" better") else "word"))
        k = hi + 1

    # negation
    negations = []
    for t in toks:
        w, i = t["text"], t["i"]
        prev = toks[i - 1]["text"] if i else None
        if (w in ("hardly", "barely", "scarcely") or (w == "few" and prev not in ("a", "the", "quite")) or
                (w == "little" and prev in ("very", "so", "too"))):
            negations.append(_item("negation", "negative_polarity", i, i, toks, trigger=i, scope="predicate",
                                   critical=False))
            continue
        if not is_negation_word(w):
            continue
        reason = ("idiom" if i in idioms or i in idiom_nt else "why_not" if i in in_suggestion and w == "not" else
                  "suggestion" if i in in_suggestion else
                  "question_auxiliary" if i in asking_all else None)
        if reason:
            not_items.append(dict(token=i, text=w, reason=reason))
            continue
        hi = i + 1 if w == "no" and i + 1 < len(toks) and toks[i + 1]["text"] == "one" else i
        kind = ("contraction" if w.endswith("n't") else "not" if w in ("not", "cannot") else "never" if w == "never" else
                "determiner" if w == "no" else "coordination" if w in ("neither", "nor") else
                "without" if w == "without" else "quantifier")
        g = _item("negation", kind, i, hi, toks, trigger=i, scope="predicate")
        if i in unsure_nt:
            g["ambiguous"] = "suggestion_or_negative_question"     # "Why don't you like it?": a real negation, maybe
        negations.append(g)
    by_token = {j: m for m in modals for j in range(m["lo"], m["hi"] + 1)}
    for g in negations:
        i = g["trigger"]
        target = None
        if g["subtype"] == "negative_polarity":
            continue
        if i in by_token:                                            # can't, won't, mustn't, cannot, needn't
            target = by_token[i]
        elif toks[i]["text"] == "not" and i - 1 in by_token:          # can not, must not, may not
            target = by_token[i - 1]
        if target is None and toks[i]["text"] in ("don't", "doesn't", "didn't", "not", "never"):
            for j in range(i + 1, min(i + 4, len(toks))):            # don't (really) have to; do not need to
                if j in by_token and by_token[j]["via"] == "phrase" and toks[j]["clause"] == toks[i]["clause"]:
                    target = by_token[j]
                    break
                if toks[j]["text"] not in ("really", "even", "necessarily", "always", "actually", "just"):
                    break
        if target is None or "_neg" in target:
            continue
        if target["via"] == "phrase" or target["modal"] == "needn't":
            g["scope"] = "modal"                                    # not [have to] / not [need to]: no obligation
        elif target["modal"] == "may":
            g["scope"] = "ambiguous"                                # not permitted, or possibly not
        else:
            g["scope"] = NEGATION_OVER_MODAL[target["concept"]]
        target["_neg"], g["_modal"] = g, target
    for m in modals:
        if "_neg" not in m:
            m["reading"] = m["concept"]
        elif m["concept"] == "obligation" and (m["via"] == "phrase" or m["modal"] == "needn't"):
            m["reading"] = "no_obligation"
        elif m["modal"] == "may":
            m["reading"] = "ambiguous_not_permitted_or_possibly_not"
        else:
            m["reading"] = READINGS[(m["concept"], True)]
        m["critical"] = m["concept"] not in NON_CRITICAL_MODALITY
    items += modals + negations

    # numbers, names, pronouns
    items += _numbers(toks)
    items += _named_entities(toks)
    for t in toks:
        role = pronoun_role(toks, t["i"])
        if role is not None:
            it = _item("pronoun", role, t["i"], t["i"], toks, pronoun=_base(t["text"]))
            if _base(t["text"]) == "it" and role == "subject" and _expletive_it(toks, t["i"]):
                it["licensed"] = "expletive_it"
            items.append(it)

    if version == "v2":
        items = [it for it in items if it["type"] not in ("question", "named_entity")] + _v2_items(text, toks)

    # order, ids, links
    rank = {k: n for n, k in enumerate(TYPES_V2)}
    ordered = [it for _, it in sorted(enumerate(items), key=lambda p: (
        p[1]["lo"] if p[1]["lo"] is not None else p[1]["anchor"], rank[p[1]["type"]], p[0]))]
    for k, it in enumerate(ordered):
        it["id"] = f"m{k}"
    for it in ordered:
        if "_of" in it:
            it["of"] = it.pop("_of")["id"]
        it.pop("anchor", None)
        if it["type"] == "negation":
            m = it.pop("_modal", None)
            it["modal_item"] = m["id"] if m is not None else None
        if it["type"] == "modality":
            g = it.pop("_neg", None)
            it["negated"] = g["id"] if g is not None else None
        if version == "v2" and it["type"] in V2_CRITICAL_TYPES:
            it["critical"] = bool(it.get("critical", True))
        else:
            it["critical"] = bool(it["type"] in CRITICAL_TYPES and it.get("critical", True))
    return ordered, not_items, toks


# ---- the plan ------------------------------------------------------------------------------------------------------

def plan_from_rows(rows) -> tuple[list[dict], int]:
    """(the plan's entries, the number of tokens the rows account for) from a selection (``selection_details`` or
    ``vocabulary_expansion.expanded_selection`` rows): each kept or spelled row as ``{"index", "entry", "lo", "hi",
    "kind", "via", "channel"}`` with its source token span. A contraction's or number's later part (``tokens == []``)
    takes its source token's span."""
    out, p, last = [], 0, None
    for r in rows:
        n = len(r.get("tokens") or ())
        if n:
            span = (p, p + n - 1)
            p += n
            last = span
        else:
            span = last
        if r["kind"] in KEPT or r["kind"] == SPELLED:
            if span is None:
                raise ValueError("a kept row without a source token")
            out.append(dict(index=len(out), entry=r["entry"], lo=span[0], hi=span[1], kind=r["kind"],
                            via=r.get("via", "official"), part=r.get("part"),
                            channel="fingerspelling" if r["kind"] == SPELLED else "manual",
                            **({"rule": r["rule"], "mapped": bool(r["mapped"])} if r.get("via") == "modality" else {})))
    return out, p


def nmm_scopes(text: str, rows, words) -> list[dict]:
    """The NMM layer's markers on this plan (``nmm_layer.plan_scopes``) as dicts whose ``words`` index the plan's
    entries (``plan_from_rows``). Needs one plan entry per word (the official selection; no spelled word)."""
    plan, _ = plan_from_rows(rows)
    if [e["entry"] for e in plan] != list(words):
        raise ValueError("NMM scopes need the plan's words to be its kept rows, one for one")
    placed, _ = nl.plan_scopes(text, rows, list(words))
    return [dict(marker=s.marker, lo=s.scope.lo, hi=s.scope.hi, sentence=s.scope.sentence, trigger=s.scope.trigger,
                 words=list(s.words), placement=s.placement) for s in placed]


# ---- states --------------------------------------------------------------------------------------------------------

def _covering(plan, lo, hi):
    return [e for e in plan if e["lo"] <= hi and e["hi"] >= lo]


def _ev(e: dict) -> dict:
    return dict(channel=e["channel"], plan_index=e["index"], entry=e["entry"], tokens=[e["lo"], e["hi"]])


def _nmm_ev(s: dict) -> dict:
    return dict(channel="nmm", marker=s["marker"], plan_words=list(s["words"]), placement=s["placement"],
                tokens=[s["lo"], s["hi"]])


def _state(item: dict, plan, scopes, toks, items_by_id) -> tuple[str, list[dict]]:
    kind, sub = item["type"], item["subtype"]
    if item["lo"] is None:                                           # a symbol unit: no token of its own
        signs = SYMBOL_UNIT_SIGNS.get(item["unit"], frozenset())
        hits = [e for e in plan if e["entry"] in signs]
        if hits:
            return "uncertain", [_ev(e) for e in hits] + [dict(note=f"'{item['text']}' has no token; a sign of its unit "
                                                                    "is elsewhere in the plan")]
        return "missing", [dict(note=f"the symbol '{item['text']}' ({item['unit']}) is not signed")]
    cover = _covering(plan, item["lo"], item["hi"])
    if kind == "negation":
        if sub == "negative_polarity":
            if cover:
                return "realized", [_ev(e) for e in cover]
            return "uncertain", [dict(note="a negative-polarity word, not signed (not critical)")]
        manual = [e for e in cover if is_negation_entry(e["entry"])]
        # a headshake counts only for the negation that started it, and only on a kept sign
        nmm = [s for s in scopes if s["marker"] == "negation" and s.get("trigger") == item["trigger"] and s["words"]]
        ev = [_ev(e) for e in manual] + [_nmm_ev(s) for s in nmm]
        if not ev:
            others = [e["entry"] for e in cover]
            merged = [s for s in scopes if s["marker"] == "negation" and s["lo"] <= item["trigger"] <= s["hi"]]
            return "missing", [dict(note="no negation sign or headshake of its own" +
                                         (f"; its token is signed as {others}" if others else "") +
                                         ("; it lies inside another negation's headshake" if merged else ""))]
        m = items_by_id.get(item.get("modal_item"))
        if not manual and all(s["placement"] != "scope" for s in nmm):
            return "uncertain", ev + [dict(note="its headshake was moved onto a sign outside its scope (the negated "
                                                "predicate was dropped)")]
        if item.get("ambiguous"):
            return "uncertain", ev + [dict(note="\"why don't you/we\" with this verb may be a suggestion or a real "
                                                "negative question")]
        if item["scope"] == "modal" and m is not None and m.get("_state") != "realized" and not m.get("_mapped"):
            return "uncertain", ev + [dict(note=f"it negates the modal '{m['modal']}', which is not signed: the sign "
                                                "negates the predicate instead")]
        return "realized", ev
    if kind == "modality":
        good = [e for e in cover if item["concept"] in modal_sign_concepts(e["entry"]) and not e.get("mapped")]
        if good:
            return "realized", [_ev(e) for e in good]
        mapped = [e for e in cover if e.get("mapped")]
        if mapped:                                                  # vocabulary_expansion's modality option
            note = (f"{item['modal']} is signed by a mapped sign ({', '.join(e['entry'] for e in mapped)}); a fluent "
                    "signer must confirm the mapping")
            return "uncertain", [_ev(e) for e in mapped] + [dict(reason="mapped", rules=sorted({e["rule"] for e in mapped}),
                                                                 note=note)]
        other = [e for e in cover if not is_negation_entry(e["entry"]) and _base(e["entry"]) not in PRONOUN_BASES]
        if other:                                                   # (the pronoun of "we'll" is not a modal's sign)
            return "uncertain", [_ev(e) for e in other] + [dict(note=f"signed, but not by a sign of {item['concept']}")]
        return "missing", [dict(note=f"no sign of {item['concept']} ({item['modal']})")]
    if kind == "number":
        if sub == "unit":
            if cover:
                return "realized", [_ev(e) for e in cover]
            return "missing", [dict(note=f"the unit '{item['text']}' is not signed")]
        tokens = range(item["lo"], item["hi"] + 1)
        numeric = [j for j in tokens if _number_kind(toks[j]["text"]) is not None or toks[j]["text"] == "couple"]
        signed = {j: [e for e in _covering(plan, j, j) if is_number_entry(e["entry"])] for j in numeric}
        done = [j for j in numeric if signed[j]]
        ev = [_ev(e) for j in done for e in signed[j]]
        ev = [x for k, x in enumerate(ev) if x not in ev[:k]]
        if not done:
            others = [e["entry"] for e in cover]
            return "missing", [dict(note="no number sign" + (f"; signed as {others}" if others else ""))]
        if len(done) < len(numeric):
            return "uncertain", ev + [dict(note=f"{len(done)} of {len(numeric)} number tokens signed")]
        if item.get("compound"):
            return "uncertain", ev + [dict(note="a written compound number (decimal, time, thousands or fraction) signed "
                                                "without its separator")]
        return "realized", ev
    if kind == "question":
        if sub == "suggestion":
            return "uncertain", [_ev(e) for e in cover] + [dict(note="a suggestion: no reviewed realisation; it must "
                                                                     "not be signed as a negation")]
        marker = "wh" if sub == "wh" else "yes_no"
        nmm = [s for s in scopes if s["marker"] == marker and s["lo"] <= item["hi"] and s["hi"] >= item["lo"] and s["words"]]
        manual = cover if sub == "wh" else []
        ev = [_ev(e) for e in manual] + [_nmm_ev(s) for s in nmm]
        if ev:
            return "realized", ev
        return "missing", [dict(note=("no wh-sign and no wh brows" if sub == "wh" else
                                      "a yes/no question has no manual sign; no yes/no brows"))]
    if kind == "named_entity":
        spelled = [e for e in cover if e["channel"] == "fingerspelling"]
        if spelled:
            return "realized", [_ev(e) for e in spelled]
        if cover:
            return "uncertain", [_ev(e) for e in cover] + [dict(note="a lexical sign for a name may be another sense")]
        return "missing", [dict(note="neither signed nor spelled")]
    if kind == "pronoun":
        if cover:
            return "realized", [_ev(e) for e in cover]
        if item.get("licensed"):
            why = next(w for t_, rule, w in LICENSED_OMISSIONS if rule == item["licensed"])
            return "licensed_omission", [dict(note=why, rule=item["licensed"])]
        return "missing", [dict(note="no sign, point or locus for this pronoun")]
    raise ValueError(f"unknown item type {kind}")


def _sentence_span(toks, s: int) -> tuple[int, int]:
    mine = [t["i"] for t in toks if t["sentence"] == s]
    return mine[0], mine[-1]


def _state_v2(item: dict, plan, scopes, toks) -> tuple[str, list[dict]]:
    """The state of a v2 question, suggestion or named-entity item (module docstring, "Version 2")."""
    from . import proper_nouns as pn
    kind, sub = item["type"], item["subtype"]
    cover = _covering(plan, item["lo"], item["hi"])
    s_lo, s_hi = _sentence_span(toks, toks[item["lo"]]["sentence"])
    in_sentence = _covering(plan, s_lo, s_hi)
    if kind == "question":
        marker = "wh" if sub == "wh" else "yes_no"
        nmm = [s for s in scopes if s["marker"] == marker and s["lo"] <= item["hi"] and s["hi"] >= item["lo"] and s["words"]]
        if sub == "wh":
            manual = [e for e in cover if not is_negation_entry(e["entry"])]
        else:
            manual = [e for e in in_sentence if e.get("via") == QUESTION_MARKER_VIA]
        ev = [_ev(e) for e in manual] + [_nmm_ev(s) for s in nmm]
        if ev:
            return "realized", ev
        note = ("no wh-sign and no wh brows" if sub == "wh" else
                "no question marker: no yes/no brows (the NMM layer, --nmm) and no QM sign; the output reads as a "
                "statement")
        if item.get("detected") == "inversion":
            note += " (no question mark: the NMM layer marks only sentences ending in '?')"
        if item.get("followed_by_statement"):
            return "uncertain", [dict(note=note + "; a statement follows, so it may be rhetorical (answered at once) "
                                               "or a real question (\"Do you have a car? I need a ride.\")",
                                      reason="followed_by_statement")]
        return "missing", [dict(note=note)]
    if kind == "suggestion":
        wh_tok = item["lo"] if sub in ("why_dont", "why_not", "how_about") else None
        literal = [e for e in plan if wh_tok is not None and e["lo"] <= wh_tok <= e["hi"]]
        if sub == "why_not":
            whole = [e for e in literal if e["entry"] == "why not"]
            if whole:
                return "realized", [_ev(e) for e in whole]
            nots = [e for e in plan if e["lo"] <= item["hi"] <= e["hi"] and is_negation_entry(e["entry"])]
            if literal and nots:
                return "uncertain", [_ev(e) for e in literal + nots] + [dict(
                    note="signed WHY then NOT, two signs: whether they read as the suggestion WHY-NOT is unreviewed")]
        if literal:
            return "missing", [_ev(e) for e in literal] + [dict(
                note=f"signed literally as {literal[0]['entry'].upper()}: it reads as a question "
                     + ("for a reason" if sub != "how_about" else "about manner") + ", not a suggestion")]
        signs = [e for e in in_sentence if any(w in SUGGESTION_SIGNS for w in e["entry"].split(" "))]
        if sub == "would_you_mind":
            signs += [e for e in in_sentence if e["entry"] == "please"]
        ev = [_ev(e) for e in signs]
        if sub in ("shall_we", "would_you_mind"):
            ev += [_nmm_ev(s) for s in scopes if s["marker"] == "yes_no" and s["lo"] <= s_hi and s["hi"] >= s_lo
                   and s["words"]]
        if ev:
            return "realized", ev
        if sub == "lets":
            return "uncertain", [dict(note="no sign carries \"let's\" (LET'S, SUGGEST, SHOULD): often narration filler "
                                           "(\"let's take a look\"), so uncertain, not missing; a reviewer decides",
                                      reason="lets_dropped")]
        return "missing", [dict(note="no sign carries the suggestion (SUGGEST, SHOULD, LET'S"
                                     + (", PLEASE or yes/no brows" if sub in ("shall_we", "would_you_mind") else "")
                                     + ")")]
    if kind == "named_entity":
        name = " ".join(pn._stem(t["text"]) for t in toks[item["lo"]:item["hi"] + 1])
        signed = pn.SIGNED_PROPER - pn.HOMOGRAPHS
        whole = [e for e in cover if e["channel"] == "manual" and e["entry"] == name and name in signed]
        if whole:
            return "realized", [_ev(e) for e in whole]
        per_token = {}
        for j in range(item["lo"], item["hi"] + 1):
            per_token[j] = [e for e in _covering(plan, j, j) if e["channel"] == "fingerspelling" or (
                e["entry"] == pn._stem(toks[j]["text"]) and e["entry"] in signed)]
        if all(per_token.values()):
            ev = [_ev(e) for j in per_token for e in per_token[j]]
            return "realized", [x for k, x in enumerate(ev) if x not in ev[:k]]
        if cover:
            return "uncertain", [_ev(e) for e in cover] + [dict(
                note="signed, but not by fingerspelling or a sign of this name: a lexical sign may be another sense "
                     "(\"Bill\" as BILL) or only part of the name")]
        if sub == "capitalised":
            return "uncertain", [dict(note="neither signed nor fingerspelled, but found only by capitalisation (often a "
                                           "capitalised label, not a name): uncertain, not missing",
                                      reason="capitalised_only")]
        return "missing", [dict(note="neither signed nor fingerspelled: the name is lost")]
    raise ValueError(f"not a v2 item type: {kind}")


def meaning_trace(text: str, rows=None, *, plan=None, scopes=None, selector: str | None = None,
                  version: str = "v1") -> dict:
    """The trace of ``text`` under a word plan: ``rows`` (a selection's rows; ``plan_from_rows``) or ``plan`` (its
    entries), and optionally the NMM layer's ``scopes`` (``nmm_scopes``). JSON-serialisable (module docstring).
    ``version``: "v1" (the default, unchanged) or "v2" (questions, suggestions and names critical)."""
    items, not_items, toks = extract_items(text, version)
    if rows is not None:
        if plan is not None:
            raise ValueError("give rows or plan, not both")
        plan, n = plan_from_rows(rows)
        if n != len(toks):
            raise ValueError("the selection's tokens are not this text's tokens")
        if [t for r in rows for t in (r.get("tokens") or ())] != [t["text"] for t in toks]:
            raise ValueError("the selection's tokens are not this text's tokens")
    plan = list(plan or [])
    scopes = list(scopes or [])
    by_id = {it["id"]: it for it in items}
    # modals first: a negation over a modal reads the modal's state
    for it in sorted(items, key=lambda x: x["type"] != "modality"):
        if version == "v2" and it["type"] in V2_CRITICAL_TYPES:
            state, ev = _state_v2(it, plan, scopes, toks)
        else:
            state, ev = _state(it, plan, scopes, toks, by_id)
        it["_state"] = state
        it["state"] = state
        it["evidence"] = ev
        it["channels"] = sorted({e["channel"] for e in ev if "channel" in e})
        if any(e.get("reason") == "mapped" for e in ev):
            it["_mapped"] = True
            it["state_reason"] = "mapped"
    for it in items:
        it.pop("_state", None)
        it.pop("_mapped", None)
    conflicts = []
    reasons = {n["token"]: n["reason"] for n in not_items}
    for e in plan:
        if not is_negation_entry(e["entry"]):
            continue
        if any(it["type"] == "negation" and e["lo"] <= it["trigger"] <= e["hi"] for it in items):
            continue
        why = next((reasons[j] for j in range(e["lo"], e["hi"] + 1) if reasons.get(j) in ("suggestion",
                                                                                          "question_auxiliary")), None)
        if why:
            conflicts.append(dict(type="spurious_negation", channel=e["channel"], plan_index=e["index"], entry=e["entry"],
                                  tokens=[e["lo"], e["hi"]], reason=why))
    for s in scopes:
        if s["marker"] == "negation" and s.get("trigger") is not None and \
                reasons.get(s["trigger"]) in ("suggestion", "question_auxiliary") and s["words"]:
            conflicts.append(dict(type="spurious_negation", channel="nmm", plan_words=list(s["words"]),
                                  tokens=[s["trigger"], s["trigger"]], scope=[s["lo"], s["hi"]],
                                  reason=reasons[s["trigger"]]))
    for it in items:                                                # a suggestion signed as a plain negation
        if (it["type"] == "question" and it["subtype"] == "suggestion") or it["type"] == "suggestion":
            hits = [c for c in conflicts if it["lo"] <= c["tokens"][0] <= it["hi"]]
            if hits:
                it.update(critical=True, state="missing", channels=sorted({c["channel"] for c in hits}))
                it["evidence"] = it["evidence"] + [dict(note="signed as a plain negation: the suggestion is lost")]
    summary = {}
    for it in items:
        summary.setdefault(it["type"], {k: 0 for k in STATES})[it["state"]] += 1
    trace = dict(kind="meaning-trace", version=VERSIONS[version], selector=selector, text=text, tokens=[t["text"] for t in toks],
                 plan=plan, nmm_scopes=scopes, items=items, not_items=not_items, conflicts=conflicts, summary=summary)
    trace["guard"] = guard(trace)
    return trace


# ---- the guard -----------------------------------------------------------------------------------------------------

def _brief(it: dict) -> dict:
    return {k: it[k] for k in ("id", "type", "subtype", "text", "state", "lo", "hi") if k in it}


def critical_missing(trace: dict) -> list[dict]:
    """The trace's critical items (negation, modality except future/conditional, number and unit) in state missing."""
    return [it for it in trace["items"] if it.get("critical") and it["state"] == "missing"]


def critical_uncertain(trace: dict) -> list[dict]:
    return [it for it in trace["items"] if it.get("critical") and it["state"] == "uncertain"]


def guard(trace: dict) -> dict:
    """The verdict: ``incomplete`` when a critical item is missing or a conflict (an added negation) exists,
    ``uncertain`` when a critical item is uncertain, else ``complete``."""
    missing = critical_missing(trace)
    unsure = critical_uncertain(trace)
    status = "incomplete" if missing or trace["conflicts"] else "uncertain" if unsure else "complete"
    return dict(status=status, critical_missing=[_brief(it) for it in missing],
                critical_uncertain=[_brief(it) for it in unsure], conflicts=len(trace["conflicts"]))


#: v2's names of its item types in ``describe``
V2_NAMES = {"question": {"yes_no": "yes/no question", "wh": "wh-question", "tag": "tag question",
                         "negative_polar": "yes/no question", None: "question"},
            "suggestion": {None: "suggestion"}, "named_entity": {None: "name"}}


def describe(trace: dict) -> str:
    """One line for a person: the verdict and what is missing or wrong."""
    g = trace["guard"]
    v2 = trace.get("version") == VERSION_V2

    def name(it):
        if it["subtype"] == "unit":
            return "unit"
        if v2 and it["type"] in V2_NAMES:
            return V2_NAMES[it["type"]].get(it["subtype"], V2_NAMES[it["type"]][None])
        return it["type"]
    parts = [f"{name(it)} '{it['text']}' missing" for it in g["critical_missing"]]
    parts += [f"negation added from '{' '.join(trace['tokens'][c['tokens'][0]:c['tokens'][1] + 1])}' ({c['reason']})"
              for c in trace["conflicts"]]
    parts += [f"{name(it)} '{it['text']}' uncertain" for it in g["critical_uncertain"]]
    return g["status"].upper() + (": " + "; ".join(parts) if parts else "")
