"""Phase 3 vocabulary expansion (``reports/vocab_expansion.md``): options on top of the official word selection that
raise coverage without changing a word the official form already signs. Every option is off by default, and with no
option the selection is ``compositional.selection_details`` itself, row for row.

Pure Python and NumPy: no model, no instrument, no store. The pieces:

**Free fixes** (``expanded_selection(..., contractions=True, digits=True)``), applied only to tokens the official
selection leaves *unmatched*, so every official match (exact, fallback, stop) is kept as it was:
- **contractions** (``expand_contraction``): ``n't`` is always ``not`` (the auxiliary is kept as its own word: "can't"
  -> can not, "won't" -> will not, "don't" -> do not); ``'m`` am, ``'re`` are, ``'ll`` will, ``'ve`` have, ``'d`` would;
  ``'s`` is ``is`` after the closed list ``S_IS`` (it's, that's, there's, what's ...) and a possessive elsewhere, where
  it is dropped ("mother's" -> mother); "let's" -> let us. Each part is matched alone against the vocabulary (no
  phrase matching across parts), with the stage-1 inflection fallback and stop words, exactly as a token would be;
- **digits** (``number_words``): a token of digits becomes its English number words ("25" -> twenty five; years
  1100-1999 and 2010-2099 read in pairs, "1990" -> nineteen ninety, "1900" -> nineteen hundred), and an ordinal
  ("1st", "22nd") its ordinal words; anything else with a digit (leading zeros, "3d", over 999,999,999) is left
  unmatched. A number is signed only if *every* one of its words is (r10 lacks fifty..ninety, so 75 is not "five"),
  and a digit token inside a decimal, thousands separator, time, fraction or amount of money is left unmatched
  (``compound_digit_tokens``).
- both fixes may sign only ``fix_targets``: official entries that pass the gate's G1 ("we", R5 0.133, does not).
A part row carries ``via`` ("contraction" or "number") and ``source`` (the token). The token is counted once: on the
first *kept* part's row, the other parts carry no token (``tokens == []``), so token shares still add up.

**Gated words** (``extra_vocab``): entries of another held vocabulary admitted by the quality gate (``gate_entry``).
They fill only runs of tokens that are still unmatched after the official selection and the free fixes (longest entry
first, greedy, inside the run), so an added entry never replaces or splits an official match. Rows: kind "exact" or
"fallback", ``via`` "gated".

**Fingerspelling** (``spelling``): a still-unmatched alphabetic token that is a name (by default) or, on request, a
rare word with no known gloss (``spelling_candidate``, ``_spell``; at most 12 letters per sentence) is spelled with
the vocabulary's single-letter entries (ASLLVD's 26 letters, which the prior trained on), each letter *generated* by the prior as any word is; no clip is retrieved. Row kind "spelled",
``entry`` the word, ``letters`` its letter entries. ``words_and_groups`` turns rows into the word list the composition
generates (a spelled word becomes its letters) and the group of each word (None, or the spelled word's index), and
``spelled_fitted_plan`` gives such a sentence its frame plan.

**Modality mapping** (``modality=True``; ``map_modality``, ``MODALITY_RULES``): an English modal the selection leaves
unsigned is signed by a vocabulary sign of its concept, by documented rules (``MODALITY_RULES``; the label inventory:
reports/modality_inventory.json). It is the one option that may replace rows the official selection kept (the GO of
"going to show"), and only inside a modal span.
The spans are ``meaning_trace.extract_items``' modality items (so the trace and the mapping read one parse), plus three
lexical ones the trace does not count: "gonna", "going to" + a verb of ``GOING_TO_VERBS`` (future) and "be able to"
(ability). A span is mapped only if no row already signs its concept, no row straddles its edge, and a label of its
rule is allowed: a multi-letter entry of ``vocab`` (restricted to ``fix_targets`` when given, as the free fixes) or of
``extra_vocab`` (the gate-admitted entries). No label is invented, and a span whose rule has no allowed label stays
as it was. A modal token's own n't is kept: the token is mapped only if NOT is allowed too ("won't" -> FUTURE NOT,
"mightn't" -> MAYBE NOT; "can't"/"couldn't" -> CANNOT when allowed). Negated "have to"/"need to" and "needn't" (no
obligation) map only to NEED, never to MUST (NOT MUST reads as a prohibition), and only when a kept row signs their
negation. Never mapped (``MODALITY_UNMAPPED``, ``modality_why_not``): "would" (no sign), "may not" (permission or
possibility), an obligation after a negation word of its clause or a noun "need" ("Nobody has to", "no need to": MUST
could read NO MUST), the month "May", a "could" whose reading is unsure (epistemic "could" after it/this/that/there
or "could have" + participle is MAYBE; with a personal subject or a "Could you" request, CAN), "was/were going to"
and "Shall we/I".  A mapped row has ``via`` "modality", its ``rule`` and ``mapped`` (False only
when the label is the modal's own word, "mustn't" -> MUST NOT); the meaning trace counts a mapped modal as uncertain
with the state reason "mapped". Research only: a fluent signer must confirm every rule.

**Quality gate** (``gate_entry``, ``GATE``): an added entry is admitted only if its generated sign is reliably
recognised by scorers outside v1, its parent and the mirror (recogniser v3d ranks over the 16 samples, recogniser v2
on the same samples, draw agreement); otherwise it stays dropped (or is spelled, if it qualifies). G0-G3 rest on ASL
Citizen (its glosses are the labels; v2 and v3d trained on it); only G4 is free of it, so a public build needs the
owner's consent decision, as best of 16 does.

**Letter check** (``letter_centroids``, ``classify_handshapes``, ``letter_check``): letters have no recogniser label,
so a letter's generated samples are classified by the nearest centroid of real ASLLVD *train* letter clips' dominant
handshapes; the check is meaningful only if the same classifier recognises held-out real letter clips, a sample that
copies a train clip does not count (``copy_threshold``), and it cannot separate ``HANDSHAPE_AMBIGUOUS`` pairs. It is a
floor, not validation: fingerspelling stays unvalidated until a generated-letter read.
"""
from __future__ import annotations

import re
import string

import numpy as np

from .compositional import FPS, STOP_WORDS, _matchable, inflection_candidates, normalise, selection_details

OPTIONS = ("contractions", "digits", "extra_vocab", "spelling", "modality")

# ---- contractions -----------------------------------------------------------------------------------------------

S_IS = frozenset({"it", "that", "there", "here", "what", "who", "where", "how", "when", "why", "he", "she", "this",
                  "everything", "something", "nothing", "everyone", "someone", "everybody", "somebody", "nobody",
                  "anything", "anyone"})
IRREGULAR = {"won't": ("will", "not"), "can't": ("can", "not"), "shan't": ("shall", "not"), "ain't": ("is", "not"),
             "let's": ("let", "us")}
SUFFIXES = (("n't", "not"), ("'m", "am"), ("'re", "are"), ("'ll", "will"), ("'ve", "have"), ("'d", "would"))


def expand_contraction(token: str) -> list[str] | None:
    """The words of an English contraction (module docstring), or None when ``token`` is not one. A possessive
    ``'s`` gives the noun alone."""
    t = token.lower()
    if "'" not in t:
        return None
    if t in IRREGULAR:
        return list(IRREGULAR[t])
    for suffix, word in SUFFIXES:
        stem = t[:-len(suffix)]
        if t.endswith(suffix) and stem.isalpha():
            return [stem, word]
    if t.endswith("'s") and t[:-2].isalpha():
        stem = t[:-2]
        return [stem, "is"] if stem in S_IS else [stem]
    return None


# ---- digits -------------------------------------------------------------------------------------------------------

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
ORDINAL = dict(one="first", two="second", three="third", four="fourth", five="fifth", six="sixth", seven="seventh",
               eight="eighth", nine="ninth", ten="tenth", eleven="eleventh", twelve="twelfth", thirteen="thirteenth",
               fourteen="fourteenth", fifteen="fifteenth", sixteen="sixteenth", seventeen="seventeenth",
               eighteen="eighteenth", nineteen="nineteenth", twenty="twentieth", thirty="thirtieth",
               forty="fortieth", fifty="fiftieth", sixty="sixtieth", seventy="seventieth", eighty="eightieth",
               ninety="ninetieth", hundred="hundredth", thousand="thousandth", million="millionth", zero="zeroth")
_ORDINAL_TOKEN = re.compile(r"^([0-9]+)(st|nd|rd|th)$")


def cardinal_words(n: int) -> list[str]:
    """English cardinal words of 0 <= n <= 999,999,999, without "and" or hyphens ("one hundred five")."""
    if not 0 <= n <= 999_999_999:
        raise ValueError("cardinal_words covers 0 to 999,999,999")
    if n < 20:
        return [ONES[n]]
    if n < 100:
        return [TENS[n // 10]] + ([ONES[n % 10]] if n % 10 else [])
    if n < 1000:
        return [ONES[n // 100], "hundred"] + (cardinal_words(n % 100) if n % 100 else [])
    for size, name in ((1_000_000, "million"), (1000, "thousand")):
        if n >= size:
            return cardinal_words(n // size) + [name] + (cardinal_words(n % size) if n % size else [])
    raise AssertionError("unreachable")


def number_words(token: str) -> list[str] | None:
    """The number words of a digit token (module docstring), or None."""
    m = _ORDINAL_TOKEN.match(token)
    if m:
        digits = m.group(1)
        if digits.startswith("0") or int(digits) == 0 or int(digits) > 999_999_999:
            return None
        words = cardinal_words(int(digits))
        return words[:-1] + [ORDINAL[words[-1]]]
    if not token.isdigit() or (len(token) > 1 and token.startswith("0")):
        return None
    n = int(token)
    if n > 999_999_999:
        return None
    if len(token) == 4 and (1100 <= n <= 1999 or 2010 <= n <= 2099):        # a year, read in pairs
        hi, lo = divmod(n, 100)
        return cardinal_words(hi) + (["hundred"] if lo == 0 else
                                     (["oh", ONES[lo]] if lo < 10 else cardinal_words(lo)))
    return cardinal_words(n)


# ---- part matching ------------------------------------------------------------------------------------------------

def _part_row(word: str, vocab, stop_words) -> dict:
    """One word matched alone, as ``selection_details`` matches a token that starts no multi-word entry: the
    entry itself, else the inflection fallback; stop words dropped."""
    if word in stop_words:
        return dict(entry=None, kind="stop")
    if _matchable(word, vocab):
        return dict(entry=word, kind="exact")
    hit = next((c for c in inflection_candidates(word) if _matchable(c, vocab)), None)
    if hit is None:
        return dict(entry=None, kind="unmatched")
    return dict(entry=hit, kind="stop" if hit in stop_words else "fallback")


def _expand_row(row: dict, parts: list[str], via: str, vocab, stop_words, extra_vocab=None, *,
                every_part: bool = False, targets=None) -> list[dict]:
    """The rows replacing one unmatched token row by its parts. A part unmatched in ``vocab`` may be a gated entry
    (``extra_vocab``; its row's ``via`` is then "gated" and ``fix`` names the free fix). ``targets`` (None: any entry):
    the official entries a free fix may sign (those passing the gate's G1); a part reaching another entry counts as
    unmatched. ``every_part`` (numbers): unless every part is kept (no stop word, no unmatched part), the token stays
    one unmatched row, so a number is signed whole or not at all. The token stays on the first kept part; when no part
    is kept, one row holds it: unmatched if any part was unmatched (the token's content is lost, as before), else stop
    (every part a stop word)."""
    token = row["tokens"][0]
    matched = []
    for p in parts:
        m = dict(_part_row(p, vocab, stop_words), part=p, via=via)
        if m["kind"] in ("exact", "fallback") and targets is not None and m["entry"] not in targets:
            m = dict(entry=None, kind="unmatched", part=p, via=via)
        if m["kind"] == "unmatched" and extra_vocab:
            g = _part_row(p, extra_vocab, stop_words)
            if g["kind"] in ("exact", "fallback"):
                m = dict(g, part=p, via="gated", fix=via)
        matched.append(m)
    kept = [m for m in matched if m["kind"] in ("exact", "fallback")]
    if every_part and len(kept) < len(matched):
        kept = []
    if not kept:
        kind = "unmatched" if every_part or any(m["kind"] == "unmatched" for m in matched) else "stop"
        return [dict(tokens=[token], entry=None, kind=kind, via=via, parts=list(parts))]
    return [dict(tokens=[token] if k == 0 else [], entry=m["entry"], kind=m["kind"], via=m["via"], source=token,
                 part=m["part"], **({"fix": m["fix"]} if "fix" in m else {})) for k, m in enumerate(kept)]


_CURRENCY = "$€£¥"
_JOINERS = ".,:/"


def compound_digit_tokens(text) -> list[bool]:
    """For each token of ``compositional.normalise(text)``: whether it is a digit token that is part of a larger
    written number (a decimal, thousands separator, time, fraction or date: a digit, then one of . , : /, then a digit)
    or of an amount of money (a currency sign right before it). Such a token is left unmatched by the digit fix, since
    its words alone would misread the number ("1,000" is not "one", "$3.50" is not "three")."""
    from .compositional import _APOSTROPHES, _TOKEN
    t = (text or "").lower()
    for a in _APOSTROPHES:
        t = t.replace(a, "'")
    out = []
    for m in _TOKEN.finditer(t):
        a, b = m.span()
        word = m.group(0)
        if not any(c.isdigit() for c in word):
            out.append(False)
            continue
        before = t[a - 1] if a else ""
        joined_before = a >= 2 and before in _JOINERS and t[a - 2].isdigit()
        joined_after = b + 1 < len(t) and t[b] in _JOINERS and t[b + 1].isdigit()
        money = (bool(before) and before in _CURRENCY) or (a >= 2 and before == " " and t[a - 2] in _CURRENCY)
        out.append(bool(joined_before or joined_after or money))
    return out


# ---- spelling candidates -------------------------------------------------------------------------------------------

LETTERS = tuple(string.ascii_lowercase)
SPELL_MAX_LETTERS = 12              # a longer word would take over 2.5 s at the planned rate (spelled_fitted_plan)
RARE_MAX = 3                        # How2Sign train frequency at most this: a rare word
NAME_SHARE = .75                    # capitalised in at least this share of its mid-sentence uses: a name
FUNCTION_WORDS = frozenset("""
i me my mine myself you your yours yourself yourselves he him his himself she her hers herself it its itself we us our ours
ourselves they them their theirs themselves this that these those there here who whom whose which what when where why how
and or but if so because as than then though although while whether nor yet also too just only even still very really
quite pretty actually basically probably maybe perhaps
at in on into onto out up down off over under about above below across after before between through during without within
by for from with upon toward towards around along against among
will would shall should can could may might must ought
not no yes ok okay oh well um uh like
get got gets getting go going gonna wanna gotta let let's
""".split())


def spelling_lexicon(texts) -> dict:
    """{"counts": {word: occurrences}, "capitalised": {word: [capitalised, mid-sentence uses]}} over ``texts`` (the
    reference corpus: How2Sign *train* texts; never an evaluation set). Mid-sentence means not the first word of the
    text or of a sentence after . ! ?"""
    counts, caps = {}, {}
    for text in texts:
        for w in normalise(text):
            counts[w] = counts.get(w, 0) + 1
        for word, mid in _surface_words(text):
            if mid:
                c = caps.setdefault(_stem(word.lower()), [0, 0])
                c[0] += word[:1].isupper()
                c[1] += 1
    return dict(counts=counts, capitalised=caps)


_SURFACE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|[.!?]")


def _surface_words(text):
    """(word as written, mid-sentence) pairs of ``text``."""
    start = True
    for m in _SURFACE.finditer(text or ""):
        w = m.group(0)
        if w in ".!?":
            start = True
            continue
        yield w, not start
        start = False


def _stem(word: str) -> str:
    """``word`` without a possessive 's ("john's" -> john)."""
    return word[:-2] if word.endswith("'s") and word[:-2].isalpha() else word


# Words that look like names in captions but have ASL signs: never spelled (with the ``no_sign`` gloss lists). Not
# exhaustive; a Deaf reviewer extends it (reports/vocab_expansion.md section 4).
SIGNED_NAMES = frozenset("""
january february march april may june july august september october november december
monday tuesday wednesday thursday friday saturday sunday
hi hello ok okay yes no thanks christmas easter halloween thanksgiving internet
america american americans english england britain british french france spanish spain mexico mexican italian italy
german germany chinese china japanese japan canada canadian africa african europe european asia asian india indian
russia russian irish ireland
california texas florida york washington chicago boston hawaii alaska
god jesus bible
""".split())


def name_evidence(token: str, text: str, lexicon: dict) -> tuple[bool, float | None]:
    """(capitalised mid-sentence in ``text``, the lexicon's capitalised share of its mid-sentence uses or None)."""
    in_text = any(_stem(w.lower()) == token and mid and w[:1].isupper() for w, mid in _surface_words(text))
    up, n = (lexicon.get("capitalised") or {}).get(token, (0, 0))
    return in_text, (up / n if n else None)


def spelling_candidate(token: str, text: str, lexicon: dict, vocab) -> str | None:
    """"name", "rare" or None: whether an unmatched token is spelled (module docstring). A possessive 's is ignored
    ("John's" is John). A name is capitalised in at least ``NAME_SHARE`` of its mid-sentence uses in the lexicon, or,
    for a word the lexicon never saw mid-sentence, capitalised mid-sentence in this ``text`` (known at inference; a
    common word capitalised in a title, "Restorative Cinema", is not a name); a rare word occurs at most ``RARE_MAX`` times in the
    lexicon. Never a function word, a word in ``SIGNED_NAMES``, another contraction, a word with a digit, a single
    letter, a word over ``SPELL_MAX_LETTERS`` letters, or a word with a letter the vocabulary lacks."""
    token = _stem(token)
    if not token.isalpha() or not 2 <= len(token) <= SPELL_MAX_LETTERS or token in FUNCTION_WORDS \
            or token in SIGNED_NAMES:
        return None
    if any(c not in vocab for c in token):
        return None
    in_text, share = name_evidence(token, text, lexicon)
    if (share is not None and share >= NAME_SHARE) or (in_text and share is None):
        return "name"
    if (lexicon.get("counts") or {}).get(token, 0) <= RARE_MAX:
        return "rare"
    return None


# ---- the expanded selection --------------------------------------------------------------------------------------

def expanded_selection(text, vocab, *, contractions: bool = False, digits: bool = False, extra_vocab=None,
                       spelling: dict | None = None, fix_targets=None, stop_words=STOP_WORDS,
                       modality: bool = False) -> list[dict]:
    """``compositional.selection_details(text, vocab)`` with the options of the module docstring applied, in order:
    contractions and digits, then gated entries (``extra_vocab``: entry -> typical seconds), then the modality mapping
    (``modality``, ``map_modality``), then spelling (``spelling``: ``{"lexicon": spelling_lexicon(...)}`` and the
    options of ``_spell``). With every option off the result *is* the official selection. Official rows are never
    changed, except by the modality mapping inside a modal span; otherwise only unmatched rows are replaced. A gated
    entry is not in ``vocab``: the composition needs ``dict(vocab, **extra_vocab)`` for its typical seconds.
    ``fix_targets`` (a set; None allows every entry): the official entries a contraction or number part may sign,
    i.e. those passing the gate's G1 (reports/vocab_expansion.md section 3); any other part counts as unmatched. A
    number is signed only if every one of its words is (``_expand_row``'s ``every_part``), and a digit token inside a
    larger written number or an amount of money is left unmatched (``compound_digit_tokens``)."""
    rows = selection_details(text, vocab, stop_words)
    if not (contractions or digits or extra_vocab or spelling or modality):
        return rows
    compound = compound_digit_tokens(text) if digits else []
    out, position = [], 0
    for r in rows:
        at, position = position, position + len(r["tokens"])
        if r["kind"] == "unmatched" and len(r["tokens"]) == 1:
            t = r["tokens"][0]
            parts = expand_contraction(t) if contractions else None
            if parts:
                out.extend(_expand_row(r, parts, "contraction", vocab, stop_words, extra_vocab, targets=fix_targets))
                continue
            parts = number_words(t) if digits and not compound[at] else None
            if parts:
                out.extend(_expand_row(r, parts, "number", vocab, stop_words, extra_vocab, every_part=True,
                                       targets=fix_targets))
                continue
        out.append(r)
    if extra_vocab:
        out = _fill_gated(out, extra_vocab, stop_words)
    if modality:
        out = map_modality(out, text, vocab, extra_vocab=extra_vocab, targets=fix_targets, stop_words=stop_words)
    if spelling:
        out = _spell(out, text, vocab, spelling)
    return out


# ---- modality mapping ---------------------------------------------------------------------------------------------

#: rule -> (labels in order of preference, note). The first allowed label signs the span; none allowed, no change.
#: Every rule is a research hypothesis for a fluent signer to confirm (reports/modality_inventory.json).
MODALITY_RULES = {
    "future": (("will", "future"), "will/shall/'ll/won't, gonna, going to + verb as WILL or FUTURE (one sign in "
                                   "common references); ASL may carry the time by a time sign instead"),
    "ability": (("can",), "can't/cannot as CAN with NOT"),
    "ability_past": (("can",), "'could' with a personal subject (\"I could swim\", \"Could you help me?\") as CAN: its "
                               "past, conditional or polite sense is lost"),
    "epistemic_could": (("maybe", "perhaps"), "epistemic 'could' (\"It could rain\", \"You could have died\") as MAYBE"),
    "inability": (("cannot",), "can't/cannot as CANNOT (one sign)"),
    "inability_past": (("cannot",), "'couldn't' as CANNOT: its past or conditional sense is lost"),
    "must": (("must", "have to"), "must/mustn't as MUST (with NOT)"),
    "obligation": (("have to", "must"), "have/has to, have got to, gotta as MUST (HAVE-TO and MUST: one sign in "
                                        "common references)"),
    "obligation_past": (("have to", "must"), "'had to' as MUST: the past is lost"),
    "necessity": (("need to", "need", "must"), "'need to' as NEED, else MUST: a strengthening (need is weaker than "
                                               "must), kept deliberately because r10 has no NEED"),
    "no_obligation": (("need",), "no obligation (don't have to, don't need to, needn't) only as NEED beside its "
                                 "negation; never MUST, since NOT MUST reads as a prohibition"),
    "advice": (("should",), "should/shouldn't/ought to as SHOULD"),
    "possibility": (("maybe", "perhaps"), "may/might as MAYBE (one sign for maybe, may, might, perhaps in common "
                                          "references)"),
    "permission": (("can",), "'May I/we ...' (asking permission) as CAN"),
    "able": (("can",), "'be able to' as CAN (ABLE and CAN: one sign in common references)"),
}
#: never mapped, with the reason (``modality_rule`` returns None)
MODALITY_UNMAPPED = {
    "conditional": "would/'d has no sign of its own; ASL marks a condition with IF/SUPPOSE and the clause",
    "may_not": "'may not' is ambiguous (not permitted, or possibly not): no rule chooses",
    "had_better": "'had better' keeps the official selection (BETTER); SHOULD or MUST are for a signer to choose",
    "negated_obligation": "an obligation (must, have/has/had to, got to, need to) after a negation word of its clause "
                          "(\"Nobody has to\", \"won't have to\", \"without having to\", \"not every ... has to\") "
                          "or a noun 'need' (\"no need to\", \"the need to\"): MUST could read NO MUST or NOT MUST",
    "unsigned_no_obligation": "a no-obligation span whose negation no kept row signs (\"You didn't have to go\" "
                              "without contractions): NEED alone would read as an obligation",
    "month_may": "'May' capitalised mid-sentence, before a number or after in/on/since/until/by/last/next/early/late/"
                 "mid: the month",
    "unsure_could": "'could' with another subject (\"The sauce could burn\"): ability or possibility, no rule chooses",
    "past_intention": "'was/were going to' is a past intention, not the future",
    "suggestion_shall": "'Shall I/we ...' is a suggestion or an offer, not the future",
}
#: obligation rules that a preceding negation word blocks (``MODALITY_UNMAPPED["negated_obligation"]``)
_OBLIGATION_RULES = frozenset({"must", "obligation", "obligation_past", "necessity"})
_NEED_NOUN_AFTER = frozenset({"no", "a", "an", "the", "any", "every", "this", "that", "my", "your", "our", "their",
                              "his", "her", "its"})
_MONTH_BEFORE = frozenset({"in", "on", "since", "until", "by", "last", "next", "early", "late", "mid", "of", "from",
                           "through", "till", "during", "before", "after"})
_PERSONAL_SUBJECTS = frozenset({"i", "you", "we", "he", "she", "they"})
_EPISTEMIC_SUBJECTS = frozenset({"it", "this", "that", "there", "which"})
_PARTICIPLES = frozenset("""been done gone made had got gotten seen known taken given broken written said told found left
lost put cut hit hurt run come become brought bought thought caught taught kept held felt meant sent spent built won
fallen eaten driven ridden risen grown thrown shown drawn worn torn sworn chosen frozen stolen forgotten begun""".split())
#: a negated ability modal may be signed by one negative sign (CANNOT) instead of CAN NOT
_NEGATED_RULE = {"ability": "inability", "ability_past": "inability_past"}     # an epistemic "couldn't": MAYBE NOT
#: (modal word of the token, label): the label is the modal's own word, so no mapping ("can't" -> CANNOT)
_IDENTITY = frozenset({("can", "cannot")})
_MODAL_WORDS = frozenset({"can", "could", "will", "would", "shall", "should", "must", "may", "might", "need", "gotta",
                          "gonna"})
#: verbs after which "going to" is the future ("I'm going to show you"), not motion ("going to the store")
GOING_TO_VERBS = frozenset("""
be have do get go make take give put use add cut mix stir pour fold bake cook boil fry heat place set fill measure
show tell talk explain demonstrate teach discuss mention cover review describe introduce share start begin continue
finish repeat try need want see look find learn help keep let leave stay move turn open close hold pull push bring call
ask answer apply remove change check draw paint write read sign spell watch wait create build install attach connect
tie wrap roll shape form prepare grab lift drop slide press flip clean wash rinse dry practice play focus walk run sit
stand eat drink buy pay sell send pick choose decide happen become feel need sew knit glue tape trim
""".split())
_BE_FORMS = frozenset({"be", "been", "being", "am", "is", "are", "was", "were", "i'm", "you're", "we're", "they're",
                       "he's", "she's", "it's", "that's", "isn't", "aren't", "wasn't", "weren't"})
_SUBJECTS_AFTER_MAY = frozenset({"i", "we"})


def _modal_parts(token: str) -> list[str]:
    """The words of a modal token: "cannot" -> can not, a contraction's parts, else the token alone."""
    if token == "cannot":
        return ["can", "not"]
    return expand_contraction(token) or [token]


def _clause_start(toks, k: int) -> bool:
    """Token ``k`` opens its clause (only discourse openers before it)."""
    from ..grammar.nmm_layer import OPENERS
    return all(t["text"] in OPENERS for t in toks[:k] if t["clause"] == toks[k]["clause"])


def negation_tokens(toks, items=(), not_items=()) -> set[int]:
    """Indices of the tokens that negate or may negate: the trace's negation triggers (negative-polarity words
    included), its not-items (an asking or idiomatic n't), and any other negation or negative-polarity word."""
    from ..planning import meaning_trace as mt
    out = {it["trigger"] for it in items if it["type"] == "negation"} | {n["token"] for n in not_items}
    return out | {t["i"] for t in toks if mt.is_negation_word(t["text"]) or t["text"] in mt.NEGATIVE_POLARITY}


def modality_why_not(item: dict, toks, negations=frozenset()) -> str | None:
    """The ``MODALITY_UNMAPPED`` key that keeps a modality item from any mapping, or None. ``negations``:
    ``negation_tokens``."""
    concept, lex, reading = item["concept"], item["modal"], item.get("reading")
    k = item["lo"]
    word = lambda j: toks[j]["text"] if 0 <= j < len(toks) and toks[j]["clause"] == toks[k]["clause"] else None  # noqa: E731
    if concept == "conditional":
        return "conditional"
    if concept == "advice" and lex.endswith("better"):
        return "had_better"
    if concept == "possibility" and str(reading).startswith("ambiguous"):
        return "may_not"
    if reading != "no_obligation" and concept == "obligation":
        if any(j < k and toks[j]["clause"] == toks[k]["clause"] for j in negations):
            return "negated_obligation"
        if lex.split(" ")[0] in ("need", "needs", "needed") and word(k - 1) in _NEED_NOUN_AFTER:
            return "negated_obligation"
    if lex == "may":
        surface = toks[k]["surface"] or ""
        mid = any(t["sentence"] == toks[k]["sentence"] for t in toks[:k])
        nxt = word(k + 1)
        if (mid and surface[:1].isupper()) or (nxt is not None and nxt[:1].isdigit()) or word(k - 1) in _MONTH_BEFORE:
            return "month_may"
    if _modal_parts(lex)[0] == "could" and (_could_reading(toks, k) is None or (
            "not" in _modal_parts(lex) and _could_reading(toks, k) == "epistemic")):
        return "unsure_could"                                       # "It couldn't be easier" is no MAYBE NOT
    if lex in ("shall", "shan't") and _clause_start(toks, k) and word(k + 1) in _SUBJECTS_AFTER_MAY:
        return "suggestion_shall"
    return None


def _could_reading(toks, k: int) -> str | None:
    """"epistemic" (after it/this/that/there/which, or "could have" + a past participle), "ability" (a personal
    subject before it, or a clause-opening "Could you/I/we ...", a request), else None (unsure)."""
    same = lambda j: 0 <= j < len(toks) and toks[j]["clause"] == toks[k]["clause"]      # noqa: E731
    prev = toks[k - 1]["text"] if same(k - 1) else None
    nxt = toks[k + 1]["text"] if same(k + 1) else None
    after = toks[k + 2]["text"] if same(k + 2) else None
    if nxt == "have" and after is not None and (after in _PARTICIPLES or (after.endswith("ed") and len(after) > 3)):
        return "epistemic"
    if prev in _EPISTEMIC_SUBJECTS:
        return "epistemic"
    if prev in _PERSONAL_SUBJECTS or (_clause_start(toks, k) and nxt in _PERSONAL_SUBJECTS):
        return "ability"
    return None


def modality_rule(item: dict, toks, negations=frozenset()) -> str | None:
    """The ``MODALITY_RULES`` key of a modality item (``meaning_trace.extract_items``), or None when it is never
    mapped (``MODALITY_UNMAPPED``, ``modality_why_not``)."""
    if modality_why_not(item, toks, negations) is not None:
        return None
    concept, lex, reading = item["concept"], item["modal"], item.get("reading")
    if reading == "no_obligation":
        return "no_obligation"
    if concept == "future":
        return "future"
    if concept == "ability":
        if _modal_parts(lex)[0] != "could":
            return "ability"
        return "epistemic_could" if _could_reading(toks, item["lo"]) == "epistemic" else "ability_past"
    if concept == "obligation":
        if lex.startswith("had "):
            return "obligation_past"
        if lex.split(" ")[0] in ("need", "needs", "needed"):
            return "necessity"
        return "must" if lex in ("must", "mustn't") else "obligation"
    if concept == "advice":
        return "advice"
    if concept == "possibility":
        if lex == "may" and _clause_start(toks, item["lo"]) and item["lo"] + 1 < len(toks) and \
                toks[item["lo"] + 1]["text"] in _SUBJECTS_AFTER_MAY:
            return "permission"
        return "possibility"
    return None


def lexical_modal_spans(toks) -> list[dict]:
    """The modal spans the meaning trace does not count (module docstring): "gonna"; "going to" + a verb of
    ``GOING_TO_VERBS`` in the same clause, not after was/were (a past intention); "able to" after a form of be (or
    be + not)."""
    out = []
    words = [t["text"] for t in toks]
    for k, w in enumerate(words):
        same = lambda j: 0 <= j < len(words) and toks[j]["clause"] == toks[k]["clause"]      # noqa: E731
        if w == "gonna":
            out.append(dict(lo=k, hi=k, concept="future", modal="gonna", rule="future"))
        elif w == "going" and same(k + 2) and words[k + 1] == "to" and words[k + 2] in GOING_TO_VERBS and not (
                same(k - 1) and words[k - 1] in ("was", "were", "wasn't", "weren't")):          # past intention
            out.append(dict(lo=k, hi=k + 1, concept="future", modal="going to", rule="future"))
        elif w == "able" and same(k + 1) and words[k + 1] == "to" and same(k - 1) and (
                words[k - 1] in _BE_FORMS or (words[k - 1] == "not" and same(k - 2) and words[k - 2] in _BE_FORMS)):
            out.append(dict(lo=k, hi=k + 1, concept="ability", modal="able to", rule="able"))
    return out


def _row_spans(rows) -> list[tuple[int, int]]:
    """Each row's source token span (a later part, ``tokens == []``, takes its source token's span)."""
    spans, p, last = [], 0, None
    for r in rows:
        n = len(r.get("tokens") or ())
        if n:
            last = (p, p + n - 1)
            p += n
        if last is None:
            raise ValueError("a row without a source token")
        spans.append(last)
    return spans


def map_modality(rows, text, vocab, *, extra_vocab=None, targets=None, stop_words=STOP_WORDS) -> list[dict]:
    """The modality mapping (module docstring) over a selection's ``rows`` of ``text``. ``targets`` (None: every
    entry) restricts the labels taken from ``vocab``, as ``fix_targets`` restricts the free fixes; ``extra_vocab``
    entries (the gate-admitted ones) are always allowed. The modal token's other contraction parts ("you" of
    "you'll") are kept only as the contraction fix left them: this option never adds them."""
    from ..planning import meaning_trace as mt
    try:
        items, not_items, toks = mt.extract_items(text)
    except ValueError:
        return list(rows)                                           # the trace's tokenisers disagree: no mapping
    if [t["text"] for t in toks] != [w for r in rows for w in (r.get("tokens") or ())]:
        return list(rows)

    def allowed(label: str) -> str | None:
        if label in stop_words or len(label) < 2:
            return None
        if _matchable(label, vocab) and (targets is None or label in targets):
            return "vocabulary"
        if extra_vocab and _matchable(label, extra_vocab):
            return "gated"
        return None

    spans = _row_spans(rows)
    # an n't that negates nothing (an asking auxiliary, a suggestion, an idiom): its token is never mapped, so the
    # mapping adds no NOT the English does not have ("Can't you see?")
    not_negations = {n["token"] for n in not_items}
    negations = negation_tokens(toks, items, not_items)
    by_id = {it["id"]: it for it in items}
    kept_spans = [spans[k] for k, r in enumerate(rows) if r["kind"] in KEPT_EXPANDED and mt.is_negation_entry(r["entry"])]
    found = []
    for it in items:
        if it["type"] == "modality":
            rule = modality_rule(it, toks, negations)
            if rule == "no_obligation":                             # its negation must be signed, or NEED reads "need"
                neg = by_id.get(it.get("negated"))
                inside = neg is not None and it["lo"] <= neg["trigger"] <= it["hi"]     # needn't: NOT added below
                if neg is None or not (inside or any(a <= neg["trigger"] <= b for a, b in kept_spans)):
                    rule = None
            if rule is not None and not not_negations & set(range(it["lo"], it["hi"] + 1)):
                found.append(dict(lo=it["lo"], hi=it["hi"], concept=it["concept"], modal=it["modal"], rule=rule))
    found += lexical_modal_spans(toks)
    replace, used = {}, set()
    for s in sorted(found, key=lambda x: (x["lo"], x["hi"])):
        lo, hi = s["lo"], s["hi"]
        if used & set(range(lo, hi + 1)):
            continue
        inside = [k for k, (a, b) in enumerate(spans) if a >= lo and b <= hi]
        if not inside or any(a <= hi and b >= lo and k not in inside for k, (a, b) in enumerate(spans)):
            continue                                                # a row straddles the span's edge
        kept = [rows[k] for k in inside if rows[k]["kind"] in KEPT_EXPANDED]
        if any(s["concept"] in mt.modal_sign_concepts(r["entry"]) for r in kept):
            continue                                                # already signed
        new = _modal_rows(s, [rows[k] for k in inside], toks, allowed)
        if new is None:
            continue
        replace[inside[0]] = (inside, new)
        used |= set(range(lo, hi + 1))
    out, skip = [], set()
    for k, r in enumerate(rows):
        if k in replace:
            inside, new = replace[k]
            out.extend(new)
            skip |= set(inside)
        elif k not in skip:
            out.append(r)
    return out


def _modal_rows(span: dict, old: list[dict], toks, allowed) -> list[dict] | None:
    """The rows replacing ``old`` (the rows of one modal span), or None when the span cannot be mapped: no label of
    its rule is allowed, or its token's own n't could not be signed."""
    lo, hi, rule = span["lo"], span["hi"], span["rule"]
    tokens = [t["text"] for t in toks[lo:hi + 1]]
    source = " ".join(tokens)

    def pick(r: str):
        labels, note = MODALITY_RULES[r]
        label = next((x for x in labels if allowed(x)), None)
        return None if label is None else (label, r, note, allowed(label))

    def row(label, r, note, origin, part, word):
        return dict(tokens=[], entry=label, kind="exact", via="modality", rule=r,
                    mapped=(word, label) not in _IDENTITY and word != label, modal=span["modal"],
                    concept=span["concept"], source=source, note=note, **({"part": part} if part is not None else {}),
                    **({"gated": True} if origin == "gated" else {}))

    if hi > lo:                                                     # have to, need to, ought to, going to, able to
        got = pick(rule)
        if got is None:
            return None
        label, r, note, origin = got
        return [dict(row(label, r, note, origin, None, span["modal"]), tokens=tokens)]
    token = tokens[0]
    parts = _modal_parts(token)
    modal = next((k for k, p in enumerate(parts) if p in _MODAL_WORDS), None)
    if modal is None:
        return None
    negated = "not" in parts
    by_part = {r.get("part"): r for r in old if r["kind"] in KEPT_EXPANDED and r.get("part")}
    new, merged = [], False
    for k, p in enumerate(parts):
        if k == modal:
            got = None
            if negated and rule in _NEGATED_RULE and "not" not in by_part:
                got = pick(_NEGATED_RULE[rule])
                merged = got is not None
            got = got or pick(rule)
            if got is None:
                return None
            label, r, note, origin = got
            new.append(row(label, r, note, origin, p if len(parts) > 1 else None, p))
        elif p == "not":
            if merged:
                continue
            if "not" in by_part:
                new.append(by_part["not"])
            elif allowed("not"):
                new.append(dict(tokens=[], entry="not", kind="exact", via="modality", rule="negation", mapped=False,
                                modal=span["modal"], concept=span["concept"], source=source, part="not",
                                note="the modal token's own negation"))
            else:
                return None                                         # its n't would be lost
        elif p in by_part:
            new.append(by_part[p])                                  # the contraction fix's part ("you" of "you'll")
    return [dict(r, tokens=[token] if k == 0 else []) for k, r in enumerate(new)]


SPELLING = dict(rare=False, max_letters=12, letters=None)


def _spell(rows, text, vocab, spelling: dict) -> list[dict]:
    """The spelling pass (``expanded_selection``'s ``spelling``: ``lexicon``, and optionally ``rare`` (also spell rare
    words; default names only), ``no_sign`` (words with a known sign in a held gloss list: never spelled, as a name
    or as a rare word, nor an inflection of one), ``max_letters`` (the sentence's letter budget) and ``letters`` (the
    letters that passed ``letter_check``; None: every vocabulary letter; a word with any other letter is not
    spelled)). A possessive is spelled as its noun ("John's" -> JOHN), whether or not the contraction fix is on.

    The budget goes to the strongest evidence first, not to sentence order: names capitalised both in the sentence
    and in most of their train uses, then names capitalised in most train uses, then words unseen mid-sentence in
    train capitalised in the sentence, then (with ``rare``) rare words; within a tier the rarer word in train first, then sentence order. A
    word that would exceed the remaining budget is skipped and the next tried."""
    opts = dict(SPELLING, **{k: v for k, v in spelling.items() if k != "lexicon"})
    lexicon = spelling.get("lexicon") or {}
    no_sign = frozenset(opts.get("no_sign") or ())
    counts = lexicon.get("counts") or {}
    cands = []
    for k, r in enumerate(rows):
        if r["kind"] != "unmatched" or len(r["tokens"]) != 1:
            continue
        if "via" in r and not (r.get("via") == "contraction" and len(r.get("parts") or ()) == 1):
            continue                                       # a possessive's lone noun may be spelled; nothing else
        t = _stem(r["tokens"][0])
        why = spelling_candidate(t, text, lexicon, vocab)
        if why and opts["letters"] is not None and not set(t) <= set(opts["letters"]):
            why = None
        if why and (t in no_sign or any(c in no_sign for c in inflection_candidates(t))):
            why = None
        if why == "rare" and not opts["rare"]:
            why = None
        if not why:
            continue
        if why == "name":
            in_text, share = name_evidence(t, text, lexicon)
            strong = share is not None and share >= NAME_SHARE
            tier = 0 if in_text and strong else 1 if strong else 2
        else:
            tier = 3
        cands.append((tier, counts.get(t, 0), k, why, t))
    out, budget = list(rows), int(opts["max_letters"])
    for tier, _, k, why, t in sorted(cands):
        if len(t) <= budget:
            budget -= len(t)
            out[k] = dict(tokens=list(rows[k]["tokens"]), entry=t, kind="spelled", via="spelling", reason=why,
                          evidence=tier, letters=list(t))
    return out


def _fill_gated(rows, extra_vocab, stop_words) -> list[dict]:
    """Runs of unmatched token rows (not contraction or number parts) matched against ``extra_vocab`` alone,
    greedy, longest first, single letters never; a token no gated entry starts tries the inflection fallback against
    ``extra_vocab``; stop-word entries are never added."""
    out, k = [], 0
    longest = max((len(w.split(" ")) for w in extra_vocab), default=0)
    while k < len(rows):
        r = rows[k]
        if not (r["kind"] == "unmatched" and len(r["tokens"]) == 1 and "via" not in r):
            out.append(r)
            k += 1
            continue
        run = []
        while k < len(rows) and rows[k]["kind"] == "unmatched" and len(rows[k]["tokens"]) == 1 and "via" not in rows[k]:
            run.append(rows[k])
            k += 1
        tokens = [x["tokens"][0] for x in run]
        p = 0
        while p < len(tokens):
            for n in range(min(longest, len(tokens) - p), 0, -1):
                entry = " ".join(tokens[p:p + n])
                if _matchable(entry, extra_vocab) and entry not in stop_words:
                    out.append(dict(tokens=tokens[p:p + n], entry=entry, kind="exact", via="gated"))
                    p += n
                    break
            else:
                hit = next((c for c in inflection_candidates(tokens[p]) if _matchable(c, extra_vocab)), None)
                if hit is not None and hit not in stop_words:
                    out.append(dict(tokens=[tokens[p]], entry=hit, kind="fallback", via="gated"))
                else:
                    out.append(run[p])
                p += 1
    return out


KEPT_EXPANDED = ("exact", "fallback")


def words_and_groups(rows) -> tuple[list[str], list[int | None]]:
    """(the entries the composition generates, in order; for each, None or the index of the spelled word it belongs
    to). A spelled word contributes its letters, one entry each."""
    words, groups, g = [], [], 0
    for r in rows:
        if r["kind"] in KEPT_EXPANDED:
            words.append(r["entry"])
            groups.append(None)
        elif r["kind"] == "spelled":
            words.extend(r["letters"])
            groups.extend([g] * len(r["letters"]))
            g += 1
    return words, groups


def expansion_statistics(details) -> dict:
    """Token shares over sentences (``details``: one row list per sentence) by fate, with kept tokens split by how
    they were reached (official, contraction, number, gated, spelled), and content coverage: the kept share of the
    tokens that are not stop words."""
    fates = {}
    for rows in details:
        for r in rows:
            n = len(r["tokens"])
            if not n:
                continue
            key = r["kind"] if r["kind"] in ("stop", "unmatched") else (r.get("via") or "official")
            fates[key] = fates.get(key, 0) + n
    tokens = sum(fates.values())
    content = tokens - fates.get("stop", 0)
    kept = content - fates.get("unmatched", 0)
    return dict(tokens=tokens, shares={k: round(v / tokens, 4) for k, v in sorted(fates.items())} if tokens else {},
                content_tokens=content, content_coverage=round(kept / content, 4) if content else None,
                sentences_touched={via: int(sum(any(r.get("via") == via and r["kind"] not in ("stop", "unmatched")
                                                    for r in rows) for rows in details))
                                   for via in ("contraction", "number", "gated", "spelling")})


# ---- frame plan with spelled words --------------------------------------------------------------------------------

# Letter timing, re-derived from Wheatland, Abdullah, Neff, Joerg and Zordan, "Analysis in Support of Realistic Timing
# in Animated Fingerspelling" (IEEE VR poster, motion capture of one proficient signer), Table 1: average time per
# letter by word length, careful 0.80 / 0.71 / 0.63 s and normal 0.54 / 0.48 / 0.41 s for 3 / 4 / 5+ letters (the
# letter holds inside those are 0.13-0.16 s careful and 0.08-0.10 s normal). The plan uses the "normal" column: a
# letter's whole slot (hold, formation and transition) is the table's time per letter, split into the letter's core
# and one bridging frame to the next letter: 1.85 letters/s (3 letters) to 2.44 letters/s (5+) before the sentence fit
# scales every weight. Shorter words take the 3-letter value. Wheatland et al. also find the first and last letters
# held longer (the last longest) but give no numbers in the text, so every letter of a word gets the same slot here.
# For comparison: Quinto-Pozos (2010, TISLR poster, as cited by Wheatland et al.) measured fluent rapid spelling at
# 7.08-7.65 letters/s; Huenerfauth (2009, ACM TACCESS 2(2)) animated at 4.1 letters/s and raters still found it hard.
LETTER_TIMING = dict(style="normal", seconds=dict(careful={3: .80, 4: .71, 5: .63}, normal={3: .54, 4: .48, 5: .41}),
                     between=1 / 24)


def letter_seconds(n: int, timing: dict | None = None) -> float:
    """Seconds per letter of an ``n``-letter word (Table 1 of Wheatland et al., the timing's style column)."""
    t = dict(LETTER_TIMING, **(timing or {}))
    if n < 1:
        raise ValueError("a spelled word has at least one letter")
    return float(t["seconds"][t["style"]][min(max(n, 3), 5)])


def letter_weights(n: int, timing: dict | None = None) -> list[float]:
    """Plan weights of a spelled word's ``n`` letter cores: each letter's slot (``letter_seconds``) less the bridge to
    the next letter (``between``); the last letter has no bridge after it inside the word, so it keeps the full slot."""
    t = dict(LETTER_TIMING, **(timing or {}))
    slot = letter_seconds(n, t)
    return [slot - t["between"]] * (n - 1) + [slot]


def spelled_fitted_plan(weights, groups, gap_ratio_: float, reference_seconds: float, *, fps: float = FPS,
                        timing: dict | None = None) -> dict:
    """``compositional_grammar.fitted_plan`` for a sentence with spelled words: ``groups`` (from
    ``words_and_groups``) marks each sign's spelled word. A letter's weight is its ``letter_weights`` value (the given
    weight is ignored), the join between two letters of one word weighs ``timing["between"]``, every other join
    ``gap_ratio x (A_k + A_{k+1}) / 2`` on the two signs' own weights, as ``fitted_plan``. The sentence is then filled
    exactly as ``fitted_plan`` fills it. With no spelled word this is ``fitted_plan`` itself."""
    from .compositional_grammar import allocate, fitted_plan
    weights, groups = list(weights), list(groups)
    if len(weights) != len(groups):
        raise ValueError("one group per sign")
    if all(g is None for g in groups):
        return fitted_plan(weights, gap_ratio_, reference_seconds, fps)
    t = dict(LETTER_TIMING, **(timing or {}))
    w = list(weights)
    k = 0
    while k < len(groups):
        if groups[k] is None:
            k += 1
            continue
        j = k
        while j < len(groups) and groups[j] == groups[k]:
            j += 1
        w[k:j] = letter_weights(j - k, t)
        k = j
    n = len(w)
    gaps_w = [t["between"] if groups[i] is not None and groups[i] == groups[i + 1] else gap_ratio_ * (w[i] + w[i + 1]) / 2
              for i in range(n - 1)]
    R = max(1, int(round(reference_seconds * fps)))
    if n > R:
        cores, gaps, fit = [1] * R + [0] * (n - R), [0] * (n - 1), "truncated"
    else:
        out = allocate(w + gaps_w, R, [1] * n + [0] * (n - 1))
        cores, gaps, fit = out[:n], out[n:], "fitted"
    body = sum(w) + sum(gaps_w)
    letters = sum(g is not None for g in groups)
    letter_frames = sum(c for c, g in zip(cores, groups) if g is not None) + sum(
        gp for gp, a, b in zip(gaps, groups[:-1], groups[1:]) if a is not None and a == b)
    return dict(cores=cores, gaps=gaps, lead=0, trail=0, fit=fit, body_planned=round(body * fps, 2),
                scale=round(R / (body * fps), 4) if body else None, frames=sum(cores) + sum(gaps),
                overlong=fit == "truncated", truncated_signs=int(sum(c == 0 for c in cores)),
                spelled=dict(letters=letters, words=len({g for g in groups if g is not None}),
                             letters_per_second=round(letters * fps / letter_frames, 3) if letter_frames else None))


# ---- the quality gate ----------------------------------------------------------------------------------------------

# Declared thresholds (reports/vocab_expansion.md section 2). R5 is the share of an entry's samples whose label the
# recogniser ranks in its top 5. The v3d floor is fixed from stored data: over the eight A5 draws (128 samples per
# entry), D20's 438 labelled r10 entries have R5 quantiles 10% 0.505, 25% 0.838, 50% 0.961; A5's added or, so, you, your
# read 0.000, 0.000, 0.023, 0.008. The v2 and agreement floors are quantiles of the incumbent r10 entries measured in the
# same job (``gate_anchors``), because no stored v2 word read exists.
GATE = dict(samples=16, top=5, v3d_r5=.5, chosen_rank=5, v2_quantile=.10, agreement_quantile=.90)


def r5(ranks, top: int = GATE["top"]) -> float | None:
    """Share of ``ranks`` (1 = best) at most ``top``; None without ranks."""
    ranks = [int(r) for r in (ranks or [])]
    return float(np.mean(np.asarray(ranks) <= top)) if ranks else None


def gate_anchors(incumbents, rule: dict | None = None) -> dict:
    """The job-measured floors from the incumbent (official r10) entries' records: v2's R5 at its ``v2_quantile`` and
    the draw agreement at its ``agreement_quantile`` (a lower agreement value is better), over labelled entries with
    those measurements."""
    rule = dict(GATE, **(rule or {}))
    v2 = [r5(r.get("v2_ranks"), rule["top"]) for r in incumbents if r.get("label") and r.get("v2_ranks")]
    ag = [float(r["agreement"]) for r in incumbents if r.get("agreement") is not None]
    if not v2 or not ag:
        raise ValueError("the anchors need incumbent v2 ranks and agreement values")
    return dict(v2_r5=float(np.quantile(v2, rule["v2_quantile"])), agreement=float(np.quantile(ag, rule["agreement_quantile"])),
                incumbents=len(v2))


def gate_entry(record: dict, anchors: dict, rule: dict | None = None) -> dict:
    """``{"admitted", "checks", "failed"}`` for one candidate entry's record: ``label`` (the recogniser label or
    None), ``ranks`` (v3d's rank of the label on each of the samples), ``chosen`` (the best-of-N sample's index),
    ``v2_ranks`` (v2's ranks on the same samples), ``agreement`` (``draw_agreement`` of the samples). All must hold:
    G0 a label and exactly ``samples`` samples; G1 v3d R5 >= ``v3d_r5``; G2 the chosen sample's v3d rank <=
    ``chosen_rank``; G3 v2 R5 >= the incumbents' anchor; G4 agreement <= the incumbents' anchor. A missing measurement
    fails its check: the gate never admits on missing evidence."""
    rule = dict(GATE, **(rule or {}))
    ranks = list(record.get("ranks") or [])
    checks = dict(G0_label_and_samples=bool(record.get("label")) and len(ranks) == rule["samples"])
    v3 = r5(ranks, rule["top"])
    checks["G1_v3d_reliability"] = v3 is not None and v3 >= rule["v3d_r5"]
    k = record.get("chosen")
    checks["G2_chosen_recognised"] = k is not None and 0 <= int(k) < len(ranks) and int(ranks[int(k)]) <= rule["chosen_rank"]
    v2 = r5(record.get("v2_ranks"), rule["top"])
    checks["G3_v2_reliability"] = v2 is not None and len(record.get("v2_ranks")) == len(ranks) and v2 >= anchors["v2_r5"]
    ag = record.get("agreement")
    checks["G4_draw_agreement"] = ag is not None and np.isfinite(ag) and float(ag) <= anchors["agreement"]
    failed = [name for name, ok in checks.items() if not ok]
    return dict(admitted=not failed, checks=checks, failed=failed, v3d_r5=v3, v2_r5=v2)


def gate_vocabulary(candidates: dict, records: dict, anchors: dict, rule: dict | None = None) -> tuple[dict, dict]:
    """(admitted {entry: typical seconds}, verdicts {entry: gate_entry(...)}) over ``candidates`` (entry -> typical
    seconds); an entry without a record is refused."""
    admitted, verdicts = {}, {}
    for e, seconds in sorted(candidates.items()):
        v = gate_entry(records[e], anchors, rule) if e in records else dict(admitted=False, failed=["no_record"])
        verdicts[e] = v
        if v["admitted"]:
            admitted[e] = seconds
    return admitted, verdicts


def resample_track(x: np.ndarray, frames: int = 32) -> np.ndarray:
    """(T, D) -> (frames, D) by linear interpolation over normalised time (a one-frame track is repeated)."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not len(x):
        raise ValueError("a track is a non-empty (T, D) array")
    if len(x) == 1:
        return np.repeat(x, frames, 0)
    src, dst = np.linspace(0., 1., len(x)), np.linspace(0., 1., frames)
    return np.stack([np.interp(dst, src, x[:, d]) for d in range(x.shape[1])], 1)


def draw_agreement(tracks, frames: int = 32) -> float:
    """Instrument-free spread of one entry's samples: each (T_i, D) feature track (e.g. dominant wrist position and
    hand-local finger values over the sign core) resampled to ``frames``, each feature standardised over all samples,
    then the mean over sample pairs of the root mean square difference. 0 is identical samples; lower is more
    agreement."""
    if len(tracks) < 2:
        raise ValueError("agreement needs at least two samples")
    z = np.stack([resample_track(t, frames) for t in tracks])            # (S, F, D)
    flat = z.reshape(-1, z.shape[-1])
    sd = flat.std(0)
    z = (z - flat.mean(0)) / np.where(sd > 1e-9, sd, 1.)
    S = len(z)
    d = [np.sqrt(np.mean((z[i] - z[j]) ** 2)) for i in range(S) for j in range(i + 1, S)]
    return float(np.mean(d))


# ---- the letter check ---------------------------------------------------------------------------------------------

LETTER_CHECK = dict(real_accuracy=.5, sample_share=.5, letters_needed=20, copy_quantile=.10, copy_share=.5)
# Letters a hand-local handshape feature cannot tell apart: they differ in movement (J and Z trace I and X shapes in
# the air) or in palm orientation (H/P, G/Q, and U/V as the review found on real clips), not in finger pose. A pass by
# the handshape classifier says nothing about which of the pair was signed.
HANDSHAPE_AMBIGUOUS = (("i", "j"), ("u", "v"), ("h", "p"), ("g", "q"), ("x", "z"))


def letter_centroids(features: dict) -> dict:
    """{letter: mean handshape vector} from ``features`` ({letter: [vectors of real ASLLVD *train* clips]})."""
    return {k: np.mean(np.stack([np.asarray(v, float) for v in vs]), 0) for k, vs in sorted(features.items()) if vs}


def classify_handshapes(vectors, centroids: dict) -> list[str]:
    """The nearest centroid's letter (Euclidean) of each vector."""
    keys = sorted(centroids)
    C = np.stack([centroids[k] for k in keys])
    return [keys[int(np.argmin(((C - np.asarray(v, float)) ** 2).sum(1)))] for v in vectors]


def copy_threshold(train: dict, quantile: float = LETTER_CHECK["copy_quantile"]) -> float:
    """The ``quantile`` of the distances between two different real train clips of the same letter: a generated
    sample closer than this to a train clip is nearer to it than real recordings of one letter usually are to each
    other, so it is treated as a copy of that clip."""
    d = [float(np.linalg.norm(np.asarray(a, float) - np.asarray(b, float)))
         for vs in train.values() for i, a in enumerate(vs) for b in vs[i + 1:]]
    if not d:
        raise ValueError("the copy threshold needs a letter with two train clips")
    return float(np.quantile(d, quantile))


def copy_share(vectors, train: dict, threshold: float) -> float | None:
    """Share of ``vectors`` whose nearest real train clip (any letter) lies within ``threshold``."""
    clips = np.stack([np.asarray(v, float) for vs in train.values() for v in vs])
    if not len(vectors):
        return None
    return float(np.mean([np.sqrt(((clips - np.asarray(v, float)) ** 2).sum(1)).min() < threshold for v in vectors]))


def letter_check(train: dict, heldout: dict, samples: dict, rule: dict | None = None, totals: dict | None = None) -> dict:
    """The declared letter check. ``train`` and ``heldout``: {letter: [handshape vectors of real ASLLVD clips]}
    (train alone builds the centroids and the copy threshold; held-out real clips only test the classifier);
    ``samples``: {letter: [vectors of the prior's generated samples]}.

    The classifier is valid only if held-out real accuracy >= ``real_accuracy``. A letter passes when at least
    ``sample_share`` of its samples classify as itself **and** fewer than ``copy_share`` of them are copies of a train
    clip (``copy_threshold`` at ``copy_quantile``: a memorised clip is retrieval by another route, not a generated
    letter). Spelling may run only if the classifier is valid and at least ``letters_needed`` letters pass; a word is
    spelled only from passing letters. Reported beside it, honestly: which letters the held-out clips cover, and the
    ``HANDSHAPE_AMBIGUOUS`` pairs, whose pass cannot tell the pair apart. Fingerspelling stays unvalidated until a
    generated-letter read by people or an instrument that sees movement and orientation.

    ``totals`` ({letter: samples generated}; None: the vectors given): the shares' denominators, so a sample with no measured handshape
    counts as a miss (a letter is never judged on the few samples that happened to be measured) and as no copy."""
    rule = dict(LETTER_CHECK, **(rule or {}))
    cents = letter_centroids(train)
    held = [(k, v) for k, vs in heldout.items() for v in vs]
    real = float(np.mean([p == k for (k, _), p in zip(held, classify_handshapes([v for _, v in held], cents))])) \
        if held else None
    threshold = copy_threshold(train, rule["copy_quantile"])
    per, copies = {}, {}
    for k, vs in sorted(samples.items()):
        n = int((totals or {}).get(k, len(vs)))
        if n < len(vs):
            raise ValueError(f"letter {k}: {len(vs)} vectors but {n} samples")
        pred = classify_handshapes(vs, cents) if vs else []
        per[k] = round(float(sum(p == k for p in pred)) / n, 4) if n else None
        c = copy_share(vs, train, threshold)
        copies[k] = None if not n else round((c or 0.) * len(vs) / n, 4)
    valid = real is not None and real >= rule["real_accuracy"]
    passing = sorted(k for k, sh in per.items() if sh is not None and sh >= rule["sample_share"]
                     and copies[k] is not None and copies[k] < rule["copy_share"])
    return dict(real_accuracy=None if real is None else round(real, 4), heldout_clips=len(held),
                heldout_letters=sorted(k for k, vs in heldout.items() if vs), valid=valid, per_letter=per,
                copy_threshold=round(threshold, 6), copy_share=copies, passing=passing if valid else [],
                spelling_allowed=valid and len(passing) >= rule["letters_needed"],
                handshape_ambiguous=[list(p) for p in HANDSHAPE_AMBIGUOUS], validated=False)


__all__ = ["OPTIONS", "S_IS", "IRREGULAR", "SUFFIXES", "expand_contraction", "cardinal_words", "number_words",
           "compound_digit_tokens", "SIGNED_NAMES", "name_evidence", "LETTERS", "SPELL_MAX_LETTERS", "SPELLING", "RARE_MAX", "NAME_SHARE", "FUNCTION_WORDS", "spelling_lexicon",
           "spelling_candidate", "expanded_selection", "MODALITY_RULES", "MODALITY_UNMAPPED", "GOING_TO_VERBS",
           "modality_rule", "modality_why_not", "negation_tokens", "lexical_modal_spans", "map_modality", "KEPT_EXPANDED", "words_and_groups", "expansion_statistics",
           "LETTER_TIMING", "letter_seconds", "letter_weights", "spelled_fitted_plan", "GATE", "r5", "gate_anchors", "gate_entry",
           "gate_vocabulary", "resample_track", "draw_agreement", "LETTER_CHECK", "HANDSHAPE_AMBIGUOUS",
           "letter_centroids", "classify_handshapes", "copy_threshold", "copy_share", "letter_check"]
