"""The meaning pack: three switchable planner options on top of RC0's word selection that carry meaning-critical
items the selection drops (``reports/meaning_pack_rule.md``). Pure and deterministic: no model, no store, no randomness.

RC0's selection (``vocabulary_expansion.expanded_selection`` with candidate_v1's options) still loses, on How2Sign c02/c04 train
text traced by the meaning guard v2 (``reports/meaning_trace_v2_c02_c04.json``): modals ("have to", "can't" as an ability modal,
must, should), clock times ("7 o'clock", "5 p.m.") and names (1,060 missing, 2,211 uncertain). Unmarked questions need facial
grammar and are not part of P. The three components, each off by default:

**M, the modality mapping** (``modality``): ``vocabulary_expansion.map_modality`` itself, unchanged (the timed read's report-only
arm B+F+Vt+M), reached through ``expanded_selection(..., modality=True)``, plus one fallback (``map_inability``): "can't" and
"couldn't" as one CANNOT sign when CAN is not allowed (it fails the gate's G1, so ``map_modality`` leaves "She can't come" as SHE NOT
COME, which reads "she does not come"). Never for an n't that negates nothing ("Can't you see?"), an epistemic reading (after
it/this/that/there/which, before "be", or before "have" + a past participle: "it can't be", "you can't be serious", "you can't have seen"),
"can't help" + -ing, "help it" or "help but" (an idiom, not inability), one adverb allowed between ("It just can't be true", "can't really
help it"), or a "could" ``map_modality`` refuses as unsure.

**C, the clock mapping** (``clock``; ``clock_spans``, ``map_clock``). A clock time is signed TIME + the hour's number signs (+ the
minutes' number signs), the way ASL marks a clock time with the TIME sign (a tap on the wrist) before the number; "a.m." is signed
MORNING (1-11) or MIDNIGHT (12) and "p.m." NOON (12), AFTERNOON (1-5) or NIGHT (6-11) after it (``PERIOD_LABELS``). A research hypothesis: a fluent signer must confirm the order
and the period signs. A span is a clock time only when it is unambiguous:

- ``H o'clock`` (H a digit token or a number word, 1-12);
- ``H:MM`` (H 0-23, MM two digits 00-59; a glued "am"/"pm" on MM is its period), not inside a longer group ("1:30:15", "2.7:30"),
  not after a currency sign, and not followed by a duration unit ("3:45 minutes" is a duration, not a time);
- ``H am``/``H pm``/``H a.m.``/``H p.m.``/``Hpm`` (H 1-12).

Minutes 00 add no number sign ("7:00" is TIME SEVEN); minutes 01-09 are ZERO + the digit ("7:05" is TIME SEVEN ZERO FIVE), so ZERO must
be allowed too. Every label must be allowed as the free fixes' are: a multi-letter entry of
``vocab`` restricted to ``targets`` (the gate's G1 targets; None: every entry), or a gate-admitted entry of ``extra_vocab``, or a sign
the official selection already keeps inside the span. The time is mapped whole or not at all: TIME and every number sign of the hour
and minutes allowed, else the span keeps its rows ("7:30" without an allowed THIRTY stays as it was: TIME SEVEN alone would state
another time). The period sign is added only when allowed; otherwise its tokens keep their rows (the trace then reports the unit
missing). A mapped row has ``via`` "clock", ``rule`` ("time", "hour", "minute" or "period") and ``source`` (the span's text). The
span's first row holds the span's tokens; the later rows hold none (``vocabulary_expansion``'s convention), so token shares and the
meaning trace's spans stay aligned.

**S, names fingerspelled** (``names``; ``name_tokens``, ``spell_names``). Only names found by the merged detector's high-precision
evidence (``planning.proper_nouns.detect``): a gazetteer word or phrase, a speaker label or a title abbreviation's name (the title itself,
Mr., Dr., ..., is not spelled: "Mr. Brown" is B-R-O-W-N), never a
word found only by capitalisation (per-name precision 0.68 on hand-labelled train captions). Inside a gazetteer entity the detector
may widen the hit over a capitalised run ("Jim McLean Golf School"); only the tokens that are themselves gazetteer words or phrases
are spelled ("jim"), never the capitalised-only ones. A token is spelled only when the selection leaves it unmatched (an official
match is never replaced; a possessive "Smith's" is spelled SMITH), it is alphabetic, 2-``SPELL_MAX_LETTERS`` letters, and every letter
is allowed (``letters``: the vocabulary's single-letter entries, ASLLVD's 26, or a given subset such as the gate's passing letters).
At most ``max_letters`` letters per sentence (``vocabulary_expansion.SPELL_MAX_LETTERS``, 12), in sentence order; a word that would
exceed the remaining budget is skipped. Rows: kind "spelled", ``via`` "names", ``reason`` the evidence, ``letters`` its letters
(``vocabulary_expansion.words_and_groups`` makes them one entry each with a group; ``spelled_fitted_plan`` times them).

**The letters are not validated.** The declared letter check (R2 ``round20/vocab-gate/gate.json``) refused spelling: the prior's
letters are recognised by handshape but 20 of the 26 are copies of their (about two) ASLLVD training clips, i.e. retrieval by another
route. S is therefore a report-only component of the read; it may not be adopted under the current letter check. C is report-only too:
too few clock times reach it to be powered.

``pack_selection`` composes them: ``expanded_selection(text, vocab, **options, modality=M)``, then ``map_clock`` (C), then
``spell_names`` (S). With C and S off it is ``expanded_selection`` itself, row for row; with everything off, the official selection.
"""
from __future__ import annotations

import re

from .compositional import STOP_WORDS, _matchable
from . import vocabulary_expansion as VE

COMPONENTS = ("modality", "clock", "names")
CLOCK_VIA = "clock"
NAMES_VIA = "names"
#: the detector's evidence that S accepts (never "capitalised")
NAME_SOURCES = ("gazetteer", "speaker", "title")
CLOCK_LABEL = "time"
#: (period, hour) -> label: a.m. MORNING (1-11), MIDNIGHT (12); p.m. NOON (12), AFTERNOON (1-5), NIGHT (6-11)
PERIOD_LABELS = {"am": {"morning": frozenset(range(1, 12)), "midnight": frozenset({12})},
                 "pm": {"noon": frozenset({12}), "afternoon": frozenset({1, 2, 3, 4, 5}), "night": frozenset(range(6, 12))}}
#: a unit after H:MM that makes it a duration ("3:45 minutes"), not a clock time
DURATION_UNITS = frozenset({"minute", "minutes", "min", "mins", "second", "seconds", "sec", "secs", "hour", "hours", "hr", "hrs",
                            "laps", "lap", "pace", "miles", "mile", "km", "times"})
_HOUR_WORDS = {w: k for k, w in enumerate(VE.ONES) if 1 <= k <= 12}
_DIGITS = re.compile(r"^[0-9]{1,2}$")
_MINUTES = re.compile(r"^([0-9]{2})(am|pm)?$")
_GLUED_HOUR = re.compile(r"^([0-9]{1,2})(am|pm)$")
_CURRENCY = "$€£¥"


# ---- M: the modality mapping's inability fallback -------------------------------------------------------------------

def map_inability(rows, text, vocab, *, extra_vocab=None, targets=None, stop_words=STOP_WORDS) -> list[dict]:
    """M's one addition to ``vocabulary_expansion.map_modality`` (module docstring): a negated ability modal written as one token
    ("can't", "couldn't") whose concept no row signs (CAN fails the gate, so ``map_modality`` cannot sign CAN NOT; the contraction fix
    keeps at most its NOT) is signed by the one sign CANNOT in place of its token's rows, when CANNOT is allowed.
    Never for an n't that negates nothing ("Can't you see?"), nor where ``map_modality`` refuses the item (an unsure "could")."""
    from ..planning import meaning_trace as mt
    try:
        items, not_items, toks = mt.extract_items(text)
    except ValueError:
        return list(rows)
    got = _aligned(rows, text)
    if got is None:
        return list(rows)
    _, spans = got
    allowed = _allowed(vocab, targets, extra_vocab, stop_words)
    if not allowed("cannot"):
        return list(rows)
    asking = {n["token"] for n in not_items}
    negations = VE.negation_tokens(toks, items, not_items)
    replace = {}
    for it in items:
        if it["type"] != "modality" or it["concept"] != "ability" or it["lo"] != it["hi"] or it["lo"] in asking:
            continue
        token = toks[it["lo"]]["text"]
        rule = VE.modality_rule(it, toks, negations)
        if token not in ("can't", "couldn't") or rule not in VE._NEGATED_RULE or _not_inability(toks, it["lo"]):
            continue
        inside = _replace(rows, spans, it["lo"], it["hi"])
        if inside is None:
            continue
        kept = [rows[k] for k in inside if rows[k]["kind"] in VE.KEPT_EXPANDED]
        if any("ability" in mt.modal_sign_concepts(r["entry"]) for r in kept):
            continue                                                                     # already signed (CAN kept: the token holds nothing else)
        replace[inside[0]] = (inside, [dict(tokens=[token], entry="cannot", kind="exact", via="modality", rule=VE._NEGATED_RULE[rule],
                                            mapped=token != "can't", modal=it["modal"], concept="ability", source=token,
                                            note=VE.MODALITY_RULES[VE._NEGATED_RULE[rule]][1], fallback="inability")])
    out, skip = [], set()
    for k, r in enumerate(rows):
        if k in replace:
            inside, new = replace[k]
            out.extend(new)
            skip |= set(inside)
        elif k not in skip:
            out.append(r)
    return out


#: adverbs that may stand between "can't" and the word that decides its reading ("It just can't be true", "can't really help it")
INTERVENING_ADVERBS = frozenset("""really just possibly even ever simply quite honestly actually truly seriously still always
surely certainly hardly""".split())


def _not_inability(toks, k: int) -> bool:
    """Token ``k`` ("can't", "couldn't") is not an inability: epistemic after it/this/that/there/which ("it can't be true"), before "be"
    ("you can't be serious") or before "have" + a past participle ("you can't have seen it"); the idiom "can't help" + -ing, "help it" or
    "help but". One adverb of ``INTERVENING_ADVERBS`` may stand on either side ("It just can't be true", "can't possibly have seen",
    "can't really help it")."""
    same = lambda j: 0 <= j < len(toks) and toks[j]["clause"] == toks[k]["clause"]      # noqa: E731
    word = lambda j: toks[j]["text"] if same(j) else None                              # noqa: E731
    before = k - 2 if word(k - 1) in INTERVENING_ADVERBS else k - 1
    first = k + 2 if word(k + 1) in INTERVENING_ADVERBS else k + 1
    nxt, after = word(first), word(first + 1)
    if word(before) in VE._EPISTEMIC_SUBJECTS or nxt == "be":
        return True
    if nxt == "have" and after is not None and (after in VE._PARTICIPLES or (after.endswith("ed") and len(after) > 3)):
        return True
    return nxt == "help" and after is not None and (after.endswith("ing") or after in ("it", "but"))


# ---- C: clock times -------------------------------------------------------------------------------------------------

def _hour_of(token: str) -> int | None:
    """The hour a token names: a digit token of one or two digits (no leading zero but "0"), or a number word one-twelve."""
    if _DIGITS.match(token) and (len(token) == 1 or token[0] != "0"):
        return int(token)
    return _HOUR_WORDS.get(token)


def _period_at(toks, j: int) -> tuple[str | None, int]:
    """(``"am"``/``"pm"``/None, the number of tokens it spans) starting at token ``j``: "am"/"pm", or "a"/"p" then "m" ("a.m.")."""
    if j >= len(toks):
        return None, 0
    t = toks[j]["text"]
    if t in ("am", "pm"):
        return t, 1
    if t in ("a", "p") and j + 1 < len(toks) and toks[j + 1]["text"] == "m" and (toks[j]["after"] or "").startswith("."):
        return t + "m", 2
    return None, 0


def clock_spans(toks) -> list[dict]:
    """The clock times of ``meaning_trace.tokens_of`` tokens (module docstring): ``{"lo", "hi", "hour", "minute", "period",
    "period_lo", "kind"}``, ``lo..hi`` the hour (and minutes or o'clock) tokens, ``period_lo..hi`` none or the period's tokens
    (``period_lo`` None when glued or absent). In token order, never overlapping."""
    out, k, n = [], 0, len(toks)
    while k < n:
        t = toks[k]
        before = t["before"] or ""
        after = t["after"] or ""
        money = bool(before.strip()) and before.strip()[-1] in _CURRENCY
        if money or (k and before in (".", ",", ":", "/") and toks[k - 1]["text"][-1:].isdigit()):
            k += 1
            continue
        hour = _hour_of(t["text"])
        glued = _GLUED_HOUR.match(t["text"])
        span = None
        if hour is not None and t["text"].isdigit() and after == ":" and k + 1 < n:          # H:MM
            m = _MINUTES.match(toks[k + 1]["text"])
            joined_on = (toks[k + 1]["after"] or "") in (":", ".", ",", "/") and k + 2 < n and toks[k + 2]["text"][:1].isdigit()
            if m and hour <= 23 and int(m.group(1)) <= 59 and not joined_on:
                period, width = (m.group(2), 0) if m.group(2) else _period_at(toks, k + 2)
                unit_at = k + 2 + width
                if not (unit_at < n and toks[unit_at]["text"] in DURATION_UNITS) and not (period and not 1 <= hour <= 12):
                    span = dict(lo=k, hi=k + 1, hour=hour, minute=int(m.group(1)), period=period,
                                period_lo=k + 2 if width else None, period_hi=k + 1 + width if width else None, kind="hh:mm")
        elif hour is not None and 1 <= hour <= 12 and k + 1 < n and toks[k + 1]["text"] == "o'clock":       # H o'clock
            period, width = _period_at(toks, k + 2)
            span = dict(lo=k, hi=k + 1, hour=hour, minute=0, period=period, period_lo=k + 2 if width else None,
                        period_hi=k + 1 + width if width else None, kind="o'clock")
        elif hour is not None and t["text"].isdigit() and 1 <= hour <= 12 and not (after[:1] in (".", ",", ":", "/") and
                                                                                  k + 1 < n and toks[k + 1]["text"][:1].isdigit()):
            period, width = _period_at(toks, k + 1)                                            # H am / H p.m.
            if period:
                span = dict(lo=k, hi=k, hour=hour, minute=0, period=period, period_lo=k + 1, period_hi=k + width, kind="h period")
        elif glued and 1 <= int(glued.group(1)) <= 12 and glued.group(1)[0] != "0":                             # 5pm
            span = dict(lo=k, hi=k, hour=int(glued.group(1)), minute=0, period=glued.group(2), period_lo=None, period_hi=None,
                        kind="h period")
        if span is None:
            k += 1
            continue
        out.append(span)
        k = max(span["hi"], span["period_hi"] if span["period_hi"] is not None else span["hi"]) + 1
    return out


def period_label(period: str | None, hour: int) -> str | None:
    """The period's sign by the hour (``PERIOD_LABELS``); None without a period or for an hour outside 1-12."""
    return next((label for label, hours in PERIOD_LABELS.get(period, {}).items() if hour in hours), None)


def _allowed(vocab, targets, extra_vocab, stop_words):
    def allowed(label: str) -> str | None:
        if label in stop_words or len(label) < 2:
            return None
        if _matchable(label, vocab) and (targets is None or label in targets):
            return "vocabulary"
        if extra_vocab and _matchable(label, extra_vocab):
            return "gated"
        return None
    return allowed


def _aligned(rows, text):
    """(meaning-trace tokens of ``text``, each row's token span) when the rows hold exactly the trace's tokens, else None."""
    from ..planning import meaning_trace as mt
    try:
        toks = mt.tokens_of(text)
    except ValueError:
        return None
    if [t["text"] for t in toks] != [w for r in rows for w in (r.get("tokens") or ())]:
        return None
    return toks, VE._row_spans(rows)


def _replace(rows, spans, lo, hi):
    """Indices of the rows inside tokens ``lo..hi``, or None when a row straddles the edge (or none is inside)."""
    inside = [k for k, (a, b) in enumerate(spans) if a >= lo and b <= hi]
    if not inside or any(a <= hi and b >= lo and k not in inside for k, (a, b) in enumerate(spans)):
        return None
    return inside


def map_clock(rows, text, vocab, *, extra_vocab=None, targets=None, stop_words=STOP_WORDS) -> list[dict]:
    """C over a selection's ``rows`` of ``text`` (module docstring). Rows outside clock spans are returned unchanged."""
    got = _aligned(rows, text)
    if got is None or not rows:
        return list(rows)
    toks, spans = got
    allowed = _allowed(vocab, targets, extra_vocab, stop_words)
    replace = {}
    for c in clock_spans(toks):
        inside = _replace(rows, spans, c["lo"], c["hi"])
        if inside is None:
            continue
        kept = {rows[k]["entry"] for k in inside if rows[k]["kind"] in VE.KEPT_EXPANDED}
        ok = lambda w: bool(allowed(w)) or w in kept                                         # noqa: E731
        hour_words = VE.cardinal_words(c["hour"])
        minute_words = (["zero"] if c["minute"] < 10 else []) + VE.cardinal_words(c["minute"]) if c["minute"] else []
        if not allowed(CLOCK_LABEL) or not all(ok(w) for w in hour_words + minute_words):
            continue                                                                     # whole or nothing
        source = " ".join(t["text"] for t in toks[c["lo"]:c["hi"] + 1])
        new = [dict(tokens=[], entry=CLOCK_LABEL, kind="exact", via=CLOCK_VIA, rule="time", source=source)]
        new += [dict(tokens=[], entry=w, kind="exact", via=CLOCK_VIA, rule="hour", source=source) for w in hour_words]
        new += [dict(tokens=[], entry=w, kind="exact", via=CLOCK_VIA, rule="minute", source=source) for w in minute_words]
        new[0]["tokens"] = [t["text"] for t in toks[c["lo"]:c["hi"] + 1]]
        replace[inside[0]] = (inside, new)
        label = period_label(c["period"], c["hour"])
        if c["period_lo"] is not None and label and allowed(label):
            p_inside = _replace(rows, spans, c["period_lo"], c["period_hi"])
            if p_inside is not None:
                p_tokens = [t["text"] for t in toks[c["period_lo"]:c["period_hi"] + 1]]
                replace[p_inside[0]] = (p_inside, [dict(tokens=p_tokens, entry=label, kind="exact", via=CLOCK_VIA, rule="period",
                                                        source=" ".join(p_tokens))])
        elif c["period_lo"] is None and c["period"] and label and allowed(label):                     # glued: 5pm, 10:15am
            new.append(dict(tokens=[], entry=label, kind="exact", via=CLOCK_VIA, rule="period", source=source))
    out, skip = [], set()
    for k, r in enumerate(rows):
        if k in replace:
            inside, new = replace[k]
            out.extend(new)
            skip |= set(inside)
        elif k not in skip:
            out.append(r)
    return out


# ---- S: names fingerspelled ------------------------------------------------------------------------------------------

def name_tokens(toks) -> dict[int, str]:
    """{token index: evidence} of the tokens S may spell (module docstring): every token of a speaker or title entity, and inside a
    gazetteer entity the tokens that are gazetteer words or part of a gazetteer phrase."""
    from ..planning import proper_nouns as pn
    out = {}
    stems = [pn._stem(t["text"]) for t in toks]
    for e in pn.detect(toks):
        if e["source"] not in NAME_SOURCES:
            continue
        if e["source"] in ("speaker", "title"):
            out.update({j: e["source"] for j in range(e["lo"], e["hi"] + 1) if stems[j] not in pn.TITLES})
            continue
        for j in range(e["lo"], e["hi"] + 1):
            if stems[j] in pn.GAZETTEER or (stems[j] == "may" and j == e["lo"] == e["hi"]):
                out[j] = "gazetteer"
        for ph in pn.PHRASES:
            for j in range(e["lo"], e["hi"] - len(ph) + 2):
                if tuple(stems[j:j + len(ph)]) == ph:
                    out.update({x: "gazetteer" for x in range(j, j + len(ph))})
    return out


def spell_names(rows, text, vocab, *, letters=None, max_letters: int = VE.SPELL_MAX_LETTERS) -> list[dict]:
    """S over a selection's ``rows`` of ``text`` (module docstring). ``letters``: the letters a word may use (None: every
    single-letter entry of ``vocab``)."""
    got = _aligned(rows, text)
    if got is None or not rows:
        return list(rows)
    toks, spans = got
    allowed_letters = frozenset(c for c in VE.LETTERS if c in vocab) if letters is None else frozenset(letters) & frozenset(
        c for c in VE.LETTERS if c in vocab)
    names = name_tokens(toks)
    out, budget = list(rows), int(max_letters)
    for k, r in enumerate(rows):
        if r["kind"] != "unmatched" or len(r.get("tokens") or ()) != 1:
            continue
        if "via" in r and not (r.get("via") == "contraction" and len(r.get("parts") or ()) == 1):
            continue                                       # a possessive's lone noun may be spelled; nothing else
        j = spans[k][0]
        if j not in names:
            continue
        word = VE._stem(r["tokens"][0])
        if not word.isalpha() or not word.isascii() or not 2 <= len(word) <= VE.SPELL_MAX_LETTERS or not set(word) <= allowed_letters:
            continue
        if len(word) > budget:
            continue
        budget -= len(word)
        out[k] = dict(tokens=list(r["tokens"]), entry=word, kind="spelled", via=NAMES_VIA, reason=names[j], letters=list(word))
    return out


# ---- the pack -----------------------------------------------------------------------------------------------------

def pack_selection(text, vocab, options: dict | None, *, modality: bool = False, clock: bool = False, names: bool = False,
                   letters=None) -> list[dict]:
    """The selection of ``text`` with the pack's components switched on (module docstring). ``options``: the free fixes' options
    (``expanded_selection`` keywords: contractions, digits, fix_targets, extra_vocab); None: the official selection. C's and S's labels
    obey the same ``fix_targets`` and ``extra_vocab`` as the free fixes."""
    from .compositional import selection_details
    opts = dict(options or {})
    if opts.get("spelling") or opts.get("modality"):
        raise ValueError("give the modality mapping as modality=, and S rather than the lexicon spelling")
    rows = VE.expanded_selection(text, vocab, **opts, modality=modality) if (opts or modality) else selection_details(text, vocab)
    if modality:
        rows = map_inability(rows, text, vocab, extra_vocab=opts.get("extra_vocab"), targets=opts.get("fix_targets"))
    if clock:
        rows = map_clock(rows, text, vocab, extra_vocab=opts.get("extra_vocab"), targets=opts.get("fix_targets"))
    if names:
        rows = spell_names(rows, text, vocab, letters=letters)
    return rows


def pack_statistics(rows) -> dict:
    """Counts of one selection's pack rows: modality rows, clock spans and their rows, spelled words and letters."""
    return dict(modality=sum(r.get("via") == "modality" for r in rows),
                clock_spans=sum(r.get("via") == CLOCK_VIA and r.get("rule") == "time" for r in rows),
                clock_rows=sum(r.get("via") == CLOCK_VIA for r in rows),
                spelled_words=sum(r.get("via") == NAMES_VIA for r in rows),
                letters=sum(len(r.get("letters") or ()) for r in rows if r.get("via") == NAMES_VIA))


__all__ = ["COMPONENTS", "CLOCK_VIA", "NAMES_VIA", "NAME_SOURCES", "CLOCK_LABEL", "PERIOD_LABELS", "DURATION_UNITS",
           "map_inability", "clock_spans", "period_label", "map_clock", "name_tokens", "spell_names", "pack_selection", "pack_statistics"]
