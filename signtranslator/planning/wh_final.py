"""WF3: wh-final for *where*, *when* and *why* only (opt-in lever; ``reports/grammar_read_rule.md``).

In a direct wh-question (``nmm_layer.english_scopes`` marker ``wh``) whose wh-sign renders *where*, *when* or *why*, the wh-sign
moves to the end of the question. Every other sentence keeps the English order. It is the ASL-order planner's rule 3
(``asl_order.plan`` with only ``wh_final`` on, ``wh_mode="final"``, no span plan), narrowed by word:

- **Kept:** *where*, *when*, *why*. On ASLLRP's oracle-lexical order test (``scripts/asl_order_stats.py``) their moves raised Kendall
  tau against the signed order in 56 of 64 changed train utterances (7 down, 1 the same) and 25 of 28 val utterances (2 down, 1 the
  same) (``reports/grammar_read_dev.json``).
- **Left in English order:** *who* (the val signer fronts or doubles it: 10 up, 13 down), *how* (5 up, 4 down on train),
  *what* and *which* (too few moves to judge), and any question whose moved wh-signs hold more than one distinct wh-word (a kept
  word with another, or two kept words: "Why did you cry when he left?" would move the subordinate *when* too, since the planner's
  rule 3 moves every wh-word unit inside the question). A repeated same word is one word.

The narrowing was chosen on ASLLRP train and val (the design doc's own mitigation, docs/research/grammar_redesign.md section 3A).
WF3 failed its no-harm wrist guard on those partitions and was withdrawn before declaration (``reports/grammar_read_rule.md``
section 5); the test partition was never read for it.

**Input:** the English text and its plan units in English order (``asl_order.Unit``: entry and English token span, as
``asl_order.units_from_rows`` builds them from a selection). **Output** (``wf3_order``): the unit shown at each position
(``order[p]``, the ``nmm_layer.frame_markers(order=...)`` convention) and a record. Words are never added, dropped or
substituted; units never cross sentences. Pure Python, deterministic, no data read. Not imported by the release path unless a
configuration names it.
"""
from __future__ import annotations

from ..grammar import nmm_layer
from . import asl_order

VERSION = "wh-final-wf3-v1"
WF3_WORDS = frozenset({"where", "when", "why"})
RULES = asl_order.Rules(conditional_first=False, time_first=False, wh_final=True, wh_mode="final", negation_final=False,
                        topic_cues=False, because_rhq=False, nmm_spans=False)


def wh_words_of(text_tokens, unit) -> set[str]:
    """The wh-words (contractions cut at the apostrophe: where's -> where) among ``unit``'s English tokens."""
    return {text_tokens[i].text.split("'")[0] for i in range(unit.lo, unit.hi + 1) if nmm_layer.wh_word(text_tokens[i].text)}


def wf3_order(text: str, units) -> tuple[tuple[int, ...], dict]:
    """(order, record) of ``units`` (English order) for ``text`` under WF3 (module docstring)."""
    units = list(units)
    identity = tuple(range(len(units)))
    record = dict(version=VERSION, moved=False, sentences=[], rejected=[])
    if not units:
        return identity, record
    plan = asl_order.plan(text, units, rules=RULES)
    if plan.substitutions or plan.dropped:
        raise ValueError("WF3 never substitutes or drops a unit")
    tokens = nmm_layer.tokenize(text)
    sentence = [tokens[u.lo].sentence for u in units]
    english = sorted(range(len(units)), key=lambda k: (units[k].lo, k))
    accepted = set()
    for f in plan.fired:
        if f.rule != "wh_final" or not f.moved:
            continue
        words = set().union(*(wh_words_of(tokens, units[k]) for k in f.units)) if f.units else set()
        where = {sentence[k] for k in f.units}
        if len(words) == 1 and words <= WF3_WORDS and len(where) == 1:
            s = where.pop()
            accepted.add(s)
            record["sentences"].append(dict(sentence=s, wh=sorted(words), units=list(f.units)))
        else:
            record["rejected"].append(dict(sentences=sorted(where), wh=sorted(words), units=list(f.units),
                                           reason=("no wh-word found" if not words else "more than one distinct wh-word"
                                                   if len(words) > 1 else "a wh-word outside where/when/why")))
    order: list[int] = []
    for s in sorted(set(sentence)):
        planned = [k for k in plan.order if sentence[k] == s]
        mine = [k for k in english if sentence[k] == s]
        if sorted(planned) != sorted(mine):
            raise ValueError("the planner moved a unit across sentences")
        order += planned if s in accepted else mine
    if sorted(order) != list(identity):
        raise ValueError("WF3's order is not a permutation of the units")
    english_t = tuple(english)
    record["moved"] = tuple(order) != english_t
    record["order"] = list(order)
    return tuple(order), record


def wf3_plan(text: str, rows, words) -> tuple[list[int], dict]:
    """(order over ``words``, record) for a selection: ``rows`` (``compositional.selection_details``-style rows) and the plan's
    ``words`` in English order. ``order[p]`` is the index into ``words`` shown at position ``p``."""
    units = asl_order.units_from_rows(rows, words)
    order, record = wf3_order(text, units)
    # units_from_rows keeps the words' order; a plan whose words are not in English token order would make ``english`` differ
    english = sorted(range(len(units)), key=lambda k: (units[k].lo, k))
    if english != list(range(len(units))):
        raise ValueError("the plan's words are not in English order")
    record["words"] = [words[k] for k in order]
    return list(order), record
