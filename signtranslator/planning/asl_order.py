"""Opt-in ASL-order planner (prototype, ``asl-order-v0``): constrained reordering of an English-order word plan toward
ASL order, and a span plan for the grammatical non-manual markers (NMMs) that go with it.

**Status: preparation, not adoption** (docs/research/grammar_redesign.md). Nothing in the release path imports this
module; it never changes a word plan unless a caller asks for it. Automatic back-translators reward English order
(docs/NEXT_PHASE_PLAN.md, "Word-format forms through v1"), so they cannot judge it: only Deaf raters decide, in the
paired test of the design doc (section 5). The rules are those the ASLLRP corpus supports
(``scripts/asl_order_stats.py``, ``reports/asl_order_stats.json``); a rule whose corpus check did not pass is kept but
off by default (``Rules``).

**Input.** The English text and its plan *units* in English order: each unit is one planned sign (``entry``) with the
span of English tokens it renders (``lo``..``hi``, inclusive, indices into ``nmm_layer.tokenize(text)``, the tokens the
word selection uses). ``units_from_rows`` builds them from a selection (``compositional.selection_details`` rows and
the plan's words, as ``nmm_layer.plan_scopes`` does); ``demo_units`` builds a pseudo-gloss plan from the text alone
for examples and tests.

**Rules** (each applies inside one sentence; units of different sentences never cross; a rule that cannot find its
structure unambiguously does nothing and says why in ``AslPlan.skipped``). Default on/off is the ASLLRP corpus check
(oracle-lexical Kendall tau against the signed order, fitted on train, reported on val; design doc, section 2.6):

1. ``conditional_first`` (off): a condition clause ("if", "when", "whenever" in a statement; not an embedded question
   such as "I know when ...") that follows its main clause moves in front of it. Textbook ASL puts the condition first
   under raised brows (Liddell 1986), and ASLLRP's cond/when spans do start the utterance in 85-93% of cases, but where
   the English translation puts the condition second the signer mostly did too (12 of 55 train utterances fronted): the
   rule lowers tau on train and val. Its NMM span is kept whatever the rule says.
2. ``time_first`` (off): a time adverbial (tomorrow, yesterday, last night, next week, on Monday, two years ago, ...)
   moves to the front of its clause (time line; Friedman 1975). ASLLRP signers keep most time signs where the English
   has them (74% same rank); the rule lowers tau on train and val.
3. ``wh_final`` (on): in a direct wh-question (``nmm_layer.english_scopes`` marker ``wh``), the wh-sign moves to the end
   of the question (``wh_mode="final"``) or is copied there (``"double"``: initial and final, under 5% in ASLLRP). A
   wh-word inside a yes/no question ("Do you know where ...?") is not a wh-question and does not move. Raises tau on
   train and val (bootstrap intervals above 0); "who" is the contested case (val signer: more initial and doubled).
4. ``negation_final`` (off): a negation sign moves to the end of its clause (after the predicate), stopping before an
   embedded clause. ASLLRP keeps most manual negation before the predicate (71% same rank); the rule lowers tau.
5. ``topic_cues`` (on; NMM only, no move): an explicit English topic cue at the sentence start ("as for X,",
   "speaking of X,", "regarding X,") gives a topic span over X's units, and the cue's own units are dropped.
6. ``because_rhq`` (on; lexical): "A because B" (not "because of") signs the unit of "because" as WHY under a
   rhetorical-question span (A, WHY?, B). ASLLRP signs 77% (train) and 100% (val) of its "because" sentences with WHY,
   79% and 96% under an rhq marker. It substitutes an entry, so it changes word choice as well as the face.

**NMM spans** (``AslPlan.spans``; positions in the *new* order; the English triggers agree with ASLLRP's annotated
markers at sentence level with precision 0.77-0.97 and recall 0.88-0.99, report ``trigger_agreement``): ``wh`` (the
whole wh-question; ASLLRP's wh span ends at the utterance end 93-96% of the time but starts at its first sign only
32-48%: a later onset is a rater-arm question), ``yes_no`` (the whole
yes/no question, or its tag), ``negation`` (the negation sign to the end of its clause, as ``nmm_layer``), ``conditional``
(the condition's units), ``topic`` (rule 5), ``rhq`` (rule 6). The existing layer draws negation, wh and yes/no
(``nmm_layer``); topic, conditional and rhq need a brow-raise and head-tilt drawing that does not exist yet (design
doc, section 4).

**Output.** ``AslPlan.order``: the unit index shown at each new position (``order[p]``): the same convention as
``nmm_layer.frame_markers(order=...)``, so the existing layer's scopes follow the moved words. With ``wh_mode="double"``
a unit can appear twice. ``fired``: every rule that applied, with the units it moved.

Pure Python, deterministic, no data read.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

from ..grammar import nmm_layer

VERSION = "asl-order-v0"
RULE_NAMES = ("conditional_first", "time_first", "wh_final", "negation_final", "topic_cues", "because_rhq")
WH_MODES = ("final", "double")

CONDITION_WORDS = frozenset({"if", "when", "whenever"})
# A "when"/"if" right after these opens an embedded question or a complement ("I know when he left", "ask if"), not
# a condition.
EMBEDDING_VERBS = frozenset({
    "know", "knows", "knew", "ask", "asks", "asked", "wonder", "wonders", "wondered", "tell", "tells", "told", "sure",
    "remember", "remembers", "remembered", "idea", "see", "saw", "decide", "decided", "understand", "check", "say",
    "said", "explain", "explained", "unsure", "learn", "learned", "show", "showed", "forget", "forgot", "about",
})
TIME_SINGLE = frozenset({"tomorrow", "yesterday", "today", "tonight", "recently", "lately", "nowadays", "someday",
                         "beforehand", "afterwards", "afterward", "weekly", "daily", "yearly", "monthly"})
WEEKDAYS = frozenset({"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "mondays",
                      "tuesdays", "wednesdays", "thursdays", "fridays", "saturdays", "sundays"})
PERIODS = frozenset({"night", "week", "month", "year", "morning", "afternoon", "evening", "weekend", "summer",
                     "winter", "spring", "fall", "semester", "time"}) | WEEKDAYS
PERIODS_PLURAL = frozenset({"days", "weeks", "months", "years", "hours", "minutes", "nights", "day", "week", "month",
                            "year", "hour", "minute"})
TIME_DETERMINERS = frozenset({"last", "next", "this", "every", "each"})
NUMBERS = frozenset({"a", "an", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "few",
                     "several", "many", "some"})
TOPIC_CUES = (("as", "for"), ("speaking", "of"), ("regarding",))
EMBEDDED_STARTS = frozenset({"that", "if", "when", "whenever", "whether", "because", "to"})


@dataclass(frozen=True)
class Unit:
    """One planned sign: its entry and the English tokens ``lo``..``hi`` (inclusive) it renders."""
    entry: str
    lo: int
    hi: int


@dataclass(frozen=True)
class Rules:
    """Which rules run. The defaults are the rules whose ASLLRP corpus check passed (design doc, section 3)."""
    conditional_first: bool = False
    time_first: bool = False
    wh_final: bool = True
    wh_mode: str = "final"
    negation_final: bool = False
    topic_cues: bool = True
    because_rhq: bool = True
    nmm_spans: bool = True

    def __post_init__(self):
        if self.wh_mode not in WH_MODES:
            raise ValueError(f"wh_mode must be one of {WH_MODES}")

    @classmethod
    def none(cls) -> "Rules":
        return cls(**{n: False for n in RULE_NAMES})

    @classmethod
    def all_on(cls) -> "Rules":
        return cls(**{n: True for n in RULE_NAMES})

    @classmethod
    def only(cls, name: str) -> "Rules":
        if name not in RULE_NAMES:
            raise ValueError(f"unknown rule {name!r}")
        return replace(cls.none(), **{name: True})

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Firing:
    """A rule that applied: the units it touched (English-order unit indices) and whether the order changed."""
    rule: str
    units: tuple[int, ...]
    moved: bool
    detail: str = ""


@dataclass(frozen=True)
class NmmSpan:
    """A marker over new-order positions ``positions`` (their units: ``units``)."""
    marker: str
    positions: tuple[int, ...]
    units: tuple[int, ...]
    rule: str


@dataclass(frozen=True)
class AslPlan:
    order: tuple[int, ...]
    spans: tuple[NmmSpan, ...]
    fired: tuple[Firing, ...]
    skipped: tuple[dict, ...]
    substitutions: dict = field(default_factory=dict)        # unit index -> new entry (because_rhq)
    dropped: tuple[int, ...] = ()                            # units removed (topic cue words)
    version: str = VERSION

    def entries(self, units) -> list[str]:
        """The new order's entries (substitutions applied)."""
        return [self.substitutions.get(k, units[k].entry) for k in self.order]

    def as_dict(self, units=None) -> dict:
        d = dict(version=self.version, order=list(self.order), spans=[asdict(s) for s in self.spans],
                 fired=[asdict(f) for f in self.fired], skipped=list(self.skipped),
                 substitutions={str(k): v for k, v in self.substitutions.items()}, dropped=list(self.dropped))
        if units is not None:
            d["entries"] = self.entries(units)
        return d


# ---- English structure ---------------------------------------------------------------------------------------------------

def conditional_clauses(tokens, text: str = "") -> list[tuple[int, int, bool]]:
    """(first token, last token, end_known) of each condition clause in a statement (``CONDITION_WORDS``).

    The clause runs from the condition word to the end of its ``tokenize`` clause when the condition follows its main
    clause ("I stay home if it rains": "if" opens a new clause). A sentence-initial condition ends at the clause break
    ("If it rains, I stay home"); with no break before the sentence end its end is unknown (``end_known`` False)."""
    ends = nmm_layer.sentence_ends(text) if text else {}
    out = []
    for k, t in enumerate(tokens):
        if t.text not in CONDITION_WORDS or ends.get(t.sentence) == "?":
            continue
        prev = tokens[k - 1] if k and tokens[k - 1].sentence == t.sentence else None
        if prev is not None and prev.text in EMBEDDING_VERBS:
            continue
        same = [u for u in tokens if u.sentence == t.sentence]
        content_before = [u for u in same if u.index < k and u.text not in nmm_layer.OPENERS]
        if content_before:
            # following its main clause: to the end of the clause the condition word sits in, or opens
            clause = t.clause
            hi = max(u.index for u in same if u.clause == clause)
            out.append((k, hi, True))
        else:
            later = [u for u in same if u.index > k and u.clause != t.clause]
            if later:
                hi = later[0].index - 1
                out.append((k, hi, True))
            else:
                out.append((k, same[-1].index, False))
    return out


def time_phrases(tokens) -> list[tuple[int, int]]:
    """(first, last) token of each time adverbial (module docstring, rule 2)."""
    out, k, n = [], 0, len(tokens)
    texts = [t.text for t in tokens]
    while k < n:
        t = texts[k]
        span = None
        if t in TIME_SINGLE:
            span = (k, k)
        elif t in TIME_DETERMINERS and k + 1 < n and texts[k + 1] in PERIODS:
            span = (k, k + 1)
        elif t == "on" and k + 1 < n and texts[k + 1] in WEEKDAYS:
            span = (k, k + 1)
        elif t in WEEKDAYS:
            span = (k, k)
        elif t in ("in", "at") and k + 2 < n and texts[k + 1] == "the" and texts[k + 2] in (
                "morning", "afternoon", "evening"):
            span = (k, k + 2)
        elif t == "at" and k + 1 < n and texts[k + 1] == "night":
            span = (k, k + 1)
        elif (t in NUMBERS or t.isdigit()) and k + 2 < n and texts[k + 1] in PERIODS_PLURAL and texts[k + 2] == "ago":
            span = (k, k + 2)
        elif t == "long" and k + 1 < n and texts[k + 1] == "ago":
            span = (k, k + 1)
        if span and all(tokens[i].sentence == tokens[k].sentence for i in range(span[0], span[1] + 1)):
            out.append(span)
            k = span[1] + 1
        else:
            k += 1
    return out


def topic_cue(tokens, sentence: int) -> tuple[int, int, int] | None:
    """(cue first, topic first, topic last) of an explicit topic cue opening ``sentence`` and closed by a clause break
    ("As for my brother, he ..."), else None."""
    same = [t for t in tokens if t.sentence == sentence]
    content = [t for t in same if t.text not in nmm_layer.OPENERS]
    if not content:
        return None
    for cue in TOPIC_CUES:
        words = [t.text for t in content[:len(cue)]]
        if tuple(words) != cue or len(content) <= len(cue):
            continue
        first = content[len(cue)]
        clause = content[0].clause
        topic = [t for t in content[len(cue):] if t.clause == clause]
        rest = [t for t in same if t.clause != clause and t.index > first.index]
        if topic and rest:
            return content[0].index, topic[0].index, topic[-1].index
    return None


# ---- planning -------------------------------------------------------------------------------------------------------------

def _overlaps(u: Unit, lo: int, hi: int) -> bool:
    return u.lo <= hi and u.hi >= lo


def _stable_front(seq: list[int], moving: set[int], after: int = 0) -> list[int]:
    """``seq`` with the ``moving`` items placed (in their order) at position ``after``."""
    head, rest = seq[:after], seq[after:]
    return head + [x for x in rest if x in moving] + [x for x in rest if x not in moving]


def plan(text: str, units, rules: Rules | None = None) -> AslPlan:
    """The ASL-order plan of ``units`` (English order) for ``text`` (module docstring)."""
    rules = rules or Rules()
    units = list(units)
    tokens = nmm_layer.tokenize(text)
    for k, u in enumerate(units):
        if not (0 <= u.lo <= u.hi < max(len(tokens), 1)):
            raise ValueError(f"unit {k} ({u.entry!r}) spans tokens {u.lo}..{u.hi}, outside the text's tokens")
    if not tokens or not units:
        return AslPlan(tuple(range(len(units))), (), (), ())
    scopes = nmm_layer.english_scopes(text)
    conditions = conditional_clauses(tokens, text)
    times = time_phrases(tokens)
    fired: list[Firing] = []
    skipped: list[dict] = []
    spans: list[tuple[str, list[int], str]] = []      # (marker, units, rule); positions resolved at the end
    substitutions: dict[int, str] = {}
    dropped: set[int] = set()
    order: list[int] = []
    sentence_of = lambda u: tokens[u.lo].sentence                                     # noqa: E731
    clause_of = lambda u: tokens[u.lo].clause                                         # noqa: E731
    english_order = sorted(range(len(units)), key=lambda k: (units[k].lo, k))
    for s in sorted({sentence_of(units[k]) for k in english_order}):
        seq = [k for k in english_order if sentence_of(units[k]) == s]
        openers = [k for k in seq if all(tokens[i].text in nmm_layer.OPENERS for i in range(units[k].lo, units[k].hi + 1))]
        lead = 0
        while lead < len(seq) and seq[lead] in openers:
            lead += 1
        # 5. topic cue (NMM only): drop the cue's own units, span the topic
        if rules.topic_cues:
            cue = topic_cue(tokens, s)
            if cue:
                c0, t0, t1 = cue
                cue_units = [k for k in seq if units[k].hi < t0 and units[k].lo >= c0]
                topic_units = [k for k in seq if _overlaps(units[k], t0, t1)]
                if topic_units:
                    dropped.update(cue_units)
                    seq = [k for k in seq if k not in cue_units]
                    spans.append(("topic", topic_units, "topic_cues"))
                    fired.append(Firing("topic_cues", tuple(topic_units), False,
                                        "topic span; cue units dropped: " + ",".join(map(str, cue_units))))
                    lead = 0
                    while lead < len(seq) and seq[lead] in openers:
                        lead += 1
        # 1. condition first
        cond_units: list[int] = []
        for lo, hi, known in [c for c in conditions if tokens[c[0]].sentence == s]:
            mine = [k for k in seq if _overlaps(units[k], lo, hi)]
            if not mine:
                skipped.append(dict(rule="conditional_first", sentence=s, reason="no unit in the condition clause"))
                continue
            if not known:
                skipped.append(dict(rule="conditional_first", sentence=s,
                                    reason="sentence-initial condition with no clause break: its end is unknown"))
                continue
            cond_units += mine
            if rules.conditional_first:
                pos = [seq.index(k) for k in mine]
                if min(pos) > lead:
                    seq = _stable_front(seq, set(mine), lead)
                    fired.append(Firing("conditional_first", tuple(mine), True, "condition moved before its main clause"))
                else:
                    fired.append(Firing("conditional_first", tuple(mine), False, "condition already first"))
            spans.append(("conditional", mine, "conditional_first"))
        # 2. time first, inside each run of the sequence that is all condition or all main clause (its own front)
        if rules.time_first:
            runs: list[list[int]] = []
            for k in seq:
                if runs and (runs[-1][-1] in cond_units) == (k in cond_units):
                    runs[-1].append(k)
                else:
                    runs.append([k])
            new_seq: list[int] = []
            for r in runs:
                t_units = [k for k in r if any(_overlaps(units[k], a, b) for a, b in times)]
                if not t_units:
                    new_seq += r
                    continue
                r_lead = 0
                while r_lead < len(r) and r[r_lead] in openers:
                    r_lead += 1
                moved = _stable_front(r, set(t_units), r_lead)
                did = moved != r
                fired.append(Firing("time_first", tuple(t_units), did,
                                    "time adverbial moved to its clause front" if did else "time adverbial already first"))
                new_seq += moved
            seq = new_seq
        # 3. wh final
        sentence_scopes = [sc for sc in scopes if sc.sentence == s]
        whq = [sc for sc in sentence_scopes if sc.marker == "wh"]
        if whq and rules.wh_final:
            sc = whq[0]
            wh_units = [k for k in seq if any(nmm_layer.wh_word(tokens[i].text)
                                              for i in range(units[k].lo, units[k].hi + 1)) and _overlaps(units[k], sc.lo, sc.hi)]
            # "how many/much": the quantity word travels with "how"
            if wh_units:
                extra = [k for k in seq if k not in wh_units and any(
                    tokens[i].text in ("many", "much", "long", "often", "old", "far") and i - 1 >= 0
                    and tokens[i - 1].text == "how" for i in range(units[k].lo, units[k].hi + 1))]
                wh_units += extra
                wh_units = [k for k in seq if k in wh_units]
                in_scope = [k for k in seq if _overlaps(units[k], sc.lo, sc.hi)]
                if rules.wh_mode == "final":
                    rest = [k for k in in_scope if k not in wh_units]
                    new_scope = rest + wh_units
                    did = new_scope != in_scope
                    detail = "wh-sign moved to the question's end"
                else:
                    new_scope = in_scope + [k for k in wh_units if in_scope[-len(wh_units):] != wh_units]
                    did = new_scope != in_scope
                    detail = "wh-sign copied to the question's end (doubled)"
                start = seq.index(in_scope[0])
                seq = seq[:start] + new_scope + [k for k in seq[start:] if k not in in_scope]
                fired.append(Firing("wh_final", tuple(wh_units), did, detail if did else "wh-sign already last"))
            else:
                skipped.append(dict(rule="wh_final", sentence=s, reason="no unit renders the wh-word"))
        # 4. negation final (off by default)
        neg_scopes = [sc for sc in sentence_scopes if sc.marker == "negation"]
        if rules.negation_final:
            for sc in neg_scopes:
                n_units = [k for k in seq if sc.trigger is not None and _overlaps(units[k], sc.trigger, sc.trigger)]
                # the predicate's clause ends before an embedded clause ("I don't know when he left": KNOW NOT)
                hi = sc.hi
                for i in range((sc.trigger or sc.lo) + 1, sc.hi + 1):
                    if tokens[i].text in EMBEDDED_STARTS or nmm_layer.wh_word(tokens[i].text):
                        hi = i - 1
                        break
                clause_units = [k for k in seq if _overlaps(units[k], sc.lo, hi) and k not in n_units]
                if not n_units or not clause_units:
                    continue
                last = max(seq.index(k) for k in clause_units)
                if max(seq.index(k) for k in n_units) < last:
                    rest = [k for k in seq if k not in n_units]
                    at = rest.index(seq[last]) + 1
                    seq = rest[:at] + n_units + rest[at:]
                    fired.append(Firing("negation_final", tuple(n_units), True, "negation moved to its clause end"))
        # 6. because -> WHY (rhq), lexical
        if rules.because_rhq:
            for k in seq:
                u = units[k]
                nxt = tokens[u.hi + 1].text if u.hi + 1 < len(tokens) and tokens[u.hi + 1].sentence == s else None
                if (u.lo == u.hi and tokens[u.lo].text == "because" and seq.index(k) > lead
                        and nxt is not None and nxt != "of"):
                    substitutions[k] = "why"
                    spans.append(("rhq", [k], "because_rhq"))
                    fired.append(Firing("because_rhq", (k,), False, "because signed as WHY under a rhetorical question"))
        # sentence-level NMMs from the English: negation, wh, yes/no (as nmm_layer.english_scopes)
        for sc in sentence_scopes:
            mine = [k for k in seq if _overlaps(units[k], sc.lo, sc.hi)]
            if not mine:
                continue
            spans.append((sc.marker, mine, "english_scopes"))
        order += seq
    # positions of each span in the new order; a negation span runs from its sign to its clause end in the new order
    positions_of: dict[int, list[int]] = {}
    for p, k in enumerate(order):
        positions_of.setdefault(k, []).append(p)
    out_spans = []
    if rules.nmm_spans:
        for marker, mine, rule in spans:
            pos = sorted(p for k in mine for p in positions_of.get(k, ()))
            if not pos:
                continue
            if marker in ("wh", "yes_no", "conditional", "topic"):
                pos = list(range(pos[0], pos[-1] + 1))
            if marker == "negation":
                clause = {clause_of(units[order[p]]) for p in pos}
                pos = [p for p in range(pos[0], len(order))
                       if clause_of(units[order[p]]) in clause and sentence_of(units[order[p]]) ==
                       sentence_of(units[order[pos[0]]])]
                pos = list(range(pos[0], pos[-1] + 1)) if pos else pos
            out_spans.append(NmmSpan(marker, tuple(pos), tuple(order[p] for p in pos), rule))
    return AslPlan(tuple(order), tuple(out_spans), tuple(fired), tuple(skipped), substitutions,
                   tuple(sorted(dropped)))


# ---- building units ---------------------------------------------------------------------------------------------------

def units_from_rows(rows, words) -> list[Unit]:
    """Units of a selection: ``rows`` (``compositional.selection_details``) and the plan's ``words`` in English order,
    matched as ``nmm_layer.align_words`` matches them."""
    return [Unit(w, lo, hi) for w, (lo, hi) in zip(words, nmm_layer.align_words(rows, words))]


# Demo pseudo-gloss: drop what stage 1 drops (articles, be, do, have, to, of) plus a few more closed-class words, sign
# n't as NOT. Examples and tests only; the real plan comes from the vocabulary match (units_from_rows).
DEMO_DROP = frozenset({"a", "an", "the", "am", "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
                       "have", "has", "had", "to", "of", "will", "would", "shall", "'s", "please"})
_DEMO_NEG = {"can't": "CAN'T", "won't": "NOT", "don't": "NOT", "doesn't": "NOT", "didn't": "NOT", "isn't": "NOT",
             "aren't": "NOT", "wasn't": "NOT", "weren't": "NOT", "haven't": "NOT-YET", "hasn't": "NOT-YET",
             "wouldn't": "NOT", "shouldn't": "SHOULD NOT", "couldn't": "CAN'T"}
_DEMO_PRONOUN = {"i": "IX-1", "me": "IX-1", "my": "POSS-1", "you": "IX-2", "your": "POSS-2", "he": "IX-3",
                 "she": "IX-3", "him": "IX-3", "her": "IX-3", "it": "IX-3", "they": "IX-3pl", "them": "IX-3pl",
                 "we": "IX-1pl", "us": "IX-1pl", "our": "POSS-1pl", "his": "POSS-3", "their": "POSS-3pl"}


def demo_units(text: str) -> list[Unit]:
    """A pseudo-gloss plan of ``text``: one unit per kept token (``DEMO_DROP`` dropped; contractions and pronouns
    glossed). For examples and tests only."""
    out = []
    for t in nmm_layer.tokenize(text):
        w = t.text
        if w in _DEMO_NEG:
            for part in _DEMO_NEG[w].split():
                out.append(Unit(part, t.index, t.index))
            continue
        base = w.split("'")[0]
        if w in DEMO_DROP or (base in ("i", "you", "we", "they", "he", "she", "it", "that", "there", "what", "who",
                                       "where") and w != base):
            if w != base and base not in DEMO_DROP:
                out.append(Unit(_DEMO_PRONOUN.get(base, base.upper()), t.index, t.index))
            continue
        out.append(Unit(_DEMO_PRONOUN.get(w, w.upper()), t.index, t.index))
    return out


def gloss_line(plan_: AslPlan, units) -> str:
    """The new order as a gloss line with the NMM spans as bracketed tiers, e.g. ``[cond: IF RAIN] IX-1 STAY HOME``."""
    entries = plan_.entries(units)
    opens: dict[int, list[str]] = {}
    closes: dict[int, int] = {}
    for sp in sorted(plan_.spans, key=lambda s: (s.positions[0], -len(s.positions))):
        opens.setdefault(sp.positions[0], []).append(sp.marker)
        closes[sp.positions[-1]] = closes.get(sp.positions[-1], 0) + 1
    parts = []
    for p, e in enumerate(entries):
        pre = "".join(f"[{m}: " for m in opens.get(p, []))
        parts.append(pre + e.upper() + "]" * closes.get(p, 0))
    return " ".join(parts)
