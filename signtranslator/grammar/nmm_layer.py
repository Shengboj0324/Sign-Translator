"""A deterministic non-manual marker (NMM) layer applied after composition: negation, wh- and yes/no questions.

The composed sentence carries the words' own faces and heads but no sentence grammar. This layer adds three markers,
each read from the English by fixed rules, scoped to words of the composition's plan, and drawn on the face and head
channels only. Nothing is learned and nothing is sampled: the same text, plan and state give the same output.

**Markers** (``english_scopes``):

* **negation**: a trigger token (``NEGATION_WORDS``, or any token ending in ``n't``: can't, won't, don't, ...) starts
  a scope that runs to the end of its clause. The headshake spreads over the negated predicate (Neidle et al. 1996;
  Pfau: without manual NOT it must cover the VP), so the scope is the trigger and what follows it, not the subject
  before it. A clause ends at ``, ; : . ? !``, before a subordinator or ``but`` (``CLAUSE_BREAK_WORDS``), and before
  ``and``/``or`` followed by a subject pronoun (a new clause: "I don't smoke and I don't drink"). Contracted forms
  count ("Nobody's perfect"). Not triggers: a negation word inside a fixed phrase (``IDIOMS``: "not only", "no
  problem", "never mind", "no doubt", "I can't wait!" / "can't wait to"), and in a question an n't auxiliary that opens
  its clause before a subject ("Isn't it nice?", "You like it, don't you?"): a negative polar or tag question asks for
  agreement and negates nothing, so it gets the yes/no brows and **no headshake** (the yes/no brows would win over
  negation's anyway, ``BROW_PRIORITY``). Drawn as a side-to-side headshake with lowered brows.
* **Questions**: a sentence whose final punctuation holds a ``?`` ("Is it OK?!"). A question opening with "why don't
  you/we" is a suggestion (``SUGGESTIONS``) and gets no marker at all.
* **wh**: a question that holds a wh-word (``WH_WORDS``) and does not open with an auxiliary (after
  discourse openers): "Do you know where it is?" asks yes or no. Scope: the whole question (the wh-furrow spreads
  over its clause). Drawn as furrowed brows.
* **yes_no**: any other question. Scope: the whole question, except that a final clause opening with an auxiliary
  after an earlier clause is a tag or afterthought question and is the scope alone ("I'm not sure, are you?": the
  negation covers *not sure*, the brows *are you*). Drawn as raised brows and a slight forward head tilt.

A topic marker is not drawn: English has no reliable surface trigger for an ASL topic (left dislocation, "as for",
fronted objects are rare and ambiguous), and How2Sign's English does not mark them.

**Scope to plan words** (``plan_scopes``): the tokens are ``compositional.normalise``'s, so they line up with the
selection's rows (``compositional.selection_details``); a kept row's tokens name its plan word. A marker covers every
plan word whose tokens meet its scope. A negation whose scope holds no kept word (its predicate was dropped) takes the
nearest kept word after the trigger in the same sentence, else the nearest before it; a question with no kept word is
not drawn. Each case is recorded.

**Frames** (``frame_markers``): the plan's frame labels (``composition_v2.frame_labels``: core k, bridge, lead/trail)
give each covered word its core frames; the marker spans the first covered core's first frame to the last covered
core's last frame. Brows ramp in before that span and out after it over ``BROW_RAMP_SECONDS`` (raised cosine); the
headshake starts ``shake_onset_seconds`` from the first covered core (measured; negative is before), runs to the span's
end and lasts at least ``shake_min_seconds`` plus a half cycle (lengthened forward, then backward, inside the clip).

**Kinematics** (``KINEMATICS``) are measured on real How2Sign train signing (``scripts/measure_nmm_kinematics.py``,
``reports/nmm_kinematics.json``; signer groups c02 and c04 only: c00 is held out and c01, c03, c05 are the validation
signers whose rows sit in How2Sign's train CSV), by the same channels the
renderer draws: MediaPipe blendshape coefficients (``browDown*``, ``browInnerUp``, ``browOuterUp*``) and
``head_rotation``. Each brow delta is the median displacement of marker sentences' brows from their recording
session's control sentences, in raw coefficient units; for negation, inside the sentence's own headshakes minus the
same inside control sentences' headshakes (a turning head alone moves MediaPipe's brow readings); for questions, the
whole clip. A coefficient whose 95% interval holds 0 is not moved. The headshake's shape is not specific to negation:
control sentences' headshakes are nearly as wide and as fast; negated sentences only shake more often. The headshake's peak-to-peak yaw and frequency are
the medians of the headshakes detected (``grammar_motion.nmm.oscillation_spans``) in negated sentences; the yes/no tilt
is their pitch displacement. The measured brow deltas are small (MediaPipe reads How2Sign brows weakly), so drawn at
these values the brows barely move: a stronger brow is a rater-arm question, not a default.

**What changes in the state** (``apply_nmm``): the ``face`` coefficients of the brow units (``BROW_COEFFICIENTS``) and
``head_rotation``, on their valid frames only. The headshake is a yaw rotation and the tilt a pitch rotation, both
about the camera's axes, left-multiplied onto the stored head rotation; the result is put back in 6D form. The clock,
every other channel, validity, observation and confidence are unchanged, and a text with no marker returns the input
state object itself. The added head motion is a smooth 1.2 Hz sinusoid under a raised-cosine envelope, far below the
renderer's 6 Hz shake band, so the head-shake calming (``avatar_render.motion_filter.FILTER_V1``) keeps it and it adds
no jitter.

**The renderer's face baseline.** ``render_avatar.py`` subtracts each coefficient's clip median by default, which
erases a marker covering more than half the clip (a whole question). ``brow_baseline`` returns the composed face's own
medians before the layer, and ``render_avatar.py --face-baseline-file`` takes them, so the frames outside the markers
render as they did and the markers render as drawn.

Research only: no Deaf signer has judged these markers. They are a rule-based draft for a rater arm
(``reports/nmm_layer.md``), not validated ASL.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import re

import numpy as np

# ---- kinematics (measured; reports/nmm_kinematics.json) ---------------------------------------------------------------

#: The layer's parameters: ``kinematics_from_measurement(reports/nmm_kinematics.json)`` (a test holds them equal). Brow
#: deltas are raw MediaPipe coefficient units; pitch in ``grammar_motion.nmm.head_angles_deg``'s degrees (negative: chin down).
KINEMATICS = dict(
    version="nmm-layer-v2",            # v2: signer groups c02/c04 only, control-subtracted negation brows, revised triggers
    shake_peak_to_peak_deg=12.058,     # negated sentences' headshakes: median 12.06 deg, 95% 11.71-12.49 (1,564 shakes)
    shake_frequency_hz=1.2,            # median 1.20 Hz, 95% 1.20-1.26 (controls: 10.95 deg at 1.14 Hz: not negation-specific)
    shake_onset_seconds=-0.0863,       # proxy: -0.09 s, 95% -0.21 to 0.01 (control null -0.44, -0.60 to -0.27)
    shake_min_seconds=0.75,            # first-to-last extremum duration, 25th percentile (median 0.96 s)
    brow=dict(
        negation=dict(browDownLeft=0.0041, browDownRight=0.0046, browInnerUp=-0.0018, browOuterUpLeft=-0.012,
                      browOuterUpRight=-0.0217),
        wh=dict(browDownLeft=0.007, browDownRight=0.0053, browInnerUp=-0.0038, browOuterUpLeft=-0.0238,
                browOuterUpRight=-0.0466),
        yes_no=dict(browDownLeft=-0.0042, browDownRight=-0.0024, browInnerUp=0.0145, browOuterUpLeft=0.0378,
                    browOuterUpRight=0.0599)),
    tilt_pitch_deg=dict(yes_no=-1.5137),
)
BROW_RAMP_SECONDS = .2                 # anticipatory brow onset (Schlenker & Lamberton: 0.2-0.3 s before the sign)
BROW_COEFFICIENTS = ("browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight")
#: brow coefficients each marker may move: all five, each by its own measured displacement (one whose interval holds 0
#: is not moved; ``kinematics_from_measurement``)
MARKER_BROWS = {m: BROW_COEFFICIENTS for m in ("negation", "wh", "yes_no")}
#: compositing order of brows where markers overlap: a later marker is drawn over an earlier one
BROW_PRIORITY = ("negation", "wh", "yes_no")
MARKERS = ("negation", "wh", "yes_no")

# ---- English triggers ------------------------------------------------------------------------------------------------

NEGATION_WORDS = frozenset({"not", "never", "no", "none", "nothing", "nobody", "cannot"})
WH_WORDS = frozenset({"who", "whom", "whose", "what", "where", "when", "why", "how", "which"})
AUXILIARIES = frozenset({"do", "does", "did", "is", "are", "was", "were", "am", "can", "could", "will", "would",
                         "should", "shall", "have", "has", "had", "may", "might", "must"})
OPENERS = frozenset({"so", "and", "but", "now", "okay", "ok", "well", "then", "also", "or", "alright", "right", "um",
                     "uh", "oh", "yes", "yeah", "first", "next"})
CLAUSE_PUNCTUATION = frozenset(",;:.?!")
SENTENCE_END = frozenset(".?!")
CLAUSE_BREAK_WORDS = frozenset({"but", "because", "although", "though", "while", "whereas", "unless", "until", "since",
                                "so", "if"})
COORDINATORS = frozenset({"and", "or"})
SUBJECT_PRONOUNS = frozenset({"i", "you", "he", "she", "it", "we", "they"})

#: Fixed phrases whose negation word negates no predicate: (tokens, the tokens that may follow; None: any). "can't wait"
#: is eagerness only before the clause's end or "to" ("I can't wait to see you"); before anything else it negates
#: ("I can't wait for the bus any longer").
END = "<end>"
IDIOMS = (
    (("not", "only"), None), (("no", "problem"), None), (("no", "problems"), None), (("no", "worries"), None),
    (("never", "mind"), None), (("no", "doubt"), None), (("can't", "wait"), frozenset({END, "to"})),
)
#: A question opening (after discourse openers) with one of these is a suggestion: no marker at all.
SUGGESTIONS = (("why", "don't", "you"), ("why", "don't", "we"))
#: Subjects after which a clause-initial n't auxiliary asks rather than negates ("Isn't it nice?", "..., don't you?").
QUESTION_SUBJECTS = SUBJECT_PRONOUNS | frozenset({"that", "this", "there", "these", "those"})

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")      # compositional._TOKEN
_APOSTROPHES = ("’", "‘", "ʼ", "â\u0080\u0099", "`")  # compositional._APOSTROPHES


def is_negation_trigger(token: str) -> bool:
    """A negation word, contracted forms included (nobody's, nothing's), or any n't contraction."""
    return token in NEGATION_WORDS or token.split("'")[0] in NEGATION_WORDS or token.endswith("n't")


def is_auxiliary(token: str) -> bool:
    """An auxiliary, its negative contraction included (don't, can't, isn't, ...)."""
    return token in AUXILIARIES or (token.endswith("n't") and token != "n't")


@dataclass(frozen=True)
class Token:
    text: str
    index: int
    sentence: int
    clause: int


def _lowered(text: str) -> str:
    lowered = (text or "").lower()
    for a in _APOSTROPHES:
        lowered = lowered.replace(a, "'")
    return lowered


def _marks(gap: str, final: bool) -> str:
    """The punctuation of the text between two tokens that separates them: only marks followed by white space (or the
    text's end), so "it?s" (an encoding's apostrophe) and "3,000" separate nothing."""
    gap = gap + " " if final else gap
    return "".join(c for k, c in enumerate(gap) if c in CLAUSE_PUNCTUATION and any(x.isspace() for x in gap[k + 1:]))


def tokenize(text: str) -> list[Token]:
    """``compositional.normalise``'s tokens, each with its sentence and clause (module docstring)."""
    lowered = _lowered(text)
    matches = list(_TOKEN.finditer(lowered))
    out, sentence, clause = [], 0, 0
    for i, m in enumerate(matches):
        if i:
            marks = _marks(lowered[matches[i - 1].end():m.start()], False)
            if any(c in SENTENCE_END for c in marks):
                sentence += 1
                clause += 1
            elif marks:
                clause += 1
            elif m.group() in CLAUSE_BREAK_WORDS:
                clause += 1
            elif (m.group() in COORDINATORS and i + 1 < len(matches)
                  and matches[i + 1].group() in SUBJECT_PRONOUNS):
                clause += 1
        out.append(Token(m.group(), i, sentence, clause))
    return out


def sentence_ends(text: str) -> dict[int, str]:
    """{sentence index: its final punctuation mark ('' if none)} of ``tokenize``'s sentences."""
    lowered = _lowered(text)
    matches = list(_TOKEN.finditer(lowered))
    ends, sentence = {}, 0
    for i, m in enumerate(matches):
        last = i + 1 == len(matches)
        marks = [c for c in _marks(lowered[m.end():] if last else lowered[m.end():matches[i + 1].start()], last)
                 if c in SENTENCE_END]
        if marks or last:              # a question whatever else ends it ("Is it OK?!", "Really!?")
            ends[sentence] = "?" if "?" in marks else marks[-1] if marks else ""
            sentence += 1
    return ends


def wh_word(token: str) -> bool:
    """A wh-word, contracted forms included (where's, what'll, who's)."""
    return token.split("'")[0] in WH_WORDS


@dataclass(frozen=True)
class Scope:
    """One marker over English tokens ``lo..hi`` (inclusive); ``trigger``: the token that started it (negation)."""
    marker: str
    lo: int
    hi: int
    sentence: int
    trigger: int | None = None


def idiom_tokens(tokens) -> set[int]:
    """Indices of tokens inside a fixed phrase of ``IDIOMS`` (within one clause)."""
    out = set()
    for k in range(len(tokens)):
        for phrase, follow in IDIOMS:
            n = len(phrase)
            window = tokens[k:k + n]
            if len(window) < n or tuple(t.text for t in window) != phrase or len({t.clause for t in window}) > 1:
                continue
            nxt = tokens[k + n] if k + n < len(tokens) and tokens[k + n].clause == window[-1].clause else None
            if follow is None or (nxt is None and END in follow) or (nxt is not None and nxt.text in follow):
                out.update(t.index for t in window)
    return out


def _content(tokens):
    return [t for t in tokens if t.text not in OPENERS]


def question_auxiliaries(mine) -> set[int]:
    """In a question, n't auxiliaries that open their clause before a subject: they ask, not negate."""
    out = set()
    for c in sorted({t.clause for t in mine}):
        clause = _content([t for t in mine if t.clause == c])
        if len(clause) >= 2 and clause[0].text.endswith("n't") and clause[1].text in QUESTION_SUBJECTS:
            out.add(clause[0].index)
    return out


def english_scopes(text: str) -> list[Scope]:
    """Every marker of ``text`` with its token scope, in order of start (module docstring)."""
    tokens = tokenize(text)
    if not tokens:
        return []
    ends = sentence_ends(text)
    idioms = idiom_tokens(tokens)
    out: list[Scope] = []
    for s in sorted({t.sentence for t in tokens}):
        mine = [t for t in tokens if t.sentence == s]
        question = ends.get(s) == "?"
        content = _content(mine)
        if question and any(tuple(t.text for t in content[:len(p)]) == p for p in SUGGESTIONS):
            continue                                  # "Why don't you sit down?": a suggestion
        asking = question_auxiliaries(mine) if question else set()
        lo, hi = mine[0].index, mine[-1].index
        negations = []
        for t in mine:
            if is_negation_trigger(t.text) and t.index not in idioms and t.index not in asking:
                end = max(u.index for u in mine if u.clause == t.clause)
                if negations and t.index <= negations[-1][1]:
                    negations[-1] = (negations[-1][0], max(end, negations[-1][1]), negations[-1][2])
                else:
                    negations.append((t.index, end, t.index))
        out += [Scope("negation", a, b, s, trig) for a, b, trig in negations]
        if question:
            aux_first = bool(content) and is_auxiliary(content[0].text)
            wh = any(wh_word(t.text) for t in mine) and not aux_first
            last = _content([t for t in mine if t.clause == mine[-1].clause])
            if not wh and last and last[0].clause != mine[0].clause and is_auxiliary(last[0].text):
                lo = min(t.index for t in mine if t.clause == mine[-1].clause)     # "I'm not sure, are you?": the tag
            out.append(Scope("wh" if wh else "yes_no", lo, hi, s))
    return sorted(out, key=lambda x: (x.lo, MARKERS.index(x.marker)))


# ---- English tokens -> plan words -------------------------------------------------------------------------------------

KEPT = ("exact", "fallback")          # compositional.KEPT


def kept_token_spans(rows) -> list[tuple[str, int, int]]:
    """(entry, first token, last token) of each kept row of a ``selection_details`` list, in English order.

    A row of ``vocabulary_expansion.expanded_selection`` that is a contraction's or number's later part has no tokens
    of its own (``tokens == []``): it takes its source token's span, as ``meaning_trace.plan_from_rows`` does ("don't"
    signed DO NOT: NOT on the token "don't"). Official rows always hold tokens, so their spans are unchanged."""
    out, p, last = [], 0, None
    for r in rows:
        n = len(r["tokens"])
        if n:
            last = (p, p + n - 1)
        elif r["kind"] in KEPT and last is None:
            raise ValueError("a kept row without a source token")
        if r["kind"] in KEPT:
            out.append((r["entry"], *last))
        p += n
    return out


def align_words(rows, words) -> list[tuple[int, int]]:
    """Each plan word's token span: ``words`` (the job's entries, English order) matched in order to the kept rows.

    Raises when the words are not the kept rows in order (another selection, or another sentence's words)."""
    spans = kept_token_spans(rows)
    out, j = [], 0
    for w in words:
        while j < len(spans) and spans[j][0] != w:
            j += 1
        if j == len(spans):
            raise ValueError(f"plan word {w!r} is not a kept word of the sentence in order")
        out.append(spans[j][1:])
        j += 1
    return out


@dataclass(frozen=True)
class PlanScope:
    """A marker over plan words (indices into the job's words, English order); ``placement``: how they were found."""
    marker: str
    words: tuple[int, ...]
    scope: Scope
    placement: str                    # "scope", "nearest_after", "nearest_before"


def plan_scopes(text: str, rows, words) -> tuple[list[PlanScope], list[dict]]:
    """(markers on plan words, unplaced markers) of a sentence whose selection is ``rows`` and plan words ``words``."""
    tokens = tokenize(text)
    if len(rows) and sum(len(r["tokens"]) for r in rows) != len(tokens):
        raise ValueError("the selection's tokens are not this text's tokens")
    spans = align_words(rows, words)
    sentence_of = {t.index: t.sentence for t in tokens}
    placed, unplaced = [], []
    for sc in english_scopes(text):
        inside = tuple(k for k, (a, b) in enumerate(spans) if a <= sc.hi and b >= sc.lo)
        if inside:
            placed.append(PlanScope(sc.marker, inside, sc, "scope"))
            continue
        if sc.marker == "negation":
            same = [k for k, (a, _) in enumerate(spans) if sentence_of.get(a) == sc.sentence]
            after = [k for k in same if spans[k][0] > sc.trigger]
            before = [k for k in same if spans[k][1] < sc.trigger]
            if after:
                placed.append(PlanScope(sc.marker, (after[0],), sc, "nearest_after"))
                continue
            if before:
                placed.append(PlanScope(sc.marker, (before[-1],), sc, "nearest_before"))
                continue
        unplaced.append(dict(marker=sc.marker, lo=sc.lo, hi=sc.hi, reason="no plan word in its sentence"))
    return placed, unplaced


# ---- plan words -> frames ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class FrameMarker:
    """A marker on frames ``start``..``stop - 1`` of the composed state (the covered cores' first to last frame)."""
    marker: str
    start: int
    stop: int
    words: tuple[int, ...]
    placement: str


def frame_markers(scopes, plan: dict, frames: int, order=None) -> list[FrameMarker]:
    """The frame span of each plan scope. ``plan``: the composition's frame plan (``lead``, ``cores``, ``gaps``,
    ``trail``); ``order``: the job word shown at each plan position (None: English order). Raises when the plan does not
    describe ``frames`` frames."""
    from ..generation.composition_v2 import frame_labels
    labels = frame_labels(plan)
    if len(labels) != frames:
        raise ValueError(f"the plan describes {len(labels)} frames, the state has {frames}")
    order = list(range(len(plan["cores"]))) if order is None else list(order)
    if len(order) != len(plan["cores"]):
        raise ValueError("order must name one word per planned core")
    out = []
    for sc in scopes:
        positions = [p for p, w in enumerate(order) if w in sc.words]
        hit = np.flatnonzero(np.isin(labels, positions))
        if not len(hit):
            continue                                  # a core of no frames (truncated): nothing to mark
        out.append(FrameMarker(sc.marker, int(hit[0]), int(hit[-1]) + 1, tuple(sc.words), sc.placement))
    return out


# ---- drawing ----------------------------------------------------------------------------------------------------------

def raised_cosine(x: np.ndarray) -> np.ndarray:
    """0 at x <= 0, 1 at x >= 1, C1-smooth between."""
    x = np.clip(x, 0., 1.)
    return .5 - .5 * np.cos(np.pi * x)


def plateau(t: np.ndarray, a: float, b: float, ramp: float) -> np.ndarray:
    """1 on [a, b], raised-cosine ramps over ``ramp`` seconds before a and after b, 0 beyond."""
    if ramp <= 0:
        return ((t >= a) & (t <= b)).astype(float)
    return np.minimum(raised_cosine((t - (a - ramp)) / ramp), raised_cosine(((b + ramp) - t) / ramp))


def shake_window(a: float, b: float, onset: float, minimum: float, clip: tuple[float, float]) -> tuple[float, float]:
    """The headshake's [start, stop] seconds: from ``onset`` after the marked span's start to its end, at least
    ``minimum`` long (lengthened forward, then backward), inside the clip."""
    lo, hi = clip
    s, e = a + onset, b
    if e - s < minimum:
        e = s + minimum
    e = min(e, hi)
    if e - s < minimum:
        s = e - minimum
    return max(s, lo), e


def shake_yaw(t: np.ndarray, start: float, stop: float, peak_to_peak: float, hz: float) -> np.ndarray:
    """Yaw degrees of one headshake: a sine of ``hz`` from ``start`` with quarter-cycle raised-cosine ramps at both
    ends, so the first extremum already has the full amplitude."""
    if stop <= start:
        return np.zeros_like(t)
    ramp = min(.25 / hz, (stop - start) / 2)
    envelope = plateau(t, start + ramp, stop - ramp, ramp)
    return .5 * peak_to_peak * envelope * np.sin(2 * np.pi * hz * (t - start))


def _rot_y(deg: np.ndarray) -> np.ndarray:
    r = np.radians(deg)
    c, s, z, o = np.cos(r), np.sin(r), np.zeros_like(r), np.ones_like(r)
    return np.stack([np.stack([c, z, s], -1), np.stack([z, o, z], -1), np.stack([-s, z, c], -1)], -2)


def _rot_x(deg: np.ndarray) -> np.ndarray:
    r = np.radians(deg)
    c, s, z, o = np.cos(r), np.sin(r), np.zeros_like(r), np.ones_like(r)
    return np.stack([np.stack([o, z, z], -1), np.stack([z, c, -s], -1), np.stack([z, s, c], -1)], -2)


def head_offsets(yaw_deg: np.ndarray, pitch_deg: np.ndarray) -> np.ndarray:
    """(T, 3, 3) camera-frame rotations adding ``yaw_deg`` to ``grammar_motion.nmm.head_angles_deg``'s yaw and
    ``pitch_deg`` to its pitch (at small angles; pitch first, then yaw)."""
    return _rot_y(yaw_deg) @ _rot_x(-pitch_deg)


def brow_baseline(state) -> dict:
    """{coefficient: median of its clipped [0, 1] values over valid frames} of the brow coefficients, as the renderer's
    clip-median baseline computes them (``avatar_render.retarget.face_weights``): the layer's input face, for
    ``render_avatar.py --face-baseline-file``."""
    face = state.channels["face"]
    labels = list(face.labels)
    out = {}
    for name in BROW_COEFFICIENTS:
        if name in labels and face.valid[:, labels.index(name)].any():
            k = labels.index(name)
            out[name] = float(np.median(np.clip(face.values[face.valid[:, k], k, 0].astype(np.float64), 0., 1.)))
    return out


@dataclass
class Drawn:
    yaw_deg: np.ndarray
    pitch_deg: np.ndarray
    brows: dict = field(default_factory=dict)       # coefficient -> (T,) delta


def draw(markers, t: np.ndarray, kinematics: dict | None = None) -> Drawn:
    """The added yaw, pitch and brow deltas of ``markers`` on the clock ``t`` (module docstring)."""
    k = kinematics or KINEMATICS
    frames = len(t)
    dt = float(np.median(np.diff(t))) if frames > 1 else 1. / 24
    yaw, pitch = np.zeros(frames), np.zeros(frames)
    envelopes = {m: np.zeros(frames) for m in MARKERS}
    clip = (float(t[0]), float(t[-1]))
    windows = []
    for m in markers:
        a, b = float(t[m.start]), float(t[m.stop - 1]) + dt
        envelopes[m.marker] = np.maximum(envelopes[m.marker], plateau(t, a, b, BROW_RAMP_SECONDS))
        if m.marker == "negation" and k["shake_peak_to_peak_deg"]:
            # the measured duration runs first to last extremum; the drawn one adds a quarter cycle at each end
            windows.append(shake_window(a, b, k["shake_onset_seconds"], k["shake_min_seconds"] + .5 / k["shake_frequency_hz"],
                                        clip))
    merged = []
    for s, e in sorted(windows):                      # overlapping headshakes become one, never a doubled amplitude
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(e, merged[-1][1]))
        else:
            merged.append((s, e))
    for s, e in merged:
        yaw += shake_yaw(t, s, e, k["shake_peak_to_peak_deg"], k["shake_frequency_hz"])
    if k["tilt_pitch_deg"].get("yes_no"):
        pitch = k["tilt_pitch_deg"]["yes_no"] * envelopes["yes_no"]
    brows = {}
    for name in BROW_COEFFICIENTS:
        delta = np.zeros(frames)
        for marker in BROW_PRIORITY:                  # "over" compositing: a later marker covers an earlier one
            d = k["brow"][marker].get(name, 0.) if name in MARKER_BROWS[marker] else 0.
            e = envelopes[marker]
            if e.any():
                delta = (1 - e) * delta + e * d
        if delta.any():
            brows[name] = delta
    return Drawn(yaw, pitch, brows)


def apply_drawn(state, drawn: Drawn):
    """(state, counts): ``drawn`` added to the face and head channels on their valid frames only, all else unchanged;
    ``counts`` holds the head frames and the brow values (frame, coefficient) written."""
    from ..generation.motion_metrics import _matrices
    channels = dict(state.channels)
    tag = f"+{KINEMATICS['version']}"
    counts = dict(head_frames=0, brow_values=0)
    if drawn.brows:
        face = state.channels["face"]
        values = face.values.copy()
        labels = list(face.labels)
        for name, delta in drawn.brows.items():
            if name not in labels:
                continue
            j = labels.index(name)
            ok = face.valid[:, j]
            values[ok, j, 0] = np.clip(values[ok, j, 0] + delta[ok], 0., 1.).astype(values.dtype)
            counts["brow_values"] += int((ok & (delta != 0)).sum())
        channels["face"] = replace(face, values=values, source_id=face.source_id + tag)
    if drawn.yaw_deg.any() or drawn.pitch_deg.any():
        head = state.channels["head_rotation"]
        ok = head.valid[:, 0]
        moved = ok & ((drawn.yaw_deg != 0) | (drawn.pitch_deg != 0))
        counts["head_frames"] = int(moved.sum())
        if moved.any():
            values = head.values.copy()
            R = _matrices(head.values[moved, 0].astype(np.float64))
            R = head_offsets(drawn.yaw_deg[moved], drawn.pitch_deg[moved]) @ R
            values[moved, 0] = np.concatenate((R[..., 0], R[..., 1]), -1).astype(values.dtype)
            channels["head_rotation"] = replace(head, values=values, source_id=head.source_id + tag)
    if all(channels[name] is state.channels[name] for name in channels):
        return state, counts
    from ..pose.multichannel import MultichannelMotion
    return MultichannelMotion(state.timestamps, state.clock_id, state.sample_id, channels, state.schema_version), counts


def apply_nmm(state, plan: dict, text: str, rows, words, *, order=None, kinematics: dict | None = None):
    """(state, record): the composed ``state`` of ``text`` (selection ``rows``, plan words ``words``, frame ``plan``,
    shown ``order``) with its non-manual markers drawn. A text with no placed marker returns ``state`` itself."""
    scopes, unplaced = plan_scopes(text, rows, words)
    markers = frame_markers(scopes, plan, len(state.timestamps), order)
    record = dict(version=KINEMATICS["version"], markers=[
        dict(marker=m.marker, words=[words[w] for w in m.words], frames=[m.start, m.stop], placement=m.placement)
        for m in markers], unplaced=unplaced)
    if not markers:
        return state, record
    drawn = draw(markers, np.asarray(state.timestamps, dtype=np.float64), kinematics)
    out, counts = apply_drawn(state, drawn)
    record.update(written=counts, peak_yaw_deg=round(float(np.abs(drawn.yaw_deg).max()), 4),
                  peak_pitch_deg=round(float(np.abs(drawn.pitch_deg).max()), 4),
                  brow_coefficients=sorted(drawn.brows), brow_baseline=brow_baseline(state))
    return out, record


def kinematics_from_measurement(summary: dict) -> dict:
    """The layer's parameters from ``scripts/measure_nmm_kinematics.py``'s summary, by the rule fixed before it ran:

    * headshake peak-to-peak and frequency: the medians over negated sentences' headshakes; minimum length: their
      duration's 25th percentile;
    * onset: the proxy's median for negated sentences if its 95% interval and the control proxy's do not overlap,
      else 0 (the shake starts with the negated sign);
    * each brow coefficient a marker may move (``MARKER_BROWS``): negation from the brows inside negated sentences'
      headshakes minus the brows inside control sentences' headshakes (``negation_in_headshake_minus_control``), wh
      and yes/no from the whole question's clip median; the median if its 95% interval excludes 0, else 0 (not drawn);
    * yes/no pitch: the median displacement if its interval excludes 0, else 0.
    """
    def sure(entry):
        lo, hi = entry["ci95"]
        value = entry.get("median", entry.get("median_deg", entry.get("median_s")))
        return round(float(value), 4) if lo is not None and (lo > 0 or hi < 0) else 0.
    head = summary["headshake"]["negation"]
    onset = summary["onset_proxy"]
    n, c = onset.get("negation"), onset.get("control")
    separated = bool(n and c and None not in n["ci95"] + c["ci95"]
                     and (n["ci95"][1] < c["ci95"][0] or c["ci95"][1] < n["ci95"][0]))
    brows = summary["brow_displacement"]
    source = dict(negation="negation_in_headshake_minus_control", wh="wh", yes_no="yes_no")
    return dict(
        version=KINEMATICS["version"],
        shake_peak_to_peak_deg=round(float(head["peak_to_peak_deg"]["median"]), 4),
        shake_frequency_hz=round(float(head["frequency_hz"]["median"]), 4),
        shake_onset_seconds=round(float(n["median_s"]), 4) if separated else 0.,
        shake_min_seconds=round(float(head["duration_s"]["p5_25_50_75_95"][1]), 4),
        brow={m: {b: sure(brows[source[m]][b]) for b in MARKER_BROWS[m]} for m in MARKERS},
        tilt_pitch_deg=dict(yes_no=sure(summary["pitch_displacement"]["yes_no"])))
