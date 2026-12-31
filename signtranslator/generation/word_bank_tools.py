"""What is built on the continuous-signing word bank (``word_bank``): its validation against gloss-timed signing, and
three utilities. Pure functions over records; nothing here reads a store or a model.

**Validation** (``score_clip``, ``summarise``, ``choose_gate``). On ASLLRP utterances (gloss time alignment, research
only, train and val signers) the segmenter runs on the English translation's candidates, exactly as on How2Sign or
YouTube captions. An emitted span is **correct** when the clip has an annotated sign of the same selector label whose
span overlaps it with IoU >= 0.5 (seconds, half-open). **Precision** = correct / emitted. **Recall** = correct / the
candidate labels that the clip actually signs (a caption word that is never signed cannot be found, and emitting it
is a false positive). Intervals are bootstrapped over clips. ``split_half`` cuts the clips into a dev half and a report
half by a hash of the clip id; ``choose_gate`` picks the gate on dev by a stated rule (default: the highest recall with
precision >= 0.8 over at least 30 emitted spans; ties: higher precision, then the stricter gate) and the report half
is read once at that gate.

**The declared rule** (reports/word_bank_gate_rule.md, which supersedes ``RULE`` for the bank): ``choose_declared`` on
dev (centre containment >= 0.80, other-sentence control ratio <= 1/5, highest recall) and ``void_verdict`` on the
report half (VOID below 0.75 centre containment or above 1/4 control ratio).

**Utilities.**
- ``gloss_timing_stats``: in-context core durations and inter-sign gaps from ASLLRP's annotated gloss timings, per
  gloss and per selector label mapped to vocabulary entries. Durations come from here, never from spotted spans.
- ``duration_stats``: per word, the in-context core length (seconds) and the gaps to the neighbouring banked spans,
  beside the isolated corpora's typical seconds, and the overall join share (gap / (gap + core)) that the composition
  fixes at 38%.
- ``exemplar_index``: up to five continuous instances per word, spread over signers, never from an evaluation signer
  (How2Sign c00, c01, c03, c05: raises) or a listed target clip.
- ``bank_material``: the material of a "real continuous words stitched" sentence, shaped exactly like
  ``scripts/round15_stage2.oracle_material``'s (``parts_from_pieces`` of one piece per word), so the composition's own
  ``render_form`` renders it under the same plan as the isolated-word oracle (``scripts/word_bank.py stitched``).
"""
from __future__ import annotations

import hashlib
import math
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .word_bank import EVALUATION_SIGNERS, SignerRefused, span_iou, validate_record

IOU = .5

# ---- validation -----------------------------------------------------------------------------------------------------


def split_half(clip_id: str) -> str:
    """``dev`` or ``report``, fixed by the clip id's hash (independent of any score)."""
    return "dev" if int(hashlib.sha256(f"word-bank-split|{clip_id}".encode()).hexdigest()[:8], 16) % 2 == 0 else "report"


def score_clip(emitted: Sequence[tuple[str, float, float]], truth: Sequence[tuple[str, float, float]],
               candidate_labels: Iterable[str], *, iou: float = IOU) -> list[dict]:
    """One row per candidate label of a clip: ``present`` (the clip signs it), ``emitted`` (the segmenter placed it),
    ``correct`` (placed on a sign of that label with IoU >= ``iou``), the best IoU and ``centre_hit`` (the placed span holds
the centre of a sign of that label: report-only, a looser localisation read). ``emitted`` and ``truth`` hold
    (label, start s, stop s); an emitted label must be a candidate, and at most once."""
    cands = list(dict.fromkeys(candidate_labels))
    placed: dict[str, tuple[float, float]] = {}
    for label, a, b in emitted:
        if label not in cands:
            raise ValueError(f"{label} was emitted but is not a candidate")
        if label in placed:
            raise ValueError(f"{label} was emitted twice")
        placed[label] = (a, b)
    rows = []
    for label in cands:
        spans = [(a, b) for lab, a, b in truth if lab == label]
        best = max((span_iou(placed[label], s) for s in spans), default=0.) if label in placed else None
        centre = bool(label in placed and any(placed[label][0] <= (a + b) / 2 < placed[label][1] for a, b in spans))
        rows.append(dict(label=label, present=bool(spans), emitted=label in placed,
                         correct=bool(label in placed and spans and best >= iou), iou=best, centre_hit=centre))
    return rows


Z95 = 1.959963984540054


def wilson(k: int, n: int, z: float = Z95) -> list[float] | None:
    """The Wilson score interval of ``k`` successes in ``n`` trials (None without trials)."""
    if n <= 0:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(c - h, 0.), 4), round(min(c + h, 1.), 4)]


def _ratio(num: np.ndarray, den: np.ndarray) -> float | None:
    d = float(den.sum())
    return float(num.sum()) / d if d else None


def summarise(clip_rows: Sequence[Sequence[dict]], *, boot: int = 1000, seed: int = 0) -> dict:
    """Precision and recall over clips (each clip a ``score_clip`` list), with 95% bootstrap intervals over clips."""
    c = np.array([sum(r["correct"] for r in rows) for rows in clip_rows], dtype=float)
    e = np.array([sum(r["emitted"] for r in rows) for rows in clip_rows], dtype=float)
    p = np.array([sum(r["present"] for r in rows) for rows in clip_rows], dtype=float)
    k = np.array([len(rows) for rows in clip_rows], dtype=float)
    hits = int(sum(r.get("centre_hit", False) for rows in clip_rows for r in rows))
    out = dict(clips=len(clip_rows), candidates=int(k.sum()), present=int(p.sum()), emitted=int(e.sum()),
               correct=int(c.sum()), precision=_ratio(c, e), recall=_ratio(c, p),
               precision_centre=hits / e.sum() if e.sum() else None, centre_hits=hits,
               precision_centre_ci95=wilson(hits, int(e.sum())),
               emitted_absent=int(sum(r["emitted"] and not r["present"] for rows in clip_rows for r in rows)),
               emitted_mislocated=int(sum(r["emitted"] and r["present"] and not r["correct"]
                                          for rows in clip_rows for r in rows)))
    if boot and len(clip_rows):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(clip_rows), (boot, len(clip_rows)))
        for name, num, den in (("precision", c, e), ("recall", c, p)):
            vals = [v for v in (_ratio(num[i], den[i]) for i in idx) if v is not None]
            out[f"{name}_ci95"] = ([round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]
                                   if vals else None)
    for name in ("precision", "recall", "precision_centre"):
        if out[name] is not None:
            out[name] = round(out[name], 4)
    return out


def per_word(clip_rows: Sequence[Sequence[dict]], *, min_present: int = 1) -> dict:
    """{label: {present, emitted, correct, precision, recall}} pooled over clips, labels present at least
    ``min_present`` times or emitted at least once."""
    acc: dict[str, list[int]] = {}
    for rows in clip_rows:
        for r in rows:
            a = acc.setdefault(r["label"], [0, 0, 0])
            a[0] += r["present"]; a[1] += r["emitted"]; a[2] += r["correct"]
    return {lab: dict(present=p, emitted=e, correct=c, precision=round(c / e, 4) if e else None,
                      recall=round(c / p, 4) if p else None)
            for lab, (p, e, c) in sorted(acc.items()) if p >= min_present or e}


RULE = dict(min_precision=.8, min_emitted=30)


def choose_gate(table: Sequence[Mapping], *, min_precision: float = RULE["min_precision"],
                min_emitted: int = RULE["min_emitted"]) -> Mapping | None:
    """The row of ``table`` (each with ``gate`` {min_score, min_margin, min_loc_margin}, ``precision``, ``recall``,
    ``emitted``) the rule picks: precision >= ``min_precision`` over >= ``min_emitted`` emitted spans, the highest
    recall; ties: higher precision, then the stricter gate (higher score, margin, location floors), then the smaller
    length penalty. None when no row qualifies."""
    def strict(g):
        loc = g.get("min_loc_margin")
        return (g["min_score"], g["min_margin"], -math.inf if loc is None else loc, -(g.get("length_penalty") or 0.))
    ok = [r for r in table if r["precision"] is not None and r["precision"] >= min_precision
          and r["emitted"] >= min_emitted]
    if not ok:
        return None
    return max(ok, key=lambda r: (r["recall"] or 0., r["precision"], strict(r["gate"])))


#: The amendment (reports/word_bank_bank_rule.md, 2026-12-22T20:52:36Z): per-corpus void at merge.
BANK_RULE = dict(max_control_ratio=.25)
BANK_RULE_SHA256 = "81d383acf1f972accb37881654806d3840f17dfa5e41940b59c7804709707dcf"
#: Each judged corpus: the spotted corpus whose control is read, and the corpora its void excludes.
BANK_GROUPS = {"how2sign": ("how2sign-video-estimate-v1", ("how2sign-video-estimate-v1", "how2sign-two-view-text-v1")),
               "youtube": ("youtube-asl-v1", ("youtube-asl-v1",))}


def corpus_verdicts(counts: Mapping[str, float], *, max_control_ratio: float = BANK_RULE["max_control_ratio"]) -> dict:
    """The amendment's per-corpus verdicts from a bank run's counts (``<corpus>:records``, ``:candidates``,
    ``:null_emitted``, ``:null_candidates``): own rate, control rate, control ratio, and void when the ratio is above
    ``max_control_ratio`` or undefined. A group with no clip in the run is ``absent`` (and void)."""
    out = {}
    for group, (corpus, excludes) in BANK_GROUPS.items():
        g = lambda k: float(counts.get(f"{corpus}:{k}", 0))          # noqa: E731
        own = g("records") / g("candidates") if g("candidates") else None
        ctl = g("null_emitted") / g("null_candidates") if g("null_candidates") else None
        ratio = None if not own or ctl is None else ctl / own
        out[group] = dict(corpus=corpus, excludes=list(excludes), clips=int(g("clips")), own_rate=own,
                          control_rate=ctl, control_ratio=ratio, absent=not g("clips"),
                          void=ratio is None or ratio > max_control_ratio)
    return out


#: The declared rule (reports/word_bank_gate_rule.md, 2026-12-22T19:50:29Z): dev choice and report-half void floors.
DECLARED_RULE = dict(min_centre=.80, max_control_ratio=.2, min_emitted=30, void_min_centre=.75, void_max_control_ratio=.25)
DECLARED_RULE_SHA256 = "55c5d772a576e071905c4a813893f9827c243ef898743f5cdcceb22540d12ac3"


def rates(own: Mapping, control: Mapping) -> dict:
    """Own rate (emitted / candidate words), control rate (the other-sentence control's) and their ratio, from two
    ``summarise`` results."""
    own_rate = own["emitted"] / own["candidates"] if own["candidates"] else None
    control_rate = control["emitted"] / control["candidates"] if control["candidates"] else None
    ratio = None if not own_rate or control_rate is None else control_rate / own_rate
    return dict(own_rate=own_rate, control_rate=control_rate, control_ratio=ratio)


def choose_declared(table: Sequence[Mapping], *, min_centre: float = DECLARED_RULE["min_centre"],
                    max_control_ratio: float = DECLARED_RULE["max_control_ratio"],
                    min_emitted: int = DECLARED_RULE["min_emitted"]) -> Mapping | None:
    """The declared rule's dev choice: rows (``gate``, ``recall``, ``precision_centre``, ``control_ratio``,
    ``emitted``) with centre containment >= ``min_centre``, control ratio <= ``max_control_ratio`` and >=
    ``min_emitted`` spans; the highest recall; ties: higher centre containment, then the stricter gate, then the
    smaller length penalty. None when no row qualifies."""
    def strict(g):
        loc = g.get("min_loc_margin")
        return (g["min_score"], g["min_margin"], -math.inf if loc is None else loc, -(g.get("length_penalty") or 0.))
    ok = [r for r in table if r["precision_centre"] is not None and r["precision_centre"] >= min_centre
          and r["control_ratio"] is not None and r["control_ratio"] <= max_control_ratio
          and r["emitted"] >= min_emitted]
    if not ok:
        return None
    return max(ok, key=lambda r: (r["recall"] or 0., r["precision_centre"], strict(r["gate"])))


def void_verdict(report: Mapping, *, min_centre: float = DECLARED_RULE["void_min_centre"],
                 max_control_ratio: float = DECLARED_RULE["void_max_control_ratio"]) -> dict:
    """The report half's verdict: VOID when centre containment < ``min_centre`` or the control ratio >
    ``max_control_ratio`` (or either is undefined)."""
    centre, ratio = report.get("precision_centre"), report.get("control_ratio")
    reasons = []
    if centre is None or centre < min_centre:
        reasons.append(f"centre containment {centre} < {min_centre}")
    if ratio is None or ratio > max_control_ratio:
        reasons.append(f"control ratio {ratio} > {max_control_ratio}")
    return dict(void=bool(reasons), reasons=reasons)


# ---- durations in context -------------------------------------------------------------------------------------------

def _q(values) -> dict | None:
    v = np.asarray(values, dtype=float)
    if not len(v):
        return None
    return dict(n=int(len(v)), median=round(float(np.median(v)), 4), p25=round(float(np.percentile(v, 25)), 4),
                p75=round(float(np.percentile(v, 75)), 4))


def neighbour_gaps(records: Sequence[Mapping]) -> list[dict]:
    """Each record with its core seconds and the gap (seconds) to the previous and next banked span of its clip (same
    corpus, clip and path; None at a clip's ends). A gap spans unbanked words too, so it bounds a join from above."""
    by_clip: dict = {}
    for r in records:
        by_clip.setdefault((r["corpus"], r["clip_id"], r["path"]), []).append(r)
    out = []
    for rs in by_clip.values():
        rs = sorted(rs, key=lambda r: r["start_frame"])
        for k, r in enumerate(rs):
            fps = float(r["fps"])
            prev = (r["start_frame"] - rs[k - 1]["end_frame"] - 1) / fps if k else None
            nxt = (rs[k + 1]["start_frame"] - r["end_frame"] - 1) / fps if k + 1 < len(rs) else None
            if (prev is not None and prev < 0) or (nxt is not None and nxt < 0):
                raise ValueError(f"{r['clip_id']}: overlapping spans")
            out.append(dict(r, core_seconds=(r["end_frame"] - r["start_frame"] + 1) / fps, gap_before=prev,
                            gap_after=nxt))
    return out


def duration_stats(records: Sequence[Mapping], isolated_seconds: Mapping[str, float] | None = None, *,
                   min_n: int = 3) -> dict:
    """Per word (``min_n`` instances or more): core seconds and neighbour gaps (``neighbour_gaps``), the isolated
    corpora's typical seconds (the whole trimmed isolated clip, rest included: not a sign core) and the ratio
    ``in_context_core_over_isolated_clip``; overall: the same pooled, and the join share
    gap / (gap + core) over adjacent banked pairs (the composition fixes 38%)."""
    rows = neighbour_gaps(records)
    words: dict[str, list[dict]] = {}
    for r in rows:
        words.setdefault(r["word"], []).append(r)
    per = {}
    for w, rs in sorted(words.items()):
        if len(rs) < min_n:
            continue
        core = _q([r["core_seconds"] for r in rs])
        iso = None if isolated_seconds is None else isolated_seconds.get(w)
        per[w] = dict(core=core, gap_before=_q([r["gap_before"] for r in rs if r["gap_before"] is not None]),
                      gap_after=_q([r["gap_after"] for r in rs if r["gap_after"] is not None]),
                      isolated_seconds=None if iso is None else round(float(iso), 4),
                      in_context_core_over_isolated_clip=None if not iso else round(core["median"] / float(iso), 4))
    pairs = [(r["gap_after"], r["core_seconds"]) for r in rows if r["gap_after"] is not None]
    shares = [g / (g + c) for g, c in pairs if g + c > 0]
    ratios = [v["in_context_core_over_isolated_clip"] for v in per.values()
              if v["in_context_core_over_isolated_clip"] is not None]
    overall = dict(records=len(rows), words=len(words), words_reported=len(per),
                   core=_q([r["core_seconds"] for r in rows]),
                   gap=_q([r["gap_after"] for r in rows if r["gap_after"] is not None]),
                   join_share=_q(shares),
                   in_context_core_over_isolated_clip=_q(ratios))
    return dict(words=per, overall=overall, min_n=min_n)


# ---- durations from gloss timings (ASLLRP) -------------------------------------------------------------------------

def gloss_timing_stats(utterances: Sequence[Mapping], *, label_entries: Mapping[str, Sequence[str]] | None = None,
                       isolated_seconds: Mapping[str, float] | None = None, min_n: int = 3) -> dict:
    """In-context durations from annotated gloss timings (not from spotted spans). ``utterances``: ``{"fps", "signs":
    [(gloss, label or None, start frame, end frame)]}`` (inclusive frames, the annotation's own rate). Per sign: core
    seconds (end - start + 1) / fps, and the gap to the previous and next annotated sign of its utterance (start of
    the next - end - 1, in seconds; negative when annotations overlap, kept as measured). Pooled per Sign Bank gloss,
    per selector label (with ``label_entries``: the vocabulary entries that map to it, their isolated typical seconds
    (the whole trimmed isolated clip, not its sign core) and ``in_context_core_over_isolated_clip``, an annotated core
    against a whole clip, below 1 by construction), and overall with the join share gap / (gap + core) over adjacent pairs."""
    by_gloss: dict[str, list] = {}
    by_label: dict[str, list] = {}
    cores, gaps, shares = [], [], []
    for u in utterances:
        fps = float(u["fps"])
        if not 10. <= fps <= 120.:
            raise ValueError(f"implausible annotation rate {fps}")
        signs = sorted(u["signs"], key=lambda x: (x[2], x[3]))
        for k, (gloss, label, a, b) in enumerate(signs):
            if b < a:
                raise ValueError(f"{gloss}: reversed span {a}..{b}")
            core = (b - a + 1) / fps
            before = (a - signs[k - 1][3] - 1) / fps if k else None
            after = (signs[k + 1][2] - b - 1) / fps if k + 1 < len(signs) else None
            row = (core, before, after)
            cores.append(core)
            if after is not None:
                gaps.append(after)
                if after + core > 0:
                    shares.append(max(after, 0.) / (max(after, 0.) + core))
            by_gloss.setdefault(gloss, []).append(row)
            if label:
                by_label.setdefault(label, []).append(row)

    def pool(rows):
        return dict(n=len(rows), core=_q([r[0] for r in rows]), gap_before=_q([r[1] for r in rows if r[1] is not None]),
                    gap_after=_q([r[2] for r in rows if r[2] is not None]))
    labels = {}
    for lab, rows in sorted(by_label.items()):
        if len(rows) < min_n:
            continue
        out = pool(rows)
        entries = list((label_entries or {}).get(lab, ()))
        out["entries"] = entries
        if isolated_seconds is not None and entries:
            iso = {e: round(float(isolated_seconds[e]), 4) for e in entries if e in isolated_seconds}
            out["isolated_seconds"] = iso
            if iso:
                out["in_context_core_over_isolated_clip"] = round(
                    out["core"]["median"] / float(np.median(list(iso.values()))), 4)
        labels[lab] = out
    return dict(min_n=min_n, utterances=len(utterances),
                overall=dict(signs=len(cores), core=_q(cores), gap=_q(gaps), join_share=_q(shares),
                             overlapping_pairs=int(sum(g < 0 for g in gaps))),
                labels=labels, glosses={g: pool(r) for g, r in sorted(by_gloss.items()) if len(r) >= min_n})


def label_entries(vocab: Iterable[str], labels) -> dict[str, list[str]]:
    """{selector label: the vocabulary entries whose label it is} (``word_bank.entry_label``)."""
    from .word_bank import entry_label
    labels = set(labels)
    out: dict[str, list[str]] = {}
    for e in sorted(vocab):
        lab = entry_label(e, labels)
        if lab and lab != "I":
            out.setdefault(lab, []).append(e)
    return out


# ---- exemplars ------------------------------------------------------------------------------------------------------

def exemplar_index(records: Iterable[Mapping], *, per_word: int = 5, exclude_signers=EVALUATION_SIGNERS,
                   exclude_clips: Iterable[str] = (), exclude_caption_shas: Iterable[str] = (),
                   min_score: float | None = None, counts: dict | None = None) -> dict[str, list[dict]]:
    """{word: up to ``per_word`` records}: within a word, signers take turns (each signer's best first, signers in
    order of their best), best score first within a signer (ties: margin, clip, frame). A record from an evaluation
    signer raises (it should never have been banked); ``exclude_clips`` (a target sentence's own clip) and records
    whose ``caption_sha`` is in ``exclude_caption_shas`` (evaluation texts) are skipped and counted in ``counts``."""
    excluded, shas = set(exclude_clips), set(exclude_caption_shas)
    counts = {} if counts is None else counts
    for k in ("excluded_clip", "excluded_caption", "below_score"):
        counts.setdefault(k, 0)
    by_word: dict[str, dict[str, list[dict]]] = {}
    for r in records:
        r = validate_record(r)
        if r["signer"] in exclude_signers:
            raise SignerRefused(f"{r['clip_id']}: signer {r['signer']} is an evaluation signer")
        why = ("excluded_clip" if r["clip_id"] in excluded else "excluded_caption" if r["caption_sha"] in shas else
               "below_score" if min_score is not None and r["score"] < min_score else None)
        if why:
            counts[why] += 1
            continue
        by_word.setdefault(r["word"], {}).setdefault(r["signer"], []).append(r)
    key = lambda r: (-r["score"], -r["margin"], r["clip_id"], r["start_frame"], r["path"])   # noqa: E731
    out = {}
    for w, signers in sorted(by_word.items()):
        queues = sorted((sorted(rs, key=key) for rs in signers.values()), key=lambda q: key(q[0]))
        picked, depth = [], 0
        while len(picked) < per_word and any(depth < len(q) for q in queues):
            for q in queues:
                if depth < len(q) and len(picked) < per_word:
                    picked.append(q[depth])
            depth += 1
        out[w] = picked
    return out


# ---- "real continuous words stitched" -------------------------------------------------------------------------------

def bank_coverage(words: Sequence[str], exemplars: Mapping[str, Sequence]) -> dict:
    missing = [w for w in words if not exemplars.get(w)]
    return dict(words=len(words), covered=len(words) - len(missing), missing=missing, complete=not missing)


def bank_material(job: Mapping, exemplars: Mapping[str, Sequence[Mapping]], load: Callable[[Mapping], object], *,
                  pick: int = 0, context_frames: int = 0, core_seconds: Mapping[str, float] | None = None) -> dict:
    """The material of one sentence from bank instances, in ``oracle_material``'s shape: ``{"mode": "oracle_stage2",
    "parts", "segments", "pieces"}``. Word k's piece is exemplar ``pick`` (mod the word's count) of
    ``exemplars[word]``: its clip (``load(record)``: the state at the record's fps, its hash checked by the loader) cut
    to the span with ``context_frames`` either side, the core ``lo``..``hi`` the span itself. With no context the
    render's lead-in and return hold the span's first and last frames (no neighbouring word leaks in). A word with no
    instance raises ``KeyError``: diagnostics keep only fully covered sentences (``bank_coverage``).
    ``core_seconds`` ({label: seconds}, the median in-context core from ASLLRP's gloss timings): spotted boundaries are
    off, so a listed label's core is the span's centre frame +/- half that core (at least one frame, within the clip),
    reason ``bank_centre``; an unlisted label keeps the spotted span."""
    from .compositional import parts_from_pieces, take_frames
    pieces, rows = [], []
    for w in job["words"]:
        pool = exemplars.get(w)
        if not pool:
            raise KeyError(f"no bank instance of {w!r}")
        rec = validate_record(pool[pick % len(pool)])
        state = load(rec)
        T = len(state.timestamps)
        if rec["end_frame"] >= T:
            raise ValueError(f"{rec['clip_id']}: span ends at {rec['end_frame']}, the clip has {T} frames")
        lo, hi, reason = rec["start_frame"], rec["end_frame"], "bank"
        if core_seconds and rec["label"] in core_seconds:
            n = max(int(round(float(core_seconds[rec["label"]]) * float(rec["fps"]))), 1)
            centre = (lo + hi) // 2
            lo = min(max(centre - (n - 1) // 2, 0), max(T - n, 0))
            hi, reason = min(lo + n - 1, T - 1), "bank_centre"
        a = max(lo - context_frames, 0)
        b = min(hi + context_frames, T - 1)
        cut = take_frames(state, np.arange(a, b + 1))
        piece = dict(state=cut, lo=lo - a, hi=hi - a, side=None, whole=False, reason=reason)
        pieces.append(piece)
        rows.append(dict(word=w, frames=len(cut.timestamps), sign=rec["clip_id"], corpus=rec["corpus"],
                         path=rec["path"], signer=rec["signer"], lo=piece["lo"], hi=piece["hi"], reason=reason,
                         start_frame=rec["start_frame"], end_frame=rec["end_frame"], score=rec["score"]))
    return dict(mode="oracle_stage2", parts=parts_from_pieces(pieces), segments=rows, pieces=pieces)


__all__ = ["Z95", "wilson", "BANK_RULE", "BANK_RULE_SHA256", "BANK_GROUPS", "corpus_verdicts", "IOU", "split_half", "score_clip", "summarise", "per_word", "RULE", "choose_gate", "DECLARED_RULE",
           "DECLARED_RULE_SHA256", "rates", "choose_declared", "void_verdict", "gloss_timing_stats", "label_entries",
           "neighbour_gaps",
           "duration_stats", "exemplar_index", "bank_coverage", "bank_material"]
