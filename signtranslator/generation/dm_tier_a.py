"""Tier A of the DailyMoth news word bank: word bank v1's caption-constrained v3d spotting (``signtranslator.generation.word_bank``) with
every defect of the external audit (2026-12-22, section 6) fixed, joined into the bank's assignment (``dm_bank.assign_joint``). numpy only;
the selector's reads arrive as ``word_bank.compact_reads``. v3d (``sign-recognizer-v3d``) is the pipeline selector here and nowhere an
instrument; every instrument run is refused (``word_bank.check_selector_run``).

The four fixes:

1. **Truth table (RIT).** v1's validation read only the ASLLRP continuous CSV, so the RIT sentence utterances (RIT-P02/P03: 137 clips, 35
   detections in v1's report half) were scored against empty truth. ``truth_join`` joins **both** tables (``TABLES``: ASLLRP continuous at
   30000/1001 frames/s, RIT sentences at 60000/1001) keyed by (collection, utterance video stem), case-insensitive headers, and gives every
   utterance one state: ``annotated``, ``no_table``, ``no_row``, ``malformed`` or ``clock_mismatch``. Only ``annotated`` utterances are
   scored; a stem present in two collections raises. Inclusive native frames [a, b] map to half-open seconds [(a - u0)/f, (b - u0 + 1)/f);
   a state up to ``DRIFT`` longer or shorter than its annotated utterance (RIT's ~1%) is mapped proportionally, a larger mismatch is
   ``clock_mismatch``. Hidden signs are dropped and counted.
2. **Window grid at 3-frame signs.** v1's cores (6, 8, 12, 17, 23 frames, hop 2) cannot reach IoU 0.5 on a 3-frame sign. ``GRID`` adds
   3- and 4-frame cores, and every core of at most ``SHORT_FRAMES`` frames steps by one frame (``window_spans``).
3. **Repeats.** v1's location margin compared a window with the best disjoint window of the same label: two genuine equal peaks both
   failed, and a window with no disjoint competitor passed with +inf. ``background_margins`` compares it with the **median** of the
   label's scores over windows disjoint from it (its background), and a window with no disjoint window gets -inf (abstain). After the
   one-span-per-word assignment, ``repeats`` adds further gate-passing, NMS-thinned spans of an already placed word that overlap nothing
   placed (at most ``MAX_REPEATS`` per word, best first), each with its own ``occurrence`` index.
4. **core_seconds.** v1's stitch path never applied the median-centred crop. Every Tier A span here is cropped (``crop_to_core``) to the
   label's in-context median core (ASLLRP gloss timings, ``reports/word_bank_asllrp_durations_v1.json``; else the overall median), centred
   in the window, never longer than the window and at least ``MIN_CORE_FRAMES``; the window is kept beside it.
"""
from __future__ import annotations

import csv
import dataclasses
import io
import math
from pathlib import PurePosixPath
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..data import dailymoth as D
from . import word_bank as wb

FPS = wb.FPS
#: review fix 2: 3- and 4-frame cores (0.125, 0.17 s) beside v1's, stride one frame for cores of at most SHORT_FRAMES frames
GRID = wb.WindowGrid(core_seconds=(.125, .17, .25, .35, .5, .7, .95), pad_seconds=.1, hop_frames=2)
SHORT_FRAMES = 4
MAX_REPEATS = 2
MIN_CORE_FRAMES = 3
OVERALL_CORE_SECONDS = .234            # ASLLRP's in-context lexical core median (train and val signers)
TABLES = {"asllrp-continuous": ("acquisition/2026-10-17-v1/asllrp-dai2-v1/asllrp-continuous/asllrp_sentence_signs_2025_06_28.csv",
                                "9c1641b6b95a6e6c2223c34eb101ed2e83bb1da824e18c7a21791c59b1593e86", 30000 / 1001),
          "rit-sentences": ("acquisition/2026-10-17-v1/asllrp-dai2-v1/rit-sentences/rit_sentence_signs_2025_11_01.csv",
                            "27af833206b85ef02dbe6008173c0b1938504ba05943954f76269380c07fe6fb", 60000 / 1001)}
DRIFT = .03
STATES = ("annotated", "no_table", "no_row", "malformed", "clock_mismatch")
#: the gate grid: word bank v1's, with the location floor extended above 1 (part C review): the median-background margin sits on another
#: scale than v1's best-competitor margin (a clear peak over a -8 background reads about +8)
GATE_GRID = dict(min_score=(-3., -2., -1.5, -1., -.7, -.5, -.3, -.15), min_margin=(-2., -1., -.5, 0., .5, 1., 2.),
                 min_loc_margin=(None, 0., .5, 1., 2., 3., 5., 8.), length_penalty=(0., 1.))


def gate_grid() -> list[wb.Gate]:
    import itertools
    return [wb.Gate(s, m, -math.inf if loc is None else loc, lam) for s, m, loc, lam in
            itertools.product(GATE_GRID["min_score"], GATE_GRID["min_margin"], GATE_GRID["min_loc_margin"], GATE_GRID["length_penalty"])]


def grid_edges(gate: Mapping) -> list[str]:
    """The axes on which a chosen gate sits at the grid's edge (reported: the choice may want a wider grid)."""
    out = []
    for axis in ("min_score", "min_margin", "min_loc_margin", "length_penalty"):
        vals = [v for v in GATE_GRID[axis] if v is not None]
        v = gate.get(axis)
        if v is not None and len(vals) > 1 and v in (min(vals), max(vals)):
            out.append(f"{axis}={'min' if v == min(vals) else 'max'}")
    return out


# ---- fix 2: the window grid -----------------------------------------------------------------------------------------------------------

def window_spans(frames: int, grid: wb.WindowGrid = GRID, short_frames: int = SHORT_FRAMES) -> np.ndarray:
    """(W, 4) windows like ``word_bank.window_spans`` (core lo, hi inclusive; cut [cut_lo, cut_hi) with ``pad_seconds`` context), except
    that a core of at most ``short_frames`` frames steps by one frame. Rows unique and sorted."""
    if frames < 1:
        return np.zeros((0, 4), dtype=np.int64)
    pad = int(round(grid.pad_seconds * grid.fps))
    rows = set()
    for s in grid.core_seconds:
        n = max(int(round(s * grid.fps)), 1)
        if n > frames:
            continue
        hop = 1 if n <= short_frames else max(int(grid.hop_frames), 1)
        starts = list(range(0, frames - n + 1, hop))
        if starts[-1] != frames - n:
            starts.append(frames - n)
        rows.update((a, a + n - 1) for a in starts)
    if not rows:
        rows.add((0, frames - 1))
    out = np.array(sorted(rows), dtype=np.int64)
    return np.column_stack([out, np.maximum(out[:, 0] - pad, 0), np.minimum(out[:, 1] + 1 + pad, frames)])


def best_iou(target_frames: int, frames: int = 200, grid: wb.WindowGrid = GRID, phases: int = 24) -> float:
    """The worst case over sub-frame phases of the best IoU any core of the grid reaches on a sign of ``target_frames`` frames
    (a geometric ceiling, no classifier)."""
    spans = window_spans(frames, grid)
    worst = 1.
    for k in range(phases):
        a = 50 + k / phases
        b = a + target_frames
        lo, hi = spans[:, 0].astype(float), spans[:, 1].astype(float) + 1
        inter = np.clip(np.minimum(hi, b) - np.maximum(lo, a), 0, None)
        worst = min(worst, float((inter / ((hi - lo) + (b - a) - inter)).max()))
    return worst


# ---- fix 3: background location margins and repeats -------------------------------------------------------------------------------

def background_margins(spans: np.ndarray, score: np.ndarray) -> np.ndarray:
    """(W,) each window's score minus the median score of the same label over windows whose cores are disjoint from its core;
    -inf when no window is disjoint (no background: abstain). Two equal, separated peaks both keep a high margin."""
    spans, score = np.asarray(spans), np.asarray(score, dtype=np.float64)
    if not len(score):
        return np.zeros(0)
    dis = wb.disjoint_matrix(spans)
    has = dis.any(axis=1)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(np.where(dis, score[None, :], np.nan), axis=1)
    return np.where(has, score - np.where(has, med, 0.), -np.inf)


@dataclasses.dataclass(frozen=True)
class Spot:
    word: str
    label: str
    lo: int                 # cropped core (inclusive frames at 24 fps)
    hi: int
    win_lo: int             # the selector's window core
    win_hi: int
    score: float
    margin: float
    loc: float
    value: float            # the ranking score (length-penalised score)
    occurrence: int = 0


def candidates(word: str, label: str, spans: np.ndarray, score: np.ndarray, margin: np.ndarray, gate: wb.Gate,
               keep: int = wb.KEEP, loc: np.ndarray | None = None) -> list[wb.Candidate]:
    """``word_bank.word_candidates`` with the background location margin (fix 3; ``loc``: its precomputed value)."""
    return wb.word_candidates(word, label, spans, score, margin, gate, loc=background_margins(spans, score) if loc is None else loc, keep=keep)


def label_reads(compact: Mapping, spans: np.ndarray, label: str, label_index: Mapping[str, int], cache: dict | None = None) -> tuple:
    """(score, margin, background loc) of one label over a clip's windows; gate-independent, so cached per clip when ``cache`` is given."""
    if cache is not None and label in cache:
        return cache[label]
    score, margin = wb.label_reads(compact, label_index[label])
    out = (score, margin, background_margins(spans, score))
    if cache is not None:
        cache[label] = out
    return out


def repeats(chosen: Sequence[wb.Candidate], pool: Sequence[wb.Candidate], max_repeats: int = MAX_REPEATS) -> list[tuple[wb.Candidate, int]]:
    """Further spans of already placed words (fix 3): candidates of a placed word that overlap no placed span, best ranking first, at most
    ``max_repeats`` per word; [(candidate, occurrence index)]."""
    placed = [(c.lo, c.hi) for c in chosen]
    words = {c.word for c in chosen}
    count: dict[str, int] = {}
    out = []
    for c in sorted(pool, key=lambda c: (-c.value, c.lo, c.word)):
        if c.word not in words or count.get(c.word, 0) >= max_repeats:
            continue
        if any(not (c.hi < a or c.lo > b) for a, b in placed):
            continue
        count[c.word] = count.get(c.word, 0) + 1
        placed.append((c.lo, c.hi))
        out.append((c, count[c.word]))
    return out


# ---- fix 4: the core crop ------------------------------------------------------------------------------------------------------------

def core_frames_of(label: str, durations: Mapping | None, fps: float = FPS) -> int:
    """The label's in-context median core in frames (``durations["labels"][label]["core"]["median"]`` when present), else the overall
    median, at least ``MIN_CORE_FRAMES``."""
    secs = None
    if durations:
        row = (durations.get("labels") or {}).get(label) or {}
        core = row.get("core") if isinstance(row, Mapping) else None
        if isinstance(core, Mapping) and core.get("median"):
            secs = float(core["median"])
        if secs is None:
            ov = ((durations.get("overall") or {}).get("core") or {})
            secs = float(ov["median"]) if isinstance(ov, Mapping) and ov.get("median") else None
    secs = OVERALL_CORE_SECONDS if secs is None else secs
    return max(MIN_CORE_FRAMES, int(round(secs * fps)))


def crop_to_core(lo: int, hi: int, core: int) -> tuple[int, int]:
    """The window [lo, hi] cropped to ``core`` frames around its centre (never longer than the window)."""
    n = hi - lo + 1
    if core >= n:
        return int(lo), int(hi)
    a = lo + (n - core) // 2
    return int(a), int(a + core - 1)


# ---- one clip ---------------------------------------------------------------------------------------------------------------------

def segment(compact: Mapping, spans: np.ndarray, cands: Sequence[tuple[str, str]], label_index: Mapping[str, int], gate: wb.Gate, *,
            durations: Mapping | None = None, keep: int = wb.KEEP, exact_words: int = wb.EXACT_WORDS,
            max_repeats: int = MAX_REPEATS, cache: dict | None = None) -> dict:
    """One clip: the gate's candidates of every word (fixes 2-3), word bank v1's exact one-span-per-word assignment, the repeats (fix 3),
    every span cropped to its label's core (fix 4). Returns {spots: [Spot] in time order, method, words_gated}."""
    pool, gated = [], 0
    for word, label in cands:
        score, margin, loc = label_reads(compact, spans, label, label_index, cache)
        cs = candidates(word, label, spans, score, margin, gate, keep=keep, loc=loc)
        gated += bool(cs)
        pool += cs
    chosen, method = wb.assign(pool, exact_words=exact_words)
    wb.check_disjoint([(c.lo, c.hi) for c in chosen])
    extra = repeats(chosen, pool, max_repeats)
    spots = []
    for c, occ in [(c, 0) for c in chosen] + extra:
        lo, hi = crop_to_core(c.lo, c.hi, core_frames_of(c.label, durations))
        spots.append(Spot(c.word, c.label, lo, hi, c.lo, c.hi, c.score, c.margin, c.loc_margin, c.value, occ))
    wb.check_disjoint([(s.win_lo, s.win_hi) for s in spots])
    return dict(spots=sorted(spots, key=lambda s: (s.lo, s.word)), method=method, words_gated=gated)


def tier_a_record(spot: Spot, *, clip: str, item: str, episode: str) -> dict:
    """A Tier A span as ``dm_bank_spot.read_tier_a`` reads it (frames at 24 fps); the clip must be training-safe."""
    D.assert_names_training_safe([clip if clip.endswith(".mp4") else clip + ".mp4"])
    return dict(clip=clip, item=item, episode=episode, word=spot.word, label=spot.label, lo=spot.lo, hi=spot.hi, win_lo=spot.win_lo,
                win_hi=spot.win_hi, score=round(spot.score, 5), margin=round(spot.margin, 5),
                loc=None if not math.isfinite(spot.loc) else round(spot.loc, 5), value=round(spot.value, 5), occurrence=spot.occurrence,
                selector=wb.SELECTOR_RUN)


# ---- fix 1: the truth tables --------------------------------------------------------------------------------------------------------

def field(row: Mapping, name: str) -> str:
    """A column by name, case-insensitively (the collections capitalise their headers differently)."""
    for k, v in row.items():
        if k and k.strip().lower() == name.lower():
            return (v or "").strip()
    return ""


def parse_table(raw: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def truth_join(records: Iterable[Mapping], tables: Mapping[str, tuple[list[dict], float]], to_label, *,
               never_signers: Iterable[str] = ("Ben",), signer_of=None, drift: float = DRIFT) -> tuple[list[dict], dict]:
    """(utterances, counts): every manifest record of a read signer with its state (``STATES``) and, when ``annotated``, its truth
    [(label, start s, stop s)] of visible signs whose gloss maps to exactly one selector label (``to_label(gloss) -> label | None``).
    ``tables``: {collection: (CSV rows, native fps)}; the CSV is tokenised whole first; a never-read signer's rows are then skipped at the join, before any of their fields but the source collection is used. Seconds are measured on the
    state's clock: the annotated utterance's length (u1 - u0 + 1 frames at the native rate) must equal the state's seconds within
    ``drift`` (then mapped proportionally), else ``clock_mismatch``."""
    never = set(never_signers)
    index: dict[tuple[str, str], list[dict]] = {}
    seen_stem: dict[str, str] = {}
    counts: dict[str, int] = {}
    for coll, (rows, _) in tables.items():
        for row in rows:
            src = field(row, "Source collection")
            if signer_of is not None and signer_of(src) in never:
                counts["rows_never_read_signer"] = counts.get("rows_never_read_signer", 0) + 1
                continue
            stem = PurePosixPath(field(row, "Utterance video filename")).stem
            if not stem:
                counts["rows_without_utterance"] = counts.get("rows_without_utterance", 0) + 1
                continue
            if seen_stem.setdefault(stem, coll) != coll:
                raise ValueError(f"utterance {stem} appears in two collections ({seen_stem[stem]}, {coll})")
            index.setdefault((coll, stem), []).append(row)
    out = []
    for r in records:
        coll = r["source"]["collection"]
        stem = PurePosixPath(r["source"]["utterance_video"]).stem
        u = dict(name=r["sign"], collection=coll, episode=r["source"]["source"], state_key=r["continuous"]["state_key"],
                 state_sha256=r["continuous"]["state_sha256"], seconds=float(r["continuous"]["seconds"]), truth=[], hidden=0, unmapped=0)
        if coll not in tables:
            u["state"] = "no_table"
        elif (coll, stem) not in index:
            u["state"] = "no_row"
        else:
            fps = tables[coll][1]
            try:
                rows = index[(coll, stem)]
                u0 = int(field(rows[0], "Start frame of the containing utterance"))
                u1 = int(field(rows[0], "End frame of the containing utterance"))
                spans = []
                for row in rows:
                    if field(row, "Hidden").upper() == "T":
                        u["hidden"] += 1
                        continue
                    a, b = int(field(row, "Start frame of the sign video")), int(field(row, "End frame of the sign video"))
                    if not u0 <= a <= b <= u1:
                        raise ValueError("a sign outside its utterance")
                    lab = to_label(field(row, "Main entry gloss label"))
                    if lab is None:
                        u["unmapped"] += 1
                        continue
                    spans.append((lab, a, b))
            except (ValueError, KeyError):
                u["state"] = "malformed"
            else:
                annotated = (u1 - u0 + 1) / fps
                state_secs = u["seconds"] + 1. / fps         # the state's seconds run first to last frame: add one frame
                ratio = state_secs / annotated if annotated > 0 else math.inf
                if abs(ratio - 1.) > drift:
                    u["state"] = "clock_mismatch"
                else:
                    u["state"] = "annotated"
                    u["truth"] = [(lab, (a - u0) / fps * ratio, (b - u0 + 1) / fps * ratio) for lab, a, b in spans]
        counts[u["state"]] = counts.get(u["state"], 0) + 1
        out.append(u)
    return out, counts


# ---- scoring with repeats ------------------------------------------------------------------------------------------------------------

def score_emissions(emitted: Sequence[tuple[str, float, float]], truth: Sequence[tuple[str, float, float]], candidate_labels: Iterable[str],
                    *, iou: float = .5) -> dict:
    """One clip, repeats allowed: every emission is correct when its IoU with a not-yet-matched truth occurrence of its label is at least
    ``iou`` (greedy by IoU), a centre hit when its centre lies in any occurrence of its label; recall over the candidate labels' truth
    occurrences. Returns counts."""
    cands = set(candidate_labels)
    occ = [(lab, a, b) for lab, a, b in truth if lab in cands]
    pairs = []
    for i, (lab, a, b) in enumerate(emitted):
        if lab not in cands:
            raise ValueError(f"{lab} was emitted but is not a candidate")
        for j, (tl, ta, tb) in enumerate(occ):
            if tl == lab:
                pairs.append((wb.span_iou((a, b), (ta, tb)), i, j))
    used_e, used_t, correct = set(), set(), 0
    for v, i, j in sorted(pairs, reverse=True):
        if v >= iou and i not in used_e and j not in used_t:
            used_e.add(i)
            used_t.add(j)
            correct += 1
    centre = sum(any(tl == lab and ta <= (a + b) / 2 < tb for tl, ta, tb in occ) for lab, a, b in emitted)
    return dict(emitted=len(emitted), correct=correct, centre_hits=int(centre), present=len(occ),
                absent=sum(not any(tl == lab for tl, _, _ in occ) for lab, _, _ in emitted))


def summarise(rows: Sequence[Mapping]) -> dict:
    """Pooled precision at IoU 0.5, centre containment (with its Wilson interval) and recall over clips' ``score_emissions``."""
    from .word_bank_tools import wilson
    e = sum(r["emitted"] for r in rows)
    c = sum(r["correct"] for r in rows)
    h = sum(r["centre_hits"] for r in rows)
    p = sum(r["present"] for r in rows)
    return dict(clips=len(rows), emitted=e, correct=c, centre_hits=h, present=p, absent=sum(r["absent"] for r in rows),
                precision=round(c / e, 4) if e else None, precision_centre=round(h / e, 4) if e else None,
                precision_centre_ci95=wilson(h, e), recall=round(c / p, 4) if p else None)


__all__ = ["FPS", "GRID", "GATE_GRID", "gate_grid", "grid_edges", "SHORT_FRAMES", "MAX_REPEATS", "MIN_CORE_FRAMES", "TABLES", "DRIFT", "STATES", "window_spans", "best_iou",
           "background_margins", "Spot", "candidates", "label_reads", "repeats", "core_frames_of", "crop_to_core", "segment", "tier_a_record", "field",
           "parse_table", "truth_join", "score_emissions", "summarise"]
