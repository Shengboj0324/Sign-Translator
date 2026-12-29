"""The wrist read's composition engine: the meaning pack read's ``compose_at`` (the engine every declared RC0 read composes with) plus
a composition variant, with state reuse keyed on the variant (review B2) and the text-alignment check (review N3). Every wrist script
and the pod job compose through ``compose_variant``; the trim, freeze, lengthening and join timing come from
``signtranslator.generation.wrist_composition`` (one implementation, review N9).

Variants (a dict; None or {} is the base, bit for bit ``meaning_pack_read.compose_at``):
- ``trim``: tau (lead), with optional ``trim_trail``: travel trim of the margin-0.1 windows (``wrist_composition.trim_pieces``);
- ``freeze``: {side: tau}: per-hand margin freeze (``wrist_composition.freeze_pieces``);
- ``final``: factor: phrase-final lengthening of the last sign (``final_lengthening``);
- ``join_v``: v: joins timed by distance on the variant's own rendered motion (``distance_joins``).
The plan is always the base's sign-fitted plan at the form's frames (it depends on the weights only, so the T* floors computed on
the margin-0.1 windows hold for every variant), then lengthened.
"""
from __future__ import annotations

from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

FPS = 24.
VARIANT_KEYS = ("trim", "trim_trail", "freeze", "final", "join_v")


def check_variant(variant: dict | None) -> dict:
    v = dict(variant or {})
    bad = sorted(set(v) - set(VARIANT_KEYS))
    if bad:
        raise ValueError(f"unknown variant keys {bad}")
    if "trim_trail" in v and "trim" not in v:
        raise ValueError("trim_trail needs trim")
    return v


def compose_variant(b: dict, res: dict, states: dict, words, groups, frames: int, variant: dict | None, *, margin: float = .1,
                    sample_id: str):
    """(state, record) of one form: ``meaning_pack_read.compose_at``'s job, cores and sign-fitted plan at exactly ``frames`` frames,
    then the variant. With no variant the state is ``compose_at``'s (tested bit for bit by the callers' checks)."""
    import round15_stage2 as r2
    from round20_lib import cached_material
    from signtranslator.generation import wrist_composition as WC
    from signtranslator.generation.compositional import CORE_RULE, parts_from_pieces, render
    v = check_variant(variant)
    if any(g is not None for g in groups):
        raise ValueError("spelled words are off in RC0 v5")
    planned = r2.plan_words(list(words), b["plan_model"], res["vocab"])
    job = dict(mode="core_crossfade", words=list(words), generate=planned["generate"], targets=planned["targets"],
               weights=planned["weights"], block="matched")
    cores = partial(r2.sign_core, fractions=b["fractions"], margin=margin, tighten=False)
    cores0 = partial(r2.sign_core, fractions=b["fractions"], margin=0., tighten=False)
    material = cached_material(job, states, cores=cores, rule=dict(CORE_RULE, margin=margin))
    plan = r2._fitted(job, range(len(words)), b["model"], frames / FPS)
    if plan["frames"] != frames:
        raise SystemExit(f"planned {plan['frames']} frames, not {frames}")
    rec = dict(variant=v, base_cores=[int(x) for x in plan["cores"]], windows=[(s["lo"], s["hi"]) for s in material["segments"]])
    parts = material["parts"]
    if "trim" in v:
        pieces, cut = WC.trim_pieces(words, states, material["segments"], cores0, float(v["trim"]), v.get("trim_trail"))
        if "freeze" in v:
            pieces = [dict(p, state=WC.freeze_margin_clip(p["state"], p["lo"], p["hi"], *WC.nested_windows(
                p["lo"], p["hi"], cores0(w, states[w])["lo"], cores0(w, states[w])["hi"]), v["freeze"])) for w, p in zip(words, pieces)]
        parts = parts_from_pieces(pieces)
        rec["trimmed_frames"] = cut
        rec["windows"] = [(p["lo"], p["hi"]) for p in pieces]
    elif "freeze" in v:
        parts = parts_from_pieces(WC.freeze_pieces(words, states, material["segments"], cores0, v["freeze"]))
        rec["frozen_frames"] = sum(WC.frozen_margin_frames(states[w], int(s["lo"]), int(s["hi"]), int(cores0(w, states[w])["lo"]),
                                                           int(cores0(w, states[w])["hi"]), v["freeze"])
                                   for w, s in zip(words, material["segments"]))
    if "final" in v:
        plan = WC.final_lengthening(plan, float(v["final"]))
    state = render(parts, plan, sample_id=sample_id)
    if "join_v" in v:
        plan = WC.distance_joins(plan, state, float(v["join_v"]))
        state = render(parts, plan, sample_id=sample_id)
    if len(state.timestamps) != plan["frames"]:
        raise SystemExit("rendered length differs from the plan")
    rec.update(frames=int(plan["frames"]), cores=[int(x) for x in plan["cores"]], gaps=[int(x) for x in plan["gaps"]],
               fit=plan.get("fit"), window_frames=[int(b_ - a + 1) for a, b_ in rec["windows"]])
    return state, rec


class VariantCache:
    """Composed states reused only under ``wrist_composition.variant_key`` (words, groups, frames **and** variant). ``copies`` counts
    reuses; ``digests`` keeps each key's content hash, so a reuse can be audited (a variant arm must never be served the base's state
    unless its content is the base's)."""

    def __init__(self, compose):
        self.compose, self.store, self.copies, self.digests = compose, {}, 0, {}

    def get(self, words, groups, frames, variant, **kw):
        from signtranslator.generation import wrist_composition as WC
        key = WC.variant_key(words, groups, frames, variant)
        if key in self.store:
            self.copies += 1
            return self.store[key]
        out = self.compose(words, groups, frames, variant, **kw)
        self.store[key] = out
        self.digests[key] = WC.state_digest(out[0])
        return out


def check_texts(rows_texts, reader_texts) -> None:
    """The reader's texts (references, derangement source) must be the plan's, sentence by sentence (review N3)."""
    rows_texts, reader_texts = list(rows_texts), list(reader_texts)
    if len(rows_texts) != len(reader_texts):
        raise SystemExit(f"{len(rows_texts)} plan texts against {len(reader_texts)} reader texts")
    bad = [i for i, (a, c) in enumerate(zip(rows_texts, reader_texts)) if a != c]
    if bad:
        raise SystemExit(f"plan and reader texts differ at {len(bad)} sentences (first {bad[0]})")
