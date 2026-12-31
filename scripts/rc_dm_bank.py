"""Candidate v7 (opt-in, DRAFT): RC0 candidate v6 plus B, the DailyMoth news word bank fill (``reports/dm_news_bank_build.md``). Used by
``scripts/rc_translate.py`` only when the configuration holds ``dm_bank`` (``configs/rc0/candidate_v7_dm.json``, alias
``rc0-candidate-v7-dm``); ``rc0`` and every other configuration never import this module.

**Words.** Candidate v6's plan (R+P+L, exactly as ``rc_translate.plan_text`` and ``lmiss_form`` give it), then the news bank fill:
``dm_bank.bank_fill(rows, text, index["table"])``: ``popsign_vocab.fill_popsign(..., via="dm-bank", prefix="dm:")``, which acts only on
tokens v6 leaves unmatched, after L, under L's guards (names, modal spans, fixed phrases, ambiguous forms), and never unsigns a token,
with a token inside one of the bank's own fixed phrases (``dm_bank.FILL_PHRASES``: "at least", "pronounced dead", ...) left unfilled. A filled row's entry is
``dm:<lemma>``, an exemplar of the bank (``dm_bank.bank_entry``: the word-cache state format, ``state_key``/``state_sha256``, the clip's
seconds and its core fraction).

**Timing and composition.** The bank's entries join the read views (``rc_translate.read_views``) as admitted entries do: their seconds
in the vocabulary, their core fractions in ``fractions.entries`` (so the sign-fitted core is the spotted span plus the core margin). The
frames are T*'s rule (``meaning_pack_read.form_frames`` at ``tstar``) on the filled words, checked first to give candidate v6's own frames on
v6's words. The state is ``meaning_pack_read.compose_at``'s, then FL0.1 by the wrist freeze read's engine (``engine.compose_variant``),
exactly as candidate v6 composes; the finger filter follows in ``translate``. A sentence the fill does not change is candidate v6's,
bit for bit (the record says so).

**Draws.** Candidate v7 composes the audited medoid (draw 0) in every draw: the declared read (``scripts/dm_v7_read.py``, ``MEDOID``) and this entry point alike.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.append(p)

from signtranslator.data import dailymoth as D  # noqa: E402
from signtranslator.generation import dm_bank as B  # noqa: E402


from signtranslator.data.dm_bank_source import BANK_PREFIX  # noqa: E402

LICENCE = "DailyMoth-70h (Rust et al., ACL 2024), CC BY-NC 4.0: the bank and every configuration using it are non-commercial only"


def load_index(raw: bytes, sha256: str | None) -> dict:
    """The bank index, refused unless its bytes are the pinned ones and every entry is a valid bank entry."""
    if not sha256 or hashlib.sha256(raw).hexdigest() != sha256:
        raise SystemExit("the news bank index is not the pinned one (DM_INDEX_SHA256, or --dm-bank-sha256 for an unswitched run)")
    index = json.loads(raw)
    if index.get("kind") != "dm-news-bank-index" or index.get("bank_version") != B.BANK_VERSION or index.get("prefix") != B.PREFIX:
        raise SystemExit("not a news bank index")
    for e in index["entries"].values():
        B.validate_entry(e)
    if any(not v or k != k.lower() for k, v in index["table"].items()):
        raise SystemExit("the bank's fill table is malformed")
    if set(index["table"].values()) - {e["lemma"] for e in index["entries"].values()}:
        raise SystemExit("the bank's fill table names a lemma without an entry")
    return index


def views(bundle: dict, index: dict, draw: int = 0) -> tuple[dict, dict]:
    """(b, res): ``rc_translate.read_views`` with the bank's entries as admitted entries: the entry's typical seconds (the median spotted
    core plus the pads) in the vocabulary, draw ``draw``'s exemplar's own core fraction in ``fractions.entries`` (it cuts that clip). A bank entry that collides with an existing entry is refused."""
    import rc_translate as rc
    b, res = rc.read_views(bundle)
    return add_views(b, res, index, draw)


def add_views(b: dict, res: dict, index: dict, draw: int = 0) -> tuple[dict, dict]:
    """``views`` on given read views (the declared read's engine builds its own): the bank's entries added as admitted entries."""
    dm = {e: B.draw_instance(x, draw) for e, x in index["entries"].items()}
    clash = set(dm) & (set(res["vocab"]) | set(b["fractions"]["entries"]))
    if clash:
        raise SystemExit(f"bank entries collide with the vocabulary: {sorted(clash)[:3]}")
    res = dict(res, vocab=dict(res["vocab"], **{e: float(index["entries"][e]["seconds"]) for e in dm}))   # typical: median core
    b = dict(b, fractions=dict(b["fractions"], entries=dict(b["fractions"]["entries"], **{e: tuple(x["fraction"]) for e, x in dm.items()})))
    return b, res


def dm_form(bundle: dict, text: str, plan: dict, lm: dict, index: dict, draw: int = 0) -> dict:
    """Candidate v7's words and frames for one sentence (module docstring). ``plan``/``lm``: candidate v6's (``plan_text``,
    ``lmiss_form``)."""
    import meaning_pack_read as MPR
    import round15_stage2 as r2
    from signtranslator.generation import compositional_grammar as cg
    from signtranslator.generation import vocabulary_expansion as VE
    rows = B.bank_fill(plan["selection"], text, index["table"])
    filled = [r for r in rows if r.get("via") == B.VIA]
    words, groups = VE.words_and_groups(rows)
    base = dict(rule="dm_bank.bank_fill (popsign_vocab.fill_popsign via dm-bank, FILL_PHRASES left unfilled)", changed=bool(filled), words=list(words), base_words=list(lm["words"]),
                base_frames=lm["frames"], filled=[{k: r[k] for k in ("tokens", "entry", "kind", "source", "form", "gloss")} for r in filled])
    if not filled:
        if list(words) != list(lm["words"]):
            raise SystemExit("the bank fill changed the words without filling a row")
        return dict(base, frames=lm["frames"])
    if any(g is not None for g in groups):
        raise SystemExit("a spelled word in candidate v7: fingerspelling is off")
    old = [r.get("entry") for r in plan["selection"]]
    new = [r.get("entry") for r in rows]
    if any(o is not None and o != n for o, n in zip(old, new)) or len(old) != len(new):
        raise SystemExit("the bank fill unsigned or changed a planned sign: refused")
    b, res = views(bundle, index, draw)
    gr = float(cg.gap_ratio(b["model"]["timing"]))
    official = MPR.timing_record(text, res, b, "tstar")["official"]
    if official["frames"] != lm["official_frames"]:
        raise SystemExit("the official frames under the bank's views are not candidate v6's")

    def frames_of(ws):
        weights = [float(x) for x in r2.plan_words(list(ws), b["plan_model"], res["vocab"])["weights"]]
        cores = MPR.sign_cores(ws, b, res)
        return MPR.form_frames(official, ws, [None] * len(ws), weights, gr, cores, timing="tstar"), weights, cores
    v6, _, _ = frames_of(lm["words"])
    if v6["frames"] != lm["frames"]:
        raise SystemExit("T*'s rule under the bank's views does not give candidate v6's frames on v6's words: refused")
    fr, weights, cores = frames_of(words)
    return dict(base, frames=fr["frames"], vt_frames=fr["vt_frames"], weights=weights, sign_cores=cores, added_frames=fr["frames"] - lm["frames"],
                floor_needs=MPR.floor_list(cores, [None] * len(words)))


def exemplar_states(index: dict, entries, load_state, draw: int = 0) -> tuple[dict, dict]:
    """({entry: state}, {entry: word row}) of the bank entries a sentence uses: draw ``draw``'s exemplar, by key and SHA-256."""
    states, rows = {}, {}
    for e in sorted(set(entries)):
        x = B.draw_instance(index["entries"][e], draw)
        D.guard_key(x["state_key"])                         # never a DailyMoth mirror key
        if not x["state_key"].startswith(BANK_PREFIX + "/"):
            raise SystemExit(f"{e}: its exemplar is not under the bank's prefix")
        states[e] = load_state(x["state_key"], x["state_sha256"])
        rows[e] = dict(source="dm-bank", cache=f"{B.BANK_VERSION} draw {draw}", state_key=x["state_key"], state_sha256=x["state_sha256"],
                       seed=None, index=int(draw) % len(index["entries"][e]["instances"]), score=None, scorer=None, label=None)
    return states, rows


#: The generator's channel layouts (labels, coordinate frame, units, convention), as every word-cache state of W14b carries them (30 of
#: 30 cached states of dev draw 221 checked identical, 2026-12-31). The exemplars are conformed to this fixed template, so the result
#: does not depend on which generator states a sentence holds (none, for a sentence whose v6 has no word); ``layout_misses`` checks a
#: generator state against it.
GENERATOR_LAYOUT = {
    'root_translation': (('torso_anchor',),
        'two-view-session-world-y-up-metres', 'm', 'body-space-anthropometric-scale-v1'),
    'body': (('Pelvis', 'Chest', 'LeftUpperArm', 'LeftForearm', 'RightUpperArm', 'RightForearm', 'LeftThigh', 'LeftShin', 'RightThigh', 'RightShin', 'LeftHand', 'RightHand'),
        'two-view-triangulated-camera1-y-up', 'unitless', 'sapiens-two-view-swing-ik-y-up-v1'),
    'left_hand': (('LeftHandThumb1', 'LeftHandThumb2', 'LeftHandThumb3', 'LeftHandIndex1', 'LeftHandIndex2', 'LeftHandIndex3', 'LeftHandMiddle1', 'LeftHandMiddle2', 'LeftHandMiddle3', 'LeftHandRing1', 'LeftHandRing2', 'LeftHandRing3', 'LeftHandPinky1', 'LeftHandPinky2', 'LeftHandPinky3'),
        'two-view-triangulated-camera1-y-up', 'unitless', 'sapiens-two-view-swing-ik-y-up-v1'),
    'right_hand': (('RightHandThumb1', 'RightHandThumb2', 'RightHandThumb3', 'RightHandIndex1', 'RightHandIndex2', 'RightHandIndex3', 'RightHandMiddle1', 'RightHandMiddle2', 'RightHandMiddle3', 'RightHandRing1', 'RightHandRing2', 'RightHandRing3', 'RightHandPinky1', 'RightHandPinky2', 'RightHandPinky3'),
        'two-view-triangulated-camera1-y-up', 'unitless', 'sapiens-two-view-swing-ik-y-up-v1'),
    'head_rotation': (('Head',),
        'mediapipe-face-geometry-roi-camera-v1', 'unitless', 'mediapipe-tasks-swing-ik-y-up-v1'),
    'head_translation': (('cyclopean_eye',),
        'two-view-session-world-y-up-metres', 'm', 'body-space-anthropometric-scale-v1'),
    'face': (('_neutral', 'browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight', 'eyeBlinkLeft', 'eyeBlinkRight', 'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight', 'eyeLookUpLeft', 'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight', 'jawForward', 'jawLeft', 'jawOpen', 'jawRight', 'mouthClose', 'mouthDimpleLeft', 'mouthDimpleRight', 'mouthFrownLeft', 'mouthFrownRight', 'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthPressLeft', 'mouthPressRight', 'mouthPucker', 'mouthRight', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper', 'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft', 'mouthStretchRight', 'mouthUpperUpLeft', 'mouthUpperUpRight', 'noseSneerLeft', 'noseSneerRight'),
        'mediapipe-face-blendshape-basis', 'unitless', 'mediapipe-tasks-swing-ik-y-up-v1'),
    'left_gaze': (('LeftEye',),
        'mediapipe-face-geometry-roi-camera-v1', 'unitless', 'gaze-blendshape-calibrated-mpiifacegaze-v1'),
    'right_gaze': (('RightEye',),
        'mediapipe-face-geometry-roi-camera-v1', 'unitless', 'gaze-blendshape-calibrated-mpiifacegaze-v1'),
    'blink': (('eyeBlinkLeft', 'eyeBlinkRight'),
        'mediapipe-eyeBlink-as-eyelid-closure', 'unitless', 'mediapipe-tasks-swing-ik-y-up-v1'),
    'contact': (('contact-unavailable',),
        'not-estimated', 'unitless', 'sapiens-two-view-swing-ik-y-up-v1'),
}


def layout_misses(state) -> list[str]:
    """Where ``state``'s channel layouts differ from ``GENERATOR_LAYOUT``."""
    out = [f"{n}: missing" for n in GENERATOR_LAYOUT if n not in state.channels]
    for n, c in state.channels.items():
        want = GENERATOR_LAYOUT.get(n)
        if want is None or (tuple(c.labels), c.coordinate_frame, c.units, c.convention) != want:
            out.append(f"{n}: not the generator's layout")
    return out


def layout_template(state):
    """``state`` relabelled to ``GENERATOR_LAYOUT`` (its values unused): the fixed template ``conform`` reads."""
    from dataclasses import replace
    channels = {}
    for n, (labels, frame, units, convention) in GENERATOR_LAYOUT.items():
        c = state.channels[n]
        if len(labels) != c.values.shape[1]:
            raise ValueError(f"{n}: {c.values.shape[1]} elements, the generator's layout has {len(labels)}")
        channels[n] = replace(c, labels=labels, coordinate_frame=frame, units=units, convention=convention)
    return replace(state, channels=channels)


def conform_exemplars(exemplars: dict) -> dict:
    """The bank's exemplars in the generator's channel layouts (``data.layout_adapter.conform`` against the fixed
    ``GENERATOR_LAYOUT``: the declared bridge between the MediaPipe monocular and the Sapiens two-view swing-IK layouts): an unavailable
    channel (root and head translation, gaze, contact) becomes the absent payload; the body and hand rotations keep their values under
    the generator's frame and convention names; then ``hold_fill``. The same in the declared read and in ``rc_translate``."""
    from signtranslator.data.layout_adapter import conform
    return {e: hold_fill(conform(st, layout_template(st))) for e, st in exemplars.items()}


HOLD_FILL = "dm-bank exemplar: a joint's frames lost by the monocular tracker held at its nearest tracked frame"


def hold_fill(state):
    """An exemplar ready to join the generator's clips: its clock from 0 (the generator's clips start at 0), and on every rotation
    channel each joint that is tracked on some frames but not all has its untracked frames **held at its nearest tracked frame**: valid,
    not observed, the nearest frame's confidence, the channel's inference method naming the hold. A monocular clip can lose a joint for a
    few frames; FL0.1's freeze copies a margin frame's arm and finger values onto frames that stay valid
    (``wrist_composition.freeze_margin_clip``), and an untracked frame's zero payload is not a rotation. A joint tracked on no frame stays
    untracked (its zero payload, invalid wherever it is copied)."""
    from dataclasses import replace
    import numpy as np
    from signtranslator.pose.multichannel import CHANNELS
    channels = {}
    for name, c in state.channels.items():
        if CHANNELS[name][0] != "rotation_6d_columns" or c.valid.all() or not c.valid.any():
            channels[name] = c
            continue
        values, valid, conf = c.values.copy(), c.valid.copy(), c.confidence.copy()
        T = len(values)
        held = False
        for j in range(valid.shape[1]):
            ok = np.flatnonzero(c.valid[:, j])
            if len(ok) == 0 or len(ok) == T:
                continue
            nearest = ok[np.abs(np.arange(T)[:, None] - ok[None, :]).argmin(1)]
            values[:, j], conf[:, j], valid[:, j] = values[nearest, j], conf[nearest, j], True
            held = True
        if not held:
            channels[name] = c
            continue
        method = HOLD_FILL if not c.inference_method else f"{c.inference_method}; {HOLD_FILL}"
        channels[name] = replace(c, values=values, valid=valid, confidence=conf, observed=c.observed & c.valid, inference_method=method)
    t = np.asarray(state.timestamps, dtype=np.float64)
    return replace(state, timestamps=t - t[0], channels=channels)

def compose(bundle: dict, config: dict, states: dict, form: dict, index: dict, *, sample_id: str, draw: int = 0):
    """(state before the finger filter, frame plan, segments, record) of candidate v7: ``compose_at`` at the form's frames, checked equal to
    the engine's base, then FL0.1 by ``engine.compose_variant``."""
    from functools import partial
    import meaning_pack_read as MPR
    import rc_translate as rc
    import round15_stage2 as r2
    from round20_lib import cached_material
    from signtranslator.generation import wrist_composition as WC
    from signtranslator.generation.compositional import CORE_RULE
    sys.path.insert(0, str(ROOT / "scripts" / "wrist_comp"))
    import engine as ENG
    b, res = views(bundle, index, draw)
    words, frames = form["words"], form["frames"]
    margin = float(config["composition"]["core_margin"])
    variant = config["wrist_freeze"]["variant"]
    if variant != rc.WF_VARIANT:
        raise SystemExit(f"wrist_freeze.variant {variant}: FL0.1 is {rc.WF_VARIANT}")
    base, fp = MPR.compose_at(b, res, states, words, [None] * len(words), frames, margin=margin, sample_id=sample_id)
    eng_base, _ = ENG.compose_variant(b, res, states, words, [None] * len(words), frames, None, margin=margin, sample_id=sample_id)
    if WC.state_digest(eng_base) != WC.state_digest(base):
        raise SystemExit("the wrist freeze engine's base is not compose_at's on the bank's words: refused")
    frozen, rec = ENG.compose_variant(b, res, states, words, [None] * len(words), frames, variant, margin=margin, sample_id=sample_id)
    if rec["frames"] != frames or rec["cores"] != fp["cores"] or len(frozen.timestamps) != frames:
        raise SystemExit("FL0.1's plan is not the bank form's: refused")
    planned = r2.plan_words(list(words), b["plan_model"], res["vocab"])
    job = dict(mode="core_crossfade", words=list(words), generate=planned["generate"], targets=planned["targets"],
               weights=planned["weights"], block="matched")
    material = cached_material(job, states, cores=partial(r2.sign_core, fractions=b["fractions"], margin=margin, tighten=False),
                               rule=dict(CORE_RULE, margin=margin))
    again, full = r2.render_form(material, job, frames / B.FPS, b["model"], timing="sign-fitted", total_fit="pad", sample_id=sample_id)
    if WC.state_digest(again) != WC.state_digest(base):
        raise SystemExit("the bank form's plan does not reproduce compose_at's state: refused")
    frame_plan = dict(frames=frames, cores=[int(x) for x in full["cores"]], gaps=[int(x) for x in full["gaps"]], fit=full["fit"],
                      weights=planned["weights"], weight_sources=planned["weight_sources"])
    return frozen, frame_plan, material["segments"], dict(variant=variant, frozen_frames=int(rec.get("frozen_frames") or 0),
                                                         base_state_sha256=WC.state_digest(base), state_sha256=WC.state_digest(frozen),
                                                         checked_against="meaning_pack_read.compose_at and engine.compose_variant")


__all__ = ["load_index", "views", "dm_form", "exemplar_states", "compose"]
