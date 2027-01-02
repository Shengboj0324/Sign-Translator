"""Recogniser v2's leg rule (``v2-leg-rule-v1``; clean retrain stage 1c plan, docs/research/clean_retrain_stage1c_plan.md).

Recogniser v2 (``sign-recognizer-v2``) feeds its input's raw unit columns, the body channel's leg joints included,
into a linear layer (``SignRecognizer.forward``). Signing video frames the signer from the waist up, so the legs are
almost never observed in the corpora v2 was trained on and v2 effectively learnt them as neutral; a generator decodes
every element as valid, so v2 receives leg values it never saw and its logits shift arbitrarily. The rule corrects the
instrument, not the motion: wherever v2 reads a state, the four leg elements of the body channel are marked invalid in
v2's own input batch (a copy), so ``diffusion_targets`` gives v2 their neutral value. Nothing else changes: no other
element, channel or frame, and never the state itself, which back-translator v1, the copy and wrist measures, the
face/blink measure and the renderer read as before (the renderer holds the legs at rest anyway:
``avatar_render.retarget.LEG_JOINTS``).

Use ``leg_rule_v2()`` around code that loads v2 through ``validate_sign_recognizer.load_model``: inside it, loading
``sign-recognizer-v2`` returns ``LegRuleRecognizer(model)``; any other recogniser run is returned unchanged.
"""
from __future__ import annotations

import contextlib
from dataclasses import replace

import numpy as np
import torch
from torch import nn

RULE_ID = "v2-leg-rule-v1"
RECOGNISER_RUN = "sign-recognizer-v2"
LEG_ELEMENTS = ("LeftThigh", "LeftShin", "RightThigh", "RightShin")
CHANNEL = "body"


def leg_indices(labels) -> tuple[int, ...]:
    """Positions of the four leg elements among the body channel's element labels; refuses a layout missing any."""
    labels = list(labels)
    missing = [name for name in LEG_ELEMENTS if name not in labels]
    if missing:
        raise ValueError(f"the body channel has no {missing}: the leg rule needs all of {LEG_ELEMENTS}")
    return tuple(labels.index(name) for name in LEG_ELEMENTS)


def apply_to_batch(motion):
    """A copy of ``motion`` (a ``MotionBatch``) whose body-channel leg elements are invalid; the caller's batch, every
    other channel and ``frame_valid`` are untouched (the body channel's other tensors are shared, not copied). Only
    ``valid`` changes: v2 reads its input through ``diffusion_targets``, which puts the neutral value in every invalid
    cell whatever the value tensor holds."""
    body = motion.channels[CHANNEL]
    idx = torch.as_tensor(leg_indices(body.layout.labels), device=body.valid.device)
    valid = body.valid.clone()
    valid[..., idx] = False
    channels = dict(motion.channels)
    channels[CHANNEL] = replace(body, valid=valid)
    return replace(motion, channels=channels)


def apply_to_state(state):
    """A copy of ``state`` (a ``MultichannelMotion``) with the leg elements in the canonical invalid form (valid and
    observed False, value and confidence zero). Tests and audits only: the rule is applied to v2's input batch, never to
    a state another instrument or the renderer reads."""
    body = state.channels[CHANNEL]
    idx = list(leg_indices(body.labels))
    valid, observed = np.array(body.valid, copy=True), np.array(body.observed, copy=True)
    values, confidence = np.array(body.values, copy=True), np.array(body.confidence, copy=True)
    valid[:, idx] = False
    observed[:, idx] = False
    values[:, idx] = 0.
    confidence[:, idx] = 0.
    channels = dict(state.channels)
    channels[CHANNEL] = replace(body, valid=valid, observed=observed, values=values, confidence=confidence)
    return replace(state, channels=channels)


class LegRuleRecognizer(nn.Module):
    """Recogniser v2 reading every batch under the leg rule. ``config`` and ``inner`` are the wrapped model's."""

    rule_id = RULE_ID

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        if isinstance(inner, LegRuleRecognizer):
            raise ValueError("the leg rule is already applied")
        self.inner = inner

    @property
    def config(self):
        return self.inner.config

    def forward(self, motion):
        return self.inner(apply_to_batch(motion))


@contextlib.contextmanager
def leg_rule_v2():
    """Inside: ``validate_sign_recognizer.load_model(store, "sign-recognizer-v2", device)`` returns
    ``(LegRuleRecognizer(model), labels, best)``; other runs load as before. Restores the loader on exit."""
    import validate_sign_recognizer as vsr
    original = vsr.load_model
    if getattr(original, "leg_rule", None) == RULE_ID:
        raise RuntimeError("leg_rule_v2 is already active")

    def load_model(store, run, device):
        model, labels, best = original(store, run, device)
        if run == RECOGNISER_RUN:
            model = LegRuleRecognizer(model).to(device).eval()
        return model, labels, best
    load_model.leg_rule = RULE_ID
    vsr.load_model = load_model
    try:
        yield
    finally:
        vsr.load_model = original


def active() -> bool:
    """Whether ``leg_rule_v2`` is active (for records)."""
    import validate_sign_recognizer as vsr
    return getattr(vsr.load_model, "leg_rule", None) == RULE_ID


__all__ = ["RULE_ID", "RECOGNISER_RUN", "LEG_ELEMENTS", "leg_indices", "apply_to_batch", "apply_to_state",
           "LegRuleRecognizer", "leg_rule_v2", "active"]
