"""A learned transition ("in-betweening") between two word cores, to replace the composition's linear joins.

The composition (``compositional.render``) lays word cores at their planned frames and fills each gap between two
cores with ``compositional.bridge``: a linear blend, on each channel's manifold, from the last frame of core k to the
first frame of core k + 1. This module generates those gap frames instead, from real continuous signing:

- **Inputs:** the last ``context`` frames of word A's core and the first ``context`` frames of word B's core, both as
  rendered (time-scaled to their planned frames), and the gap's length ``n`` (the target duration, in frames).
- **Output:** ``n`` frames in the canonical state format (``pose.multichannel``). The model writes the channels the
  arms and hands live in: body rotations of the upper body (``MODEL_BODY``) and every finger joint of both hands, as
  6D rotation columns, re-orthonormalised (``compositional._gram_schmidt``). Every other channel (face, head, gaze,
  blink, root, contact) keeps the linear bridge, so nothing outside the hands and arms changes.
- **Form:** the network predicts a correction to a baseline path (``TransitionNet``, ``baseline_path``): the linear
  bridge (the crossfade join, default) or the minimum-jerk quintic of ``composition_space.minimum_jerk_bridge``. An
  untrained or zeroed model *is* that join, so the gap always starts from a known join.

Training targets are real continuous signing (How2Sign train): a window of ``n`` real frames with ``context`` real
frames either side. Losses (``transition_loss``): rotation-feature L1, forward-kinematics position L1 of shoulders,
elbows and wrists (``arm_points``, a torch port of ``canonical_skeleton.skeleton_positions``' arm chain), velocity
and acceleration L1 over the gap and its two boundary steps, and two terms tied to the real signer's own statistics
on that window: the log ratio of mean wrist speed (generated over real) and a hinge on mean wrist jerk above the real
window's.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import json

import numpy as np

MODEL_BODY = ("Pelvis", "Chest", "LeftUpperArm", "LeftForearm", "RightUpperArm", "RightForearm", "LeftHand", "RightHand")
HAND_JOINTS = 15
JOINTS = len(MODEL_BODY) + 2 * HAND_JOINTS          # 38 rotations, 6 values each
FEATURES = 6 * JOINTS
ARM_CHAIN = ("Pelvis", "Chest", "LeftUpperArm", "LeftForearm", "RightUpperArm", "RightForearm")
FPS = 24.

# canonical_skeleton's nominal geometry (metres), used by the torch arm chain
_LENGTH = {"UpperArm": .28, "Forearm": .25}
_CHEST_HEIGHT, _SHOULDER_HALF = .45, .18
_REST = {"LeftUpperArm": (1., 0., 0.), "LeftForearm": (1., 0., 0.), "RightUpperArm": (-1., 0., 0.),
         "RightForearm": (-1., 0., 0.)}


# ---- state <-> features --------------------------------------------------------------------------------------------

def state_features(state) -> tuple[np.ndarray, np.ndarray]:
    """((T, JOINTS, 6) float32 values, (T, JOINTS) validity) of the modelled joints of a canonical state: the body's
    ``MODEL_BODY`` rotations, then the left hand's 15 and the right hand's 15 finger rotations."""
    body = state.channels["body"]
    index = {label: k for k, label in enumerate(body.labels)}
    missing = [j for j in MODEL_BODY if j not in index]
    if missing:
        raise ValueError(f"the body channel lacks {missing}")
    cols = [index[j] for j in MODEL_BODY]
    values = [body.values[:, cols]]
    valid = [body.valid[:, cols]]
    for side in ("left_hand", "right_hand"):
        c = state.channels[side]
        if c.values.shape[1] != HAND_JOINTS:
            raise ValueError(f"{side} has {c.values.shape[1]} joints, not {HAND_JOINTS}")
        values.append(c.values)
        valid.append(c.valid)
    v = np.concatenate(values, axis=1).astype(np.float32)
    ok = np.concatenate(valid, axis=1)
    return np.where(ok[..., None], v, 0.).astype(np.float32), ok


def with_features(state, values: np.ndarray, valid: np.ndarray | None = None):
    """``state`` with its modelled joints replaced by ``values`` ((T, JOINTS, 6), orthonormalised here), marked valid
    where ``valid`` (default: everywhere) and never observed; every other joint and channel unchanged."""
    from .compositional import _gram_schmidt
    T = len(state.timestamps)
    if values.shape != (T, JOINTS, 6):
        raise ValueError(f"values must be ({T}, {JOINTS}, 6), not {values.shape}")
    ok = np.ones((T, JOINTS), bool) if valid is None else np.asarray(valid, bool)
    v, bad = _gram_schmidt(values.astype(np.float64))
    ok = ok & ~bad
    channels = dict(state.channels)
    body = state.channels["body"]
    index = {label: k for k, label in enumerate(body.labels)}
    cols = [index[j] for j in MODEL_BODY]
    parts = [("body", cols, slice(0, len(MODEL_BODY))),
             ("left_hand", list(range(HAND_JOINTS)), slice(len(MODEL_BODY), len(MODEL_BODY) + HAND_JOINTS)),
             ("right_hand", list(range(HAND_JOINTS)), slice(len(MODEL_BODY) + HAND_JOINTS, JOINTS))]
    for name, idx, sl in parts:
        c = state.channels[name]
        values_c, valid_c = c.values.copy(), c.valid.copy()
        observed_c, conf_c = c.observed.copy(), c.confidence.copy()
        keep = ok[:, sl]
        values_c[:, idx] = np.where(keep[..., None], v[:, sl], 0.).astype(values_c.dtype)
        valid_c[:, idx] = keep
        observed_c[:, idx] = False
        conf_c[:, idx] = np.where(keep, np.where(c.valid[:, idx], c.confidence[:, idx], 1.), 0.).astype(conf_c.dtype)
        channels[name] = replace(c, values=values_c, valid=valid_c, observed=observed_c & valid_c, confidence=conf_c,
                                 inference_method=c.inference_method or "learned transition")
    return replace(state, channels=channels)


def linear_features(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """(n, ...) the linear join from frame ``a`` to frame ``b`` with the crossfade's weights (k + 1) / (n + 1), before
    re-orthonormalisation: the network's baseline (``compositional.bridge`` up to the manifold projection)."""
    w = (np.arange(n, dtype=np.float32) + 1) / (n + 1)
    w = w.reshape(-1, *([1] * a.ndim))
    return ((1 - w) * a[None] + w * b[None]).astype(np.float32)


# ---- torch: arm chain forward kinematics ---------------------------------------------------------------------------

def _torch():
    import torch
    return torch


def sixd_matrix(x):
    """(..., 6) -> (..., 3, 3), columns as ``motion_metrics._matrices`` (no exceptions on degenerate input)."""
    torch = _torch()
    a, b = x[..., :3], x[..., 3:]
    r1 = a / a.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    b = b - (r1 * b).sum(-1, keepdim=True) * r1
    r2 = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.stack((r1, r2, torch.cross(r1, r2, dim=-1)), dim=-1)


def arm_points(x):
    """(..., JOINTS, 6) features -> (..., 6, 3) positions of LeftShoulder, RightShoulder, LeftElbow, RightElbow,
    LeftWrist, RightWrist, as ``canonical_skeleton.skeleton_positions`` places LeftShoulder, RightShoulder,
    LeftForeArm, RightForeArm, LeftHand, RightHand (hips at the origin)."""
    torch = _torch()
    R = {name: sixd_matrix(x[..., k, :]) for k, name in enumerate(ARM_CHAIN)}
    chest = R["Pelvis"] @ R["Chest"]
    up = x.new_tensor([0., _CHEST_HEIGHT, 0.])
    spine = (chest @ up[:, None])[..., 0]
    out = {}
    for side, sign in (("Left", 1.), ("Right", -1.)):
        shoulder = spine + (chest @ x.new_tensor([sign * _SHOULDER_HALF, 0., 0.])[:, None])[..., 0]
        upper = chest @ R[f"{side}UpperArm"]
        elbow = shoulder + _LENGTH["UpperArm"] * (upper @ x.new_tensor(_REST[f"{side}UpperArm"])[:, None])[..., 0]
        fore = upper @ R[f"{side}Forearm"]
        wrist = elbow + _LENGTH["Forearm"] * (fore @ x.new_tensor(_REST[f"{side}Forearm"])[:, None])[..., 0]
        out[side] = (shoulder, elbow, wrist)
    return torch.stack([out["Left"][0], out["Right"][0], out["Left"][1], out["Right"][1], out["Left"][2],
                        out["Right"][2]], dim=-2)


def baseline_path(kind: str, ctx_a, ok_a, ctx_b, ok_b, n, G: int):
    """(B, G, JOINTS, 6) the path the network corrects, frames past each n padding:
    - ``linear``: the crossfade join from A's last frame to B's first, weights (k + 1) / (n + 1);
    - ``minimum_jerk``: ``composition_space.quintic`` with the boundary per-frame velocities of A's last two frames and
      B's first two (zero where those frames are not both valid), as ``composition_space.minimum_jerk_bridge``."""
    torch = _torch()
    dev = ctx_a.device
    k = torch.arange(G, device=dev)[None].float()
    T = n[:, None].float() + 1
    t = ((k + 1) / T).clamp(max=1.)[..., None, None]                              # (B, G, 1, 1)
    p0, p1 = ctx_a[:, -1:], ctx_b[:, :1]
    if kind == "linear":
        return (1 - t) * p0 + t * p1
    v0 = (ctx_a[:, -1:] - ctx_a[:, -2:-1]) * (ok_a[:, -1:] & ok_a[:, -2:-1])[..., None]
    v1 = (ctx_b[:, 1:2] - ctx_b[:, :1]) * (ok_b[:, 1:2] & ok_b[:, :1])[..., None]
    Tn = T[..., None, None]
    h0 = 1 - 10 * t ** 3 + 15 * t ** 4 - 6 * t ** 5
    h1 = t - 6 * t ** 3 + 8 * t ** 4 - 3 * t ** 5
    h4 = -4 * t ** 3 + 7 * t ** 4 - 3 * t ** 5
    h5 = 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5
    return h0 * p0 + h1 * Tn * v0 + h4 * Tn * v1 + h5 * p1


# ---- the network -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class TransitionConfig:
    context: int = 8            # frames of each core the model reads
    max_gap: int = 24           # longest gap generated in one pass (longer gaps: linear)
    width: int = 128
    layers: int = 4
    heads: int = 4
    dropout: float = .1
    baseline: str = "linear"    # the path the network corrects: "linear" (the crossfade join) or "minimum_jerk"

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def build_model(config: TransitionConfig):
    torch = _torch()
    if config.baseline not in ("linear", "minimum_jerk"):
        raise ValueError(f"baseline must be linear or minimum_jerk, not {config.baseline}")
    nn = torch.nn

    class TransitionNet(nn.Module):
        """Tokens: ``context`` frames of A, ``n`` gap frames (their baseline path's features), ``context`` frames of B.
        Each token: its features and validity, a role embedding (A, gap, B), its frame offset from the gap's start,
        and the gap length. The gap tokens' outputs are a correction added to the linear join; the last layer starts
        at zero, so the untrained model returns its baseline path exactly (``baseline_path``)."""

        def __init__(self):
            super().__init__()
            self.config = config
            w = config.width
            self.inp = nn.Linear(FEATURES + JOINTS, w)
            self.role = nn.Embedding(3, w)
            span = config.max_gap + 2 * config.context + 2
            self.offset = nn.Embedding(2 * span + 1, w)
            self.length = nn.Embedding(config.max_gap + 1, w)
            layer = nn.TransformerEncoderLayer(w, config.heads, 4 * w, config.dropout, batch_first=True,
                                               norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, config.layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(w)
            self.out = nn.Linear(w, FEATURES)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
            self.span = span

        def forward(self, ctx_a, ok_a, ctx_b, ok_b, n):
            """ctx_a, ctx_b: (B, C, JOINTS, 6); ok_*: (B, C, JOINTS) bool; n: (B,) gap lengths in [1, max_gap].
            Returns (B, max_gap, JOINTS, 6): the gap's features (frames past each n are padding)."""
            B, C = ctx_a.shape[:2]
            G = config.max_gap
            dev = ctx_a.device
            n = n.long()
            k = torch.arange(G, device=dev)[None].float()
            base = baseline_path(config.baseline, ctx_a, ok_a, ctx_b, ok_b, n, G)
            gap_ok = (ok_a[:, -1:] & ok_b[:, :1]).expand(B, G, JOINTS)
            x = torch.cat([ctx_a, base, ctx_b], 1)
            ok = torch.cat([ok_a, gap_ok, ok_b], 1)
            feats = torch.cat([(x * ok[..., None]).flatten(2), ok.float()], -1)
            role = torch.cat([torch.zeros(C, dtype=torch.long), torch.ones(G, dtype=torch.long),
                              torch.full((C,), 2, dtype=torch.long)]).to(dev)
            # frame offsets from the gap's first frame: A at -C..-1, gap at 0..G-1, B at n..n+C-1
            off_a = torch.arange(-C, 0, device=dev)[None].expand(B, C)
            off_g = torch.arange(G, device=dev)[None].expand(B, G)
            off_b = n[:, None] + torch.arange(C, device=dev)[None]
            off = torch.cat([off_a, off_g, off_b], 1).clamp(-self.span, self.span) + self.span
            h = self.inp(feats) + self.role(role)[None] + self.offset(off) + self.length(n)[:, None]
            pad = torch.cat([torch.zeros(B, C, dtype=torch.bool, device=dev), k.expand(B, G) >= n[:, None],
                             torch.zeros(B, C, dtype=torch.bool, device=dev)], 1)
            h = self.encoder(h, src_key_padding_mask=pad)
            delta = self.out(self.norm(h[:, C:C + G])).view(B, G, JOINTS, 6)
            return base + delta

    return TransitionNet()


# ---- losses -----------------------------------------------------------------------------------------------------------

def transition_loss(pred, target, target_ok, ctx_a, ok_a, ctx_b, ok_b, n, *, weights: dict | None = None) -> dict:
    """Loss terms of one batch (all (B, G, ...) with frames past each ``n`` masked out):
    - ``rot``: L1 of the 6D features over valid joints;
    - ``pos``: L1 of the arm chain's FK positions (shoulders, elbows, wrists; metres) where the chain is valid;
    - ``vel`` / ``acc``: L1 of the first and second frame differences of those positions over the gap with one
      context frame either side (so the boundary steps count), against the real window's;
    - ``speed``: squared log ratio of mean wrist speed over the same span, generated over real (the real signer's own
      speed on that window);
    - ``jerk``: hinge on mean wrist jerk (third differences) above the real window's, relative to it.
    Returns the terms and ``total`` (weighted sum; default weights below)."""
    torch = _torch()
    wts = dict(rot=1., pos=10., vel=10., acc=10., speed=.5, jerk=.2) if weights is None else weights
    B, G = pred.shape[:2]
    frame = torch.arange(G, device=pred.device)[None] < n[:, None]                     # (B, G)
    m = (target_ok & frame[..., None]).float()
    rot = ((pred - target).abs().sum(-1) * m).sum() / m.sum().clamp_min(1.) / 6
    # the arm chain over [last A frame, gap..., first B frame]; per-sample gap of n frames, so gather by index
    idx = torch.arange(G + 2, device=pred.device)[None].expand(B, G + 2)
    stop = n[:, None] + 1                                                              # index of B's first frame
    seq_p = torch.cat([ctx_a[:, -1:], pred, ctx_b[:, :1]], 1)
    seq_t = torch.cat([ctx_a[:, -1:], target, ctx_b[:, :1]], 1)
    # move B's first frame to position n + 1 (the frames after it are padding)
    fix = (idx == stop)
    seq_p = torch.where(fix[..., None, None], ctx_b[:, :1].expand_as(seq_p), seq_p)
    seq_t = torch.where(fix[..., None, None], ctx_b[:, :1].expand_as(seq_t), seq_t)
    live = idx <= stop                                                                 # frames 0..n+1
    chain = [MODEL_BODY.index(j) for j in ARM_CHAIN]
    ok_t = torch.cat([ok_a[:, -1:], target_ok, ok_b[:, :1]], 1)
    ok_t = torch.where(fix[..., None], ok_b[:, :1].expand_as(ok_t), ok_t)
    chain_ok = ok_t[..., chain].all(-1) & live                                         # (B, G + 2)
    pp, pt = arm_points(seq_p), arm_points(seq_t)                                      # (B, G + 2, 6, 3)
    cm = chain_ok.float()
    pos = ((pp - pt).abs().sum(-1).mean(-1) * cm).sum() / cm.sum().clamp_min(1.)
    v_ok = (chain_ok[:, 1:] & chain_ok[:, :-1]).float()
    vp, vt = (pp[:, 1:] - pp[:, :-1]) * FPS, (pt[:, 1:] - pt[:, :-1]) * FPS
    vel = ((vp - vt).abs().sum(-1).mean(-1) * v_ok).sum() / v_ok.sum().clamp_min(1.)
    a_ok = (v_ok[:, 1:] * v_ok[:, :-1])
    ap, at = vp[:, 1:] - vp[:, :-1], vt[:, 1:] - vt[:, :-1]
    acc = ((ap - at).abs().sum(-1).mean(-1) * a_ok).sum() / a_ok.sum().clamp_min(1.)
    wr = slice(4, 6)                                                                   # the wrists
    sp, st = vp[:, :, wr].norm(dim=-1).mean(-1), vt[:, :, wr].norm(dim=-1).mean(-1)    # (B, G + 1)
    mean_p = (sp * v_ok).sum(1) / v_ok.sum(1).clamp_min(1.)
    mean_t = (st * v_ok).sum(1) / v_ok.sum(1).clamp_min(1.)
    has = (v_ok.sum(1) > 0).float()
    speed = ((torch.log(mean_p + 1e-3) - torch.log(mean_t + 1e-3)) ** 2 * has).sum() / has.sum().clamp_min(1.)
    j_ok = a_ok[:, 1:] * a_ok[:, :-1]
    jp = (ap[:, 1:, wr] - ap[:, :-1, wr]).norm(dim=-1).mean(-1)
    jt = (at[:, 1:, wr] - at[:, :-1, wr]).norm(dim=-1).mean(-1)
    has_j = (j_ok.sum(1) > 0).float()
    mjp = (jp * j_ok).sum(1) / j_ok.sum(1).clamp_min(1.)
    mjt = (jt * j_ok).sum(1) / j_ok.sum(1).clamp_min(1.)
    jerk = (torch.relu(mjp - mjt) / (mjt + 1e-2) * has_j).sum() / has_j.sum().clamp_min(1.)
    terms = dict(rot=rot, pos=pos, vel=vel, acc=acc, speed=speed, jerk=jerk)
    terms["total"] = sum(wts[k] * v for k, v in terms.items())
    return terms


# ---- inference: transitions in the composition --------------------------------------------------------------------------

def context_block(values: np.ndarray, valid: np.ndarray, context: int, *, tail: bool):
    """The last (``tail``) or first ``context`` frames of a clip's features, padded by repeating the edge frame when
    the clip is shorter (a padded frame keeps the edge frame's validity)."""
    T = len(values)
    if T == 0:
        raise ValueError("an empty clip")
    if tail:
        idx = np.arange(T - context, T).clip(0)
    else:
        idx = np.arange(context).clip(max=T - 1)
    return values[idx], valid[idx]


def predict_gap(model, core_a, core_b, n: int) -> np.ndarray:
    """(n, JOINTS, 6) learned gap features between two rendered cores (MultichannelMotion), before projection."""
    torch = _torch()
    cfg = model.config
    va, oa = state_features(core_a)
    vb, ob = state_features(core_b)
    ca, ka = context_block(va, oa, cfg.context, tail=True)
    cb, kb = context_block(vb, ob, cfg.context, tail=False)
    with torch.no_grad():
        out = model(torch.from_numpy(ca)[None], torch.from_numpy(ka)[None], torch.from_numpy(cb)[None],
                    torch.from_numpy(kb)[None], torch.tensor([n]))
    return out[0, :n].numpy()


def learned_bridge(model, a, b, frames: int):
    """``compositional.bridge(a, b, frames)`` with the modelled joints replaced by the model's transition (gaps longer
    than the model's ``max_gap`` keep the linear bridge). Validity of the modelled joints: valid where the linear
    bridge is valid."""
    from .compositional import bridge
    linear = bridge(a, b, frames)
    if frames > model.config.max_gap or frames < 1:
        return linear
    gap = predict_gap(model, a, b, frames)
    _, ok = state_features(linear)
    return with_features(linear, gap, ok)


def render_learned(parts: dict, plan: dict, model, *, sample_id: str = "compositional-learned"):
    """``compositional.render`` with learned joins: each kept core is time-scaled to its planned frames first, and each
    bridged gap is ``learned_bridge`` between the *rendered* neighbouring cores (so the model reads the cores at the
    speed they are shown). A generated transition in ``parts`` (core_chained) is kept, as ``render`` keeps it."""
    from .compositional import concatenate, lead_in, lead_out, time_scale
    cores, transitions = parts["cores"], parts["transitions"]
    if len(cores) != len(plan["cores"]) or len(plan["gaps"]) != len(cores) - 1:
        raise ValueError("the plan does not fit the parts")
    kept = [k for k in range(len(cores)) if plan["cores"][k]]
    scaled = {k: time_scale(cores[k], plan["cores"][k]) for k in kept}
    out = [lead_in(*parts["lead"], plan["lead"])] if plan["lead"] else []
    for pos, k in enumerate(kept):
        out.append(scaled[k])
        if k < len(cores) - 1 and plan["gaps"][k]:
            t = transitions[k]
            nxt = kept[pos + 1] if pos + 1 < len(kept) else None
            if t is not None and len(t.timestamps):
                out.append(time_scale(t, plan["gaps"][k]))
            elif nxt is not None:
                out.append(learned_bridge(model, scaled[k], scaled[nxt], plan["gaps"][k]))
            else:
                from .compositional import bridge
                out.append(bridge(scaled[k], scaled[k], plan["gaps"][k]))
    if plan["trail"]:
        out.append(lead_out(*parts["trail"], plan["trail"]))
    state = concatenate(out, 0, sample_id=sample_id)
    if len(state.timestamps) != plan["frames"]:
        raise AssertionError("rendered length differs from the plan")
    return state


def save_model(model, path) -> str:
    """Write the weights and config (no optimiser, no pickle of code objects); returns the file's SHA-256."""
    torch = _torch()
    payload = dict(kind="transition_model", config=asdict(model.config), config_sha256=model.config.sha256(),
                   state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()})
    torch.save(payload, path)
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load_model(path, expected_sha256: str | None = None):
    torch = _torch()
    with open(path, "rb") as f:
        raw = f.read()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"{path}: SHA-256 differs from the pin")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("kind") != "transition_model":
        raise ValueError(f"{path} is not a transition model")
    config = TransitionConfig(**payload["config"])
    if config.sha256() != payload["config_sha256"]:
        raise ValueError(f"{path}: its config does not hash to its config_sha256")
    model = build_model(config)
    model.load_state_dict(payload["state_dict"])
    return model.eval()


__all__ = ["MODEL_BODY", "HAND_JOINTS", "JOINTS", "FEATURES", "ARM_CHAIN", "state_features", "with_features",
           "linear_features", "baseline_path", "sixd_matrix", "arm_points", "TransitionConfig", "build_model", "transition_loss",
           "context_block", "predict_gap", "learned_bridge", "render_learned", "save_model", "load_model"]
