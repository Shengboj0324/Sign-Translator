"""Instrument L1: a landmark-sequence CTC fingerspelling recogniser (letters from MediaPipe Holistic landmarks).

**Purpose.** An independent reader of fingerspelling, trained on real signers only (FSboard train signers, CC BY 4.0),
that later grades the authored alphabet (``signtranslator/generation/fingerspelling.py``). It never sees renders,
synthetic poses, ASLLRP or ASLLVD in training.

**Architecture.** A conformer-style encoder (Gulati et al. 2020, arXiv 2005.08100: macaron feed-forward halves,
multi-head self-attention, a depthwise-convolution module) over per-frame landmark features
(``data_engineering/fingerspelling_features.py``), with a CTC head (Graves et al. 2006). The size follows the 2023
Kaggle "Google - ASL Fingerspelling Recognition" winning solutions, which used Squeezeformer/conformer encoders
(Squeezeformer: Kim et al. 2022, arXiv 2206.00888) on normalised hand landmarks; their weights are not used.

**No language model.** Decoding is greedy CTC (best path, repeats merged, blanks dropped). The winning Kaggle systems
added a transformer decoder; it is left out on purpose: an autoregressive decoder learns English spelling and could
"read" a name it half saw, which would flatter the avatar. CTC's per-frame outputs still see context through the
encoder, which is why pseudo-words are part of the validation (``reports/fingerspelling_instrument_rule.md``).

**Characters.** Index 0 is the CTC blank; then space, a-z, 0-9 and the punctuation that FSboard prompts use
(:data:`CHARSET`). Prompts are lower-cased; a character outside the set is dropped from the target and counted.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as Fn

LETTERS = "abcdefghijklmnopqrstuvwxyz"
DIGITS = "0123456789"
PUNCTUATION = "-./+:_?=%()~@#&!,'*$;\""
CHARSET = " " + LETTERS + DIGITS + PUNCTUATION
BLANK = 0
VOCAB = len(CHARSET) + 1
_INDEX = {c: i + 1 for i, c in enumerate(CHARSET)}


def encode(text: str) -> tuple[list[int], int]:
    """Token ids of the lower-cased text and the number of characters dropped (outside :data:`CHARSET`)."""
    ids, dropped = [], 0
    for ch in text.lower():
        i = _INDEX.get(ch)
        if i is None:
            dropped += 1
        else:
            ids.append(i)
    return ids, dropped


def decode(ids) -> str:
    return "".join(CHARSET[i - 1] for i in ids if 0 < i <= len(CHARSET))


def ctc_min_frames(ids) -> int:
    """The fewest output frames a CTC path for ``ids`` needs: one per token plus a blank between equal neighbours."""
    ids = list(ids)
    return len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)


def greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor) -> list[list[int]]:
    """Best-path CTC decoding of (B, T, V) log-probabilities: argmax per frame, repeats merged, blanks dropped."""
    best = log_probs.argmax(-1).cpu().numpy()
    out = []
    for b, n in enumerate(lengths.cpu().tolist()):
        seq, prev = [], BLANK
        for k in best[b, :n]:
            if k != prev and k != BLANK:
                seq.append(int(k))
            prev = k
        out.append(seq)
    return out


# ---- metrics --------------------------------------------------------------------------------------------------------

def align(ref: str, hyp: str) -> list[tuple[str, str | None, str | None]]:
    """A minimum-edit alignment: ops ``("match"|"sub", r, h)``, ``("del", r, None)``, ``("ins", None, h)``.
    Ties prefer match/sub, then deletion, then insertion (deterministic)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int64)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1)
    ops, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("match" if ref[i - 1] == hyp[j - 1] else "sub", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def edit_distance(ref: str, hyp: str) -> int:
    return sum(op != "match" for op, _, _ in align(ref, hyp))


def cer(refs, hyps) -> float:
    """Corpus character error rate: total edit distance over total reference length."""
    refs, hyps = list(refs), list(hyps)
    if len(refs) != len(hyps):
        raise ValueError("refs and hyps differ in length")
    total = sum(len(r) for r in refs)
    if total == 0:
        raise ValueError("empty references")
    return sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / total


def per_char(refs, hyps, chars: str = LETTERS) -> dict:
    """Per reference character: count, matches (recall), substitutions by hypothesis character, deletions; and per
    hypothesis character: how often it was emitted and matched (precision)."""
    out = {c: dict(count=0, match=0, deleted=0, substituted_as=dict(), emitted=0, emitted_match=0) for c in chars}
    for r, h in zip(refs, hyps):
        for op, a, b in align(r, h):
            if a in out:
                out[a]["count"] += 1
                if op == "match":
                    out[a]["match"] += 1
                elif op == "del":
                    out[a]["deleted"] += 1
                else:
                    out[a]["substituted_as"][b] = out[a]["substituted_as"].get(b, 0) + 1
            if b in out:
                out[b]["emitted"] += 1
                if op == "match":
                    out[b]["emitted_match"] += 1
    for c, v in out.items():
        v["recall"] = v["match"] / v["count"] if v["count"] else None
        v["precision"] = v["emitted_match"] / v["emitted"] if v["emitted"] else None
    return out


# ---- model ----------------------------------------------------------------------------------------------------------

@dataclass
class CTCConfig:
    input_dim: int = 97
    dim: int = 256
    layers: int = 8
    heads: int = 4
    ff_mult: int = 4
    conv_kernel: int = 17
    dropout: float = 0.1
    vocab: int = VOCAB
    max_frames: int = 768

    def to_dict(self) -> dict:
        return asdict(self)


class FeedForward(nn.Module):
    def __init__(self, dim, mult, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * mult), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(dim * mult, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class ConvModule(nn.Module):
    """Pointwise conv + GLU, depthwise conv, LayerNorm (padding-safe, unlike batch norm), SiLU, pointwise conv."""

    def __init__(self, dim, kernel, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pw1 = nn.Linear(dim, 2 * dim)
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm2 = nn.LayerNorm(dim)
        self.pw2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, pad):
        y = Fn.glu(self.pw1(self.norm(x)), dim=-1)
        y = y.masked_fill(pad[..., None], 0.)
        y = self.dw(y.transpose(1, 2)).transpose(1, 2)
        y = self.pw2(Fn.silu(self.norm2(y)))
        return self.drop(y)


class ConformerBlock(nn.Module):
    def __init__(self, c: CTCConfig):
        super().__init__()
        self.ff1 = FeedForward(c.dim, c.ff_mult, c.dropout)
        self.attn_norm = nn.LayerNorm(c.dim)
        self.attn = nn.MultiheadAttention(c.dim, c.heads, dropout=c.dropout, batch_first=True)
        self.attn_drop = nn.Dropout(c.dropout)
        self.conv = ConvModule(c.dim, c.conv_kernel, c.dropout)
        self.ff2 = FeedForward(c.dim, c.ff_mult, c.dropout)
        self.out_norm = nn.LayerNorm(c.dim)

    def forward(self, x, pad):
        x = x + 0.5 * self.ff1(x)
        y = self.attn_norm(x)
        y, _ = self.attn(y, y, y, key_padding_mask=pad, need_weights=False)
        x = x + self.attn_drop(y)
        x = x + self.conv(x, pad)
        x = x + 0.5 * self.ff2(x)
        return self.out_norm(x)


def sinusoid(length: int, dim: int) -> torch.Tensor:
    pos = torch.arange(length, dtype=torch.float32)[:, None]
    i = torch.arange(0, dim, 2, dtype=torch.float32)
    angle = pos / torch.pow(10000., i / dim)
    pe = torch.zeros(length, dim)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle)
    return pe


class FingerspellingCTC(nn.Module):
    """(B, T, input_dim) features and (B,) lengths -> (B, T, vocab) log-probabilities.

    Inputs are standardised by stored ``mean``/``std`` buffers (set from training data by :meth:`set_normaliser`), so
    a checkpoint carries everything needed to read new landmarks."""

    def __init__(self, config: CTCConfig):
        super().__init__()
        self.config = config
        self.register_buffer("mean", torch.zeros(config.input_dim))
        self.register_buffer("std", torch.ones(config.input_dim))
        self.stem = nn.Sequential(nn.Linear(config.input_dim, config.dim), nn.SiLU(), nn.Dropout(config.dropout),
                                  nn.Linear(config.dim, config.dim))
        self.register_buffer("pe", sinusoid(config.max_frames, config.dim), persistent=False)
        self.blocks = nn.ModuleList(ConformerBlock(config) for _ in range(config.layers))
        self.head = nn.Linear(config.dim, config.vocab)

    def set_normaliser(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.std.copy_(torch.as_tensor(np.maximum(std, 1e-3), dtype=torch.float32))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        b, t, _ = x.shape
        if t > self.config.max_frames:
            raise ValueError(f"{t} frames > max_frames {self.config.max_frames}")
        pad = torch.arange(t, device=x.device)[None, :] >= lengths[:, None]
        h = self.stem((x - self.mean) / self.std)
        h = (h + self.pe[:t]).masked_fill(pad[..., None], 0.)
        for block in self.blocks:
            h = block(h, pad).masked_fill(pad[..., None], 0.)
        return Fn.log_softmax(self.head(h).float(), dim=-1)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def ctc_infeasible(lengths, targets) -> int:
    """How many items cannot be aligned by CTC (fewer frames than :func:`ctc_min_frames`): ``ctc_loss`` scores them 0
    (``zero_infinity``), so the trainer counts them instead of letting them vanish."""
    return sum(int(n) < ctc_min_frames(t) for n, t in zip(list(lengths), targets))


def ctc_loss(log_probs: torch.Tensor, lengths: torch.Tensor, targets: list[list[int]]) -> torch.Tensor:
    """Mean CTC loss per target token (``zero_infinity``: an impossible alignment contributes 0, never NaN)."""
    flat = torch.tensor([i for t in targets for i in t], dtype=torch.long, device=log_probs.device)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long, device=log_probs.device)
    loss = Fn.ctc_loss(log_probs.transpose(0, 1), flat, lengths, target_lengths, blank=BLANK, reduction="sum",
                       zero_infinity=True)
    return loss / max(1, int(target_lengths.sum()))


def lr_at(step: int, progress: float, warmup: int, peak: float, floor: float = 0.02) -> float:
    """Linear warm-up over ``warmup`` steps times a cosine over ``progress`` in [0, 1], ending at ``floor`` x peak.
    The trainer passes progress = max(steps done / planned steps, elapsed / time budget), so a run stopped by its time
    budget still ends at the low learning rate."""
    p = min(1., max(0., progress))
    return peak * min(1., (step + 1) / max(1, warmup)) * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


def cosine_lr(step: int, total: int, warmup: int, peak: float, floor: float = 0.02) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    p = min(1., (step - warmup) / max(1, total - warmup))
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


__all__ = ["CHARSET", "LETTERS", "VOCAB", "BLANK", "encode", "decode", "ctc_min_frames", "greedy_decode", "align",
           "edit_distance", "cer", "per_char", "CTCConfig", "FingerspellingCTC", "parameter_count", "ctc_loss",
           "cosine_lr", "lr_at", "ctc_infeasible"]
