"""Shared helpers of the transition-model scripts (``scripts/transitions/``): a read-only, disk-cached R2 store."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path


class CachingStore:
    """A store wrapper that only reads: ``get`` is cached on local disk by the key's hash (callers that pin content
    check its SHA-256 themselves); ``put`` refuses, so a local script can never write to the store by accident."""

    def __init__(self, inner, cache_dir: Path):
        self.inner = inner
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get(self, key, *a, **k):
        p = self.cache_dir / hashlib.sha256(key.encode()).hexdigest()
        if p.exists():
            return p.read_bytes()
        b = self.inner.get(key, *a, **k)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(b)
        os.replace(tmp, p)
        return b

    def exists(self, key):
        return self.inner.exists(key)

    def list(self, prefix):
        return self.inner.list(prefix)

    def put(self, *a, **k):
        raise RuntimeError("read-only store: this script never writes to R2")


def load_v1_lean(store, key: str, cache_dir: Path):
    """Back-translator v1 (``keypoints_to_text_t5``) exactly as ``score_back_translation.load_translator`` builds it
    (EMA weights when stored, eval mode), but read memory-mapped from the cached checkpoint file, so only the weights
    used are resident (the full checkpoint, optimiser state included, peaks near 9 GB when read into memory)."""
    import torch
    from signtranslator.generation.keypoints_to_text_t5 import KeypointsToT5Config, build
    path = Path(cache_dir) / hashlib.sha256(key.encode()).hexdigest()
    if not path.exists():                                     # fetch once into the cache (not held in memory here)
        store.get(key)
        import gc
        gc.collect()
    saved = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if saved.get("kind") != "keypoints_to_text_t5":
        raise SystemExit(f"{key} is not a keypoints_to_text_t5 back-translator")
    model = build(KeypointsToT5Config.from_dict(saved["config"]), pretrained=False)
    model.load_state_dict(saved.get("ema") or saved["model"])
    del saved
    import gc
    gc.collect()
    return model.eval(), "keypoints"
