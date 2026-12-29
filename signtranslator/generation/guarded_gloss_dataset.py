"""The recogniser's ``GlossMotionDataset`` with the DailyMoth-70h training guard; see ``signtranslator.data.guarded_datasets``."""
from __future__ import annotations

from ..data.guarded_datasets import guard
from .sign_recognizer import GlossMotionDataset


class GuardedGlossMotionDataset(GlossMotionDataset):
    def __init__(self, manifest, *args, partition: str, **kwargs) -> None:
        super().__init__(manifest, *args, partition=partition, **kwargs)
        guard(self, partition == "train")
