"""Training datasets with the DailyMoth-70h guard (``signtranslator.data.dailymoth``).

The base dataset modules stay untouched: ``manifest_dataset.py`` is in RC0 v4's and v5's code pins, so the guard lives in subclasses
that training entry points import under the base names (``from signtranslator.data.guarded_datasets import GuardedTextMotionDataset
as TextMotionDataset``). One module per base, so a light script does not import an instrument's modules (``dm70_extract.py``'s
import-closure rule forbids ``bt_corpora`` and ``sign_recognizer``):
- ``GuardedTextMotionDataset``, ``GuardedManifestMotionDataset``: this module;
- ``GuardedStateTextDataset``: ``signtranslator.data.guarded_state_text_dataset``;
- ``GuardedGlossMotionDataset``: ``signtranslator.generation.guarded_gloss_dataset``.
``GUARDED`` maps each base name to its guarded class's module; ``tests/test_dailymoth_training_use.py`` checks that every training
entry point binds them.

For training partitions only (``partition == "train"``, or ``training=True``): ``guard_training_records`` refuses any DailyMoth
record of a val/test episode or broadcast day, or without a derivable episode, and ``fetch`` is wrapped in ``GuardedFetch`` (no read
under the DailyMoth mirrors; filtered-prefix keys checked). Evaluation partitions behave exactly as the base classes.
"""
from __future__ import annotations

from .dailymoth import guard_training_records, guarded_fetch
from .manifest_dataset import ManifestMotionDataset
from .text_motion_dataset import TextMotionDataset

GUARDED = {"TextMotionDataset": "signtranslator.data.guarded_datasets",
           "ManifestMotionDataset": "signtranslator.data.guarded_datasets",
           "StateTextDataset": "signtranslator.data.guarded_state_text_dataset",
           "GlossMotionDataset": "signtranslator.generation.guarded_gloss_dataset"}


def guard(dataset, training: bool) -> None:
    if training:
        guard_training_records(dataset.records)
        dataset.fetch = guarded_fetch(dataset.fetch)


class GuardedTextMotionDataset(TextMotionDataset):
    def __init__(self, manifest, *args, partition: str, **kwargs) -> None:
        super().__init__(manifest, *args, partition=partition, **kwargs)
        guard(self, partition == "train")


class GuardedManifestMotionDataset(ManifestMotionDataset):
    def __init__(self, manifest, kind, *args, partition: str, **kwargs) -> None:
        super().__init__(manifest, kind, *args, partition=partition, **kwargs)
        guard(self, partition == "train")
