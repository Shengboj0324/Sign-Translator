"""``StateTextDataset`` (instrument v2's data) with the DailyMoth-70h training guard; see ``signtranslator.data.guarded_datasets``."""
from __future__ import annotations

from .guarded_datasets import guard
from .state_text_dataset import StateTextDataset


class GuardedStateTextDataset(StateTextDataset):
    def __init__(self, records, config, *args, training: bool, **kwargs) -> None:
        super().__init__(records, config, *args, training=training, **kwargs)
        guard(self, bool(training))
