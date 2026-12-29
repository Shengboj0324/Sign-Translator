"""Store guard of the DRAFT two-stage wrist read (review B1): which keys each stage may open, layered on the held fresh baseline's
guard (``fresh_baseline_read.allowed``), which refuses the dev set in every mode.

- **Stage A** (development, ``dm70-fresh-v1-dev``): the dev set's pinned file and the stored states and reports of the clips it holds
  (``names``: {(group, name)} from that file); **never** the test set, the FLEURS stratum or any of their states; this read's own
  prefix; everything else as the baseline's guard allows (its engine inputs, caches, verdicts).
- **Stage B** (``dm70-fresh-v1-test``): the baseline's guard exactly, which refuses the dev set, **and only once stage A's verdict is
  stored** (``stage_a_done``): before that, every key of the fresh-set prefix is refused, so stage B cannot open the test set early.
- **Draws:** stage A reads draws 221–228 only (``STAGE_A_DRAWS``), disjoint from stage B's 201–215 and from the development reads'
  217–220 (``check_draws``).
"""
from __future__ import annotations

from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

STAGES = ("A", "B")
PREFIX = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/wrist-freeze-read"
STAGE_A_VERDICT = f"{PREFIX}/stage-a/verdict.json"
STAGE_B_DRAWS = tuple(range(201, 216))       # 15 of the held fresh baseline's 16 draws (3 per pod: every pod inside its 30 h budget)
STAGE_A_DRAWS = tuple(range(221, 229))       # 8 draws: their stacked and timed caches are stored; disjoint from stage B's 201-216
                                             # and from the development reads' 217-220 (devset.py)


def check_draws(stage: str, draws) -> None:
    allowed_draws = STAGE_A_DRAWS if stage == "A" else STAGE_B_DRAWS
    bad = sorted(set(int(d) for d in draws) - set(allowed_draws))
    if bad:
        raise SystemExit(f"stage {stage} reads draws {allowed_draws[0]}-{allowed_draws[-1]} only, not {bad}")


def allowed(key: str, stage: str, *, names: frozenset | None = None, stage_a_done: bool = False) -> bool:
    """Whether ``stage`` may open ``key`` (module docstring)."""
    import dm70_fresh_set as F
    import fresh_baseline_read as FB
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {STAGES}")
    if key.startswith(f"{PREFIX}/"):
        return True
    test_key, fleurs_key = F.FINAL_SETS["dm70-fresh-v1-test"][0], F.FINAL_SETS["fleurs-devtest-fresh-v1"][0]
    dev_key = F.FINAL_SETS["dm70-fresh-v1-dev"][0]
    if stage == "A":
        if key in (test_key, fleurs_key):
            return False
        if key == dev_key:
            return True
        if key.startswith(f"{F.OUT_PREFIX}/"):
            m = re.match(rf"^{re.escape(FB.EXT)}/(states|reports)/(dm70)/([^/]+)\.(npz|json)$", key)
            return bool(m and names is not None and (m.group(1), m.group(4)) in (("states", "npz"), ("reports", "json"))
                        and (m.group(2), m.group(3)) in names)
        return FB.allowed(key)
    if key.startswith(f"{F.OUT_PREFIX}/") and not stage_a_done:
        return False
    return FB.allowed(key, names)
