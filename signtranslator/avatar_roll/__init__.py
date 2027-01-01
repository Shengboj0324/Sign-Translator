"""Opt-in forearm roll fix for RC0's avatar (outside RC0's avatar code closure; see :mod:`.forearm_roll`)."""
from .forearm_roll import (  # noqa: F401
    ROLL_RANGE_DEG, SIDE_SIGN, fix_forearm_roll, limit_roll, rc0_forearm_twist, rest_anatomical_roll, roll_plan, wrap,
)
