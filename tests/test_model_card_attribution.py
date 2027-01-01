"""docs/MODEL_CARD.md carries the ASLLRP attribution exactly as approved (2026-12-29) and kept in
scripts/build_model_card.py, and states the clean-retrain estimates of both sources (issue I067)."""
from pathlib import Path

import scripts.build_model_card as B

ROOT = Path(__file__).resolve().parents[1]
CARD = (ROOT / "docs" / "MODEL_CARD.md").read_text()


def test_the_approved_asllrp_attribution_is_in_the_model_card_verbatim():
    assert B.ASLLRP_ATTRIBUTION in CARD
    assert "https://dai.cs.rutgers.edu/dai/s/dai" in B.ASLLRP_ATTRIBUTION
    assert "https://www.sign-lang.uni-hamburg.de/lrec/pub/12011.html" in B.ASLLRP_ATTRIBUTION
    assert "Whether it covers this generator has not been asked" not in CARD


def test_the_clean_retrain_cost_matches_its_sources():
    audit = (ROOT / "reports" / "release_licence_audit.md").read_text()
    plan = (ROOT / "reports" / "research" / "clean_retrain_plan.md").read_text()
    assert "90–130 L40S hours" in audit and "\\$80–140" in audit
    assert "**≈ 346**" in plan and "**≈ $380** (range $330–420" in plan and "≈ 125–155 | ≈ $135–170" in plan
    for s in ("90–130 L40S hours ($80–140)", "about 346 L40S hours, about $380 (range $330–420)",
              "about 125–155 hours ($135–170)", "costs about $8"):
        assert s in CARD.replace("\n", " "), s
