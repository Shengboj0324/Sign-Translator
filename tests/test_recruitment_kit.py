"""The recruitment flyer is read by people who may become raters or the negation checker, so it keeps the pilot's
blinding, names no technical method, and links nothing that shows generated clips (reviewer_package/recruitment/README.md)."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KIT = ROOT / "reviewer_package/recruitment"
PUBLIC = ["FLYER.md", "flyer_tabs.html"]


@pytest.mark.parametrize("name", PUBLIC)
def test_the_flyer_keeps_the_blinding_and_names_no_method(name):
    text = (KIT / name).read_text().lower()
    for word in ("shuffl", "scrambl", "permut", "word order", "word-order", "english order", "oracle", "composition",
                 "stitch", "word-for-word", "word by word", "real clip", "generated", "control", "avatar",
                 "artificial", "machine learning", "neural", "model", "github", "http", "www.", ".gif", ".png", ".jpg",
                 "<img"):
        assert word not in text, word
    assert not re.search(r"\bai\b", text)


def test_the_flyer_states_what_the_owner_asked_for():
    text = (KIT / "FLYER.md").read_text()
    for needed in ("$35 per hour", "30 to 60 minutes", "At home", "ASL video replies are welcome", "[project email]",
                   "18 or older", "Your name is never on your answers", "stop at any time", "Adult supervisor"):
        assert needed in text, needed


def test_filled_recruitment_records_are_ignored():
    rules = (KIT / ".gitignore").read_text().split()
    for pattern in ("*_PRIVATE*", "signup_responses*", "contact_log*", "receipts/", "*.mp4", "*.mov"):
        assert pattern in rules, pattern
    header = (KIT / "tracker_template.csv").read_text().splitlines()[0].split(",")
    assert "name" not in header and "contact" not in header and header[0] == "code"
