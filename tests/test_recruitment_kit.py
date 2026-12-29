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
    for needed in ("$35 per hour", "about 30 to 60 minutes each", "At home", "any time you like",
                   "Before you agree, I tell you exactly how much time your part takes", "ASL video replies are welcome",
                   "[project email]", "18 or older", "Your name is never on your answers", "stop at any time",
                   "Adult supervisor"):
        assert needed in text, needed


def test_the_flyer_and_script_keep_time_short_and_screening_gives_the_totals():
    """Owner, 2026-12-29: lead with short sessions; the long per-study totals are given at screening, before consent."""
    flyer = (KIT / "FLYER.md").read_text()
    for total in ("2½", "2.5", "8.3", "hours"):
        assert total not in flyer, total
    guide = (KIT / "APPROACH_GUIDE.md").read_text()
    script = guide[guide.index("## 4."):guide.index("## 5.")]
    email = guide[guide.index("## 6."):guide.index("## 7.")]
    for part in (script, email):
        assert "30 to 60 minutes" in part and "2.5" not in part and "8.3" not in part and "2½" not in part
    screening = (KIT / "SCREENING_CHECKLIST.md").read_text()
    assert "before they agree" in screening and "2.5 hours" in screening and "8.3 hours" in screening
    assert "exactly how much time" in (KIT / "SIGNUP_FORM_TEMPLATE.md").read_text()


RATE_DOCS = ["reviewer_package/recruitment/FLYER.md", "reviewer_package/recruitment/APPROACH_GUIDE.md",
             "reviewer_package/recruitment/SIGNUP_FORM_TEMPLATE.md", "reviewer_package/recruitment/SCREENING_CHECKLIST.md",
             "reviewer_package/recruitment/SAFETY_AND_ETHICS.md", "reviewer_package/CONSENT_FORM.md",
             "reviewer_package/CHECKER_CONSENT_FORM.md", "reviewer_package/FOR_REVIEWERS.md", "reviewer_package/CHECKER_GUIDE.md",
             "reviewer_package/OPERATOR_GUIDE.md", "docs/HUMAN_EVALUATION_PROTOCOL.md"]


@pytest.mark.parametrize("name", RATE_DOCS)
def test_one_pay_rate_everywhere(name):
    """Owner, 2026-12-29: $35 per hour in every reviewer-facing and planning document."""
    text = (ROOT / name).read_text()
    assert "$35 per hour" in text
    rates = re.findall(r"\$(\d+)(?:\s*/\s*h\b| per hour| an hour)", text)
    assert rates and set(rates) == {"35"}, rates


def test_no_other_rate_or_old_budget_in_the_package():
    texts = [p.read_text() for p in (ROOT / "reviewer_package").rglob("*.md")]
    texts.append((ROOT / "docs/HUMAN_EVALUATION_PROTOCOL.md").read_text())
    for text in texts:
        assert not re.search(r"\$(?!35\b)\d+\s*(?:/\s*h\b|per hour|an hour)", text)
        for old in ("$3,800", "$3,000", "$800", "$640", "$2,400", "$2,615"):
            assert old not in text, old
    guide = (ROOT / "reviewer_package/OPERATOR_GUIDE.md").read_text()
    for figure in ("$700", "$2,625", "$3,325", "$560", "$2,100", "$875"):
        assert figure in guide, figure


def test_filled_recruitment_records_are_ignored():
    rules = (KIT / ".gitignore").read_text().split()
    for pattern in ("*_PRIVATE*", "signup_responses*", "contact_log*", "receipts/", "*.mp4", "*.mov"):
        assert pattern in rules, pattern
    header = (KIT / "tracker_template.csv").read_text().splitlines()[0].split(",")
    assert "name" not in header and "contact" not in header and header[0] == "code"
