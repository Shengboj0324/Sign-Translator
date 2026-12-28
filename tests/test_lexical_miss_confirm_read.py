"""The lexical-miss confirmation read (scripts/lexical_miss_confirm_read.py, runpod/fleet/lexical_miss_confirm.sh,
reports/lexical_miss_confirm_rule.md, a draft until declared) and the wrist-guard history (scripts/wrist_guard_history.py): the
rebinding and its restoration, the frozen lever, the store, the exclusions, the wrist non-inferiority guard and its place in the verdict,
every job step end to end, the rule and the job. No R2, no GPU, no instrument."""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tests")]
import lexical_miss_confirm_read as Y  # noqa: E402
import lexical_miss_read as X  # noqa: E402
import meaning_pack_read as MPR  # noqa: E402
import w5_variant_verdict as W5  # noqa: E402
import wrist_guard_history as H  # noqa: E402
import test_lexical_miss_read as TX  # noqa: E402

small_concept_map = TX.small_concept_map                       # the same small concept map in every test here (autouse fixture)


def test_bound_rebinds_the_lexical_miss_read_and_restores_it():
    before = {k: getattr(X, k) for k in list(Y.NAMES) + list(Y.FUNCTIONS)}
    names = dict(X.NAMES)
    with Y.bound():
        assert X.PREFIX == Y.PREFIX and X.NAMES["PREFIX"] == Y.PREFIX and X.verdict is Y.verdict and X.SET_SALT == "lexical-miss-confirm"
        with X.bound():
            assert MPR.PREFIX == Y.PREFIX and MPR.verdict is Y.verdict and MPR.SET_SENTENCES == Y.SET_SENTENCES
        assert MPR.PREFIX.endswith("/meaning-pack-read")
    assert all(getattr(X, k) is v for k, v in before.items()) and X.NAMES == names and X.PREFIX.endswith("/lexical-miss-read")
    with pytest.raises(RuntimeError):
        with Y.bound():
            raise RuntimeError("x")
    assert X.PREFIX.endswith("/lexical-miss-read") and X.NAMES == names


def test_lever_l_is_frozen_at_the_lexical_miss_reads_declaration(monkeypatch):
    Y.check_frozen()
    for f, pin in Y.FROZEN.items():
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == pin
    monkeypatch.setitem(Y.FROZEN, "signtranslator/generation/lexical_miss.py", "0" * 64)
    with pytest.raises(SystemExit, match="frozen"):
        Y.check_frozen()


@pytest.mark.parametrize("key,ok", [(f"{X.PREFIX}/draws/draw201/run-draw201.json", False), (f"{X.PREFIX}/inputs/entries.json", False),
                                    (f"{X.PREFIX}/caches/draw201/index.json", False), (X.SET_KEY, True), (f"{X.PREFIX}/verdict.json", True),
                                    (f"{Y.PREFIX}/draws/draw201/control.json", True), (f"{X.MP_PREFIX}/draws/draw201/run-draw201.json", False),
                                    (X.MP_VERDICT[0], True)])
def test_the_store_opens_only_the_lexical_miss_reads_set_and_verdict(key, ok):
    assert Y.allowed(key) is ok
    with Y.bound():
        assert X.allowed(key) is ok
        with X.bound():
            assert MPR.allowed(key) is ok


def test_the_exclusions_add_the_lexical_miss_set(monkeypatch):
    recs = [dict(id=f"openasl-c{i}", text=f"we go home {i}", video="v") for i in range(3)]
    monkeypatch.setattr(Y, "LM_SET", (X.SET_KEY, "s", 3))
    monkeypatch.setattr(Y, "lm_set", lambda store: dict(records=recs))
    monkeypatch.setattr(Y, "_X_EXCLUSIONS", lambda store: ({"a": {"x"}}, {"v9"}))
    monkeypatch.setattr(Y, "_X_READ_CLIPS", lambda store: {"z"})
    texts, videos = Y.exclusions(None)
    assert texts["lexical-miss"] == {"we go home 0", "we go home 1", "we go home 2"} and videos == {"v9"}
    assert Y.read_clips(None) == {"z", "c0", "c1", "c2"}
    with Y.bound():
        assert X.exclusions is Y.exclusions and X.read_clips is Y.read_clips


def test_the_payload_names_the_lexical_miss_set():
    with Y.bound():
        p = X.stratum_payload("natural", [], {})
    assert "lexical-miss read's set" in p["rule"] and p["pins"]["lexical_miss_set"] == X.SET_SHA and p["set"] == "openasl-unread-pool-5"


# ---- the wrist guard -------------------------------------------------------------------------------------------------------------

def test_the_margins_are_two_and_a_half_percent_of_the_span():
    for s in Y.WRIST_SIDES:
        lo, hi = W5.SPAN["raw"][s]
        assert Y.WRIST_MARGIN[s] == round(.025 * (hi - lo), 5) == H.margin("raw", s)
    assert Y.WRIST_MARGIN == {"pooled": .01716, "left": .01763, "right": .02031}


def shards_with(left_shift=0., base_level=1.7, noise=.002, n=40, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for k in X.DRAWS:
        rows = []
        for i in range(n):
            w = {}
            for f in (X.BASE, X.ARM):
                bump = left_shift if f == X.ARM and i % 2 == 0 else 0.
                w[f] = {rate: {s: base_level + (bump if s == "left" else 0.) + rng.normal() * noise for s in Y.WRIST_SIDES} for rate in ("raw", "3hz")}
            rows.append(dict(id=f"n{i}", stratum="natural", forms={f: dict(wrist=w[f]) for f in (X.BASE, X.ARM)}))
        out[k] = dict(rows=rows)
    return out


RECS = [dict(id=f"n{i}", video=f"v{i // 3}", stratum="natural") for i in range(40)]


def test_the_guard_tolerates_a_change_within_the_margin_and_refuses_one_beyond():
    idx = list(range(40))
    g = Y.wrist_guard(shards_with(left_shift=.01), RECS, X.ARM, X.BASE, idx, boot=500)          # +0.005 on average, base above the span
    assert g["passes"] and g["readings"]["raw"]["left"]["base_side"] == "above" and 0 < g["readings"]["raw"]["left"]["difference"] < .01
    floor = MPR.S.wrist_floor({r: {s: 1.7 for s in Y.WRIST_SIDES} for r in ("raw", "3hz")},
                              {r: {s: 1.705 if s == "left" else 1.7 for s in Y.WRIST_SIDES} for r in ("raw", "3hz")})
    assert floor["passes"] is False                                                               # W5's floor refuses the same change
    g = Y.wrist_guard(shards_with(left_shift=.06), RECS, X.ARM, X.BASE, idx, boot=500)          # +0.03 on average: beyond 0.0176
    assert not g["passes"] and not g["readings"]["raw"]["left"]["holds"] and g["readings"]["raw"]["pooled"]["holds"]


def test_the_guard_reads_the_side_away_from_the_span():
    idx = list(range(40))
    below = Y.wrist_guard(shards_with(left_shift=-.06, base_level=.5), RECS, X.ARM, X.BASE, idx, boot=500)
    assert below["readings"]["raw"]["left"]["base_side"] == "below" and not below["readings"]["raw"]["left"]["holds"]
    up_from_below = Y.wrist_guard(shards_with(left_shift=.06, base_level=.5), RECS, X.ARM, X.BASE, idx, boot=500)
    assert up_from_below["readings"]["raw"]["left"]["holds"]                                       # toward the span: allowed
    down_from_above = Y.wrist_guard(shards_with(left_shift=-.06), RECS, X.ARM, X.BASE, idx, boot=500)
    assert down_from_above["readings"]["raw"]["left"]["holds"]


def test_inside_the_span_a_move_that_stays_within_delta_of_it_holds():
    idx = list(range(40))
    inside = Y.wrist_guard(shards_with(left_shift=-.06, base_level=1.2), RECS, X.ARM, X.BASE, idx, boot=500)
    assert inside["readings"]["raw"]["left"]["base_side"] == "inside" and inside["readings"]["raw"]["left"]["holds"]    # stays inside
    near_top = Y.wrist_guard(shards_with(left_shift=.1, base_level=1.6), RECS, X.ARM, X.BASE, idx, boot=500)          # +0.05: leaves it
    assert near_top["readings"]["raw"]["left"]["base_side"] == "inside" and not near_top["readings"]["raw"]["left"]["holds"]
    near_bottom = Y.wrist_guard(shards_with(left_shift=-.1, base_level=.93), RECS, X.ARM, X.BASE, idx, boot=500)
    assert not near_bottom["readings"]["raw"]["left"]["holds"]
    assert H.side_rule(1.2, -.3, .4, (.91, 1.615), .0176) == ("inside", True)
    assert H.side_rule(1.2, -.31, .4, (.91, 1.615), .0176) == ("inside", False)
    assert H.side_rule(1.6, 0., .033, (.91, 1.615), .0176) == ("inside", False)
    assert H.side_rule(1.6, 0., .032, (.91, 1.615), .0176) == ("inside", True)
    assert H.side_rule(.95, -.058, 0., (.91, 1.615), .0176) == ("inside", False)
    assert H.side_rule(1.7, -9, .0176, (.91, 1.615), .0176) == ("above", True)
    assert H.side_rule(.8, -.0177, 9, (.91, 1.615), .0176) == ("below", False)


def test_the_side_comes_from_the_base_not_the_arm():
    idx = list(range(40))
    g = Y.wrist_guard(shards_with(left_shift=.06, base_level=1.59), RECS, X.ARM, X.BASE, idx, boot=500)   # base inside, arm above
    r = g["readings"]["raw"]["left"]
    assert r["base_side"] == "inside" and r["difference"] > Y.WRIST_MARGIN["left"] and r["holds"]           # within delta of the span
    assert r["base"] + r["difference"] > W5.SPAN["raw"]["left"][1]                                      # the arm itself lies above it


def test_the_bound_is_the_upper_one_and_at_the_rules_level():
    import modality_read as M
    idx = list(range(40))
    s = shards_with(left_shift=.032, noise=.05, seed=3)
    g = Y.wrist_guard(s, RECS, X.ARM, X.BASE, idx, boot=500)["readings"]["raw"]["left"]
    D = Y.wrist_matrix(s, X.ARM, "raw", "left", idx) - Y.wrist_matrix(s, X.BASE, "raw", "left", idx)
    rs = MPR.resamples_of(RECS, idx, 500)
    assert g["upper"] == round(float(-M.twoway(-D, rs, level=.025)["lower_adjusted"]), 6)
    assert g["lower"] == round(float(M.twoway(D, rs, level=.025)["lower_adjusted"]), 6)
    assert g["lower"] < Y.WRIST_MARGIN["left"] < g["upper"] and not g["holds"]        # the upper bound decides above the span


def test_missing_readings_are_left_out_not_counted_as_zero():
    idx = list(range(40))
    s = shards_with()
    for k in X.DRAWS:
        for i in (1, 3, 5):
            s[k]["rows"][i]["forms"][X.BASE]["wrist"]["raw"]["left"] = None
    g = Y.wrist_guard(s, RECS, X.ARM, X.BASE, idx, boot=300)
    assert g["readings"]["raw"]["left"]["holds"] and abs(g["readings"]["raw"]["left"]["difference"]) < .005


def test_3hz_readings_decide_nothing():
    idx = list(range(40))
    s = shards_with()
    for k in X.DRAWS:
        for i, r in enumerate(s[k]["rows"]):
            if i % 2 == 0:
                r["forms"][X.ARM]["wrist"]["3hz"]["left"] += .2
    g = Y.wrist_guard(s, RECS, X.ARM, X.BASE, idx, boot=300)
    assert g["passes"] and not g["readings"]["3hz"]["left"]["holds"] and g["readings"]["3hz"]["left"]["decides"] is False


def test_the_verdict_replaces_the_floor_by_the_guard(monkeypatch):
    base = TX.decide(delta=.05, wrist=.5)                                       # the lexical-miss read: the floor refuses a large rise
    assert base["primary"]["checks"]["wrist_floor"] is False
    with Y.bound():
        out = TX.decide(delta=.05, wrist=.5)
    assert "wrist_floor" not in out["primary"]["checks"] and out["primary"]["checks"]["wrist_noninferior"] is False and not out["adopted"]
    assert out["primary"]["wrist_floor_report_only"]["passes"] is False and "fails the confirmation" in out["outcome"]
    assert out["headline"]["superiority_claimed"] is False
    with Y.bound():
        out = TX.decide(delta=.05, wrist=.012)                                   # +0.002 on half: within every margin
    assert out["primary"]["checks"]["wrist_noninferior"] is True and out["adopted"] and out["primary"]["wrist_floor_report_only"]["passes"] is False
    assert out["primary"]["superior"] is True and out["headline"]["superiority_claimed"] is True        # this read's guards, not the floor
    assert out["rule"]["wrist_margin"] == Y.WRIST_MARGIN and out["kind"] == "lexical-miss-confirm-verdict"
    assert "same video population as the first read" in out["estimand"]
    assert out["wrist_drift"]["ledger"]["kind"] == "wrist-drift-ledger" and set(out["wrist_drift"]["this_lever"]["change"]) == set(Y.WRIST_SIDES)


def test_the_guard_reads_the_natural_set_not_the_changed_subset():
    with Y.bound():
        out = TX.decide(delta=.05, wrist=.035)                                   # +0.025 on the changed half: +0.0125 on the natural set
    g = out["primary"]["wrist_guard"]["readings"]["raw"]
    assert out["primary"]["checks"]["wrist_noninferior"] is True and abs(g["left"]["difference"] - .0125) < .001


def test_the_override_keeps_every_other_guard():
    with Y.bound():
        out = TX.decide(delta=-.05, every=5)                                     # only the changed-subset guard fails
    checks = out["primary"]["checks"]
    assert {"non_inferior", "changed_subset", "changed_subset_specific", "sentence_specific", "spotting_guard", "bleu_guard",
            "wrist_noninferior"} == set(checks)
    assert checks["changed_subset"] is False and not out["adopted"] and checks["non_inferior"] is True


def test_the_rule_constants_carry_the_margin_the_frozen_lever_and_the_ledger():
    c = Y.rule_constants()
    assert c["wrist_margin"] == Y.WRIST_MARGIN and c["wrist_margin_fraction"] == .025 and c["wrist_rate"] == "raw" and c["frozen"] == Y.FROZEN
    assert c["wrist_drift_ledger_sha256"] == hashlib.sha256((ROOT / Y.LEDGER_FILE).read_bytes()).hexdigest()
    with Y.bound():
        assert X.rule_constants() == c


def test_main_refuses_a_changed_lever_before_anything_else(monkeypatch, tmp_path):
    monkeypatch.setitem(Y.FROZEN, "signtranslator/planning/proper_nouns.py", "0" * 64)
    with pytest.raises(SystemExit, match="frozen"):
        Y.main(["exists", "--key", f"{Y.PREFIX}/x", "--store", f"dir:{tmp_path}"])


def test_the_ledger_sums_the_adopted_levers():
    led = json.loads((ROOT / Y.LEDGER_FILE).read_text())
    rows = [r for r in led["rows"] if r["change"]]
    assert [r["lever"].split()[0] for r in led["rows"]] == ["F", "Vt", "T*", "P"]
    for s in Y.WRIST_SIDES:
        assert abs(sum(r["change"][s] for r in rows) - led["cumulative"][s]) < 1e-5
    assert led["release_bar"]["met"] is False and led["outside_span"]["right"] == 0


# ---- end to end ------------------------------------------------------------------------------------------------------------------

def test_every_job_step_runs_end_to_end_on_a_local_store(tmp_path, monkeypatch, capsys):
    out = TX.run_end_to_end(tmp_path, monkeypatch, capsys, Y)
    assert out["primary"]["checks"]["wrist_noninferior"] is True and "wrist_floor" not in out["primary"]["checks"]
    assert X.PREFIX.endswith("/lexical-miss-read") and MPR.PREFIX.endswith("/meaning-pack-read")


# ---- the history, the rule, the job ----------------------------------------------------------------------------------------------

def test_the_history_never_reads_the_lexical_miss_read():
    assert "lexical-miss-read" not in H.COMPARISONS
    hist = json.loads((ROOT / Y.HISTORY_FILE).read_text())
    assert set(hist["reads"]) == set(H.COMPARISONS) and hist["margins"] == Y.WRIST_MARGIN and hist["margin_fraction"] == Y.MARGIN_FRACTION
    assert all(not k.startswith("lexical-miss-read") for k in hist.get("inputs") or {})


def test_the_committed_set_figures_agree_with_the_code():
    dry = json.loads((ROOT / "reports/lexical_miss_confirm_dry_run.json").read_text())
    assert dry["set"]["sha256"] == Y.SET_SHA and dry["set"]["sentences"] == Y.SET_SENTENCES and dry["set"]["per_video"] == Y.PER_VIDEO
    assert dry["disjoint_all_zero"] is True and dry["disjoint"]["lexical-miss"]["texts"] == 0 and dry["disjoint"]["lexical-miss"]["clips"] == 0
    power = json.loads((ROOT / "reports/lexical_miss_confirm_power.json").read_text())
    assert power["set_sha256"] == Y.SET_SHA and power["sentences"] == Y.SET_SENTENCES and power["reps"] == 1000


def test_the_rule_is_declared_and_names_its_constants(tmp_path):
    text = Y.RULE.read_text()
    assert "DRAFT" not in text.upper()[:4000] and "**Declared 2026-12-28 04:40 UTC**" in text
    sha = hashlib.sha256(Y.RULE.read_bytes()).hexdigest()
    assert Y.check_declared(sha) == sha                                   # declared 2026-12-28 04:40 UTC
    with pytest.raises(SystemExit):
        Y.check_declared("0" * 64)
    draft = tmp_path / "rule.md"
    draft.write_text("**DRAFT: not yet declared.**\n" + text)
    with pytest.raises(SystemExit):
        Y.check_declared(hashlib.sha256(draft.read_bytes()).hexdigest(), rule=draft)
    for value in (Y.SET_SHA, "2,216", "at most 3 per video", "−0.015", "−0.03", "−0.50", "−0.02", "10,000", "2.5%", "0.01716", "0.01763",
                  "0.02031", "motivated by", "ae79cc64"):
        assert value in text, value


def test_the_job_is_the_lexical_miss_jobs_with_this_reads_names():
    job = (ROOT / Y.JOB_FILE).read_text()
    assert "T=scripts/lexical_miss_confirm_read.py" in job and "D=$O/round20/lexical-miss-confirm" in job and "LEXICAL-MISS-CONFIRM-DONE" in job
    assert not re.search(r"\bLM_", job) and "lexical_miss_read.py" not in job.split("\n[ -f")[1]
    src = (ROOT / X.JOB_FILE).read_text()
    norm = lambda s: [ln for ln in s[s.index('[ -f "${R2ENV'):].splitlines() if ln and not ln.startswith("#")]    # noqa: E731
    swapped = [ln.replace("LEXICAL-MISS-READ-DONE", "LEXICAL-MISS-CONFIRM-DONE").replace("lexical-miss-read", "lexical-miss-confirm")
               .replace("lexical_miss_read.sh", "lexical_miss_confirm.sh").replace("lexical_miss_read.py", "lexical_miss_confirm_read.py")
               .replace("lexical_miss_read.log", "lexical_miss_confirm.log") for ln in norm(src)]
    assert norm(job) == [re.sub(r"\bLM_", "LC_", ln) for ln in swapped]
