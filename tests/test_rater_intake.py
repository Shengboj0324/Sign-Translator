"""Self-paced rater forms (scripts/rater_intake.py): synthetic packets and forms only, never a real rater's data."""
import csv
import datetime
import hashlib
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import openpyxl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rater_intake as ri  # noqa: E402
from build_human_eval_packet import main as packet_main  # noqa: E402
from signtranslator.eval_framework.human_study import (STAGE1_COLUMNS, STAGE2_COLUMNS, key_sha256, read_stages,  # noqa: E402
                                                       write_stage1_sheet)

R01, R02, CHECKER, EXCLUDED = "a" * 64, "b" * 64, "c" * 64, "d" * 64
PER_GROUP = 6


def make_key(tmp_path, *, groups=2):
    items = []
    for g in range(groups):
        for p in range(PER_GROUP):
            item_id = hashlib.sha256(f"{g}-{p}".encode()).hexdigest()[:32]
            items.append(dict(item_id=item_id, group=g, position=p, system=("real", "arm")[p % 2], correct="b",
                              options=[f"= option {g}{p} a", f"café, {g}{p} b", f"“quoted” {g}{p} c", f"option {g}{p} d"],
                              delivered_sha256=hashlib.sha256(item_id.encode()).hexdigest()))
    items.reverse()                                                          # presentation order comes from position, not file order
    key = dict(stages=2, groups=groups, items=items, systems=["real", "arm"], negation_checkers=[CHECKER], excluded_raters=[EXCLUDED])
    path = tmp_path / "key.json"
    path.write_text(json.dumps(dict(key, key_sha256=key_sha256(key)), indent=1, sort_keys=True))
    zips = {}
    for g in range(groups):
        zips[g] = tmp_path / f"group-{g}.zip"
        with zipfile.ZipFile(zips[g], "w") as z:
            for i in items:
                if i["group"] == g:
                    z.writestr(f"group-{g}/{i['item_id']}.mp4", i["item_id"].encode())
    return key, path, zips


def make_roster(tmp_path):
    roster = {"R01": dict(name="Test Person One", email="one@example.invalid", reviewer_sha256=R01, group=0, role="pilot rater"),
              "R02": dict(name="Test Person Two", email="two@example.invalid", reviewer_sha256=R02, group=1, role="pilot rater"),
              "R03": dict(name="Test Person Three", email="three@example.invalid", reviewer_sha256="3" * 64, group=0, role="pilot rater"),
              "R04": dict(name="Test Person Four", email="four@example.invalid", reviewer_sha256="4" * 64, group=1, role="pilot rater"),
              "K01": dict(name="Test Checker", email="k@example.invalid", reviewer_sha256=CHECKER, group=0, role="checker"),
              "R09": dict(name="Test Main", email="m@example.invalid", reviewer_sha256="e" * 64, group=0, role="main rater")}
    path = tmp_path / "roster_private.json"
    path.write_text(json.dumps(roster))
    return path


def base(key_path, roster_path, rater="R01"):
    return ["--key", str(key_path), "--roster-private", str(roster_path), "--rater", rater]


@pytest.fixture
def study(tmp_path):
    key, key_path, zips = make_key(tmp_path)
    roster_path = make_roster(tmp_path)
    out = tmp_path / "delivery" / "R01"
    assert ri.main(["make-form", *base(key_path, roster_path), "--contact", "CONTACT", "--videos-zip", str(zips[0]), "--output-dir", str(out)]) == 0
    paths = ri.part1_paths(out, "R01")
    return dict(tmp=tmp_path, key=key, key_path=key_path, roster=roster_path, zips=zips, paths=paths)


ANSWERS = {  # position: (B, C, D, E, F, G, H) as a rater might type them
    1: ("Yes", "I go store", "Statement", "No", "No", 4, None),
    2: (" yes ", "WHERE YOU LIVE", "wh - question", "NO", "yes", 3.0, "fast hands"),
    3: ("No", None, None, None, None, None, "did not play"),
    4: ("YES", 5, "Yes/No question", "no", "No", "2", None),
    5: ("Yes", "  café, “quoted”\nsecond line ", "Rhetorical  question", "Yes", "No", 1, None),
    6: ("Yes", "the end", "Statement", "No", "No", 5, None),
}
OPERATOR = {  # the same answers as the owner would type them into the packet's sheet.csv (OPERATOR_GUIDE.md section 5)
    1: dict(viewable="yes", translation="I go store", sentence_type="Statement", negated="no", topic="no", naturalness="4", notes=""),
    2: dict(viewable="yes", translation="WHERE YOU LIVE", sentence_type="Wh-question", negated="no", topic="yes", naturalness="3",
            notes="fast hands"),
    3: dict(viewable="no", translation="", sentence_type="", negated="", topic="", naturalness="", notes="did not play"),
    4: dict(viewable="yes", translation="5", sentence_type="Yes/no question", negated="no", topic="no", naturalness="2", notes=""),
    5: dict(viewable="yes", translation="café, “quoted”\nsecond line", sentence_type="Rhetorical question", negated="yes", topic="no",
            naturalness="1", notes=""),
    6: dict(viewable="yes", translation="the end", sentence_type="Statement", negated="no", topic="no", naturalness="5", notes=""),
}


def fill(form: Path, target: Path, answers=ANSWERS, edit=None) -> Path:
    book = openpyxl.load_workbook(form)
    sheet = book["Answers"]
    for position, cells in answers.items():
        for c, value in enumerate(cells, 2):
            sheet.cell(ri.FIRST_ROW + position - 1, c, value)
    if edit:
        edit(sheet)
    book.save(target)
    return target


def operator_stage1(key, group, reviewer, answers=OPERATOR) -> str:
    rows = list(csv.DictReader(io.StringIO(write_stage1_sheet(key, group))))
    for n, row in enumerate(rows, 1):
        row.update(answers.get(n, {}), reviewer_sha256=reviewer)
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=STAGE1_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def stage1_args(s, form, out, *extra, map_path=None, rater="R01"):
    return ["stage1", *base(s["key_path"], s["roster"], rater), "--map", str(map_path or s["paths"]["map"]), "--form", str(form),
            "--output-dir", str(out), *extra]


# ---- make-form ------------------------------------------------------------------------------------------------------------------

def test_part1_form_reproduces_the_form_r01_was_sent():
    """R01's form was made by hand on 2026-12-02: every part of the workbook is reproduced byte for byte but its creation time. The
    hashes are of parts that hold no private data (the help sheet's contact replaced by CONTACT)."""
    form = zipfile.ZipFile(io.BytesIO(ri.part1_form("R01", 60, "CONTACT")))
    pinned = {"xl/worksheets/sheet1.xml": "0173284246cb689ad578fad597e36a62baf6b205c79ec5f2dae324e7a2212d5f",
              "xl/worksheets/sheet2.xml": "8ec77c571bf54e8ce4de16206f065af0c62f8457868b19b42a8bd40d9072a36f",
              "xl/styles.xml": "0ec6049ba684e79ff01760edbe24070838ec592a4c0ea563c49bd45008e0e2a3",
              "xl/workbook.xml": "2fdc7819e4f8814b21a3786c8d48c1f0f96179846517f52c5db9639a120d2543"}
    assert {name: hashlib.sha256(form.read(name)).hexdigest() for name in pinned} == pinned
    assert form.namelist() == ["docProps/app.xml", "docProps/core.xml", "xl/theme/theme1.xml", "xl/worksheets/sheet1.xml",
                               "xl/worksheets/sheet2.xml", "xl/styles.xml", "_rels/.rels", "xl/workbook.xml", "xl/_rels/workbook.xml.rels",
                               "[Content_Types].xml"]


def test_make_form_writes_map_form_and_videos(study, capsys):
    s, paths = study, study["paths"]
    items = sorted((i for i in s["key"]["items"] if i["group"] == 0), key=lambda i: i["position"])
    assert paths["map"].read_bytes() == ("position,video_name,item_id\r\n" + "".join(
        f"{n},Video {n:02d}.mp4,{i['item_id']}\r\n" for n, i in enumerate(items, 1))).encode()
    assert not str(paths["map"]).startswith(str(paths["folder"]))                        # the map never goes in the shared folder
    assert sorted(p.name for p in paths["videos"].iterdir()) == [f"Video {n:02d}.mp4" for n in range(1, PER_GROUP + 1)]
    assert (paths["videos"] / "Video 01.mp4").read_bytes() == items[0]["item_id"].encode()
    sheet = openpyxl.load_workbook(paths["form"])["Answers"]
    assert [sheet.cell(4, c).value for c in range(1, 9)] == list(ri.PART1_HEADER)
    assert [sheet.cell(5 + n, 1).value for n in range(PER_GROUP)] == [f"Video {n:02d}" for n in range(1, PER_GROUP + 1)]
    text = "".join(zipfile.ZipFile(paths["form"]).read(n).decode() for n in zipfile.ZipFile(paths["form"]).namelist())
    assert not any(i["item_id"] in text for i in s["key"]["items"])                       # no item id reaches the rater
    printed = capsys.readouterr().out
    for secret in ("Test Person", "example.invalid", R01):
        assert secret not in printed and secret not in text
    with pytest.raises(SystemExit, match="made once"):
        ri.main(["make-form", *base(s["key_path"], s["roster"]), "--contact", "CONTACT", "--output-dir", str(paths["map"].parent)])


def test_make_form_refusals(tmp_path):
    key, key_path, zips = make_key(tmp_path)
    roster = make_roster(tmp_path)
    with pytest.raises(SystemExit, match="is it group 0"):
        ri.main(["make-form", *base(key_path, roster), "--contact", "x", "--videos-zip", str(zips[1]), "--output-dir", str(tmp_path / "o1")])
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as z:
        for i in key["items"]:
            if i["group"] == 0:
                z.writestr(f"group-0/{i['item_id']}.mp4", b"not the delivered video")
    with pytest.raises(SystemExit, match="delivered_sha256"):
        ri.main(["make-form", *base(key_path, roster), "--contact", "x", "--videos-zip", str(tmp_path / "bad.zip"), "--output-dir", str(tmp_path / "o2")])
    assert not (tmp_path / "o1").exists() and not (tmp_path / "o2").exists()               # nothing written on a refusal
    with pytest.raises(SystemExit, match="checker cannot be a rater"):
        ri.main(["make-form", *base(key_path, roster, "K01"), "--contact", "x", "--output-dir", str(tmp_path / "o3")])
    data = json.loads(roster.read_text())
    data["R03"] = dict(reviewer_sha256=EXCLUDED, group=0, role="pilot rater")
    roster.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="excluded"):
        ri.main(["make-form", *base(key_path, roster, "R03"), "--contact", "x", "--output-dir", str(tmp_path / "o4")])
    for barred in (CHECKER, EXCLUDED):                                                       # another pilot entry with a barred key
        data["R03"] = dict(reviewer_sha256=barred, group=1, role="pilot rater")
        roster.write_text(json.dumps(data))
        with pytest.raises(SystemExit, match="cannot be on the study roster"):
            ri.main(["make-form", *base(key_path, roster), "--contact", "x", "--output-dir", str(tmp_path / "o4b")])
    data["R03"] = dict(reviewer_sha256=R01, group=0, role="pilot rater")
    roster.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="same reviewer key"):
        ri.main(["make-form", *base(key_path, roster), "--contact", "x", "--output-dir", str(tmp_path / "o5")])
    data["R03"] = dict(reviewer_sha256="f" * 64, group=5, role="pilot rater")
    roster.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match="group must be one of"):
        ri.main(["make-form", *base(key_path, roster, "R03"), "--contact", "x", "--output-dir", str(tmp_path / "o6")])
    with pytest.raises(SystemExit, match="no entry for rater"):
        ri.main(["make-form", *base(key_path, roster, "R77"), "--contact", "x", "--output-dir", str(tmp_path / "o7")])
    tampered = json.loads(key_path.read_text())
    tampered["items"][0]["correct"] = "c"
    key_path.write_text(json.dumps(tampered))
    with pytest.raises(SystemExit, match="recorded hash"):
        ri.main(["make-form", *base(key_path, roster), "--contact", "x", "--output-dir", str(tmp_path / "o8")])


# ---- the whole round trip, against the operator's flow ----------------------------------------------------------------------------

def test_round_trip_is_byte_identical_to_the_operator_flow(study, capsys):
    s, tmp = study, study["tmp"]
    returned = fill(s["paths"]["form"], tmp / "returned part 1.xlsx")
    intake = tmp / "returns" / "R01"
    assert ri.main(stage1_args(s, returned, intake)) == 0
    printed = capsys.readouterr().out
    sheet = intake / "stage1-R01.csv"
    by_hand = operator_stage1(s["key"], 0, R01)
    assert sheet.read_text() == by_hand and sheet.read_bytes() == by_hand.encode()
    assert json.loads((intake / "study_roster.json").read_text()) == {R01: 0, R02: 1, "3" * 64: 0, "4" * 64: 1}   # pilot raters, by key
    assert "Not yet" not in printed
    for secret in ("Test Person", "example.invalid"):
        assert secret not in printed
    command = printed.split("Release stage 2 (stage 1 is final from then on):\n  ")[1].splitlines()[0]
    argv = command.split()[2:]
    assert argv[0] == "how2sign-stage2" and "--partial" not in argv
    # how2sign-stage2 on the intake's sheet, and on the operator's own sheet, release the same stage 2, byte for byte
    assert packet_main(argv) == 0
    capsys.readouterr()
    operator_dir = tmp / "operator"
    operator_dir.mkdir()
    (operator_dir / "sheet.csv").write_text(by_hand)
    assert packet_main(["how2sign-stage2", "--key", str(s["key_path"]), "--roster", str(intake / "study_roster.json"), "--stage1-sheet",
                        str(operator_dir / "sheet.csv"), "--receipts", str(operator_dir / "receipts.json"), "--output-dir",
                        str(operator_dir / "stage2")]) == 0
    released = intake / "stage2" / f"stage2-{R01[:12]}.csv"
    assert released.read_bytes() == (operator_dir / "stage2" / released.name).read_bytes()
    assert json.loads((intake / "receipts.json").read_text()) == json.loads((operator_dir / "receipts.json").read_text())
    # Part 2 out and back
    common = [*base(s["key_path"], s["roster"]), "--map", str(s["paths"]["map"]), "--released", str(released)]
    assert ri.main(["make-form2", *common, "--contact", "CONTACT", "--output-dir", str(tmp / "delivery" / "R01")]) == 0
    form2 = ri.part2_paths(tmp / "delivery" / "R01", "R01")["form"]
    part2 = openpyxl.load_workbook(form2)["Answers"]
    rows = list(csv.DictReader(io.StringIO(released.read_text(encoding="utf-8-sig"))))
    assert [part2.cell(5 + n, 1).value for n in range(len(rows))] == ["Video 01", "Video 02", "Video 04", "Video 05", "Video 06"]
    assert [part2.cell(5, c).value for c in range(2, 6)] == [rows[0][f"option_{o}"] for o in "abcd"]
    text = "".join(zipfile.ZipFile(form2).read(n).decode() for n in zipfile.ZipFile(form2).namelist())
    assert not any(i["item_id"] in text for i in s["key"]["items"]) and R01 not in text
    picks = {"Video 01": " B ", "Video 02": "a", "Video 04": "C", "Video 05": "d", "Video 06": "b"}
    book = openpyxl.load_workbook(form2)
    for n in range(len(rows)):
        book["Answers"].cell(5 + n, 6, picks[book["Answers"].cell(5 + n, 1).value])
    book.save(tmp / "returned part 2.xlsx")
    back = tmp / "returns" / "R01" / "stage2-R01-answers.csv"
    assert ri.main(["stage2", *common, "--form", str(tmp / "returned part 2.xlsx"), "--output", str(back)]) == 0
    for row, pick in zip(rows, ("b", "a", "c", "d", "b")):
        row["choice"] = pick
    operator_back = io.StringIO()
    writer = csv.DictWriter(operator_back, fieldnames=STAGE2_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    assert back.read_bytes() == b"\xef\xbb\xbf" + operator_back.getvalue().encode()
    # the scorer's reader takes both flows the same way
    receipts = json.loads((intake / "receipts.json").read_text())
    ours = read_stages([sheet.read_bytes()], [back.read_bytes()], s["key"], receipts)
    theirs = read_stages([by_hand.encode()], [b"\xef\xbb\xbf" + operator_back.getvalue().encode()], s["key"], receipts)
    assert ours == theirs and not ours["problems"] and len(ours["answers"]) == PER_GROUP
    # write-once: the same run again is fine, a changed answer is refused
    assert ri.main(stage1_args(s, returned, intake)) == 0
    changed = fill(s["paths"]["form"], tmp / "changed.xlsx", {**ANSWERS, 6: ("Yes", "the end", "Statement", "No", "No", 4, None)})
    with pytest.raises(SystemExit, match="written once"):
        ri.main(stage1_args(s, changed, intake))


def test_released_stage2_must_be_the_file_how2sign_stage2_wrote(study, capsys):
    s, tmp = study, study["tmp"]
    returned = fill(s["paths"]["form"], tmp / "r.xlsx")
    intake = tmp / "in"
    ri.main(stage1_args(s, returned, intake))
    printed = capsys.readouterr().out
    assert R01[:12] not in printed                                                           # no command or message names the key
    argv = printed.split("on):\n  ")[1].splitlines()[0].split()[2:]
    packet_main([*argv, "--allow-thin-roster"])
    released = intake / "stage2" / f"stage2-{R01[:12]}.csv"
    common = [*base(s["key_path"], s["roster"]), "--map", str(s["paths"]["map"])]
    resaved = tmp / "resaved.csv"
    resaved.write_bytes(released.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(SystemExit, match="byte for byte"):
        ri.main(["make-form2", *common, "--released", str(resaved), "--contact", "x", "--output-dir", str(tmp / "o")])
    other = tmp / "other.csv"
    other.write_bytes(released.read_bytes().replace(R01.encode(), R02.encode()))
    with pytest.raises(SystemExit, match="another rater"):
        ri.main(["make-form2", *common, "--released", str(other), "--contact", "x", "--output-dir", str(tmp / "o")])
    with pytest.raises(SystemExit, match="no stage 2 file for this rater"):
        ri.main(["make-form2", *common, "--released", str(tmp), "--contact", "x", "--output-dir", str(tmp / "o")])
    ri.main(["make-form2", *common, "--released", str(intake / "stage2"), "--contact", "x", "--output-dir", str(tmp / "o")])
    form2 = ri.part2_paths(tmp / "o", "R01")["form"]
    assert openpyxl.load_workbook(form2).properties.keywords == ri.form_mark(s["key"], 0, 2)

    def returned2(name, edit, keywords=None):
        book = openpyxl.load_workbook(form2)
        for n in range(5):
            book["Answers"].cell(5 + n, 6, "a")
        edit(book["Answers"])
        if keywords is not None:
            book.properties.keywords = keywords
        book.save(tmp / name)
        return ["stage2", *common, "--released", str(intake / "stage2"), "--form", str(tmp / name), "--output", str(tmp / f"{name}.csv")]
    refusals = [("edited.xlsx", lambda sh: sh.cell(6, 3, "something else"), "B6:E6 \\(a-d\\): the offered sentences were changed"),
                ("e.xlsx", lambda sh: sh.cell(7, 6, "e"), "F7 .*: holds text that is not one of a, b, c, d"),
                ("two.xlsx", lambda sh: sh.cell(7, 6, "a and b"), "F7 .*: holds text that is not one of"),
                ("lookalike.xlsx", lambda sh: sh.cell(7, 6, "ａ"), "F7 .*: holds a character that is not plain ASCII"),
                ("formula.xlsx", lambda sh: sh.cell(7, 6, '="a"'), "F7 .*: holds a formula"),
                ("error.xlsx", lambda sh: sh.cell(7, 6, "#NAME?"), "F7 .*: holds an Excel error value"),
                ("blank.xlsx", lambda sh: setattr(sh.cell(8, 6), "value", None), "F8 .*: blank \\(position 5\\)"),
                ("part1title.xlsx", lambda sh: sh.cell(1, 1, "Sign-Translator, Part 1 answers. Reviewer code: R01"), "A1 is not the title"),
                ("moved.xlsx", lambda sh: (sh.cell(5, 1, "Video 02"), sh.cell(6, 1, "Video 01")), "rows were inserted, deleted, sorted or moved")]
    for name, edit, message in refusals:
        with pytest.raises(SystemExit, match=message) as refused:
            ri.main(returned2(name, edit))
        assert "something else" not in str(refused.value) and "ａ" not in str(refused.value)
    with pytest.raises(SystemExit, match="another key, group or part"):
        ri.main(returned2("group1.xlsx", lambda sh: None, ri.form_mark(s["key"], 1, 2)))
    with pytest.raises(SystemExit, match="no mark"):
        ri.main(returned2("unmarked.xlsx", lambda sh: None, ""))
    with pytest.raises(SystemExit) as no_flag:                                                # Part 2 has no --unmarked-form at all
        ri.main([*returned2("unmarked.xlsx", lambda sh: None, ""), "--unmarked-form"])
    assert no_flag.value.code == 2
    assert not any(p.name.endswith(".xlsx.csv") for p in tmp.iterdir())                       # nothing written on a refusal
    args = returned2("partial.xlsx", lambda sh: setattr(sh.cell(8, 6), "value", None))
    with pytest.raises(SystemExit, match="position 4 is named in --partial, but it is answered"):
        ri.main([*args, "--partial", "4-5"])
    with pytest.raises(SystemExit, match="positions 3 are not on this Part 2 form"):   # position 3 was not viewable
        ri.main([*args, "--partial", "3,5"])
    assert ri.main([*args, "--partial", "5"]) == 0
    assert [r["choice"] for r in csv.DictReader(io.StringIO((tmp / "partial.xlsx.csv").read_text(encoding="utf-8-sig")))] == ["a", "a", "a", "", "a"]


# ---- stage 1 refusals ------------------------------------------------------------------------------------------------------------

SECRET = "SECRET-ANSWER-TEXT"


@pytest.mark.parametrize("answers, edit, message", [
    ({**ANSWERS, 6: (None,) * 7}, None, r"row 10: not answered \(position 6\)"),
    ({**ANSWERS, 2: (None, SECRET, "Statement", "No", "No", 3, None)}, None, r"B6 \(Could you see it\?\): blank"),
    ({**ANSWERS, 3: ("No", SECRET, None, None, None, None, None)}, None, r"B7 .*: No, yet answered \(What was signed"),
    ({**ANSWERS, 1: (SECRET, "x", "Statement", "No", "No", 4, None)}, None, r"B5 .*: holds text that is not one of Yes, No"),
    ({**ANSWERS, 1: ("Yes", "x", SECRET, "No", "No", 4, None)}, None, r"D5 .*: holds text that is not one of Statement"),
    ({**ANSWERS, 1: ("Yes", "x", "Statement", "No", "No", 3.5, None)}, None, r"G5 .*: holds a number that is not one of 1, 2"),
    ({**ANSWERS, 1: ("Yes", "x", "Statement", "No", "No", "4/5", None)}, None, r"G5 .*: holds text that is not one of 1"),
    ({**ANSWERS, 1: ("Yes", "x", "Statement", "y", "No", 4, None)}, None, r"E5 \(Was it negative\?\): holds text that is not one of Yes, No"),
    ({**ANSWERS, 1: ("Yes", "x", "Statement", "No", None, 4, None)}, None, r"F5 \(Was a topic set up at the start\?\): blank"),
    ({**ANSWERS, 1: ("Yes", None, "Statement", "No", "No", 4, None)}, None, r"C5 \(What was signed\? \(English or gloss\)\): blank \(position 1\)"),
    ({**ANSWERS, 1: ("Yes", True, "Statement", "No", "No", 4, None)}, None, r"C5 .*: Excel turned this answer into TRUE/FALSE"),
    ({**ANSWERS, 1: ("Yes", datetime.date(2026, 1, 2), "Statement", "No", "No", 4, None)}, None, r"C5 .*: Excel turned this answer into a date"),
    ({**ANSWERS, 1: ("Yes", "x", "Statement", "No", "No", 4, datetime.time(1, 2))}, None, r"H5 .*: Excel turned this answer into a date"),
    ({**ANSWERS, 1: ("Yes", "=-NOT GO", "Statement", "No", "No", 4, None)}, None, r"C5 .*: holds a formula"),
    ({**ANSWERS, 1: ("Yes", "#NAME?", "Statement", "No", "No", 4, None)}, None, r"C5 .*: holds an Excel error value"),
    ({**ANSWERS, 1: ("Yes", "x", "Statement", "No", "No", "=4", None)}, None, r"G5 .*: holds a formula"),
    ({**ANSWERS, 1: ("Yes", 12345678901234567890, "Statement", "No", "No", 4, None)}, None, r"C5 .*: a number too large"),
    ({**ANSWERS, 1: ("Yes", "x", "ſtatement", "No", "No", 4, None)}, None, r"D5 .*: holds a character that is not plain ASCII"),
    ({**ANSWERS, 1: ("Ｙｅｓ", "x", "Statement", "No", "No", 4, None)}, None, r"B5 .*: holds a character that is not plain ASCII"),
    ({**ANSWERS, 1: ("Yes", "x", "Wh–question", "No", "No", 4, None)}, None, r"D5 .*: holds a character that is not plain ASCII"),
    (ANSWERS, lambda sh: setattr(sh.cell(5, 3), "number_format", "0%") or sh.cell(5, 3, 0.5), r"C5 .*: a number shown in a display format"),
    (ANSWERS, lambda sh: setattr(sh.cell(5, 7), "number_format", "0.00"), r"G5 .*: a number shown in a display format"),
    (ANSWERS, lambda sh: sh.cell(6, 1, "Video 01"), r"column A: a video label is repeated \(A5, A6\)"),
    (ANSWERS, lambda sh: (sh.cell(5, 1, "Video 02"), sh.cell(6, 1, "Video 01")), r"A5: column A no longer holds this row's video label"),
    (ANSWERS, lambda sh: sh.delete_rows(7), r"rows were inserted, deleted, sorted or moved"),
    (ANSWERS, lambda sh: sh.cell(4, 3, "Translation"), r"the header row was changed"),
    (ANSWERS, lambda sh: sh.cell(5 + PER_GROUP, 2, SECRET), r"B11: something \(text\) is written outside the table"),
    (ANSWERS, lambda sh: sh.cell(5, 9, 7), r"I5: something \(a number\) is written outside the table"),
    (ANSWERS, lambda sh: sh.cell(1, 1, "Sign-Translator, Part 1 answers. Reviewer code: R02"), r"A1 is not the title of rater R01's Part 1"),
    ({}, None, r"no row is answered"),
])
def test_stage1_refuses_without_guessing(study, answers, edit, message):
    s, tmp = study, study["tmp"]
    returned = fill(s["paths"]["form"], tmp / "r.xlsx", answers, edit)
    with pytest.raises(SystemExit, match=message) as refused:
        ri.main(stage1_args(s, returned, tmp / "in"))
    assert not (tmp / "in").exists()                                                         # nothing written
    said = str(refused.value)
    for private in (SECRET, "I go store", "WHERE YOU LIVE", "fast hands", "NOT GO", R01, R01[:12], *(i["item_id"] for i in s["key"]["items"])):
        assert private not in said                                                           # cells and kinds only, never what was written


def test_lookalike_free_spaces_are_still_spaces(study):
    s, tmp = study, study["tmp"]
    returned = fill(s["paths"]["form"], tmp / "r.xlsx", {**ANSWERS, 1: ("\u00a0Yes\u2009", "I go store", "Statement\u00a0", "No", "No", 4, None)})
    assert ri.main(stage1_args(s, returned, tmp / "in")) == 0
    assert (tmp / "in" / "stage1-R01.csv").read_text() == operator_stage1(s["key"], 0, R01)


def test_stage1_marks_and_damaged_workbooks(study):
    s, tmp = study, study["tmp"]

    def marked(name, keywords):
        book = openpyxl.load_workbook(fill(s["paths"]["form"], tmp / name))
        book.properties.keywords = keywords
        book.save(tmp / name)
        return tmp / name
    with pytest.raises(SystemExit, match="another key, group or part"):
        ri.main(stage1_args(s, marked("g1.xlsx", ri.form_mark(s["key"], 1, 1)), tmp / "in"))
    with pytest.raises(SystemExit, match="another key, group or part"):
        ri.main(stage1_args(s, marked("p2.xlsx", ri.form_mark(s["key"], 0, 2)), tmp / "in"))
    with pytest.raises(SystemExit, match="another key, group or part"):
        ri.main(stage1_args(s, marked("k.xlsx", ri.form_mark(s["key"], 0, 1).replace("key ", "key f")), tmp / "in"))
    unmarked = marked("none.xlsx", "")
    with pytest.raises(SystemExit, match="no mark"):
        ri.main(stage1_args(s, unmarked, tmp / "in"))
    assert not (tmp / "in").exists()
    assert ri.main(stage1_args(s, unmarked, tmp / "in", "--unmarked-form")) == 0           # R01's hand-made form
    with pytest.raises(SystemExit, match="only for R01's hand-made Part 1"):                 # nobody else's
        ri.main(stage1_args(s, unmarked, tmp / "in-r02", "--unmarked-form", rater="R02"))
    assert not (tmp / "in-r02").exists()
    good = fill(s["paths"]["form"], tmp / "good.xlsx")
    damaged = tmp / "damaged.xlsx"
    with zipfile.ZipFile(good) as source, zipfile.ZipFile(damaged, "w") as target:
        for item in source.infolist():
            data = source.read(item.filename)
            target.writestr(item, data[: len(data) // 2] if item.filename == "xl/worksheets/sheet1.xml" else data)
    with pytest.raises(SystemExit, match="cannot be read \\(ParseError\\)"):
        ri.main(stage1_args(s, damaged, tmp / "in3"))


def test_stage1_partial_and_blank_translation_name_their_rows(study, capsys):
    s, tmp = study, study["tmp"]
    stopped = fill(s["paths"]["form"], tmp / "stopped.xlsx", {n: ANSWERS[n] for n in (1, 2, 3)})
    with pytest.raises(SystemExit, match=r"row 9: not answered \(position 5\)"):
        ri.main(stage1_args(s, stopped, tmp / "in", "--partial", "4,6"))
    with pytest.raises(SystemExit, match="position 3 is named in --partial, but it is answered"):
        ri.main(stage1_args(s, stopped, tmp / "in", "--partial", "3-6"))
    with pytest.raises(SystemExit, match="positions from 1 to 6"):
        ri.main(stage1_args(s, stopped, tmp / "in", "--partial", "4-7"))
    assert ri.main(stage1_args(s, stopped, tmp / "in", "--partial", "4-6")) == 0
    printed = capsys.readouterr().out
    assert "--partial" in printed.split("on):\n  ")[1].splitlines()[0]
    assert (tmp / "in" / "stage1-R01.csv").read_text() == operator_stage1(s["key"], 0, R01, {n: OPERATOR[n] for n in (1, 2, 3)})
    blank = fill(s["paths"]["form"], tmp / "blank.xlsx", {**ANSWERS, 1: ("Yes", None, "Statement", "No", "No", 4, None)})
    with pytest.raises(SystemExit, match="position 2 is named in --allow-blank-translation, but it is not a seen video with no translation"):
        ri.main(stage1_args(s, blank, tmp / "in2", "--allow-blank-translation", "1,2"))
    with pytest.raises(SystemExit, match=r"C5 .*: blank \(position 1\)"):
        ri.main(stage1_args(s, blank, tmp / "in2", "--allow-blank-translation", "6"))
    assert ri.main(stage1_args(s, blank, tmp / "in2", "--allow-blank-translation", "1")) == 0
    assert (tmp / "in2" / "stage1-R01.csv").read_text() == operator_stage1(s["key"], 0, R01, {**OPERATOR, 1: dict(OPERATOR[1], translation="")})


def test_stage1_refuses_a_wrong_or_tampered_map(study):
    s, tmp = study, study["tmp"]
    returned = fill(s["paths"]["form"], tmp / "r.xlsx")
    good = s["paths"]["map"].read_bytes().decode()
    rows = list(csv.DictReader(io.StringIO(good)))

    def written(rows_):
        return ri.write_map(rows_).decode()
    other = tmp / "R02 map.csv"                                                              # group 1's map, made the same way
    ri.main(["make-form", *base(s["key_path"], s["roster"], "R02"), "--contact", "x", "--output-dir", str(tmp / "r02")])
    shutil.copy(ri.part1_paths(tmp / "r02", "R02")["map"], other)
    swapped = [dict(rows[0], item_id=rows[1]["item_id"]), dict(rows[1], item_id=rows[0]["item_id"]), *rows[2:]]
    cases = {"another group": (other, "does not match the key for group 0"),
             "swapped": (written(swapped), "does not match the key for group 0"),
             "repeated position": (written([rows[0], dict(rows[1], position="1"), *rows[2:]]), "position is repeated"),
             "repeated item": (written([rows[0], dict(rows[1], item_id=rows[0]["item_id"]), *rows[2:]]), "item id is repeated"),
             "a row lost": (written(rows[:-1]), "does not match the key"),
             "columns": (good.replace("video_name", "video"), "columns must be exactly")}
    assert written(rows) == good
    for name, (content, message) in cases.items():
        path = content if isinstance(content, Path) else tmp / f"{name}.csv"
        if not isinstance(content, Path):
            path.write_text(content, newline="")
        with pytest.raises(SystemExit, match=message):
            ri.main(stage1_args(s, returned, tmp / "in", map_path=path))
    with pytest.raises(SystemExit, match="does not match the key for group 1"):           # R02 handing in R01's form and map
        ri.main(stage1_args(s, returned, tmp / "in", rater="R02"))
    assert not (tmp / "in").exists()


def test_stage1_refuses_what_is_not_the_workbook(study):
    s, tmp = study, study["tmp"]
    csv_back = tmp / "saved as.csv"
    csv_back.write_text("Video,Could you see it?\nVideo 01,Yes\n")
    with pytest.raises(SystemExit, match="not an Excel workbook"):
        ri.main(stage1_args(s, csv_back, tmp / "in"))
    book = openpyxl.load_workbook(s["paths"]["form"])
    book["Answers"].title = "Sheet1"
    book.save(tmp / "renamed.xlsx")
    with pytest.raises(SystemExit, match="no sheet named Answers"):
        ri.main(stage1_args(s, tmp / "renamed.xlsx", tmp / "in"))


def test_a_thin_roster_is_flagged_and_needs_the_flag_to_release(study, capsys):
    """With one rater in a group the release is refused unless --allow-thin-roster (tests/test_rater_fixes.py): stage1 says so first."""
    s, tmp = study, study["tmp"]
    data = json.loads(s["roster"].read_text())
    del data["R03"]
    s["roster"].write_text(json.dumps(data))
    returned = fill(s["paths"]["form"], tmp / "r.xlsx")
    assert ri.main(stage1_args(s, returned, tmp / "in")) == 0
    printed = capsys.readouterr().out
    assert "Not yet" in printed and "group 0 has 1" in printed
    argv = printed.split("on):\n  ")[1].splitlines()[0].split()[2:]
    assert "--allow-thin-roster" in printed.split("Not yet")[1]
    with pytest.raises(SystemExit, match="group 0 has 1"):
        packet_main(argv)
    assert not (tmp / "in" / "receipts.json").exists()
    assert packet_main([*argv, "--allow-thin-roster"]) == 0                              # explicitly released, and recorded
    assert json.loads((tmp / "in" / "receipts.json").read_text())["thin_roster"][R01]["roster_counts"] == {"0": 1, "1": 2}
