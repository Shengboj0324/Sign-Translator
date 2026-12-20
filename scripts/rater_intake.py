"""Self-paced raters: answer forms out, answer sheets in (reviewer_package/OPERATOR_GUIDE.md, "Self-paced raters: forms in and out").

Raters work at their own pace and answer in Excel. They see videos named ``Video 01`` .. ``Video NN`` in presentation order, never an
item id. This tool turns a packet group into those forms and turns the returned forms back into the exact CSV sheets that
``build_human_eval_packet.py how2sign-stage2`` and ``score_human_eval.py`` already read. It sends nothing, writes nothing to any store,
and never prints a rater's name or email: from the private roster it reads only the reviewer key, the group and the role.

Subcommands:

1. ``make-form``: a rater's Part 1 answer form (``<code> Part 1 answer form.xlsx``, sheet ``Answers``, header on row 4, one row per
   video) and the private position map (``<code>_position_to_item_PRIVATE.csv``: position, video name, item id). With
   ``--videos-zip`` (the group's zip from the packet) it also copies each video in as ``Videos/Video NN.mp4``, checked against the
   key's ``delivered_sha256``.
2. ``stage1``: read a returned Part 1 form. Every row must be answered or marked not viewable, answers come only from the form's
   lists (case and spaces are the only things normalised), and anything blank or odd is listed and nothing is written: nothing is
   guessed. The map is checked against the key (it must be this rater's group, in presentation order), positions go to item ids,
   and the stage 1 ``sheet.csv`` is written exactly as the packet's sheet filled in by hand would be, with the rater's reviewer key
   on every row. Then it prints the ``how2sign-stage2`` command.
3. ``make-form2``: the released stage 2 CSV as a Part 2 form: ``Video NN``, the four sentences a-d and a drop-down for the choice.
4. ``stage2``: read a returned Part 2 form back into the stage 2 CSV: the released file, byte for byte, with ``choice`` filled.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import warnings
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from signtranslator.eval_framework.human_study import (OPTIONS, STAGE1_COLUMNS, STAGE2_COLUMNS, SheetError, check_roster,  # noqa: E402
                                                       decode_sheet, key_sha256, parse_roster, parse_stage1)

SHEET = "Answers"
HELP_SHEET = "Scale and help"
HEADER_ROW = 4
FIRST_ROW = HEADER_ROW + 1
MAP_COLUMNS = ("position", "video_name", "item_id")
PART1_HEADER = ("Video", "Could you see it?", "What was signed? (English or gloss)", "What kind of sentence?", "Was it negative?",
                "Was a topic set up at the start?", "Did it look natural? (1-5)", "Anything else?")
PART1_WIDTHS = (11, 12, 42, 20, 12, 16, 14, 36)
SENTENCE_TYPE_LABELS = ("Statement", "Yes/no question", "Wh-question", "Rhetorical question")
YES_NO_LABELS = ("Yes", "No")
NATURALNESS_LABELS = ("1", "2", "3", "4", "5")
PART1_INSTRUCTIONS = ("Watch each video in the Videos folder, in order, as many times as you like. Then fill in its row. A guess is fine; "
                      "there are no wrong answers. If a video doesn't play or you can't judge it, choose No in column B and skip the rest of "
                      "that row.")
NATURALNESS_SCALE = ("Not signing", "Hard to follow", "Understandable but unnatural", "Mostly natural", "Fluent and natural")
PART2_HEADER = ("Video", "a", "b", "c", "d", "Your choice (a, b, c or d)")
PART2_WIDTHS = (11, 40, 40, 40, 40, 14)
PART2_INSTRUCTIONS = ("Part 2. Only the videos you could see in Part 1 are listed. For each one, watch it again if you like, read the four "
                      "sentences and choose the one that was signed: a, b, c or d, in column F. Choose one even if you are not sure. "
                      "Your Part 1 answers stay as they were.")


class Refused(SystemExit):
    """A refusal with a plain message: nothing was written."""


# ---- shared reading -------------------------------------------------------------------------------------------------------------

def load_key(path: Path) -> dict:
    key = json.loads(Path(path).read_text())
    recorded = key.pop("key_sha256", None)
    if recorded != key_sha256(key):
        raise Refused(f"{path}: the key does not match its recorded hash")
    if key.get("stages") != 2:
        raise Refused(f"{path}: this key is not a two-stage study")
    return key


def rater_entry(path: Path, code: str, key: dict) -> dict:
    """The rater's reviewer key, group and role from the private consent roster ``{code: {..., reviewer_sha256, group, role}}``, and
    the study roster ``{reviewer key: group}`` of every entry with the same role. Names and emails are never read out of it."""
    roster = json.loads(Path(path).read_text())
    if not isinstance(roster, dict) or code not in roster or not isinstance(roster[code], dict):
        raise Refused(f"{path}: no entry for rater {code}")
    entry = roster[code]
    reviewer, group, role = entry.get("reviewer_sha256"), entry.get("group"), entry.get("role")
    if not isinstance(reviewer, str) or not re.fullmatch(r"[0-9a-f]{64}", reviewer):
        raise Refused(f"{path}: rater {code} has no 64-hex reviewer_sha256")
    if type(group) is not int or group not in range(key["groups"]):
        raise Refused(f"{path}: rater {code}'s group must be one of this study's groups, 0-{key['groups'] - 1}")
    if not role:
        raise Refused(f"{path}: rater {code} has no role")
    keys = [e["reviewer_sha256"] for e in roster.values() if isinstance(e, dict) and e.get("role") == role and e.get("reviewer_sha256")]
    if len(set(keys)) != len(keys):
        raise Refused(f"{path}: two {role} entries carry the same reviewer key")
    try:
        study = parse_roster(json.dumps({e["reviewer_sha256"]: e.get("group") for e in roster.values()
                                         if isinstance(e, dict) and e.get("role") == role and e.get("reviewer_sha256")}))
    except ValueError as error:
        raise Refused(f"{path}: the {role} entries do not make a study roster: {error}") from None
    if reviewer in set(key.get("negation_checkers") or ()):
        raise Refused("the Deaf negation checker cannot be a rater")
    if reviewer in set(key.get("excluded_raters") or ()):
        raise Refused("this rater is on the study's excluded list: the pilot's raters do not rate the main read")
    return dict(code=code, reviewer=reviewer, group=group, role=role, study_roster=study)


def group_items(key: dict, group: int) -> list[dict]:
    return sorted((i for i in key["items"] if i["group"] == group), key=lambda i: i["position"])


def video_label(position: int, count: int) -> str:
    return f"Video {position:0{max(2, len(str(count)))}d}"


def position_map(key: dict, group: int) -> list[dict]:
    items = group_items(key, group)
    return [dict(position=n, video_name=f"{video_label(n, len(items))}.mp4", item_id=i["item_id"]) for n, i in enumerate(items, 1)]


def write_map(rows) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=MAP_COLUMNS)              # the csv module's own line ends, as R01's map was written
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def load_map(path: Path, key: dict, group: int) -> list[dict]:
    """The private position map, refused unless it is exactly this group's presentation order: a map that was edited, or that belongs to
    another group, would send answers to the wrong items."""
    try:
        text = Path(path).read_bytes().decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text))
        if tuple(reader.fieldnames or ()) != MAP_COLUMNS:
            raise Refused(f"{path}: the map's columns must be exactly {', '.join(MAP_COLUMNS)}")
        rows = [dict(position=int(r["position"]), video_name=r["video_name"], item_id=r["item_id"]) for r in reader]
    except (UnicodeDecodeError, ValueError, TypeError, csv.Error):
        raise Refused(f"{path}: the map cannot be read as position, video name and item id") from None
    positions = [r["position"] for r in rows]
    if len(set(positions)) != len(positions):
        raise Refused(f"{path}: a position is repeated in the map")
    if len({r["item_id"] for r in rows}) != len(rows):
        raise Refused(f"{path}: an item id is repeated in the map")
    if rows != position_map(key, group):
        raise Refused(f"{path}: the map does not match the key for group {group}: it was changed, or it is another group's map")
    return rows


def _openpyxl():
    try:
        import openpyxl
    except ImportError:
        raise Refused("this needs openpyxl: ~/.venvs/sign-translator/bin/pip install openpyxl==3.1.5") from None
    return openpyxl


def load_form(path: Path):
    path = Path(path)
    payload = path.read_bytes()
    if payload[:2] != b"PK":
        raise Refused(f"{path}: this is not an Excel workbook (.xlsx). Ask the rater to send the .xlsx file back as it is")
    openpyxl = _openpyxl()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*extension is not supported.*", category=UserWarning)   # Excel's own additions
        try:
            book = openpyxl.load_workbook(io.BytesIO(payload), data_only=True)
        except (zipfile.BadZipFile, KeyError, ValueError, OSError) as error:
            raise Refused(f"{path}: this workbook cannot be read ({error})") from None
    if SHEET not in book.sheetnames:
        raise Refused(f"{path}: there is no sheet named {SHEET}")
    return book[SHEET]


def _blank(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _plain(value) -> str:
    """Case and spaces normalised, nothing else: ``yes / NO`` is ``yes/no``."""
    return re.sub(r"\s*([/\-])\s*", r"\1", re.sub(r"\s+", " ", str(value).strip())).casefold()


def _free_text(value) -> tuple[str | None, str | None]:
    """(text, issue) of a free-text cell: spaces at its ends dropped; a number typed alone is kept as typed; a date or a true/false is
    refused, since Excel may have changed what the rater typed."""
    if value is None:
        return "", None
    if isinstance(value, bool) or isinstance(value, (datetime.date, datetime.time, datetime.timedelta)):
        return None, f"Excel turned this answer into a {type(value).__name__} ({value!r}): check with the rater what they typed"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip(), None


def _choice(value, labels) -> str | None:
    """The label ``value`` names, in any case and spacing; None if it names none or isn't text or a whole number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if not isinstance(value, (str, int)):
        return None
    wanted = {_plain(label): label for label in labels}
    return wanted.get(_plain(value))


def check_title(sheet, code: str, part: int) -> None:
    title = sheet.cell(1, 1).value
    expected = f"Sign-Translator, Part {part} answers. Reviewer code: {code}"
    if not isinstance(title, str) or title.strip() != expected:
        raise Refused(f"this form's title is {title!r}, not {expected!r}: it is another rater's form, or another part")


def check_table(sheet, header, labels: list[str]) -> list[dict]:
    """Problems with the table's frame: the header, the video labels in column A in order, and anything written outside the table."""
    problems = []
    got = tuple(sheet.cell(HEADER_ROW, c + 1).value for c in range(len(header)))
    if tuple(str(v).strip() if v is not None else None for v in got) != tuple(header):
        return [dict(where=f"row {HEADER_ROW}", issue=f"the header row was changed: it must be {', '.join(header)}")]
    found = [sheet.cell(FIRST_ROW + n, 1).value for n in range(len(labels))]
    found = [v.strip() if isinstance(v, str) else v for v in found]
    repeated = sorted({v for v in found if v is not None and found.count(v) > 1}, key=str)
    if repeated:
        problems.append(dict(where="column A", issue=f"video labels repeated: {', '.join(map(str, repeated))}. Rows were copied, "
                                                     "sorted or moved: ask the rater, or use the form as sent"))
    elif found != labels:
        first = next(n for n, (a, b) in enumerate(zip(found, labels)) if a != b)
        problems.append(dict(where=f"row {FIRST_ROW + first}", issue=f"column A says {found[first]!r} where the form had {labels[first]!r}: "
                                                                     "rows were inserted, deleted, sorted or moved"))
    last = FIRST_ROW + len(labels) - 1
    for row in sheet.iter_rows(min_row=1, max_row=max(sheet.max_row, last)):
        for cell in row:
            inside = HEADER_ROW <= cell.row <= last and cell.column <= len(header)
            if not inside and cell.row > 2 and not _blank(cell.value):
                problems.append(dict(where=cell.coordinate, issue=f"something is written outside the table: {cell.value!r}"))
    return problems


def report(problems: list[dict], what: str) -> None:
    lines = [f"{what}: {len(problems)} problem(s); nothing was written. Fix them in a copy of the returned form (never guess an answer: "
             "ask the rater), then run this again."]
    lines += [f"  {p.get('video') or p.get('where')}{', ' + p['column'] if p.get('column') else ''}: {p['issue']}" for p in problems]
    raise Refused("\n".join(lines))


def write_once(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise Refused(f"{path} exists with other content: it is written once. Move it aside yourself if it must be redone")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


# ---- the forms ------------------------------------------------------------------------------------------------------------------

def _styles():
    openpyxl = _openpyxl()
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    side = Side(style="thin", color="BBBBBB")
    return openpyxl, dict(
        title=Font(bold=True, size=14), bold=Font(bold=True), border=Border(left=side, right=side, top=side, bottom=side),
        fill=PatternFill("solid", fgColor="E8EDF3"), top=Alignment(vertical="top", wrap_text=True),
        center=Alignment(vertical="center", wrap_text=True))


def _table(sheet, s, title: str, instructions: str, header, widths, labels, rows=None) -> None:
    from openpyxl.utils import get_column_letter
    sheet.cell(1, 1, title).font = s["title"]
    sheet.cell(2, 1, instructions).alignment = s["top"]
    sheet.merge_cells(start_row=2, start_column=1, end_row=2, end_column=len(header))
    sheet.row_dimensions[2].height = 48
    sheet.row_dimensions[HEADER_ROW].height = 34
    for c, text in enumerate(header, 1):
        cell = sheet.cell(HEADER_ROW, c, text)
        cell.font, cell.fill, cell.border, cell.alignment = s["bold"], s["fill"], s["border"], s["center"]
    for n, label in enumerate(labels):
        cell = sheet.cell(FIRST_ROW + n, 1, label)
        cell.font, cell.border, cell.alignment = s["bold"], s["border"], s["top"]
        for c in range(2, len(header) + 1):
            cell = sheet.cell(FIRST_ROW + n, c, rows[n][c - 2] if rows and c - 2 < len(rows[n]) else None)
            cell.border, cell.alignment = s["border"], s["top"]
            if isinstance(cell.value, str):
                cell.data_type = "s"                                    # an offered sentence is text, even one starting with =
    for c, width in enumerate(widths, 1):
        sheet.column_dimensions[get_column_letter(c)].width = width
    sheet.freeze_panes = f"B{FIRST_ROW}"


def _list(sheet, column: str, rows: int, labels) -> None:
    from openpyxl.worksheet.datavalidation import DataValidation
    rule = DataValidation(type="list", formula1='"' + ",".join(labels) + '"', allow_blank=True)
    rule.add(f"{column}{FIRST_ROW}:{column}{FIRST_ROW + rows - 1}")
    sheet.add_data_validation(rule)


def _help(book, s, lines) -> None:
    sheet = book.create_sheet(HELP_SHEET)
    for row, cells in lines:
        for c, text in enumerate(cells, 1):
            sheet.cell(row, c, text)
    sheet.cell(1, 1).font = s["bold"]
    sheet.column_dimensions["A"].width = 22
    sheet.column_dimensions["B"].width = 70


def part1_form(code: str, count: int, contact: str) -> bytes:
    openpyxl, s = _styles()
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = SHEET
    _table(sheet, s, f"Sign-Translator, Part 1 answers. Reviewer code: {code}", PART1_INSTRUCTIONS, PART1_HEADER, PART1_WIDTHS,
           [video_label(n, count) for n in range(1, count + 1)])
    for column, labels in (("B", YES_NO_LABELS), ("D", SENTENCE_TYPE_LABELS), ("E", YES_NO_LABELS), ("F", YES_NO_LABELS),
                           ("G", NATURALNESS_LABELS)):
        _list(sheet, column, count, labels)
    _help(book, s, [(1, ("Did it look natural?", "")), *((n + 2, (str(n + 1), text)) for n, text in enumerate(NATURALNESS_SCALE)),
                    (8, ("Was it negative?", "Yes if the signed sentence is negative, for example a headshake or NOT")),
                    (9, ("Was a topic set up?", "Yes if a topic is set up at the start, for example with raised brows")),
                    (11, ("Breaks", "Sittings of 45 minutes or less, a break about every 15 minutes")),
                    (12, ("When done", "Email this file back. Part 2 comes after that; Part 1 answers are then final.")),
                    (13, ("Questions", contact))])
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def part2_form(code: str, labels: list[str], options: list[list[str]], contact: str) -> bytes:
    openpyxl, s = _styles()
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = SHEET
    _table(sheet, s, f"Sign-Translator, Part 2 answers. Reviewer code: {code}", PART2_INSTRUCTIONS, PART2_HEADER, PART2_WIDTHS, labels,
           [list(o) for o in options])
    _list(sheet, "F", len(labels), OPTIONS)
    _help(book, s, [(1, ("How to answer", "")),
                    (2, ("Your choice", "One letter per video: the sentence that best matches what was signed")),
                    (3, ("Not sure?", "Choose the closest one anyway")),
                    (5, ("When done", "Email this file back. That is the last part.")),
                    (6, ("Questions", contact))])
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def part1_paths(output_dir: Path, code: str) -> dict:
    folder = Path(output_dir) / f"Sign-Translator Part 1 ({code})"
    return dict(map=Path(output_dir) / f"{code}_position_to_item_PRIVATE.csv", folder=folder,
                form=folder / f"{code} Part 1 answer form.xlsx", videos=folder / "Videos")


# ---- reading the returned forms -------------------------------------------------------------------------------------------------

def read_part1(sheet, labels: list[str], *, allow_blank_translation: bool) -> tuple[list[dict | None], list[dict]]:
    """([answers per position, None if the row is empty], problems) of a returned Part 1 form."""
    problems = check_table(sheet, PART1_HEADER, labels)
    if problems:
        return [], problems
    rows = []
    for n, label in enumerate(labels):
        cells = [sheet.cell(FIRST_ROW + n, c).value for c in range(2, len(PART1_HEADER) + 1)]
        seen, said, kind, negated, topic, natural, notes = cells
        if all(_blank(v) for v in cells):
            rows.append(None)
            continue
        issues = []

        def bad(column: int, issue: str) -> None:
            issues.append(dict(video=label, column=PART1_HEADER[column], issue=issue))
        viewable = _choice(seen, YES_NO_LABELS)
        translation, problem = _free_text(said)
        if problem:
            bad(2, problem)
        note, problem = _free_text(notes)
        if problem:
            bad(7, problem)
        if _blank(seen):
            bad(1, "blank: choose Yes or No (No if the video did not play or could not be judged)")
        elif viewable is None:
            bad(1, f"{seen!r} is not Yes or No")
        elif viewable == "No":
            filled = [PART1_HEADER[c] for c, v in zip(range(2, 7), (said, kind, negated, topic, natural)) if not _blank(v)]
            if filled:
                bad(1, f"No, yet answered ({', '.join(filled)}): ask the rater which is right")
        else:
            if not translation and not allow_blank_translation:
                bad(2, "blank: what was signed? (pass --allow-blank-translation only after the rater confirms they had no answer)")
            for column, value, labels_ in ((3, kind, SENTENCE_TYPE_LABELS), (4, negated, YES_NO_LABELS), (5, topic, YES_NO_LABELS),
                                           (6, natural, NATURALNESS_LABELS)):
                if _blank(value):
                    bad(column, "blank")
                elif _choice(value, labels_) is None:
                    bad(column, f"{value!r} is not one of {', '.join(labels_)}")
        if issues:
            problems += issues
            rows.append(None)
            continue
        if viewable == "No":
            rows.append(dict(viewable="no", translation="", sentence_type="", negated="", topic="", naturalness="", notes=note))
        else:
            rows.append(dict(viewable="yes", translation=translation, sentence_type=_choice(kind, SENTENCE_TYPE_LABELS),
                             negated=_choice(negated, YES_NO_LABELS).lower(), topic=_choice(topic, YES_NO_LABELS).lower(),
                             naturalness=_choice(natural, NATURALNESS_LABELS), notes=note))
    return rows, problems


def stage1_sheet(key: dict, rows_by_position: list[dict | None], position_rows: list[dict], reviewer: str) -> str:
    """The packet's stage 1 ``sheet.csv`` for this group, filled in row by row: the same columns, row order and line ends as
    ``write_stage1_sheet``, ``item_id`` and ``video`` untouched, the reviewer key on every row. An empty row stays empty but for the key."""
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=STAGE1_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for mapped, answer in zip(position_rows, rows_by_position):
        row = dict(item_id=mapped["item_id"], video=f"{mapped['item_id']}.mp4", **{c: "" for c in STAGE1_COLUMNS[2:]})
        row.update(answer or {}, reviewer_sha256=reviewer)
        writer.writerow(row)
    return out.getvalue()


def read_released(path: Path, reviewer: str) -> tuple[list[dict], bool]:
    """The released stage 2 CSV as ``how2sign-stage2`` wrote it, refused if its bytes no longer re-serialise exactly (opened and saved
    by another program) or if it is another rater's."""
    payload = Path(path).read_bytes()
    try:
        text = decode_sheet(payload)
    except SheetError as error:
        raise Refused(f"{path}: {error}") from None
    rows = list(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))))
    bom = payload.startswith(b"\xef\xbb\xbf")
    if not rows or tuple(rows[0].keys()) != STAGE2_COLUMNS or stage2_bytes(rows, bom) != payload:
        raise Refused(f"{path}: this is not the stage 2 file how2sign-stage2 wrote, byte for byte. Use the file it wrote "
                      "(stage2-<key>.csv), never one opened and saved in Excel")
    if {r["reviewer_sha256"] for r in rows} != {reviewer}:
        raise Refused(f"{path}: this stage 2 file is another rater's")
    return rows, bom


def stage2_bytes(rows: list[dict], bom: bool) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=STAGE2_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return (b"\xef\xbb\xbf" if bom else b"") + out.getvalue().encode()


def released_labels(rows: list[dict], position_rows: list[dict]) -> list[str]:
    label_of = {r["item_id"]: r["video_name"].removesuffix(".mp4") for r in position_rows}
    missing = [r["item_id"] for r in rows if r["item_id"] not in label_of]
    if missing:
        raise Refused(f"the stage 2 file holds {len(missing)} items not on this rater's map")
    return [label_of[r["item_id"]] for r in rows]


def read_part2(sheet, labels: list[str], rows: list[dict], *, partial: bool) -> tuple[list[str], list[dict]]:
    problems = check_table(sheet, PART2_HEADER, labels)
    if problems:
        return [], problems
    choices = []
    for n, (label, released) in enumerate(zip(labels, rows)):
        r = FIRST_ROW + n
        offered = [sheet.cell(r, c).value for c in range(2, 6)]
        if [("" if v is None else str(v)) for v in offered] != [released[f"option_{o}"] for o in OPTIONS]:
            problems.append(dict(video=label, column="a-d", issue="the offered sentences were changed: use the form as sent"))
        value = sheet.cell(r, 6).value
        if _blank(value):
            if not partial:
                problems.append(dict(video=label, column=PART2_HEADER[5], issue="blank (pass --partial only if the rater stopped early)"))
            choices.append("")
            continue
        choice = _choice(value, OPTIONS)
        if choice is None:
            problems.append(dict(video=label, column=PART2_HEADER[5], issue=f"{value!r} is not a, b, c or d"))
        choices.append(choice or "")
    return choices, problems


# ---- commands -------------------------------------------------------------------------------------------------------------------

def make_form(args) -> int:
    key = load_key(args.key)
    rater = rater_entry(args.roster_private, args.rater, key)
    rows = position_map(key, rater["group"])
    paths = part1_paths(args.output_dir, args.rater)
    if paths["form"].exists():
        raise Refused(f"{paths['form']} exists: a form is made once. Move it aside yourself if it must be remade")
    videos = []
    if args.videos_zip:
        items = {i["item_id"]: i for i in key["items"]}
        with zipfile.ZipFile(args.videos_zip) as z:
            members = set(z.namelist())
            for r in rows:
                member = f"group-{rater['group']}/{r['item_id']}.mp4"
                if member not in members:
                    raise Refused(f"{args.videos_zip} has no {member}: is it group {rater['group']}'s zip?")
                payload = z.read(member)
                expected = items[r["item_id"]].get("delivered_sha256")
                if expected and hashlib.sha256(payload).hexdigest() != expected:
                    raise Refused(f"{member} does not match the key's delivered_sha256")
                videos.append((paths["videos"] / r["video_name"], payload))
    write_once(paths["map"], write_map(rows))
    paths["folder"].mkdir(parents=True, exist_ok=True)
    paths["form"].write_bytes(part1_form(args.rater, len(rows), args.contact))
    for path, payload in videos:
        write_once(path, payload)
    print(json.dumps(dict(rater=args.rater, group=rater["group"], videos=len(rows), copied=len(videos), map=str(paths["map"]),
                          form=str(paths["form"])), indent=1))
    print(f"Share only the folder {paths['folder']} with the rater. The map stays with you.")
    return 0


def stage1(args) -> int:
    key = load_key(args.key)
    rater = rater_entry(args.roster_private, args.rater, key)
    position_rows = load_map(args.map, key, rater["group"])
    sheet = load_form(args.form)
    check_title(sheet, args.rater, 1)
    labels = [r["video_name"].removesuffix(".mp4") for r in position_rows]
    answers, problems = read_part1(sheet, labels, allow_blank_translation=args.allow_blank_translation)
    if not problems:
        empty = [labels[n] for n, a in enumerate(answers) if a is None]
        if len(empty) == len(labels):
            problems.append(dict(where="the form", issue="no row is answered"))
        elif empty and not args.partial:
            problems += [dict(video=label, issue="not answered (pass --partial only if the rater stopped here; Part 1 is then final)")
                         for label in empty]
    if problems:
        report(problems, f"{args.form}")
    text = stage1_sheet(key, answers, position_rows, rater["reviewer"])
    parsed, issues = parse_stage1(text, key)                        # the existing reader takes it as is, or nothing is written
    if issues or len(parsed) != sum(a is not None for a in answers):
        raise Refused(f"the written sheet would not read back cleanly: {issues[:3]}")
    out = Path(args.output_dir)
    sheet_path = out / f"stage1-{args.rater}.csv"
    write_once(sheet_path, text.encode())
    roster_path = out / "study_roster.json"
    roster_path.write_text(json.dumps(rater["study_roster"], indent=1, sort_keys=True) + "\n")
    receipts = out / "receipts.json"
    stage2_dir = out / "stage2"
    command = [sys.executable, str(ROOT / "scripts" / "build_human_eval_packet.py"), "how2sign-stage2", "--key", str(args.key),
               "--roster", str(roster_path), "--stage1-sheet", str(sheet_path), "--receipts", str(receipts), "--output-dir", str(stage2_dir)]
    if args.partial and any(a is None for a in answers):
        command.append("--partial")
    print(json.dumps(dict(rater=args.rater, group=rater["group"], rows=len(answers), viewable=sum(bool(a) and a["viewable"] == "yes" for a in answers),
                          not_viewable=sum(bool(a) and a["viewable"] == "no" for a in answers), unanswered=sum(a is None for a in answers),
                          sheet=str(sheet_path), sheet_sha256=hashlib.sha256(text.encode()).hexdigest(), study_roster=str(roster_path)), indent=1))
    print("\nRelease stage 2 (stage 1 is final from then on):\n  " + " ".join(_quoted(c) for c in command))
    print(f"\nIt writes {stage2_dir}/stage2-{rater['reviewer'][:12]}.csv; then make-form2 turns it into the rater's Part 2 form.")
    thin = check_roster(rater["study_roster"], key)
    if thin:
        print("\nNot yet: how2sign-stage2 refuses this roster until every group has at least two raters (" + "; ".join(thin) + "). "
              "To release this rater's stage 2 now, add --allow-thin-roster to the command above: the receipt records it, and the scorer "
              "still needs two raters per group. Until stage 2 is released, stage 1 is not final.")
    return 0


def _quoted(part: str) -> str:
    return part if re.fullmatch(r"[\w@%+=:,./~-]+", part) else "'" + part.replace("'", "'\\''") + "'"


def part2_paths(output_dir: Path, code: str) -> dict:
    folder = Path(output_dir) / f"Sign-Translator Part 2 ({code})"
    return dict(folder=folder, form=folder / f"{code} Part 2 answer form.xlsx")


def make_form2(args) -> int:
    key = load_key(args.key)
    rater = rater_entry(args.roster_private, args.rater, key)
    position_rows = load_map(args.map, key, rater["group"])
    rows, _ = read_released(args.released, rater["reviewer"])
    labels = released_labels(rows, position_rows)
    paths = part2_paths(args.output_dir, args.rater)
    if paths["form"].exists():
        raise Refused(f"{paths['form']} exists: a form is made once. Move it aside yourself if it must be remade")
    paths["folder"].mkdir(parents=True, exist_ok=True)
    paths["form"].write_bytes(part2_form(args.rater, labels, [[r[f"option_{o}"] for o in OPTIONS] for r in rows], args.contact))
    print(json.dumps(dict(rater=args.rater, videos=len(rows), form=str(paths["form"])), indent=1))
    print(f"Send {paths['form'].name} to the rater; they keep using the Part 1 videos.")
    return 0


def stage2(args) -> int:
    key = load_key(args.key)
    rater = rater_entry(args.roster_private, args.rater, key)
    position_rows = load_map(args.map, key, rater["group"])
    rows, bom = read_released(args.released, rater["reviewer"])
    labels = released_labels(rows, position_rows)
    sheet = load_form(args.form)
    check_title(sheet, args.rater, 2)
    choices, problems = read_part2(sheet, labels, rows, partial=args.partial)
    if not problems and not any(choices):
        problems.append(dict(where="the form", issue="no choice is answered"))
    if problems:
        report(problems, f"{args.form}")
    filled = [dict(r, choice=c) for r, c in zip(rows, choices)]
    write_once(Path(args.output), stage2_bytes(filled, bom))
    print(json.dumps(dict(rater=args.rater, rows=len(rows), answered=sum(bool(c) for c in choices), sheet=str(args.output)), indent=1))
    print("\nScore with score_human_eval.py: --sheet <each stage 1 sheet> --stage2-sheet <each stage 2 sheet> --stage1-receipts "
          "<receipts.json> --roster <study_roster.json> (reviewer_package/OPERATOR_GUIDE.md, section 10).")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="rater_intake.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--key", type=Path, required=True, help="the packet's key/key.json")
        p.add_argument("--roster-private", type=Path, required=True, help="private consent roster {code: {reviewer_sha256, group, role, ...}}")
        p.add_argument("--rater", required=True, help="the rater's code, e.g. R01")
    p = commands.add_parser("make-form", help="a rater's Part 1 form and private position map")
    common(p)
    p.add_argument("--contact", required=True, help="who the rater writes to with questions (on the form's help sheet)")
    p.add_argument("--videos-zip", type=Path, help="the group's zip from the packet: copies each video in as Videos/Video NN.mp4")
    p.add_argument("--output-dir", type=Path, required=True, help="private: the map goes here, the rater's folder inside it")
    p.set_defaults(run=make_form)
    p = commands.add_parser("stage1", help="a returned Part 1 form to the stage 1 sheet.csv")
    common(p)
    p.add_argument("--map", type=Path, required=True, help="<code>_position_to_item_PRIVATE.csv from make-form")
    p.add_argument("--form", type=Path, required=True, help="the returned Part 1 .xlsx")
    p.add_argument("--output-dir", type=Path, required=True, help="private: stage1-<code>.csv and study_roster.json go here")
    p.add_argument("--partial", action="store_true", help="the rater stopped early: keep the answered rows")
    p.add_argument("--allow-blank-translation", action="store_true", help="a seen video with no translation, confirmed by the rater")
    p.set_defaults(run=stage1)
    p = commands.add_parser("make-form2", help="the released stage 2 CSV as a Part 2 form")
    common(p)
    p.add_argument("--map", type=Path, required=True)
    p.add_argument("--released", type=Path, required=True, help="stage2-<key>.csv as how2sign-stage2 wrote it")
    p.add_argument("--contact", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.set_defaults(run=make_form2)
    p = commands.add_parser("stage2", help="a returned Part 2 form to the stage 2 CSV")
    common(p)
    p.add_argument("--map", type=Path, required=True)
    p.add_argument("--released", type=Path, required=True, help="stage2-<key>.csv as how2sign-stage2 wrote it")
    p.add_argument("--form", type=Path, required=True, help="the returned Part 2 .xlsx")
    p.add_argument("--output", type=Path, required=True, help="private: the filled stage 2 CSV")
    p.add_argument("--partial", action="store_true", help="the rater stopped early: blank choices stay blank")
    p.set_defaults(run=stage2)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
