"""Self-paced raters: answer forms out, answer sheets in (reviewer_package/OPERATOR_GUIDE.md, "Self-paced raters: forms in and out").

Raters work at their own pace and answer in Excel. They see videos named ``Video 01`` .. ``Video NN`` in presentation order, never an
item id. This tool turns a packet group into those forms and turns the returned forms back into the exact CSV sheets that
``build_human_eval_packet.py how2sign-stage2`` and ``score_human_eval.py`` already read. It sends nothing, writes nothing to any store,
and never prints a rater's name or email: from the private roster it reads only the reviewer key, the group and the role. Its messages
name cells and value types only, never an answer, an item id or a reviewer key.

Subcommands:

1. ``make-form``: a rater's Part 1 answer form (``<code> Part 1 answer form.xlsx``, sheet ``Answers``, header on row 4, one row per
   video) and the private position map (``<code>_position_to_item_PRIVATE.csv``: position, video name, item id). With
   ``--videos-zip`` (the group's zip from the packet) it also copies each video in as ``Videos/Video NN.mp4``, checked against the
   key's ``delivered_sha256``.
2. ``stage1``: read a returned Part 1 form. Every row must be answered or marked not viewable, answers come only from the form's
   lists (case and spaces are the only things normalised; a look-alike letter or dash is refused), and anything blank or odd is listed
   and nothing is written: nothing is guessed. Formulas, Excel error values, dates, TRUE/FALSE and numbers shown in a display format are
   refused, since what the rater typed may not be what is stored. Each form carries its key's hash and group in its document
   properties, and a returned form must carry the same. The map is checked against the key (it must be this rater's group, in presentation order), positions go to item ids,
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
import math
from pathlib import Path
import re
import sys
import unicodedata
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


UNMARKED_RATER = "R01"           # the one form made by hand, before marks (2026-12-02): stage1 --unmarked-form takes it and nothing else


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
    checkers, excluded = set(key.get("negation_checkers") or ()), set(key.get("excluded_raters") or ())
    if reviewer in checkers:
        raise Refused("the Deaf negation checker cannot be a rater")
    if reviewer in excluded:
        raise Refused("this rater is on the study's excluded list: the pilot's raters do not rate the main read")
    barred = [k for k in study if k in checkers or k in excluded]
    if barred:
        raise Refused(f"{path}: {len(barred)} {role} entries carry the negation checker's key or a key on the study's excluded list: "
                      "they cannot be on the study roster")
    return dict(code=code, reviewer=reviewer, group=group, role=role, study_roster=study)


def group_items(key: dict, group: int) -> list[dict]:
    return sorted((i for i in key["items"] if i["group"] == group), key=lambda i: i["position"])


def video_label(position: int, count: int) -> str:
    return f"Video {position:0{max(2, len(str(count)))}d}"


def position_map(key: dict, group: int) -> list[dict]:
    items = group_items(key, group)
    return [dict(position=n, video_name=f"{video_label(n, len(items))}.mp4", item_id=i["item_id"]) for n, i in enumerate(items, 1)]


def form_mark(key: dict, group: int, part: int) -> str:
    """What each form carries in its document properties (keywords): the first 12 characters of its key's hash, the group and the part."""
    return f"sign-translator rater form; key {key_sha256(key)[:12]}; group {group}; part {part}"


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


class Form:
    """A returned workbook's answer sheet read twice: ``values`` as shown (cached results), ``formulas`` as typed, and its mark."""

    def __init__(self, values, formulas, mark: str):
        self.values, self.formulas, self.mark = values, formulas, mark


def load_form(path: Path) -> Form:
    path = Path(path)
    payload = path.read_bytes()
    if payload[:2] != b"PK":
        raise Refused(f"{path}: this is not an Excel workbook (.xlsx). Ask the rater to send the .xlsx file back as it is")
    openpyxl = _openpyxl()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*extension is not supported.*", category=UserWarning)   # Excel's own additions
        try:
            shown = openpyxl.load_workbook(io.BytesIO(payload), data_only=True)
            typed = openpyxl.load_workbook(io.BytesIO(payload), data_only=False)
        except Exception as error:                      # a damaged or foreign file: zip, XML (ParseError) or openpyxl's own errors
            raise Refused(f"{path}: this workbook cannot be read ({type(error).__name__})") from None
    if SHEET not in shown.sheetnames:
        raise Refused(f"{path}: there is no sheet named {SHEET}")
    return Form(shown[SHEET], typed[SHEET], (shown.properties.keywords or "").strip())


def check_mark(form: Form, key: dict, group: int, part: int, *, unmarked: bool) -> None:
    if not form.mark:
        if not unmarked:
            raise Refused(f"this form carries no mark of its key and group. Only {UNMARKED_RATER}'s Part 1, made by hand on 2026-12-02, "
                          "lacks one: stage1 takes it with --unmarked-form")
        return
    if form.mark != form_mark(key, group, part):
        raise Refused(f"this form was made for another key, group or part (Part {part} of group {group} under this key was expected)")


def _kind(value) -> str:
    if value is None:
        return "nothing"
    if isinstance(value, bool):
        return "TRUE/FALSE"
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, (datetime.date, datetime.time, datetime.timedelta)):
        return "a date or time"
    return "text" if isinstance(value, str) else type(value).__name__


def _cell(form: Form, row: int, column: int) -> tuple[object, str | None]:
    """(value, issue) of an answer cell: refused when what is stored may not be what the rater typed or saw."""
    typed, shown = form.formulas.cell(row, column), form.values.cell(row, column)
    if typed.data_type == "f" or not isinstance(typed.value, (str, int, float, bool, datetime.date, datetime.time, datetime.timedelta,
                                                               type(None))):
        return None, ("holds a formula, not typed text (Excel reads text that starts with =, +, - or @ as one): ask the rater what "
                      "they meant")
    value = shown.value
    if shown.data_type == "e" or typed.data_type == "e":
        return None, "holds an Excel error value"
    if isinstance(value, bool):
        return None, "Excel turned this answer into TRUE/FALSE: ask the rater what they typed"
    if isinstance(value, (datetime.date, datetime.time, datetime.timedelta)):
        return None, "Excel turned this answer into a date or time: ask the rater what they typed"
    if isinstance(value, (int, float)):
        if (shown.number_format or "General") != "General":
            return None, "a number shown in a display format, so what the rater saw may differ from what is stored"
        if not math.isfinite(value) or abs(value) >= 1e15:
            return None, "a number too large for Excel to keep exactly"
    return value, None


def _blank(value) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _plain(text: str) -> str | None:
    """Case and spaces normalised, nothing else: ``yes / NO`` is ``yes/no``. Any other character outside plain ASCII is refused, not
    folded: NFKC or case folding would read a look-alike (``ſtatement``, a full-width letter, an en dash) as the label."""
    spaced = "".join(" " if ch.isspace() else ch for ch in unicodedata.normalize("NFC", text))
    if not spaced.isascii():
        return None
    return re.sub(r"\s*([/\-])\s*", r"\1", re.sub(r"\s+", " ", spaced.strip())).lower()


def _free_text(value) -> str:
    """A free-text cell, already through ``_cell``: spaces at its ends dropped; a number typed alone is kept as Excel shows it."""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


def _choice(value, labels) -> str | None:
    """The label ``value`` names, in any case and spacing; None if it names none or isn't text or a whole number."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str):
        return None
    plain = _plain(value)
    return None if plain is None else {_plain(label): label for label in labels}.get(plain)


def _not_one_of(value, labels) -> str:
    if isinstance(value, str) and _plain(value) is None:
        return "holds a character that is not plain ASCII (a look-alike letter or dash): retype it from the list"
    return f"holds {_kind(value)} that is not one of {', '.join(labels)}"


def check_title(sheet, code: str, part: int) -> None:
    title = sheet.cell(1, 1).value
    if not isinstance(title, str) or title.strip() != f"Sign-Translator, Part {part} answers. Reviewer code: {code}":
        raise Refused(f"A1 is not the title of rater {code}'s Part {part} form: it is another rater's form, or another part")


def check_table(sheet, header, labels: list[str]) -> list[dict]:
    """Problems with the table's frame: the header, the video labels in column A in order, and anything written outside the table."""
    problems = []
    got = tuple(sheet.cell(HEADER_ROW, c + 1).value for c in range(len(header)))
    if tuple(str(v).strip() if v is not None else None for v in got) != tuple(header):
        return [dict(cell=f"row {HEADER_ROW}", issue="the header row was changed")]
    found = [sheet.cell(FIRST_ROW + n, 1).value for n in range(len(labels))]
    found = [v.strip() if isinstance(v, str) else v for v in found]
    repeated = [f"A{FIRST_ROW + n}" for n, v in enumerate(found) if v is not None and found.count(v) > 1]
    if repeated:
        problems.append(dict(cell="column A", issue=f"a video label is repeated ({', '.join(repeated)}): rows were copied, sorted or moved. "
                                                    "Ask the rater, or use the form as sent"))
    elif found != labels:
        first = next(n for n, (a, b) in enumerate(zip(found, labels)) if a != b)
        problems.append(dict(cell=f"A{FIRST_ROW + first}", issue="column A no longer holds this row's video label: rows were inserted, "
                                                                "deleted, sorted or moved"))
    last = FIRST_ROW + len(labels) - 1
    for row in sheet.iter_rows(min_row=1, max_row=max(sheet.max_row, last)):
        for cell in row:
            inside = HEADER_ROW <= cell.row <= last and cell.column <= len(header)
            if not inside and cell.row > 2 and not _blank(cell.value):
                problems.append(dict(cell=cell.coordinate, issue=f"something ({_kind(cell.value)}) is written outside the table"))
    return problems


def report(problems: list[dict], what: str) -> None:
    lines = [f"{what}: {len(problems)} problem(s); nothing was written. Fix them in a copy of the returned form (never guess an answer: "
             "ask the rater), then run this again."]
    lines += [f"  {p['cell']}{' (' + p['column'] + ')' if p.get('column') else ''}: {p['issue']}" for p in problems]
    raise Refused("\n".join(lines))


def write_once(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise Refused(f"{path} exists with other content: it is written once. Move it aside yourself if it must be redone")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


def parse_positions(text: str | None, count: int, flag: str) -> set[int]:
    """Video positions named on the command line: ``4,7,58-60``."""
    if not text:
        return set()
    out = set()
    for part in text.split(","):
        bounds = part.strip().split("-")
        try:
            low, high = int(bounds[0]), int(bounds[-1])
        except ValueError:
            raise Refused(f"{flag} takes video positions such as 4,7,58-60") from None
        if len(bounds) > 2 or not 1 <= low <= high <= count:
            raise Refused(f"{flag} takes video positions from 1 to {count}, such as 4,7,58-60")
        out |= set(range(low, high + 1))
    return out


def _span(positions) -> str:
    return ",".join(str(p) for p in sorted(positions))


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


def part1_form(code: str, count: int, contact: str, mark: str | None = None) -> bytes:
    """R01's form, made by hand on 2026-12-02, is this with no mark; every later form carries ``form_mark`` in its keywords."""
    openpyxl, s = _styles()
    book = openpyxl.Workbook()
    if mark:
        book.properties.keywords = mark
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


def part2_form(code: str, labels: list[str], options: list[list[str]], contact: str, mark: str) -> bytes:
    openpyxl, s = _styles()
    book = openpyxl.Workbook()
    book.properties.keywords = mark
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

def read_part1(form: Form, labels: list[str], *, blank_translation: set[int]) -> tuple[list[dict | None], list[dict]]:
    """([answers per position, None if the row is empty], problems) of a returned Part 1 form."""
    problems = check_table(form.values, PART1_HEADER, labels)
    if problems:
        return [], problems
    rows = []
    for n in range(len(labels)):
        r = FIRST_ROW + n
        issues = []

        def bad(column: int, issue: str) -> None:
            issues.append(dict(cell=f"{'ABCDEFGH'[column]}{r}", column=PART1_HEADER[column], issue=issue))
        cells = []
        for column in range(1, len(PART1_HEADER)):
            value, issue = _cell(form, r, column + 1)
            if issue:
                bad(column, issue)
            cells.append(value)
        if issues:
            problems += issues
            rows.append(None)
            continue
        seen, said, kind, negated, topic, natural, notes = cells
        if all(_blank(v) for v in cells):
            rows.append(None)
            continue
        viewable = _choice(seen, YES_NO_LABELS)
        translation, note = _free_text(said), _free_text(notes)
        if _blank(seen):
            bad(1, "blank: choose Yes or No (No if the video did not play or could not be judged)")
        elif viewable is None:
            bad(1, _not_one_of(seen, YES_NO_LABELS))
        elif viewable == "No":
            filled = [PART1_HEADER[c] for c, v in zip(range(2, 7), (said, kind, negated, topic, natural)) if not _blank(v)]
            if filled:
                bad(1, f"No, yet answered ({', '.join(filled)}): ask the rater which is right")
        else:
            if not translation and n + 1 not in blank_translation:
                bad(2, f"blank (position {n + 1}): name it in --allow-blank-translation only after the rater confirms they had no answer")
            for column, value, labels_ in ((3, kind, SENTENCE_TYPE_LABELS), (4, negated, YES_NO_LABELS), (5, topic, YES_NO_LABELS),
                                           (6, natural, NATURALNESS_LABELS)):
                if _blank(value):
                    bad(column, "blank")
                elif _choice(value, labels_) is None:
                    bad(column, _not_one_of(value, labels_))
        if n + 1 in blank_translation and not issues and (viewable != "Yes" or translation):
            bad(2, f"position {n + 1} is named in --allow-blank-translation, but it is not a seen video with no translation")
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


def released_path(path: Path, reviewer: str) -> Path:
    """The released stage 2 file: given, or found in the directory ``how2sign-stage2`` wrote it to, so no command names the key."""
    path = Path(path)
    if path.is_dir():
        path = path / f"stage2-{reviewer[:12]}.csv"
        if not path.exists():
            raise Refused("no stage 2 file for this rater in that folder: release it with how2sign-stage2 first")
    return path


def read_released(path: Path, reviewer: str) -> tuple[list[dict], bool]:
    """The released stage 2 CSV as ``how2sign-stage2`` wrote it, refused if its bytes no longer re-serialise exactly (opened and saved
    by another program) or if it is another rater's."""
    payload = released_path(path, reviewer).read_bytes()
    try:
        text = decode_sheet(payload)
    except SheetError as error:
        raise Refused(f"the released stage 2 file: {error}") from None
    rows = list(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))))
    bom = payload.startswith(b"\xef\xbb\xbf")
    if not rows or tuple(rows[0].keys()) != STAGE2_COLUMNS or stage2_bytes(rows, bom) != payload:
        raise Refused("the released stage 2 file is not the one how2sign-stage2 wrote, byte for byte. Use the file it wrote, never one "
                      "opened and saved in Excel")
    if {r["reviewer_sha256"] for r in rows} != {reviewer}:
        raise Refused("the released stage 2 file is another rater's")
    return rows, bom


def stage2_bytes(rows: list[dict], bom: bool) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=STAGE2_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return (b"\xef\xbb\xbf" if bom else b"") + out.getvalue().encode()


def released_positions(rows: list[dict], position_rows: list[dict]) -> list[dict]:
    """The map's row (position, video name) of each released stage 2 row, in order."""
    of = {r["item_id"]: r for r in position_rows}
    missing = sum(r["item_id"] not in of for r in rows)
    if missing:
        raise Refused(f"the stage 2 file holds {missing} items not on this rater's map")
    return [of[r["item_id"]] for r in rows]


def read_part2(form: Form, mapped: list[dict], rows: list[dict], *, partial: set[int]) -> tuple[list[str], list[dict]]:
    labels = [m["video_name"].removesuffix(".mp4") for m in mapped]
    problems = check_table(form.values, PART2_HEADER, labels)
    if problems:
        return [], problems
    choices = []
    for n, (m, released) in enumerate(zip(mapped, rows)):
        r, position = FIRST_ROW + n, m["position"]
        offered = [form.values.cell(r, c).value for c in range(2, 6)]
        if ([form.formulas.cell(r, c).data_type for c in range(2, 6)] != ["s"] * 4
                or [("" if v is None else str(v)) for v in offered] != [released[f"option_{o}"] for o in OPTIONS]):
            problems.append(dict(cell=f"B{r}:E{r}", column="a-d", issue="the offered sentences were changed: use the form as sent"))
        value, issue = _cell(form, r, 6)
        if issue:
            problems.append(dict(cell=f"F{r}", column=PART2_HEADER[5], issue=issue))
            choices.append("")
            continue
        if _blank(value):
            if position not in partial:
                problems.append(dict(cell=f"F{r}", column=PART2_HEADER[5],
                                     issue=f"blank (position {position}): name it in --partial only if the rater stopped early"))
            choices.append("")
            continue
        if position in partial:
            problems.append(dict(cell=f"F{r}", column=PART2_HEADER[5], issue=f"position {position} is named in --partial, but it is answered"))
        choice = _choice(value, OPTIONS)
        if choice is None:
            problems.append(dict(cell=f"F{r}", column=PART2_HEADER[5], issue=_not_one_of(value, OPTIONS)))
        choices.append(choice or "")
    unknown = partial - {m["position"] for m in mapped}
    if unknown:
        problems.append(dict(cell="--partial", issue=f"positions {_span(unknown)} are not on this Part 2 form"))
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
                    raise Refused(f"{args.videos_zip} has no video for position {r['position']}: is it group {rater['group']}'s zip?")
                payload = z.read(member)
                expected = items[r["item_id"]].get("delivered_sha256")
                if expected and hashlib.sha256(payload).hexdigest() != expected:
                    raise Refused(f"the video for position {r['position']} does not match the key's delivered_sha256")
                videos.append((paths["videos"] / r["video_name"], payload))
    write_once(paths["map"], write_map(rows))
    paths["folder"].mkdir(parents=True, exist_ok=True)
    paths["form"].write_bytes(part1_form(args.rater, len(rows), args.contact, form_mark(key, rater["group"], 1)))
    for path, payload in videos:
        write_once(path, payload)
    print(json.dumps(dict(rater=args.rater, group=rater["group"], videos=len(rows), copied=len(videos), map=str(paths["map"]),
                          form=str(paths["form"])), indent=1))
    print(f"Share only the folder {paths['folder']} with the rater. The map stays with you.")
    return 0


def stage1(args) -> int:
    if args.unmarked_form and args.rater != UNMARKED_RATER:
        raise Refused(f"--unmarked-form is only for {UNMARKED_RATER}'s hand-made Part 1: every other form carries its mark")
    key = load_key(args.key)
    rater = rater_entry(args.roster_private, args.rater, key)
    position_rows = load_map(args.map, key, rater["group"])
    count = len(position_rows)
    partial = parse_positions(args.partial, count, "--partial")
    blank_translation = parse_positions(args.allow_blank_translation, count, "--allow-blank-translation")
    form = load_form(args.form)
    check_title(form.values, args.rater, 1)
    check_mark(form, key, rater["group"], 1, unmarked=args.unmarked_form)
    labels = [r["video_name"].removesuffix(".mp4") for r in position_rows]
    answers, problems = read_part1(form, labels, blank_translation=blank_translation)
    if not problems:
        empty = {n + 1 for n, a in enumerate(answers) if a is None}
        if len(empty) == count:
            problems.append(dict(cell="the form", issue="no row is answered"))
        problems += [dict(cell=f"row {FIRST_ROW + p - 1}", issue=f"not answered (position {p}): name it in --partial only if the rater "
                                                                 "stopped there; Part 1 is then final") for p in sorted(empty - partial)]
        problems += [dict(cell=f"row {FIRST_ROW + p - 1}", issue=f"position {p} is named in --partial, but it is answered")
                     for p in sorted(partial - empty)]
    if problems:
        report(problems, f"{args.form}")
    text = stage1_sheet(key, answers, position_rows, rater["reviewer"])
    parsed, issues = parse_stage1(text, key)                        # the existing reader takes it as is, or nothing is written
    if issues or len(parsed) != sum(a is not None for a in answers):
        raise Refused(f"the written sheet would not read back cleanly ({len(issues)} problems): nothing was written")
    out = Path(args.output_dir)
    sheet_path = out / f"stage1-{args.rater}.csv"
    write_once(sheet_path, text.encode())
    roster_path = out / "study_roster.json"
    roster_path.write_text(json.dumps(rater["study_roster"], indent=1, sort_keys=True) + "\n")
    receipts = out / "receipts.json"
    stage2_dir = out / "stage2"
    command = [sys.executable, str(ROOT / "scripts" / "build_human_eval_packet.py"), "how2sign-stage2", "--key", str(args.key),
               "--roster", str(roster_path), "--stage1-sheet", str(sheet_path), "--receipts", str(receipts), "--output-dir", str(stage2_dir)]
    if partial:
        command.append("--partial")
    print(json.dumps(dict(rater=args.rater, group=rater["group"], rows=len(answers), viewable=sum(bool(a) and a["viewable"] == "yes" for a in answers),
                          not_viewable=sum(bool(a) and a["viewable"] == "no" for a in answers), unanswered=sum(a is None for a in answers),
                          sheet=str(sheet_path), sheet_sha256=hashlib.sha256(text.encode()).hexdigest(), study_roster=str(roster_path)), indent=1))
    print("\nRelease stage 2 (stage 1 is final from then on):\n  " + " ".join(_quoted(c) for c in command))
    print(f"\nIt writes this rater's stage 2 file into {stage2_dir}; pass that folder to make-form2 as --released.")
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
    mapped = released_positions(rows, position_rows)
    paths = part2_paths(args.output_dir, args.rater)
    if paths["form"].exists():
        raise Refused(f"{paths['form']} exists: a form is made once. Move it aside yourself if it must be remade")
    paths["folder"].mkdir(parents=True, exist_ok=True)
    paths["form"].write_bytes(part2_form(args.rater, [m["video_name"].removesuffix(".mp4") for m in mapped],
                                         [[r[f"option_{o}"] for o in OPTIONS] for r in rows], args.contact, form_mark(key, rater["group"], 2)))
    print(json.dumps(dict(rater=args.rater, videos=len(rows), form=str(paths["form"])), indent=1))
    print(f"Send {paths['form'].name} to the rater; they keep using the Part 1 videos.")
    return 0


def stage2(args) -> int:
    key = load_key(args.key)
    rater = rater_entry(args.roster_private, args.rater, key)
    position_rows = load_map(args.map, key, rater["group"])
    rows, bom = read_released(args.released, rater["reviewer"])
    mapped = released_positions(rows, position_rows)
    partial = parse_positions(args.partial, len(position_rows), "--partial")
    form = load_form(args.form)
    check_title(form.values, args.rater, 2)
    check_mark(form, key, rater["group"], 2, unmarked=False)
    choices, problems = read_part2(form, mapped, rows, partial=partial)
    if not problems and not any(choices):
        problems.append(dict(cell="the form", issue="no choice is answered"))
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
    unmarked = f"{UNMARKED_RATER}'s hand-made Part 1 only (made 2026-12-02, before forms carried their key's mark); refused for any other rater"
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
    p.add_argument("--partial", metavar="POSITIONS", help="the rater stopped early: the empty rows, by video position (e.g. 58-60)")
    p.add_argument("--allow-blank-translation", metavar="POSITIONS", help="seen videos with no translation, confirmed by the rater, by position")
    p.add_argument("--unmarked-form", action="store_true", help=unmarked)
    p.set_defaults(run=stage1)
    p = commands.add_parser("make-form2", help="the released stage 2 CSV as a Part 2 form")
    common(p)
    p.add_argument("--map", type=Path, required=True)
    p.add_argument("--released", type=Path, required=True, help="how2sign-stage2's output folder (or the file it wrote there)")
    p.add_argument("--contact", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.set_defaults(run=make_form2)
    p = commands.add_parser("stage2", help="a returned Part 2 form to the stage 2 CSV")
    common(p)
    p.add_argument("--map", type=Path, required=True)
    p.add_argument("--released", type=Path, required=True, help="how2sign-stage2's output folder (or the file it wrote there)")
    p.add_argument("--form", type=Path, required=True, help="the returned Part 2 .xlsx")
    p.add_argument("--output", type=Path, required=True, help="private: the filled stage 2 CSV")
    p.add_argument("--partial", metavar="POSITIONS", help="the rater stopped early: the blank choices, by video position")
    p.set_defaults(run=stage2)
    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    raise SystemExit(main())
