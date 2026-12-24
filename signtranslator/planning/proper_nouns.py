"""An offline detector of names and proper nouns in English captions, for the meaning trace v2
(``meaning_trace.extract_items(..., version="v2")``). Pure and deterministic: no model, no download, no corpus.

**Evidence** (each entity records the first that found it as ``source``):

* ``speaker``: a speaker label opening the text ("David: ...", "GINA KENNEDY: ..."): one to three capitalised words
  before a colon, a single word only if it is a known first name or written in capitals, never a label word
  (``LABEL_WORDS``: "Note:", "Step:", ...).
* ``capitalised``: a capitalised word that does not open its sentence, a clause after a colon, a quotation mark or a
  bracket (v1's rule, tightened): not "I", a discourse opener, a greeting or an interjection, not a single letter ("the C chord") and
  not a common acronym (``COMMON_ACRONYMS``: TV, DVD, SUV, ...). Consecutive capitalised words of one clause are one
  entity, "of" joins two ("Bank of America").
* ``gazetteer``: a word or phrase of the small built-in lists (``GAZETTEER``: days, months, holidays, countries, US
  states, large cities, nationalities and languages, regions, common first names and surnames, a few large brands) in
  any position and any case, so a sentence-initial name ("Japan has ...") and all-caps text are covered. Words that are
  also common English words (``HOMOGRAPHS``: bill, may, mark, rose, turkey, ...) count only as capitalised evidence,
  "May" also after a month preposition or before a day number ("in May", "May 5").
* ``title``: a capitalised word after a title abbreviation (Mr., Dr., ...), which ends a sentence for the tokenizer.

**Casing mode.** In a sentence written in capitals (70% of its words of two letters or more, at least two), case
says nothing: only the gazetteer and speaker labels count there. Title Case gets no mode of its own (``casing_mode``).

The lists are facts written for this module (no third-party list is copied); they are deliberately small: a fluent
reviewer, not these rules, decides what a name is. Known misses: sentence-initial names outside the lists, lower-case
names outside the lists, homographs at a sentence's start ("Bill said ...").
"""
from __future__ import annotations

from ..grammar import nmm_layer as nl

DAYS = frozenset("monday tuesday wednesday thursday friday saturday sunday".split())
MONTHS = frozenset("january february march april may june july august september october november december".split())
HOLIDAYS = frozenset("christmas easter halloween thanksgiving hanukkah chanukah passover ramadan kwanzaa".split())
COUNTRIES = frozenset("""
afghanistan albania algeria argentina australia austria bangladesh belgium bolivia brazil bulgaria cambodia cameroon
canada chile colombia croatia cuba denmark ecuador egypt england ethiopia finland france germany ghana greece guatemala
haiti honduras hungary iceland india indonesia iran iraq ireland israel italy jamaica japan jordan kenya korea lebanon
liberia malaysia mexico mongolia morocco nepal netherlands nicaragua nigeria norway pakistan panama paraguay peru
philippines poland portugal russia scotland senegal serbia singapore somalia spain sudan sweden switzerland syria taiwan
thailand tunisia uganda ukraine uruguay venezuela vietnam wales zimbabwe britain america usa
""".split())
US_STATES = frozenset("""
alabama alaska arizona arkansas california colorado connecticut delaware florida georgia hawaii idaho illinois indiana
iowa kansas kentucky louisiana maine maryland massachusetts michigan minnesota mississippi missouri montana nebraska
nevada ohio oklahoma oregon pennsylvania tennessee texas utah vermont virginia washington wisconsin wyoming
""".split())
CITIES = frozenset("""
chicago boston seattle portland atlanta dallas houston denver miami detroit philadelphia pittsburgh baltimore cleveland
nashville memphis austin toronto montreal vancouver london paris rome berlin madrid tokyo beijing moscow dublin sydney
brooklyn manhattan hollywood
""".split())
NATIONALITIES = frozenset("""
american americans african asian european english british french spanish german italian chinese japanese korean mexican
canadian irish scottish russian indian arabic hebrew greek dutch swedish polish portuguese brazilian egyptian austrian
australian swiss thai vietnamese filipino cuban jamaican hawaiian latin caribbean atlantic pacific mediterranean asl
""".split())
REGIONS = frozenset("africa asia europe antarctica".split())
FIRST_NAMES = frozenset("""
james john robert michael william david richard joseph thomas charles christopher daniel matthew anthony donald steven
paul andrew joshua kenneth kevin brian george edward ronald timothy jason jeffrey ryan jacob gary nicholas eric jonathan
stephen larry justin scott brandon benjamin samuel gregory alexander patrick dennis jerry tyler aaron jose henry adam
douglas nathan peter zachary kyle walter harold jeremy ethan carl keith roger gerald christian terry sean arthur noah
lawrence jesse joe bryan billy albert dylan bruce gabriel alan juan logan wayne ralph roy eugene randy vincent russell
louis philip bobby johnny bradley mike jim tom dave steve chris matt tony dan nick sam ben jeff greg tim ken
mary patricia jennifer linda elizabeth barbara susan jessica sarah karen nancy lisa betty margaret sandra ashley
kimberly emily donna michelle amanda dorothy melissa deborah stephanie rebecca sharon laura cynthia kathleen amy shirley
angela helen anna brenda pamela nicole emma samantha katherine christine debra rachel catherine carolyn janet ruth maria
heather diane julie joyce victoria olivia kelly christina lauren joan evelyn judith megan cheryl andrea hannah martha
jacqueline frances gloria ann teresa kathryn sara janice alice madison doris abigail julia judy beverly denise marilyn
amber danielle theresa sophia marie diana brittany natalie isabella charlotte alexis kayla jenny kate katie liz beth
jackie gina
""".split())
SURNAMES = frozenset("""
smith johnson williams jones garcia miller davis rodriguez martinez hernandez lopez gonzalez wilson anderson taylor moore
jackson martin perez thompson harris sanchez clark ramirez lewis robinson walker allen wright torres nguyen flores adams
nelson rivera campbell mitchell carter roberts kennedy
""".split())
BRANDS = frozenset("""
google facebook youtube microsoft walmart instagram twitter netflix disney nike adidas toyota honda chevrolet nissan bmw
ikea starbucks pepsi photoshop iphone ipad
""".split())
#: multi-word entries, as token tuples
PHRASES = frozenset(tuple(p.split()) for p in (
    "new york", "new jersey", "new mexico", "new hampshire", "north carolina", "south carolina", "north dakota",
    "south dakota", "west virginia", "rhode island", "los angeles", "san francisco", "san diego", "las vegas",
    "new orleans", "salt lake city", "hong kong", "united states", "united kingdom", "north america", "south america",
    "middle east", "new zealand", "south africa", "puerto rico", "washington dc", "st louis", "coca cola"))
#: proper nouns that are also common English words: capitalised evidence only
HOMOGRAPHS = frozenset("""
may march august bill will mark rose grace hope joy faith art jack pat sue bob frank rich grant dean drew gene ray rob
robin sandy holly ivy lily dawn summer chase hunter miles max carol china turkey jersey nice reading bath mobile phoenix
buffalo brown white black green young king hill wood baker hall cook price stone bush rice lane turner carpenter apple
amazon target subway shell gap dove tide sprite windows office word ford
""".split())
GAZETTEER = (DAYS | MONTHS | HOLIDAYS | COUNTRIES | US_STATES | CITIES | NATIONALITIES | REGIONS | FIRST_NAMES | SURNAMES
             | BRANDS) - HOMOGRAPHS
#: proper nouns ASL signs with a sign of its own (a plan entry equal to one of them carries the name); the rest need
#: fingerspelling or a name sign the vocabulary does not have
SIGNED_PROPER = (DAYS | MONTHS | HOLIDAYS | frozenset("""
america american americans english england britain british french france spanish spain mexico mexican italian italy
german germany chinese china japanese japan canada canadian africa african europe european asia asian india indian
russia russian irish ireland california texas florida york washington chicago boston hawaii alaska god jesus bible
mom dad mother father grandma grandpa asl
""".split()))
COMMON_ACRONYMS = frozenset("""
tv dvd dvds cd cds pc pcs dj djs id ph uv ac dc cpr atm gps usb led leds lcd mp3 am pm ok bbq diy asap faq hdmi suv suvs
rv atv hvac pvc cpu ram rom html url pdf jpeg dna rpm mph psi mri ct er icu iv bmi abs vs etc hd vhs aa aaa abc ufo tlc
""".split())
OPENER_WORDS = nl.OPENERS | frozenset({"hi", "hello", "hey", "yes", "no", "oh", "wow", "please", "thanks", "o'kay", "okay",
                                       "ok", "internet", "web"})
LABEL_WORDS = frozenset("note step warning tip caution important update answer question example ingredients demo "
                        "q a narrator speaker man woman".split())
TITLES = frozenset("mr mrs ms dr prof st".split())
MONTH_BEFORE = frozenset("in on of since until till by early late mid last next this every from through".split())


def _stem(word: str) -> str:
    """Without a possessive ("John's" -> john)."""
    return word[:-2] if word.endswith("'s") and len(word) > 2 else word


def _cap(surface: str | None) -> bool:
    return bool(surface) and surface[:1].isupper()


def _upper(surface: str | None) -> bool:
    return bool(surface) and len(surface) >= 2 and surface.replace("'", "").isalpha() and surface.isupper()


def casing_mode(sent) -> str:
    """"upper" (written in capitals) or "normal" for one sentence's tokens. (No Title Case mode: in How2Sign's c02/c04
    train captions the sentences with every longer word capitalised are mostly names: "This is Julio Nutt at the Jim
    McLean Golf School.")"""
    words = [t for t in sent if t["surface"] and t["surface"].replace("'", "").isalpha() and t["text"].split("'")[0] != "i"]
    long = [t for t in words if len(t["surface"]) >= 2]
    if len(long) >= 2 and sum(_upper(t["surface"]) for t in long) >= .7 * len(long):
        return "upper"
    return "normal"


def _starts(toks) -> set[int]:
    """Tokens at which case says nothing: a sentence's first, a clause's first after a colon, a token after an opening
    quotation mark or parenthesis."""
    out = set()
    for k, t in enumerate(toks):
        if k == 0 or toks[k - 1]["sentence"] != t["sentence"]:
            out.add(k)
        before = t["before"] or ""
        if any(c in before for c in ':"“()[]') and k:
            out.add(k)
    return out


def _speaker(toks) -> tuple[int, int] | None:
    """The span of a speaker label opening the text, if any (module docstring)."""
    for n in (1, 2, 3):
        if len(toks) <= n:
            break
        head = toks[:n]
        after = head[-1]["after"] or ""
        if not after.lstrip().startswith(":"):
            continue
        if any(not _cap(t["surface"]) or t["text"] in LABEL_WORDS or t["text"] in OPENER_WORDS for t in head):
            return None
        if n == 1 and not (_upper(head[0]["surface"]) or _stem(head[0]["text"]) in FIRST_NAMES):
            return None
        return 0, n - 1
    return None


def _month_context(toks, k: int) -> bool:
    prev = toks[k - 1]["text"] if k else None
    nxt = toks[k + 1]["text"] if k + 1 < len(toks) else None
    return prev in MONTH_BEFORE or (nxt is not None and nxt[:1].isdigit())


def detect(toks) -> list[dict]:
    """Entities of ``meaning_trace.tokens_of`` tokens: ``{"lo", "hi", "source"}`` (module docstring), in order."""
    n = len(toks)
    if not n:
        return []
    modes = {s: casing_mode([t for t in toks if t["sentence"] == s]) for s in {t["sentence"] for t in toks}}
    starts = _starts(toks)
    found: dict[int, tuple[int, str]] = {}                      # lo -> (hi, source)
    taken: set[int] = set()

    def add(lo, hi, source):
        if any(j in taken for j in range(lo, hi + 1)):
            return
        found[lo] = (hi, source)
        taken.update(range(lo, hi + 1))

    sp = _speaker(toks)
    if sp:
        add(*sp, "speaker")
    # gazetteer phrases, then words
    for k in range(n):
        for ph in PHRASES:
            if tuple(_stem(t["text"]) for t in toks[k:k + len(ph)]) == ph and \
                    len({t["clause"] for t in toks[k:k + len(ph)]}) == 1:
                add(k, k + len(ph) - 1, "gazetteer")
    for k, t in enumerate(toks):
        w = _stem(t["text"])
        if w in GAZETTEER:
            add(k, k, "gazetteer")
        elif w == "may" and _cap(t["surface"]) and modes[t["sentence"]] == "normal" and _month_context(toks, k):
            add(k, k, "gazetteer")
    # a name after a title abbreviation ("Dr. Smith": the tokenizer ends a sentence at "Dr.")
    for k in range(1, n):
        if toks[k - 1]["text"] in TITLES and _cap(toks[k - 1]["surface"]) and _cap(toks[k]["surface"]) \
                and modes[toks[k]["sentence"]] == "normal":
            add(k - 1, k, "title")
    # capitalised words
    k = 0
    while k < n:
        t = toks[k]
        if not _capitalised_name(toks, k, starts, modes):
            k += 1
            continue
        hi = k
        while hi + 1 < n and toks[hi + 1]["clause"] == t["clause"]:
            nxt = toks[hi + 1]
            if _cap(nxt["surface"]) and nxt["text"].split("'")[0] != "i" and nxt["text"] not in OPENER_WORDS:
                hi += 1
            elif nxt["text"] == "of" and hi + 2 < n and toks[hi + 2]["clause"] == t["clause"] and \
                    _capitalised_name(toks, hi + 2, starts, modes):
                hi += 2
            else:
                break
        if any(j in taken for j in range(k, hi + 1)):            # widen a gazetteer hit to the capitalised run
            overlapping = [lo for lo, (h, _) in found.items() if lo <= hi and h >= k]
            lo0 = min([k] + overlapping)
            hi0 = max([hi] + [found[lo][0] for lo in overlapping])
            source = found[min(overlapping)][1]
            for lo in overlapping:
                taken.difference_update(range(lo, found[lo][0] + 1))
                del found[lo]
            add(lo0, hi0, source)
        else:
            add(k, hi, "capitalised")
        k = hi + 1
    out = []
    for lo in sorted(found):                                    # adjacent hits of one clause are one name ("David Smith")
        hi, source = found[lo]
        if out and out[-1]["hi"] + 1 == lo and toks[lo]["clause"] == toks[out[-1]["lo"]]["clause"]:
            out[-1]["hi"] = hi
        else:
            out.append(dict(lo=lo, hi=hi, source=source))
    return out


def _capitalised_name(toks, k: int, starts, modes) -> bool:
    t = toks[k]
    s = t["surface"]
    if not _cap(s) or k in starts or modes[t["sentence"]] != "normal":
        return False
    w = t["text"]
    if w.split("'")[0] == "i" or w in OPENER_WORDS or len(s.replace("'", "")) < 2 or not s[:1].isalpha():
        return False
    return not (_upper(s) and _stem(w) in COMMON_ACRONYMS)
