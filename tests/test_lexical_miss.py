"""Lever L, the lexical-miss mapping (signtranslator/generation/lexical_miss.py), the concept map's builder (scripts/build_concept_map.py)
and the miss inventory's categories (scripts/vocab_miss_inventory.py). DRAFT lever: nothing here is switched on. No R2, no GPU, no
instrument."""
from pathlib import Path
import json
import random
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_concept_map as BCM  # noqa: E402
import vocab_miss_inventory as VMI  # noqa: E402
from signtranslator.eval import content_words as CW  # noqa: E402
from signtranslator.generation import lexical_miss as L  # noqa: E402
from signtranslator.generation import meaning_pack as MP  # noqa: E402
from signtranslator.generation.compositional import STOP_WORDS, normalise, selection_details  # noqa: E402
from signtranslator.generation.vocabulary_expansion import expanded_selection, words_and_groups  # noqa: E402

VOCAB = {w: 1.0 for w in """say make think tell child man woman go see take know meeting city movie start inform she we they
the school deaf people interpreter community must should possible find feel give""".split() if w != "the"}
TABLE = {"conference": "meeting", "community": "city", "video": "movie", "begin": "start", "information": "inform", "need": "should",
         "able": "possible", "provide": "give"}


def mapped(text, vocab=VOCAB, **kw):
    rows = selection_details(text, vocab)
    return L.map_misses(rows, text, vocab, table=kw.pop("table", TABLE), **kw)


def entries(rows):
    return [(r["tokens"], r["entry"], r["kind"], r.get("via")) for r in rows]


# ---- the irregular table -----------------------------------------------------------------------------------------------------------

def test_irregular_table_holds_the_common_forms_and_none_of_the_ambiguous_ones():
    want = dict(said="say", made="make", thought="think", told="tell", felt="feel", found="find", went="go", took="take", saw="see",
                knew="know", children="child", men="man", women="woman", gave="give", brought="bring", written="write")
    assert {k: L.IRREGULAR[k] for k in want} == want
    for f in L.AMBIGUOUS:
        assert f not in L.IRREGULAR
    assert "left" not in L.IRREGULAR and "bit" not in L.IRREGULAR and "lives" not in L.IRREGULAR
    assert all(f != b for f, b in L.IRREGULAR.items())                 # a form equal to its base needs nothing


def test_irregular_forms_that_two_bases_share_are_dropped():
    # "found" is find's past and found's base in the table? only find lists it: kept. "lay" is lie's past and lay's base: never.
    assert L.IRREGULAR["found"] == "find"
    assert "lay" not in L.IRREGULAR


# ---- the pass ----------------------------------------------------------------------------------------------------------------------

def test_irregular_and_concept_rows_replace_only_unmatched_tokens():
    text = "She said the conference was for children in our community."
    rows = mapped(text)
    got = {r["tokens"][0]: (r["entry"], r["kind"], r.get("via")) for r in rows}
    assert got["said"] == ("say", "fallback", "irregular")
    assert got["children"] == ("child", "fallback", "irregular")
    assert got["conference"] == ("meeting", "fallback", "concept")
    assert got["community"] == ("community", "exact", None)              # in the vocabulary: matched by the selection, never touched
    assert got["she"] == ("she", "exact", None)
    assert [t for r in rows for t in r["tokens"]] == normalise(text)


def test_official_rows_are_never_changed():
    for text in ("We think the school is good.", "Deaf people know.", "They make it."):
        base = selection_details(text, VOCAB)
        rows = mapped(text)
        for b, r in zip(base, rows):
            if b["kind"] != "unmatched":
                assert b == r


def test_concept_map_reaches_through_regular_and_irregular_inflections():
    rows = mapped("The conferences and videos began.")
    got = {r["tokens"][0]: (r["entry"], r.get("via"), r.get("form")) for r in rows if r.get("via")}
    assert got["conferences"] == ("meeting", "concept", "conference")
    assert got["videos"] == ("movie", "concept", "video")
    assert got["began"] == ("start", "concept", "begin")           # began: begin (irregular, not an entry), then the map


def test_names_by_capital_are_left_for_fingerspelling():
    rows = mapped("We met Said at the Conference today.", vocab=dict(VOCAB, met=1.0, today=1.0))
    got = {r["tokens"][0]: r for r in rows}
    assert got["said"]["kind"] == "unmatched" and got["conference"]["kind"] == "unmatched"
    rows = mapped("Conference was good. Said she.")                    # sentence starts: not names
    got = {r["tokens"][0]: r for r in rows}
    assert got["conference"].get("via") == "concept" and got["said"].get("via") == "irregular"


def test_a_text_mostly_in_capitals_has_no_case_evidence():
    assert L.name_like("SHE SAID THE CONFERENCE WAS GOOD") == [False] * 6
    rows = mapped("SHE SAID THE CONFERENCE WAS GOOD")
    assert {r["tokens"][0]: r.get("via") for r in rows}["conference"] == "concept"


def test_modal_words_and_lexical_modal_spans_are_left_to_the_modality_mapping():
    rows = mapped("We need help and we are able to go. She needs it and needed more.")
    got = {r["tokens"][0]: r for r in rows}
    assert got["need"]["kind"] == "unmatched" and "via" not in got["need"]
    assert got["needs"]["kind"] == got["needed"]["kind"] == "unmatched"
    assert got["able"]["kind"] == "unmatched"
    rows = mapped("Her ability was clear.", table=dict(TABLE, ability="possible"))
    assert {r["tokens"][0]: r.get("via") for r in rows}["ability"] == "concept"


def test_ambiguous_forms_are_never_mapped():
    rows = mapped("She left a bit.", table=dict(TABLE, left="go", bit="little"))
    assert all("via" not in r for r in rows)


def test_targets_discipline_and_admitted_entries():
    text = "She said the conference was over."
    rows = mapped(text, targets=frozenset({"she"}))
    assert all(r.get("via") is None for r in rows)
    rows = mapped(text, targets=frozenset({"say"}))
    assert {r["tokens"][0]: r.get("via") for r in rows} == dict(she=None, said="irregular", the=None, conference=None, was=None, over=None)
    vocab = {k: v for k, v in VOCAB.items() if k != "meeting"}
    rows = mapped(text, vocab=vocab, extra_vocab={"meeting": 1.2}, targets=frozenset())
    assert {r["tokens"][0]: r["entry"] for r in rows}["conference"] == "meeting"


def test_stop_words_and_single_letters_are_never_targets():
    rows = mapped("The conference.", table={"conference": "a"}, vocab=dict(VOCAB, a=1.0))
    assert all("via" not in r for r in rows)
    rows = mapped("The conference.", table={"conference": "is"}, vocab=dict(VOCAB, **{"is": 1.0}))
    assert all("via" not in r for r in rows)


def test_switched_off_is_the_identity_and_mapped_rows_keep_other_vias():
    text = "We can't say she said 7 things at the conference."
    base = expanded_selection(text, VOCAB, contractions=True, digits=True)
    assert L.map_misses(base, text, VOCAB, irregular=False, concepts=False, table=TABLE) == base
    out = L.map_misses(base, text, VOCAB, table=TABLE)
    for r in base:
        if "via" in r:
            assert r in out


def test_misaligned_cased_tokens_map_nothing(monkeypatch):
    monkeypatch.setattr(L, "name_like", lambda text: None)
    text = "She said it."
    assert L.map_misses(selection_details(text, VOCAB), text, VOCAB, table=TABLE) == selection_details(text, VOCAB)


def test_rows_that_do_not_cover_the_text_are_refused():
    with pytest.raises(ValueError):
        L.map_misses(selection_details("She said it.", VOCAB)[:1], "She said it.", VOCAB, table=TABLE)


def test_never_unsigns_and_keeps_token_order_on_random_texts():
    rng = random.Random(7)
    words = "she said the conference children deaf video began went left able need information community we make".split()
    for _ in range(300):
        text = " ".join(rng.choice(words) for _ in range(rng.randint(1, 12)))
        base = selection_details(text, VOCAB)
        rows = L.map_misses(base, text, VOCAB, table=TABLE)
        assert [t for r in rows for t in r["tokens"]] == normalise(text)
        kb = [r["kind"] in ("exact", "fallback") for r in base for _ in r["tokens"]]
        kr = [r["kind"] in ("exact", "fallback") for r in rows for _ in r["tokens"]]
        assert all(b <= r for b, r in zip(kb, kr))
        assert words_and_groups(rows)[1] == [None] * len(words_and_groups(rows)[0])


def test_on_the_meaning_pack_selection_only_unmatched_rows_change():
    text = "You can't say she said the conference must start."
    vocab = dict(VOCAB, cannot=1.0, you=1.0)
    opts = dict(contractions=True, digits=True, fix_targets=frozenset(vocab), extra_vocab=None)
    base = MP.pack_selection(text, vocab, opts, modality=True)
    rows = L.map_misses(base, text, vocab, table=TABLE)
    changed = [(b, r) for b, r in zip(base, rows) if b != r] if len(base) == len(rows) else None
    assert changed is not None and all(b["kind"] == "unmatched" and "via" not in b for b, _ in changed)
    assert {r["tokens"][0]: r.get("via") for r in rows if r["tokens"]}["conference"] == "concept"


# ---- the committed concept map -----------------------------------------------------------------------------------------------------

def test_committed_table_is_the_curation_applied_to_the_candidates():
    gen = ROOT / "signtranslator" / "generation"
    craw = (gen / "concept_map_candidates_v1.json").read_bytes()
    cands, cur = json.loads(craw), json.loads((gen / "concept_map_curation_v1.json").read_bytes())
    table = json.loads((gen / "concept_map_v1.json").read_bytes())
    assert cur["candidates_sha256"] == BCM.sha256(craw) == table["candidates_sha256"]
    assert BCM.table(cands, cur) == table["entries"]
    assert table["curation_sha256"] == BCM.sha256((gen / "concept_map_curation_v1.json").read_bytes())
    assert len(L.concept_table(str(gen / "concept_map_v1.json"))) == table["words"] == len(table["entries"])


def test_committed_table_holds_no_grammatical_word_and_every_pair_is_attested():
    table = json.loads((ROOT / "signtranslator" / "generation" / "concept_map_v1.json").read_bytes())["entries"]
    for w, e in table.items():
        assert w.isalpha() and w.isascii() and " " not in w and len(w) > 1
        assert w not in STOP_WORDS and w not in CW.FUNCTION_WORDS and w not in CW.NEGATION_WORDS and w not in CW.MODAL_WORDS
        assert CW.number_key(w) is None
        assert e["entry"] and e["entry"] not in STOP_WORDS and len(e["entry"]) > 1
        assert e["evidence"]["translation"] and e["evidence"]["name"]     # a source lists the word, a source names the entry's sign
        assert e["vocabulary"] in ("official", "admitted")


def test_curation_refuses_missing_unknown_and_foreign_entries():
    cands = dict(candidates={"film": dict(options=[dict(entry="movie", sign="movie", vocabulary="official", evidence={})], own_sign=[])})
    with pytest.raises(SystemExit):
        BCM.table(cands, dict(decisions={}))
    with pytest.raises(SystemExit):
        BCM.table(cands, dict(decisions={"film": dict(decision="accept", entry="movie"), "x": dict(decision="reject")}))
    with pytest.raises(SystemExit):
        BCM.table(cands, dict(decisions={"film": dict(decision="accept", entry="video")}))
    with pytest.raises(SystemExit):
        BCM.table(cands, dict(decisions={"film": dict(decision="maybe", entry="movie")}))
    assert BCM.table(cands, dict(decisions={"film": dict(decision="reject", entry=None)})) == {}
    assert BCM.table(cands, dict(decisions={"film": dict(decision="accept", entry="movie")}))["film"]["entry"] == "movie"


# ---- the builder's parsing ---------------------------------------------------------------------------------------------------------

def test_gloss_forms():
    assert BCM.gloss_form("CITYtap") == "city"
    assert BCM.gloss_form("ABOUTb") == "about"
    assert BCM.gloss_form("A-FEW") == "a few"
    assert BCM.gloss_form("doctor_2") == "doctor"
    assert BCM.gloss_form("leave_alone") == "leave alone"
    assert BCM.gloss_form("(1h)HOUSE") == "house"
    assert BCM.gloss_form("ABOUT1") == "about"


ECV = b"""<?xml version="1.0" ?><CV_RESOURCE><CONTROLLED_VOCABULARY CV_ID="x">
<CV_ENTRY_ML CVE_ID="1"><CVE_VALUE DESCRIPTION="building, city, community, town" LANG_REF="eng">CITYtap</CVE_VALUE></CV_ENTRY_ML>
<CV_ENTRY_ML CVE_ID="2"><CVE_VALUE DESCRIPTION="meeting, conference, the" LANG_REF="eng">MEETING</CVE_VALUE></CV_ENTRY_ML>
<CV_ENTRY_ML CVE_ID="3"><CVE_VALUE DESCRIPTION="ask, askix, query" LANG_REF="eng">ASKix</CVE_VALUE></CV_ENTRY_ML>
<CV_ENTRY_ML CVE_ID="4"><CVE_VALUE DESCRIPTION="convention" LANG_REF="eng">CONFERENCE</CVE_VALUE></CV_ENTRY_ML>
</CONTROLLED_VOCABULARY></CV_RESOURCE>"""
LEX = ("EntryID,LemmaID,SignBankLemmaID,SignBankEnglishTranslations,DominantTranslation,NondominantTranslations\n"
       "community,community,CITY,\"city, community, neighborhood, town\",,\n"
       "ask,ask,ASK,\"ask, inquire\",,\n").encode("latin-1")


def test_candidates_from_lexical_sources_only():
    signs = BCM.signs_of(LEX, ECV)
    vocab = {"city": "official", "meeting": "official", "ask": "official", "town": "official"}
    c = BCM.candidates(signs, vocab, BCM.variant_codes(ECV))
    assert [o["entry"] for o in c["community"]["options"]] == ["city"]
    assert [o["entry"] for o in c["neighborhood"]["options"]] == ["city"]
    assert [o["entry"] for o in c["conference"]["options"]] == ["meeting"]
    assert c["conference"]["own_sign"] == ["conference"]              # the ECV holds a sign named CONFERENCE the vocabulary lacks
    assert "askix" not in c and "query" in c and "inquire" in c       # a variant code is no word
    assert "the" not in c and "building" in c and "city" not in c     # function words and entries are never candidates
    assert all(not v["ambiguous"] for v in c.values())


# ---- the inventory's categories -----------------------------------------------------------------------------------------------------

def test_inventory_category_order():
    res = dict(r10={"say": 1.0}, r14={"say": 1.0, "event": 1.0, "dementia": 1.0}, admitted={},
               gate=dict(candidates={"event": dict(admitted=False, failed=["G1_v3d_reliability"])}))
    glosses = {"wlasl": frozenset({"status"})}
    unit = lambda t, cls="noun": dict(token=t, lemma=t, alts=[], cls=cls)                 # noqa: E731
    assert VMI.categorise(unit("said", "verb"), dict(entry="say", via="irregular", fix=True), res, glosses)["category"] == "L_irregular"
    assert VMI.categorise(unit("video"), dict(entry="movie", via="concept", fix=False), res, glosses)["category"] == "iv_concept"
    assert VMI.categorise(unit("nad", "name"), None, res, glosses)["category"] == "v_name"
    c = VMI.categorise(unit("events"), None, res, glosses)
    assert c["category"] == "i_gate_rejected" and c["failed"] == ["G1_v3d_reliability"]
    assert VMI.categorise(unit("dementia"), None, res, glosses)["category"] == "ii_generator_ungated"
    assert VMI.categorise(unit("status"), None, res, glosses)["category"] == "iii_lexical_only"
    assert VMI.categorise(unit("territory"), None, res, glosses)["category"] == "vi_unavailable"


# ---- review 2026-12-27: guards, v2, mutation killers -------------------------------------------------------------------------------

def test_fixed_expressions_are_never_mapped():
    table = dict(TABLE, sure="really", real="really", hand="hands", recall="remember", plead="beg")
    vocab = dict(VOCAB, really=1.0, hands=1.0, remember=1.0, beg=1.0, make=1.0)
    for text, word in (("You make sure it works.", "sure"), ("Let me know soon.", None), ("He pleaded guilty today.", "pleaded"),
                       ("The recall election is near.", "recall"), ("On the other hand she said no.", "hand"),
                       ("They sell real estate.", "real")):
        rows = mapped(text, vocab=vocab, table=table)
        if word:
            assert next(r for r in rows if r["tokens"] == [word]).get("via") is None, text
    rows = mapped("I am sure it is real.", vocab=vocab, table=table)
    assert {r["tokens"][0]: r.get("via") for r in rows}["sure"] == "concept"          # outside the phrases: mapped


def test_sentence_initial_proper_nouns_and_gazetteer_names_are_never_mapped():
    table = dict(TABLE, rob="steal", sue="against", joy="happy")
    vocab = dict(VOCAB, steal=1.0, against=1.0, happy=1.0)
    for text, word in (("Rob said it.", "rob"), ("Sue went home.", "sue"), ("We go. Joy said it.", "joy")):
        rows = mapped(text, vocab=vocab, table=table)
        assert next(r for r in rows if r["tokens"] == [word])["kind"] == "unmatched", text
    rows = mapped("Thieves rob the conference.", vocab=vocab, table=table)
    assert {r["tokens"][0]: r.get("via") for r in rows}["rob"] == "concept"            # a lower-case verb mid-sentence: mapped
    import signtranslator.planning.meaning_trace as mt
    t = "We met in Texas and Chicago today."
    assert {3, 5} <= L.protected_names(t, mt.tokens_of(t))


def test_modal_and_negation_targets_are_never_signed():
    assert all(L.forbidden_target(e) for e in ("cannot", "should", "maybe", "future", "none", "know nothing", "must", "not"))
    assert not any(L.forbidden_target(e) for e in ("meeting", "city", "know", "nod"))
    rows = mapped("She was unable to come.", vocab=dict(VOCAB, cannot=1.0, come=1.0), table=dict(TABLE, unable="cannot"))
    assert all(r.get("via") is None for r in rows)


def test_l_never_rewrites_a_fallback_signed_row_or_a_row_with_a_via():
    text = "The conference ended."
    fallback = [dict(tokens=["the"], entry=None, kind="stop"), dict(tokens=["conference"], entry="conferences", kind="fallback"),
                dict(tokens=["ended"], entry=None, kind="unmatched")]
    assert L.map_misses(fallback, text, VOCAB, table=TABLE)[1] == fallback[1]
    with_via = [fallback[0], dict(tokens=["conference"], entry=None, kind="unmatched", via="number", parts=["x"]), fallback[2]]
    assert L.map_misses(with_via, text, VOCAB, table=TABLE)[1] == with_via[1]
    plain = [fallback[0], dict(tokens=["conference"], entry=None, kind="unmatched"), fallback[2]]
    assert L.map_misses(plain, text, VOCAB, table=TABLE)[1]["via"] == "concept"          # the same token unmatched: mapped


def test_property_l_only_replaces_unmatched_single_token_rows_without_via():
    rng = random.Random(11)
    words = "she said the conference children deaf video began went can't need information community we make 7 going to will".split()
    vocab = dict(VOCAB, cannot=1.0, seven=1.0, future=1.0)
    opts = dict(contractions=True, digits=True, fix_targets=frozenset(vocab), extra_vocab=None)
    for _ in range(300):
        text = " ".join(rng.choice(words) for _ in range(rng.randint(1, 14)))
        base = MP.pack_selection(text, vocab, opts, modality=True)
        rows = L.map_misses(base, text, vocab, table=TABLE)
        assert len(rows) == len(base)
        for b, r in zip(base, rows):
            if b != r:
                assert b["kind"] == "unmatched" and len(b["tokens"]) == 1 and "via" not in b and r["tokens"] == b["tokens"]
                assert r["via"] in L.VIAS and r["kind"] == "fallback"


def test_concept_map_v2_is_its_curation_applied_and_holds_no_forbidden_target():
    gen = ROOT / "signtranslator" / "generation"
    craw = (gen / "concept_map_candidates_v1.json").read_bytes()
    cands, cur = json.loads(craw), json.loads((gen / "concept_map_curation_v2.json").read_bytes())
    v2 = json.loads((gen / "concept_map_v2.json").read_bytes())
    assert cur["version"] == v2["version"] == 2 and L.CONCEPT_FILE.name == "concept_map_v2.json"
    assert BCM.table(cands, cur) == v2["entries"] and v2["curation_sha256"] == BCM.sha256((gen / "concept_map_curation_v2.json").read_bytes())
    assert not any(L.forbidden_target(e["entry"]) for e in v2["entries"].values())
    v1 = json.loads((gen / "concept_map_v1.json").read_bytes())["entries"]
    assert set(v2["entries"]) < set(v1) and {c["word"] for c in cur["changes"]} == set(v1) - set(v2["entries"])
    for w in ("plead", "recall", "network", "criticize", "stimulus", "intelligence", "explosion", "earphones", "video", "injure", "injury",
              "task", "winner", "hop", "burn", "seat", "submit", "brief", "unable", "necessary", "probably"):
        assert w not in v2["entries"], w
    bad = dict(cur, decisions=dict(cur["decisions"], unable=dict(decision="accept", entry="cannot")))
    with pytest.raises(SystemExit, match="modal or negation"):
        BCM.table(cands, bad)


# ---- re-review 2026-12-27 (v2.1) ---------------------------------------------------------------------------------------------------

def test_a_capitalised_non_gazetteer_word_mid_sentence_is_left_unmapped():
    vocab = dict(VOCAB, sick=1.0, center=1.0, control=1.0)
    table = dict(TABLE, disease="sick")
    rows = mapped("The Centers for Disease Control said it.", vocab=vocab, table=table)
    assert next(r for r in rows if r["tokens"] == ["disease"])["kind"] == "unmatched"
    assert "disease" not in L.name_lexicon()                               # protected by name_like alone
    rows = mapped("The disease spread.", vocab=vocab, table=table)
    assert next(r for r in rows if r["tokens"] == ["disease"]).get("via") == "concept"


def test_gate_admitted_entries_are_reached_through_the_committed_map():
    vocab = {k: v for k, v in VOCAB.items()}
    admitted = {"communication": 1.4, "certificate": 1.3}
    for text, word, entry in (("We had a conversation today.", "conversation", "communication"), ("She is certified now.", "certified", "certificate")):
        rows = L.map_misses(selection_details(text, vocab), text, vocab, extra_vocab=admitted, targets=frozenset())
        r = next(x for x in rows if x["tokens"] == [word])
        assert (r["entry"], r["via"], r["kind"]) == (entry, "concept", "fallback"), text
        rows = L.map_misses(selection_details(text, vocab), text, vocab, extra_vocab=None, targets=frozenset())
        assert next(x for x in rows if x["tokens"] == [word])["kind"] == "unmatched"          # not admitted, no target: unmapped


def test_done_after_a_form_of_be_is_the_passive_and_stays_unmapped():
    vocab = dict(VOCAB, finish=1.0)
    table = dict(TABLE, done="finish")
    for text in ("The work was done.", "It is done.", "It's done now.", "They were done quickly.", "It has been done."):
        rows = mapped(text, vocab=vocab, table=table)
        assert next(r for r in rows if r["tokens"] == ["done"])["kind"] == "unmatched", text
    rows = mapped("Once we are almost done we go.", vocab=vocab, table=table)       # not directly after "be": mapped
    assert next(r for r in rows if r["tokens"] == ["done"]).get("via") == "concept"
    rows = mapped("Done, we go home.", vocab=vocab, table=table)
    assert next(r for r in rows if r["tokens"] == ["done"]).get("via") == "concept"


def test_concept_map_v2_1_drops_real_and_keeps_investigation():
    t = L.concept_table()
    data = json.loads(L.CONCEPT_FILE.read_text())
    assert data["tag"] == "v2.1" and "real" not in t and t["investigation"] == "research" and t["done"] == "finish"
