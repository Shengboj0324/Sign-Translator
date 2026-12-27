"""Vocabulary-miss inventory and lever L's text-only coverage. REPORT ONLY: decides, trains, reranks and selects nothing.

**What it reads.** Text and sign plans only. No reader, recogniser, back-translator or any instrument output is opened: the meaning pack
read's stored *inputs* (its four pinned sentence sets and ``entries.json``, the stored words of every form; never a draw, a shard or the
verdict), the round-10 and round-14b manifests (the vocabularies, How2Sign train text of signers c02/c04), vocabulary gates v1 and v2, and
the lexical sources' gloss lists. Only the natural (800) and changed (831) strata are used; no How2Sign val, test or c00, C20, reserve,
rater draw or D20 text is opened.

**1. The miss inventory** (RC0 candidate v4 = the read's R+P selection, rebuilt here from the pinned gates and checked word for word
against the stored ``entries.json``). Every reference content token (``content_words``: nouns, verbs, adjectives, adverbs, numbers, names,
other) the plan leaves unsigned is put in the first category that holds it:
- ``L_irregular``: lever L's irregular table reaches an allowed entry ("said": SAY);
- ``iv_concept``: L's concept map reaches an allowed entry ("conference": MEETING);
- ``v_name``: a name (``content_words``' class): fingerspelling (S), not this lever;
- ``i_gate_rejected``: the token (or one of its lemma forms) is a generator entry (r14b, 6,150) that vocabulary gate v1 measured and refused
  (its failed checks are counted);
- ``ii_generator_ungated``: a generator entry the vocabulary omits that no gate measured (no recogniser label, so gate v1 could not);
- ``iii_lexical_only``: a gloss of a lexical source we hold (ASL-LEX 2.0, ASL Signbank ECV, Sem-Lex labels, WLASL, ASL Citizen labels, the
  ASLLRP Sign Bank) but no generator entry: needs a generator retrain (noted only);
- ``vi_unavailable``: none of these.
Lemma forms: the token, the content lexicon's lemmas, L's irregular lemma and the official inflection candidates. L's categories are
counted under ``any`` (L may sign any official entry, as the inflection fallback does) and flagged when the entry is outside the current
fix targets (gate v1 ∪ v2, the free fixes' discipline).

**2. Coverage** of L on the natural and changed strata and on How2Sign c02/c04 train captions (distinct texts; disjoint from the
OpenASL sets and from everything L was built from): the share of reference content tokens the plan signs, R+P against R+P+L under both
target disciplines (``any``; ``fix``: the current fix targets only), sentences changed, signs added per changed sentence.

    python scripts/vocab_miss_inventory.py inventory --cache-dir C --data-dir D --output-file reports/vocab_miss_inventory.json \
        --report-file reports/vocab_miss_inventory.md
    python scripts/vocab_miss_inventory.py signer-check --data-dir D --output-file reports/concept_map_signer_check.md

``C``: a folder holding the meaning pack read's ``set-natural.json``, ``set-changed.json``, ``set-names.json``, ``set-clock.json`` and
``entries.json`` (``evaluator_diagnostics.py fetch`` writes them, among the draws this script never opens). ``D``: the pinned files
(``FILES``), checked by SHA-256.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import build_concept_map as BCM  # noqa: E402
from signtranslator.eval import content_words as CW  # noqa: E402
from signtranslator.generation import lexical_miss as L  # noqa: E402

PROBE = "vocab-miss-inventory"
NOT_DECIDED = "report only: text and sign plans only; no instrument output opened; decides, trains, reranks and selects nothing"
O = "acquisition/2026-10-17-v1/youtube-asl-v1"
A = "acquisition/2026-10-17-v1"
GATE_V2 = (f"{O}/round20/vocab-gate-v2/gate.json", "d607ff8d572000b40988e6ac3bd65d4ebd25b771a66e6ec9201f7718d4d3f35b")
R14B = (f"{O}/round14b-mixed-v1/manifest.json", "710a3941dce4abf099a336705203a719f441c8cac5847b0e59ed7679d515eb7d")
SOURCES = {
    "semlex_metadata.csv": (f"{A}/sem-lex-mirror-v1/data/semlex_metadata.csv", None),
    "wlasl.json": (f"{A}/wlasl-v0.3/WLASL_v0.3.json", None),
    "v2run.json": ("training-runs/sign-recognizer-v2/run.json", "0dfd334b50f5f2cadc0e2857387e29e5f6b2916d9d279886c19e16692ab9a952"),
    "sb-lexicon.json": (f"{A}/derived/signbank-v1/lexicon.json", None),
}
FILES = dict(BCM.FILES, **{"gate2.json": GATE_V2, "r14b.json": R14B}, **SOURCES)
SET_FILES = dict(natural="set-natural.json", changed="set-changed.json", names="set-names.json", clock="set-clock.json")
STRATA = ("natural", "changed")
BASE, ARM = "R+P", "R+P+L"
H2S = "how2sign-two-view-text-v1"   # vocab_gate.H2S
CATEGORIES = ("L_irregular", "iv_concept", "v_name", "i_gate_rejected", "ii_generator_ungated", "iii_lexical_only", "vi_unavailable")
TOP = 25


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_files(data_dir: Path) -> tuple[dict, dict]:
    raw, shas = {}, {}
    for name, (key, pin) in FILES.items():
        b = (data_dir / name).read_bytes()
        if pin is not None and sha256(b) != pin:
            raise SystemExit(f"{name}: SHA-256 {sha256(b)}, not the pinned {pin} ({key})")
        raw[name], shas[name] = b, dict(key=key, sha256=sha256(b), pinned=pin is not None)
    return raw, shas


# ---- vocabularies and the selection -------------------------------------------------------------------------------------------

def resources(raw: dict) -> dict:
    """The meaning pack read's resources rebuilt from the pinned files (``meaning_pack_read.resources`` without a store): r10, gate v1's
    admitted entries, the free fixes' options (v1 targets: R; the union v1 ∪ v2: R+P)."""
    import modality_read as M
    import vocab_gate_v2 as G2
    from signtranslator.generation.compositional import ROUND15_CORPORA, isolated_corpora, training_vocabulary
    if sha256(raw["gate2.json"]) != M.GATE_V2[1]:
        raise SystemExit("gate v2 is not the read's")
    v1, v2 = json.loads(raw["gate1.json"]), json.loads(raw["gate2.json"])
    union = G2.union_gates(v1, v2)
    r10 = training_vocabulary(json.loads(raw["r10.json"]), ROUND15_CORPORA)
    m14 = json.loads(raw["r14b.json"])
    r14 = training_vocabulary(m14, isolated_corpora(m14))
    if len(r10) != 2378 or len(r14) != 6150:
        raise SystemExit(f"vocabulary sizes {len(r10)}, {len(r14)}")
    options = M.arm_options(v1, union)
    return dict(r10=r10, r14=r14, admitted=dict(v1["admitted"]), gate=v1, union=union, options=options,
                pack_options={"v1": dict(options["A"]), "union": dict(options["A"], fix_targets=frozenset(union["fix_targets"]))})


def h2s_texts(raw: dict) -> list[str]:
    """How2Sign train captions of signers c02 and c04 (``timed_vocab_read.train_texts``), distinct, in first-seen order."""
    seen, out = set(), []
    for r in json.loads(raw["r10.json"])["records"]:
        if r.get("corpus") == H2S and r.get("partition") == "train" and r.get("signer_component") in ("c02", "c04") and r.get("text"):
            if r["text"] not in seen:
                seen.add(r["text"])
                out.append(r["text"])
    return out


def selection(text: str, res: dict, form: str, *, targets: str = "any") -> list[dict]:
    """Rows of ``form``: R+P is the meaning pack read's own decision arm (``meaning_pack.pack_selection`` on the union targets with the
    modality mapping); R+P+L adds ``lexical_miss.map_misses`` with ``targets`` "any" (every official entry) or "fix" (the union's)."""
    from signtranslator.generation import meaning_pack as MP
    rows = MP.pack_selection(text, res["r10"], res["pack_options"]["union"], modality=True)
    if form == BASE:
        return rows
    t = None if targets == "any" else frozenset(res["union"]["fix_targets"])
    return L.map_misses(rows, text, res["r10"], extra_vocab=res["admitted"], targets=t)


def words_of(rows) -> list[str]:
    from signtranslator.generation.vocabulary_expansion import words_and_groups
    return words_and_groups(rows)[0]


# ---- lexical sources --------------------------------------------------------------------------------------------------------------

def lexical_glosses(raw: dict) -> dict:
    """{source: set of normalised gloss forms}."""
    out = collections.defaultdict(set)
    for r in csv.DictReader(io.StringIO(raw["asllex.csv"].decode("latin-1"))):
        for f in ("EntryID", "LemmaID"):
            out["asl-lex-2.0"].add(BCM.gloss_form(r[f]))
    for e in ET.fromstring(raw["asl.ecv"]).iter():
        if e.tag.endswith("CVE_VALUE") and e.text:
            out["asl-signbank-ecv"].add(BCM.gloss_form(e.text))
    for r in csv.DictReader(io.StringIO(raw["semlex_metadata.csv"].decode())):
        out["sem-lex"].add(BCM.gloss_form(r["label"]))
    for g in json.loads(raw["wlasl.json"]):
        out["wlasl"].add(BCM.gloss_form(g["gloss"]))
    for g in json.loads(raw["v2run.json"])["labels"]:
        out["asl-citizen"].add(BCM.gloss_form(g))
    for g in json.loads(raw["sb-lexicon.json"])["lexicon"]:
        out["asllrp-sign-bank"].add(BCM.gloss_form(g))
    return {k: frozenset(x for x in v if x) for k, v in sorted(out.items())}


# ---- units ------------------------------------------------------------------------------------------------------------------------

def units(text: str, rows: list[dict], lexicon: dict) -> list[dict]:
    """Content tokens of ``text`` with their plan status (``evaluator_diagnostics.sentence_units``' rule: a token is signed when a kept row
    covers it)."""
    import evaluator_diagnostics as ED
    return [u for u in ED.sentence_units(text, rows, lexicon) if u["cls"] in CW.CONTENT_CLASSES]


def lemma_forms(u: dict) -> list[str]:
    from signtranslator.generation.compositional import inflection_candidates
    t = u["token"]
    forms = [t, u.get("lemma"), *u.get("alts", ()), L.IRREGULAR.get(t), *inflection_candidates(t)]
    return [f for k, f in enumerate(forms) if f and f not in forms[:k]]


def categorise(u: dict, mapped: dict | None, res: dict, glosses: dict) -> dict:
    """The first category holding a content token R+P leaves unsigned (module docstring). ``mapped``: the token's row under R+P+L (any) when
    L signs it (``{"entry", "via", "fix"}``: ``fix`` when R+P+L under the fix targets signs it too), else None."""
    if mapped is not None:
        return dict(category="L_irregular" if mapped["via"] == "irregular" else "iv_concept", entry=mapped["entry"], fix_target=mapped["fix"])
    if u["cls"] == "name":
        return dict(category="v_name")
    forms = lemma_forms(u)
    cands = res["gate"]["candidates"]
    for f in forms:
        if f in cands and not cands[f]["admitted"]:
            return dict(category="i_gate_rejected", form=f, failed=list(cands[f]["failed"]))
    for f in forms:
        if f in res["r14"] and f not in res["r10"] and f not in res["admitted"]:
            return dict(category="ii_generator_ungated", form=f)
    for f in forms:
        src = sorted(s for s, g in glosses.items() if f in g)
        if src:
            return dict(category="iii_lexical_only", form=f, sources=src)
    return dict(category="vi_unavailable")


TITLE_CASE_SHARE = .6        # a caption whose non-initial words of two letters or more are capitalised at least this often reads as a title
TITLE_CASE_MIN_WORDS = 3


def title_case(text: str) -> bool:
    """A caption written in title case ("Deaf Youth Conference Opens In Texas"): at least ``TITLE_CASE_MIN_WORDS`` non-initial alphabetic words
    of two letters or more, at least ``TITLE_CASE_SHARE`` of them capitalised (not all in capitals: ``content_words`` already disables names
    there). ``content_words``' name rule calls every capitalised word of such a caption a name, so its v_name count is an over-count; this
    flags it (report only; the rule itself is unchanged)."""
    import re
    words = [m.group(0) for m in re.finditer(r"[A-Za-z]+", text or "")][1:]
    words = [w for w in words if len(w) > 1 and w.lower() not in CW.FUNCTION_WORDS]
    if len(words) < TITLE_CASE_MIN_WORDS or sum(w.isupper() for w in words) * 2 > len(words):
        return False
    return sum(w[0].isupper() for w in words) >= TITLE_CASE_SHARE * len(words)


def positions(rows) -> list[dict]:
    import evaluator_diagnostics as ED
    return ED.signed_positions(rows)


def analyse(texts: list[str], res: dict, lexicon: dict, glosses: dict) -> tuple[dict, dict]:
    """(coverage, inventory) of ``texts`` (module docstring, sections 1 and 2)."""
    tokens, sents, classes = collections.Counter(), collections.Counter(), collections.Counter()
    top = collections.defaultdict(collections.Counter)
    failed, srcs, outside_fix = collections.Counter(), collections.Counter(), collections.Counter()
    maps = collections.defaultdict(collections.Counter)
    titled, titled_top = 0, collections.Counter()
    arms = {"any": collections.Counter(), "fix": collections.Counter()}
    total = base_signed = 0
    for text in texts:
        rb = selection(text, res, BASE)
        ub = units(text, rb, lexicon)
        wb = words_of(rb)
        total += len(ub)
        base_signed += sum(u["signed"] for u in ub)
        pos = {}
        for t, c in arms.items():
            ra = selection(text, res, ARM, targets=t)
            ua = units(text, ra, lexicon)
            if [a["token"] for a in ua] != [b["token"] for b in ub] or any(a["signed"] < b["signed"] for a, b in zip(ua, ub)):
                raise SystemExit(f"L unsigned a token R+P signs: {text!r}")
            c["signed"] += sum(u["signed"] for u in ua)
            wa = words_of(ra)
            if wa != wb:
                c["changed"] += 1
                c["added"] += len(wa) - len(wb)
            for v, n in L.lexical_statistics(ra).items():
                c[v] += n
            pos[t] = positions(ra)
        seen = set()
        for u in ub:
            if u["signed"]:
                continue
            p = pos["any"][u["i"]]
            mapped = (dict(entry=p["entry"], via=p["via"], fix=pos["fix"][u["i"]]["signed"])
                      if p["signed"] and p.get("via") in L.VIAS else None)
            cat_ = categorise(u, mapped, res, glosses)
            cat = cat_["category"]
            if cat == "v_name" and title_case(text):
                titled += 1
                titled_top[u["lemma"]] += 1
            tokens[cat] += 1
            classes[(cat, u["cls"])] += 1
            top[cat][u["lemma"]] += 1
            if (cat, u["lemma"]) not in seen:
                seen.add((cat, u["lemma"]))
                sents[(cat, u["lemma"])] += 1
            if cat == "i_gate_rejected":
                failed[" + ".join(cat_["failed"])] += 1
            if cat == "iii_lexical_only":
                for s_ in cat_["sources"]:
                    srcs[s_] += 1
            if cat in ("L_irregular", "iv_concept"):
                maps[cat][f"{u['token']}>{cat_['entry']}"] += 1
                if not cat_["fix_target"]:
                    outside_fix[cat] += 1
    dropped = total - base_signed
    cov = dict(sentences=len(texts), content_tokens=total)
    cov[BASE] = dict(signed=base_signed, share=round(base_signed / total, 4) if total else None)
    for t, c in arms.items():
        cov[f"{ARM} ({t})"] = dict(signed=c["signed"], share=round(c["signed"] / total, 4) if total else None,
                                   gain_points=round(100 * (c["signed"] - base_signed) / total, 2) if total else None,
                                   dropped_closed_share=round((c["signed"] - base_signed) / dropped, 4) if dropped else None,
                                   sentences_changed=c["changed"], changed_share=round(c["changed"] / len(texts), 4) if texts else None,
                                   signs_added_per_changed=round(c["added"] / c["changed"], 3) if c["changed"] else None,
                                   irregular_rows=c["irregular"], concept_rows=c["concept"])
    inv = dict(content_tokens=total, dropped=dropped, categories={})
    for cat in CATEGORIES:
        n = tokens[cat]
        inv["categories"][cat] = dict(
            tokens=n, share_of_dropped=round(n / dropped, 4) if dropped else None, lemmas=len({l for (c, l) in sents if c == cat}),
            classes={cl: classes[(cat, cl)] for cl in CW.CONTENT_CLASSES if classes[(cat, cl)]},
            top=[[l, c, sents[(cat, l)]] for l, c in top[cat].most_common(TOP)])
    inv["categories"]["i_gate_rejected"]["failed_checks"] = dict(failed.most_common())
    inv["categories"]["iii_lexical_only"]["sources"] = dict(srcs.most_common())
    inv["categories"]["v_name"]["in_title_case_captions"] = titled
    inv["categories"]["v_name"]["title_case_top"] = [[l, c] for l, c in titled_top.most_common(TOP)]
    for cat in ("L_irregular", "iv_concept"):
        inv["categories"][cat]["outside_fix_targets"] = outside_fix[cat]
        inv["categories"][cat]["mappings"] = [[m, c] for m, c in maps[cat].most_common(TOP)]
    if sum(tokens.values()) != dropped:
        raise SystemExit("the categories do not partition the dropped tokens")
    return cov, inv


# ---- the run ------------------------------------------------------------------------------------------------------------------------

def load_sets(cache: Path) -> tuple[dict, dict]:
    import meaning_pack_read as MPR
    pins = dict(natural=MPR.SET_SHA, changed=MPR.CHANGED_SHA, names=MPR.NAMES_SHA, clock=MPR.CLOCK_SHA)
    by_id = {}
    for s, name in SET_FILES.items():
        b = (cache / name).read_bytes()
        if sha256(b) != pins[s]:
            raise SystemExit(f"the {s} set is {sha256(b)}, not the pinned {pins[s]}")
        for r in json.loads(b)["records"]:
            by_id[r["id"]] = dict(r, stratum=s)
    entries = json.loads((cache / "entries.json").read_bytes())
    return by_id, entries


def check_selection(by_id: dict, entries: dict, res: dict) -> int:
    """R and R+P rebuilt here equal the stored entry list's words on every sentence of the two strata (refused otherwise)."""
    import meaning_pack_read as MPR
    from signtranslator.generation import meaning_pack as MP
    n = 0
    for s in entries["sentences"]:
        if s["stratum"] not in STRATA:
            continue
        text = by_id[s["id"]]["text"]
        r = MPR.M.selection(text, res["r10"], res["options"]["A"])[1]
        rp = words_of(MP.pack_selection(text, res["r10"], res["pack_options"]["union"], modality=True))
        if rp != list(s["forms"]["R+P"]["words"]) or list(r) != list(s["forms"]["R"]["words"]):
            raise SystemExit(f"{s['id']}: the rebuilt selection is not the stored one")
        n += 1
    return n


def report(payload: dict) -> str:
    lines = ["# Vocabulary misses: inventory and lever L's text-only coverage\n",
             f"**{NOT_DECIDED}.** Generated by `scripts/vocab_miss_inventory.py inventory`; concept map `{payload['concept_map_sha256'][:12]}`, "
             f"{payload['concept_words']} words; irregular table {payload['irregular_forms']} forms; code digest `{payload['code_digest'][:12]}`.\n",
             "R+P is RC0 candidate v4's selection (the meaning pack read's decision arm), rebuilt from the pinned gates and checked word for word "
             f"against the stored entry list ({payload['checked_sentences']} sentences). R+P+L adds lever L "
             "(`signtranslator/generation/lexical_miss.py`). `any`: L may sign any official entry (as the inflection fallback does); `fix`: only "
             "the current fix targets (gate v1 ∪ v2, 405) and admitted entries.\n"]
    lines.append("## 1. Coverage: share of reference content tokens the plan signs\n")
    lines.append("| Text | sentences | content tokens | R+P | R+P+L (any) | gain | dropped closed | R+P+L (fix) | gain "
                 "| sentences changed (any) | signs added per changed |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, c in payload["coverage"].items():
        a, f = c[f"{ARM} (any)"], c[f"{ARM} (fix)"]
        lines.append(f"| {name} | {c['sentences']} | {c['content_tokens']} | {100 * c[BASE]['share']:.2f}% | {100 * a['share']:.2f}% | "
                     f"+{a['gain_points']:.2f} | {100 * a['dropped_closed_share']:.1f}% | {100 * f['share']:.2f}% | +{f['gain_points']:.2f} | "
                     f"{a['sentences_changed']} ({100 * a['changed_share']:.1f}%) | {a['signs_added_per_changed']} |")
    lines.append("")
    lines.append("L rows (any): " + "; ".join(f"{n} irregular {c[f'{ARM} (any)']['irregular_rows']}, concept {c[f'{ARM} (any)']['concept_rows']}"
                                             for n, c in payload["coverage"].items()) + ".\n")
    for name, inv in payload["inventory"].items():
        lines.append(f"## 2. Miss inventory: {name} ({inv['content_tokens']} content tokens, {inv['dropped']} dropped under R+P)\n")
        lines.append("| Category | tokens | share of dropped | distinct lemmas | classes | top lemmas (tokens) |")
        lines.append("|---|---:|---:|---:|---|---|")
        for cat in CATEGORIES:
            c = inv["categories"][cat]
            cl = ", ".join(f"{k} {v}" for k, v in c["classes"].items())
            top = ", ".join(f"{l} {n}" for l, n, _ in c["top"][:12])
            lines.append(f"| {cat} | {c['tokens']} | {100 * (c['share_of_dropped'] or 0):.1f}% | {c['lemmas']} | {cl} | {top} |")
        lines.append("")
        for cat in ("L_irregular", "iv_concept"):
            c = inv["categories"][cat]
            lines.append(f"- {cat}: {c['outside_fix_targets']} of {c['tokens']} tokens reach an entry outside the current fix targets; "
                         "mappings: " + ", ".join(f"{m} {n}" for m, n in c["mappings"][:15]) + ".")
        g = inv["categories"]["i_gate_rejected"]
        lines.append("- i_gate_rejected, failed gate checks: " + ", ".join(f"{k} {v}" for k, v in g["failed_checks"].items()) + ".")
        v = inv["categories"]["v_name"]
        lines.append(f"- v_name: {v['in_title_case_captions']} of {v['tokens']} tokens sit in title-case captions, where the capital rule calls every "
                     "capitalised word a name (an over-count; known limitation): " + ", ".join(f"{l} {n}" for l, n in v["title_case_top"][:12]) + ".")
        s = inv["categories"]["iii_lexical_only"]
        lines.append("- iii_lexical_only, sources holding the gloss (a token may count under several): "
                     + ", ".join(f"{k} {v}" for k, v in s["sources"].items()) + ".\n")
    lines.append("## Definitions\n")
    lines.append("- **Known limitation, names.** `content_words`' name rule is a capital rule: in a caption written in title case (\"Deaf Youth "
                 "Conference Opens\") every capitalised word counts as a name, so v_name over-counts (American, Conference, National). "
                 "The count inside title-case captions is reported per set above (`title_case`: at least 60% of at least three non-initial "
                 "words capitalised). The rule is the evaluator diagnostics' and is left unchanged; L's own name guard is stricter only in "
                 "skipping those words too (they stay unsigned).")
    lines.append("- Content tokens and classes: `signtranslator/eval/content_words.py` (context free; names by capitals). Signed: a kept row "
                 "covers the token.\n- Category order: L_irregular, iv_concept, v_name, i_gate_rejected, ii_generator_ungated, iii_lexical_only, "
                 "vi_unavailable (module docstring).\n- Nothing here reads an instrument: the figures are text and plan counts only.")
    return "\n".join(lines) + "\n"


def run_inventory(args) -> int:
    from signtranslator.eval import provenance
    raw, shas = read_files(Path(args.data_dir))
    res = resources(raw)
    by_id, entries = load_sets(Path(args.cache_dir))
    checked = check_selection(by_id, entries, res)
    lexicon = CW.load_lexicon()
    glosses = lexical_glosses(raw)
    sets = {s: [by_id[x["id"]]["text"] for x in entries["sentences"] if x["stratum"] == s] for s in STRATA}
    h2s = h2s_texts(raw)
    if args.limit:
        sets = {s: t[:args.limit] for s, t in sets.items()}
        h2s = h2s[:args.limit]
    texts = dict(sets, **{"how2sign c02/c04 train": h2s})
    cm = L.CONCEPT_FILE.read_bytes()
    payload = dict(kind=PROBE, note=NOT_DECIDED, inputs=shas, checked_sentences=checked, concept_map_sha256=sha256(cm),
                   concept_words=len(L.concept_table()), irregular_forms=len(L.IRREGULAR),
                   code_digest=provenance.code_digest(extra_files=(str(L.CONCEPT_FILE.relative_to(ROOT)),)),
                   lexical_glosses={k: len(v) for k, v in glosses.items()},
                   coverage={}, inventory={})
    for n, t in texts.items():
        payload["coverage"][n], payload["inventory"][n] = analyse(t, res, lexicon, glosses)
    Path(args.output_file).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    if args.report_file:
        Path(args.report_file).write_text(report(payload))
    print(json.dumps(dict(checked=checked, **{n: c[f"{ARM} (any)"]["gain_points"] for n, c in payload["coverage"].items()})), flush=True)
    return 0


# ---- the signer check of the concept map (reports/concept_map_signer_check.md) ---------------------------------------------------------

SIGNER_CHECK_TOP = 50
#: mappings flagged for a signer's attention: (table word, entry) -> why
BORDERLINE = {
    ("let", "allow"): "named in the lever's report: \"let\" is often grammatical (let me show you); ALLOW asserts permission",
    ("sure", "really"): "named: \"make sure\" is a fixed phrase (ASL often signs CHECK or MAKE-SURE); REALLY/TRUE covers \"sure\" as certain",
    ("hand", "hands"): "named: the vocabulary's HANDS clip may be a two-handed form; \"hand\" (one hand, or \"hand it over\") differs",
    ("done", "finish"): "named: FINISH also marks completed aspect; right for \"once that's done\", odd for \"well done\"",
    ("investigation", "research"): "flagged by the coordinator's re-review: a police or legal investigation is not research",
    ("true", "really"): "flagged here: TRUE and REALLY are one sign in many dialects, but the clip may be the intensifier reading",
    ("already", "finish"): "flagged here: FINISH as perfective marker; position in the sentence matters",
    ("whole", "all"): "flagged here: ASL WHOLE/ALL are distinct signs in some dialects",
    ("extra", "add"): "flagged here: noun/adjective \"extra\" signed with the verb ADD",
    ("heat", "hot"): "flagged here: verb \"heat\" (heat the pan) signed with the adjective HOT",
    ("lower", "low"): "flagged here: verb \"lower\" signed with the adjective LOW",
    ("age", "old"): "flagged here: ASL AGE is commonly the OLD sign; check the clip's form",
    ("hire", "invite"): "flagged here: HIRE and INVITE share a sign; confirm the clip reads as hiring in context",
    ("life", "live"): "flagged here: LIFE and LIVE share a sign; confirm",
    ("probably", "maybe"): "flagged here: certainty shifts (probably > maybe)",
}


def evidence_text(ev: dict) -> str:
    """The lexical evidence of one table entry, short: ASL-LEX entries and fields listing the word, Signbank glosses listing it."""
    lex = sorted({x.split(":")[1] for x in ev["translation"] if x.startswith("asl-lex-2.0:")})
    ecv = sorted({x.split(":", 1)[1] for x in ev["translation"] if x.startswith("asl-signbank-ecv:")})
    parts = ([f"ASL-LEX 2.0 {', '.join(lex)} (translations)"] if lex else []) + ([f"ASL Signbank {', '.join(ecv)} (keywords)"] if ecv else [])
    return "; ".join(parts)


def signer_check(texts: list[str], res: dict) -> list[dict]:
    """The concept map's mappings by How2Sign train frequency (tokens L maps through the map under ``any``), the top ``SIGNER_CHECK_TOP``,
    each with its surface forms, evidence and flag; plus every flagged mapping wherever it ranks."""
    table = json.loads(L.CONCEPT_FILE.read_bytes())["entries"]
    count, surface = collections.Counter(), collections.defaultdict(collections.Counter)
    for text in texts:
        for r in selection(text, res, ARM, targets="any"):
            if r.get("via") == "concept":
                count[(r["form"], r["entry"])] += 1
                surface[(r["form"], r["entry"])][r["source"]] += 1
    ranked = [k for k, _ in count.most_common()]
    chosen = ranked[:SIGNER_CHECK_TOP] + [k for k in ranked[SIGNER_CHECK_TOP:] if k in BORDERLINE]
    chosen += [k for k in BORDERLINE if k not in chosen and table.get(k[0], {}).get("entry") == k[1]]      # flagged, unused in these texts
    for k in chosen:
        if k not in count:
            ranked.append(k)
    out = []
    for rank, k in enumerate(ranked, 1):
        if k not in chosen:
            continue
        w, e = k
        t = table[w]
        out.append(dict(rank=rank, word=w, entry=e, tokens=count[k], surface=[f"{s} {n}" for s, n in surface[k].most_common(4)],
                        evidence=evidence_text(t["evidence"]), own_sign=t.get("own_sign") or [], note=t.get("note", ""),
                        borderline=BORDERLINE.get(k), fix_target=e in res["union"]["fix_targets"] or e in res["admitted"]))
    return out


def signer_check_report(rows: list[dict], sentences: int, source: str) -> str:
    lines = ["# Concept map v1: signer check of the most frequent mappings\n",
             "**For a Deaf or fluent ASL reviewer.** Lever L (`signtranslator/generation/lexical_miss.py`, a draft: nothing is switched on) signs an "
             "English word the vocabulary lacks with an existing sign that a lexical database lists for that word. Please judge each row: in "
             "everyday English use of the word, would this sign carry the meaning? Mark **yes**, **no** or **unsure**, and add a comment "
             "(for example, a better sign, or the contexts where it fails).\n",
             f"Rows: the {SIGNER_CHECK_TOP} mappings of concept map {json.loads(L.CONCEPT_FILE.read_bytes()).get('tag', 'v2')} used most often "
             f"on {source} ({sentences:,} captions; text only, no reader or recogniser output; the captions stay in the private store, only "
             "counts are shown), then every remaining flagged mapping further down. Generated by `scripts/vocab_miss_inventory.py "
             "signer-check`.\n",
             "Columns: **word** (the English word in the concept map; the forms met in the captions, with counts); **sign** (the vocabulary "
             "clip's gloss); **tokens** (times L uses this mapping on those captions); **evidence** (the database entries that list the word "
             "for this sign); **own sign** (the database also has a separate sign for the word, which the vocabulary lacks); **flag** "
             "(borderline, why).\n",
             "| # | word (forms seen) | sign | tokens | evidence | own sign | flag | yes / no / unsure | comment |",
             "|---:|---|---|---:|---|---|---|---|---|"]
    for r in rows:
        flag = f"**borderline**: {r['borderline']}" if r["borderline"] else ""
        lines.append(f"| {r['rank']} | {r['word']} ({', '.join(r['surface'])}) | {r['entry'].upper()} | {r['tokens']} | {r['evidence']} | "
                     f"{', '.join(x.upper() for x in r['own_sign'])} | {flag} |  |  |")
    lines += ["", "Notes:",
              "- Each sign is the vocabulary's own clip (W14b's generated sign for that gloss). It may be another variant than the database's sign.",
              "- A no or unsure on any row removes that mapping before the declared read (`concept_map_curation_v1.json` gets a new version), and "
              "the change is recorded; no instrument result is used to choose.",
              "- The irregular table (said: SAY, children: CHILD) is grammatical and not listed here."]
    return "\n".join(lines) + "\n"


def run_signer_check(args) -> int:
    raw, _ = read_files(Path(args.data_dir))
    res = resources(raw)
    if args.texts_file:
        texts = json.loads(Path(args.texts_file).read_text())
        source = args.texts_source or args.texts_file
    else:
        texts, source = h2s_texts(raw), "How2Sign train captions of signers c02 and c04"
    rows = signer_check(texts, res)
    Path(args.output_file).write_text(signer_check_report(rows, len(texts), source))
    print(json.dumps(dict(rows=len(rows), flagged=sum(bool(r["borderline"]) for r in rows))), flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inventory")
    i.add_argument("--cache-dir", required=True)
    i.add_argument("--data-dir", required=True)
    i.add_argument("--output-file", required=True)
    i.add_argument("--report-file")
    i.add_argument("--limit", type=int, default=0, help="first N texts per set (a quick check, never the report)")
    sc = sub.add_parser("signer-check")
    sc.add_argument("--data-dir", required=True)
    sc.add_argument("--output-file", required=True)
    sc.add_argument("--texts-file", help="a JSON list of caption texts to rank by (private; e.g. the OpenASL pool outside a read set)")
    sc.add_argument("--texts-source", help="how the report names those texts")
    args = p.parse_args(argv)
    return dict(inventory=run_inventory, **{"signer-check": run_signer_check})[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
