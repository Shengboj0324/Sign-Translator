"""PopSign vocabulary inventory against RC0 v6's word plan. REPORT ONLY: decides, trains, reranks and selects nothing.

**What it reads.** Text and sign plans only, exactly what ``vocab_miss_inventory.py`` reads (the meaning pack read's natural and changed
strata, spent OpenASL development captions; How2Sign train captions of signers c02/c04; the pinned vocabularies, gates and lexical gloss
lists), plus the committed PopSign curation (``signtranslator/generation/popsign_curation_v1.json``). No reader, recogniser,
back-translator or instrument output is opened; no fresh news evaluation set, C20, rater draw, D20 or How2Sign val/test/c00 text is read.

**RC0 v6's plan** is candidate v5's word plan (candidate v6 adds FL0.1, a wrist-freeze on the composed motion, and leaves the words
unchanged): ``vocab_miss_inventory.selection(text, res, "R+P+L", targets="any")``, i.e. candidate v4's R+P rows followed by lever L.

**1. Per gloss** (562 PopSign glosses): its curation class and, for a lexical gloss, the best status of its forms against v6's vocabulary:
``official`` (an r10 entry: the plan already signs it), ``admitted`` (a gate-admitted entry), ``lever_L`` (L's irregular table or concept map
reaches an allowed entry), ``gate_rejected`` (a W14b entry vocabulary gate v1 refused), ``generator_ungated`` (a W14b entry no gate
measured), ``lexical_only`` (a gloss of a lexical source we hold, not a W14b entry), ``absent``. **New to v6** = these last four. A
lexical gloss with no single-token form (``no_form``: a two-word phrase such as "living room") is listed apart. A gloss with only
borderline forms takes its status from them and is marked (``basis``).

**2. Per text set**: the share of reference content tokens the plan signs (``content_words``; signed = a kept row covers it), v6 against
v6 + PS (``popsign_vocab.fill_popsign``, primary forms) and v6 + PS with borderline forms (report-only variant); the same on non-name
content tokens (the data-needs report's denominator); sentences changed; the misses each gloss fixes (tokens, sentences) and the
``vocab_miss_inventory`` category each fixed token had under v6. Report-only side counts: unsigned content tokens a **modal or
negation** PopSign gloss carries (NEED: the modality mapping owns these, PS never fills them), and tokens L signs through another
gloss for which PopSign has a direct sign (``L_overlap``: "kid" signed CHILD while PopSign has no KID, "hand" signed HANDS while PopSign
has HAND).

    python scripts/popsign_vocab_inventory.py --cache-dir C --data-dir D --output-file reports/popsign_vocab_inventory.json \
        --report-file reports/popsign_vocab_inventory.md

``C`` and ``D`` as ``vocab_miss_inventory.py`` (checked by SHA-256 there).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import vocab_miss_inventory as VMI  # noqa: E402
from signtranslator.eval import content_words as CW  # noqa: E402
from signtranslator.generation import lexical_miss as L  # noqa: E402
from signtranslator.generation import popsign_vocab as PV  # noqa: E402

PROBE = "popsign-vocab-inventory"
NOT_DECIDED = "report only: text and sign plans only; no instrument output opened; decides, trains, reranks and selects nothing"
STATUSES = ("official", "admitted", "lever_L", "gate_rejected", "generator_ungated", "lexical_only", "absent", "no_form")
NEW = frozenset(STATUSES[3:7])
V6 = "v6"
ARMS = ("v6+PS", "v6+PS+borderline")
TOP = 40


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---- per gloss ------------------------------------------------------------------------------------------------------------------

def form_status(f: str, res: dict, glosses: dict) -> tuple[str, dict]:
    """The status of one English form against v6's vocabulary (module docstring, section 1)."""
    from signtranslator.generation.compositional import inflection_candidates
    if f in res["r10"]:
        return "official", dict(entry=f)
    if f in res["admitted"]:
        return "admitted", dict(entry=f)
    ok = L._allowed(res["r10"], res["admitted"], None, PV.STOP_WORDS)
    hit = L.lexical_target(f, ok)
    if hit is not None:
        return "lever_L", dict(entry=hit[0], via=hit[1])
    forms = [f, L.IRREGULAR.get(f), *inflection_candidates(f)]
    forms = [x for k, x in enumerate(forms) if x and x not in forms[:k]]
    cands = res["gate"]["candidates"]
    for x in forms:
        if x in cands and not cands[x]["admitted"]:
            return "gate_rejected", dict(entry=x, failed=list(cands[x]["failed"]))
    for x in forms:
        if x in res["r14"]:
            return "generator_ungated", dict(entry=x)
    for x in forms:
        src = sorted(s for s, g in glosses.items() if x in g)
        if src:
            return "lexical_only", dict(sources=src)
    return "absent", {}


def gloss_rows(res: dict, glosses: dict) -> dict:
    out = {}
    for g, e in PV.curation()["entries"].items():
        row = dict(release=e["release"], cls=e["cls"], forms=e["forms"], borderline_forms=e["borderline_forms"], note=e["note"])
        if e["cls"] == "lexical":
            per = {f: form_status(f, res, glosses) for f in e["forms"] + e["borderline_forms"]}
            basis = "primary" if e["forms"] else "borderline" if e["borderline_forms"] else "none"
            pool = [per[f] for f in (e["forms"] or e["borderline_forms"])]
            best = min(pool, key=lambda s: STATUSES.index(s[0])) if pool else ("no_form", {})
            row.update(status=best[0], basis=basis, detail=best[1], form_status={f: s for f, (s, _) in per.items()})
        out[g] = row
    return out


# ---- per text set -----------------------------------------------------------------------------------------------------------------

def analyse(texts: list[str], res: dict, lexicon: dict, glosses: dict, tabs: dict) -> dict:
    total = dict(all=0, non_name=0)
    signed = {a: collections.Counter() for a in (V6,) + ARMS}
    changed = collections.Counter()
    fixed_tokens = {a: collections.Counter() for a in ARMS}
    fixed_sents = {a: collections.Counter() for a in ARMS}
    fixed_cat = {a: collections.Counter() for a in ARMS}
    fixed_surface = {a: collections.defaultdict(collections.Counter) for a in ARMS}
    modal_left, l_overlap, backed = collections.Counter(), collections.Counter(), collections.Counter()
    primary_forms = PV.table()
    modal_forms = {f: g for g, e in PV.curation()["entries"].items() if e["cls"] == "modal_negation" for f in e["forms"]}
    lexical_forms = PV.table(borderline=True)
    gloss_forms = {g: set(e["forms"]) | set(e["borderline_forms"]) for g, e in PV.curation()["entries"].items()}
    for text in texts:
        base = VMI.selection(text, res, VMI.ARM, targets="any")
        ub = VMI.units(text, base, lexicon)
        total["all"] += len(ub)
        total["non_name"] += sum(u["cls"] != "name" for u in ub)
        signed[V6]["all"] += sum(u["signed"] for u in ub)
        signed[V6]["non_name"] += sum(u["signed"] and u["cls"] != "name" for u in ub)
        pos = VMI.positions(base)
        for u in ub:
            forms = VMI.lemma_forms(u)
            if not u["signed"] and u["cls"] != "name":
                m = next((modal_forms[f] for f in forms if f in modal_forms), None)
                if m:
                    modal_left[m] += 1
            p = pos[u["i"]]
            if u["signed"]:
                backed["signed"] += 1
                if p["entry"] in primary_forms:
                    backed["backed"] += 1
                    backed[f"entry:{p['entry']}"] += 1
            if u["signed"] and p.get("via") == "concept":
                g = next((lexical_forms[f] for f in forms if f in lexical_forms), None)
                if g and p["entry"] not in gloss_forms[g]:
                    l_overlap[f"{u['token']}>{p['entry']} (PopSign {g})"] += 1
        for a in ARMS:
            rows = PV.fill_popsign(base, text, tabs[a])
            ua = VMI.units(text, rows, lexicon)
            if [x["token"] for x in ua] != [x["token"] for x in ub] or any(x["signed"] < y["signed"] for x, y in zip(ua, ub)):
                raise SystemExit(f"PS unsigned a token v6 signs: {text!r}")
            signed[a]["all"] += sum(u["signed"] for u in ua)
            signed[a]["non_name"] += sum(u["signed"] and u["cls"] != "name" for u in ua)
            if VMI.words_of(rows) != VMI.words_of(base):
                changed[a] += 1
            pa = VMI.positions(rows)
            seen = set()
            for x, y in zip(ua, ub):
                if x["signed"] and not y["signed"]:
                    g = pa[x["i"]].get("entry", "")[len(PV.PREFIX):]
                    fixed_tokens[a][g] += 1
                    if g not in seen:
                        seen.add(g)
                        fixed_sents[a][g] += 1
                    fixed_cat[a][VMI.categorise(y, None, res, glosses)["category"]] += 1
                    fixed_surface[a][g][x["token"]] += 1
    out = dict(sentences=len(texts), content_tokens=total["all"], non_name_content_tokens=total["non_name"], forms={})
    for a in (V6,) + ARMS:
        out["forms"][a] = dict(signed=signed[a]["all"], share=round(signed[a]["all"] / total["all"], 4) if total["all"] else None,
                               non_name_signed=signed[a]["non_name"],
                               non_name_share=round(signed[a]["non_name"] / total["non_name"], 4) if total["non_name"] else None)
        if a != V6:
            out["forms"][a].update(
                gain_points=round(100 * (signed[a]["all"] - signed[V6]["all"]) / total["all"], 2) if total["all"] else None,
                non_name_gain_points=round(100 * (signed[a]["non_name"] - signed[V6]["non_name"]) / total["non_name"], 2) if total["non_name"] else None,
                misses_closed_share=(round((signed[a]["all"] - signed[V6]["all"]) / (total["all"] - signed[V6]["all"]), 4)
                                     if total["all"] > signed[V6]["all"] else None),
                sentences_changed=changed[a], changed_share=round(changed[a] / len(texts), 4) if texts else None,
                fixed_tokens=sum(fixed_tokens[a].values()), glosses_used=len(fixed_tokens[a]),
                fixed_by_category=dict(fixed_cat[a].most_common()),
                per_gloss={g: [n, fixed_sents[a][g]] for g, n in fixed_tokens[a].most_common()})
    out["fixed_surface_forms"] = {a: {g: dict(c.most_common(6)) for g, c in fixed_surface[a].items()} for a in ARMS}
    out["modal_negation_unsigned"] = dict(modal_left.most_common())
    out["L_overlap"] = dict(l_overlap.most_common(TOP))
    out["popsign_backed"] = dict(signed_tokens=backed["signed"], backed_tokens=backed["backed"],
                                 share=round(backed["backed"] / backed["signed"], 4) if backed["signed"] else None,
                                 top={k[6:]: v for k, v in backed.most_common() if k.startswith("entry:")}, distinct=sum(k.startswith("entry:") for k in backed))
    return out


# ---- the report ---------------------------------------------------------------------------------------------------------------------

def report(p: dict) -> str:
    gl = p["glosses"]
    lines = ["# PopSign vocabulary inventory against RC0 v6's word plan\n",
             f"**{NOT_DECIDED}.** Generated by `scripts/popsign_vocab_inventory.py`; curation `{p['curation_sha256'][:12]}`; concept map "
             f"`{p['concept_map_sha256'][:12]}`; code digest `{p['code_digest'][:12]}`. RC0 v6's words are candidate v5's (R+P+L, rebuilt from the "
             f"pinned gates and checked word for word against the stored entry list on {p['checked_sentences']} sentences); v6 changes the "
             "wrist motion only.\n"]
    cls = collections.Counter(r["cls"] for r in gl.values())
    lines.append("## 1. The 562 PopSign glosses against v6's vocabulary\n")
    lines.append("Curation classes: " + ", ".join(f"{k} {cls[k]}" for k in PV.CLASSES) + ".\n")
    lines.append("| Status of a lexical gloss (best form) | v1.0 | v2.1 new | all | of which borderline forms only | examples |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for s in STATUSES:
        gs = [g for g, r in gl.items() if r.get("status") == s]
        v1 = sum(gl[g]["release"] == "v1.0" for g in gs)
        bo = [g for g in gs if gl[g]["basis"] == "borderline"]
        lines.append(f"| {s}{' (new to v6)' if s in NEW else ''} | {v1} | {len(gs) - v1} | {len(gs)} | {len(bo)} | "
                     f"{', '.join([g for g in gs if g not in bo][:14] + [g + '*' for g in bo][:6])} |")
    lines.append("\n`*`: borderline forms only (a homograph; off in v6+PS, on in the report-only variant). `no_form`: no single-token English form "
                 "(a two-word phrase such as living room, or a sense another gloss takes).\n")
    new = [g for g, r in gl.items() if r.get("status") in NEW and r.get("basis") == "primary"]
    lines.append(f"**New to v6 (primary forms): {len(new)} lexical glosses** ({sum(gl[g]['release'] == 'v1.0' for g in new)} in v1.0, "
                 f"{sum(gl[g]['release'] == 'v2.1' for g in new)} new in v2.1); already covered: "
                 f"{sum(gl[g].get('status') in ('official', 'admitted', 'lever_L') for g in gl)}.\n")
    lines.append("## 2. Coverage: share of reference content tokens the plan signs\n")
    lines.append("| Text | sentences | content tokens | v6 | v6+PS | gain | misses closed | v6+PS+borderline | gain | non-name: v6 | v6+PS | gain "
                 "| sentences changed (PS) | glosses used |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for n, c in p["coverage"].items():
        b, a, ab = c["forms"][V6], c["forms"][ARMS[0]], c["forms"][ARMS[1]]
        lines.append(f"| {n} | {c['sentences']} | {c['content_tokens']} | {100 * b['share']:.2f}% | {100 * a['share']:.2f}% | +{a['gain_points']:.2f} | "
                     f"{100 * a['misses_closed_share']:.1f}% | {100 * ab['share']:.2f}% | +{ab['gain_points']:.2f} | {100 * b['non_name_share']:.2f}% | "
                     f"{100 * a['non_name_share']:.2f}% | +{a['non_name_gain_points']:.2f} | {a['sentences_changed']} ({100 * a['changed_share']:.1f}%) | "
                     f"{a['glosses_used']} |")
    lines.append("")
    for n, c in p["coverage"].items():
        a = c["forms"][ARMS[0]]
        lines.append(f"- {n}: PS fixes {a['fixed_tokens']} tokens; their v6 miss categories: "
                     + ", ".join(f"{k} {v}" for k, v in a["fixed_by_category"].items()) + ".")
    lines.append("\n## 3. Misses each gloss fixes (primary forms; tokens / sentences)\n")
    lines.append("| Gloss | release | v6 status | natural | changed | How2Sign c02/c04 train | surface forms (How2Sign) |")
    lines.append("|---|---|---|---:|---:|---:|---|")
    names = list(p["coverage"])
    rank = collections.Counter()
    for n in names:
        for g, (t, _) in p["coverage"][n]["forms"][ARMS[0]]["per_gloss"].items():
            rank[g] += t * (10 if n != names[-1] else 1)       # rank by the news-domain sets first, How2Sign breaks ties
    for g, _ in rank.most_common(TOP):
        cells = []
        for n in names:
            t = p["coverage"][n]["forms"][ARMS[0]]["per_gloss"].get(g)
            cells.append(f"{t[0]} / {t[1]}" if t else "")
        sf = p["coverage"][names[-1]]["fixed_surface_forms"][ARMS[0]].get(g, {})
        lines.append(f"| {g} | {gl[g]['release']} | {gl[g]['status']} | " + " | ".join(cells) + " | " + ", ".join(f"{k} {v}" for k, v in sf.items()) + " |")
    bx = collections.Counter()
    for n in names:
        prim, bord = p["coverage"][n]["forms"][ARMS[0]]["per_gloss"], p["coverage"][n]["forms"][ARMS[1]]["per_gloss"]
        for g, (t, _) in bord.items():
            bx[g] += t - prim.get(g, [0])[0]
    lines.append("\nTokens the borderline forms add (all three sets; report-only): "
                 + ", ".join(f"{g} {t}" for g, t in bx.most_common() if t) + ".")
    lines.append("\n**Borderline forms** (report-only variant; listed for a signer check): "
                 + ", ".join(f"{f} ({g})" for g, r in gl.items() for f in r["borderline_forms"]) + ".\n")
    lines.append("## 4. Report-only side counts\n")
    for n, c in p["coverage"].items():
        lines.append(f"- {n}: unsigned content tokens a modal or negation PopSign gloss carries (the modality mapping's, never PS's): "
                     + (", ".join(f"{k} {v}" for k, v in c["modal_negation_unsigned"].items()) or "none") + ".")
        lines.append(f"  Tokens L signs through the concept map with another gloss, where PopSign has a sign of the word itself (top): "
                     + (", ".join(f"{k} {v}" for k, v in list(c["L_overlap"].items())[:10]) or "none") + ".")
    lines.append("\n**PopSign-backed signed tokens** (v6 already signs the token with an entry that is a PopSign primary form: PopSign could give "
                 "these words multi-signer exemplars or clean training support, without adding reach):")
    for n, c in p["coverage"].items():
        b = c["popsign_backed"]
        lines.append(f"- {n}: {b['backed_tokens']} of {b['signed_tokens']} signed content tokens ({100 * b['share']:.1f}%), {b['distinct']} entries; top: "
                     + ", ".join(f"{k} {v}" for k, v in list(b["top"].items())[:15]) + ".")
    lines.append("\n## Definitions\n")
    lines.append("- Statuses: module docstring. `lever_L` counts a gloss as covered when L's irregular table or concept map reaches an allowed "
                 "entry from its form (v6 signs the word, through another gloss).\n- Content tokens and classes: `signtranslator/eval/content_words.py` "
                 "(names by capitals; v_name over-counts in title-case captions, see vocab_miss_inventory.md).\n- PS fills only tokens v6 leaves "
                 "unmatched, after L, with L's guards; it never unsigns a token (checked on every sentence).\n- Nothing here reads an instrument.")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--report-file")
    ap.add_argument("--limit", type=int, default=0, help="first N texts per set (a quick check, never the report)")
    args = ap.parse_args(argv)
    from signtranslator.eval import provenance
    raw, shas = VMI.read_files(Path(args.data_dir))
    res = VMI.resources(raw)
    by_id, entries = VMI.load_sets(Path(args.cache_dir))
    checked = VMI.check_selection(by_id, entries, res)
    lexicon = CW.load_lexicon()
    glosses = VMI.lexical_glosses(raw)
    sets = {s: [by_id[x["id"]]["text"] for x in entries["sentences"] if x["stratum"] == s] for s in VMI.STRATA}
    h2s = VMI.h2s_texts(raw)
    if args.limit:
        sets = {s: t[:args.limit] for s, t in sets.items()}
        h2s = h2s[:args.limit]
    texts = dict(sets, **{"how2sign c02/c04 train": h2s})
    tabs = {ARMS[0]: PV.table(), ARMS[1]: PV.table(borderline=True)}
    payload = dict(kind=PROBE, note=NOT_DECIDED, inputs=shas, checked_sentences=checked,
                   curation_sha256=sha256(PV.CURATION_FILE.read_bytes()), concept_map_sha256=sha256(L.CONCEPT_FILE.read_bytes()),
                   code_digest=provenance.code_digest(extra_files=(str(PV.CURATION_FILE.relative_to(ROOT)),
                                                                   str(L.CONCEPT_FILE.relative_to(ROOT)))),
                   table_forms={a: len(t) for a, t in tabs.items()},
                   glosses=gloss_rows(res, glosses), coverage={})
    for n, t in texts.items():
        payload["coverage"][n] = analyse(t, res, lexicon, glosses, tabs)
    Path(args.output_file).write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    if args.report_file:
        Path(args.report_file).write_text(report(payload))
    print(json.dumps({n: c["forms"][ARMS[0]]["gain_points"] for n, c in payload["coverage"].items()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
