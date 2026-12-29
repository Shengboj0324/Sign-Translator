"""Clean-retrain vocabulary study. REPORT ONLY: text, sign plans and gloss lists; no instrument output, no state, no training.

Question: in a release-clean retrain (no YouTube-ASL, Sem-Lex, WLASL, ASL Citizen), which signed words survive, and which dropped
content words could a clean lexical source give the generator? Feeds ``reports/research/clean_retrain_plan.md``.

**Inputs.** The pinned files of ``vocab_miss_inventory.py`` (``FILES``; SHA-checked there) plus, in ``--data-dir``:
- ``asllvd_sign.json``: ``derived/asllrp-dai2-v1/asllvd-sign-manifest-v1/manifest.json`` (every partition's labels);
- ``rit_sign.json``: ``derived/asllrp-dai2-v1/rit-sign-manifest-v2/manifest.json``;
- ``utterances.json``: ``derived/signbank-v1/utterances.json`` (ASLLRP continuous sign tokens with spans);
- ``aslsigns_map.json``: ``asl-signs-2023-v1/raw/sign_to_prediction_index_map.json`` (the 250-sign vocabulary PopSign v1 shares);
- ``3dlex_manifest.json``: ``derived/3d-lex-corpus-manifest-v2/manifest.json``.
The meaning pack read's natural and changed sets and its ``entries.json`` in ``--cache-dir`` (text only, as the inventory).

**What it computes**, per text set (natural, changed, How2Sign c02/c04 train captions), on the official selection R+P (RC0 v4) and
R+P+L (lever L, any entry):
1. signed tokens whose entry has no ASLLVD or RIT train clip (lost in a clean build), by the corpora that support the entry;
2. dropped tokens by the inventory's categories, and which gloss sources hold one of the token's lemma forms;
3. cumulative coverage ceilings when the clean vocabulary is extended source by source (vocabulary reach, not signing quality).

Gloss matching is by English label (``build_concept_map.gloss_form``): homonyms and one-to-many glosses make these upper bounds.

    python scripts/clean_retrain_vocab.py --cache-dir C --data-dir D --output-file reports/clean_retrain_vocab.json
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

import build_concept_map as BCM  # noqa: E402
import vocab_miss_inventory as V  # noqa: E402
from signtranslator.eval import content_words as CW  # noqa: E402
from signtranslator.generation.compositional import normalise  # noqa: E402

CLEAN_CORPORA = ("asllvd-text-v1", "rit-text-r6")
EXTRA = ("asllvd_sign.json", "rit_sign.json", "utterances.json", "aslsigns_map.json", "3dlex_manifest.json")
#: cumulative ladder of clean (or permission-held) sources, then the research-only references
LADDER = ("asllvd+rit clips: all labels and alternates", "asllrp continuous tokens>=2", "asllrp sign bank lexicon", "popsign/asl-signs 250",
          "3d-lex 611 skeleton")
REFERENCE = ("sem-lex", "wlasl", "asl-citizen", "asl-signbank-ecv", "asl-lex-2.0")
RETRAIN_CATS = ("i_gate_rejected", "ii_generator_ungated", "iii_lexical_only", "vi_unavailable")


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def entry_support(manifest: dict) -> dict:
    """{entry: Counter(corpus: train clips)} over the isolated corpora's train records (``training_vocabulary``'s entry rule)."""
    out = collections.defaultdict(collections.Counter)
    for r in manifest["records"]:
        if r.get("partition") != "train" or not r.get("text") or r.get("corpus") not in (*CLEAN_CORPORA, "wlasl-text-r6",
                                                                                          "semlex-text-v1", "semlex-text-v2"):
            continue
        e = " ".join(normalise(r["text"]))
        if e:
            out[e][r["corpus"]] += 1
    return out


SKIP_PREFIXES = ("fs-", "IX", "#", "DCL", "SCL", "BCL", "LCL", "ICL", "PCL", "BPCL", "ns-", "gest", "POSS", "SELF", "THUMB-POINT", "(")


def label_forms(label: str, names: bool = False) -> set:
    """English forms of an ASLLRP gloss label: every ``/`` alternative (BUSY/BUSINESS gives busy and business), each through
    ``gloss_form``. Fingerspelled, pointing, classifier and possessive glosses give none; ``ns-`` name signs only when ``names``."""
    out = set()
    for part in (label or "").split("/"):
        part = part.strip()
        if names:
            if part.startswith("ns-"):
                f = BCM.gloss_form(part[3:].replace("nat-", ""))
                if f:
                    out.add(f)
            continue
        if not part or part.startswith(SKIP_PREFIXES) or "+" in part:
            continue
        f = BCM.gloss_form(part)
        if f:
            out.add(f)
    return out


def clean_sources(d: Path) -> dict:
    """{rung: frozenset of English forms} for the clean ladder, plus ``_continuous_counts``."""
    src, held, names = {}, set(), set()
    for n in ("asllvd_sign.json", "rit_sign.json"):
        for r in json.loads((d / n).read_bytes())["records"]:
            lab = (r.get("gloss") or {}).get("label", "")
            held |= label_forms(lab)
            names |= label_forms(lab, names=True)
    src["asllvd+rit clips: all labels and alternates"] = frozenset(held)
    tok, tok_names = collections.Counter(), set()
    for it in json.loads((d / "utterances.json").read_bytes())["items"]:
        for s in it["signs"]:
            for f in label_forms(s.get("gloss") or ""):
                tok[f] += 1
            tok_names |= label_forms(s.get("gloss") or "", names=True)
    src["asllrp continuous tokens>=2"] = frozenset(g for g, c in tok.items() if c >= 2)
    src["_continuous_counts"] = tok
    sb = json.loads((d / "sb-lexicon.json").read_bytes())["lexicon"]
    src["asllrp sign bank lexicon"] = frozenset(f for g in sb for f in label_forms(g))
    src["popsign/asl-signs 250"] = frozenset(" ".join(normalise(k.replace("_", " "))) for k in json.loads((d / "aslsigns_map.json").read_bytes()))
    lex = json.loads((d / "3dlex_manifest.json").read_bytes())["records"]
    src["3d-lex 611 skeleton"] = frozenset(" ".join(normalise(r["gloss"]["label"])) for r in lex if r.get("skeleton"))
    src["_3d-lex all labels"] = frozenset(" ".join(normalise(r["gloss"]["label"])) for r in lex)
    src["_asllrp name signs"] = frozenset(names | tok_names | {f for g in sb for f in label_forms(g, names=True)})
    return src


def reach(forms, s) -> bool:
    return any(f in s for f in forms)


def analyse(texts, res, lexicon, glosses, src, support, clean_vocab):
    """Per content token of the official selection (R+P) and of R+P+L (any): signed by a clean entry, signed by an entry a clean build
    loses (by its supporting corpora), or unsigned; every token not signed by a clean entry under R+P+L is then placed on the ladder."""
    c = collections.Counter()
    lost_by, lost_top = collections.Counter(), collections.Counter()
    ladder = collections.Counter()
    ladder_top = collections.defaultdict(collections.Counter)
    cross = collections.Counter()
    for text in texts:
        rb = V.selection(text, res, V.BASE)
        ra = V.selection(text, res, V.ARM, targets="any")
        ub, ua = V.units(text, rb, lexicon), V.units(text, ra, lexicon)
        pb, pa = V.positions(rb), V.positions(ra)
        for form, us, pos in (("R+P", ub, pb), ("R+P+L", ua, pa)):
            c[(form, "content")] += len(us)
            for u in us:
                if not u["signed"]:
                    continue
                c[(form, "signed")] += 1
                e = pos[u["i"]]["entry"]
                if e in clean_vocab:
                    c[(form, "signed_clean")] += 1
                else:
                    sup = support.get(e)
                    lost_by[(form, "+".join(sorted(sup)) if sup else "none")] += 1
                    if form == "R+P":
                        lost_top[e] += 1
        rung_of = {}
        for u in ua:
            # the state of the token under R+P+L
            if u["signed"] and pa[u["i"]]["entry"] in clean_vocab:
                rung_of[u["i"]] = "signed by a clean entry under R+P+L"
                continue
            was = "lost (signed today by a non-clean entry)" if u["signed"] else "unsigned"
            forms_ = V.lemma_forms(u)
            if u["cls"] == "name":
                rung = "name: ASLLRP name sign held" if reach(forms_, src["_asllrp name signs"]) else "name: fingerspelling"
            elif reach(forms_, clean_vocab):
                rung = "0 in clean vocabulary (selection, gate or modality drop; no data)"
            else:
                rung = None
                for s in LADDER:
                    if reach(forms_, src[s]):
                        rung = s
                        break
                if rung is None:
                    refs = [s for s in REFERENCE if reach(forms_, glosses[s])]
                    rung = ("no clean motion; held by: " + "|".join(refs[:2])) if refs else "none"
                    if refs:
                        c[("research-only any",)] += 1
            ladder[(was, rung)] += 1
            ladder_top[rung][u["lemma"]] += 1
            rung_of[u["i"]] = rung
        # the inventory's categories (``vocab_miss_inventory.categorise`` with lever L) of R+P's unsigned tokens, against the rung
        for u in ub:
            if u["signed"]:
                continue
            p = pa[u["i"]]
            mapped = dict(entry=p["entry"], via=p["via"], fix=False) if p["signed"] and p.get("via") in V.L.VIAS else None
            cat = V.categorise(u, mapped, res, glosses)["category"]
            cross[(cat, rung_of.get(u["i"], "?"))] += 1
    return dict(
        inventory_category_by_rung={" | ".join(k): v for k, v in sorted(cross.items())},
        counts={" | ".join(map(str, k)): v for k, v in sorted(c.items(), key=lambda kv: str(kv[0]))},
        lost_in_clean_by_support={" | ".join(k): v for k, v in lost_by.most_common()},
        lost_top_entries=lost_top.most_common(40),
        ladder={" | ".join(k): v for k, v in sorted(ladder.items())},
        ladder_top={k: v.most_common(30) for k, v in ladder_top.items()})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args(argv)
    d = Path(a.data_dir)
    raw, shas = V.read_files(d)
    res = V.resources(raw)
    by_id, entries = V.load_sets(Path(a.cache_dir))
    V.check_selection(by_id, entries, res)
    lexicon = CW.load_lexicon()
    glosses = V.lexical_glosses(raw)
    support14 = entry_support(json.loads(raw["r14b.json"]))
    support10 = entry_support(json.loads(raw["r10.json"]))
    support = dict(support14)
    for e, s in support10.items():
        support.setdefault(e, s)
    clean_vocab = frozenset(e for e, s in support10.items() if any(s[k] for k in CLEAN_CORPORA))
    src = clean_sources(d)
    sets = {s: [by_id[x["id"]]["text"] for x in entries["sentences"] if x["stratum"] == s] for s in V.STRATA}
    sets["how2sign c02/c04 train"] = V.h2s_texts(raw)
    if a.limit:
        sets = {k: v[:a.limit] for k, v in sets.items()}
    r10 = set(res["r10"])
    vocab = dict(
        r10_entries=len(r10), r14b_entries=len(res["r14"]), admitted_gate_entries=len(res["admitted"]),
        r10_clean_entries=len(clean_vocab & r10),
        r10_by_support=collections.Counter("+".join(sorted(support10[e])) for e in r10).most_common(),
        r14b_by_support=collections.Counter("+".join(sorted(support14.get(e, {}))) or "none" for e in res["r14"]).most_common(),
        admitted_by_support=collections.Counter("+".join(sorted(support.get(e, {}))) or "none" for e in res["admitted"]).most_common(),
        source_sizes={k: len(v) for k, v in src.items() if not k.startswith("_")},
        source_new_vs_clean={k: len(set(v) - clean_vocab) for k, v in src.items() if not k.startswith("_")},
        reference_sizes={k: len(glosses[k]) for k in REFERENCE},
        continuous_tokens=sum(src["_continuous_counts"].values()),
        continuous_glosses=len(src["_continuous_counts"]),
    )
    extra = {n: sha((d / n).read_bytes()) for n in EXTRA}
    out = dict(kind="clean-retrain-vocab", note="report only: text, plans and gloss lists; decides nothing", inputs=shas, extra_inputs=extra,
               vocabulary=vocab, sets={})
    for n, t in sets.items():
        out["sets"][n] = dict(sentences=len(t), **analyse(t, res, lexicon, glosses, src, support, clean_vocab))
        print(n, json.dumps(out["sets"][n]["counts"])[:400], flush=True)
    Path(a.output_file).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
