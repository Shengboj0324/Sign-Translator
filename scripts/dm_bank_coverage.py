"""DailyMoth news word bank: expected coverage against RC0 v6's word plan. REPORT ONLY: decides, trains, reranks and selects nothing.

**What it reads.** Text and sign plans only:
- the **training-safe** DailyMoth-70h train captions (``--train-file``: ``train.tsv`` rows whose episode and broadcast day are outside the
  278 frozen evaluation episodes, ``signtranslator.data.dailymoth``; the run refuses a file whose rows are not exactly the 20,491
  training-safe clips, 35.59 h, 218 episodes). No val/test caption, clip or video is read;
- the development texts of ``vocab_miss_inventory.py`` (the meaning pack read's natural and changed strata: spent OpenASL news captions,
  a news-domain proxy for development; How2Sign c02/c04 train captions: general domain), never a fresh DailyMoth set, C20, a rater
  draw, D20 or How2Sign val/test/c00.
No reader, recogniser, back-translator or instrument output is opened.

**The bank's reach.** A word (its ``content_words`` lexicon lemma) is *bankable at k* when at least ``k`` training-safe captions contain
it (in any inflection): the material a caption-constrained spotter needs to find its sign (``reports/research/dm_news_word_bank.md``).
Function, stop, modal and negation words, numbers and single letters are never bankable. For each k in ``--thresholds`` the plan is
RC0 v6's (``vocab_miss_inventory.selection(..., "R+P+L", targets="any")``) followed by ``popsign_vocab.fill_popsign`` with the
bankable table (``via="dm-bank"``, entries ``dm:<lemma>``): only tokens v6 leaves unmatched, after L, with L's guards (names, modal
spans, fixed phrases, ambiguous forms). Gains are **upper bounds**: they assume every bankable word gets a usable exemplar; the
report also gives the reach of the words a frequency-dependent yield would keep.

Report-only side counts: unsigned **name** tokens whose lower-case form is bankable (candidate name signs, e.g. a country's sign)
against the rest (fingerspelling), and how many of the dev sets' captions equal a training-safe caption (``dailymoth.text_key``; an
equal caption would flatter the estimate).

    python scripts/dm_bank_coverage.py --train-file train_allowed.tsv --cache-dir C --data-dir D \
        --output-file reports/dm_bank_coverage.json --report-file reports/dm_bank_coverage.md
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

import popsign_vocab_inventory as PVI  # noqa: E402
import vocab_miss_inventory as VMI  # noqa: E402
from signtranslator.eval import content_words as CW  # noqa: E402
from signtranslator.generation import lexical_miss as L  # noqa: E402
from signtranslator.generation import popsign_vocab as PV  # noqa: E402
from signtranslator.generation.compositional import STOP_WORDS, normalise  # noqa: E402

PROBE = "dm-bank-coverage"
NOT_DECIDED = PVI.NOT_DECIDED
VIA, PREFIX = "dm-bank", "dm:"
THRESHOLDS = (5, 10, 20)
V6 = "v6"


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def training_captions(raw: str) -> tuple[list[str], dict]:
    """The captions of a training-safe train file; refused unless it is exactly the 20,491 training-safe clips."""
    from signtranslator.data import dailymoth as DM
    rows = [line.split("\t") for line in raw.splitlines() if line.strip()]
    rows = [r for r in rows if r[0] != "video_name"]
    clips = [DM.Clip(r[0], float(r[1])) for r in rows]
    eps = DM.eval_set()
    if any(DM.excluded(c, eps) for c in clips):
        raise SystemExit("the train file holds a clip of an evaluation episode or day")
    DM.assert_training_safe([c.name for c in clips])
    summary = dict(train_clips_kept=len(clips), train_hours_kept=round(sum(c.seconds for c in clips) / 3600, 2),
                   episodes=len({c.episode for c in clips}))
    if (summary["train_clips_kept"], summary["train_hours_kept"]) != (DM.EXPECTED["train_clips_kept"], DM.EXPECTED["train_hours_kept"]):
        raise SystemExit(f"not the training-safe clips: {summary}")
    return [r[2] for r in rows], summary


def lemma(t: str, lexicon: dict) -> str:
    row = lexicon["words"].get(t)
    return row[1] if row and row[1] else L.IRREGULAR.get(t, t)


def never_bankable(f: str) -> bool:
    return (len(f) < 2 or not f.isalpha() or f in STOP_WORDS or f in CW.FUNCTION_WORDS or f in CW.MODAL_WORDS
            or f in CW.NEGATION_WORDS or L.forbidden_target(f))


def caption_frequency(captions: list[str], lexicon: dict) -> tuple[collections.Counter, dict]:
    """(captions per lemma, {surface: lemma}) over the training-safe captions (lower case, ``normalise`` tokens)."""
    df, surface = collections.Counter(), {}
    for c in captions:
        seen = set()
        for t in normalise(c):
            lm = lemma(t, lexicon)
            surface.setdefault(t, lm)
            seen.add(lm)
        df.update(seen)
    return df, surface


def bank_table(df, surface, k: int) -> dict[str, str]:
    """{form: lemma} of the lemmas in at least ``k`` captions, never-bankable forms removed."""
    keep = {lm for lm, n in df.items() if n >= k and not never_bankable(lm)}
    tab = {lm: lm for lm in keep}
    tab.update({t: lm for t, lm in surface.items() if lm in keep and not never_bankable(t)})
    return tab


def analyse(texts, res, lexicon, glosses, tabs, df, train_keys) -> dict:
    total = dict(all=0, non_name=0)
    signed = {a: collections.Counter() for a in [V6, *tabs]}
    changed, fixed, fixed_cat, per = collections.Counter(), collections.Counter(), {a: collections.Counter() for a in tabs}, {
        a: collections.Counter() for a in tabs}
    names = collections.Counter()
    name_top = collections.Counter()
    equal_captions = 0
    for text in texts:
        if " ".join(normalise(text)) in train_keys:
            equal_captions += 1
        base = VMI.selection(text, res, VMI.ARM, targets="any")
        ub = VMI.units(text, base, lexicon)
        total["all"] += len(ub)
        total["non_name"] += sum(u["cls"] != "name" for u in ub)
        signed[V6]["all"] += sum(u["signed"] for u in ub)
        signed[V6]["non_name"] += sum(u["signed"] and u["cls"] != "name" for u in ub)
        for u in ub:
            if u["cls"] == "name" and not u["signed"]:
                n = df.get(lemma(u["token"], lexicon), 0)
                key = "name_bankable_5" if n >= 5 else "name_other"
                names[key] += 1
                if n >= 5:
                    name_top[u["token"]] += 1
        for a, tab in tabs.items():
            rows = PV.fill_popsign(base, text, tab, via=VIA, prefix=PREFIX)
            ua = VMI.units(text, rows, lexicon)
            if [x["token"] for x in ua] != [x["token"] for x in ub] or any(x["signed"] < y["signed"] for x, y in zip(ua, ub)):
                raise SystemExit(f"the bank fill unsigned a token v6 signs: {text!r}")
            signed[a]["all"] += sum(u["signed"] for u in ua)
            signed[a]["non_name"] += sum(u["signed"] and u["cls"] != "name" for u in ua)
            if VMI.words_of(rows) != VMI.words_of(base):
                changed[a] += 1
            pa = VMI.positions(rows)
            for x, y in zip(ua, ub):
                if x["signed"] and not y["signed"]:
                    fixed[a] += 1
                    per[a][pa[x["i"]]["entry"][len(PREFIX):]] += 1
                    fixed_cat[a][VMI.categorise(y, None, res, glosses)["category"]] += 1
    out = dict(sentences=len(texts), content_tokens=total["all"], non_name_content_tokens=total["non_name"],
               captions_equal_to_a_training_caption=equal_captions, forms={})
    for a in [V6, *tabs]:
        f = dict(share=round(signed[a]["all"] / total["all"], 4), non_name_share=round(signed[a]["non_name"] / total["non_name"], 4))
        if a != V6:
            f.update(gain_points=round(100 * (signed[a]["all"] - signed[V6]["all"]) / total["all"], 2),
                     non_name_gain_points=round(100 * (signed[a]["non_name"] - signed[V6]["non_name"]) / total["non_name"], 2),
                     misses_closed_share=round((signed[a]["all"] - signed[V6]["all"]) / (total["all"] - signed[V6]["all"]), 4),
                     sentences_changed=changed[a], changed_share=round(changed[a] / len(texts), 4), fixed_tokens=fixed[a],
                     words_used=len(per[a]), fixed_by_category=dict(fixed_cat[a].most_common()), top=dict(per[a].most_common(40)),
                     per_word=dict(per[a]))
        out["forms"][a] = f
    out["names_unsigned"] = dict(names, top_bankable=dict(name_top.most_common(25)))
    return out


def yield_curve(cov: dict, df, arm: str) -> dict:
    """Reach kept if a word's chance of a usable exemplar grows with its caption count: scenarios of (captions, yield) steps."""
    scen = {"optimistic": ((5, .7), (10, .85), (20, .95)), "central": ((5, .4), (10, .6), (20, .8), (50, .9)),
            "pessimistic": ((5, .2), (10, .35), (20, .5), (50, .7))}
    out = {}
    pw = cov["forms"][arm]["per_word"]
    for name, steps in scen.items():
        kept = 0.
        for w, t in pw.items():
            y = 0.
            for n, p in steps:
                if df.get(w, 0) >= n:
                    y = p
            kept += y * t
        out[name] = round(100 * kept / cov["content_tokens"], 2)
    return out


def vocabulary(df, res, glosses, ks) -> dict:
    out = {}
    for k in ks:
        words = sorted(lm for lm, n in df.items() if n >= k and not never_bankable(lm))
        st = collections.Counter(PVI.form_status(w, res, glosses)[0] for w in words)
        out[k] = dict(words=len(words), statuses=dict(st), new_to_v6=sum(v for s, v in st.items() if s in PVI.NEW))
    return out


def report(p: dict) -> str:
    ks = p["thresholds"]
    arms = [f"v6+DM{k}" for k in ks]
    L_ = ["# DailyMoth news word bank: expected coverage against RC0 v6's word plan\n",
          f"**{NOT_DECIDED}.** Generated by `scripts/dm_bank_coverage.py`; training-safe DailyMoth train captions `{p['train_sha256'][:12]}` "
          f"({p['train']['train_clips_kept']:,} clips, {p['train']['train_hours_kept']} h, {p['train']['episodes']} episodes; no val/test caption read); "
          f"code digest `{p['code_digest'][:12]}`. Upper bounds: every bankable word is assumed to get a usable exemplar.\n",
          "## 1. Bankable vocabulary (lemmas in at least k training-safe captions; function, modal, negation words and numbers excluded)\n",
          "| k | lemmas | already signed by v6 (official / admitted / L) | new to v6 | of which W14b gate-rejected | W14b ungated | lexical source only | absent |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ks:
        v = p["vocabulary"][str(k)]
        s = v["statuses"]
        L_.append(f"| {k} | {v['words']} | {s.get('official', 0) + s.get('admitted', 0) + s.get('lever_L', 0)} | {v['new_to_v6']} | "
                  f"{s.get('gate_rejected', 0)} | {s.get('generator_ungated', 0)} | {s.get('lexical_only', 0)} | {s.get('absent', 0)} |")
    L_.append("\n## 2. Coverage: share of reference content tokens the plan signs\n")
    L_.append("| Text | sentences | content tokens | v6 | " + " | ".join(f"+DM k={k} (gain)" for k in ks)
              + " | non-name v6 | non-name +DM k=5 (gain) | sentences changed (k=5) | words used (k=5) | captions equal to a train caption |")
    L_.append("|---|---:|---:|---:|" + "---:|" * len(ks) + "---:|---:|---:|---:|---:|")
    for n, c in p["coverage"].items():
        b = c["forms"][V6]
        cells = " | ".join(f"{100 * c['forms'][a]['share']:.2f}% (+{c['forms'][a]['gain_points']:.2f})" for a in arms)
        a5 = c["forms"][arms[0]]
        L_.append(f"| {n} | {c['sentences']} | {c['content_tokens']} | {100 * b['share']:.2f}% | {cells} | {100 * b['non_name_share']:.2f}% | "
                  f"{100 * a5['non_name_share']:.2f}% (+{a5['non_name_gain_points']:.2f}) | {a5['sentences_changed']} ({100 * a5['changed_share']:.1f}%) | "
                  f"{a5['words_used']} | {c['captions_equal_to_a_training_caption']} |")
    L_.append("\n**Yield scenarios** (gain in points if the chance of a usable exemplar rises with the word's caption count; k=5 table):\n")
    L_.append("| Text | optimistic (5: 0.7, 10: 0.85, 20: 0.95) | central (5: 0.4, 10: 0.6, 20: 0.8, 50: 0.9) | pessimistic (5: 0.2, 10: 0.35, 20: 0.5, 50: 0.7) |")
    L_.append("|---|---:|---:|---:|")
    for n, y in p["yield"].items():
        L_.append(f"| {n} | +{y['optimistic']:.2f} | +{y['central']:.2f} | +{y['pessimistic']:.2f} |")
    L_.append("\n## 3. What the bank fixes (k=5)\n")
    for n, c in p["coverage"].items():
        a = c["forms"][arms[0]]
        L_.append(f"- **{n}**: {a['fixed_tokens']} tokens; v6 miss categories " + ", ".join(f"{k} {v}" for k, v in a["fixed_by_category"].items())
                  + "; top words: " + ", ".join(f"{w} {t}" for w, t in list(a["top"].items())[:25]) + ".")
    L_.append("\n## 4. Names left unsigned (report only; the fill never signs a name)\n")
    for n, c in p["coverage"].items():
        nm = c["names_unsigned"]
        L_.append(f"- {n}: {nm.get('name_bankable_5', 0)} name tokens have at least 5 training-safe captions (candidate name signs: "
                  + ", ".join(f"{w} {t}" for w, t in list(nm["top_bankable"].items())[:15]) + f"); {nm.get('name_other', 0)} others (fingerspelling).")
    L_.append("\n## Definitions\n- Content tokens, classes and the signed rule: as `reports/vocab_miss_inventory.md`. The fill is `popsign_vocab.fill_popsign` "
              "with the bank's table (L's guards; it never unsigns a token: checked on every sentence).\n- Nothing here reads an instrument.")
    return "\n".join(L_) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-file", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--report-file")
    ap.add_argument("--thresholds", default=",".join(map(str, THRESHOLDS)))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    from signtranslator.data import dailymoth as DM
    from signtranslator.eval import provenance
    ks = [int(x) for x in args.thresholds.split(",")]
    raw_train = Path(args.train_file).read_bytes()
    captions, summary = training_captions(raw_train.decode("utf-8"))
    raw, shas = VMI.read_files(Path(args.data_dir))
    res = VMI.resources(raw)
    by_id, entries = VMI.load_sets(Path(args.cache_dir))
    checked = VMI.check_selection(by_id, entries, res)
    lexicon = CW.load_lexicon()
    glosses = VMI.lexical_glosses(raw)
    df, surface = caption_frequency(captions, lexicon)
    train_keys = {DM.text_key(c) for c in captions}
    sets = {s: [by_id[x["id"]]["text"] for x in entries["sentences"] if x["stratum"] == s] for s in VMI.STRATA}
    h2s = VMI.h2s_texts(raw)
    if args.limit:
        sets = {s: t[:args.limit] for s, t in sets.items()}
        h2s = h2s[:args.limit]
    texts = dict(sets, **{"how2sign c02/c04 train": h2s})
    tabs = {f"v6+DM{k}": bank_table(df, surface, k) for k in ks}
    p = dict(kind=PROBE, note=NOT_DECIDED, inputs=shas, checked_sentences=checked, train=summary, train_sha256=sha256(raw_train),
             thresholds=ks, code_digest=provenance.code_digest(extra_files=(str(PV.CURATION_FILE.relative_to(ROOT)),
                                                                             str(L.CONCEPT_FILE.relative_to(ROOT)))),
             vocabulary={str(k): v for k, v in vocabulary(df, res, glosses, ks).items()}, coverage={}, yield_={})
    for n, t in texts.items():
        p["coverage"][n] = analyse(t, res, lexicon, glosses, tabs, df, train_keys)
    p["yield"] = {n: yield_curve(c, df, f"v6+DM{ks[0]}") for n, c in p["coverage"].items()}
    p.pop("yield_")
    for c in p["coverage"].values():          # the per-word tables stay in the JSON only for the first arm
        for a in list(c["forms"])[2:]:
            c["forms"][a].pop("per_word", None)
    Path(args.output_file).write_text(json.dumps(p, indent=1, sort_keys=True) + "\n")
    if args.report_file:
        Path(args.report_file).write_text(report(p))
    print(json.dumps({n: {a: f.get("gain_points") for a, f in c["forms"].items()} for n, c in p["coverage"].items()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
