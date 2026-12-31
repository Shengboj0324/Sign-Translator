"""News word bank: content-word coverage of candidate v6 against v6 + bank (the candidate v7 word path) on ``dm70-fresh-v1-dev``. REPORT ONLY.

Decides, trains, reranks and selects nothing; no reader, recogniser, back-translator or other instrument is imported or run. Text and
sign plans only.

**Opened.** Through the failure taxonomy's read-only ``GuardedStore`` (``scripts/failure_taxonomy_dev.py``: it refuses stage B, the
fresh test set, FLEURS, the protected sets, How2Sign c00/test and reserves, and records every key opened): the development set
``dm70-fresh-v1-dev`` at its pinned SHA-256, the stored stage-A inputs of the declared left-margin freeze read (``entries.json``: the
stored R+P+L words of every sentence, used to check that the plan computed here is candidate v6's) and its verdict (the declared rule),
and the sign plan's text resources (``meaning_pack_read.resources``; How2Sign *train* captions give v1's writable vocabulary). Through
the bank's own guarded store (``dm_bank_source.make_store``): the bank index, its gate and its lemma plan, each at its pinned SHA-256.

**Plans.** Candidate v6's words are R+P+L (``lexical_miss_read.selection(text, res, "R+P+L")``, checked equal to the stored words of
the read's entries; FL0.1 changes motion only). Candidate v7's are the same rows followed by the bank fill
(``dm_bank.bank_fill``, as ``scripts/rc_dm_bank.py`` does: ``popsign_vocab.fill_popsign(..., via="dm-bank", prefix="dm:")``, which acts
only on single unmatched tokens and keeps L's guards (names, modal spans, fixed phrases, passive spans), with a token inside one of the
bank's fixed phrases ``dm_bank.FILL_PHRASES`` left unfilled). The uses those phrases remove are counted against the bare fill.

**Units and classes.** A sentence's content words are ``content_words`` tokens of the content classes
(``evaluator_diagnostics.sentence_units``). Each gets one class: ``name`` and ``number`` by the content-word class (the taxonomy's (f)
also counts the meaning trace's named entities; this split uses the token class only), ``vocabulary miss`` when v6 leaves it unsigned
(the taxonomy's (a)), ``signed by v6`` otherwise. Intervals: episode-cluster bootstrap (48 episodes), 95% percentile, 10,000 resamples.

**Arithmetic, not a measurement.** ``projected`` multiplies the bank's newly signed words that v1 can write (keys in v1's How2Sign
train captions) by the taxonomy's read-back rate of signed words (11.2%); a DailyMoth-trained reader would be needed to measure it and
none decides anything here.

    python scripts/dm_bank_dev_coverage.py --cache-dir C --output-file reports/dm_bank_dev_coverage.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import failure_taxonomy_dev as FT  # noqa: E402

NOT_DECIDED = "report only: describes text-level sign plans on the development set; decides, trains, reranks and selects nothing"
FORM = "R+P+L"
INDEX_SHA256 = "8e8a7c0f6dbe5abbfba0028ceeee7febf903a08d49b7c2b79f2dcd8d3bf72a63"
GATE_SHA256 = "d6b0d24023ae98ab4a7ff7bb85678987dab0f1c4310bc1a96e200a00445d82aa"
LEMMAS_SHA256 = "3c8075997c316d86bfe2d61f238447ff7a6fa63453312bbacbe52a286f5d3fad"
READ_BACK = .112            # the taxonomy's read-back rate of signed words (v1, R+P+L, stage A): arithmetic only
CLASSES = ("vocab_miss", "name", "number", "signed_v6")
CAPTION_BINS = ((5, 9), (10, 19), (20, 49), (50, 99), (100, None))
TOP = 100
BOOT = FT.BOOT


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---- fetch ------------------------------------------------------------------------------------------------------------------------

def fetch(cache: Path, store_spec: str = "r2") -> dict:
    """The dev set, the stage-A entries and verdict (guarded store) and the bank's index, gate and lemma plan (bank store), cached."""
    from signtranslator.data.dm_bank_source import make_store, BANK_PREFIX
    import dm_bank_build as BB
    import dm_bank_spot as SP
    cache.mkdir(parents=True, exist_ok=True)
    store = FT.open_store(store_spec)
    keys = {"dev.json": (FT.DEV_SET[0], FT.DEV_SET[1]), "entries.json": (f"{FT.STAGE_A}/inputs/entries.json", None),
            "verdict.json": (f"{FT.STAGE_A}/verdict.json", None)}
    shas = {}
    for name, (key, want) in keys.items():
        path = cache / name
        if not path.exists():
            path.write_bytes(store.get(key))
        shas[name] = sha256(path.read_bytes())
        if want and shas[name] != want:
            raise SystemExit(f"{name}: not the pinned file")
    if json.loads((cache / "verdict.json").read_text()).get("declared_rule_sha256") != FT.DECLARED_RULE_SHA:
        raise SystemExit("stage A's verdict is not under the declared rule")
    bank = make_store(store_spec)
    for name, key, want in (("index.json", f"{BANK_PREFIX}/s3/index.json", INDEX_SHA256), ("gate.json", BB.GATE_KEY, GATE_SHA256),
                            ("lemmas.json", SP.LEMMAS_KEY, LEMMAS_SHA256)):
        path = cache / name
        if not path.exists():
            path.write_bytes(bank.get(key))
        shas[name] = sha256(path.read_bytes())
        if shas[name] != want:
            raise SystemExit(f"{name}: not the pinned file")
    (cache / "opened.json").write_text(json.dumps(dict(opened=sorted(set(store.opened)), sha256=shas), indent=1))
    return dict(store=store, shas=shas)


def reader_keys(res: dict, lex: dict) -> frozenset:
    """Every key of v1's How2Sign train captions (its fine-tuning text): the words v1 can write."""
    from signtranslator.eval import content_words as CW
    seen: set[str] = set()
    for r in res["manifest"]["records"]:
        if "how2sign" in str(r.get("corpus", "")).lower() and r.get("partition") == "train" and r.get("text"):
            seen |= CW.hypothesis_keys(r["text"], lex)
    return frozenset(seen)


# ---- per sentence -------------------------------------------------------------------------------------------------------------------

def unit_class(u: dict) -> str:
    if u["cls"] == "name":
        return "name"
    if u["cls"] == "number":
        return "number"
    return "signed_v6" if u["signed"] else "vocab_miss"


def sentence(text: str, res: dict, lex: dict, table: dict, stored_words=None) -> dict:
    """One sentence's content units under v6 and v7 (module docstring)."""
    import evaluator_diagnostics as ED
    import lexical_miss_read as X
    from signtranslator.eval import content_words as CW
    from signtranslator.generation import dm_bank as B
    from signtranslator.generation import popsign_vocab as PV
    from signtranslator.generation import vocabulary_expansion as VE
    rows6, words6, _ = X.selection(text, res, FORM)
    if stored_words is not None and list(words6) != list(stored_words):
        raise SystemExit("the plan's R+P+L words are not the stored ones (candidate v6's)")
    raw = PV.fill_popsign(rows6, text, table, via=B.VIA, prefix=B.PREFIX)
    rows7 = B.bank_fill(rows6, text, table)
    old, new = [r.get("entry") for r in rows6], [r.get("entry") for r in rows7]
    if len(old) != len(new) or any(o is not None and o != n for o, n in zip(old, new)):
        raise SystemExit("the bank fill changed a planned sign")
    words7, _ = VE.words_and_groups(rows7)
    u6 = [u for u in ED.sentence_units(text, rows6, lex) if u["cls"] in CW.CONTENT_CLASSES]
    u7 = [u for u in ED.sentence_units(text, rows7, lex) if u["cls"] in CW.CONTENT_CLASSES]
    if [u["i"] for u in u6] != [u["i"] for u in u7] or any(a["signed"] and not b["signed"] for a, b in zip(u6, u7)):
        raise SystemExit("v7 unsigned a content word v6 signs")
    units = []
    for a, b in zip(u6, u7):
        added = bool(b["signed"] and not a["signed"])
        entry = b.get("entry") if added else None
        if added and not str(entry or "").startswith(B.PREFIX):
            raise SystemExit("a newly signed word is not a bank entry")
        units.append(dict(cls=unit_class(a), signed6=bool(a["signed"]), signed7=bool(b["signed"]), added=added,
                          lemma=entry[len(B.PREFIX):] if added else None, keys=sorted(CW.unit_keys(a))))
    return dict(units=units, words6=list(words6), words7=list(words7), filled=sum(r.get("via") == B.VIA for r in rows7),
                excluded=sum(r.get("via") == B.VIA for r in raw) - sum(r.get("via") == B.VIA for r in rows7),
                excluded_lemmas=sorted(r["gloss"] for r, q in zip(raw, rows7) if r.get("via") == B.VIA and q.get("via") != B.VIA))


# ---- summary ----------------------------------------------------------------------------------------------------------------------

def ratio(num, den, eps, boot=BOOT) -> dict:
    out = FT.cluster_ratio(np.asarray(num, float), np.asarray(den, float), eps, boot=boot)
    return dict(value=round(100 * out["value"], 1), ci95=[round(100 * x, 1) for x in out["ci95"]])


def summarise(rows: list[dict], episodes: list[str], index: dict, gate: dict, lemmas: dict, rkeys: frozenset, *, boot: int = BOOT) -> dict:
    n_s = len(rows)
    content = np.array([len(r["units"]) for r in rows], float)
    s6 = np.array([sum(u["signed6"] for u in r["units"]) for r in rows], float)
    s7 = np.array([sum(u["signed7"] for u in r["units"]) for r in rows], float)
    add = s7 - s6
    out = dict(sentences=n_s, episodes=len(set(episodes)), content_words=int(content.sum()),
               signed=dict(v6=dict(n=int(s6.sum()), **ratio(s6, content, episodes, boot)),
                           v7=dict(n=int(s7.sum()), **ratio(s7, content, episodes, boot)),
                           added=dict(n=int(add.sum()), **ratio(add, content, episodes, boot))),
               sentences_changed=dict(n=int(sum(r["filled"] > 0 for r in rows)),
                                      share=round(100 * sum(r["filled"] > 0 for r in rows) / n_s, 1)),
               words_v6=int(sum(len(r["words6"]) for r in rows)), words_v7=int(sum(len(r["words7"]) for r in rows)))
    by = {}
    for c in CLASSES:
        n = np.array([sum(u["cls"] == c for u in r["units"]) for r in rows], float)
        a6 = np.array([sum(u["cls"] == c and u["signed6"] for u in r["units"]) for r in rows], float)
        a7 = np.array([sum(u["cls"] == c and u["signed7"] for u in r["units"]) for r in rows], float)
        by[c] = dict(n=int(n.sum()), share_of_content=round(100 * n.sum() / content.sum(), 1), signed_v6=int(a6.sum()), signed_v7=int(a7.sum()),
                     added=int((a7 - a6).sum()), added_share=ratio(a7 - a6, n, episodes, boot) if n.sum() else None)
    out["by_class"] = by
    from signtranslator.generation import dm_bank as B
    ex = collections.Counter(x for r in rows for x in r.get("excluded_lemmas", ()))
    out["phrase_exclusion"] = dict(rule="dm_bank.FILL_PHRASES: a token inside a listed fixed phrase is not filled", phrases=len(B.FILL_PHRASES),
                                   uses_removed=int(sum(r.get("excluded", 0) for r in rows)), by_lemma=dict(sorted(ex.items())))
    # newly signed words v1 can write (arithmetic projection only)
    added_units = [u for r in rows for u in r["units"] if u["added"]]
    writable = sum(bool(set(u["keys"]) & rkeys) for u in added_units)
    out["added_v1_writable"] = dict(n=writable, share=round(100 * writable / max(1, len(added_units)), 1),
                                    projected_content_recall_points=round(100 * READ_BACK * writable / content.sum(), 2),
                                    note="arithmetic: newly signed, v1-writable words x the taxonomy's read-back rate (11.2%); not measured")
    # the bank's words
    uses = collections.Counter(u["lemma"] for u in added_units)
    out["homographs_flagged"] = dict(words=sorted(B.FILL_HOMOGRAPHS), uses=int(sum(n for w, n in uses.items() if w in B.FILL_HOMOGRAPHS)),
                                     by_lemma={w: n for w, n in sorted(uses.items()) if w in B.FILL_HOMOGRAPHS},
                                     note="filled; flagged for the signer audit")
    out["bank_words"] = profile(index, gate, lemmas, uses, sentences_with={lem: sum(any(u["lemma"] == lem for u in r["units"]) for r in rows)
                                                                           for lem in uses})
    return out


def caption_bin(n: int) -> str:
    for lo, hi in CAPTION_BINS:
        if n >= lo and (hi is None or n <= hi):
            return f"{lo}-{hi}" if hi else f"{lo}+"
    return f"<{CAPTION_BINS[0][0]}"


def profile(index: dict, gate: dict, lemmas: dict, uses: collections.Counter, sentences_with: dict) -> dict:
    """The 533 words' frequency profile: bank-train caption counts (the lemma plan), exemplars and episodes (gate), dev uses."""
    from signtranslator.eval import content_words as CW
    lex = CW.load_lexicon()["words"]
    train = lemmas["bankable"]["bank-train"]
    words = sorted({e["lemma"] for e in index["entries"].values()})
    rows = []
    for w in words:
        g = gate[w]
        if g["fails"]:
            raise SystemExit(f"{w}: in the index but failed the gate")
        rows.append(dict(lemma=w, captions=int(train[w]), exemplars=len(index["entries"]["dm:" + w]["instances"]),
                         episodes=len({x["episode"] for x in g["instances"]}), dev_uses=int(uses.get(w, 0)),
                         in_lexicon=w in lex))
    caps = np.array([r["captions"] for r in rows])
    ex = np.array([r["exemplars"] for r in rows])
    ep = np.array([r["episodes"] for r in rows])
    q = (10, 25, 50, 75, 90)
    bins = collections.OrderedDict((caption_bin(lo), dict(words=0, used_in_dev=0, dev_uses=0)) for lo, _ in CAPTION_BINS)
    for r in rows:
        b = bins[caption_bin(r["captions"])]
        b["words"] += 1
        b["used_in_dev"] += r["dev_uses"] > 0
        b["dev_uses"] += r["dev_uses"]
    used = [r for r in rows if r["dev_uses"]]
    top = sorted(used, key=lambda r: (-r["dev_uses"], -r["captions"], r["lemma"]))
    return dict(words=len(rows), in_lexicon=sum(r["in_lexicon"] for r in rows),
                captions_percentiles=dict(zip(map(str, q), np.percentile(caps, q).round(1).tolist())),
                exemplars_percentiles=dict(zip(map(str, q), np.percentile(ex, q).round(1).tolist())),
                episodes_percentiles=dict(zip(map(str, q), np.percentile(ep, q).round(1).tolist())),
                by_caption_count=bins, used_in_dev=len(used), dev_uses=int(sum(r["dev_uses"] for r in rows)),
                top_share=dict({f"top{k}": round(100 * sum(r["dev_uses"] for r in top[:k]) / max(1, sum(r["dev_uses"] for r in rows)), 1)
                                for k in (10, 25, 50, 100)}),
                top=[dict(lemma=r["lemma"], dev_uses=r["dev_uses"], dev_sentences=int(sentences_with[r["lemma"]]), captions=r["captions"],
                          exemplars=r["exemplars"], episodes=r["episodes"]) for r in top[:TOP]])


def run(cache: Path, store_spec: str = "r2", boot: int = BOOT) -> dict:
    import meaning_pack_read as MPR
    import rc_dm_bank as RDB
    from signtranslator.eval import content_words as CW
    got = fetch(cache, store_spec)
    store = got["store"]
    res = MPR.resources(store)
    lex = CW.load_lexicon()
    index = RDB.load_index((cache / "index.json").read_bytes(), INDEX_SHA256)
    gate = json.loads((cache / "gate.json").read_text())["words"]
    lemmas = json.loads((cache / "lemmas.json").read_text())
    dev = json.loads((cache / "dev.json").read_text())["records"]
    sents = json.loads((cache / "entries.json").read_text())["sentences"]
    ids = [FT.record_id(r) for r in dev]
    if len(dev) != FT.N_SENTENCES or [s["id"] for s in sents] != ids:
        raise SystemExit("the dev set and the stored entries differ in sentences or order")
    rows = [sentence(r["text"], res, lex, index["table"], s["forms"][FORM]["words"]) for r, s in zip(dev, sents)]
    out = summarise(rows, [r["video"] for r in dev], index, gate, lemmas, reader_keys(res, lex), boot=boot)
    opened = json.loads((cache / "opened.json").read_text())
    return dict(kind="dm-bank-dev-coverage", not_decided=NOT_DECIDED, set="dm70-fresh-v1-dev", form_v6=FORM,
                v7="v6 + dm_bank.bank_fill (popsign_vocab.fill_popsign via dm-bank, FILL_PHRASES left unfilled)", index_sha256=INDEX_SHA256, gate_sha256=GATE_SHA256,
                lemmas_sha256=LEMMAS_SHA256, opened=opened["opened"] + ["<bank> s3/index.json", "<bank> s3/gate.json", "<bank> lemmas.json"],
                inputs_sha256=opened["sha256"], boot=boot, **out)


def report(p: dict) -> str:
    s, by, bw = p["signed"], p["by_class"], p["bank_words"]
    lines = [f"**{p['not_decided']}.** Set {p['set']}: {p['sentences']} captions, {p['episodes']} episodes, {p['content_words']:,} content words.", "",
             "| Plan | Content words signed | % [95% CI] |", "|---|---:|---:|",
             f"| v6 (R+P+L) | {s['v6']['n']:,} | {s['v6']['value']} {s['v6']['ci95']} |",
             f"| v7 (v6 + bank) | {s['v7']['n']:,} | {s['v7']['value']} {s['v7']['ci95']} |",
             f"| added by the bank | {s['added']['n']:,} | +{s['added']['value']} {s['added']['ci95']} |", "",
             f"Sentences changed: {p['sentences_changed']['n']} ({p['sentences_changed']['share']}%).", "",
             "| Class | Content words | Share | v6 signs | v7 signs | Added | Added % of class [CI] |", "|---|---:|---:|---:|---:|---:|---:|"]
    for c, d in by.items():
        a = d["added_share"]
        lines.append(f"| {c} | {d['n']:,} | {d['share_of_content']} | {d['signed_v6']:,} | {d['signed_v7']:,} | {d['added']:,} | "
                     + (f"{a['value']} {a['ci95']}" if a else "-") + " |")
    w = p["added_v1_writable"]
    e, h = p["phrase_exclusion"], p["homographs_flagged"]
    lines += ["", f"Fixed-phrase exclusion: {e['uses_removed']} uses removed ({e['by_lemma']}); homographs filled and flagged: {h['uses']} uses ({h['by_lemma']})."]
    lines += ["", f"Newly signed words v1 can write: {w['n']} ({w['share']}%); arithmetic projection {w['projected_content_recall_points']} "
              "content-recall points (not measured).", "",
              f"Bank words: {bw['words']}; used on dev {bw['used_in_dev']}; dev uses {bw['dev_uses']}; top-10/25/50/100 share "
              f"{bw['top_share']}; caption count percentiles {bw['captions_percentiles']}."]
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--store", default="r2")
    p.add_argument("--output-file", required=True)
    p.add_argument("--boot", type=int, default=BOOT)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    out = run(Path(a.cache_dir), a.store, a.boot)
    Path(a.output_file).write_text(json.dumps(out, indent=1) + "\n")
    print(report(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
