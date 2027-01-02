"""Clean retrain stage 2, PT5 (reports/clean_retrain_s2_prep_bars.md): the S set, r-clean's R+P+L on it (L re-pointed),
coverage, meaning-guard counts, the cache's entry count and the stage-2 cost. **Text only**: no instrument, no state, no
model reads anything; nothing is written to R2.

- **S** (D5, confirmed by the owner 2027-01-01: fresh OpenASL captions, at most 2 per video): the lexical-miss
  confirmation read's unread pool (``lexical_miss_confirm_read.bound`` over ``lexical_miss_read.pool``: every earlier
  read's texts, clips and excluded videos), minus that read's own set (``f0b43dab…``), minus any caption whose text key
  is a clean prior mix record's text; ordered by SHA-256(``clean-prior-s2|`` + clip id), at most 2 per video, the first
  1,600 (bar 2).
- **Forms:** RC0's R+P and R+P+L (``lexical_miss_read.selection``) with r10 plus gate v1's admitted words (the control),
  and the clean forms with r-clean, no admitted word (gate v1's 17 are Sem-Lex only), L re-pointed by running
  ``lexical_miss.map_misses`` over r-clean (a target outside r-clean is never chosen).
- **Reported:** content-token coverage (``lexical_miss_read.units_of``), meaning guard v2 completeness
  (``meaning_pack_read.completeness``), L-changed sentences, the distinct entries the clean R+P+L uses (the S cache), and
  ``clean_s2_pt6.stage2_cost`` at the sizes (bar 3: within $130 at the size PT6 chooses; PT6 chose none).

The set is written locally (ids, texts and videos of fresh captions: never committed or shown); the report holds counts
and the set's SHA-256 only.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

S_SALT = "clean-prior-s2"
S_SIZE = 1600
S_PER_VIDEO = 2
FORMS = ("R+P", "R+P+L")


def clean_texts(manifest) -> set:
    from round20_lib import text_key
    out = set()
    for r in manifest["records"]:
        for t in (r.get("text"), r.get("english")):
            if t:
                k = text_key(t)
                if k:
                    out.add(k)
    return out


def ordered_capped(rows: list[dict], per_video: int = S_PER_VIDEO, salt: str = S_SALT) -> list[dict]:
    """Every row ``timed_vocab_read.draw_set`` would take with no size limit: SHA-256(salt | clip id) order, at most
    ``per_video`` per video (its first n is draw_set's set of n)."""
    order = sorted(rows, key=lambda r: hashlib.sha256(f"{salt}|{r['vid']}".encode()).hexdigest())
    taken, out = collections.Counter(), []
    for r in order:
        if taken[r["yid"]] < per_video:
            taken[r["yid"]] += 1
            out.append(r)
    return out


def draw_s(store, clean_keys: set) -> tuple[list[dict], dict]:
    import lexical_miss_confirm_read as LC
    import timed_vocab_read as TV
    import vocab_gate as G
    from round20_lib import text_key
    with LC.bound() as X:
        rows, counts = X.pool(store)
    lc = json.loads(G.pinned(store, (LC.SET_KEY, LC.SET_SHA)))["records"]
    lc_texts = {text_key(r["text"]) for r in lc}
    lc_clips = {r["id"][len("openasl-"):] for r in lc}
    kept, dropped = [], collections.Counter()
    for r in rows:
        k = text_key(r["raw-text"])
        if r["vid"] in lc_clips or k in lc_texts:
            dropped["lc_set"] += 1
        elif k in clean_keys:
            dropped["clean_mix_text"] += 1
        else:
            kept.append(r)
    available = ordered_capped(kept)
    chosen = available[:S_SIZE]
    if len(chosen) == S_SIZE and chosen != TV.draw_set(kept, n=S_SIZE, per_video=S_PER_VIDEO, salt=S_SALT):
        raise AssertionError("the draw differs from timed_vocab_read.draw_set")
    return chosen, dict(counts, available_under_cap=len(available), lc_set_dropped=dropped["lc_set"], clean_mix_text_dropped=dropped["clean_mix_text"],
                        pool_after=len(kept), chosen=len(chosen), videos=len({r["yid"] for r in chosen}))


def form_rows(text: str, res: dict, form: str):
    import lexical_miss_read as X
    return X.selection(text, res, "R+P" if form == "R+P" else "R+P+L")[0]


def record(text: str, res: dict) -> dict:
    import lexical_miss_read as X
    import meaning_pack_read as MPR
    from signtranslator.generation import vocabulary_expansion as VE
    out = {}
    for f in FORMS:
        rows = form_rows(text, res, f)
        us = X.units_of(text, rows)
        words, groups = VE.words_and_groups(rows)
        out[f] = dict(words=list(words), content=len(us), signed=sum(u["signed"] for u in us), meaning=MPR.meaning_record(text, rows),
                      spelled=sum(g is not None for g in groups))
    return dict(forms=out)


def summarise(recs: list[dict]) -> dict:
    import meaning_pack_read as MPR
    out = {}
    for f in FORMS:
        content = sum(r["forms"][f]["content"] for r in recs)
        signed = sum(r["forms"][f]["signed"] for r in recs)
        m = MPR.completeness(recs, f)
        out[f] = dict(content=content, signed=signed, coverage=round(signed / content, 4) if content else None,
                      empty=sum(not r["forms"][f]["words"] for r in recs), spelled=sum(r["forms"][f]["spelled"] for r in recs),
                      entries=len({w for r in recs for w in r["forms"][f]["words"]}),
                      meaning=dict((k, m[k]) for k in ("critical", "missing", "uncertain", "complete_share", "incomplete_sentences", "conflicts")),
                      meaning_by_type=m["by_type"])
    out["l_changed"] = sum(r["forms"]["R+P+L"]["words"] != r["forms"]["R+P"]["words"] for r in recs)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--local", action="append", default=[], help="KEY=PATH local copies (SHA-checked)")
    ap.add_argument("--vocab-file", required=True, help="clean_s2_refits.py vocab's output (r-clean)")
    ap.add_argument("--set-file", required=True, help="local, never committed: the drawn S set")
    ap.add_argument("--output-file", required=True)
    a = ap.parse_args(argv)
    for p in (a.set_file, a.output_file):
        if Path(p).exists():
            raise SystemExit(f"{p} exists (write-once)")
    from signtranslator.data.text_motion_dataset import R2Store
    from clean_s2_refits import CLEAN_MIX, OverlayStore, manifest_at
    import clean_s2_pt6 as P6
    import meaning_pack_read as MPR
    store = OverlayStore(R2Store(os.environ), dict(x.split("=", 1) for x in a.local))
    voc = json.loads(Path(a.vocab_file).read_text())
    r_clean = voc["r_clean"]
    if hashlib.sha256(json.dumps(r_clean, sort_keys=True).encode()).hexdigest() != voc["sha256"] or len(r_clean) != voc["entries"]:
        raise SystemExit("the r-clean file does not match its SHA-256")
    chosen, counts = draw_s(store, clean_texts(manifest_at(store, *CLEAN_MIX)))
    payload = json.dumps([dict(id=f"openasl-{r['vid']}", text=r["raw-text"], video=r["yid"]) for r in chosen], sort_keys=True).encode()
    Path(a.set_file).write_bytes(payload)
    res10 = MPR.resources(store)
    res_clean = dict(r10=dict(r_clean), vocab=dict(r_clean), admitted={},
                     pack_options={k: dict(v, extra_vocab=None) for k, v in res10["pack_options"].items()})
    recs = {"rc0_r10": [], "clean": []}
    for r in chosen:
        recs["rc0_r10"].append(record(r["raw-text"], res10))
        recs["clean"].append(record(r["raw-text"], res_clean))
    summary = {k: summarise(v) for k, v in recs.items()}
    entries = summary["clean"]["R+P+L"]["entries"]
    bad = sorted({w for rr in recs["clean"] for f in FORMS for w in rr["forms"][f]["words"]} - set(r_clean))
    costs = {f"{n}x{k}": P6.stage2_cost(n, k, entries=entries, end="upper") for n, k in P6.SIZES}
    out = dict(kind="clean-s2-pt5", bar_file="reports/clean_retrain_s2_prep_bars.md", r_clean=dict(entries=len(r_clean), sha256=voc["sha256"]),
               s_set=dict(counts, salt=S_SALT, size=S_SIZE, per_video=S_PER_VIDEO, sha256=hashlib.sha256(payload).hexdigest(),
                          owner_decision="D5 confirmed 2027-01-01: fresh OpenASL captions, at most 2 per video"),
               note_if_short="bar 2 fails when fewer than 1,600 are available; the figures are then on every available caption (report only)",
               summary=summary, clean_words_outside_r_clean=bad[:20], clean_cache_entries=entries, stage2_cost_upper=costs,
               bars=dict(bar2_s_drawn=len(chosen) == S_SIZE, bar3_cost_within_130={k: v["usd"] <= P6.BOUND_USD for k, v in costs.items()},
                         bar3_note="PT6 chose no size (it failed), so bar 3 has no size to be judged at; costs are listed per size"))
    Path(a.output_file).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(dict(s=out["s_set"], cov={k: {f: v[f]["coverage"] for f in FORMS} for k, v in summary.items()},
                          entries=entries, bad=bad[:5]), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
