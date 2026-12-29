"""Target sign list for the commissioned recordings (``reports/research/commissioned_recordings_plan.md``). REPORT ONLY.

From the inputs of ``data_needs_curve.py``: the lemmas of the ideal coverage curves' top-N on the natural stratum (meaning pack) and
on How2Sign c02/c04 train captions (both ranked on How2Sign train), names excluded. A lemma is a *target* when the clean ASLLVD/RIT
train data has fewer than 8 distinct signers for it (gate v1's studio fit: ≈ 0.87 pass at 8 signers). Priority:
- P1: in the 70% set of either text set;
- P2: in the 80% set of either (and not P1).
Each row lists the clean signers held, token counts, the reference sources that hold an English-matching sign (for the linguist who
fixes the gloss and the variant; the reference video is a prompt, never training data unless its licence allows), and flags for
lemmas that ASL often renders without a lexical sign (digits, discourse adverbs), which the linguist confirms or drops.

    python scripts/commissioned_sign_list.py --cache-dir C --data-dir D --output-file reports/research/commissioned_sign_list.csv
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import clean_retrain_vocab as C  # noqa: E402
import data_needs_curve as N  # noqa: E402
import vocab_miss_inventory as V  # noqa: E402
from signtranslator.eval import content_words as CW  # noqa: E402

STUDIO_TARGET = 8
REFERENCES = ("asllrp sign bank lexicon", "asl-signbank-ecv", "sem-lex", "studio galt", "popsign v2.1", "3d-lex 611 skeleton")
DISCOURSE = frozenset("""probably basically obviously simply especially exactly actually really just also however therefore
certainly definitely usually actually literally generally typically mainly particularly certain least""".split())
#: words ending in -ly that are not -ly adverbs
NOT_ADVERBS = frozenset("apply supply reply early family only italy holy july daily fly ugly belly jelly rely ally bully assembly "
                        "butterfly july monthly weekly yearly friendly lovely silly".split())


def top_keys(toks, order, n) -> list[str]:
    nn = [t for t in toks if not t["name"]]
    have = {t["key"] for t in nn}
    ranked = set(order)
    return ([k for k in order if k in have] + sorted(k for k in have if k not in ranked))[:n]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output-file", required=True)
    a = ap.parse_args(argv)
    d = Path(a.data_dir)
    raw, _ = V.read_files(d)
    res = V.resources(raw)
    by_id, entries = V.load_sets(Path(a.cache_dir))
    lexicon = CW.load_lexicon()
    m10 = json.loads(raw["r10.json"])
    support10 = C.entry_support(m10)
    clean_vocab = frozenset(e for e, s in support10.items() if any(s[k] for k in C.CLEAN_CORPORA))
    inv = N.inventories(d, raw, res, clean_vocab)
    perf = N.performers_by_entry(m10, C.CLEAN_CORPORA)
    texts = {"natural": [by_id[x["id"]]["text"] for x in entries["sentences"] if x["stratum"] == "natural"],
             "how2sign": V.h2s_texts(raw)}
    toks = {k: N.tokens(v, res, lexicon) for k, v in texts.items()}
    order = N.ranking(toks["how2sign"])
    need = {k: N.curve(t, order)["signs_needed"] for k, t in toks.items()}
    freq = {k: collections.Counter(t["key"] for t in v if not t["name"]) for k, v in toks.items()}
    forms = collections.defaultdict(set)
    for v in toks.values():
        for t in v:
            if not t["name"]:
                forms[t["key"]].update(t["forms"])
    p1 = set().union(*(top_keys(toks[k], order, need[k]["70%"]) for k in toks))
    p2 = set().union(*(top_keys(toks[k], order, need[k]["80%"]) for k in toks)) - p1
    rows = []
    for key in sorted(p1 | p2, key=lambda k: (-(freq["how2sign"][k] / max(1, sum(freq["how2sign"].values()))
                                               + freq["natural"][k] / max(1, sum(freq["natural"].values()))), k)):
        held = max((perf.get(f, 0) for f in forms[key]), default=0)
        if held >= STUDIO_TARGET:
            continue
        refs = [r for r in REFERENCES if any(f in inv[r] for f in forms[key])]
        flag = "digit" if key.isdigit() else "discourse/adverb" if key in DISCOURSE or (key.endswith("ly") and key not in NOT_ADVERBS) else ""
        rows.append(dict(priority="P1" if key in p1 else "P2", lemma=key, natural_tokens=freq["natural"][key],
                         how2sign_tokens=freq["how2sign"][key], clean_signers_held=held,
                         takes_to_8=STUDIO_TARGET - held, takes_to_16=16 - held, references="|".join(refs), linguist_flag=flag))
    out = Path(a.output_file)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    c = collections.Counter(r["priority"] for r in rows)
    print(json.dumps(dict(signs=len(rows), by_priority=c, flagged=sum(1 for r in rows if r["linguist_flag"]),
                          takes_to_8=sum(r["takes_to_8"] for r in rows), takes_to_16=sum(r["takes_to_16"] for r in rows),
                          no_reference=sum(1 for r in rows if not r["references"]), need=need)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
