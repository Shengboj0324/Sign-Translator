"""Phase 3b, measurement 1: vocabulary coverage of the official composition's word selection.

Read-only. Inputs are local copies of R2 objects, each checked against its pinned SHA-256. Nothing is written to R2.
Sets: D20 (500) and "val broad" = the How2Sign val pool (c01/c03/c05) minus C20, minus the C20 reserve, minus any
record whose normalised text is a C20/reserve text. C20/reserve texts are used only to build that exclusion and
never measured. No test partition, no c00.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

REPO = Path.home() / "src/Sign-Translator"
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
SCR = Path("/private/tmp/claude-501/s/211360666117/scratchpad")
D = SCR / "phase3b/data"
OUT = SCR / "phase3b/out"

PINS = {
    SCR / "phase3/data/round10-mixed-v1__manifest.json": "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a",
    SCR / "phase3/data/round20__d20.json": "d311703b748821822f65f8e65c5e6bd81422d5e16231171f0ab1ea54e185dabe",
    D / "acquisition__2026-10-17-v1__youtube-asl-v1__round14b-mixed-v1__manifest.json": "710a3941dce4abf099a336705203a719f441c8cac5847b0e59ed7679d515eb7d",
    D / "acquisition__2026-10-17-v1__derived__asllrp-dai2-v1__gloss-manifest-v1__manifest.json": "f8c40aead29ad1cf97c4a3986d326d475f07bf539deec87219ba69cd47e72944",
    D / "acquisition__2026-10-17-v1__derived__signbank-v1__utterances.json": "e703e6d1ae3b069b38c50eec1c3d8af40e536cff8ca0df0a57bf5220df972a43",
    D / "acquisition__2026-10-17-v1__asl-lex-2.0__signdata.csv": "080ecc3de4b307a04dd9b2c2583c22bc623a5c731ab869d6e3905d4a3540fbd3",
    D / "acquisition__2026-10-17-v1__derived__signbank-v1__asl-citizen-gloss-map.json": "db98b5915bf6fd51fb11b9401b43e66d55225fa54a9bd12dac253b3e26b15ed9",
    SCR / "w1/data/wl/manifest.json": "596027b94b6f9e4bea7cdd59938a18b5b6cfd047ef6162fcab8dd7c154fb15e9",
    SCR / "w1/data/manifest_v2.json": "c761728913baf7be422a665c377952852ae09504b444d92e746081ab819561e7",
    SCR / "w5/data/a10-predicted-gains-r10.json": None,
}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p: Path):
    want = PINS[p]
    if want is not None and sha(p) != want:
        raise SystemExit(f"{p}: hash differs from its pin")
    return json.loads(p.read_bytes())


from signtranslator.generation.compositional import (STOP_WORDS, ROUND15_CORPORA, isolated_corpora,  # noqa: E402
                                                     normalise, selection_details, training_vocabulary, _matchable)

FUNCTION = frozenset("""
i me my mine myself you your yours yourself yourselves he him his himself she her hers herself it its itself we us our ours
ourselves they them their theirs themselves this that these those there here who whom whose which what when where why how
and or but if so because as than then though although while whether nor yet also too just only even still very really
quite pretty actually basically probably maybe perhaps
at in on into onto out up down off over under about above below across after before between through during without within
by for from with upon toward towards around along against among
will would shall should can could may might must ought
not no yes ok okay oh well um uh like
get got gets getting go going gonna wanna gotta let let's
""".split())
NUMBER_WORDS = frozenset("""zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen
seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million billion first second
third fourth fifth sixth seventh eighth ninth tenth half quarter dozen""".split())


def text_key(text):
    return " ".join(normalise(text))


def sets(m10):
    from build_round20_sets import build
    from pilot_content_check import validation_sentences
    from round20_lib import validation_pool
    d, c, counts = build(m10)
    pool = validation_pool(m10)
    thousand, three = validation_sentences(m10, 1000), validation_sentences(m10, 300)
    excl = {r["sign"] for r in thousand} | {r["sign"] for r in three}
    ttexts = {text_key(r["text"]) for r in thousand}
    remainder = [r for r in pool if r["sign"] not in excl and text_key(r["text"]) not in ttexts]
    dsig, dtx = {r["sign"] for r in d}, {text_key(r["text"]) for r in d}
    rest = [r for r in remainder if r["sign"] not in dsig and text_key(r["text"]) not in dtx]
    csig = {r["sign"] for r in c}
    reserve = [r for r in rest if r["sign"] not in csig]
    closed = csig | {r["sign"] for r in reserve}
    closed_texts = {text_key(r["text"]) for r in pool if r["sign"] in closed}
    broad = [r for r in pool if r["sign"] not in closed and text_key(r["text"]) not in closed_texts]
    assert not any(r.get("signer_component") == "c00" or r.get("partition") != "val" for r in broad)
    return d, broad, dict(pool=len(pool), c20=len(c), reserve=len(reserve), broad=len(broad),
                          broad_dropped_by_text=int(sum(r["sign"] not in closed and text_key(r["text"]) in closed_texts
                                                        for r in pool)))


def label_entry(label: str) -> str:
    lab = re.sub(r"_\d+$", "", label or "")
    return text_key(lab.replace("_", " "))


def gloss_sources(m10, m14):
    """{source: set(entries)} with licence/status notes."""
    from signtranslator.data_engineering.corpus_manifest import usable_channels
    src = {}

    def manifest_entries(m, corpora, partition):
        out = set()
        for r in m["records"]:
            if r.get("corpus") in corpora and r.get("partition") == partition and r.get("text") and \
                    usable_channels(r, "continuous") and (r.get("continuous") or {}).get("seconds"):
                out.add(text_key(r["text"]))
        return out
    src["r10"] = set(training_vocabulary(m10, ROUND15_CORPORA))
    src["r14b_train"] = set(training_vocabulary(m14, isolated_corpora(m14)))
    src["semlex_v2_val"] = manifest_entries(m14, ("semlex-text-v2",), "val")
    src["asllvd_rit_wlasl_val"] = manifest_entries(m10, ("asllvd-text-v1", "rit-text-r6", "wlasl-text-r6"), "val")
    src["asllvd_rit_wlasl_test_excluded"] = manifest_entries(m10, ("asllvd-text-v1", "rit-text-r6", "wlasl-text-r6"), "test")
    wl = load(SCR / "w1/data/wl/manifest.json")
    src["wlasl_v1_train"] = {label_entry(r["gloss"]["label"]) for r in wl["records"] if r.get("partition") == "train"
                             and (r.get("continuous") or {}).get("status") == "converted"}
    src["wlasl_v1_val"] = {label_entry(r["gloss"]["label"]) for r in wl["records"] if r.get("partition") == "val"
                           and (r.get("continuous") or {}).get("status") == "converted"}
    tl = load(SCR / "w1/data/manifest_v2.json")
    src["3dlex_validated"] = {label_entry(r["gloss"]["label"]) for r in tl["records"] if r["usable"]["skeleton"]}
    src["3dlex_all_names"] = {label_entry(r["gloss"]["label"]) for r in tl["records"]}
    p = D / "acquisition__2026-10-17-v1__asl-lex-2.0__signdata.csv"
    if sha(p) != PINS[p]:
        raise SystemExit("asl-lex pin")
    with open(p, encoding="latin-1") as f:
        rows = list(csv.DictReader(f))
    src["asllex_gloss_only"] = {label_entry(r["EntryID"]) for r in rows} | {label_entry(r["LemmaID"]) for r in rows}
    src["popsign_gloss_only"] = {text_key(x) for x in (REPO / "data/popsign_v1_game_signs.txt").read_text().split("\n") if x.strip()}
    cit = load(D / "acquisition__2026-10-17-v1__derived__signbank-v1__asl-citizen-gloss-map.json")
    mp = cit["mapping"]
    src["asl_citizen_recognition_only"] = {text_key(c) for v in mp.values() for c in (v.get("candidates") or [])} | \
        {text_key(re.sub(r"\d+$", "", k)) for k in mp}
    for k in list(src):
        src[k].discard("")
    return src


def segment_tokens(candidates):
    """ASLLRP continuous train segments that serve a token (comp_a3_tokens.token_segments' own rules)."""
    from comp_a3_tokens import token_segments
    gm = load(D / "acquisition__2026-10-17-v1__derived__asllrp-dai2-v1__gloss-manifest-v1__manifest.json")
    utt = load(D / "acquisition__2026-10-17-v1__derived__signbank-v1__utterances.json")["items"]
    pools, _ = token_segments(utt, gm, candidates)
    kinds = {t: collections.Counter(s["gloss_kind"] for s in v) for t, v in pools.items()}
    return {t: len(v) for t, v in pools.items()}, kinds


def contraction_alias(tok, covered):
    if "'" not in tok:
        return None
    if tok.endswith("n't"):
        return "not" if "not" in covered else None
    piece = tok.split("'")[0]
    return piece if piece in covered else None


def measure(texts, vocab, extra=frozenset(), contractions=False, fs=None):
    """Token and sentence statistics. ``extra``: tokens covered by a post-pass (pointing segments, single letters);
    ``contractions``: n't -> not, else first piece, when covered; ``fs``: predicate(token) -> fingerspelled."""
    rows_all, per_sentence = [], []
    covered_vocab = set(vocab) | set(extra)
    for text in texts:
        rows = selection_details(text, vocab)
        out = []
        for r in rows:
            kind = r["kind"]
            if kind == "unmatched":
                t = r["tokens"][0]
                if t in extra:
                    kind = "added"
                elif contractions and contraction_alias(t, covered_vocab):
                    kind = "contraction"
                elif fs is not None and fs(t):
                    kind = "fingerspell"
            out.append((r["tokens"], kind))
        rows_all.append(out)
    kinds = collections.Counter()
    for out in rows_all:
        for toks, k in out:
            kinds[k] += len(toks)
    total = sum(kinds.values())
    covered_kinds = ("exact", "fallback", "added", "contraction", "fingerspell")
    sent = []
    for out in rows_all:
        content = sum(len(t) for t, k in out if k != "stop")
        unm = sum(len(t) for t, k in out if k == "unmatched")
        sent.append((content, unm))
    n = len(sent)
    nz = [(c, u) for c, u in sent if c]
    res = dict(
        sentences=n, tokens=total,
        token_share={k: round(v / total, 4) for k, v in sorted(kinds.items())},
        covered_share_of_all_tokens=round(sum(kinds[k] for k in covered_kinds) / total, 4),
        covered_share_of_content_tokens=round(sum(kinds[k] for k in covered_kinds) / (total - kinds["stop"]), 4),
        unmatched_share_of_content_tokens=round(kinds["unmatched"] / (total - kinds["stop"]), 4),
        sentence_mean_content_coverage=round(sum(1 - u / c for c, u in nz) / len(nz), 4),
        sentences_fully_covered=round(sum(u == 0 for c, u in sent) / n, 4),
        sentences_ge1_unmatched=round(sum(u >= 1 for c, u in sent) / n, 4),
        sentences_ge30pct_unmatched=round(sum(c and u / c >= .3 for c, u in sent) / n, 4),
        sentences_ge50pct_unmatched=round(sum(c and u / c >= .5 for c, u in sent) / n, 4),
    )
    return res, rows_all


def capitalised_midsentence(texts):
    """{token: (mid-sentence capitalised count, mid-sentence total count)} from the original texts."""
    cap, tot = collections.Counter(), collections.Counter()
    for text in texts:
        words = re.findall(r"[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*|[.!?]", text or "")
        start = True
        for w in words:
            if w in ".!?":
                start = True
                continue
            lw = text_key(w)
            if not start and lw:
                tot[lw] += 1
                if w[0].isupper() and lw not in ("i",) and not lw.startswith("i'"):
                    cap[lw] += 1
            start = False
    return cap, tot


def main():
    m10 = load(SCR / "phase3/data/round10-mixed-v1__manifest.json")
    m14 = load(D / "acquisition__2026-10-17-v1__youtube-asl-v1__round14b-mixed-v1__manifest.json")
    d20_payload = load(SCR / "phase3/data/round20__d20.json")
    d, broad, counts = sets(m10)
    if [r["sign"] for r in d] != [r["sign"] for r in d20_payload["records"]]:
        raise SystemExit("rebuilt D20 differs from the stored set")
    src = gloss_sources(m10, m14)
    r10 = training_vocabulary(m10, ROUND15_CORPORA)
    sets_ = dict(D20=[r["text"] for r in d], val_broad=[r["text"] for r in broad])

    # reproduction of the stored official coverage
    a10 = load(SCR / "w5/data/a10-predicted-gains-r10.json")["round20"]["coverage"]
    from round20_lib import coverage
    rep = coverage([selection_details(t, r10) for t in sets_["D20"]])
    assert rep["token_share"] == a10["token_share"] and rep["words_total"] == a10["words_total"], (rep, a10)
    assert len(r10) == 2378, len(r10)

    # How2Sign train frequencies (texts only; never val/test) for the rarity class
    train_texts = [r["text"] for r in m10["records"] if r.get("corpus") == "how2sign-two-view-text-v1"
                   and r.get("partition") == "train" and r.get("text") and r.get("signer_component") != "c00"]
    train_freq = collections.Counter(t for x in train_texts for t in normalise(x))
    cap, tot = capitalised_midsentence(train_texts + sets_["D20"] + sets_["val_broad"])

    # unmatched tokens under r10 on both sets
    unmatched = collections.Counter()
    per_set_unm = {}
    for name, texts in sets_.items():
        c = collections.Counter(r["tokens"][0] for t in texts for r in selection_details(t, r10) if r["kind"] == "unmatched")
        per_set_unm[name] = c
        unmatched.update(c)
    seg_counts, seg_kinds = segment_tokens(sorted(unmatched))
    seg_pointing = {t for t, k in seg_kinds.items() if k.get("index")}
    seg_fs = {t for t, k in seg_kinds.items() if (k.get("lexicalised_fs") or k.get("fingerspelled")) and not k.get("index")}
    seg_lex = {t for t, k in seg_kinds.items() if t not in seg_pointing and t not in seg_fs}

    def held(tok):
        """Which held source carries the token (or its inflection-fallback stem)."""
        forms = [tok] + [c for c in __import__("signtranslator.generation.compositional", fromlist=["x"]).inflection_candidates(tok)]
        out = []
        for name, s in src.items():
            if name == "r10":
                continue
            if any(f in s and len(f) > 1 for f in forms):
                out.append(name)
        if tok in seg_counts:
            out.append("asllrp_segments_" + ("pointing" if tok in seg_pointing else "fs" if tok in seg_fs else "lexical"))
        return out

    def category(tok):
        if any(ch.isdigit() for ch in tok):
            return "digit"
        if tok in NUMBER_WORDS:
            return "number_word"
        if "'" in tok:
            return "contraction"
        if tok in FUNCTION:
            return "function"
        if tot[tok] and cap[tok] / tot[tok] >= .5:
            return "name"
        if train_freq[tok] <= 3:
            return "rare"
        return "common_content"

    table = []
    for tok, n in unmatched.most_common():
        table.append(dict(token=tok, D20=per_set_unm["D20"][tok], val_broad=per_set_unm["val_broad"][tok],
                          train_freq=train_freq[tok], category=category(tok), held=held(tok),
                          segments=seg_counts.get(tok, 0)))

    # tiers
    motion_train = src["r14b_train"] | src["wlasl_v1_train"]
    tiers = {}
    seg_ok = set(seg_counts)
    tier_defs = [
        ("T0_r10_official", set(r10), frozenset(), False, None),
        ("T0c_r10_plus_contraction_alias", set(r10), frozenset(), True, None),
        ("T1_r14b_selection_vocab", src["r14b_train"], frozenset(), False, None),
        ("T2_T1_plus_wlasl_v1_train_plus_asllrp_segments_plus_contractions", motion_train, frozenset(seg_ok), True, None),
        ("T3_T2_plus_val_partitions_semlex_asllvd_rit_wlasl", motion_train | src["semlex_v2_val"] | src["asllvd_rit_wlasl_val"]
         | src["wlasl_v1_val"], frozenset(seg_ok), True, None),
        ("T4_T3_plus_3dlex_validated", motion_train | src["semlex_v2_val"] | src["asllvd_rit_wlasl_val"] | src["wlasl_v1_val"]
         | src["3dlex_validated"], frozenset(seg_ok), True, None),
    ]
    t4_vocab = tier_defs[-1][1]
    fs_names = lambda t: category(t) in ("name", "rare") and t.isalpha()  # noqa: E731
    fs_numbers = lambda t: category(t) in ("name", "rare", "digit", "number_word")  # noqa: E731
    fs_all = lambda t: any(ch.isalnum() for ch in t) and category(t) not in ("function", "contraction")  # noqa: E731
    fs_everything = lambda t: True  # noqa: E731
    tier_defs += [
        ("T5_T4_plus_fingerspell_names_and_rare", t4_vocab, frozenset(seg_ok), True, fs_names),
        ("T6_T5_plus_numbers_signed", t4_vocab, frozenset(seg_ok), True, fs_numbers),
        ("T7_T4_plus_fingerspell_every_remaining_content_word", t4_vocab, frozenset(seg_ok), True, fs_all),
        ("T8_upper_bound_fingerspell_everything_left", t4_vocab, frozenset(seg_ok), True, fs_everything),
        ("Ginfo_gloss_exists_anywhere_incl_asllex_popsign_no_motion", t4_vocab | src["asllex_gloss_only"]
         | src["popsign_gloss_only"] | src["3dlex_all_names"], frozenset(seg_ok), True, None),
        ("Xinfo_plus_asl_citizen_recognition_only_NOT_ALLOWED", t4_vocab | src["asl_citizen_recognition_only"],
         frozenset(seg_ok), True, None),
    ]
    remaining = {}
    for name, vocab, extra, contr, fs in tier_defs:
        tiers[name] = {}
        for sname, texts in sets_.items():
            res, rows = measure(texts, vocab, extra, contr, fs)
            tiers[name][sname] = res
            if name == "T4_T3_plus_3dlex_validated":
                remaining[sname] = collections.Counter(t[0] for out in rows for t, k in out if k == "unmatched")

    # category breakdown of unmatched tokens after T4, by occurrence
    cat_after = {}
    for sname, c in remaining.items():
        cc = collections.Counter()
        for tok, n in c.items():
            cc[category(tok)] += n
        cat_after[sname] = dict(total=sum(c.values()), by_category=dict(cc.most_common()),
                                top=[(t, n, category(t)) for t, n in c.most_common(40)])
    cat_r10 = {}
    for sname, c in per_set_unm.items():
        cc = collections.Counter()
        for tok, n in c.items():
            cc[category(tok)] += n
        cat_r10[sname] = dict(total=sum(c.values()), by_category=dict(cc.most_common()))

    src_sizes = {k: len(v) for k, v in src.items()}
    src_sizes["asllrp_segment_tokens_among_unmatched"] = len(seg_counts)
    # which held sources serve the r10-unmatched occurrences (first allowed source in priority order)
    order = ["r14b_train", "wlasl_v1_train", "asllrp_segments_pointing", "asllrp_segments_fs", "asllrp_segments_lexical",
             "semlex_v2_val", "asllvd_rit_wlasl_val", "wlasl_v1_val", "3dlex_validated", "asllex_gloss_only",
             "popsign_gloss_only", "3dlex_all_names", "asl_citizen_recognition_only", "asllvd_rit_wlasl_test_excluded"]
    first_src = {s: collections.Counter() for s in sets_}
    for row in table:
        first = next((o for o in order if o in row["held"]), "none")
        for s in sets_:
            first_src[s][first] += row[s]
    out = dict(kind="phase3b-coverage", counts=counts, reproduction=dict(stored_a10=a10["token_share"], rebuilt=rep["token_share"],
               r10_entries=len(r10), d20_rebuilt_identical=True),
               source_sizes=src_sizes, tiers=tiers, unmatched_categories_r10=cat_r10, unmatched_after_T4=cat_after,
               first_source_of_r10_unmatched_occurrences={s: dict(c.most_common()) for s, c in first_src.items()},
               unmatched_table=table, unmatched_types=len(table),
               definitions=dict(function=sorted(FUNCTION), number_words=sorted(NUMBER_WORDS),
                                name="mid-sentence capitalised in >= 50% of its mid-sentence uses (How2Sign train + D20 + val broad texts)",
                                rare="How2Sign train-text frequency <= 3 (not a name, not a function word)"))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coverage.json").write_text(json.dumps(out, indent=1))
    for name, t in tiers.items():
        for s, r in t.items():
            print(f"{name:72s} {s:9s} cov_content {r['covered_share_of_content_tokens']:.3f} unm_content {r['unmatched_share_of_content_tokens']:.3f} "
                  f"sent_mean {r['sentence_mean_content_coverage']:.3f} full {r['sentences_fully_covered']:.3f} "
                  f">=1 {r['sentences_ge1_unmatched']:.3f} >=30% {r['sentences_ge30pct_unmatched']:.3f}")
    print(json.dumps(dict(counts=counts, sizes=src_sizes, cat_r10=cat_r10, first=out["first_source_of_r10_unmatched_occurrences"]), indent=0))


if __name__ == "__main__":
    main()
