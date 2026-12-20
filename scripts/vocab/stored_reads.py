"""Phase 3 vocabulary: why added words did not raise v1 (reports/vocab_expansion.md section 1). Stored reads only.

Read-only: local copies of R2 objects, each checked against its pin; no instrument, no pod, nothing written to R2.
Inputs (``--a5`` holds the A5 files under their local names, ``--phase-a`` the others under their R2 keys with "/"
written "__"):
- A5, eight word draws on D20 (``round20/comp-a5/``): per draw the margin0 and top10 shard reads (per-clip entries,
  likelihoods at predicted timing), the r10 word cache and the extra-entry cache indexes (v3d ranks of 16 samples per
  labelled entry, the chosen sample);
- A1 generated (``round20/phase-a/``): ``a0-w14b-r10`` and ``a0-w14b-r14b-fraction`` shard reads at true length (per-clip
  entries, plans, v2 spotting, likelihood);
- A3 top30's extra cache (``round20/comp-a/cache-a3-top30-nogains/index.json``) and recogniser v2's label list.

Analyses (all paired, intervals by bootstrap over sentences, seed 0, 2,000 resamples):
1. A1 (r14b vs r10): per-sentence likelihood difference by number of added entries; regression on added function,
   content and multi-word entries and on official entries removed; v2 spotting of shared and added words; shared
   words' core frames; wrist speed.
2. A5 (top10 vs margin0, same cached words for every shared entry): per-sentence difference by number of added
   tokens; regression on unlabelled added words, labelled added words and the n't -> not mapping; within-sentence,
   across draws, the difference against the v3d recognition (rank <= 5) of the added words' chosen samples.
3. Per-entry v3d reliability (R5 over 8 draws x 16 samples) of D20's r10 entries and of A5's and A3 top30's added
   entries, and what the declared gate's stored checks (G1, G2) say about each added entry.

Usage: python scripts/vocab/stored_reads.py --a5 DIR --phase-a DIR --out OUT.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT)]

from signtranslator.generation.vocabulary_expansion import FUNCTION_WORDS, GATE, r5  # noqa: E402

P = "acquisition__2026-10-17-v1__youtube-asl-v1__round20__"
PHASE_A = {
    P + "phase-a__a0-w14b-r10-shard0.json": "f37248ac6fd55c1b3a7632d21536e97fa62ab2b6d626966ad14e3ade36283fad",
    P + "phase-a__a0-w14b-r14b-fraction-shard0.json": "b57c0f6a37df0ee9aae6b93d974bcaf5d61b118b55ea28fcef61aeb1b1c10da4",
    P + "comp-a__cache-a3-top30-nogains__index.json": "2d614f416abf2d7558c36b7ba117d6042aac81be31373f31878654dab2dfff5c",
    "training-runs__sign-recognizer-v2__run.json": "0dfd334b50f5f2cadc0e2857387e29e5f6b2916d9d279886c19e16692ab9a952",
}
A5 = {  # local names of round20/phase3-local/data/ (formerly the session's phase3/data)
    "draw1-attempt1-margin0-shard0.json": "2f3146080818fa3dd728f0522a5d37ea1adf086c575541e63f819f7f602a30c1",
    "draw1-attempt1-top10-shard0.json": "7f545cd7b29057bc77043ea7c40a46721a92cfcb71114b234dd534db560359e6",
    "draw2-attempt1-margin0-shard0.json": "fe4b1b21136f125fb877a4d2d3f3c0e009b3e86d36710524b682bff3b4b400ac",
    "draw2-attempt1-top10-shard0.json": "81959425e3fe1f66de7bb9fa3b359a6f9e72d51007b95a355dfee8de4ed4f82b",
    "draw3-attempt1-margin0-shard0.json": "3d4ef666d521a999288f954c969c628620a6270daeb15f1e3b79cdec3a8438e5",
    "draw3-attempt1-top10-shard0.json": "a46aa8d8db8f301973497a00a16bb616726f23909eec69c87ec5f5da5d062d6c",
    "draw4-attempt1-margin0-shard0.json": "3d3a70458773b56bb0ad1be9e2ab8aee488fc0672b97c46683b9fc3899822056",
    "draw4-attempt1-top10-shard0.json": "d88f97540c6314aaf9008fb9e48402331f84731de89842f65fe9960b7f736ced",
    "draw5-attempt1-margin0-shard0.json": "6a9df8a7f44fe43c55e8003a065f97159d0890cbaf560521fb93a35b00c79f10",
    "draw5-attempt1-top10-shard0.json": "a6134a1b1cd202fcae5573e21c76acbd2c7c6878367c837563c367c421270634",
    "draw6-attempt1-margin0-shard0.json": "9aeb8b608d63242d22aef07cbbe63bfd329112e3901875cabf20fb5d65e28da6",
    "draw6-attempt1-top10-shard0.json": "f2ee96ff6b3462743c69f85f00314667a146c5ba29a4d091c28f0d64029c799e",
    "draw7-attempt1-margin0-shard0.json": "fc5b69c05f6b22ca73ede1dc661ed69f583f44171d0bea86cfada04c8d2a1cf2",
    "draw7-attempt1-top10-shard0.json": "f695911fc586ff24b6740626bb2fcfd40772b409954dc8e9443364b90cad255e",
    "draw8-attempt1-margin0-shard0.json": "43fbc1803931996b358d2e96f1767e857ce534c59253412a0ae9246daa3a74d9",
    "draw8-attempt1-top10-shard0.json": "c71e6a1665ad312d9ba2b02510226c03ec20f8eacc22dc193caa22ad48d3e133",
    "draw1-cache__attempt1__index.json": "b28be9113ccfef0bfe1c315b381a2d2cb2b1f404114f25e08f5c7d2671203120",
    "draw2-cache__attempt1__index.json": "2465289c5a44a97890900f7f2d73e33c1414da9f6d221df902410b0717d6426b",
    "draw3-cache__attempt1__index.json": "7519118cba5d5c2343433cf3d5c72af1b34ae75dd10ba91042ad13faa90a47de",
    "draw4-cache__attempt1__index.json": "275ccf26c1767fb9c25e9558e38aac615996e8150b364e897d0caee755adb6a1",
    "draw5-cache__attempt1__index.json": "f1a6b9c8ef3ba6ecd071308168ad094c6abb96cea47aec37a19c410d0dd380a9",
    "draw6-cache__attempt1__index.json": "4340d317f345a675fdf5b1915903fb19a4d358ab260fdb8f523033613939b03c",
    "draw7-cache__attempt1__index.json": "5bc94c6995da5fb87473fb1bc1adccae1ffc5ff0dcab64d4c8f0b48a8bac1569",
    "draw8-cache__attempt1__index.json": "33d4cac4a9dc12b8ee3f917e16c17e810b7eb45d32eda817658548beb54beb21",
    "draw1-extra__attempt1__index.json": "dd53718bf57d9a425c022407dd546e8e40f5e71742414eecdbfdcb62f777133a",
    "draw2-extra__attempt1__index.json": "39b00b680c5523ef31ae45d863763bc15b35bfdffbae2b2d38a957f3c4deddc7",
    "draw3-extra__attempt1__index.json": "28c0dafb9db479377bddaa8ffc606d6773b40732f90f4cc73eab2f16f931447e",
    "draw4-extra__attempt1__index.json": "09ee77e9c4f88dc841683c16066d6c1e15b7365e906c9d0711d96e3236bfda66",
    "draw5-extra__attempt1__index.json": "f266f552c31833ee002d9efe9f2f9184fc0cada6f83e1d71500587d0ea94653b",
    "draw6-extra__attempt1__index.json": "809cfb775988f59a7877ebad160424c92f8b65f5f0dbae3fa8b6aa43d78097c0",
    "draw7-extra__attempt1__index.json": "9c1cc4eb62dab3b80cab77683ad24985ed8f3150c5335564d7204120e565608b",
    "draw8-extra__attempt1__index.json": "21883a264a467df542ab42644737e7634dda910466bf9b3f2a34c155c3d026bc",
}
F_TRUE, F_PRED = "core_crossfade", "core_crossfade@predicted"
BOOT, SEED = 2000, 0


def load(path: Path, pin: str):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise SystemExit(f"{path.name}: hash differs from its pin")
    return json.loads(raw)


def label_of(entry: str, labels) -> str | None:
    """``round20_lib.entry_label``'s rule."""
    words = entry.upper().split()
    for form in (" ".join(words), "".join(words), "-".join(words)):
        if form in labels:
            return form
    return None


def mean_ci(x, boot=BOOT, seed=SEED) -> dict:
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (boot, len(x)))].mean(1)
    return dict(mean=round(float(x.mean()), 4), ci95=[round(float(v), 4) for v in np.percentile(m, [2.5, 97.5])], n=int(len(x)))


def ols_ci(X, y, names, boot=BOOT, seed=SEED) -> dict:
    X, y = np.asarray(X, float), np.asarray(y, float)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(boot):
        i = rng.integers(0, len(y), len(y))
        bs.append(np.linalg.lstsq(X[i], y[i], rcond=None)[0])
    lo, hi = np.percentile(np.array(bs), [2.5, 97.5], 0)
    return {n: dict(coef=round(float(b), 4), ci95=[round(float(a), 4), round(float(c), 4)])
            for n, b, a, c in zip(names, beta, lo, hi)} | dict(n=int(len(y)))


def clustered_slope(x, y, groups, boot=BOOT, seed=SEED) -> dict:
    """Slope of y on x (both already centred within group), with a bootstrap over groups."""
    x, y, groups = (np.asarray(v) for v in (x, y, groups))
    b0 = float(np.polyfit(x, y, 1)[0])
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(boot):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        bs.append(np.polyfit(x[ii], y[ii], 1)[0])
    return dict(slope=round(b0, 4), ci95=[round(float(v), 4) for v in np.percentile(bs, [2.5, 97.5])],
                r=round(float(np.corrcoef(x, y)[0, 1]), 3), n=int(len(x)), groups=int(len(ug)))


def centred(v, groups):
    v, groups = np.asarray(v, float), np.asarray(groups)
    out = v.copy()
    for g in np.unique(groups):
        m = groups == g
        out[m] = v[m] - v[m].mean()
    return out


def a1(phase_a: Path, labels) -> dict:
    a = load(phase_a / (P + "phase-a__a0-w14b-r10-shard0.json"), PHASE_A[P + "phase-a__a0-w14b-r10-shard0.json"])["clips"]
    b = load(phase_a / (P + "phase-a__a0-w14b-r14b-fraction-shard0.json"),
             PHASE_A[P + "phase-a__a0-w14b-r14b-fraction-shard0.json"])["clips"]
    if [x["sign"] for x in a] != [y["sign"] for y in b]:
        raise SystemExit("A1: the two reads are not the same clips in the same order")
    d, X, n_added, ratios, d_ratio = [], [], [], [], []
    shared_spot = [0, 0, 0]
    added_spot = [0, 0]
    added_types, removed_types = collections.Counter(), collections.Counter()
    for x, y in zip(a, b):
        ca, cb = collections.Counter(x["entries"]), collections.Counter(y["entries"])
        add, rem = cb - ca, ca - cb
        delta = y["likelihood"][F_TRUE][0] - x["likelihood"][F_TRUE][0]
        d.append(delta)
        n_added.append(sum(add.values()))
        X.append([1, sum(v for e, v in add.items() if " " not in e and e in FUNCTION_WORDS),
                  sum(v for e, v in add.items() if " " not in e and e not in FUNCTION_WORDS),
                  sum(v for e, v in add.items() if " " in e), sum(rem.values())])
        added_types.update(add)
        removed_types.update(rem)
        fa = set(((x["spotting"].get(F_TRUE) or {}).get("own") or {}).get("found") or {})
        fb = set(((y["spotting"].get(F_TRUE) or {}).get("own") or {}).get("found") or {})
        shared = set(x["entries"]) & set(y["entries"])
        shared_labels = {label_of(e, labels) for e in shared} - {None}
        for lab in shared_labels:
            shared_spot[0] += 1
            shared_spot[1] += lab in fa
            shared_spot[2] += lab in fb
        for e in set(add):
            lab = label_of(e, labels)
            if lab and lab not in shared_labels:
                added_spot[0] += 1
                added_spot[1] += lab in fb
        pa = (x["plans"].get(F_TRUE) or {}).get("round20")
        pb = (y["plans"].get(F_TRUE) or {}).get("round20")
        if pa and pb:
            ma, mb = dict(zip(x["entries"], pa["cores"])), dict(zip(y["entries"], pb["cores"]))
            sh = [e for e in ma if e in mb and ma[e]]
            if sh:
                ratios.append(float(np.mean([mb[e] / ma[e] for e in sh])))
                d_ratio.append(delta)
    d, n_added = np.array(d), np.array(n_added)
    bands = {}
    for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 999)):
        m = (n_added >= lo) & (n_added <= hi)
        bands[f"{lo}-{hi}" if hi < 999 else f"{lo}+"] = mean_ci(d[m]) if m.sum() > 1 else None
    ratios, d_ratio = np.array(ratios), np.array(d_ratio)
    ratio_bands = {}
    for lo, hi in ((0, .7), (.7, .85), (.85, .95), (.95, 1.05), (1.05, 99)):
        m = (ratios >= lo) & (ratios < hi)
        ratio_bands[f"{lo}-{hi}"] = mean_ci(d_ratio[m]) if m.sum() > 1 else None
    labelled_occ = sum(v for e, v in added_types.items() if label_of(e, labels))
    wa = [x["motion"][F_TRUE]["wrist_speed"] for x in a if (x["motion"].get(F_TRUE) or {}).get("wrist_speed")]
    wb = [y["motion"][F_TRUE]["wrist_speed"] for y in b if (y["motion"].get(F_TRUE) or {}).get("wrist_speed")]
    return dict(
        likelihood_r14b_minus_r10=mean_ci(d), by_added_entries=bands,
        regression=ols_ci(X, d, ["intercept", "per_added_function_word", "per_added_content_word",
                                 "per_added_multiword_entry", "per_official_entry_removed"]),
        added=dict(types=len(added_types), occurrences=int(sum(added_types.values())),
                   labelled_share=round(labelled_occ / sum(added_types.values()), 4),
                   top=added_types.most_common(25)),
        removed=dict(occurrences=int(sum(removed_types.values())), top=removed_types.most_common(15)),
        v2_spotting=dict(shared_labelled_words=shared_spot[0], shared_spotted_r10=round(shared_spot[1] / shared_spot[0], 4),
                         shared_spotted_r14b=round(shared_spot[2] / shared_spot[0], 4),
                         added_labelled_words=added_spot[0], added_spotted_r14b=round(added_spot[1] / max(added_spot[0], 1), 4)),
        shared_core_ratio=dict(median=round(float(np.median(ratios)), 4), mean=round(float(ratios.mean()), 4),
                               by_ratio=ratio_bands),
        wrist_speed_raw=dict(r10=round(float(np.mean(wa)), 4), r14b=round(float(np.mean(wb)), 4)))


def a5(a5_dir: Path) -> dict:
    rows = []
    ranks_by_entry = collections.defaultdict(list)
    extra_ranks = collections.defaultdict(list)
    for k in range(1, 9):
        top = load(a5_dir / f"draw{k}-attempt1-top10-shard0.json", A5[f"draw{k}-attempt1-top10-shard0.json"])["clips"]
        m0 = load(a5_dir / f"draw{k}-attempt1-margin0-shard0.json", A5[f"draw{k}-attempt1-margin0-shard0.json"])["clips"]
        cache = load(a5_dir / f"draw{k}-cache__attempt1__index.json", A5[f"draw{k}-cache__attempt1__index.json"])
        extra = load(a5_dir / f"draw{k}-extra__attempt1__index.json", A5[f"draw{k}-extra__attempt1__index.json"])
        for e in cache["entries"]:
            if e.get("ranks"):
                ranks_by_entry[e["entry"]] += e["ranks"]
        ex = {e["entry"]: e for e in extra["entries"]}
        for e in extra["entries"]:
            if e.get("ranks"):
                extra_ranks[e["entry"]] += e["ranks"]
        for i, (x, y) in enumerate(zip(m0, top)):
            if x["sign"] != y["sign"]:
                raise SystemExit(f"A5 draw {k}: clips differ")
            if F_PRED not in x["likelihood"] or F_PRED not in y["likelihood"]:
                continue
            add = list((collections.Counter(y["entries"]) - collections.Counter(x["entries"])).elements())
            lab = [e for e in add if e in ex and ex[e].get("ranks")]
            chosen = [ex[e]["ranks"][ex[e]["chosen"]["16"]["index"]] for e in lab]
            rows.append(dict(s=i, k=k, d=y["likelihood"][F_PRED][0] - x["likelihood"][F_PRED][0], n_added=len(add),
                             n_labelled=len(lab), n_recognised=int(sum(r <= GATE["top"] for r in chosen)),
                             n_unlabelled=len([e for e in add if e in ex and not ex[e].get("ranks")]),
                             has_not=int("not" in add)))
    s = np.array([r["s"] for r in rows])
    d = np.array([r["d"] for r in rows])
    us = np.unique(s)
    first = {u: rows[int(np.flatnonzero(s == u)[0])] for u in us}
    sd = np.array([d[s == u].mean() for u in us])
    sn = np.array([first[u]["n_added"] for u in us])
    bands = {}
    for lo, hi in ((0, 0), (1, 1), (2, 3), (4, 999)):
        m = (sn >= lo) & (sn <= hi)
        bands[f"{lo}-{hi}" if hi < 999 else f"{lo}+"] = mean_ci(sd[m]) if m.sum() > 1 else None
    has = sn > 0
    X = [[1, first[u]["n_unlabelled"], first[u]["n_labelled"], first[u]["has_not"]] for u in us[has]]
    reg = ols_ci(X, sd[has], ["intercept", "per_unlabelled_added_word", "per_labelled_added_word", "has_nt_to_not"])
    q = np.array([r["n_labelled"] > 0 for r in rows])
    nrec = np.array([r["n_recognised"] for r in rows], float)
    within = clustered_slope(centred(nrec[q], s[q]), centred(d[q], s[q]), s[q])
    alln = np.array([r["n_recognised"] == r["n_labelled"] for r in rows]) & q
    none = q & (nrec == 0)
    r5s = {e: r5(v) for e, v in ranks_by_entry.items()}
    vals = np.array(list(r5s.values()))
    return dict(
        likelihood_top10_minus_margin0=mean_ci(d), by_added_tokens=bands, sentence_regression=reg,
        within_sentence_per_recognised_added_word=within,
        recognised_all=dict(sentence_draws=int(alln.sum()), mean=round(float(d[alln].mean()), 4)),
        recognised_none=dict(sentence_draws=int(none.sum()), mean=round(float(d[none].mean()), 4)),
        r10_entries_r5=dict(entries=len(vals), quantiles={str(p): round(float(np.percentile(vals, p)), 3)
                                                         for p in (5, 10, 25, 50, 75, 90)},
                            share_at_least={str(t): round(float(np.mean(vals >= t)), 4) for t in (.125, .25, .5, .75)}),
        extra_entries_r5={e: round(r5(v), 4) for e, v in sorted(extra_ranks.items())})


def top30(phase_a: Path) -> dict:
    key = P + "comp-a__cache-a3-top30-nogains__index.json"
    out = {}
    for e in load(phase_a / key, PHASE_A[key])["entries"]:
        ranks = e.get("ranks") or []
        if not ranks:
            out[e["entry"]] = dict(label=None, gate="refused: G0 no label")
            continue
        k = e["chosen"]["16"]["index"]
        v = r5(ranks)
        g1, g2 = v >= GATE["v3d_r5"], ranks[k] <= GATE["chosen_rank"]
        out[e["entry"]] = dict(label=e.get("label"), v3d_r5=round(v, 4), chosen_rank=int(ranks[k]), G1=g1, G2=g2,
                               gate="refused" if not (g1 and g2) else "G1 and G2 pass; G3 and G4 need the gate job")
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--a5", required=True, type=Path)
    p.add_argument("--phase-a", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    labels = set(load(args.phase_a / "training-runs__sign-recognizer-v2__run.json",
                      PHASE_A["training-runs__sign-recognizer-v2__run.json"])["labels"])
    report = dict(kind="phase3-vocab-stored-reads", a1_r14b_vs_r10=a1(args.phase_a, labels), a5_top10_vs_margin0=a5(args.a5),
                  a3_top30_extra_gate=top30(args.phase_a), gate=GATE)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1)[:6000])


if __name__ == "__main__":
    main()
