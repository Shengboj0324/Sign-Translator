"""How much lexical data a releasable model needs. REPORT ONLY: text, gloss lists, manifests and the stored vocabulary-gate
measurement; no instrument is run, no state opened, nothing trained or decided. Feeds ``reports/research/data_needs_and_sources.md``.

**1. Coverage curves.** For each text set of ``clean_retrain_vocab.py`` (the meaning pack's natural and changed strata, How2Sign
c02/c04 train captions), every non-name content token (``content_words``; names go to fingerspelling and are counted apart) is keyed
by its lemma. A sign *inventory* is a set of English forms; a token is reachable when one of its lemma forms
(``vocab_miss_inventory.lemma_forms``) is in the inventory. Curves:
- ``ideal``: the N most frequent lemmas (ranked on How2Sign c02/c04 train, so the natural and changed strata are evaluated on a ranking
  they did not set; the in-sample curve is reported too). One sign per lemma: an upper bound that ignores both synonyms (one sign, many
  words) and polysemy (one word, many signs).
- one curve per cumulative inventory tier (official today, clean entries, clean held, then new sources in order of licence confidence,
  then research-only for reference): coverage reached with the tier's N most frequent reachable lemmas, and the tier's ceiling.
- targets: the N signs the ideal curve needs for 70/80/90% of non-name content tokens, and how many of those N each tier lacks.

**2. Gate statistics.** Vocabulary gate v1 (``round20/vocab-gate/gate.json``, pinned) measured v3d top-5 reliability R5 on 16 fresh
generated samples of 706 candidate entries (r14b-only, mostly Sem-Lex) and holds the stored R5 of 469 official entries (438 over 128
stored samples, 31 measured by the gate). G1 passes at R5 >= 0.5. Joined with each entry's training support in the r14b mix the
generator W14b was trained on (train clips and distinct performers per isolated corpus), it gives the pass rate by clips and by
signers per sign, overall and within corpus groups, plus a logistic fit. This is an association across entries, confounded by corpus
(studio ASLLVD/RIT vs webcam Sem-Lex), word frequency and recogniser label match; it is not a dose-response experiment.

Inputs: ``clean_retrain_vocab.py``'s (``--data-dir``, ``--cache-dir``; pinned files SHA-checked there) plus, in ``--data-dir``:
- ``popsign_v2_1_glosses.txt``: PopSign v2.1's 562 signs (signdata.cc.gatech.edu/data/popsign_v2_1/game/train/ directory names);
- ``studio_galt_catalog.csv``: StudioGaltMocap/sign-language-mocap-archive ``catalog/catalog.csv``.

    python scripts/data_needs_curve.py --cache-dir C --data-dir D --output-file reports/data_needs_curve.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import clean_retrain_vocab as C  # noqa: E402
import vocab_miss_inventory as V  # noqa: E402
from signtranslator.eval import content_words as CW  # noqa: E402
from signtranslator.generation.compositional import normalise  # noqa: E402

EXTRA = ("popsign_v2_1_glosses.txt", "studio_galt_catalog.csv")
TARGETS = (.5, .6, .7, .8, .9)
GRID = (50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 7500, 10000)
ISOLATED = ("asllvd-text-v1", "rit-text-r6", "wlasl-text-r6", "semlex-text-v2")
#: cumulative inventory tiers (name, sources added); order = licence confidence for a CC BY-NC-SA release
TIERS = (
    ("official today (r10 + 17 admitted)", ("official",)),
    ("clean entries (r10 entries with ASLLVD/RIT train clips)", ("clean_vocab",)),
    ("clean held (+ ASLLVD/RIT alternates, ASLLRP continuous>=2, ASLLRP Sign Bank, asl-signs/PopSign v1, 3D-LEX)",
     ("clean_vocab", *C.LADDER)),
    ("+ PopSign v2.1 (CC BY 4.0)", ("popsign v2.1",)),
    ("+ ASL Signbank videos (CC BY-NC-SA 4.0)", ("asl-signbank-ecv",)),
    ("+ Sem-Lex (CC BY-NC-SA 4.0)", ("sem-lex",)),
    ("+ Studio Galt mocap (CC0; Deaf review pending)", ("studio galt",)),
    ("reference: + WLASL, ASL Citizen (not releasable)", ("wlasl", "asl-citizen")),
)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# ---- inventories ----------------------------------------------------------------------------------------------------------------

def galt_forms(raw: bytes) -> frozenset:
    """English forms of Studio Galt's current dictionary motions (``group`` is the sign; alternates share it). The catalog marks every
    motion ``audited: no``."""
    out = set()
    for r in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        if r.get("status") != "current" or r.get("collection") != "Dictionary":
            continue
        # title-case English names ("Alaska"): build_concept_map.gloss_form would strip the lower-case tail as an ECV variant tag
        f = " ".join(normalise((r.get("group") or r.get("name") or "").replace("_", " ")))
        if f:
            out.add(f)
    return frozenset(out)


def popsign_forms(raw: bytes) -> frozenset:
    return frozenset(" ".join(normalise(x.strip().replace("_", " "))) for x in raw.decode().splitlines() if x.strip())


def inventories(d: Path, raw: dict, res: dict, clean_vocab: frozenset) -> dict:
    src = C.clean_sources(d)
    glosses = V.lexical_glosses(raw)
    inv = {k: v for k, v in src.items() if not k.startswith("_")}
    inv["official"] = frozenset(res["r10"]) | frozenset(res["admitted"])
    inv["clean_vocab"] = clean_vocab
    inv["popsign v2.1"] = popsign_forms((d / "popsign_v2_1_glosses.txt").read_bytes())
    inv["studio galt"] = galt_forms((d / "studio_galt_catalog.csv").read_bytes())
    for k in ("asl-signbank-ecv", "sem-lex", "wlasl", "asl-citizen"):
        inv[k] = glosses[k]
    return inv


def tier_sets(inv: dict) -> list[tuple[str, frozenset]]:
    """Cumulative tiers; the first two stand alone (official today, clean entries), the rest accumulate from 'clean held'."""
    out, acc = [], frozenset()
    for i, (name, keys) in enumerate(TIERS):
        s = frozenset().union(*(inv[k] for k in keys))
        if i < 2:
            out.append((name, s))
            continue
        acc = acc | s
        out.append((name, acc))
    return out


# ---- tokens and curves ----------------------------------------------------------------------------------------------------------

def tokens(texts, res, lexicon) -> list[dict]:
    """Content tokens (any selection gives the same tokens): lemma key, forms, class."""
    out = []
    for text in texts:
        rows = V.selection(text, res, V.BASE)
        for u in V.units(text, rows, lexicon):
            out.append(dict(key=u.get("lemma") or u["token"], forms=tuple(V.lemma_forms(u)), name=u["cls"] == "name",
                            cls=u["cls"]))
    return out


def ranking(toks) -> list[str]:
    c = collections.Counter(t["key"] for t in toks if not t["name"])
    return [k for k, _ in sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))]


def curve(toks, order: list[str], covered=None) -> dict:
    """Coverage of non-name content tokens by the first N keys of ``order`` (restricted to keys with a ``covered`` token when given).
    A key's tokens count only where the token itself is reachable (``covered``), so one key may count partly."""
    nn = [t for t in toks if not t["name"]]
    total = len(nn)
    per = collections.Counter()
    for t in nn:
        if covered is None or covered(t):
            per[t["key"]] += 1
    ranked = set(order)
    keys = [k for k in order if per[k]] + sorted(k for k in per if k not in ranked)
    cum, pts, out = 0, {}, []
    for i, k in enumerate(keys, 1):
        cum += per[k]
        out.append(cum)
    for n in GRID:
        if n <= len(out):
            pts[n] = round(100 * out[n - 1] / total, 2)
    need = {}
    for target in TARGETS:
        hit = next((i for i, c in enumerate(out, 1) if c >= target * total), None)
        need[f"{int(target * 100)}%"] = hit
    return dict(tokens=total, keys=len(keys), ceiling=round(100 * (out[-1] if out else 0) / total, 2), at_n=pts, signs_needed=need)


def reach_fn(s: frozenset):
    return lambda t: any(f in s for f in t["forms"])


def analyse_set(toks, order, tiers, inv) -> dict:
    nn = [t for t in toks if not t["name"]]
    names = sum(1 for t in toks if t["name"])
    out = dict(content_tokens=len(toks), name_tokens=names, name_share=round(100 * names / max(1, len(toks)), 2),
               non_name_tokens=len(nn), distinct_lemmas=len({t["key"] for t in nn}))
    out["ideal_ranked_on_h2s"] = curve(toks, order)
    out["ideal_in_sample"] = curve(toks, ranking(toks))
    out["tiers"] = {}
    for name, s in tiers:
        cv = curve(toks, order, reach_fn(s))
        cv["inventory_forms"] = len(s)
        out["tiers"][name] = cv
    # marginal value of each new source on top of 'clean held'
    base = tiers[2][1]
    rb = reach_fn(base)
    b = sum(1 for t in nn if rb(t))
    out["marginal_over_clean_held"] = {}
    for k in ("popsign v2.1", "asl-signbank-ecv", "sem-lex", "studio galt", "wlasl", "asl-citizen"):
        rk = reach_fn(base | inv[k])
        gain = collections.Counter(t["key"] for t in nn if rk(t) and not rb(t))
        out["marginal_over_clean_held"][k] = dict(points=round(100 * (sum(gain.values())) / len(nn), 2),
                                                  new_lemmas_used=len(gain), new_forms=len(inv[k] - base),
                                                  top=gain.most_common(15))
    # targets: of the ideal's top-N keys, how many no tier form reaches (a key counts as held if most of its tokens are reachable)
    out["target_gaps"] = {}
    ideal = out["ideal_ranked_on_h2s"]["signs_needed"]
    by_key = collections.defaultdict(list)
    for t in nn:
        by_key[t["key"]].append(t)
    ranked = set(order)
    keys_in_order = [k for k in order if k in by_key] + sorted(k for k in by_key if k not in ranked)
    for target, n in ideal.items():
        if n is None:
            continue
        top = keys_in_order[:n]
        row = {}
        for name, s in tiers:
            r = reach_fn(s)
            missing = [k for k in top if sum(r(t) for t in by_key[k]) * 2 < len(by_key[k])]
            row[name] = dict(missing=len(missing), held=n - len(missing), first_missing=missing[:25])
        out["target_gaps"][target] = dict(signs=n, by_tier=row)
    return out


# ---- gate statistics ------------------------------------------------------------------------------------------------------------

def support_table(manifest: dict) -> dict:
    """{entry: {clips, performers, by_corpus}} over the isolated corpora's train records (``training_vocabulary``'s entry rule)."""
    clips = collections.defaultdict(collections.Counter)
    perf = collections.defaultdict(set)
    for r in manifest["records"]:
        if r.get("partition") != "train" or r.get("corpus") not in ISOLATED or not r.get("text"):
            continue
        e = " ".join(normalise(r["text"]))
        if not e:
            continue
        clips[e][r["corpus"]] += 1
        perf[e].add(r.get("performer_sha256") or f"unknown:{r['corpus']}:{r.get('sign')}")
    return {e: dict(clips=sum(c.values()), performers=len(perf[e]), by_corpus=dict(c)) for e, c in clips.items()}


def group_of(by_corpus: dict) -> str:
    keys = set(by_corpus)
    if keys & {"asllvd-text-v1", "rit-text-r6"}:
        return "studio (has ASLLVD/RIT)"
    if keys == {"semlex-text-v2"}:
        return "Sem-Lex only"
    if keys == {"wlasl-text-r6"}:
        return "WLASL only"
    return "Sem-Lex + WLASL"


def gate_rows(gate: dict, support: dict) -> list[dict]:
    rows = []
    for e, v in gate["targets"].items():
        s = support.get(e)
        rows.append(dict(entry=e, kind="official", r5=v["r5"], g1=bool(v["passes"]), admitted=None, samples=128 if v["source"] == "stored"
                         else 16, clips=s["clips"] if s else 0, performers=s["performers"] if s else 0,
                         group=group_of(s["by_corpus"]) if s else "no isolated support"))
    for e, v in gate["candidates"].items():
        s = support.get(e)
        rows.append(dict(entry=e, kind="candidate", r5=v["v3d_r5"], g1=bool(v["checks"]["G1_v3d_reliability"]), admitted=bool(v["admitted"]),
                         samples=16, clips=s["clips"] if s else 0, performers=s["performers"] if s else 0,
                         group=group_of(s["by_corpus"]) if s else "no isolated support"))
    return rows


BINS = ((0, 0), (1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 63), (64, 10 ** 9))


def binned(rows, field: str) -> list[dict]:
    out = []
    for lo, hi in BINS:
        sel = [r for r in rows if lo <= r[field] <= hi]
        if not sel:
            continue
        r5 = sorted(r["r5"] for r in sel if r["r5"] is not None) or [float("nan")]
        out.append(dict(bin=f"{lo}" if lo == hi else (f"{lo}+" if hi > 10 ** 8 else f"{lo}-{hi}"), entries=len(sel),
                        g1_pass=round(sum(r["g1"] for r in sel) / len(sel), 3), r5_median=round(r5[len(r5) // 2], 3),
                        wilson95=wilson(sum(r["g1"] for r in sel), len(sel))))
    return out


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0., 1.]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0., c - h), 3), round(min(1., c + h), 3)]


def logistic(X: list[list[float]], y: list[int], iters: int = 50, ridge: float = 1e-6) -> dict:
    """Plain IRLS logistic regression with an intercept; returns coefficients and Wald 95% intervals."""
    import numpy as np
    A = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
    t = np.asarray(y, dtype=float)
    w = np.zeros(A.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A @ w))
        W = p * (1 - p) + 1e-9
        H = A.T @ (A * W[:, None]) + ridge * np.eye(A.shape[1])
        step = np.linalg.solve(H, A.T @ (t - p))
        w = w + step
        if np.max(np.abs(step)) < 1e-8:
            break
    p = 1 / (1 + np.exp(-A @ w))
    cov = np.linalg.inv(A.T @ (A * (p * (1 - p))[:, None]) + ridge * np.eye(A.shape[1]))
    se = np.sqrt(np.diag(cov))
    return dict(coef=[round(float(x), 4) for x in w], ci95=[[round(float(a - 1.96 * s), 4), round(float(a + 1.96 * s), 4)]
                                                           for a, s in zip(w, se)], n=len(y))


def predict(fit: dict, x: list[float]) -> float:
    z = fit["coef"][0] + sum(c * v for c, v in zip(fit["coef"][1:], x))
    return round(1 / (1 + math.exp(-z)), 3)


def gate_analysis(gate: dict, support: dict) -> dict:
    rows = gate_rows(gate, support)
    out = dict(rows=len(rows), note="association across entries; confounded by corpus, frequency and label match; not a dose-response test")
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["kind"], r["group"])].append(r)
    out["by_group"] = {" | ".join(k): dict(entries=len(v), g1_pass=round(sum(r["g1"] for r in v) / len(v), 3),
                                          wilson95=wilson(sum(r["g1"] for r in v), len(v)),
                                          clips_median=sorted(r["clips"] for r in v)[len(v) // 2],
                                          performers_median=sorted(r["performers"] for r in v)[len(v) // 2])
                       for k, v in sorted(groups.items())}
    sup = [r for r in rows if r["clips"] > 0]
    out["binned_by_clips"] = {"all": binned(sup, "clips")}
    out["binned_by_performers"] = {"all": binned(sup, "performers")}
    for g in ("studio (has ASLLVD/RIT)", "Sem-Lex only"):
        sel = [r for r in sup if r["group"] == g]
        out["binned_by_clips"][g] = binned(sel, "clips")
        out["binned_by_performers"][g] = binned(sel, "performers")
    # logistic fits: G1 pass on log2 clips / log2 performers, with and without the studio indicator
    lc = [math.log2(r["clips"]) for r in sup]
    lp = [math.log2(max(1, r["performers"])) for r in sup]
    studio = [1. if r["group"].startswith("studio") else 0. for r in sup]
    y = [int(r["g1"]) for r in sup]
    fits = dict(
        clips=logistic([[a] for a in lc], y),
        performers=logistic([[a] for a in lp], y),
        performers_studio=logistic([[a, s] for a, s in zip(lp, studio)], y),
        clips_performers_studio=logistic([[a, b, s] for a, b, s in zip(lc, lp, studio)], y))
    within = {}
    for g in ("studio (has ASLLVD/RIT)", "Sem-Lex only"):
        sel = [r for r in sup if r["group"] == g]
        within[g] = dict(performers=logistic([[math.log2(max(1, r["performers"]))] for r in sel], [int(r["g1"]) for r in sel]),
                         clips=logistic([[math.log2(r["clips"])] for r in sel], [int(r["g1"]) for r in sel]))
    fits["within_group"] = within
    out["logistic_g1"] = fits
    grid = (1, 2, 4, 8, 16, 32, 64)
    out["predicted_g1_by_performers"] = {
        "studio": {n: predict(fits["performers_studio"], [math.log2(n), 1.]) for n in grid},
        "webcam (Sem-Lex-like)": {n: predict(fits["performers_studio"], [math.log2(n), 0.]) for n in grid},
        "studio, within-group fit": {n: predict(within["studio (has ASLLVD/RIT)"]["performers"], [math.log2(n)]) for n in grid},
        "Sem-Lex, within-group fit": {n: predict(within["Sem-Lex only"]["performers"], [math.log2(n)]) for n in grid}}
    out["candidates_full_admission"] = dict(admitted=sum(1 for r in rows if r["admitted"]), measured=sum(1 for r in rows if r["kind"] == "candidate"))
    return out


def performers_by_entry(manifest: dict, corpora: tuple) -> dict:
    """{entry: distinct train performers} over ``corpora``' train records."""
    perf = collections.defaultdict(set)
    for r in manifest["records"]:
        if r.get("partition") == "train" and r.get("corpus") in corpora and r.get("text"):
            e = " ".join(normalise(r["text"]))
            if e:
                perf[e].add(r.get("performer_sha256") or f"unknown:{r.get('sign')}")
    return {e: len(v) for e, v in perf.items()}


def projected_passes(toks, order, sources: dict, fits: dict, targets: dict) -> dict:
    """For the ideal curve's top-N lemmas at each target: how many have a training source, by performers per sign, and the expected
    number passing G1 under the gate fits (``sources``: name -> ({entry: performers}, fit name)); a lemma takes its best source."""
    nn = [t for t in toks if not t["name"]]
    forms = collections.defaultdict(set)
    for t in nn:
        forms[t["key"]].update(t["forms"])
    ranked = set(order)
    keys = [k for k in order if k in forms] + sorted(k for k in forms if k not in ranked)
    out = {}
    for target, n in targets.items():
        if n is None:
            continue
        rows = collections.Counter()
        expected, short8, short16 = 0., 0, 0
        for k in keys[:n]:
            best_p, best_perf = 0., 0
            for name, (perf, fit) in sources.items():
                m = max((perf.get(f, 0) for f in forms[k]), default=0)
                if m:
                    p = predict(fits[fit], [math.log2(m)])
                    if p > best_p:
                        best_p, best_perf = p, m
            expected += best_p
            short8 += max(0, 8 - best_perf)
            short16 += max(0, 16 - best_perf)
            rows["0" if best_perf == 0 else "1" if best_perf == 1 else "2-3" if best_perf < 4 else "4-7" if best_perf < 8 else "8+"] += 1
        out[target] = dict(signs=n, performers_per_sign=dict(rows), expected_g1_pass=round(expected, 1),
                           expected_share=round(expected / n, 3), new_signer_takes_to_8=short8, new_signer_takes_to_16=short16)
    return out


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
    m10, m14 = json.loads(raw["r10.json"]), json.loads(raw["r14b.json"])
    support10 = C.entry_support(m10)
    clean_vocab = frozenset(e for e, s in support10.items() if any(s[k] for k in C.CLEAN_CORPORA))
    inv = inventories(d, raw, res, clean_vocab)
    tiers = tier_sets(inv)
    sets = {s: [by_id[x["id"]]["text"] for x in entries["sentences"] if x["stratum"] == s] for s in V.STRATA}
    sets["how2sign c02/c04 train"] = V.h2s_texts(raw)
    if a.limit:
        sets = {k: v[:a.limit] for k, v in sets.items()}
    toks = {k: tokens(v, res, lexicon) for k, v in sets.items()}
    order = ranking(toks["how2sign c02/c04 train"])
    extra = {n: sha((d / n).read_bytes()) for n in (*C.EXTRA, *EXTRA)}
    out = dict(kind="data-needs-curve", note="report only: text, gloss lists, manifests and a stored gate measurement; decides nothing",
               inputs=shas, extra_inputs=extra, inventory_sizes={k: len(v) for k, v in sorted(inv.items())},
               tiers=[n for n, _ in tiers], sets={})
    for n, t in toks.items():
        out["sets"][n] = dict(sentences=len(sets[n]), **analyse_set(t, order, tiers, inv))
        print(n, json.dumps(out["sets"][n]["ideal_ranked_on_h2s"]["signs_needed"]), flush=True)
    out["gate"] = gate_analysis(json.loads(raw["gate1.json"]), support_table(m14))
    within = out["gate"]["logistic_g1"]["within_group"]
    fits = {"studio": within["studio (has ASLLVD/RIT)"]["performers"], "webcam": within["Sem-Lex only"]["performers"]}
    clean_perf = performers_by_entry(m10, C.CLEAN_CORPORA)
    semlex_perf = performers_by_entry(m14, ("semlex-text-v2",))
    scenarios = {"clean ASLLVD/RIT clips (studio fit)": {"asllvd/rit": (clean_perf, "studio")},
                 "+ Sem-Lex clips (webcam fit)": {"asllvd/rit": (clean_perf, "studio"), "sem-lex": (semlex_perf, "webcam")}}
    out["projection"] = dict(note="expected G1 passes among the ideal curve's top-N lemmas, from the across-entry gate fits; a projection, "
                                  "not a measurement", fits=fits,
                             sets={n: {sc: projected_passes(t, order, srcs, fits, out["sets"][n]["ideal_ranked_on_h2s"]["signs_needed"])
                                       for sc, srcs in scenarios.items()} for n, t in toks.items()})
    Path(a.output_file).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
