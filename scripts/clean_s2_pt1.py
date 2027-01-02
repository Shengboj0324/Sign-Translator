"""Clean retrain stage 2, pre-test PT1 (``reports/clean_retrain_s2_prep_bars.md``): are T-c′'s codes as learnable as d2's?

Report only; trains nothing; no instrument. Reads round10's ASLLVD and RIT train records (the clean prior's word clips),
served as the prior serves them (``TextMotionDataset``: 24 fps, conformed to How2Sign's layout, ``max_seconds`` 20),
and encodes each clip, batch 1, with T-c′ and with d2 (EMA weights, eval).

- ``encode``: per clip and tokenizer, the stage-1 codes of every part (stage-major codes, j = q·P + p, so stage 1 is
  j < P) at the valid token steps, and (for PT8 (ii)) the face velocity RMS and blink event rate of the pre-gain round
  trip (``tokenizer_recognisability_check.round_trip``), measured on the source clip's own face / blink validity, and
  of the real clip. Writes an ``.npz`` of codes and a JSON of activity rows (scratch).
- ``analyse``: per part, the stage-1 unigram perplexity exp(H) and the bigram conditional entropy H(c_t | c_t-1)
  within clips (plug-in, nats); the leave-one-out nearest-neighbour entry accuracy (bars file PT1): distance = the mean
  over the manual parts (body, left_hand, right_hand) of Levenshtein / longer length; queries = clips whose entry has at
  least 2 clips; candidates = every other clip; fractional credit over all candidates tied at the minimum. All parts of a
  clip share its token steps, so the distance is (sum of the parts' Levenshtein) / (parts x longer length) and ties are
  compared exactly in integers. The permutation control (entry labels permuted across clips, seed 0) reuses the stored
  tie sets. Secondary: the same over all four parts.

The nearest-neighbour search is a small C kernel (compiled at run time with the system ``cc``; ``levenshtein`` below is
its Python reference, tested against it).
"""
from __future__ import annotations

import argparse
import collections
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

R10_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round10-mixed-v1/manifest.json"
R10_SHA = "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"
TOKENIZERS = {
    "Tc_prime": ("training-runs/tokens-rvq-clean-s1b-d2c/checkpoints/step-00002000.pt",
                 "1e0b9e6b243ebacd49d52ebf882270606a27a1094341246613b368097a326f94"),
    "d2": ("training-runs/tokens-rvq-d0b-r3d-d2/checkpoints/step-00005000.pt",
           "021ee00a777261f915c2738efb671115c71eaf790f953ffc791931761dda08de"),
}
CORPORA = ("asllvd-text-v1", "rit-text-r6")
HOW2SIGN = "how2sign-two-view-text-v1"
FPS = 24.
MANUAL = ("body", "left_hand", "right_hand")
ALL_PARTS = ("body", "left_hand", "right_hand", "face")
MAX_TIES = 1024
BAR_MARGIN = .05
VALIDITY_DROP = .10


# ---- Levenshtein: reference and the C kernel ---------------------------------------------------------------------

def levenshtein(a, b) -> int:
    """Plain O(nm) edit distance (unit insert, delete, substitute)."""
    a, b = list(a), list(b)
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


C_SOURCE = r"""
#include <stdint.h>
#include <stdlib.h>
static int lev(const int32_t *a, int la, const int32_t *b, int lb, int *row) {
    for (int j = 0; j <= lb; j++) row[j] = j;
    for (int i = 1; i <= la; i++) {
        int diag = row[0]; row[0] = i; int ai = a[i - 1];
        for (int j = 1; j <= lb; j++) {
            int up = row[j];
            int v = diag + (ai != b[j - 1]);
            if (up + 1 < v) v = up + 1;
            if (row[j - 1] + 1 < v) v = row[j - 1] + 1;
            row[j] = v; diag = up;
        }
    }
    return row[lb];
}
int lev_one(const int32_t *a, int la, const int32_t *b, int lb) {
    int *row = (int *)malloc(sizeof(int) * (lb + 1)); int v = lev(a, la, b, lb, row); free(row); return v;
}
/* data: P parts, each the clips' sequences concatenated; off[n+1] offsets (shared by all parts).
   For each query q (clip qi = queries[q]) and each set s (0: parts [0, p_small), 1: parts [0, P)):
   the minimum over candidates j != qi of sum_lev / (parts_s * max(len)), its tied candidates (count, same-entry count,
   and up to max_ties stored indices). */
int nn_search(int n, int P, int p_small, const int32_t *data, const int64_t *off, const int32_t *entry,
              int nq, const int32_t *queries, int max_ties,
              int64_t *best_num, int64_t *best_den, int32_t *tie_count, int32_t *tie_same, int32_t *ties) {
    int maxlen = 0;
    for (int i = 0; i < n; i++) { int l = (int)(off[i + 1] - off[i]); if (l > maxlen) maxlen = l; }
    int *row = (int *)malloc(sizeof(int) * (maxlen + 1));
    int64_t total = off[n];
    for (int q = 0; q < nq; q++) {
        int qi = queries[q]; int la = (int)(off[qi + 1] - off[qi]);
        for (int s = 0; s < 2; s++) { best_num[2*q+s] = -1; best_den[2*q+s] = 1; tie_count[2*q+s] = 0; tie_same[2*q+s] = 0; }
        for (int j = 0; j < n; j++) {
            if (j == qi) continue;
            int lb = (int)(off[j + 1] - off[j]); int L = la > lb ? la : lb; int diff = la > lb ? la - lb : lb - la;
            int64_t partial = 0; int need_full = 0;
            /* prune: each part's distance is at least |la - lb| */
            for (int s = 0; s < 2; s++) {
                int ps = s == 0 ? p_small : P;
                int64_t den = (int64_t)ps * L, lower = (int64_t)ps * diff;
                if (best_num[2*q+s] < 0 || lower * best_den[2*q+s] <= best_num[2*q+s] * den) need_full = 1;
            }
            if (!need_full) continue;
            int64_t sums[2];
            for (int p = 0; p < P; p++) {
                if (p == p_small) sums[0] = partial;
                partial += lev(data + p * total + off[qi], la, data + p * total + off[j], lb, row);
            }
            if (p_small == P) sums[0] = partial;
            sums[1] = partial;
            for (int s = 0; s < 2; s++) {
                int ps = s == 0 ? p_small : P;
                int64_t num = sums[s], den = (int64_t)ps * L;
                int64_t *bn = &best_num[2*q+s], *bd = &best_den[2*q+s];
                int64_t lhs = num * (*bd), rhs = (*bn) * den;
                if (*bn < 0 || lhs < rhs) {
                    *bn = num; *bd = den; tie_count[2*q+s] = 0; tie_same[2*q+s] = 0;
                }
                if (*bn == num && *bd == den ? 1 : (num * (*bd) == (*bn) * den)) {
                    int t = tie_count[2*q+s];
                    if (t < max_ties) ties[((int64_t)2*q+s) * max_ties + t] = j;
                    tie_count[2*q+s] = t + 1;
                    if (entry[j] == entry[qi]) tie_same[2*q+s]++;
                }
            }
        }
    }
    free(row);
    return 0;
}
"""


def kernel(build_dir: str | None = None):
    """The compiled C kernel (ctypes), built once per source hash."""
    build = Path(build_dir or tempfile.gettempdir()) / "clean_s2_pt1_kernel"
    build.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha256(C_SOURCE.encode()).hexdigest()[:16]
    lib = build / f"nn_{tag}.so"
    if not lib.exists():
        src = build / f"nn_{tag}.c"
        src.write_text(C_SOURCE)
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(lib), str(src)], check=True)
    so = ctypes.CDLL(str(lib))
    so.lev_one.restype = ctypes.c_int
    so.nn_search.restype = ctypes.c_int
    return so


def _ptr(array, ctype):
    return array.ctypes.data_as(ctypes.POINTER(ctype))


def lev_c(so, a, b) -> int:
    a = np.ascontiguousarray(a, np.int32); b = np.ascontiguousarray(b, np.int32)
    return int(so.lev_one(_ptr(a, ctypes.c_int32), len(a), _ptr(b, ctypes.c_int32), len(b)))


def nearest(so, sequences: list[np.ndarray], entries: list[int], queries: list[int], p_small: int,
            max_ties: int = MAX_TIES) -> dict:
    """The kernel's search. ``sequences``: per clip a (len, P) int array (parts in order; the first ``p_small`` are the
    primary set). Returns per query and set (0: the first p_small parts, 1: all P): best (num, den), tie counts, same-entry
    tie counts and stored tie indices."""
    n = len(sequences)
    P = sequences[0].shape[1]
    lengths = np.array([len(s) for s in sequences], np.int64)
    if (lengths == 0).any():
        raise ValueError("a clip with no token steps")
    off = np.zeros(n + 1, np.int64); off[1:] = np.cumsum(lengths)
    data = np.ascontiguousarray(np.concatenate([np.concatenate([s[:, p] for s in sequences]) for p in range(P)])
                                .astype(np.int32))
    entry = np.ascontiguousarray(entries, np.int32)
    q = np.ascontiguousarray(queries, np.int32)
    nq = len(q)
    best_num = np.zeros(2 * nq, np.int64); best_den = np.zeros(2 * nq, np.int64)
    tie_count = np.zeros(2 * nq, np.int32); tie_same = np.zeros(2 * nq, np.int32)
    ties = np.full(2 * nq * max_ties, -1, np.int32)
    so.nn_search(ctypes.c_int(n), ctypes.c_int(P), ctypes.c_int(p_small), _ptr(data, ctypes.c_int32),
                 _ptr(off, ctypes.c_int64), _ptr(entry, ctypes.c_int32), ctypes.c_int(nq), _ptr(q, ctypes.c_int32),
                 ctypes.c_int(max_ties), _ptr(best_num, ctypes.c_int64), _ptr(best_den, ctypes.c_int64),
                 _ptr(tie_count, ctypes.c_int32), _ptr(tie_same, ctypes.c_int32), _ptr(ties, ctypes.c_int32))
    return dict(best_num=best_num.reshape(nq, 2), best_den=best_den.reshape(nq, 2),
                tie_count=tie_count.reshape(nq, 2), tie_same=tie_same.reshape(nq, 2),
                ties=ties.reshape(nq, 2, max_ties))


def nearest_reference(sequences, entries, queries, p_small) -> dict:
    """The kernel's result by plain Python (tests): per query and set, (min distance as a fraction, tie list, same)."""
    from fractions import Fraction
    out = []
    for qi in queries:
        row = []
        for ps in (p_small, sequences[0].shape[1]):
            best, tied = None, []
            for j in range(len(sequences)):
                if j == qi:
                    continue
                L = max(len(sequences[qi]), len(sequences[j]))
                d = Fraction(sum(levenshtein(sequences[qi][:, p], sequences[j][:, p]) for p in range(ps)), ps * L)
                if best is None or d < best:
                    best, tied = d, [j]
                elif d == best:
                    tied.append(j)
            row.append(dict(best=best, ties=tied, same=sum(entries[j] == entries[qi] for j in tied)))
        out.append(row)
    return out


def accuracy_from(result: dict, set_index: int, rows=None) -> float:
    """Mean over the searched queries (or the query rows ``rows`` of them) of (same-entry ties / ties)."""
    tc, ts = result["tie_count"][:, set_index], result["tie_same"][:, set_index]
    if rows is not None:
        tc, ts = tc[rows], ts[rows]
    return float(np.mean(ts / tc))


def permuted_accuracy(result: dict, queries, entries, set_index: int, seed: int = 0) -> dict:
    """The accuracy with the entry labels permuted across clips (same multiset, so the same queries qualify), from the
    stored tie sets; ``overflow``: queries whose tie set exceeded the storage (left out, counted)."""
    rng = np.random.default_rng(seed)
    perm = np.asarray(entries)[rng.permutation(len(entries))]
    counts = collections.Counter(perm.tolist())
    q_index = {int(q): k for k, q in enumerate(queries)}
    credit, overflow, used = [], 0, 0          # overflow: tie sets beyond the storage (left out, counted)
    for qi in range(len(entries)):
        if counts[perm[qi]] < 2:
            continue
        k = q_index.get(qi)
        if k is None:
            raise ValueError("the permutation control needs every clip searched (queries = all clips)")
        t = int(result["tie_count"][k, set_index])
        if t > result["ties"].shape[2]:
            overflow += 1
            continue
        tied = result["ties"][k, set_index, :t]
        credit.append(float(np.mean(perm[tied] == perm[qi])))
        used += 1
    return dict(accuracy=float(np.mean(credit)), queries=used, not_scored=overflow)


def code_statistics(sequences: list[np.ndarray], codebook: int) -> dict:
    """Per part column: unigram perplexity exp(H) and bigram conditional entropy H(c_t | c_t-1), nats (plug-in)."""
    P = sequences[0].shape[1]
    out = {}
    for p in range(P):
        uni = np.zeros(codebook)
        big = np.zeros((codebook, codebook))
        for s in sequences:
            c = s[:, p]
            np.add.at(uni, c, 1)
            if len(c) > 1:
                np.add.at(big, (c[:-1], c[1:]), 1)
        pu = uni / uni.sum()
        h = float(-(pu[pu > 0] * np.log(pu[pu > 0])).sum())
        joint = big / big.sum()
        prev = joint.sum(1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            cond = np.where(joint > 0, joint * np.log(np.where(joint > 0, joint / prev, 1.)), 0.)
        out[p] = dict(unigram_entropy=round(h, 4), perplexity=round(math.exp(h), 2),
                      bigram_conditional_entropy=round(float(-cond.sum()), 4), used_codes=int((uni > 0).sum()),
                      tokens=int(uni.sum()))
    return out


def entry_of(text: str) -> str:
    from signtranslator.generation.compositional import normalise
    return " ".join(normalise(text or ""))


# ---- encode -------------------------------------------------------------------------------------------------------

def load_records(path: str) -> tuple[dict, list[dict]]:
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != R10_SHA:
        raise SystemExit("the round10 manifest copy does not match its SHA-256")
    manifest = json.loads(raw)
    from signtranslator.data_engineering.corpus_manifest import usable_channels
    records = [r for r in manifest["records"] if r.get("corpus") in CORPORA and r.get("partition") == "train"
               and r.get("text") and usable_channels(r, "continuous")]
    return manifest, records


def run_encode(args) -> int:
    import torch
    torch.set_num_threads(1)
    from concurrent.futures import ThreadPoolExecutor
    from signtranslator.data.text_motion_dataset import R2Store, TextMotionDataset
    from signtranslator.data.multichannel import collate_multichannel
    from signtranslator.data_engineering.corpus_manifest import ContentCache, load_sample
    from signtranslator.generation.text_to_motion import diffusion_targets
    from signtranslator.eval.nonmanual_activity import state_activity
    import diagnose_tokenizer as dt
    from tokenizer_recognisability_check import round_trip
    store = R2Store(os.environ)
    manifest, records = load_records(args.manifest_file)
    cache = ContentCache(Path(args.cache_dir), int(args.cache_bytes))
    # the clean prior's layout template: the first How2Sign c02 train record (the trainer's layout_template on the
    # clean mix, which holds no c04 train record)
    template_record = next(r for r in manifest["records"] if r.get("corpus") == HOW2SIGN and r.get("partition") == "train"
                           and r.get("signer_component") == "c02")
    template = load_sample(template_record, "continuous", cache=cache, fetch=store.get)
    sub = dict(manifest, records=records)
    data = TextMotionDataset(sub, partition="train", cache=cache, fetch=store.get, max_seconds=20., fps=FPS,
                             template=template)
    if args.limit:
        data.records = data.records[:args.limit]
    models = {}
    for name, (key, sha) in TOKENIZERS.items():
        payload = store.get(key)
        if hashlib.sha256(payload).hexdigest() != sha:
            raise SystemExit(f"{name}: checkpoint SHA-256 differs")
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "k.pt"; p.write_bytes(payload)

            class Local:
                def get(self, _key):
                    return p.read_bytes()
            model, saved = dt.load_tokenizer(Local(), key)
        models[name] = model
        print(name, "parts", [part for part, _ in model.parts], "stages", model.config.stages, "step", model.config.step,
              flush=True)
    names = [part for part, _ in models["d2"].parts]
    if any([part for part, _ in m.parts] != names for m in models.values()) or tuple(names) != ALL_PARTS:
        raise SystemExit(f"unexpected part layout: {names}")
    pool = ThreadPoolExecutor(8)

    def prefetch(k):
        r = data.records[k]
        cache.get(r["continuous"]["state_key"], r["continuous"]["state_sha256"], store.get)
    pending = {}
    codes = {name: [] for name in models}
    rows, started = [], time.time()
    P = len(names)
    for k in range(len(data)):
        for ahead in range(k, min(k + 48, len(data))):
            if ahead not in pending:
                pending[ahead] = pool.submit(prefetch, ahead)
        pending.pop(k).result()
        text, state = data[k]
        r = data.records[k]
        batch = collate_multichannel([state])
        face_valid, blink_valid = state.channels["face"].valid, state.channels["blink"].valid
        row = dict(sign=r["sign"], corpus=r["corpus"], entry=entry_of(text), frames=len(state.timestamps),
                   real=state_activity(state, FPS))
        for name, model in models.items():
            with torch.no_grad():
                unit = diffusion_targets(model.config.motion, batch)
                latents = model.encode(unit)
                _, c, _ = model.quantize(latents)
                valid = model.token_valid(batch.frame_valid)[0].numpy()
                stage1 = c[0, :, :P].numpy()[valid].astype(np.int16)
                trip = round_trip(model, model.config.motion, state, FPS)
            codes[name].append(stage1)
            row[name] = state_activity(trip, FPS, face_valid=face_valid, blink_valid=blink_valid)
        rows.append(row)
        if (k + 1) % 500 == 0:
            print(f"{k + 1}/{len(data)} clips, {time.time() - started:.0f} s, cache {cache.size() / 1e6:.0f} MB", flush=True)
    pool.shutdown()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(c) for c in codes["d2"]])
    np.savez_compressed(out / "codes.npz", lengths=lengths,
                        **{name: np.concatenate(v) for name, v in codes.items()})
    (out / "rows.json").write_text(json.dumps(dict(parts=names, template=template_record["sign"], rows=rows,
                                                   seconds=round(time.time() - started, 1))))
    print(json.dumps(dict(clips=len(rows), seconds=round(time.time() - started, 1))), flush=True)
    return 0


# ---- analyse ------------------------------------------------------------------------------------------------------

def decide(acc_tc: float, acc_d2: float, control_drop_d2: float) -> dict:
    """The bar: void unless d2's accuracy falls by at least 0.10 under permuted labels; pass iff acc(T-c′) >= acc(d2) - 0.05."""
    valid = control_drop_d2 >= VALIDITY_DROP
    passes = valid and acc_tc >= acc_d2 - BAR_MARGIN
    return dict(valid=bool(valid), passes=bool(passes), margin=round(acc_tc - acc_d2, 4),
                rule="void unless d2's permuted-label accuracy drop >= 0.10; pass iff accuracy(T-c') >= accuracy(d2) - 0.05")


VALIDITY_RATIO = 10.                    # round 2 (reports/clean_retrain_s2_rule_bars.md, d2aa3fb): relative to chance
VALIDITY_P = 1e-3
ABOVE_CHANCE_SHARE = .5


def binomial_upper_p(successes: int, trials: int, rate: float) -> float:
    """One-sided exact binomial P(X >= successes | trials, rate)."""
    from scipy import stats
    return float(stats.binom.sf(successes - 1, trials, rate))


def decide_round2(acc_tc: float, perm_tc: float, acc_d2: float, perm_d2: float, queries: int) -> dict:
    """Round 2's bar: valid iff d2's accuracy is >= 10 x its permuted-label accuracy and above it at one-sided exact binomial
    p < 0.001 (d2's correct queries against the permuted rate); pass iff valid, acc(T-c') >= acc(d2) - 0.05 (plan C0,
    unchanged) and acc(T-c') - perm(T-c') >= 0.5 x (acc(d2) - perm(d2)) (added, a tightening)."""
    ratio = acc_d2 / perm_d2 if perm_d2 > 0 else float("inf")
    p = binomial_upper_p(int(round(acc_d2 * queries)), queries, max(perm_d2, 1. / queries))
    valid = ratio >= VALIDITY_RATIO and p < VALIDITY_P
    c0 = acc_tc >= acc_d2 - BAR_MARGIN
    share = (acc_tc - perm_tc) / (acc_d2 - perm_d2) if acc_d2 > perm_d2 else float("-inf")
    return dict(valid=bool(valid), ratio_to_chance=round(ratio, 2), binomial_p=p, c0=bool(c0), above_chance_share=round(share, 4),
                passes=bool(valid and c0 and share >= ABOVE_CHANCE_SHARE), margin=round(acc_tc - acc_d2, 4),
                rule="valid iff acc(d2) >= 10 x perm(d2) and binomial p < 0.001; pass iff valid, acc(T-c') >= acc(d2) - 0.05 and "
                     "(acc(T-c') - perm(T-c')) >= 0.5 x (acc(d2) - perm(d2))")


def run_analyse(args) -> int:
    src = Path(args.out_dir)
    meta = json.loads((src / "rows.json").read_text())
    z = np.load(src / "codes.npz")
    lengths = z["lengths"]
    bounds = np.concatenate([[0], np.cumsum(lengths)])
    rows = meta["rows"]
    entries_text = [r["entry"] for r in rows]
    ids = {e: k for k, e in enumerate(sorted(set(entries_text)))}
    entries = [ids[e] for e in entries_text]
    counts = collections.Counter(entries)
    queries = [i for i, e in enumerate(entries) if counts[e] >= 2]
    searched = list(range(len(entries)))            # every clip is searched, so the permuted control has all its queries
    so = kernel(args.build_dir)
    report = dict(kind="clean-retrain-s2-pt1", bars=None,
                  manifest=dict(key=R10_KEY, sha256=R10_SHA), tokenizers={k: dict(key=v[0], sha256=v[1]) for k, v in TOKENIZERS.items()},
                  clips=len(rows), by_corpus=dict(collections.Counter(r["corpus"] for r in rows)), entries=len(ids),
                  entries_with_2_plus_clips=sum(1 for v in counts.values() if v >= 2), queries=len(queries),
                  token_steps=dict(mean=round(float(lengths.mean()), 2), median=float(np.median(lengths)), max=int(lengths.max())),
                  template=meta["template"], parts=meta["parts"], stage1_statistics={}, nn={})
    started = time.time()
    for name in TOKENIZERS:
        flat = z[name].astype(np.int32)
        seqs = [flat[bounds[i]:bounds[i + 1]] for i in range(len(rows))]
        report["stage1_statistics"][name] = {meta["parts"][p]: v for p, v in code_statistics(seqs, 512).items()}
        t0 = time.time()
        res = nearest(so, seqs, entries, searched, p_small=len(MANUAL))
        acc3, acc4 = accuracy_from(res, 0, queries), accuracy_from(res, 1, queries)
        perm3, perm4 = permuted_accuracy(res, searched, entries, 0), permuted_accuracy(res, searched, entries, 1)
        report["nn"][name] = dict(accuracy_manual=round(acc3, 4), accuracy_all_parts=round(acc4, 4),
                                  permuted_manual=perm3, permuted_all_parts=perm4,
                                  ties_mean_manual=round(float(res["tie_count"][queries, 0].mean()), 3),
                                  ties_max_manual=int(res["tie_count"][:, 0].max()),
                                  ties_over_storage=int((res["tie_count"] > MAX_TIES).sum()),
                                  by_corpus={c: (round(accuracy_from(res, 0, [q for q in queries if rows[q]["corpus"] == c]), 4)
                                                 if any(rows[q]["corpus"] == c for q in queries) else None)
                                             for c in CORPORA},
                                  seconds=round(time.time() - t0, 1))
        print(name, json.dumps(report["nn"][name]), flush=True)
    d2, tc = report["nn"]["d2"], report["nn"]["Tc_prime"]
    drop = d2["accuracy_manual"] - d2["permuted_manual"]["accuracy"]
    report["validity"] = dict(d2_accuracy=d2["accuracy_manual"], d2_permuted=d2["permuted_manual"]["accuracy"],
                              drop=round(drop, 4), required_drop=VALIDITY_DROP)
    report["decision_round1"] = decide(tc["accuracy_manual"], d2["accuracy_manual"], drop)
    report["decision"] = decide_round2(tc["accuracy_manual"], tc["permuted_manual"]["accuracy"], d2["accuracy_manual"],
                                       d2["permuted_manual"]["accuracy"], len(queries))
    report["bars"] = "reports/clean_retrain_s2_rule_bars.md (d2aa3fb) PT1 round 2; round 1's decision kept as decision_round1"
    report["seconds"] = round(time.time() - started, 1)
    text = json.dumps(report, indent=1, sort_keys=True) + "\n"
    Path(args.output_file).write_text(text)
    print(json.dumps(report["decision"]), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--manifest-file", required=True)
    e.add_argument("--cache-dir", required=True)
    e.add_argument("--cache-bytes", type=int, default=400_000_000)
    e.add_argument("--out-dir", required=True)
    e.add_argument("--limit", type=int)
    a = sub.add_parser("analyse")
    a.add_argument("--out-dir", required=True)
    a.add_argument("--build-dir")
    a.add_argument("--output-file", required=True)
    args = ap.parse_args(argv)
    return run_encode(args) if args.cmd == "encode" else run_analyse(args)


if __name__ == "__main__":
    raise SystemExit(main())
