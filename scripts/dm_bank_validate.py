"""S2c of the DailyMoth news word bank: Tier B on ASLLRP's gloss-timed sentences (``reports/research/dm_news_word_bank.md`` section 3,
S2c). Validation only: ASLLRP is research-only ground truth and is never banked.

The spotter is ``dm_bank.spot`` itself, unchanged, with the sentence's **glosses as its caption**: a gloss's positives are utterances that
annotate it, its negatives utterances that do not (matched on length). "Episodes" are ASLLRP source collections (recording sessions).
Features are z-scored per collection, as DailyMoth's are per episode; the dominant side is the collection's majority
(``dm_bank.dominant_side``). Only the **train and val signers** are read (the manifest's partitions; ``build_asllrp_gloss_manifest.PARTITION``):
the test signer (Ben) is never read, neither his states nor his CSV rows.

Truth: each annotated lexical sign's frames (``gloss_sequence[].frames``, the session video's frame numbers) minus its utterance's first
frame (the CSV's "Start frame of the containing utterance"), at the native 29.97 fps, mapped to the 24 fps state. For every **accepted**
instance (the spotter's acceptance rule) of a gloss in a positive utterance: **precision at IoU 0.5** (the span's IoU with some annotated
occurrence of that gloss in that utterance is at least 0.5) and **centre containment** (the span's centre lies inside one). The same for
every positive's best match (accepted or not), and the chance level (the accepted spans placed uniformly at random in their utterances),
are reported beside it. Counts only are printed.

    python scripts/dm_bank_validate.py --store r2 --glosses 30 --workers 6 --cache-dir C --output-file reports/dm_bank_validation_asllrp.json
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import math
import multiprocessing
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data import dailymoth as D  # noqa: E402
from signtranslator.data.dm_bank_source import make_store  # noqa: E402
from signtranslator.generation import dm_bank as B  # noqa: E402

ASLLRP_MANIFEST = ("acquisition/2026-10-17-v1/derived/asllrp-dai2-v1/gloss-manifest-v1/manifest.json",
                   "f8c40aead29ad1cf97c4a3986d326d475f07bf539deec87219ba69cd47e72944")
ASLLRP_CSV = ("acquisition/2026-10-17-v1/asllrp-dai2-v1/asllrp-continuous/asllrp_sentence_signs_2025_06_28.csv",
              "9c1641b6b95a6e6c2223c34eb101ed2e83bb1da824e18c7a21791c59b1593e86")
NATIVE_FPS = 30000 / 1001
READ_PARTITIONS = ("train", "val")
NEVER_SIGNERS = ("Ben",)
MIN_UTTERANCES = 5
SALT = "dm-news-bank-v1|asllrp"


def pinned(store, key: str, sha: str) -> bytes:
    raw = store.get(key)
    if hashlib.sha256(raw).hexdigest() != sha:
        raise SystemExit(f"{key}: not the pinned bytes")
    return raw


def utterances(manifest: dict, csv_raw: bytes) -> list[dict]:
    """Train and val utterances with their lexical glosses' truth spans (seconds from the utterance's first frame). Ben never read."""
    from build_asllrp_gloss_manifest import PARTITION, signer as signer_of
    recs = []
    READ_SIGNERS = frozenset(w for w, part in PARTITION.items() if part in READ_PARTITIONS) - set(NEVER_SIGNERS)
    for r in manifest["records"]:
        if r.get("partition") not in READ_PARTITIONS:
            continue
        who = signer_of(r["source"]["source"])
        if who in NEVER_SIGNERS or PARTITION.get(who) not in READ_PARTITIONS:
            raise SystemExit(f"{r['sign']}: signer {who} is not a train or val signer")
        if r.get("continuous", {}).get("status") != "converted":
            continue
        recs.append((r, who))
    for r, _ in recs:                                       # ASLLRP only: no DailyMoth name may reach the validation pool
        try:
            D.episode_of_any(r["source"]["utterance_video"])
        except ValueError:
            continue
        raise SystemExit(f"{r['sign']}: a DailyMoth name in the ASLLRP validation pool")
    wanted = {Path(r["source"]["utterance_video"]).stem for r, _ in recs}
    start = {}
    for row in csv.DictReader(io.StringIO(csv_raw.decode("utf-8-sig"))):
        who = signer_of(row.get("Source collection") or "")
        if who not in READ_SIGNERS:                          # review N7: the test signer's (and any unknown signer's) rows are skipped
            continue                                         # at the join (the CSV is tokenised whole first), before any other field is read
        stem = Path(row["Utterance video filename"]).stem
        if stem in wanted:                                   # only the read utterances' rows are looked at
            start.setdefault(stem, int(row["Start frame of the containing utterance"]))
    out = []
    for r, who in recs:
        stem = Path(r["source"]["utterance_video"]).stem
        if stem not in start:
            continue
        u0 = start[stem]
        truth = [(g["gloss"], (g["frames"][0] - u0) / NATIVE_FPS, (g["frames"][1] - u0 + 1) / NATIVE_FPS)
                 for g in r["gloss_sequence"] if g.get("sign_type") == "Lexical Signs" and g.get("gloss") and g.get("frames")]
        if any(a < -1e-6 for _, a, _ in truth):
            continue
        out.append(dict(name=r["sign"], episode=r["source"]["source"], signer=who, state_key=r["continuous"]["state_key"],
                        state_sha256=r["continuous"]["state_sha256"], seconds=r["continuous"]["seconds"], truth=truth,
                        lemmas=frozenset(g for g, _, _ in truth)))
    return out


def choose_glosses(utts: list[dict], n: int) -> list[str]:
    """The ``n`` glosses with the most utterances (at least ``MIN_UTTERANCES`` from at least 3 collections); ties by keyed hash."""
    count, eps = collections.Counter(), collections.defaultdict(set)
    for u in utts:
        for g in u["lemmas"]:
            count[g] += 1
            eps[g].add(u["episode"])
    ok = [g for g in count if count[g] >= MIN_UTTERANCES and len(eps[g]) >= B.MIN_EPISODES]
    ok.sort(key=lambda g: (-count[g], hashlib.sha256(f"{SALT}|{g}".encode()).hexdigest()))
    return ok[:n]


def iou(a, b) -> float:
    inter = max(0., min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.


def score_spans(spans: list[tuple], truth: list[tuple]) -> dict:
    """``spans``: [(gloss, start s, stop s)] predicted; ``truth``: [(gloss, start s, stop s)]. Precision at IoU 0.5 and centre containment
    against the same gloss's annotated occurrences in the same utterance."""
    hit_iou = hit_centre = 0
    for g, a, b in spans:
        occ = [(x, y) for t, x, y in truth if t == g]
        hit_iou += any(iou((a, b), o) >= .5 for o in occ)
        c = (a + b) / 2
        hit_centre += any(x <= c <= y for x, y in occ)
    n = len(spans)
    return dict(n=n, iou50=hit_iou, centre=hit_centre, precision_iou50=round(hit_iou / n, 4) if n else None,
                centre_containment=round(hit_centre / n, 4) if n else None)


_SH: dict = {}


def _spot(gloss: str) -> dict:
    utts, feats = _SH["utts"], _SH["feats"]
    pos = B.pick_positives(utts, gloss, salt=SALT)
    neg = B.pick_negatives(utts, gloss, pos, salt=SALT)
    idx = {u["name"]: i for i, u in enumerate(utts)}
    P, N = [idx[u["name"]] for u in pos], [idx[u["name"]] for u in neg]
    t = time.monotonic()
    r = B.spot(feats, P, N, key=gloss)
    if r is None:
        return dict(gloss=gloss, status="unscored")
    acc, best = [], []
    for i in P:
        d, lo, hi = r["matches"][i]
        span = (gloss, lo / B.FPS, (hi + 1) / B.FPS)
        best.append((i, span))
        if i in set(r["accepted"]):
            acc.append((i, span))
    def agg(rows):
        tot = collections.Counter()
        for i, sp in rows:
            s = score_spans([sp], utts[i]["truth"])
            tot["n"] += s["n"]; tot["iou50"] += s["iou50"]; tot["centre"] += s["centre"]
        return dict(tot)
    cores = [(hi - lo + 1) / B.FPS for i in r["accepted"] for _, lo, hi in [r["matches"][i]]]
    rng = np.random.default_rng(int(hashlib.sha256(f"{SALT}|chance|{gloss}".encode()).hexdigest()[:8], 16))
    chance = []                                  # the same spans placed uniformly at random in their utterances: the chance level
    for i, (g, a, b) in acc:
        T = len(feats[i]) / B.FPS
        start = rng.uniform(0, max(T - (b - a), 0.))
        chance.append((i, (g, start, start + (b - a))))
    return dict(gloss=gloss, status="spotted", positives=len(P), negatives=len(N), auc=r["auc"], consistency=r["consistency"],
                accepted=agg(acc), best=agg(best), chance=agg(chance), core_seconds=float(np.median(cores)) if cores else None,
                seconds=round(time.monotonic() - t, 1))


def load_features(store, utts: list[dict], cache: Path, feature_set: str = B.FEATURE_SET) -> list[np.ndarray]:
    """Each utterance's normalised 24 fps features: dominant side and statistics per collection."""
    from signtranslator.pose.multichannel import MultichannelMotion
    cache.mkdir(parents=True, exist_ok=True)
    states = []
    for u in utts:
        f = cache / f"{u['state_sha256']}.npz"
        if not f.exists():
            raw = store.get(u["state_key"])
            if hashlib.sha256(raw).hexdigest() != u["state_sha256"]:
                raise SystemExit(f"{u['state_key']}: not the manifest's bytes")
            f.write_bytes(raw)
        states.append(B.at_rate(MultichannelMotion.load(f, expected_sha256=u["state_sha256"])))
    by_ep = collections.defaultdict(list)
    for k, u in enumerate(utts):
        by_ep[u["episode"]].append(k)
    feats = [None] * len(utts)
    for ep, ks in by_ep.items():
        votes = collections.Counter(B.dominant_side(states[k]) for k in ks)
        dom = "Left" if votes["Left"] > votes["Right"] else "Right"
        raw = {k: B.frame_features(states[k], dom, feature_set) for k in ks}
        stats = B.episode_stats(raw.values())
        for k in ks:
            feats[k] = B.normalise(raw[k], stats)
    for k, u in enumerate(utts):
        u["frames"] = int(len(feats[k]))
    return feats


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--store", default="r2")
    p.add_argument("--glosses", type=int, default=30)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--output-file", default=None)
    p.add_argument("--feature-set", default=B.FEATURE_SET, choices=sorted(B.FEATURE_SETS))
    a = p.parse_args(argv)
    store = make_store(a.store)
    manifest = json.loads(pinned(store, *ASLLRP_MANIFEST))
    utts = utterances(manifest, pinned(store, *ASLLRP_CSV))
    glosses = choose_glosses(utts, a.glosses)
    need = {u["name"] for u in utts if u["lemmas"] & set(glosses)}
    # negatives come from the whole pool: keep every read utterance (train and val signers)
    t0 = time.monotonic()
    feats = load_features(store, utts, Path(a.cache_dir), a.feature_set)
    print(f"features: {len(utts)} utterances ({len(need)} hold a chosen gloss), {time.monotonic() - t0:.0f} s", flush=True)
    _SH.update(utts=utts, feats=feats)
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(a.workers) as pool:
        results = list(pool.imap(_spot, glosses))
    ok = [r for r in results if r["status"] == "spotted"]
    def total(field):
        t = collections.Counter()
        for r in ok:
            t.update(r[field])
        return dict(n=t["n"], precision_iou50=round(t["iou50"] / t["n"], 4) if t["n"] else None,
                    centre_containment=round(t["centre"] / t["n"], 4) if t["n"] else None)
    aucs = [r["auc"] for r in ok if r["auc"] is not None]
    summary = dict(kind="dm-news-bank-s2c-asllrp", partitions=list(READ_PARTITIONS), never_read=list(NEVER_SIGNERS),
                   utterances=len(utts), collections=len({u["episode"] for u in utts}), glosses=len(glosses), spotted=len(ok),
                   accepted=total("accepted"), best_match=total("best"), chance_same_spans=total("chance"),
                   auc=dict(median=round(float(np.median(aucs)), 4) if aucs else None,
                            pass_rate_0_8=round(float(np.mean([x >= .8 for x in aucs])), 4) if aucs else None),
                   core_seconds_median=round(float(np.median([r["core_seconds"] for r in ok if r["core_seconds"]])), 3) if ok else None,
                   params=B.SpotParams().to_dict(), feature_set=a.feature_set, inputs=dict(manifest=ASLLRP_MANIFEST[1], csv=ASLLRP_CSV[1]),
                   per_gloss=[{k: r[k] for k in ("gloss", "positives", "negatives", "auc", "consistency", "accepted", "best", "chance", "core_seconds", "seconds")}
                              for r in ok])
    print(json.dumps({k: summary[k] for k in ("utterances", "glosses", "spotted", "accepted", "best_match", "chance_same_spans", "auc",
                                              "core_seconds_median")}),
          flush=True)
    if a.output_file:
        Path(a.output_file).write_text(json.dumps(summary, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
