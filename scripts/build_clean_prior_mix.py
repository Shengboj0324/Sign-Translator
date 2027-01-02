"""Clean retrain, stage 2: the clean prior's training mix ``clean-prior-core-v1`` (docs/research/clean_retrain_stage2_plan.md
sections 3.1 and 5.1 item 1).

**What it is.** The records W14b's chain (L11c, F12) trained on, ``round10-mixed-v1`` (``ccfd10b8…``), restricted to the
release-clean corpora (``clean_sources.TOKENIZER_CORPORA``) and to their train partitions:

| corpus | kept | partition here |
|---|---|---|
| ``how2sign-two-view-text-v1`` | signer group c02, train | train |
| ``how2sign-two-view-text-v1`` | signer group c04, train | **dropped** by default; ``--val-c04``: val (loss monitoring only) |
| ``asllvd-text-v1`` | train (round10's trimmed word clips) | train |
| ``rit-text-r6`` | train | train |
| ``asllrp-dai2-plan-v2`` | train | train |

Everything else is dropped: YouTube-ASL, WLASL, How2Sign c00/c01/c03/c05, test, held-out and monitor partitions, and
every val/test partition of the ASLLRP corpora (ASLLVD val and RIT val are the release-clean selector's gate halves,
plans val is stage 1b's spent unseen-signer judge). The default mix has **no val partition**: the trainer accepts an
empty one (F12 and W14b ran with ``--patience 0``, so validation selected nothing), so c04, the project's gate-only
signer and T-c′'s selection set, is not read by the prior at all. ``--val-c04`` is the plan's disclosed fallback.

**Leak checks** (each refuses; ``--dry-run`` still runs them), as stage 1's (``build_clean_tok_mix.py``):
1. corpus allowlist (``clean_sources.TOKENIZER_CORPORA``) and the trainer's ``RELEASABLE_CORPORA``;
2. signer hygiene: How2Sign train only c02, val only c04 (and only with ``--val-c04``); ASLLRP corpora train only;
3. every state key under its corpus's own prefix;
4. content hashes: no record's state SHA-256 or key belongs to a record of a non-clean corpus in any non-clean manifest
   (``build_clean_tok_mix.NON_CLEAN``), nor to an evaluation record (val, test, held-out, monitor) of round10 or
   round3c (any corpus);
5. no D20-free clip and no duplicate state;
6. each kept record is byte-identical to its round10 record (c04's partition aside).

Output (write-once): the manifest at ``--output-key`` and ``provenance.json`` beside it. Prints ``MANIFEST_SHA=...``.
Inputs are read from R2 and SHA-checked; ``--local-dir`` reads pre-fetched copies named ``<sha256>.json`` instead.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

import build_clean_tok_mix as T  # noqa: E402
from signtranslator.data_engineering import clean_sources as C  # noqa: E402
from signtranslator.data_engineering.corpus_manifest import build_corpus_manifest, canonical_json  # noqa: E402

R10, R3C, NON_CLEAN, D20_FREE, FOLD_PLAN = T.R10, T.R3C, T.NON_CLEAN, T.D20_FREE, T.FOLD_PLAN
MIX_ID = "clean-prior-core-v1"
OUTPUT_KEY = f"{T.ACQ}/derived/clean-retrain-s2/{MIX_ID}/manifest.json"
EVAL_PARTITIONS = T.EVAL_PARTITIONS
#: the plan's train counts (section 3.1; PT7's bar)
EXPECTED_TRAIN = {C.HOW2SIGN: 17_945, "asllvd-text-v1": 5_155, "rit-text-r6": 5_295, "asllrp-dai2-plan-v2": 1_652}


def target_partition(record: dict, val_c04: bool = False) -> str | None:
    """The record's partition in the clean prior mix, or None when it is dropped."""
    corpus, partition = record.get("corpus"), record.get("partition")
    if corpus not in C.TOKENIZER_CORPORA or partition != "train":
        return None
    if corpus == C.HOW2SIGN:
        group = record.get("signer_component")
        if group in C.HOW2SIGN_TRAIN_COMPONENTS:
            return "train"
        if val_c04 and group in C.HOW2SIGN_SELECTION_COMPONENTS:
            return "val"
        return None
    return "train"


def select(r10: dict, val_c04: bool = False) -> list[dict]:
    out = []
    for record in r10["records"]:
        partition = target_partition(record, val_c04)
        if partition is not None:
            out.append(dict(record, partition=partition))
    return out


def leak_check(records: list[dict], r10: dict, non_clean: tuple[set, set], evaluation: tuple[set, set],
               d20_free_signs: set, val_c04: bool = False) -> dict:
    """Every check in the module docstring; returns the counts, raises SystemExit on the first class of failure."""
    from signtranslator.generation.recognizer_corpora import RELEASABLE_CORPORA
    problems = collections.defaultdict(list)
    seen_sha, seen_key = {}, {}
    by_sign = {r["sign"]: r for r in r10["records"]}
    for r in records:
        corpus, sign = r.get("corpus"), r.get("sign")
        if corpus not in C.TOKENIZER_CORPORA or corpus not in RELEASABLE_CORPORA or corpus in C.NON_CLEAN_CORPORA:
            problems["corpus"].append(sign)
            continue
        if corpus == C.HOW2SIGN:
            group = r.get("signer_component")
            if (r["partition"] == "train" and group not in C.HOW2SIGN_TRAIN_COMPONENTS) or \
                    (r["partition"] == "val" and (not val_c04 or group not in C.HOW2SIGN_SELECTION_COMPONENTS)) or \
                    group in C.HOW2SIGN_NEVER_COMPONENTS or r["partition"] not in ("train", "val"):
                problems["signer"].append(sign)
        elif r["partition"] != "train":
            problems["partition"].append(sign)
        parts = list(T.sample_parts(r))
        if not parts:
            problems["no_state"].append(sign)
        for _, part in parts:
            key, sha = part.get("state_key") or "", part.get("state_sha256") or ""
            if not key.startswith(C.state_prefixes(corpus)):
                problems["prefix"].append(sign)
            if sha in non_clean[0] or key in non_clean[1]:
                problems["non_clean_content"].append(sign)
            if sha in evaluation[0] or key in evaluation[1]:
                problems["evaluation_content"].append(sign)
            if sha in seen_sha or key in seen_key:
                problems["duplicate_state"].append(sign)
            seen_sha[sha], seen_key[key] = sign, sign
        if sign in d20_free_signs:
            problems["d20_free"].append(sign)
        source = by_sign.get(sign)
        if source is None or source.get("corpus") != corpus or source.get("partition") != "train" or \
                canonical_json({k: v for k, v in dict(source, partition=r["partition"]).items() if k != "usable"}) != \
                canonical_json({k: v for k, v in r.items() if k != "usable"}):
            problems["not_source_record"].append(sign)
    if problems:
        raise SystemExit("leak check failed: " + "; ".join(f"{k}: {len(v)} (e.g. {v[:2]})" for k, v in sorted(problems.items())))
    return dict(records=len(records), state_hashes_checked=len(seen_sha), non_clean_state_hashes=len(non_clean[0]),
                non_clean_state_keys=len(non_clean[1]), evaluation_state_hashes=len(evaluation[0]),
                d20_free_clips=len(d20_free_signs), failures=0)


def eval_index(manifests) -> tuple[set, set]:
    """(state SHA-256s, state keys) of every evaluation-partition record of ``manifests`` (any corpus)."""
    shas, keys = set(), set()
    for manifest in manifests:
        a, b = T.eval_index({"m": manifest})
        shas |= a; keys |= b
    return shas, keys


def build_manifest(r10: dict, r3c: dict, r10_sha: str, non_clean_manifests, d20_free: dict, fold_plan: dict | None,
                   val_c04: bool = False) -> tuple[dict, dict]:
    """(manifest, provenance)."""
    records = select(r10, val_c04)
    non_clean = T.non_clean_index(non_clean_manifests)
    evaluation = eval_index([r10, r3c])
    free_signs = {r["sign"] for r in d20_free["records"]}
    checks = leak_check(records, r10, non_clean[:2], evaluation, free_signs, val_c04)
    counts = collections.Counter(r["partition"] for r in records)
    manifest = build_corpus_manifest(
        corpus_id=MIX_ID, records=[{k: v for k, v in r.items() if k != "usable"} for r in records],
        inputs={"round10-mixed-v1": r10_sha},
        split=dict(kind="continuous", counts=dict(sorted(counts.items())),
                   source="round10-mixed-v1 (W14b's chain's own records) without research-only records; How2Sign c02 "
                          "train" + ("; c04 as val (loss monitoring only)" if val_c04 else "; no val partition")))
    manifest["license"] = C.licence_line()
    by_sign = {r["sign"]: r for r in records}
    for r in manifest["records"]:
        if r["usable"] != by_sign[r["sign"]]["usable"]:
            raise SystemExit(f"{r['sign']}: usable channels differ from the source record")
    table = T.describe(manifest["records"])
    train_counts = collections.Counter(r["corpus"] for r in manifest["records"] if r["partition"] == "train")
    provenance = dict(
        kind="clean-prior-core-provenance", mix=MIX_ID, val_c04=bool(val_c04),
        manifest_sha256=hashlib.sha256(canonical_json(manifest)).hexdigest(),
        sources={c: dict(v, state_prefix=list(C.state_prefixes(c)),
                         **{p: table.get(f"{c}/{p}") for p in ("train", "val") if f"{c}/{p}" in table})
                 for c, v in sorted(C.TOKENIZER_CORPORA.items())},
        totals={p: dict(records=sum(v["records"] for k, v in table.items() if k.endswith("/" + p)),
                        hours=round(sum(v["hours"] for k, v in table.items() if k.endswith("/" + p)), 3)) for p in ("train", "val")},
        train_counts=dict(sorted(train_counts.items())),
        matches_plan_counts=dict(sorted(train_counts.items())) == dict(sorted(EXPECTED_TRAIN.items())),
        signers=T.signers_of(manifest["records"], fold_plan),
        excluded_in_sources={f"{c}": n for c, n in non_clean[2].items()}, leak_check=checks,
        inputs=dict(r10=R10, r3c_eval_partitions=R3C, non_clean=[list(x) for x in NON_CLEAN], d20_free=list(D20_FREE)))
    return manifest, provenance


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--store", default="r2")
    parser.add_argument("--output-key", default=OUTPUT_KEY)
    parser.add_argument("--local-dir", help="pre-fetched inputs named <sha256>.json (SHA-checked)")
    parser.add_argument("--val-c04", action="store_true", help="the plan's fallback: How2Sign c04 as val (loss only)")
    parser.add_argument("--dry-run", action="store_true", help="every check, nothing written")
    parser.add_argument("--summary-file", help="also write the provenance JSON here (local)")
    args = parser.parse_args(argv)
    from train_text_to_motion import make_store
    store = make_store(args.store)
    provenance_key = args.output_key.rsplit("/", 1)[0] + "/provenance.json"
    if not args.dry_run and (store.exists(args.output_key) or store.exists(provenance_key)):
        raise SystemExit(f"refusing to overwrite {args.output_key} (write-once)")
    r10 = T.fetch(store, *R10, args.local_dir)
    r3c = T.fetch(store, *R3C, args.local_dir)
    d20_free = T.fetch(store, *D20_FREE, args.local_dir)
    fold_plan = json.loads(FOLD_PLAN.read_text()) if FOLD_PLAN.exists() else None

    def non_clean_manifests():
        yield r3c; yield r10
        for key, sha in NON_CLEAN[2:]:
            manifest = T.fetch(store, key, sha, args.local_dir)
            yield manifest
            del manifest
    manifest, provenance = build_manifest(r10, r3c, R10[1], non_clean_manifests(), d20_free, fold_plan, args.val_c04)
    payload = canonical_json(manifest)
    sha = hashlib.sha256(payload).hexdigest()
    provenance = dict(provenance, manifest_key=args.output_key, dry_run=bool(args.dry_run))
    text = json.dumps(provenance, indent=1, sort_keys=True)
    if args.summary_file:
        Path(args.summary_file).write_text(text + "\n")
    if not args.dry_run:
        store.put(args.output_key, payload)
        if hashlib.sha256(store.get(args.output_key)).hexdigest() != sha:
            raise SystemExit("the stored manifest does not read back")
        store.put(provenance_key, text.encode())
    print(json.dumps(dict(totals=provenance["totals"], train_counts=provenance["train_counts"],
                          matches_plan_counts=provenance["matches_plan_counts"], leak_check=provenance["leak_check"]),
                     sort_keys=True))
    print(f"MANIFEST_SHA={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
