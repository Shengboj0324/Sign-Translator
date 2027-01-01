"""Clean retrain, stage 1: the release-clean tokenizer's training mix ``clean-tok-core-v1`` (reports/clean_retrain_stage1.md).

**What it is.** d2's own training mix (``round3c-mixed-v1``) with every research-only record removed, plus the RIT
citation signs of the generator mixes (``round10-mixed-v1``), which are ASLLRP / DAI 2 data:

| corpus | from | kept | partition here |
|---|---|---|---|
| ``how2sign-two-view-text-v1`` | round3c | signer group c02, train | train |
| ``how2sign-two-view-text-v1`` | round3c | signer group c04, train | **val** (checkpoint selection only) |
| ``asllvd-text-v1`` | round3c | train | train |
| ``asllrp-dai2-plan-v2`` | round3c | train | train |
| ``rit-text-r6`` | round10 | train | train |

Everything else is dropped: YouTube-ASL (151.2 of d2's 190.3 training hours), How2Sign c00/c01/c03/c05, test and
held-out partitions, and every val/test partition of the ASLLRP corpora (the stop/go check reads those from the
evaluation mix, never from this one). Records are copied byte for byte (canonical JSON) except c04's partition, and the
manifest sorts records by sign as every mix does, so the trainer's first training record (which fixes the channel
layout) is d2's.

**Leak checks** (each refuses; ``--dry-run`` still runs them):
1. corpus allowlist (``clean_sources.TOKENIZER_CORPORA``) and the trainer's ``RELEASABLE_CORPORA``;
2. signer hygiene: How2Sign train only c02, val only c04; ASLLRP corpora train only;
3. every state key under its corpus's own prefix;
4. **content hashes**: no record's state SHA-256 or state key belongs to any record of a non-clean corpus in the
   non-clean manifests (``NON_CLEAN``: every mix a generator, tokenizer or selector trained on, plus the ASL Citizen,
   Sem-Lex and WLASL manifests), and none to an evaluation record (val, test, held-out) of the source mixes;
5. no D20-free clip (the stop/go check's set, pinned) and no duplicate state;
6. each kept record is byte-identical to its source record (c04's partition aside).

Output (write-once): the manifest at ``--output-key`` and ``provenance.json`` beside it (per-source licence, records,
hours, signers; the exclusions and their reasons; the leak-check counts; every input's key and SHA-256). Prints
``MANIFEST_SHA=...``. Inputs are read from R2 and SHA-checked; ``--local-dir`` reads pre-fetched copies named
``<sha256>.json`` instead (still SHA-checked).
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
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

from signtranslator.data_engineering import clean_sources as C  # noqa: E402
from signtranslator.data_engineering.corpus_manifest import build_corpus_manifest, canonical_json  # noqa: E402

ACQ = "acquisition/2026-10-17-v1"
O = f"{ACQ}/youtube-asl-v1"
R3C = (f"{O}/round3c-mixed-v1/manifest.json", "004bf6596a2330ee5f840bfeef0d233174f63d0602f72465b6c28a21078d00fd")
R10 = (f"{O}/round10-mixed-v1/manifest.json", "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a")
# every manifest whose non-clean records a build of ours trained on: d2/s8 (r3c), the priors (r10, r14b, r19) and the
# selector v3d's research-only corpora (ASL Citizen, Sem-Lex, WLASL)
NON_CLEAN = (
    R3C, R10,
    (f"{O}/round14b-mixed-v1/manifest.json", "710a3941dce4abf099a336705203a719f441c8cac5847b0e59ed7679d515eb7d"),
    (f"{O}/round19-mixed-v1/manifest.json", "99508be68ce97d9696d74691718e852da82133bc3b8f12da3905af414ea0b6af"),
    (f"{ACQ}/derived/asl-citizen-v1/manifest-v1/manifest.json", "708af3a6748742c0ce8d147a984ef1de57abcec94da47ff0ce82391b067661a6"),
    (f"{ACQ}/sem-lex-mirror-v1/semlex-text-v2/manifest.json", "771fe15ac40da7ebf5c129e48b9c16374cbf79b83e7f304fa3558bad40cb6f1e"),
    (f"{ACQ}/derived/wlasl-v0.3/manifest-v1/manifest.json", "596027b94b6f9e4bea7cdd59938a18b5b6cfd047ef6162fcab8dd7c154fb15e9"),
)
D20_FREE = (f"{O}/round20/release-audit/d20-free.json", "44bdb083c3ef5f865b704716e608d625d03f5293bc882e306722e75456d38b50")
FOLD_PLAN = ROOT / "Sign Translator Stage Documentation/evidence/w1-fold-plan-2026-10-17/fold-plan.json"
MIX_ID = "clean-tok-core-v1"
OUTPUT_KEY = f"{ACQ}/derived/clean-retrain-s1/{MIX_ID}/manifest.json"
EVAL_PARTITIONS = ("val", "test", "heldout_official", "monitor")
# corpus -> (source mix, source partition -> partition here); How2Sign is also split by signer group below
TAKE = {C.HOW2SIGN: "r3c", "asllvd-text-v1": "r3c", "asllrp-dai2-plan-v2": "r3c", "rit-text-r6": "r10"}


def sample_parts(record: dict):
    """(kind, part) for every sample part of a record that names a state (continuous, skeleton, face ...)."""
    for kind, part in record.items():
        if isinstance(part, dict) and ("state_key" in part or "state_sha256" in part):
            yield kind, part


def target_partition(record: dict) -> str | None:
    """The record's partition in the clean mix, or None when it is dropped."""
    corpus, partition = record.get("corpus"), record.get("partition")
    if corpus not in C.TOKENIZER_CORPORA:
        return None
    if corpus == C.HOW2SIGN:
        group = record.get("signer_component")
        if partition != "train":
            return None
        if group in C.HOW2SIGN_TRAIN_COMPONENTS:
            return "train"
        if group in C.HOW2SIGN_SELECTION_COMPONENTS:
            return "val"
        return None
    return "train" if partition == "train" else None


def select(sources: dict[str, dict]) -> list[dict]:
    """The clean mix's records (before ``build_corpus_manifest``), each a copy of its source record."""
    out = []
    for corpus, mix in TAKE.items():
        for record in sources[mix]["records"]:
            if record.get("corpus") != corpus:
                continue
            partition = target_partition(record)
            if partition is not None:
                out.append(dict(record, partition=partition))
    return out


def non_clean_index(manifests) -> tuple[set, set, dict]:
    """(state SHA-256s, state keys, records per corpus) of every record of a corpus outside the clean allowlist."""
    shas, keys, counts = set(), set(), collections.Counter()
    for manifest in manifests:
        for record in manifest["records"]:
            if record.get("corpus", manifest.get("corpus_id")) in C.TOKENIZER_CORPORA:
                continue
            counts[record.get("corpus") or manifest.get("corpus_id")] += 1
            for _, part in sample_parts(record):
                if part.get("state_sha256"):
                    shas.add(part["state_sha256"])
                if part.get("state_key"):
                    keys.add(part["state_key"])
    return shas, keys, dict(sorted(counts.items()))


def eval_index(sources: dict[str, dict]) -> tuple[set, set]:
    """(state SHA-256s, state keys) of every evaluation-partition record of the source mixes (any corpus)."""
    shas, keys = set(), set()
    for manifest in sources.values():
        for record in manifest["records"]:
            if record.get("partition") in EVAL_PARTITIONS:
                for _, part in sample_parts(record):
                    shas.add(part.get("state_sha256")); keys.add(part.get("state_key"))
    shas.discard(None); keys.discard(None)
    return shas, keys


def leak_check(records: list[dict], sources: dict[str, dict], non_clean: tuple[set, set], evaluation: tuple[set, set],
               d20_free_signs: set) -> dict:
    """Every check in the module docstring; returns the counts, raises SystemExit on the first class of failure."""
    from signtranslator.generation.recognizer_corpora import RELEASABLE_CORPORA
    problems = collections.defaultdict(list)
    seen_sha, seen_key = {}, {}
    by_source = {(m, r["sign"]): r for m, man in sources.items() for r in man["records"]}
    for r in records:
        corpus, sign = r.get("corpus"), r.get("sign")
        if corpus not in C.TOKENIZER_CORPORA or corpus not in RELEASABLE_CORPORA or corpus in C.NON_CLEAN_CORPORA:
            problems["corpus"].append(sign)
            continue
        if corpus == C.HOW2SIGN:
            group = r.get("signer_component")
            if (r["partition"] == "train" and group not in C.HOW2SIGN_TRAIN_COMPONENTS) or \
                    (r["partition"] == "val" and group not in C.HOW2SIGN_SELECTION_COMPONENTS) or \
                    group in C.HOW2SIGN_NEVER_COMPONENTS or r["partition"] not in ("train", "val"):
                problems["signer"].append(sign)
        elif r["partition"] != "train":
            problems["partition"].append(sign)
        parts = list(sample_parts(r))
        if not parts:
            problems["no_state"].append(sign)
        for kind, part in parts:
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
        source = by_source.get((TAKE.get(corpus), sign))
        expected = None if source is None else dict(source, partition=r["partition"])
        if expected is None or canonical_json({k: v for k, v in expected.items() if k != "usable"}) != \
                canonical_json({k: v for k, v in r.items() if k != "usable"}):
            problems["not_source_record"].append(sign)
    if problems:
        raise SystemExit("leak check failed: " + "; ".join(f"{k}: {len(v)} (e.g. {v[:2]})" for k, v in sorted(problems.items())))
    return dict(records=len(records), state_hashes_checked=len(seen_sha), non_clean_state_hashes=len(non_clean[0]),
                non_clean_state_keys=len(non_clean[1]), evaluation_state_hashes=len(evaluation[0]),
                d20_free_clips=len(d20_free_signs), failures=0)


def signers_of(records: list[dict], fold_plan: dict | None) -> dict:
    """Per corpus: distinct performers (ASLLRP: ``performer_sha256``; How2Sign: the fold plan's signers of the groups)."""
    groups = {c["component_id"]: c["signers"] for c in (fold_plan or {}).get("components", [])}
    out = {}
    for corpus in sorted({r["corpus"] for r in records}):
        rows = [r for r in records if r["corpus"] == corpus]
        if corpus == C.HOW2SIGN:
            out[corpus] = {p: dict(groups=sorted({r["signer_component"] for r in rows if r["partition"] == p}),
                                   signers=sorted({s for r in rows if r["partition"] == p for s in groups.get(r["signer_component"], [])}))
                           for p in ("train", "val")}
        else:
            out[corpus] = dict(performers=len({r.get("performer_sha256") for r in rows if r.get("performer_sha256")}))
    asllrp = {r.get("performer_sha256") for r in records if r["corpus"] != C.HOW2SIGN and r.get("performer_sha256")}
    out["asllrp_family_distinct_performers"] = len(asllrp)
    return out


def describe(records: list[dict]) -> dict:
    out = collections.defaultdict(lambda: dict(records=0, hours=0.))
    for r in records:
        d = out[f"{r['corpus']}/{r['partition']}"]
        d["records"] += 1
        d["hours"] += float((r.get("continuous") or {}).get("seconds") or 0.) / 3600
    return {k: dict(records=v["records"], hours=round(v["hours"], 3)) for k, v in sorted(out.items())}


def build_manifest(sources: dict[str, dict], shas: dict[str, str], non_clean_manifests, d20_free: dict,
                   fold_plan: dict | None) -> tuple[dict, dict]:
    """(manifest, provenance). ``shas``: source name -> SHA-256 (r3c, r10)."""
    records = select(sources)
    non_clean = non_clean_index(non_clean_manifests)
    evaluation = eval_index(sources)
    free_signs = {r["sign"] for r in d20_free["records"]}
    checks = leak_check(records, sources, non_clean[:2], evaluation, free_signs)
    counts = collections.Counter(r["partition"] for r in records)
    manifest = build_corpus_manifest(
        corpus_id=MIX_ID, records=[{k: v for k, v in r.items() if k != "usable"} for r in records],
        inputs={"round3c-mixed-v1": shas["r3c"], "round10-mixed-v1": shas["r10"]},
        split=dict(kind="continuous", counts=dict(sorted(counts.items())),
                   source="d2's round3c-mixed-v1 without research-only records, plus round10-mixed-v1's RIT train; "
                          "How2Sign c02 train, c04 as val (selection only)"))
    manifest["license"] = C.licence_line()
    by_sign = {r["sign"]: r for r in records}
    for r in manifest["records"]:        # build_corpus_manifest recomputes usable: it must agree with the source's
        if r["usable"] != by_sign[r["sign"]]["usable"]:
            raise SystemExit(f"{r['sign']}: usable channels differ from the source record")
    table = describe(manifest["records"])
    provenance = dict(
        kind="clean-tok-core-provenance", mix=MIX_ID, manifest_sha256=hashlib.sha256(canonical_json(manifest)).hexdigest(),
        sources={c: dict(v, state_prefix=list(C.state_prefixes(c)),
                         **{p: table.get(f"{c}/{p}") for p in ("train", "val") if f"{c}/{p}" in table})
                 for c, v in sorted(C.TOKENIZER_CORPORA.items())},
        totals={p: dict(records=sum(v["records"] for k, v in table.items() if k.endswith("/" + p)),
                        hours=round(sum(v["hours"] for k, v in table.items() if k.endswith("/" + p)), 3)) for p in ("train", "val")},
        signers=signers_of(manifest["records"], fold_plan),
        excluded_in_sources={f"{c}": n for c, n in non_clean[2].items()},
        eligible_not_in_stage1=C.ELIGIBLE_LATER, leak_check=checks,
        inputs=dict(r3c=R3C, r10=R10, non_clean=[list(x) for x in NON_CLEAN], d20_free=list(D20_FREE)))
    return manifest, provenance


def fetch(store, key: str, sha: str, local_dir: str | None) -> dict:
    path = Path(local_dir) / f"{sha}.json" if local_dir else None
    raw = path.read_bytes() if path and path.exists() else store.get(key)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != sha:
        raise SystemExit(f"{key}: SHA-256 {digest}, expected {sha}")
    return json.loads(raw)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", default="r2")
    parser.add_argument("--output-key", default=OUTPUT_KEY)
    parser.add_argument("--local-dir", help="pre-fetched inputs named <sha256>.json (SHA-checked)")
    parser.add_argument("--dry-run", action="store_true", help="every check, nothing written")
    parser.add_argument("--summary-file", help="also write the provenance JSON here (local)")
    args = parser.parse_args(argv)
    from train_text_to_motion import make_store
    store = make_store(args.store)
    provenance_key = args.output_key.rsplit("/", 1)[0] + "/provenance.json"
    if not args.dry_run and (store.exists(args.output_key) or store.exists(provenance_key)):
        raise SystemExit(f"refusing to overwrite {args.output_key} (write-once)")
    sources = dict(r3c=fetch(store, *R3C, args.local_dir), r10=fetch(store, *R10, args.local_dir))
    d20_free = fetch(store, *D20_FREE, args.local_dir)
    fold_plan = json.loads(FOLD_PLAN.read_text()) if FOLD_PLAN.exists() else None

    def non_clean_manifests():
        yield sources["r3c"]; yield sources["r10"]
        for key, sha in NON_CLEAN[2:]:
            manifest = fetch(store, key, sha, args.local_dir)
            yield manifest
            del manifest
    manifest, provenance = build_manifest(sources, dict(r3c=R3C[1], r10=R10[1]), non_clean_manifests(), d20_free, fold_plan)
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
    print(json.dumps(dict(totals=provenance["totals"], leak_check=provenance["leak_check"],
                          signers=provenance["signers"]), sort_keys=True))
    print(f"MANIFEST_SHA={sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
