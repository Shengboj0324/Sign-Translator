"""Vocabulary gate v2 (DRAFT rule: reports/vocab_gate_v2_rule.md): the v1 gate's G1 measurement (``scripts/vocab_gate.py``) on a stated
list of official r10 entries that v1 never G1-measured, written once to a NEW prefix ``round20/vocab-gate-v2/``. v1 (``round20/vocab-gate/``,
gate.json SHA-256 ``V1_GATE``) is read, never written.

**Stated list** (``ENTRIES``): ``must``, the modal entry the modality mapping needs for obligation that holds no G1 record in v1's
gate.json and is absent from all four of v1's lists (``V1_LISTS``, pinned). ``can`` (``EXCLUDED``) is left out: v1's label rule gives it no
recogniser label (only CAN1 and CAN2 exist), so G1 would fail it by construction; a label amendment needs its own declared rule.
``cannot``, ``future``, ``maybe``, ``should`` and ``not`` (``V1_MEASURED``) are left out because v1's gate.json already holds their G1
record (checked by name only, no score read); the lists step refuses to run if that stops being true. Any other entry is refused, at every
step, and the job names its entries explicitly (``ENTRIES``, no default).

**Declared, run once.** The full run needs the declaring commit (``--declared``, the job's ``V2_DECLARED``) and a rule file stamped
declared; the preflight refuses once anything stands under ``runs/`` or ``partial/<run>/full/`` (one full run, ever, under this prefix).

**Same code path, same thresholds.** The samples are measured by ``vocab_gate.run`` itself (called through ``vocab_gate.main``: the same
recipe ``vocab_gate.RECIPE``, draw ``vocab_gate.GATE_DRAW`` = 200, 16 samples, v3d and v2). Each entry is a free-fix target, judged by
``vocab_gate.target_g1`` under ``vocabulary_expansion.GATE`` exactly as v1 judged its targets (G1: v3d R5 over 16 labelled samples >=
``GATE["v3d_r5"]``; a missing label or measurement fails). This file defines no threshold; the verdict refuses to run if v1's stored rule is
not ``GATE``. Draw 200 is fresh for both entries: neither was in v1's lists.

**Only extends.** gate.json (v2) holds the G1 records of the stated entries, the passing ones as ``fix_targets`` and no admitted entry;
``union_gates`` gives a future candidate the union of v1's and v2's fix targets with v1's admitted entries unchanged. Nothing in v1 is removed
or re-judged (``union_gates`` refuses a v2 that names any v1 target).

    python scripts/vocab_gate_v2.py plan [--entries must]                        real R2, read-only: counts only (the dry run)
    python scripts/vocab_gate_v2.py lists --entries must --output-file W/lists.json [--smoke]
    python scripts/vocab_gate_v2.py run --lists W/lists.json --output-file W/shards/run-shard-0.json [--samples N] [--device cuda]
    python scripts/vocab_gate_v2.py verdict --lists W/lists.json --shards-dir W/shards --output-file W/gate/gate.json [--declared SHA]
    python scripts/vocab_gate_v2.py preflight --declared SHA | upload --out-dir DIR --prefix KEY [--partial] | upload-log --file F --key K
    python scripts/vocab_gate_v2.py union --v2-sha256 SHA                         both gates pinned: hashes only

The job is ``runpod/fleet/vocab_gate_v2.sh``.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import vocab_gate as G  # noqa: E402

PROBE = "vocab-gate-v2"
JOB_FILE = "runpod/fleet/vocab_gate_v2.sh"
RULE_FILE = "reports/vocab_gate_v2_rule.md"
PREFIX = f"{G.O}/round20/vocab-gate-v2"
GATE_KEY = f"{PREFIX}/gate.json"
V1_GATE = (G.GATE_KEY, "cbbde6092a8b73ca2d135acd61cecb274f06f1bcc75b9959962ec7e351c0790d")
ENTRIES = ("must",)                                            # the stated list: nothing else is ever measured or judged here
EXCLUDED = ("can",)                                            # no recogniser label under v1's rule (CAN1, CAN2 only): fails G1 by construction
V1_LISTS = (f"{G.PREFIX}/runs/20261221T152825Z/inputs/lists.json",
            "29b46035b0785fa0fe2c66db1595dc118a077e725f14696e3110836d62342d71")   # v1's lists (= its gate.json's lists_sha256)
V1_MEASURED = ("cannot", "future", "maybe", "should", "not")   # modal entries v1 already holds a G1 record for: left out
SHARDS = 1
NOTE = ("v1's G1 measurement (vocab_gate.run, vocab_gate.target_g1, vocabulary_expansion.GATE) on the stated entries only; it only extends "
        "v1's fix targets and reads no sentence")
# round20/ keys v2 may open: v1's gate.json and void markers (read), the eight A5 caches (the stored G1 that v1's targets read first), and
# its own prefix. Nothing else under round20/ (no stacked read, no reserve, no composed read) and no back-translator.
ALLOWED_ROUND20 = (V1_GATE[0], V1_LISTS[0], f"{G.PREFIX}/void/", f"{PREFIX}/") + tuple(
    f"{G.O}/round20/comp-a5/draw{k}-cache/attempt1/index.json" for k in G.A5_CACHES)


def rule() -> dict:
    """The gate's thresholds: ``vocabulary_expansion.GATE`` itself (a copy, so no caller can change the constant)."""
    from signtranslator.generation.vocabulary_expansion import GATE
    return dict(GATE)


@functools.lru_cache(maxsize=1)
def code_digest() -> str:
    from signtranslator.eval import provenance
    return provenance.code_digest(extra_files=(G.JOB_FILE, JOB_FILE, RULE_FILE))


def allowed(key: str) -> bool:
    if f"{G.O}/round20/" not in key:
        return not G.DENIED_RUNS.match(key)
    return any(key == a or (a.endswith("/") and key.startswith(a)) for a in ALLOWED_ROUND20)


class Store:
    """Reads only ``allowed`` keys; writes only under ``PREFIX`` (never v1's ``round20/vocab-gate/``)."""

    def __init__(self, store) -> None:
        self._store = store

    def _check(self, key: str) -> None:
        if not allowed(key):
            raise SystemExit(f"{key}: the v2 gate job reads no sentence-level read, no back-translator and nothing else under round20/")

    def get(self, key: str) -> bytes:
        self._check(key)
        return self._store.get(key)

    def exists(self, key: str) -> bool:
        self._check(key)
        return self._store.exists(key)

    def list(self, prefix: str) -> list[str]:
        self._check(prefix)
        return [k for k in self._store.list(prefix) if allowed(k)]

    def put(self, key: str, payload: bytes) -> str:
        if not key.startswith(PREFIX + "/"):
            raise SystemExit(f"{key}: the v2 gate job writes under {PREFIX}/ only")
        return self._store.put(key, payload)


def open_store(spec: str) -> Store:
    from train_text_to_motion import make_store
    return Store(make_store(spec))


def parse_entries(text: str | None) -> tuple[str, ...]:
    """``--entries``: a non-empty subset of the stated list, in the stated order; anything else is refused."""
    if text is None:
        return ENTRIES
    asked = [e.strip().lower() for e in text.split(",") if e.strip()]
    outside = sorted(set(asked) - set(ENTRIES))
    if outside or not asked or len(set(asked)) != len(asked):
        raise SystemExit(f"--entries {text!r}: only a subset of the stated list {list(ENTRIES)}, each once (refused: {outside})")
    return tuple(e for e in ENTRIES if e in asked)


# ---- v1, read by name ------------------------------------------------------------------------------------------------------------

def v1_gate(store) -> dict:
    """v1's gate.json, pinned; refused if void, a smoke, carrying a void marker, or measured under another rule than ``GATE``."""
    gate = json.loads(G.pinned(store, V1_GATE))
    if gate.get("kind") != G.PROBE or gate.get("void") is not False or gate.get("smoke") is not False:
        raise SystemExit(f"{V1_GATE[0]} is not v1's stored, non-void gate")
    if store.list(f"{G.PREFIX}/void/"):
        raise SystemExit(f"a void marker stands under {G.PREFIX}/void/: v1 is void, v2 extends nothing")
    if gate.get("rule") != rule():
        raise SystemExit("v1's stored rule is not vocabulary_expansion.GATE: v2 would not apply v1's thresholds")
    return gate


def v1_listed(store, v1: dict) -> frozenset:
    """Every entry of v1's four lists (candidates, incumbents, targets, letters), from its pinned lists.json; refused if that file is not
    the one v1's gate.json was judged on. Names only."""
    raw = G.pinned(store, V1_LISTS)
    if v1.get("lists_sha256") != V1_LISTS[1]:
        raise SystemExit("v1's gate.json was not judged on the pinned v1 lists.json")
    return listed_entries(json.loads(raw))


def listed_entries(lists: dict) -> frozenset:
    parts = lists["lists"]
    if sorted(parts) != sorted(G.PARTS):
        raise SystemExit("v1's lists.json does not hold v1's four lists")
    return frozenset(e for p in G.PARTS for e in parts[p])


def g1_recorded(v1: dict) -> frozenset:
    """The entries v1's gate.json holds a G1 record for (its ``targets``' names; no score is read)."""
    return frozenset(v1["targets"])


def select_entries(entries, *, r10: dict, labels, v1: dict, stored: dict, listed=frozenset()) -> dict:
    """{entry: r10 typical seconds} of the stated entries asked for. Refused: an entry outside ``ENTRIES``, not an official r10 entry, with a
    v1 G1 record or a stored A5 R5 (v1 judged it, or would have read the stored value first), or in any of v1's four lists (``listed``:
    its draw-200 samples would not be fresh); and any ``V1_MEASURED`` entry that has no v1 G1 record (the stated list's premise)."""
    entries = parse_entries(",".join(entries))
    recorded = g1_recorded(v1)
    missing = [e for e in V1_MEASURED if e not in recorded]
    if missing:
        raise SystemExit(f"{missing}: no G1 record in v1, but the stated list leaves them out as measured; the rule needs amending")
    for e in entries:
        if e not in r10:
            raise SystemExit(f"{e}: not an official r10 entry; v2 measures free-fix targets only")
        if e in recorded or e in stored:
            raise SystemExit(f"{e}: v1 already holds its G1 record; v2 never re-judges a v1 entry")
        if e in listed:
            raise SystemExit(f"{e}: in v1's lists; v2 measures only entries v1 never sampled")
    return {e: float(r10[e]) for e in entries}


def build_lists(store, entries, *, smoke: bool = False) -> dict:
    """v1's lists schema (``vocab_gate.entries_of`` and ``vocab_gate.run`` read it unchanged) with only ``targets`` filled."""
    from round20_lib import entry_label
    v1 = v1_gate(store)
    m10, m14 = G.manifest_at(store, G.R10), G.manifest_at(store, G.R14B)
    r10, _ = G.vocabularies(m10, m14)
    labels = json.loads(G.pinned(store, G.V2_RUN))["labels"]
    if json.loads(G.pinned(store, G.V3D_RUN))["labels"] != labels:
        raise SystemExit("v2 and v3d label lists differ: G1 would read other labels")
    targets = select_entries(entries, r10=r10, labels=labels, v1=v1, stored=G.stored_r5(store), listed=v1_listed(store, v1))
    return dict(kind=f"{PROBE}-lists", smoke=smoke, draw=G.GATE_DRAW, stated=list(ENTRIES),
                lists=dict(candidates={}, incumbents={}, targets=targets, letters={}), stored_r5={},
                labels={e: entry_label(e, labels) for e in targets},
                extends=dict(key=V1_GATE[0], sha256=V1_GATE[1]),
                inputs=dict(r10=G.R10[1], r14b=G.R14B[1], labels=G.V2_RUN[1], v1_gate=V1_GATE[1], v1_lists=V1_LISTS[1]),
                counts=dict(targets=len(targets)))


def check_lists(lists: dict) -> None:
    """A lists file v2 may measure or judge: its own kind, only targets, only stated entries, nothing stored."""
    if lists.get("kind") != f"{PROBE}-lists" or lists.get("draw") != G.GATE_DRAW:
        raise SystemExit("not a v2 lists file at draw 200")
    parts = lists.get("lists") or {}
    if sorted(parts) != sorted(G.PARTS) or any(parts[p] for p in G.PARTS if p != "targets") or not parts["targets"]:
        raise SystemExit("a v2 lists file holds targets only")
    outside = sorted(set(parts["targets"]) - set(ENTRIES))
    if outside:
        raise SystemExit(f"{outside}: outside the stated list {list(ENTRIES)}")
    if lists.get("stored_r5") != {}:
        raise SystemExit("a v2 lists file carries no stored R5 (its entries have none)")


# ---- commands --------------------------------------------------------------------------------------------------------------------

def run_plan(args) -> int:
    """The dry run on real R2, read-only: what the job would measure, counts and names only (no score, no admitted entry)."""
    store = open_store(args.store)
    lists = build_lists(store, parse_entries(args.entries))
    v1 = v1_gate(store)
    recorded = g1_recorded(v1)
    stand = store.list(f"{PREFIX}/")
    samples = len(lists["lists"]["targets"]) * rule()["samples"]
    print(json.dumps(dict(
        plan="dry run (nothing written)", stated=list(ENTRIES), entries=sorted(lists["lists"]["targets"]),
        in_r10=len(lists["lists"]["targets"]), labelled=sorted(e for e, lab in lists["labels"].items() if lab),
        unlabelled=sorted(e for e, lab in lists["labels"].items() if not lab),
        stated_with_v1_g1_record=sum(e in recorded for e in ENTRIES), left_out_with_v1_g1_record=sum(e in recorded for e in V1_MEASURED),
        left_out=list(V1_MEASURED), excluded=list(EXCLUDED), v1_g1_records=len(recorded),
        stated_in_v1_lists=sum(e in v1_listed(store, v1) for e in ENTRIES), v1_rule_is_gate=v1.get("rule") == rule(),
        v2_keys_standing=len(stand), v2_gate_stands=GATE_KEY in stand, samples_full=samples,
        samples_smoke=len(lists["lists"]["targets"]) * G.SMOKE_SAMPLES), sort_keys=True), flush=True)
    return 0


def run_lists(args) -> int:
    from tok_probes import write_report_once
    if not args.entries:
        raise SystemExit("--entries is required (no default): name the stated entries this run measures")
    lists = build_lists(open_store(args.store), parse_entries(args.entries), smoke=args.smoke)
    write_report_once(Path(args.output_file), lists)
    print(json.dumps(dict(lists="written", **lists["counts"])), flush=True)
    return 0


def run_run(args) -> int:
    """v1's own ``run`` (``vocab_gate.main``), one shard, on a checked v2 lists file: the same sampling and reading code."""
    lists = json.loads(Path(args.lists).read_bytes())
    check_lists(lists)
    want = G.SMOKE_SAMPLES if lists["smoke"] else rule()["samples"]
    samples = want if args.samples is None else args.samples
    if samples != want:
        raise SystemExit(f"--samples {samples}: this lists file needs {want}")
    return G.main(["run", "--lists", args.lists, "--shard", "0", "--shards", str(SHARDS), "--samples", str(samples),
                   "--device", args.device, "--output-file", args.output_file, "--store", args.store])


def gate_v2_verdict(lists: dict, merged: dict, v1: dict, shards: list[dict]) -> dict:
    """gate.json (v2): every stated entry through ``vocab_gate.target_g1`` under ``GATE``; the passing ones are the fix targets v2 adds."""
    check_lists(lists)
    r = rule()
    if v1.get("rule") != r:
        raise SystemExit("v1's stored rule is not vocabulary_expansion.GATE")
    want = G.SMOKE_SAMPLES if lists["smoke"] else r["samples"]
    for s in shards:
        if s.get("samples") != want or s.get("draw") != G.GATE_DRAW or s.get("recipe") != G.RECIPE:
            raise SystemExit("a shard was not measured by v1's recipe at draw 200 with the lists file's sample count")
    targets = {e: G.target_g1(e, lists["stored_r5"], merged["targets"].get(e), r) for e in sorted(lists["lists"]["targets"])}
    fix_targets = sorted(e for e, t in targets.items() if t["passes"])
    return dict(kind=PROBE, void=False, smoke=lists["smoke"], extends=dict(lists["extends"]), entries=sorted(targets), rule=r,
                targets=targets, fix_targets=fix_targets, fix_targets_sha256=G.canonical_sha256(fix_targets),
                admitted={}, admitted_sha256=G.canonical_sha256({}), spelling_allowed=False, draw=G.GATE_DRAW, recipe=G.RECIPE,
                samples=shards[0]["samples"], environment=shards[0]["environment"], measured_by=shards[0]["code_digest"],
                lists_sha256=shards[0]["lists_sha256"], inputs=lists["inputs"], note=NOTE)


def check_declared(declared: str | None, *, rule_text: str | None = None) -> str:
    """A full run's declaration: the declaring commit (40 hex digits; ``runpod/fleet/vocab_gate_v2.sh`` ``V2_DECLARED``) and a rule file
    stamped declared (not the draft). Empty: refused."""
    import re
    if not declared or not re.fullmatch(r"[0-9a-f]{40}", declared):
        raise SystemExit(f"--declared {declared!r}: a full run needs V2_DECLARED, the full commit that declares {RULE_FILE}")
    text = (ROOT / RULE_FILE).read_text() if rule_text is None else rule_text
    head = text.split("\n\n", 2)[1] if text.count("\n\n") >= 2 else ""
    if not head.startswith("**Declared") or "DRAFT" in head:
        raise SystemExit(f"{RULE_FILE} is not stamped declared: the rule is a draft")
    return declared


def run_verdict(args) -> int:
    from tok_probes import write_report_once
    store = open_store(args.store)
    raw = Path(args.lists).read_bytes()
    lists = json.loads(raw)
    check_lists(lists)
    shards = [json.loads(p.read_bytes()) for p in sorted(Path(args.shards_dir).glob("run-shard-*.json"))]
    merged = G.merge_shards(shards, lists)
    if any(s["lists_sha256"] != hashlib.sha256(raw).hexdigest() for s in shards):
        raise SystemExit("the shards measured another lists file")
    gate = gate_v2_verdict(lists, merged, v1_gate(store), shards)
    gate["declared"] = None if lists["smoke"] else check_declared(args.declared)
    gate["code_digest"] = code_digest()
    write_report_once(Path(args.output_file), gate)
    print(json.dumps(dict(gate="written", entries=len(gate["entries"]))), flush=True)       # no score, no pass count
    return 0


def run_preflight(args) -> int:
    """Before the full run: declared (``check_declared``); v2's gate.json must not stand, and no full run may have started before (any key
    under ``runs/`` or ``partial/<run>/full/``): v2 runs once. No void marker, nothing outside the kept folders."""
    check_declared(args.declared)
    store = open_store(args.store)
    base = PREFIX + "/"
    keys = store.list(base)
    if GATE_KEY in keys:
        raise SystemExit(f"{GATE_KEY} stands: v2 is done; nothing is measured again (write-once)")
    earlier = [k for k in keys if k.startswith(base + "runs/") or
               (k.startswith(base + "partial/") and k[len(base + "partial/"):].split("/")[1:2] == ["full"])]
    if earlier:
        raise SystemExit(f"{earlier[0]}: a full run already started under {PREFIX}/; v2 runs once (a rerun needs a new rule and prefix)")
    if any(k.startswith(base + "void/") for k in keys):
        raise SystemExit("v2 is void: a rerun needs a new rule and a new prefix")
    stray = [k for k in keys if k[len(base):].split("/", 1)[0] not in ("smoke", "partial", "logs", "runs")]
    if stray:
        raise SystemExit(f"{stray[0]} stands outside v2's folders")
    v1_gate(store)
    print(json.dumps(dict(preflight="clear", code_digest=code_digest())), flush=True)
    return 0


def run_upload(args) -> int:
    """Write-once upload under ``PREFIX``: any stored key refuses the whole upload (``--partial``: stored keys are skipped)."""
    store = open_store(args.store)
    prefix = args.prefix.rstrip("/")
    if prefix != PREFIX and not prefix.startswith(PREFIX + "/"):
        raise SystemExit(f"{prefix}: v2 uploads under {PREFIX}/ only")
    paths = [q for q in Path(args.out_dir).rglob("*.json") if q.is_file() and ".tmp" not in q.name]
    rels = sorted((str(q.relative_to(args.out_dir)) for q in paths), key=G.upload_rank)
    keys = [(Path(args.out_dir) / rel, f"{prefix}/{rel}") for rel in rels]
    if not keys:
        print(json.dumps(dict(uploaded=0)), flush=True)
        return 0 if args.partial else 1
    taken = {k for _, k in keys if store.exists(k)}
    if taken and not args.partial:
        raise SystemExit(f"{sorted(taken)[0]} exists (write-once); nothing uploaded")
    for q, k in keys:
        if k not in taken:
            store.put(k, q.read_bytes())
    print(json.dumps(dict(uploaded=len(keys) - len(taken), kept=len(taken))), flush=True)
    return 0


def run_upload_log(args) -> int:
    store = open_store(args.store)
    if store.exists(args.key):
        raise SystemExit(f"{args.key} exists (write-once)")
    store.put(args.key, Path(args.file).read_bytes())
    return 0


# ---- the union a future candidate reads -------------------------------------------------------------------------------------------

SPELLING_KEYS = ("spelling_allowed", "letters_passing", "names", "names_sha256")


def union_gates(v1: dict, v2: dict, *, v1_sha256: str | None = None) -> dict:
    """v1's and v2's fix targets united, v1's admitted entries unchanged (v2 admits none). Refused: a void or smoke gate, a v2 that
    extends another v1, a v2 entry outside the stated list or with a v1 G1 record (v2 never re-judges v1), a hash that is not its own
    list, or a v2 that admits anything or decides spelling. v1's ``spelling_allowed``, ``letters_passing``, ``names`` and ``names_sha256``
    pass through unchanged. The result never holds fewer entries than v1. ``v1_sha256``: v1's pinned SHA-256 by default."""
    v1_sha256 = V1_GATE[1] if v1_sha256 is None else v1_sha256
    for name, g, kind in (("v1", v1, G.PROBE), ("v2", v2, PROBE)):
        if g.get("kind") != kind or g.get("void") is not False or g.get("smoke") is not False:
            raise SystemExit(f"{name} is not a stored, non-void {kind} gate")
        if G.canonical_sha256(g["fix_targets"]) != g.get("fix_targets_sha256"):
            raise SystemExit(f"{name}'s fix targets are not their own hash")
        if G.canonical_sha256(g["admitted"]) != g.get("admitted_sha256"):
            raise SystemExit(f"{name}'s admitted entries are not their own hash")
    if v2.get("extends") != dict(key=V1_GATE[0], sha256=v1_sha256):
        raise SystemExit("v2 extends another gate than this v1")
    if v2["admitted"]:
        raise SystemExit("v2 admits no entry: it measures G1 targets only")
    if v2.get("rule") != v1.get("rule"):
        raise SystemExit("v2 was judged under another rule than v1")
    outside = sorted(set(v2["targets"]) - set(ENTRIES))
    if outside:
        raise SystemExit(f"{outside}: outside v2's stated list")
    overlap = sorted(set(v2["targets"]) & g1_recorded(v1))
    if overlap:
        raise SystemExit(f"{overlap}: v2 re-judges a v1 entry")
    if not set(v2["fix_targets"]) <= {e for e, t in v2["targets"].items() if t.get("passes") is True}:
        raise SystemExit("v2's fix targets are not its passing targets")
    if v2.get("spelling_allowed") is not False:
        raise SystemExit("v2 decides no spelling")
    fix_targets = sorted(set(v1["fix_targets"]) | set(v2["fix_targets"]))
    spelling = {k: v1[k] for k in SPELLING_KEYS if k in v1}            # v1's letter check and name list, unchanged
    return dict(fix_targets=fix_targets, fix_targets_sha256=G.canonical_sha256(fix_targets), admitted=dict(v1["admitted"]),
                admitted_sha256=v1["admitted_sha256"], v1_fix_targets_sha256=v1["fix_targets_sha256"], **spelling,
                sources=[dict(key=V1_GATE[0], sha256=v1_sha256), dict(key=GATE_KEY, sha256=None)])


def stored_union(store, v2_sha256: str) -> dict:
    """``union_gates`` of the two stored gates, both pinned by SHA-256, with no void marker under either prefix."""
    if store.list(f"{PREFIX}/void/"):
        raise SystemExit("v2 is void")
    v1 = v1_gate(store)
    v2 = json.loads(G.pinned(store, (GATE_KEY, v2_sha256)))
    out = union_gates(v1, v2, v1_sha256=V1_GATE[1])
    out["sources"][1]["sha256"] = v2_sha256
    return out


def run_union(args) -> int:
    out = stored_union(open_store(args.store), args.v2_sha256)
    print(json.dumps(dict(union="ok", fix_targets_sha256=out["fix_targets_sha256"], admitted_sha256=out["admitted_sha256"])), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--entries")
    li = sub.add_parser("lists")
    li.add_argument("--output-file", required=True)
    li.add_argument("--smoke", action="store_true")
    li.add_argument("--entries", required=True)
    r = sub.add_parser("run")
    r.add_argument("--lists", required=True)
    r.add_argument("--samples", type=int, help="default: the rule's 16, or the smoke's 4 for a smoke lists file")
    r.add_argument("--device", default="cuda")
    r.add_argument("--output-file", required=True)
    v = sub.add_parser("verdict")
    v.add_argument("--lists", required=True)
    v.add_argument("--shards-dir", required=True)
    v.add_argument("--output-file", required=True)
    v.add_argument("--declared")
    pf = sub.add_parser("preflight")
    pf.add_argument("--declared")
    u = sub.add_parser("upload")
    u.add_argument("--out-dir", required=True)
    u.add_argument("--prefix", required=True)
    u.add_argument("--partial", action="store_true")
    log = sub.add_parser("upload-log")
    log.add_argument("--file", required=True)
    log.add_argument("--key", required=True)
    un = sub.add_parser("union")
    un.add_argument("--v2-sha256", required=True)
    for q in (pl, li, r, v, pf, u, log, un):
        q.add_argument("--store", default="r2")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return {"plan": run_plan, "lists": run_lists, "run": run_run, "verdict": run_verdict, "preflight": run_preflight,
            "upload": run_upload, "upload-log": run_upload_log, "union": run_union}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
