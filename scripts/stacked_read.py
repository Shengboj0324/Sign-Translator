"""Stacked candidate read (rule DRAFT: ``reports/stacked_read_rule.md``): on fresh sentences no instrument has read, does the base form
plus every lever that passed its own declared read keep (and raise) instrument v1's likelihood margin over blank at predicted timing? Its
result is the RC0 headline. Eval only: nothing trains; the only generation is the read's own word caches (the official recipe).

**The rule is ``reports/stacked_read_rule.md``.** A declared read refuses to start unless that file exists, does not read as a draft or as not
yet declared in its first 4,000 bytes, and its SHA-256 is the one the job is given (``STK_DECLARED``; ``tok_rt_read.check_declared``). This code
computes the rule's conditions and changes none of them.

**Base and levers, mechanical from stored verdicts** (``make_plan``; fixed before any of those verdicts exists):
- base: W5's adopted arm, else the official form (``w2b_finger_read.base_arm``, the same function W2(b) uses);
- F, the finger filter: W2(b)'s verdict adopts E or W (on this base) -> that filter; none, or void -> no F;
- C, draw consensus over each group of 8 draws: the declared levers-2-and-3 re-read on W5's draws (plan commit ``CONSENSUS_DECLARED``) names
  lever 2 a candidate -> C; closed, unresolved or void -> no C;
- V, the vocabulary expansion: ``gate.json`` stands and is not void -> V (free fixes on the gate's G1 targets, the admitted entries, names
  spelled only if the letter check allows); void -> no V.
A missing verdict refuses the plan: no lever is dropped by reading early.

**Sentences** (``sentence-set``): the 2M-Flores-ASL *dev* English sentences (FLORES-200 dev) that no instrument has read: those whose text is
not the text of any clip of the cross-domain manifest instrument v2's G4 read, and not the text of any How2Sign record (every partition). No
FLORES devtest sentence is used. 359 sentences, all of them, in FLORES id order (``SET_SHA``). Section 3 of the rule gives the eligibility
argument: How2Sign val holds no eligible row outside D20, the rater draw, C20 and the reserve.

**Draws** 201-232, fresh, the official recipe (``round20_word_cache.py run --draw K --entries-file``: W14b, gains on, best of 16 by v3d),
four groups of 8 (``GROUPS``) for C. Four pods read 8 draws each (``PODS``).

**Per draw** (``run-draw``): every form the plan names (``FORM_NAMES``: B, and B+F, B+V, B+F+V as included) composed at predicted timing
from that draw's cache (``compose_forms``: ``round15_stage2.render_form`` on ``round20_lib.cached_material``, the path of
``rc_translate.compose`` and the rater export), read by v1 (hypothesis, own and deranged reference log-likelihood per token), its blank at
the form's own length, recogniser v2 spotting (own and next-sentence words), the six span readings, and the consensus points (v1-view,
normalised) stored per form. ``control`` checks the draw's structure. Uploads go to ``draws/draw<K>/``, control.json last.

**Consensus** (``consensus --group g``, CPU, after a group's 8 draws are final): per form family, per sentence, the draw nearest the other seven
(frame-aligned body and hand distances, each divided by its median over every pair of the group, averaged: ``scripts/phase3/lever23.py``).

**Verdict** (``verdict``): primary, guards, second read and ablation (``conditions``, ``ablation``), two-way bootstrap (``BOOT``). Units are
the 32 draws, or the 4 groups when C is in the row; a grouped row decides on the envelope of the two-way bootstrap and a t interval
over the groups (``decision_bound``).

    python scripts/stacked_read.py sentence-set --output-file F
    python scripts/stacked_read.py inputs --expect-gpu NVIDIA_L40S --set-file W/set.json [--upload-set]
    python scripts/stacked_read.py entries --output-file W/entries.json [--smoke]
    python scripts/stacked_read.py plan --output-file W/plan.json
    python scripts/stacked_read.py preflight --declared-sha SHA --prefix D --pod 0 --out-dir W/out --todo-file W/todo.txt [--rerun-cause T]
    python scripts/stacked_read.py start --prefix D --run <UTC>p0 --out-dir W/out
    python scripts/stacked_read.py run-draw --draw K --plan W/plan.json --entries W/entries.json --output-dir W/out/draw<K>
    python scripts/stacked_read.py control --draw K --plan W/plan.json --dir W/out/draw<K> --output-file W/out/draw<K>/control.json
    python scripts/stacked_read.py smoke-check --plan W/plan.json --output-file W/smoke/check.json
    python scripts/stacked_read.py consensus --group g --prefix D --plan W/plan.json --output-file W/consensus/group<g>.json
    python scripts/stacked_read.py verdict --declared-sha SHA --prefix D --output-file W/verdict/verdict.json
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import vocab_gate as G  # noqa: E402

PROBE = "stacked-read"
JOB_FILE = "runpod/fleet/stacked_read.sh"
RULE = ROOT / "reports" / "stacked_read_rule.md"
EXTRA_FILES = (JOB_FILE, "reports/stacked_read_rule.md", G.JOB_FILE)
O = G.O
PREFIX = f"{O}/round20/stacked-read"
# ---- the fresh sentences ------------------------------------------------------------------------------------------------------
FLORES_DEV = ("acquisition/2026-10-30-v1/2m-flores-asl/files/data/dev/metadata.csv",
              "6974542d7160d9c9f6fe9c08e90f07f69c2edf9f4b0651eefb37e6ae45263c96")
G4_MANIFEST = ("acquisition/2026-10-30-v1/2m-flores-asl/2m-flores-asl-v1/manifest.json",
               "cd78068d37b2c3c321c5383ea4decbf015ba03ab1046df938c5f0fbc270bb6f9")
G4_REPORT = (f"{O}/instrument-v2/acceptance-first-gates.json", None)     # names the manifest it read; its figures are not opened
SET_NAME = "flores-dev-unread"
SET_KEY = f"{PREFIX}/inputs/fresh-set.json"
SET_SHA = "ffc1449c139b01f176669b791df353e81302ad9a86c601e2145c151d92c8a6c2"   # `sentence-set`, built 2026-12-21 from the pinned inputs
SET_SENTENCES = 359
# ---- draws, groups, pods ------------------------------------------------------------------------------------------------------
DRAWS = tuple(range(201, 233))
GROUPS = {g: tuple(range(193 + 8 * g, 201 + 8 * g)) for g in (1, 2, 3, 4)}       # 201-208, 209-216, 217-224, 225-232
PODS = {p: DRAWS[p::4] for p in range(4)}
SMOKE_DRAW = 199                                     # the smoke's word samples: a draw number no read uses
SMOKE_SENTENCES = 5                                  # How2Sign c02 train sentences (no evaluation set), as tok-rt's smoke
CHECK_CLIPS = 32                                     # a10's first 32 D20 sentences, one translator batch: motion and blank only
CACHE_N = 16
# ---- stored verdicts the plan reads -------------------------------------------------------------------------------------------
W5_VERDICT = f"{O}/round20/w5-variants/w5-verdict.json"
W2B_VERDICT = f"{O}/round20/w2b-fingers/verdict.json"
W2B_RULE_SHA = "f83f419c983b890387b96bb34861aa05b43da82bbfc6f5d040f506bce4f637a5"      # reports/w2b_finger_rule.md, declared 12-21 10:52 UTC
CONSENSUS_VERDICT = f"{O}/round20/levers23-w5/verdict.json"
CONSENSUS_DECLARED = "913593177629f5adc04aca2781d4e3c1fec466de"                     # plan commit 9135931, levers 2 and 3 declared
# The reviewed levers-2/3 script (scripts/lever23_w5_read.py at main 1d1ca95, two independent reviews): its code digest. The re-read runs
# from a frozen worktree at that commit, so a version changed after review cannot write a verdict this plan accepts (rule B3).
CONSENSUS_REVIEWED_DIGEST = "32ad6947de290e7846ecbcd7670033406f5d13ca3a0c3c0d946157c5fc48a332"
CONSENSUS_OUTCOMES = ("candidate", "closed", "unresolved")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
A10_CACHE = (f"{O}/round20/phase-a/cache-w14b-r10/index.json", "d316d544b3a76099e6b5960a8c521ec57aa232f583379b09043b8ec17fc9756a")
A10_SHARD = (f"{O}/round20/phase-a/a10-predicted-gains-r10-shard0.json", "659b4f0050e19c0e27e5f924dc56f172ffe9d726330fc1246ebbe886b56cbc49")
MODEL_SHA = "42389ca48d48ac9923843557d66cd3e98c0faf0d5df54a3d5752ddb41f4e6f21"
DURATION_PIN = (-0.083, 0.3691, 18289)
# ---- forms ---------------------------------------------------------------------------------------------------------------------
LEVERS = ("F", "C", "V")                             # finger filter, draw consensus, vocabulary
COMPOSED_LEVERS = ("F", "V")                         # levers that change a draw's composed state; C chooses between draws
VARIANT = "core_crossfade"
# ---- the rule's constants (reports/stacked_read_rule.md); changed only before the declaration ---------------------------------
NI_MARGIN = .015                                     # primary: likelihood margin over blank, non-inferiority (W5's margin)
SPECIFIC_MARGIN = .015                               # guard: sentence-specific margin (W2(b)'s)
BLEU_MARGIN = .50                                    # guard: BLEU non-inferiority (W5's margin)
SPOT_FLOOR = -.02                                    # guard: recogniser v2 spotting (W5's and A5's)
ALPHA = .025                                         # one-sided; one stacked comparison, so no multiplicity correction
BOOT = 10000
LIKELIHOOD_TOLERANCE = 1e-3
KEPT_FOLDERS = ("smoke", "partial", "logs", "void", "started", "inputs", "caches", "draws", "consensus")
DECLARED_LINE = re.compile(r"^\**Declared (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) UTC", re.M | re.I)
NOT_DECIDED = "eval only: the declared rule's outcome, computed here; nothing trains; report only for raters"


def form_name(levers) -> str:
    """"B", or "B+" and the levers in ``LEVERS`` order ("B+F+V", "B+C")."""
    chosen = [x for x in LEVERS if x in set(levers)]
    return "+".join(["B"] + chosen)


def composed_of(levers) -> str:
    """The composed form a lever set reads: its composed levers only (C chooses between the draws of that form)."""
    return form_name([x for x in levers if x in COMPOSED_LEVERS])


@functools.lru_cache(maxsize=1)
def code_digest() -> str:
    from signtranslator.eval import provenance
    try:
        return provenance.code_digest(extra_files=EXTRA_FILES)
    except OSError as error:
        raise SystemExit(f"no code digest ({error}): a read that cannot name its code is void")


def rule_sha256() -> str:
    try:
        return hashlib.sha256(RULE.read_bytes()).hexdigest()
    except OSError as error:
        raise SystemExit(f"no rule file ({error})")


def declared_time(rule: Path = RULE) -> str | None:
    m = DECLARED_LINE.search(rule.read_text()[:4000])
    return f"{m.group(1)} UTC" if m else None


def check_declared(sha: str | None, *, rule: Path = RULE) -> str:
    import tok_rt_read as T
    if not sha:
        raise SystemExit("no declared rule: set STK_DECLARED to the SHA-256 of reports/stacked_read_rule.md")
    return T.check_declared(sha, rule=rule)


def open_store(spec: str):
    from train_text_to_motion import make_store
    return make_store(spec)


def last_modified(store, key: str) -> str | None:
    """The stored object's LastModified (UTC): main's ``w2b_finger_read.last_modified`` (R2Store.s3 is a property, the client)."""
    import w2b_finger_read as W2B
    return W2B.last_modified(store, key)


# ---- the fresh sentence set ------------------------------------------------------------------------------------------------------

def flores_rows(csv_raw: bytes) -> list[dict]:
    import csv
    import io
    rows = list(csv.DictReader(io.StringIO(csv_raw.decode("utf-8"))))
    if not rows or any(set(("id", "sentence", "domain")) - set(r) for r in rows[:1]):
        raise SystemExit("not the 2M-Flores-ASL metadata")
    return rows


def eligible_sentences(dev_rows: list[dict], read_texts: set, how2sign_texts: set) -> tuple[list[dict], dict]:
    """(eligible rows in FLORES id order, counts): one row per normalised text (the lowest id), outside every text instrument v2's G4 read
    and every How2Sign text."""
    from round20_lib import text_key
    seen, out, counts = set(), [], dict(rows=len(dev_rows), duplicate=0, read_by_g4=0, how2sign=0, empty=0)
    for r in sorted(dev_rows, key=lambda r: int(r["id"])):
        k = text_key(r["sentence"])
        if not k:
            counts["empty"] += 1
            continue
        if k in seen:
            counts["duplicate"] += 1
            continue
        seen.add(k)
        if k in read_texts:
            counts["read_by_g4"] += 1
            continue
        if k in how2sign_texts:
            counts["how2sign"] += 1
            continue
        out.append(r)
    counts["eligible"] = len(out)
    return out, counts


def set_payload(rows: list[dict], counts: dict) -> dict:
    return dict(kind=f"{PROBE}-sentence-set", set=SET_NAME, source="2M-Flores-ASL dev (FLORES-200 dev English)",
                rule=("every FLORES dev sentence (one per normalised text) whose text is not that of any clip of the cross-domain manifest "
                      f"instrument v2's G4 read ({G4_MANIFEST[1][:8]}) nor of any How2Sign record of r10 ({G.R10[1][:8]}); FLORES devtest unused"),
                pins=dict(metadata=FLORES_DEV[1], g4_manifest=G4_MANIFEST[1], r10=G.R10[1]), counts=counts, sentences=len(rows),
                records=[dict(id=f"flores-dev-{int(r['id'])}", text=r["sentence"], domain=r.get("domain")) for r in rows])


def set_bytes(payload: dict) -> bytes:
    return json.dumps(payload, indent=1, sort_keys=True).encode()


def build_set(store) -> bytes:
    from round20_lib import text_key
    dev = flores_rows(G.pinned(store, FLORES_DEV))
    read = json.loads(G.pinned(store, G4_MANIFEST))
    read_texts = {text_key(r["text"]) for r in read["records"]}
    m10 = G.manifest_at(store, G.R10)
    h2s = {text_key(r["text"]) for r in m10["records"] if r.get("corpus") == G.H2S and r.get("text")}
    rows, counts = eligible_sentences(dev, read_texts, h2s)
    if len(rows) != SET_SENTENCES:
        raise SystemExit(f"{len(rows)} eligible sentences, not {SET_SENTENCES}")
    return set_bytes(set_payload(rows, counts))


def load_set(store) -> dict:
    """The pinned fresh set (stored write-once by ``inputs``)."""
    if SET_SHA == "PENDING":
        raise SystemExit("SET_SHA is not pinned: run sentence-set and commit its SHA-256 before any job")
    return json.loads(G.pinned(store, (SET_KEY, SET_SHA)))


def fresh_set(store) -> dict:
    """The fresh set: the stored one (pinned), or, before ``inputs`` stores it (the gate job runs first), rebuilt from its pinned inputs
    and held to the same pin."""
    if store.exists(SET_KEY):
        return load_set(store)
    data = build_set(store)
    if hashlib.sha256(data).hexdigest() != SET_SHA:
        raise SystemExit(f"the fresh set rebuilt has SHA-256 {hashlib.sha256(data).hexdigest()}, not the pinned {SET_SHA}")
    return json.loads(data)


def run_sentence_set(args) -> int:
    data = build_set(open_store(args.store))
    with open(args.output_file, "xb") as f:
        f.write(data)
    print(json.dumps(dict(sentence_set=args.output_file, sha256=hashlib.sha256(data).hexdigest(), sentences=SET_SENTENCES)), flush=True)
    return 0


def run_inputs(args) -> int:
    """Before any spend: the GPU type, the set rebuilt to its pin (stored write-once, or the stored one byte-identical), the code digest."""
    import parent_controls as PC
    PC.check_gpu(args.expect_gpu)
    store = open_store(args.store)
    data = build_set(store)
    if hashlib.sha256(data).hexdigest() != SET_SHA:
        raise SystemExit(f"the fresh set rebuilt has SHA-256 {hashlib.sha256(data).hexdigest()}, not the pinned {SET_SHA}")
    if store.exists(SET_KEY):
        if store.get(SET_KEY) != data:
            raise SystemExit(f"{SET_KEY} stands with other bytes")
    elif args.upload_set:
        store.put(SET_KEY, data)
    Path(args.set_file).write_bytes(data)
    print(json.dumps(dict(inputs="clear", code_digest=code_digest(), sentence_set=SET_SHA[:8])), flush=True)
    return 0


# ---- the gate's options, the vocabulary and the cache entries ---------------------------------------------------------------------

def load_gate(store) -> dict | None:
    """The stored gate, counted void when any of the gate's void markers stands (a rerun whose gate.json differed)."""
    if not store.exists(G.GATE_KEY):
        return None
    gate = json.loads(store.get(G.GATE_KEY))
    voids = G.gate_voids(store)
    return dict(gate, void=True, void_markers=voids) if voids else gate


def check_gate(gate: dict) -> None:
    if gate.get("kind") != G.PROBE or gate.get("smoke") or gate.get("draw") != G.GATE_DRAW or gate.get("samples") != 16:
        raise SystemExit(f"{G.GATE_KEY} is not the gate job's full measurement")
    if not gate.get("void") and G.canonical_sha256(gate["admitted"]) != gate.get("admitted_sha256"):
        raise SystemExit("gate.json's admitted list does not match its own hash")
    if (gate.get("fresh_set") or {}).get("sha256") != SET_SHA:
        raise SystemExit("gate.json named another fresh set: its name list is not this read's")


def resources(store, gate: dict | None) -> dict:
    """The vocabulary (r10 plus the admitted entries at their r14b seconds), the spelling inputs and the expansion options of ``gate``."""
    m10, m14 = G.manifest_at(store, G.R10), G.manifest_at(store, G.R14B)
    r10, _ = G.vocabularies(m10, m14)
    lexicon, no_sign = G.spelling_inputs(m10, m14, G.pinned(store, G.ASLLEX))
    opts = G.expansion_options(gate, lexicon, no_sign) if gate else {}
    admitted = dict(opts.get("extra_vocab") or {})
    return dict(r10=r10, vocab=dict(r10, **admitted), admitted=admitted, options=opts, manifest=m10)


def selection(text: str, r10: dict, options: dict | None) -> tuple[list, list, list]:
    """(rows, words, groups) of one sentence: the official selection (no options) or the expanded one."""
    from round15_compose_eval import stage1_selection
    from signtranslator.generation.vocabulary_expansion import words_and_groups
    if not options:
        details, words = stage1_selection([text], r10)
        return details[0], words[0], [None] * len(words[0])
    details, _ = stage1_selection([text], r10, options)
    words, groups = words_and_groups(details[0])
    return details[0], words, groups


def cache_entries(texts, res: dict) -> dict:
    """{entry: typical seconds}: every word any form of these sentences signs (official and expanded selections)."""
    out = {}
    for t in texts:
        for opts in ({}, res["options"]):
            _, words, _ = selection(t, res["r10"], opts)
            for w in words:
                out[w] = float(res["vocab"][w])
    return dict(sorted(out.items()))


def smoke_texts(store) -> list[dict]:
    """The smoke's sentences: the first ``SMOKE_SENTENCES`` How2Sign c02 train records in manifest order (no evaluation set)."""
    m10 = G.manifest_at(store, G.R10)
    rows = [r for r in m10["records"] if r.get("corpus") == G.H2S and r.get("partition") == "train" and r.get("signer_component") == "c02"
            and r.get("text")][:SMOKE_SENTENCES]
    return [dict(id=f"smoke-{r['sign']}", text=r["text"]) for r in rows]


def run_entries(args) -> int:
    from tok_probes import write_report_once
    store = open_store(args.store)
    gate = load_gate(store)
    if gate is None:
        raise SystemExit(f"{G.GATE_KEY} is not stored: the cache entries need the gate")
    check_gate(gate)
    res = resources(store, gate)
    records = smoke_texts(store) if args.smoke else load_set(store)["records"]
    entries = cache_entries([r["text"] for r in records], res)
    payload = dict(kind=f"{PROBE}-entries", smoke=args.smoke, entries=entries, letters_unlabelled=True,
                   gate_sha256=hashlib.sha256(store.get(G.GATE_KEY)).hexdigest(), set_sha256=None if args.smoke else SET_SHA,
                   sentences=[r["id"] for r in records])
    write_report_once(Path(args.output_file), payload)
    if getattr(args, "store_key", None):        # every pod's caches hold one entry list: stored write-once, else byte-identical
        data = Path(args.output_file).read_bytes()
        if store.exists(args.store_key):
            if store.get(args.store_key) != data:
                raise SystemExit(f"{args.store_key} stands with other entries")
        else:
            store.put(args.store_key, data)
    print(json.dumps(dict(entries=len(entries))), flush=True)
    return 0


# ---- the plan: base and levers from stored verdicts ---------------------------------------------------------------------------

def stored_json(store, key: str) -> tuple[dict | None, bytes | None]:
    if not store.exists(key):
        return None, None
    raw = store.get(key)
    return json.loads(raw), raw


def finger_lever(w2b: dict | None, base: str):
    """F from W2(b)'s stored verdict: (hz, order) of the adopted filter, or None. Missing or not the declared read: refused."""
    import w2b_finger_read as W2B
    if w2b is None:
        raise SystemExit(f"{W2B_VERDICT} is not stored: the plan waits for W2(b)'s verdict")
    if w2b.get("kind") != f"{W2B.PROBE}-verdict" or w2b.get("declared_rule_sha256") != W2B_RULE_SHA:
        raise SystemExit(f"{W2B_VERDICT} is not W2(b)'s declared verdict")
    if w2b.get("base_arm") != base:
        raise SystemExit(f"W2(b) read the filters on {w2b.get('base_arm')!r}, not this base {base!r}")
    if w2b.get("void"):
        return None
    adopted = w2b.get("adopted")
    if adopted is None:
        return None
    if adopted not in W2B.FILTERS:
        raise SystemExit(f"W2(b) adopted {adopted!r}, not one of its filters")
    return list(W2B.FILTERS[adopted])


def consensus_lever(verdict: dict | None, base: str) -> bool:
    """C from the declared levers-2-and-3 re-read on W5's draws: lever 2 a candidate (on this base) -> True."""
    if verdict is None:
        raise SystemExit(f"{CONSENSUS_VERDICT} is not stored: the plan waits for the consensus re-read")
    if verdict.get("kind") != "levers23-w5-verdict" or verdict.get("declared") != CONSENSUS_DECLARED:
        raise SystemExit(f"{CONSENSUS_VERDICT} is not the declared levers-2-and-3 re-read")
    if not SHA256.match(str(verdict.get("code_digest") or "")):
        raise SystemExit(f"{CONSENSUS_VERDICT} names no code digest: the script that wrote it cannot be named (B3)")
    if verdict["code_digest"] != CONSENSUS_REVIEWED_DIGEST:
        raise SystemExit(f"{CONSENSUS_VERDICT} was written by code other than the reviewed levers-2/3 script (B3)")
    if verdict.get("decision_arm") != base:
        raise SystemExit(f"the consensus re-read decided on {verdict.get('decision_arm')!r}, not this base {base!r}")
    if verdict.get("void"):
        return False
    outcome = (verdict.get("lever2") or {}).get("outcome")
    if outcome not in CONSENSUS_OUTCOMES:
        raise SystemExit(f"the consensus re-read's lever 2 outcome is {outcome!r}")
    return outcome == "candidate"


def vocabulary_lever(gate: dict | None) -> bool:
    if gate is None:
        raise SystemExit(f"{G.GATE_KEY} is not stored: the plan waits for the gate")
    check_gate(gate)
    return not gate.get("void")


def levers_of(w5: dict | None, w2b: dict | None, consensus: dict | None, gate: dict | None) -> dict:
    """The base arm and the included levers (the rule's section 2), every one mechanical from its stored verdict."""
    import w2b_finger_read as W2B
    base = W2B.base_arm(w5)
    finger = finger_lever(w2b, base)
    levers = [x for x, on in (("F", finger is not None), ("C", consensus_lever(consensus, base)), ("V", vocabulary_lever(gate))) if on]
    return dict(base=base, base_options=W2B.ARMS[base], finger=finger, levers=levers, stacked=form_name(levers))


def forms_needed(levers) -> list[str]:
    """The composed forms each draw reads: B, each composed lever alone, and all composed levers together."""
    composed = [x for x in levers if x in COMPOSED_LEVERS]
    names = ["B"] + [form_name([x]) for x in composed] + ([form_name(composed)] if len(composed) > 1 else [])
    return list(dict.fromkeys(names))


def ablation_rows(levers) -> list[str]:
    """Report-only rows: each included lever alone, then all together (the stacked form)."""
    rows = [form_name([x]) for x in levers]
    return list(dict.fromkeys(rows + [form_name(levers)])) if levers else []


def make_plan(store) -> dict:
    w5, w5_raw = stored_json(store, W5_VERDICT)
    w2b, w2b_raw = stored_json(store, W2B_VERDICT)
    cons, cons_raw = stored_json(store, CONSENSUS_VERDICT)
    _, gate_raw = stored_json(store, G.GATE_KEY)
    gate = load_gate(store)
    chosen = levers_of(w5, w2b, cons, gate)
    sources = {}
    for name, key, raw in (("w5", W5_VERDICT, w5_raw), ("w2b", W2B_VERDICT, w2b_raw), ("consensus", CONSENSUS_VERDICT, cons_raw),
                           ("gate", G.GATE_KEY, gate_raw)):
        sources[name] = dict(key=key, sha256=hashlib.sha256(raw).hexdigest(), last_modified=last_modified(store, key))
    return dict(kind=f"{PROBE}-plan", smoke=False, **chosen, forms=forms_needed(chosen["levers"]), ablation=ablation_rows(chosen["levers"]),
                sources=sources, set_sha256=SET_SHA, draws=list(DRAWS), groups={str(g): list(d) for g, d in GROUPS.items()})


def smoke_plan() -> dict:
    """The smoke's plan: every composed path (B, B+F with filter E, B+V, B+F+V) on the official form; it reads no verdict and decides nothing."""
    import w2b_finger_read as W2B
    levers = ["F", "V"]
    return dict(kind=f"{PROBE}-plan", smoke=True, base="official", base_options=W2B.ARMS["official"], finger=list(W2B.FILTERS["E"]),
                levers=levers, stacked=form_name(levers), forms=forms_needed(levers), ablation=ablation_rows(levers), sources={},
                set_sha256=None, draws=[SMOKE_DRAW], groups={})


def run_plan(args) -> int:
    from tok_probes import write_report_once
    plan = smoke_plan() if args.smoke else make_plan(open_store(args.store))
    write_report_once(Path(args.output_file), plan)
    print(json.dumps(dict(plan="written", forms=len(plan["forms"]))), flush=True)        # no lever named in stdout
    return 0


# ---- composition ---------------------------------------------------------------------------------------------------------------

def bundle(store, res: dict) -> dict:
    """The stage-2 model (pinned), the core fractions (the admitted entries' own excluded: their cores take the pooled fraction), the
    plan model (the admitted entries' annotated timing excluded: a new entry's timing is its own), the duration fit (pinned)."""
    import round15_stage2_fit as fit
    from signtranslator.generation.compositional import ROUND15_CORPORA
    from signtranslator.generation.composition_v2 import fit_duration_model
    model, _ = fit.fit_model(store, G.R10[0], G.R10[1], ROUND15_CORPORA)
    if model["sha256"] != MODEL_SHA:
        raise SystemExit(f"the stage-2 model is {model['sha256']}, not the declared {MODEL_SHA}")
    fractions = fit.sign_fractions(res["manifest"], res["r10"])
    duration = fit_duration_model(res["manifest"])
    if (duration["partition"], duration["intercept"], duration["slope"], duration["records"]) != ("train",) + DURATION_PIN:
        raise SystemExit(f"the duration model is {duration}, not the declared {DURATION_PIN}")
    new = set(res["admitted"])
    plan_model = dict(model, timing=dict(model["timing"], annotated={k: v for k, v in model["timing"]["annotated"].items() if k not in new}))
    fractions = dict(fractions, entries={k: v for k, v in fractions["entries"].items() if k not in new})
    return dict(model=model, plan_model=plan_model, fractions=fractions, duration=duration)


def compose_one(b: dict, res: dict, states: dict, text: str, words, groups, rows, *, margin: float, cap, sample_id: str):
    """(state, plan record) of one sentence's words at predicted timing: ``rc_translate.compose``'s path, with spelled-word groups."""
    from functools import partial
    import round15_stage2 as r2
    from round20_lib import cached_material
    from signtranslator.generation.compositional import CORE_RULE
    from signtranslator.generation.composition_v2 import predicted_seconds
    planned = r2.plan_words(words, b["plan_model"], res["vocab"], rows=rows)
    job = dict(mode="core_crossfade", words=list(words), generate=planned["generate"], targets=planned["targets"],
               weights=planned["weights"], block="matched")
    if any(g is not None for g in groups):
        job["groups"] = list(groups)
    cores = partial(r2.sign_core, fractions=b["fractions"], margin=margin, tighten=False)
    material = cached_material(job, states, cores=cores, rule=dict(CORE_RULE, margin=margin))
    seconds = predicted_seconds(b["duration"], text)
    state, fp = r2.render_form(material, job, seconds, b["model"], timing="sign-fitted", total_fit="pad", sample_id=sample_id,
                               squeeze_cap=cap)
    return state, dict(frames=fp["frames"], fit=fp["fit"], **({"squeeze_cap": fp["squeeze_cap"]} if "squeeze_cap" in fp else {}))


def predicted_frames(b: dict, text: str) -> int:
    from signtranslator.generation.composition_v2 import predicted_seconds
    from signtranslator.generation.compositional import FPS
    return max(1, int(round(predicted_seconds(b["duration"], text) * FPS)))


def blank_template(store, manifest):
    """The blank's layout: a How2Sign state with every channel removed (``evaluate_text_to_motion.blanked``, as the evaluation's blank),
    from the first c02 train record in manifest order. Only the layout survives blanking, and every How2Sign state shares it, so the blank
    at a sentence's predicted length is the one the evaluation builds from that sentence's own clip (the pod's check holds it to a10's)."""
    from evaluate_text_to_motion import at_rate, blanked, load_state
    from signtranslator.generation.compositional import FPS
    r = next(r for r in manifest["records"] if r.get("corpus") == G.H2S and r.get("partition") == "train" and r.get("signer_component") == "c02"
             and r.get("text"))
    return blanked([at_rate(load_state(store, r["continuous"]["state_key"], r["continuous"]["state_sha256"]), FPS)])[0]


def blank_of(template, frames: int):
    """The blank at ``frames`` frames: the blanked template's first frame held (``round15_compose_eval.held``)."""
    import round15_compose_eval as CE
    return CE.held(template, frames)


def compose_forms(b: dict, res: dict, states: dict, records: list[dict], plan: dict, template) -> tuple[dict, dict]:
    """({form: [state per sentence]}, {form: [record per sentence]}). A sentence with no word is its blank at predicted length in that
    form. F filters the form's @predicted state; V changes only the selection (the official words of every sentence are kept, in order)."""
    from signtranslator.generation.composition_v2 import finger_filter_state
    margin, cap = (float(plan["base_options"][plan["base_options"].index("--core-margin") + 1]),
                   float(plan["base_options"][plan["base_options"].index("--core-squeeze-cap") + 1])
                   if "--core-squeeze-cap" in plan["base_options"] else None)
    out, rec = {f: [] for f in plan["forms"]}, {f: [] for f in plan["forms"]}
    for i, r in enumerate(records):
        composed = {}
        for f in plan["forms"]:
            vocab_on = "V" in f.split("+")
            key = "V" if vocab_on else "B"
            if key not in composed:
                rows, words, groups = selection(r["text"], res["r10"], res["options"] if vocab_on else None)
                if words:
                    s, fp = compose_one(b, res, states, r["text"], words, groups, rows, margin=margin, cap=cap,
                                        sample_id=f"round15-eval-{VARIANT}@predicted:{i}")
                else:
                    s, fp = None, dict(frames=predicted_frames(b, r["text"]), fit="empty")
                composed[key] = (s, fp, words, groups)
            s, fp, words, groups = composed[key]
            if s is not None and "F" in f.split("+"):
                hz, order = plan["finger"]
                s = finger_filter_state(s, hz, order=order)
            out[f].append(s)
            rec[f].append(dict(fp, words=list(words), groups=list(groups), empty=s is None))
    for f in plan["forms"]:
        out[f] = [s if s is not None else blank_of(template, rec[f][i]["frames"]) for i, s in enumerate(out[f])]
    return out, rec


# ---- reading one draw ------------------------------------------------------------------------------------------------------------

def consensus_points(state) -> tuple[np.ndarray, np.ndarray]:
    """The v1-view points lever 2 measures (normalised, y up) and their validity (``rc_translate.consensus_choice``'s)."""
    from signtranslator.data.keypoints2d import from_state, normalise
    p, valid = from_state(state)
    return np.asarray(normalise(p, valid, y_down=False), np.float32), np.asarray(valid, bool)


def save_points(path: Path, states) -> str:
    pts, val, offsets = [], [], [0]
    for s in states:
        p, v = consensus_points(s)
        pts.append(p)
        val.append(v)
        offsets.append(offsets[-1] + len(p))
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, points=np.concatenate(pts), valid=np.concatenate(val), offsets=np.asarray(offsets, np.int64))
    tmp.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_forms(store, forms: dict, texts: list[str], device: str, template) -> dict:
    """Per form and sentence: v1's hypothesis, own and deranged reference log-likelihood per token and token count; the own log-likelihood
    of the blank at the form's own length; recogniser v2's own-word and next-sentence recall; the six span readings. Translation and
    likelihood run per block of 32 sentences, as every stored read."""
    import torch
    import round15_compose_eval as CE
    from pilot_content_check import MIX_SHA
    from score_back_translation import load_translator, reference_log_likelihood, translate
    from sentence_exposure_diagnostic import derangement
    import sentence_word_spotting as sws
    import validate_sign_recognizer as vsr
    from evaluate_text_to_motion import at_rate
    n = len(texts)
    perm = derangement(n, 0)
    kp = json.loads(store.get(f"training-runs/{CE.TRANSLATOR_RUN}/best.json"))["checkpoint_key"]
    translator, kind = load_translator(store, kp, MIX_SHA)
    translator = translator.to(torch.device(device))
    out = {f: [dict() for _ in range(n)] for f in forms}
    blanks = {}
    for f, states in forms.items():
        for group in CE.blocks(range(n), 32):
            sts = [states[i] for i in group]
            for i, h in zip(group, translate(translator, kind, sts)):
                out[f][i]["hypothesis"] = h
            own = reference_log_likelihood(translator, kind, sts, [texts[i] for i in group])
            wrong = reference_log_likelihood(translator, kind, sts, [texts[perm[i]] for i in group])
            for i, a, w in zip(group, own, wrong):
                out[f][i].update(own=a["per_token"], deranged=w["per_token"], tokens=a["tokens"], frames=len(states[i].timestamps))
                blanks.setdefault((i, len(states[i].timestamps)), None)
    keys = sorted(blanks)
    for start in range(0, len(keys), 32):
        chunk = keys[start:start + 32]
        sts = [blank_of(template, frames) for i, frames in chunk]
        for (i, frames), a in zip(chunk, reference_log_likelihood(translator, kind, sts, [texts[i] for i, _ in chunk])):
            blanks[(i, frames)] = a["per_token"]
    for f in forms:
        for i in range(n):
            out[f][i]["blank_own"] = blanks[(i, out[f][i]["frames"])]
    del translator
    recogniser, labels, _ = vsr.load_model(store, "sign-recognizer-v2", device)
    index = {g: k for k, g in enumerate(labels)}
    words = [sws.sentence_labels(t, set(labels)) for t in texts]
    for f, states in forms.items():
        for i in range(n):
            pred = sws.window_predictions(recogniser, at_rate(states[i], CE.FPS), device, windows=CE.SPOT["windows"], hop=CE.SPOT["hop"],
                                          k=CE.SPOT["top_k"])
            own = sws.score_form([pred], [words[i]], index)[0]
            other = sws.score_form([pred], [words[(i + 1) % n]], index)[0]
            out[f][i].update(recall=own["recall"], recall_mismatched=other["recall"], wrist=CE.span_readings(states[i]))
    return out


def load_cache_states(store, index_key: str, index_sha: str) -> tuple[dict, dict]:
    """({entry: the chosen best-of-16 state}, the index), every state SHA-checked."""
    from evaluate_text_to_motion import load_state
    index = json.loads(G.pinned(store, (index_key, index_sha)))
    states = {}
    for row in index["entries"]:
        c = row["chosen"][str(CACHE_N)] if str(CACHE_N) in row["chosen"] else row["chosen"][max(row["chosen"], key=int)]
        states[row["entry"]] = load_state(store, c["state_key"], c["state_sha256"])
    return states, index


def run_draw(args) -> int:
    from tok_probes import environment, write_report_once
    store = open_store(args.store)
    plan = json.loads(Path(args.plan).read_bytes())
    entries = json.loads(Path(args.entries).read_bytes())
    gate = load_gate(store)
    res = resources(store, gate if "V" in plan["levers"] else None)
    b = bundle(store, res)
    if args.smoke:
        records = smoke_texts(store)
    else:
        records = load_set(store)["records"]
    states, index = load_cache_states(store, args.cache_key, args.cache_sha256)
    missing = sorted(set(entries["entries"]) - set(states))
    if missing:
        raise SystemExit(f"the cache lacks {len(missing)} entries ({missing[0]})")
    template = blank_template(store, res["manifest"])
    forms, recs = compose_forms(b, res, states, records, plan, template)
    texts = [r["text"] for r in records]
    reads = read_forms(store, forms, texts, args.device, template)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    points = {f: save_points(out / f"points-{f}.npz", forms[f]) for f in plan["forms"]}
    rows = [dict(id=r["id"], forms={f: dict(recs[f][i], **reads[f][i]) for f in plan["forms"]}) for i, r in enumerate(records)]
    shard = dict(kind=f"{PROBE}-draw", draw=args.draw, smoke=args.smoke, plan_sha256=hashlib.sha256(Path(args.plan).read_bytes()).hexdigest(),
                 cache=dict(key=args.cache_key, sha256=args.cache_sha256, draw=index["settings"].get("draw"), n=CACHE_N,
                            recipe={k: index["settings"].get(k) for k in ("checkpoint_key", "generator_mix_sha256", "recognizer_run", "samples",
                                                                          "guidance", "part_temperature", "no_decoder_gains")}),
                 entries_sha256=hashlib.sha256(Path(args.entries).read_bytes()).hexdigest(), forms=plan["forms"], points=points,
                 set_sha256=None if args.smoke else SET_SHA, rows=rows, code_digest=code_digest(), rule_sha256=rule_sha256(),
                 environment=environment())
    write_report_once(out / f"run-draw{args.draw}.json", shard)
    print(json.dumps(dict(draw=args.draw, sentences=len(rows), forms=len(plan["forms"]))), flush=True)       # counts only
    return 0


# ---- per-draw control (structure; nothing here compares with an instrument figure) ----------------------------------------------

def control_rows(shard: dict, plan: dict, *, draw: int, smoke: bool = False) -> list[str]:
    """What must hold of one draw's read: its plan, set, cache (the draw's own, the official recipe, best of 16, gains on), every form
    present on every sentence, the official words kept in order in every V form, every form of a sentence at the same predicted length
    unless capped, finite reads."""
    misses = []
    if shard.get("plan_sha256") != plan.get("_sha256"):
        misses.append("another plan")
    if shard.get("forms") != plan["forms"]:
        misses.append(f"forms {shard.get('forms')}")
    if not smoke and shard.get("set_sha256") != SET_SHA:
        misses.append("another sentence set")
    cache = shard.get("cache") or {}
    recipe = cache.get("recipe") or {}
    if cache.get("draw") != draw or recipe.get("checkpoint_key") != G.W14B[0] or recipe.get("generator_mix_sha256") != G.R14B[1] \
            or recipe.get("recognizer_run") != "sign-recognizer-v3d" or recipe.get("no_decoder_gains") \
            or (recipe.get("samples") != CACHE_N and not smoke):
        misses.append("the cache is not this draw's official best-of-16 cache")
    capped = "--core-squeeze-cap" in plan["base_options"]
    for row in shard.get("rows") or []:
        forms = row.get("forms") or {}
        if sorted(forms) != sorted(plan["forms"]):
            misses.append(f"{row.get('id')}: forms missing")
            continue
        base = forms["B"]
        for f, x in forms.items():
            if not all(np.isfinite(float(x.get(k) if x.get(k) is not None else np.nan)) for k in ("own", "deranged", "blank_own")):
                misses.append(f"{row['id']} {f}: a likelihood is missing")
            if "V" in f.split("+"):
                kept = [w for w, g in zip(x["words"], x["groups"]) if g is None]
                if not is_subsequence(base["words"], kept):
                    misses.append(f"{row['id']} {f}: the official words are not kept in order")
            elif x["words"] != base["words"]:
                misses.append(f"{row['id']} {f}: other words than B")
            if not capped and x["frames"] != base["frames"]:
                misses.append(f"{row['id']} {f}: not at the predicted length")
    if not shard.get("rows"):
        misses.append("no sentence")
    return misses


def is_subsequence(needle, hay) -> bool:
    it = iter(hay)
    return all(any(x == y for y in it) for x in needle)


def run_control(args) -> int:
    from tok_probes import environment, write_report_once
    plan = json.loads(Path(args.plan).read_bytes())
    plan["_sha256"] = hashlib.sha256(Path(args.plan).read_bytes()).hexdigest()
    shard = json.loads((Path(args.dir) / f"run-draw{args.draw}.json").read_bytes())
    misses = control_rows(shard, plan, draw=args.draw, smoke=args.smoke)
    for f, sha in (shard.get("points") or {}).items():
        p = Path(args.dir) / f"points-{f}.npz"
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != sha:
            misses.append(f"points of {f} are not the shard's")
    out = dict(kind=f"{PROBE}-control", draw=args.draw, smoke=args.smoke, reproduced=not misses, misses=misses[:50], missed=len(misses),
               code_digest=code_digest(), rule_sha256=rule_sha256(), environment=environment(), base=plan["base"], levers=plan["levers"])
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(control=args.draw, reproduced=out["reproduced"], missed=len(misses))), flush=True)
    if misses and getattr(args, "void_prefix", None) and not args.smoke:
        store = open_store(args.store)
        key = f"{args.void_prefix.rstrip('/')}/draw{args.draw}-{code_digest()}.json"
        if not store.exists(key):
            store.put(key, json.dumps(out, indent=1, sort_keys=True).encode())
    return 0 if not misses else 3


# ---- the pod's reproduction check: a10's stored D20 read, motion and the blank only ------------------------------------------

def smoke_check_rows(mine: list[dict], stored: dict) -> dict:
    """The engine's official form on a10's stored cache against a10's stored shard, by sign: the @predicted plan and the motion row exactly,
    and the blank@predicted own likelihood within ``LIKELIHOOD_TOLERANCE`` with equal token counts. No other form's figure is compared."""
    theirs = {c["sign"]: c for c in stored["clips"]}
    misses, largest = [], 0.
    for c in mine:
        s = theirs.get(c["sign"])
        if s is None:
            misses.append(f"{c['sign']}: not in a10's read")
            continue
        if c["plan"] != ((s["plans"].get(VARIANT) or {}).get("predicted")):
            misses.append(f"{c['sign']}: plan differs")
        if c["motion"] != s["motion"].get(f"{VARIANT}@predicted"):
            misses.append(f"{c['sign']}: motion differs")
        a, b = c["blank"], (s.get("likelihood") or {}).get("blank@predicted")
        if a is None or b is None or a[2] != b[2] or not abs(float(a[0]) - float(b[0])) <= LIKELIHOOD_TOLERANCE:
            misses.append(f"{c['sign']}: blank@predicted likelihood differs")
        elif a is not None and b is not None:
            largest = max(largest, abs(float(a[0]) - float(b[0])))
    return dict(reproduced=not misses and bool(mine), misses=misses[:50], missed=len(misses), clips=len(mine), largest_blank_gap=largest)


def run_smoke_check(args) -> int:
    """Per pod, before any draw: the official form composed by this engine from a10's stored cache on D20's first 32 sentences."""
    import torch
    from compositional_baseline import motion_rows
    from pilot_content_check import MIX_SHA
    from round20_lib import load_sentence_set
    from s2_lib import load_states
    from score_back_translation import load_translator, reference_log_likelihood
    from tok_probes import environment, write_report_once
    import round15_compose_eval as CE
    store = open_store(args.store)
    d20 = json.loads(G.pinned(store, G.D20))
    stored = json.loads(G.pinned(store, A10_SHARD))
    res = resources(store, None)
    b = bundle(store, res)
    records = load_sentence_set(d20, res["manifest"], G.R10[0], G.R10[1])[:CHECK_CLIPS]
    states, _ = load_cache_states(store, *A10_CACHE)
    plan = dict(forms=["B"], base_options=["--core-margin", "0.1"], finger=None, levers=[])
    template = blank_template(store, res["manifest"])
    forms, recs = compose_forms(b, res, states, [dict(id=r["sign"], text=r["text"]) for r in records], plan, template)
    refs = load_states(store, records)
    kp = json.loads(store.get(f"training-runs/{CE.TRANSLATOR_RUN}/best.json"))["checkpoint_key"]
    translator, kind = load_translator(store, kp, MIX_SHA)
    translator = translator.to(torch.device(args.device))
    blanks = [blank_of(template, predicted_frames(b, r["text"])) for r in records]
    ll = reference_log_likelihood(translator, kind, blanks, [r["text"] for r in records])
    motion = motion_rows(forms["B"], refs, float(getattr(getattr(translator, "config", None), "fps", CE.FPS)))
    mine = [dict(sign=r["sign"], plan=None if recs["B"][i]["empty"] else {k: recs["B"][i][k] for k in ("frames", "fit")},
                 motion=motion[i], blank=[ll[i]["per_token"], None, ll[i]["tokens"]]) for i, r in enumerate(records)]
    for m, s in zip(mine, stored["clips"]):
        st = (s.get("likelihood") or {}).get("blank@predicted")
        if st is not None and m["blank"] is not None:
            m["blank"][1] = st[1]                   # the deranged column is a10's own derangement over 500 clips: not compared
    out = dict(kind=f"{PROBE}-smoke-check", code_digest=code_digest(), environment=environment(), **smoke_check_rows(mine, stored))
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(smoke_check=out["reproduced"], missed=out["missed"])), flush=True)
    return 0 if out["reproduced"] else 3


# ---- consensus -------------------------------------------------------------------------------------------------------------------

def pair_distance(za, va, zb, vb, idx) -> float:
    ok = va[:, idx] & vb[:, idx]
    if not ok.any():
        return np.nan
    return float(np.linalg.norm(za[:, idx] - zb[:, idx], axis=-1)[ok].mean())


def consensus_picks(pair_b: np.ndarray, pair_h: np.ndarray) -> dict:
    """``pair_b``, ``pair_h``: (S, D, D) body and hand distances between the group's D draws per sentence (NaN diagonal). Each part divided
    by its median over every pair of every sentence (lever 2's scale), averaged; per sentence the draw with the smallest mean distance to
    the others (ties: the first). Returns the picks and the medians."""
    S, D, _ = pair_b.shape
    iu = np.triu_indices(D, 1)
    mb = float(np.nanmedian(pair_b[:, iu[0], iu[1]]))
    mh = float(np.nanmedian(pair_h[:, iu[0], iu[1]]))
    import warnings
    picks = []
    for i in range(S):
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)          # the diagonal (a draw against itself) is NaN in both parts
            M = np.nanmean(np.stack([pair_b[i] / mb, pair_h[i] / mh]), 0)
            mean = np.nanmean(M, 1)
        picks.append(int(np.nanargmin(mean)) if np.isfinite(mean).any() else 0)
    return dict(picks=picks, body_median=mb, hands_median=mh)


def resample_points(points: np.ndarray, valid: np.ndarray, frames: int) -> tuple[np.ndarray, np.ndarray]:
    """(T, P, 2) points and (T, P) validity resampled to ``frames`` in normalised time: points linearly, validity by the nearest frame."""
    T = len(points)
    if T == frames:
        return points, valid
    src, dst = np.linspace(0., 1., T), np.linspace(0., 1., frames)
    flat = points.reshape(T, -1)
    out = np.stack([np.interp(dst, src, flat[:, j]) for j in range(flat.shape[1])], 1).reshape((frames,) + points.shape[1:])
    near = np.clip(np.rint(dst * (T - 1)).astype(int), 0, T - 1)
    return out.astype(points.dtype), valid[near]


def group_distances(paths: list[Path], *, resample: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(S, D, D) body and hand distances from the group's per-draw points files, read one sentence chunk at a time. Draws of a sentence
    share its frame plan at predicted timing; only under a squeeze cap (W5's V2, V3) can their lengths differ, and then (``resample``) each
    draw's points are resampled in normalised time to the sentence's shortest draw before the frame-aligned distance."""
    from rc_translate import CONSENSUS_BODY, CONSENSUS_HANDS
    files = [np.load(p, allow_pickle=False) for p in paths]
    offsets = [f["offsets"] for f in files]
    S, D = len(offsets[0]) - 1, len(files)
    if any(len(o) != S + 1 for o in offsets):
        raise SystemExit("the draws hold other sentence counts")
    pair_b, pair_h = np.full((S, D, D), np.nan), np.full((S, D, D), np.nan)
    CHUNK = 64
    for c0 in range(0, S, CHUNK):
        part = {}
        for k, f in enumerate(files):
            pts, val, off = f["points"], f["valid"], offsets[k]
            for i in range(c0, min(S, c0 + CHUNK)):
                part[(k, i)] = (pts[off[i]:off[i + 1]].copy(), val[off[i]:off[i + 1]].copy())
            del pts, val
        for i in range(c0, min(S, c0 + CHUNK)):
            lengths = {len(part[(k, i)][0]) for k in range(D)}
            if len(lengths) != 1:
                if not resample:
                    raise SystemExit(f"sentence {i}: the draws are not frame-aligned")
                for k in range(D):
                    part[(k, i)] = resample_points(*part[(k, i)], min(lengths))
            for a in range(D):
                for c in range(a + 1, D):
                    pa, pc = part[(a, i)], part[(c, i)]
                    pair_b[i, a, c] = pair_b[i, c, a] = pair_distance(pa[0], pa[1], pc[0], pc[1], list(CONSENSUS_BODY))
                    pair_h[i, a, c] = pair_h[i, c, a] = pair_distance(pa[0], pa[1], pc[0], pc[1], list(CONSENSUS_HANDS))
        del part
    for f in files:
        f.close()
    return pair_b, pair_h


def consensus_forms(plan: dict) -> list[str]:
    """The composed forms consensus chooses among: B (for B+C) and the stacked form's composed form (C applied last)."""
    if "C" not in plan["levers"]:
        return []
    return list(dict.fromkeys(["B", composed_of(plan["levers"])]))


def run_consensus(args) -> int:
    from tok_probes import write_report_once
    declared = check_declared(args.declared_sha)
    store = open_store(args.store)
    plan = json.loads(Path(args.plan).read_bytes())
    base = args.prefix.rstrip("/") + "/"
    draws = GROUPS[args.group]
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    out = dict(kind=f"{PROBE}-consensus", group=args.group, draws=list(draws), forms={}, code_digest=code_digest(), rule_sha256=declared,
               capped="--core-squeeze-cap" in plan["base_options"])
    for f in consensus_forms(plan):
        paths = []
        for k in draws:
            key = f"{base}draws/draw{k}/points-{f}.npz"
            control = json.loads(store.get(f"{base}draws/draw{k}/control.json"))
            if not control.get("reproduced"):
                raise SystemExit(f"draw {k} is not a final, reproduced draw")
            if control.get("rule_sha256") != declared or control.get("code_digest") != code_digest():
                raise SystemExit(f"draw {k} was read under another rule or by other code")
            shard = json.loads(store.get(f"{base}draws/draw{k}/run-draw{k}.json"))
            data = store.get(key)
            if hashlib.sha256(data).hexdigest() != shard["points"][f]:
                raise SystemExit(f"{key} is not its shard's points")
            p = work / f"g{args.group}-d{k}-{f}.npz"
            p.write_bytes(data)
            paths.append(p)
        pb, ph = group_distances(paths, resample="--core-squeeze-cap" in plan["base_options"])
        out["forms"][f] = consensus_picks(pb, ph)
        for p in paths:
            p.unlink()
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(consensus=args.group, forms=len(out["forms"]))), flush=True)
    return 0


# ---- the verdict -----------------------------------------------------------------------------------------------------------------

def values(shards: dict, form: str, field: str) -> dict:
    """{draw: (S,) array} of one per-sentence field of a form; ``margin`` (own minus the blank at the form's length) and ``specific`` (own
    minus deranged) are derived."""
    out = {}
    for k, sh in shards.items():
        vals = []
        for row in sh["rows"]:
            x = row["forms"][form]
            if field == "margin":
                v = None if x.get("own") is None or x.get("blank_own") is None else x["own"] - x["blank_own"]
            elif field == "specific":
                v = None if x.get("own") is None or x.get("deranged") is None else x["own"] - x["deranged"]
            else:
                v = x.get(field)
            vals.append(np.nan if v is None else float(v))
        out[k] = np.asarray(vals, float)
    return out


def unit_matrix(per_draw: dict, *, consensus: dict | None) -> np.ndarray:
    """(U, S): per draw (24 units), or with ``consensus`` ({group: picks}) per group, the value of the draw consensus picked."""
    if consensus is None:
        return np.stack([per_draw[k] for k in DRAWS])
    rows = []
    for g, draws in GROUPS.items():
        picks = consensus[g]
        rows.append(np.array([per_draw[draws[p]][i] for i, p in enumerate(picks)], float))
    return np.stack(rows)


def base_units(per_draw: dict, *, grouped: bool) -> np.ndarray:
    """The base form's units: per draw, or each group's mean over its 8 draws (the expected value of a random draw)."""
    if not grouped:
        return np.stack([per_draw[k] for k in DRAWS])
    return np.stack([np.nanmean(np.stack([per_draw[k] for k in draws]), 0) for draws in GROUPS.values()])


def picks_of(consensus_files: dict, form: str) -> dict:
    return {g: consensus_files[g]["forms"][form]["picks"] for g in GROUPS}


def paired(shards: dict, row: str, field: str, consensus_files: dict | None) -> np.ndarray:
    """(U, S) differences of ``field``: the row's lever set against B, units per draw, or per group when the row includes C."""
    levers = row.split("+")[1:]
    grouped = "C" in levers
    form = composed_of(levers)
    a = values(shards, form, field)
    stacked = unit_matrix(a, consensus=picks_of(consensus_files, form) if grouped else None)
    return stacked - base_units(values(shards, "B", field), grouped=grouped)


def unit_bleu(shards: dict, row: str, consensus_files: dict | None, references: list[str], *, boot: int, level: float, seed: int = 0) -> dict:
    """Per unit, corpus BLEU of the row's hypotheses minus the mean over the unit's draws of B's corpus BLEU; the mean over units, two-way
    bootstrap (units and sentences resampled independently)."""
    import w5_variant_verdict as V
    from sentence_exposure_diagnostic import bleu_from_stats, bleu_stats
    levers = row.split("+")[1:]
    grouped = "C" in levers
    form = composed_of(levers)
    hyp = {k: [r["forms"][form]["hypothesis"] for r in sh["rows"]] for k, sh in shards.items()}
    base = {k: bleu_stats([r["forms"]["B"]["hypothesis"] for r in sh["rows"]], references) for k, sh in shards.items()}
    if grouped:
        picks = picks_of(consensus_files, form)
        A = np.stack([bleu_stats([hyp[draws[p]][i] for i, p in enumerate(picks[g])], references) for g, draws in GROUPS.items()])
        members = [list(draws) for draws in GROUPS.values()]
    else:
        A = np.stack([bleu_stats(hyp[k], references) for k in DRAWS])
        members = [[k] for k in DRAWS]
    B = {k: v for k, v in base.items()}
    U, S = A.shape[:2]

    def diffs(w):
        return np.array([bleu_from_stats(w @ A[u]) - np.mean([bleu_from_stats(w @ B[k]) for k in members[u]]) for u in range(U)])
    per_unit = diffs(np.ones(S))
    units, weights = V.resamples(U, S, boot, seed)
    means = np.array([diffs(weights[b])[units[b]].mean() for b in range(boot)])
    return dict(difference=round(float(per_unit.mean()), 4), lower_adjusted=round(float(np.percentile(means, 100 * level)), 4),
                ci95=[round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)], units=U,
                per_unit=[round(float(x), 4) for x in per_unit])


def wrist_means(shards: dict, row: str, consensus_files: dict | None) -> dict:
    """{rate: {side: the mean over units of each unit's sentence mean}} of a row's six span readings."""
    import round15_compose_eval as CE
    levers = row.split("+")[1:]
    grouped = "C" in levers
    form = composed_of(levers) if levers else "B"
    out = {}
    for rate in CE.SPAN_RATES:
        out[rate] = {}
        for side in CE.SPAN_SIDES:
            per = {k: np.array([np.nan if (r["forms"][form]["wrist"].get(rate) or {}).get(side) is None
                                else r["forms"][form]["wrist"][rate][side] for r in sh["rows"]], float) for k, sh in shards.items()}
            if grouped:
                M = unit_matrix(per, consensus=picks_of(consensus_files, form))
            elif row == "B" or not levers:
                M = base_units(per, grouped=False)
            else:
                M = unit_matrix(per, consensus=None)
            out[rate][side] = float(np.nanmean(np.nanmean(M, 1)))
    return out


def span_distance(value: float, bounds) -> float:
    lo, hi = bounds
    return 0. if lo <= value <= hi else (lo - value if value < lo else value - hi)


def wrist_floor(base: dict, arm: dict) -> dict:
    """W5's floor (reports/vocab_expansion.md section 5, item 4): if all six of the base's readings are inside the pinned span, all six of
    the arm's must be too; otherwise no reading of the arm may be further from the span than the base's."""
    import w5_variant_verdict as V
    inside = all(span_distance(base[r][s], V.SPAN[r][s]) == 0. for r in V.SPAN for s in V.SPAN[r])
    if inside:
        ok = all(span_distance(arm[r][s], V.SPAN[r][s]) == 0. for r in V.SPAN for s in V.SPAN[r])
    else:
        ok = all(span_distance(arm[r][s], V.SPAN[r][s]) <= span_distance(base[r][s], V.SPAN[r][s]) for r in V.SPAN for s in V.SPAN[r])
    return dict(passes=bool(ok), base_inside=bool(inside), base=base, arm=arm)


def decision_bound(res: dict, per_unit, *, grouped: bool, level: float) -> dict:
    """The bound a condition decides on. Per draw (32 units): the two-way bootstrap's, as W5's. Per group (4 units, a row with C): the
    envelope of the two-way bootstrap and a t interval over the group means (tok-read's ``envelope``): the lower of the two lower bounds at
    ``level``, and the wider 95% interval. ``reports/stacked_read_rule.md`` section 5 gives its simulated calibration."""
    import w5_variant_verdict as V
    if not grouped:
        return dict(res, bound="two-way bootstrap")
    x = np.asarray(per_unit, float)
    t, t95 = V.t_interval(x, level), V.t_interval(x, .025)
    mean = float(x.mean())
    upper95 = 2 * mean - t95["lower_adjusted"]
    return dict(res, bound="envelope of the two-way bootstrap and a t interval over groups", bootstrap_lower=res["lower_adjusted"],
                t_lower=t["lower_adjusted"], lower_adjusted=round(min(res["lower_adjusted"], t["lower_adjusted"]), 6),
                ci95=[round(min(res["ci95"][0], t95["lower_adjusted"]), 6), round(max(res["ci95"][1], upper95), 6)])


def conditions(shards: dict, row: str, consensus_files: dict | None, references: list[str], *, boot: int) -> dict:
    """The primary, the guards, and their verdicts for one row against B (``decision_bound``: units per draw, or per group with C)."""
    import w5_variant_verdict as V
    grouped = "C" in row.split("+")

    def mean_of(field, level):
        res = V.twoway_mean(paired(shards, row, field, consensus_files), boot=boot, level=level)
        return decision_bound(res, res["per_draw"], grouped=grouped, level=level)
    lik = mean_of("margin", ALPHA)
    spec = mean_of("specific", ALPHA)
    spot = mean_of("recall", .025)
    b = unit_bleu(shards, row, consensus_files, references, boot=boot, level=ALPHA)
    bleu = decision_bound(b, b["per_unit"], grouped=grouped, level=ALPHA)
    wrist = wrist_floor(wrist_means(shards, "B", None), wrist_means(shards, row, consensus_files))
    checks = dict(non_inferior=bool(lik["lower_adjusted"] > -NI_MARGIN), bleu_guard=bool(bleu["lower_adjusted"] > -BLEU_MARGIN),
                  spotting_guard=bool(spot["ci95"][0] > SPOT_FLOOR), sentence_specific=bool(spec["lower_adjusted"] > -SPECIFIC_MARGIN),
                  wrist_floor=wrist["passes"])
    return dict(row=row, units="groups" if "C" in row.split("+") else "draws", checks=checks, passes=all(checks.values()),
                superior=bool(all(checks.values()) and lik["lower_adjusted"] > 0.), likelihood_margin=lik, sentence_specific=spec,
                spotting=spot, bleu=bleu, wrist=wrist)


# planning-model proxies (reports/w5_variant_rule.md section 4): sentence share rho, draw SD over the one-draw SE r
PROXIES = dict(a5=(.27, 2.39), shuffle=(.41, 1.46))
SE1 = .0068                                          # D20's central one-draw SE, scaled to 359 sentences


def simulate_bounds(rho: float, r: float, *, grouped: bool, sentences: int = SET_SENTENCES, se1: float = SE1, draw_scale: float = 1.,
                    reps: int = 2000, boot: int = 1000, seed: int = 0, level: float = ALPHA) -> dict:
    """How often each lower bound exceeds the true difference (0) under the planning model: per unit and sentence D = s_i + d_u + e,
    s ~ N(0, rho sigma^2), e ~ N(0, (1 - rho) sigma^2), sigma = se1 sqrt(S). Per draw (32 units): d ~ N(0, (r se1)^2). Per group (4 units,
    a consensus pick against its group's mean draw): d ~ N(0, (r se1)^2 / 4) (the pick's and the mean's draw effects, 8 draws each) and the
    residual (1 - rho) sigma^2 (1 + 1/8). ``draw_scale`` multiplies the draw SD (a stress case). Returns the rates of the two-way bootstrap,
    the t interval and (grouped) their envelope."""
    import w5_variant_verdict as V
    rng = np.random.default_rng(seed)
    U = len(GROUPS) if grouped else len(DRAWS)
    sigma = se1 * np.sqrt(sentences)
    d_sd = draw_scale * r * se1 / (2. if grouped else 1.)
    e_sd = np.sqrt((1 - rho) * sigma ** 2 * ((1 + 1 / 8) if grouped else 1.))
    hits = dict(bootstrap=0, t=0, envelope=0)
    for k in range(reps):
        D = (rng.normal(0, np.sqrt(rho) * sigma, sentences)[None, :] + rng.normal(0, d_sd, U)[:, None]
             + rng.normal(0, e_sd, (U, sentences)))
        res = V.twoway_mean(D, boot=boot, level=level, seed=k)
        env = decision_bound(res, res["per_draw"], grouped=True, level=level)
        hits["bootstrap"] += res["lower_adjusted"] > 0
        hits["t"] += env["t_lower"] > 0
        hits["envelope"] += env["lower_adjusted"] > 0
    out = {k: round(v / reps, 4) for k, v in hits.items()}
    return dict(out, units=U, reps=reps, boot=boot, rho=rho, r=r, draw_scale=draw_scale, decides="envelope" if grouped else "bootstrap")


def run_calibrate(args) -> int:
    from tok_probes import write_report_once
    out = {}
    for name, (rho, r) in PROXIES.items():
        for grouped in (True, False):
            for scale in (1., 2.):
                out[f"{name}-{'groups' if grouped else 'draws'}-x{scale:g}"] = simulate_bounds(rho, r, grouped=grouped, draw_scale=scale,
                                                                                                 reps=args.reps, boot=args.boot)
    write_report_once(Path(args.output_file), dict(kind=f"{PROBE}-calibration", level=ALPHA, results=out))
    for k, v in out.items():
        print(k, v, flush=True)
    return 0


def absolute_margin(shards: dict, row: str, consensus_files: dict | None, *, boot: int) -> dict:
    """The row's own margin over blank (the headline's level), units as its comparison's, two-way bootstrap, 95% interval."""
    import w5_variant_verdict as V
    levers = row.split("+")[1:]
    grouped = "C" in levers
    per = values(shards, composed_of(levers), "margin")
    M = unit_matrix(per, consensus=picks_of(consensus_files, composed_of(levers)) if grouped else None)
    return V.twoway_mean(M, boot=boot, level=ALPHA)


def coverage_read(texts: list[str], r10: dict, options: dict, *, boot: int, seed: int = 0) -> dict:
    """The second read: content-word coverage (kept share of the tokens that are not stop words), stacked against base, with a sentence
    bootstrap. Text only; the same every draw."""
    from round15_compose_eval import stage1_selection
    from signtranslator.generation.compositional import selection_details
    base = [selection_details(t, r10) for t in texts]
    stacked = stage1_selection(texts, r10, options)[0] if options else base

    def counts(details):
        content = np.array([sum(len(r["tokens"]) for r in rows if r["kind"] != "stop") for rows in details], float)
        kept = np.array([sum(len(r["tokens"]) for r in rows if r["kind"] not in ("stop", "unmatched")) for rows in details], float)
        return content, kept
    cb, kb = counts(base)
    cs, ks = counts(stacked)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(texts), (boot, len(texts)))
    diffs = ks[idx].sum(1) / cs[idx].sum(1) - kb[idx].sum(1) / cb[idx].sum(1)
    return dict(base=round(float(kb.sum() / cb.sum()), 4), stacked=round(float(ks.sum() / cs.sum()), 4),
                difference=round(float(ks.sum() / cs.sum() - kb.sum() / cb.sum()), 4),
                ci95=[round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
                content_tokens=dict(base=int(cb.sum()), stacked=int(cs.sum())))


def foreign_consensus(files: dict, declared: str, digest: str) -> list[str]:
    """Consensus group files not written by this code under the declared rule (B1): any one refuses the preflight and the verdict."""
    return [f"group {g}" for g, f in sorted(files.items()) if f.get("code_digest") != digest or f.get("rule_sha256") != declared]


def void_reasons(plan: dict, shards: dict, controls: dict, consensus_files: dict | None, signs: list[str]) -> list[str]:
    wrong = []
    first_blank = None
    first_frames = None
    for k in sorted(shards):
        c, sh = controls.get(k) or {}, shards[k]
        if c.get("reproduced") is not True:
            wrong.append(f"draw {k}: its control did not hold")
        if c.get("smoke") or sh.get("smoke"):
            wrong.append(f"draw {k}: a smoke's read")
        if c.get("base") != plan["base"] or c.get("levers") != plan["levers"]:
            wrong.append(f"draw {k}: read under another plan")
        if [r["id"] for r in sh["rows"]] != signs:
            wrong.append(f"draw {k}: not the fresh set in its order")
        blank = [r["forms"]["B"]["blank_own"] for r in sh["rows"]]
        frames = [r["forms"]["B"]["frames"] for r in sh["rows"]]
        if first_blank is None:
            first_blank, first_frames = blank, frames
        else:
            if frames != first_frames:
                wrong.append(f"draw {k}: B's predicted lengths differ from draw {min(shards)}'s")
            if any(abs(a - b) > LIKELIHOOD_TOLERANCE for a, b in zip(blank, first_blank)):
                wrong.append(f"draw {k}: the blank's likelihoods differ from draw {min(shards)}'s (another environment)")
    if "C" in plan["levers"]:
        for g in GROUPS:
            f = (consensus_files or {}).get(g)
            if f is None or sorted(f.get("forms") or {}) != sorted(consensus_forms(plan)) or f.get("draws") != list(GROUPS[g]):
                wrong.append(f"group {g}: its consensus picks are not this plan's")
            elif any(len(v["picks"]) != len(signs) or min(v["picks"]) < 0 or max(v["picks"]) >= len(GROUPS[g]) for v in f["forms"].values()):
                wrong.append(f"group {g}: its picks are not one per sentence")
    return wrong


def verdict(plan: dict, shards: dict, controls: dict, consensus_files: dict | None, records: list[dict], *, declared: str,
            r10: dict, options: dict, boot: int = BOOT) -> dict:
    """The rule's verdict (section 4 of reports/stacked_read_rule.md). Refused: controls under another rule, draws read by more than one
    code or by other code than this, a draw missing. Void (written, nothing adopted): a control miss, an environment difference, picks not
    this plan's."""
    present = [k for k in DRAWS if k in shards and k in controls]
    other_rule = [k for k in present if controls[k].get("rule_sha256") != declared]
    if other_rule:
        raise SystemExit(f"draw {other_rule[0]}: its control names rule {controls[other_rule[0]].get('rule_sha256')}, not the declared {declared}")
    digests = {controls[k].get("code_digest") for k in present}
    if present and digests != {code_digest()}:
        raise SystemExit(f"the draws were read by code {sorted(map(str, digests))}, not this code {code_digest()}")
    foreign = foreign_consensus(consensus_files or {}, declared, code_digest())
    if foreign:
        raise SystemExit(f"{foreign[0]}: its consensus picks were written by other code or under another rule")
    signs = [r["id"] for r in records]
    references = [r["text"] for r in records]
    out = dict(kind=f"{PROBE}-verdict", base=plan["base"], levers=plan["levers"], stacked=plan["stacked"], sources=plan["sources"],
               draws=list(DRAWS), draws_read=present, sentences=len(signs), code_digest=code_digest(), note=NOT_DECIDED,
               rule=dict(sha256=rule_sha256(), declared_sha256=declared, declared_utc=declared_time(), ni_margin=NI_MARGIN,
                         specific_margin=SPECIFIC_MARGIN, bleu_margin=BLEU_MARGIN, spotting_floor=SPOT_FLOOR, alpha_one_sided=ALPHA,
                         bootstrap=boot))
    void = void_reasons(plan, {k: shards[k] for k in present}, controls, consensus_files, signs)
    missing = [k for k in DRAWS if k not in present]
    if void:
        return dict(out, void=True, void_reasons=void, missing_draws=missing, adopted=None, rc0_form=plan["base"],
                    outcome="void: nothing is adopted; RC0 stays on the base form; not retried")
    if missing:
        raise SystemExit(f"draws {missing[:5]} are not final: no verdict")
    if len(signs) != SET_SENTENCES:
        raise SystemExit(f"{len(signs)} sentences, not {SET_SENTENCES}")
    cover = coverage_read(references, r10, options if "V" in plan["levers"] else {}, boot=boot)
    if cover["difference"] < 0:
        return dict(out, void=True, void_reasons=["the stacked selection covers fewer content words than the base"], adopted=None,
                    rc0_form=plan["base"], outcome="void")
    base_level = absolute_margin(shards, "B", consensus_files, boot=boot)
    if not plan["levers"]:
        return dict(out, void=False, primary=None, adopted=None, rc0_form=plan["base"], second_read=cover, headline=dict(base=base_level),
                    outcome="no lever passed its own read: RC0 is the base form; the headline is its margin over blank")
    stacked = conditions(shards, plan["stacked"], consensus_files, references, boot=boot)
    ablation = {row: dict(conditions(shards, row, consensus_files, references, boot=boot), report_only=True) for row in plan["ablation"]
                if row != plan["stacked"]}
    adopted = plan["stacked"] if stacked["passes"] else None
    headline = dict(difference=stacked["likelihood_margin"], stacked=absolute_margin(shards, plan["stacked"], consensus_files, boot=boot),
                    base=base_level, superiority_claimed=stacked["superior"])
    return dict(out, void=False, primary=stacked, ablation=ablation, second_read=cover, adopted=adopted,
                rc0_form=adopted or plan["base"], headline=headline,
                outcome=(f"{adopted} on {plan['base']} is RC0's form" + (" (superior)" if stacked["superior"] else " (non-inferior)")
                         if adopted else f"the stacked form fails: RC0 stays {plan['base']}"))


def run_verdict(args) -> int:
    from tok_probes import write_report_once
    declared = check_declared(args.declared_sha)
    if args.bootstrap != BOOT:
        raise SystemExit(f"--bootstrap {args.bootstrap}: a declared verdict reads the rule's {BOOT} resamples")
    store = open_store(args.store)
    base = args.prefix.rstrip("/") + "/"
    if store.exists(f"{base}verdict.json"):
        raise SystemExit("the verdict stands (write-once)")
    plan = make_plan(store)
    records = load_set(store)["records"]
    shards, controls = {}, {}
    for k in DRAWS:
        folder = f"{base}draws/draw{k}/"
        if not store.exists(folder + "control.json"):
            continue
        shards[k] = json.loads(store.get(f"{folder}run-draw{k}.json"))
        controls[k] = json.loads(store.get(folder + "control.json"))
    consensus_files = None
    if "C" in plan["levers"]:
        consensus_files = {g: json.loads(store.get(f"{base}consensus/group{g}.json")) for g in GROUPS
                           if store.exists(f"{base}consensus/group{g}.json")}
    gate = load_gate(store)
    res = resources(store, gate if "V" in plan["levers"] else None)
    out = dict(verdict(plan, shards, controls, consensus_files, records, declared=declared, r10=res["r10"], options=res["options"],
                       boot=args.bootstrap), declared_rule_sha256=declared)
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(verdict="written", void=out["void"])), flush=True)          # no figure, no adoption
    return 2 if out["void"] else 0


# ---- preflight, start markers, first read stands, uploads --------------------------------------------------------------------------

def pod_of_run(run: str) -> int | None:
    m = re.fullmatch(r"\d{8}T\d{6}Zp([0-3])", run)
    return int(m.group(1)) if m else None


def draw_state(store, base: str) -> dict:
    """Per draw: final (its control.json stands) and seen (a shard of it stands under partial/, or keys under draws/draw<K>/ without its
    control.json): a seen draw is never read again; ``recover-draw`` finishes it."""
    out = {k: dict(final=store.exists(f"{base}draws/draw{k}/control.json"), seen=[]) for k in DRAWS}
    for k in DRAWS:
        if not out[k]["final"] and store.list(f"{base}draws/draw{k}/"):
            out[k]["seen"].append(f"draws/draw{k}")
    root = f"{base}partial/"
    for key in store.list(root):
        parts = key[len(root):].split("/")
        if len(parts) == 3 and parts[1].startswith("draw") and parts[2].startswith("run-draw"):
            k = int(parts[1][len("draw"):])
            if k in out and f"partial/{parts[0]}/draw{k}" not in out[k]["seen"]:
                out[k]["seen"].append(f"partial/{parts[0]}/draw{k}")
    return out


def check_rerun(store, prefix: str, pod: int, digest: str, place: dict, cause: str | None, out: Path, abandoned=(), recover=(), *,
                declared: str | None = None) -> list[int]:
    """As W2(b)'s: nothing outside the kept folders; no void of this code; a marker of this pod without its log refuses unless named
    abandoned (with 'pod <id>'); any earlier run or void needs a cause; a seen draw is recovered, never read again; every stored control by
    this code in this environment record. Returns the draws still to read."""
    import tok_rt_read as T
    base = prefix.rstrip("/") + "/"
    stray = [k for k in store.list(base) if k[len(base):].split("/", 1)[0] not in KEPT_FOLDERS]
    if stray:
        raise SystemExit(f"{stray[0]} stands outside {', '.join(f'{f}/' for f in KEPT_FOLDERS)}: a verdict or other file stands (write-once)")
    if store.list(f"{base}void/"):
        raise SystemExit("the read was voided: a rerun needs new code and a new declaration")
    mixed = []
    for folder in ("draws/", "partial/"):
        for key in store.list(f"{base}{folder}"):
            if key.endswith("/control.json"):
                body = T.body_of(store, key)
                if body.get("code_digest") != digest or body.get("environment") != place:
                    mixed.append(key)
    if mixed:
        raise SystemExit(f"{mixed[0]}: a stored control.json was written by other code or in another environment record")
    groups = {}
    for key in store.list(f"{base}consensus/"):
        if key.endswith(".json"):
            groups[key] = T.body_of(store, key)
    foreign = foreign_consensus(groups, declared, digest)
    if foreign:
        raise SystemExit(f"{foreign[0].split(' ', 1)[1]}: a stored consensus file was written by other code or under another rule")
    if cause is not None and not cause.strip():
        raise SystemExit("--rerun-cause is blank")
    T.check_abandoned(abandoned, cause)
    markers = [m for m in T.started_markers(store, base) if pod_of_run(m["run"]) == pod]
    running = [m["run"] for m in markers if not m["logged"] and m["run"] not in abandoned]
    if running:
        raise SystemExit(f"pod {pod}'s read started in run {running[0]} and that run has no log: it may still be running")
    state = draw_state(store, base)
    seen = sorted(k for k in PODS[pod] if state[k]["seen"] and not state[k]["final"])
    named = {}
    for source in recover:
        m = re.fullmatch(r"(?:partial/\d{8}T\d{6}Zp[0-3]/draw|draws/draw)(\d+)", source.strip("/"))
        k = int(m.group(1)) if m else None
        if k not in seen or source.strip("/") not in state[k]["seen"]:
            raise SystemExit(f"--recover {source}: not a seen, unfinished draw of pod {pod}")
        named[k] = source
    unnamed = [k for k in seen if k not in named]
    if unnamed:
        raise SystemExit(f"draw {unnamed[0]} was read under {state[unnamed[0]]['seen'][0]}: its first read stands; name it in RECOVER_DRAWS")
    earlier = [m["key"] for m in markers] + [k for k in T.declared_logs(store, base) if pod_of_run(k.rsplit("/", 1)[1][:-len(".log")]) == pod]
    if earlier and not cause:
        raise SystemExit(f"{len(earlier)} earlier declared runs of pod {pod}: a rerun needs --rerun-cause")
    if cause and not (out / "rerun.json").exists():
        from tok_probes import write_report_once
        write_report_once(out / "rerun.json", dict(kind=f"{PROBE}-rerun", pod=pod, cause=cause, earlier=earlier, abandoned=sorted(abandoned),
                                                   code_digest=digest, rule_sha256=rule_sha256()))
    return [k for k in PODS[pod] if not state[k]["final"] and k not in named]


def run_preflight(args) -> int:
    from tok_probes import environment, write_report_once
    rule = check_declared(args.declared_sha)
    store = open_store(args.store)
    if store.exists(f"{args.prefix.rstrip('/')}/verdict.json"):
        raise SystemExit("the verdict stands: this read is finished (write-once)")
    todo = check_rerun(store, args.prefix, args.pod, code_digest(), environment(), args.rerun_cause, Path(args.out_dir),
                       tuple(args.abandoned_run or ()), tuple(args.recover or ()), declared=rule)
    Path(args.todo_file).write_text(" ".join(str(k) for k in todo))
    write_report_once(Path(args.out_dir) / "preflight.json", dict(kind=f"{PROBE}-preflight", pod=args.pod, declared_rule_sha256=rule,
                                                                   code_digest=code_digest(), recover=sorted(args.recover or ()), todo=todo))
    print(json.dumps(dict(preflight="clear", pod=args.pod, draws_to_read=len(todo), code_digest=code_digest())), flush=True)
    return 0


def run_start(args) -> int:
    from datetime import datetime, timezone
    import tok_rt_read as T
    from tok_probes import environment
    store = open_store(args.store)
    base = args.prefix.rstrip("/") + "/"
    pod = pod_of_run(args.run)
    if pod is None:
        raise SystemExit(f"--run {args.run}: <UTC>p<pod>")
    rerun = Path(args.out_dir) / "rerun.json"
    known = set(json.loads(rerun.read_bytes()).get("earlier", [])) if rerun.exists() else set()
    key = f"{base}started/v1-{code_digest()}-{args.run}.json"
    others = [m["key"] for m in T.started_markers(store, base) if pod_of_run(m["run"]) == pod and m["key"] not in known]
    if store.exists(key) or others:
        raise SystemExit(f"{key if store.exists(key) else others[0]}: another start of pod {pod}'s read")
    store.put(key, json.dumps(dict(kind=f"{PROBE}-started", pod=pod, run=args.run, code_digest=code_digest(), rule_sha256=rule_sha256(),
                                   environment=environment(), started_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
                              indent=1, sort_keys=True).encode())
    others = [m["key"] for m in T.started_markers(store, base) if pod_of_run(m["run"]) == pod and m["key"] not in known and m["key"] != key]
    if others:
        raise SystemExit(f"{others[0]}: another start of pod {pod}'s read at the same time")
    print(json.dumps(dict(started=key)), flush=True)
    return 0


def run_others(args) -> int:
    store = open_store(args.store)
    voided = store.list(f"{args.prefix.rstrip('/')}/void/")
    if voided:
        raise SystemExit(f"{voided[0]}: the read is void; this pod stops")
    print(json.dumps(dict(others="clear")), flush=True)
    return 0


def upload_rank(rel: str) -> tuple:
    """A recovery's mark first, then inside a draw its points, its shard, control.json last (the draw's commit key); a group's consensus;
    verdict.json last of all."""
    name = rel.split("/")[-1]
    if name == "recovered-from.json":
        return (0, rel)
    if name.startswith("points-"):
        return (2, rel)
    if name.startswith("run-draw"):
        return (3, rel)
    if name == "control.json":
        return (4, rel)
    if name.startswith("group"):
        return (5, rel)
    if name == "verdict.json":
        return (9, rel)
    return (1, rel)


def ordered_uploads(out_dir: Path, prefix: str) -> list[tuple[Path, str]]:
    paths = [q for q in Path(out_dir).rglob("*") if q.is_file() and q.suffix in (".json", ".npz") and ".tmp" not in q.name]
    rels = sorted((str(q.relative_to(out_dir)) for q in paths), key=upload_rank)
    return [(Path(out_dir) / rel, f"{prefix.rstrip('/')}/{rel}") for rel in rels]


def run_upload(args) -> int:
    store = open_store(args.store)
    keys = ordered_uploads(Path(args.out_dir), args.prefix)
    if not keys:
        if args.partial:
            print(json.dumps(dict(uploaded=0)), flush=True)
            return 0
        raise SystemExit(f"{args.out_dir}: nothing to upload")
    taken = {k for _, k in keys if store.exists(k)}
    if args.resume:
        differ = [k for q, k in keys if k in taken and store.get(k) != q.read_bytes()]
        if differ:
            raise SystemExit(f"{differ[0]} stands with other bytes: nothing uploaded")
    elif taken and not args.partial:
        raise SystemExit(f"{sorted(taken)[0]} exists (write-once); nothing uploaded")
    for q, k in keys:
        if k not in taken:
            store.put(k, q.read_bytes())
    print(json.dumps(dict(uploaded=len(keys) - len(taken), kept=len(taken))), flush=True)
    return 0


def run_recover_draw(args) -> int:
    """A seen draw's first read stands (W2(b)'s ``recover-draw``): only after the declared preflight that names it; its files from the
    source and whatever ``draws/draw<K>/`` holds (two copies with other bytes refuse); its control re-run on the stored shard if none stands;
    a resumed upload, control.json last. Nothing is read again."""
    from tok_probes import write_report_once
    rule = check_declared(args.declared_sha)
    pre = Path(args.preflight_file)
    if not pre.exists():
        raise SystemExit("recover-draw runs only after the declared preflight")
    body = json.loads(pre.read_bytes())
    if body.get("declared_rule_sha256") != rule or args.source.strip("/") not in [x.strip("/") for x in body.get("recover", [])]:
        raise SystemExit(f"the preflight did not clear {args.source} under the declared rule")
    store = open_store(args.store)
    base = args.prefix.rstrip("/") + "/"
    m = re.fullmatch(r"(?:partial/\d{8}T\d{6}Zp[0-3]/draw|draws/draw)(\d+)", args.source.strip("/"))
    if not m or int(m.group(1)) != args.draw:
        raise SystemExit(f"--from {args.source} is not draw {args.draw}")
    k = args.draw
    if store.exists(f"{base}draws/draw{k}/control.json"):
        raise SystemExit(f"draw {k} is final")
    files = {}
    for loc in dict.fromkeys((args.source.strip("/"), f"draws/draw{k}")):
        folder = f"{base}{loc}/"
        for key in store.list(folder):
            name = key[len(folder):]
            if "/" in name or not (name.startswith(("run-draw", "points-")) or name == "control.json"):
                continue
            data = store.get(key)
            if name in files and files[name] != data:
                raise SystemExit(f"{name}: two stored copies with other bytes")
            files[name] = data
    if f"run-draw{k}.json" not in files:
        raise SystemExit(f"draw {k}: no shard to recover from")
    out = Path(args.out_dir) / f"draw{k}"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    write_report_once(out / "recovered-from.json", dict(kind=f"{PROBE}-recovered", source=args.source.strip("/"), copied=sorted(files)))
    if "control.json" in files:
        first = json.loads(files["control.json"])
        if first.get("code_digest") != code_digest():
            raise SystemExit(f"draw {k}: its stored control.json was written by other code")
        code = 0 if first.get("reproduced") is True else 3
    else:
        code = run_control(argparse.Namespace(store=args.store, plan=args.plan, draw=k, dir=str(out), output_file=str(out / "control.json"),
                                              smoke=False, void_prefix=args.void_prefix))
    up = run_upload(argparse.Namespace(store=args.store, out_dir=str(out), prefix=f"{base}draws/draw{k}", partial=False, resume=True))
    return code or up


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sentence-set")
    s.add_argument("--output-file", required=True)
    i = sub.add_parser("inputs")
    i.add_argument("--expect-gpu")
    i.add_argument("--set-file", required=True)
    i.add_argument("--upload-set", action="store_true")
    e = sub.add_parser("entries")
    e.add_argument("--output-file", required=True)
    e.add_argument("--smoke", action="store_true")
    e.add_argument("--store-key", help="the declared read's entries: stored write-once, or the stored one byte-identical")
    pl = sub.add_parser("plan")
    pl.add_argument("--output-file", required=True)
    pl.add_argument("--smoke", action="store_true")
    pre = sub.add_parser("preflight")
    pre.add_argument("--declared-sha", required=True)
    pre.add_argument("--prefix", required=True)
    pre.add_argument("--pod", type=int, required=True, choices=sorted(PODS))
    pre.add_argument("--out-dir", required=True)
    pre.add_argument("--todo-file", required=True)
    pre.add_argument("--rerun-cause")
    pre.add_argument("--abandoned-run", nargs="*")
    pre.add_argument("--recover", nargs="*")
    st = sub.add_parser("start")
    st.add_argument("--prefix", required=True)
    st.add_argument("--run", required=True)
    st.add_argument("--out-dir", required=True)
    rd = sub.add_parser("run-draw")
    rd.add_argument("--draw", type=int, required=True)
    rd.add_argument("--plan", required=True)
    rd.add_argument("--entries", required=True)
    rd.add_argument("--cache-key", required=True)
    rd.add_argument("--cache-sha256", required=True)
    rd.add_argument("--output-dir", required=True)
    rd.add_argument("--device", default="cuda")
    rd.add_argument("--smoke", action="store_true")
    c = sub.add_parser("control")
    c.add_argument("--draw", type=int, required=True)
    c.add_argument("--plan", required=True)
    c.add_argument("--dir", required=True)
    c.add_argument("--output-file", required=True)
    c.add_argument("--smoke", action="store_true")
    c.add_argument("--void-prefix")
    sc = sub.add_parser("smoke-check")
    sc.add_argument("--output-file", required=True)
    sc.add_argument("--device", default="cuda")
    cs = sub.add_parser("consensus")
    cs.add_argument("--group", type=int, required=True, choices=sorted(GROUPS))
    cs.add_argument("--prefix", required=True)
    cs.add_argument("--plan", required=True)
    cs.add_argument("--work-dir", required=True)
    cs.add_argument("--output-file", required=True)
    cs.add_argument("--declared-sha", required=True)
    u = sub.add_parser("upload")
    u.add_argument("--out-dir", required=True)
    u.add_argument("--prefix", required=True)
    u.add_argument("--partial", action="store_true")
    u.add_argument("--resume", action="store_true")
    r = sub.add_parser("recover-draw")
    r.add_argument("--prefix", required=True)
    r.add_argument("--from", dest="source", required=True)
    r.add_argument("--draw", type=int, required=True)
    r.add_argument("--plan", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--declared-sha", required=True)
    r.add_argument("--preflight-file", required=True)
    r.add_argument("--void-prefix")
    v = sub.add_parser("verdict")
    v.add_argument("--prefix", required=True)
    v.add_argument("--declared-sha", required=True)
    v.add_argument("--output-file", required=True)
    v.add_argument("--bootstrap", type=int, default=BOOT)
    cb = sub.add_parser("calibrate", help="the grouped bound's simulated calibration (rule section 5); no store")
    cb.add_argument("--reps", type=int, default=2000)
    cb.add_argument("--boot", type=int, default=1000)
    cb.add_argument("--output-file", required=True)
    ot = sub.add_parser("others")
    ot.add_argument("--prefix", required=True)
    ot.add_argument("--run", required=True)
    log = sub.add_parser("upload-log")
    log.add_argument("--file", required=True)
    log.add_argument("--key", required=True)
    for q in (s, i, e, pl, pre, st, rd, c, sc, cs, u, r, v, ot, log):
        q.add_argument("--store", default="r2")
    return p


def main(argv=None) -> int:
    import w3_read as W3
    args = build_parser().parse_args(argv)
    return {"sentence-set": run_sentence_set, "inputs": run_inputs, "entries": run_entries, "plan": run_plan, "preflight": run_preflight,
            "start": run_start, "run-draw": run_draw, "control": run_control, "smoke-check": run_smoke_check, "consensus": run_consensus,
            "upload": run_upload, "recover-draw": run_recover_draw, "verdict": run_verdict, "others": run_others, "calibrate": run_calibrate,
            "upload-log": W3.run_upload_log}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
