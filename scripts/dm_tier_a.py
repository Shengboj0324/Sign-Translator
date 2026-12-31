"""Tier A of the DailyMoth news word bank (``signtranslator.generation.dm_tier_a``): word bank v1's caption-constrained v3d spotting with
the audited defects fixed, validated on ASLLRP with both truth tables, then run on bank-train; its spans join the bank's assignment
(``dm_bank_spot.py assign --tier-a-key``). One GPU pod (``runpod/fleet/dm_tier_a_launch.sh``).

v3d (``sign-recognizer-v3d``) is the pipeline selector, loaded only through ``scripts/word_bank.py``'s ``load_selector`` (which refuses any
other run and every instrument by name); no instrument is imported (``tests/test_dm_tier_a.py`` checks the import closure).

Subcommands (outputs write-once under ``dm_bank_source.BANK_PREFIX/s2a/``):
- ``plan --lemmas-sha256 L --s1-plan-sha256 P``: every bank-train clip whose caption lemmas (S2b's lemma plan) map to v3d labels
  (``word_bank.entry_label``; the pronoun label "I" never), with its S1 item; the other-sentence control candidates (the next item's
  candidate labels not in its own caption). ``plan.json``.
- ``validate`` (a corrected re-measurement: word bank v1 already read every ASLLRP train/val session; refused until the amendment
  ``reports/dm_tier_a_gate_amendment.md`` is declared and pinned, ``AMENDMENT_SHA256``; ``--smoke N`` runs without it, writes nothing):
  ASLLRP gloss-timed sentences, train and val signers only (Ben's manifest records and CSV rows are never read), **both**
  truth tables joined by collection (``dm_tier_a.truth_join``); captions = the utterances' English translations through the same lemma ->
  label mapping. Sessions (source collections) are split into dev and report halves by keyed hash (``SPLIT_SALT``; grouped by session,
  review 6.1). The gate is chosen on the dev half by word bank v1's declared rule unchanged (``word_bank_tools.choose_declared``: centre
  containment >= 0.80, control ratio <= 0.2, >= 30 spans, highest recall), over v1's grid; the report half is read once at the chosen gate
  and voids Tier A by v1's void floors (centre < 0.75 or control ratio > 0.25). ``validation.json``.
- ``run --shard k --shards N --validation-sha256 V [--smoke N]``: the plan's items of the shard at the chosen gate (refused unless the
  validation chose a gate and is not void); per item ``dm_tier_a.segment`` (one span per word, repeats, crop to the label's core).
  ``shards/<k>-of-<N>.jsonl`` and ``.json`` (counts, last). A smoke reads its items, checks throughput, and writes nothing.
- ``merge --shards N``: every shard present; ``tier-a.jsonl`` and ``tier-a.json`` (counts; the null-control rate), last.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import collections
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data import dailymoth as D  # noqa: E402
from signtranslator.data import dm_bank_source as S  # noqa: E402
from signtranslator.generation import dm_bank as B  # noqa: E402
from signtranslator.generation import dm_tier_a as T  # noqa: E402
from signtranslator.generation import word_bank as wb  # noqa: E402
from signtranslator.generation import word_bank_tools as wt  # noqa: E402

STAGE = "s2a"
PLAN_KEY = f"{S.BANK_PREFIX}/{STAGE}/plan.json"
VALIDATION_KEY = f"{S.BANK_PREFIX}/{STAGE}/validation.json"
MERGED_KEY = f"{S.BANK_PREFIX}/{STAGE}/tier-a.jsonl"
SPLIT_SALT = "dm-news-bank-v1|tier-a|session-split"
ASLLRP_MANIFEST = ("acquisition/2026-10-17-v1/derived/asllrp-dai2-v1/gloss-manifest-v1/manifest.json",
                   "f8c40aead29ad1cf97c4a3986d326d475f07bf539deec87219ba69cd47e72944")
ASLLRP_PAIRS = "acquisition/2026-10-17-v1/derived/asllrp-dai2-v1/english-gloss-v1/pairs.json"
GLOSS_MAP = "acquisition/2026-10-17-v1/derived/signbank-v1/asl-citizen-gloss-map.json"
DURATIONS_FILE = ROOT / "reports" / "word_bank_asllrp_durations_v1.json"
#: the amendment to word bank v1's gate rule naming Tier A's detector changes (reports/dm_tier_a_gate_amendment.md). Its SHA-256 AS DECLARED
#: is set here in the declaring commit, together with the file's Declared line; "PENDING" refuses the validation (its smoke excepted).
AMENDMENT_FILE = ROOT / "reports" / "dm_tier_a_gate_amendment.md"
AMENDMENT_SHA256 = "4348aa22ee8f86a9edac5963e8b6902573b6c08bffa54833a5050ca321441369"
READ_PARTITIONS = ("train", "val")
NEVER_SIGNERS = ("Ben",)
#: the smoke's floor: items per second over the smoke's wall clock (v1 read ~30k clips/h on one L40S; this grid has ~2.8x the windows)
SMOKE_MIN_ITEMS_PER_SECOND = 1.
FORBIDDEN_MODULES = ("state_to_text", "back_translator", "recognizer_corpora", "text_motion_retrieval", "rerank", "bt_corpora",
                     "evaluate_text_to_motion", "evaluator_diagnostics", "sentence_word_spotting", "score_back_translation",
                     "score_generated_retrieval", "word_retrieval", "validate_", "train_state_to_text", "train_sign_recognizer",
                     "transformers", "fingerspelling_grader", "fs_grader", "train_text_to_motion")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def durations() -> dict:
    return json.loads(DURATIONS_FILE.read_text())


def lemma_candidates(lemmas: Iterable, labels) -> list[tuple[str, str]]:
    """[(lemma, v3d label)] of a caption's lemmas that map to a label (``word_bank.entry_label``; "I" never), one per label, sorted."""
    out, used = [], set()
    for lm in sorted(lemmas):
        lab = wb.entry_label(lm, labels)
        if lab is None or lab == "I" or lab in used:
            continue
        used.add(lab)
        out.append((lm, lab))
    return out


def numbered_variants(lemmas: Iterable[str], labels) -> dict[str, list[str]]:
    """{lemma: [labels]} of the lemmas with no exact v3d label but numbered variant labels (ARREST1, ARREST2, ...). They are **not**
    used (re-review: a number can be another sense, BAT1/BAT2 or FALL1/FALL2; the gloss source holds only an ASL-LEX code per variant, no
    sense, so when unsure they stay out); counted for the report."""
    import re
    by_base: dict[str, list[str]] = {}
    for x in labels:
        m = re.fullmatch(r"([A-Z][A-Z\-]*?)(\d+)", x)
        if m:
            by_base.setdefault(m.group(1), []).append(x)
    lab = set(labels)
    return {lm: sorted(by_base[lm.upper()]) for lm in sorted(set(lemmas))
            if wb.entry_label(lm, lab) is None and lm.upper() in by_base}


# ---- plan ---------------------------------------------------------------------------------------------------------------------------

def make_plan(lemmas: dict, s1_plan: dict, labels, *, weeks: frozenset) -> dict:
    """Every bank-train clip with at least one labelled lemma, its S1 item, candidates and control candidates (the next item's)."""
    item_of = {i["clip"].rsplit(".", 1)[0]: i["item"] for items in s1_plan["items"].values() for i in items}
    lab = set(labels)
    rows = []
    for stem in sorted(lemmas["clips"]):
        c = lemmas["clips"][stem]
        if c["split"] != "bank-train":
            continue
        cands = lemma_candidates(c["lemmas"], lab)
        if cands and stem in item_of:
            rows.append(dict(clip=stem, item=item_of[stem], episode=c["episode"], candidates=cands))
    S.assert_split(sorted({r["episode"] for r in rows}), "bank-train", weeks)
    caps = [r["candidates"] for r in rows]
    for k, r in enumerate(rows):
        r["index"] = k
        r["control"] = wb.control_candidates(caps, k)
    variants = numbered_variants(lemmas["bankable"]["bank-train"], labels)
    return dict(kind="dm-news-bank-tier-a-plan", lemmas_sha256=lemmas.get("_sha256"), s1_plan_sha256=s1_plan.get("_sha256"),
                selector=wb.SELECTOR_RUN, items=rows, counts=dict(items=len(rows), candidates=sum(len(r["candidates"]) for r in rows),
                                                                    lemmas=len({w for r in rows for w, _ in r["candidates"]}),
                                                                    numbered_variants_excluded=len(variants)))


# ---- validation -------------------------------------------------------------------------------------------------------------------

def session_half(session: str) -> str:
    return "dev" if int(sha256(f"{SPLIT_SALT}|{session}".encode())[:8], 16) % 2 == 0 else "report"


def asllrp_inputs(store, labels) -> tuple[list[dict], dict]:
    """Train and val utterances (never Ben: his records are skipped by partition, his CSV rows at the join: the CSV is tokenised whole, then his rows are skipped before any field but the source collection is used), both truth tables, English
    captions, candidates through the lemma -> label mapping."""
    import word_bank as WBS
    from build_asllrp_gloss_manifest import PARTITION, signer as signer_of
    from signtranslator.eval import content_words as CW
    manifest = WBS.load_manifest(store, *ASLLRP_MANIFEST)
    recs = []
    for r in manifest["records"]:
        if r.get("partition") not in READ_PARTITIONS or (r.get("continuous") or {}).get("status") != "converted":
            continue
        who = signer_of(r["source"]["source"])
        if who in NEVER_SIGNERS or PARTITION.get(who) not in READ_PARTITIONS:
            raise SystemExit(f"{r['sign']}: signer {who} is not a train or val signer")
        recs.append(r)
    tables = {coll: (T.parse_table(WBS.pinned(store, key, sha)), fps) for coll, (key, sha, fps) in T.TABLES.items()}
    index = set(labels)
    to_label = {}
    for g, m in json.loads(store.get(GLOSS_MAP))["mapping"].items():
        if m["method"] == "exact" and g in index:
            for c in m["candidates"]:
                to_label.setdefault(c, set()).add(g)
    utts, counts = T.truth_join(recs, tables, lambda g: next(iter(to_label[g])) if len(to_label.get(g, ())) == 1 else None,
                                never_signers=NEVER_SIGNERS, signer_of=signer_of)
    english = {Path(p["utterance_video"]).stem: p["english"] for p in json.loads(store.get(ASLLRP_PAIRS))["pairs"]
               if p.get("utterance_video") and p.get("english") and p.get("partition") in READ_PARTITIONS}
    lex = CW.load_lexicon()
    out = []
    for u, r in zip(utts, recs):
        stem = Path(r["source"]["utterance_video"]).stem
        if u["state"] != "annotated" or stem not in english:
            counts["not_scored"] = counts.get("not_scored", 0) + 1
            continue
        lm, _ = B.caption_lemmas(english[stem], lex)
        out.append(dict(u, half=session_half(u["episode"]), candidates=lemma_candidates(lm, index)))
    caps = [u["candidates"] for u in out]
    for k, u in enumerate(out):
        u["control"] = wb.control_candidates(caps, k)
    return out, counts


def read_clip(u: dict, which: str, gate: wb.Gate, label_index: dict, dur: dict) -> dict:
    cands = u[which]
    res = T.segment(u["compact"], u["spans"], cands, label_index, gate, durations=dur, cache=u.setdefault("_reads", {}))
    emitted = [(s.label, s.lo / T.FPS, (s.hi + 1) / T.FPS) for s in res["spots"]]
    return T.score_emissions(emitted, u["truth"], [lb for _, lb in cands])


def half_read(rows, gate, label_index, dur) -> dict:
    own = T.summarise([read_clip(u, "candidates", gate, label_index, dur) for u in rows])
    ctl = T.summarise([read_clip(u, "control", gate, label_index, dur) for u in rows])
    ncand = sum(len(u["candidates"]) for u in rows)
    nctl = sum(len(u["control"]) for u in rows)
    own_rate = own["emitted"] / ncand if ncand else None
    ctl_rate = ctl["emitted"] / nctl if nctl else None
    return dict(own, own_rate=own_rate, control_rate=ctl_rate, control_ratio=None if not own_rate or ctl_rate is None else ctl_rate / own_rate,
                control=ctl)


def validate(rows: list[dict], label_index: dict, dur: dict) -> dict:
    """Dev choice by word bank v1's declared rule, report half read once at the chosen gate, v1's void floors."""
    import word_bank as WBS
    dev = [u for u in rows if u["half"] == "dev"]
    rep = [u for u in rows if u["half"] == "report"]
    table = []
    for g in T.gate_grid():
        h = half_read(dev, g, label_index, dur)
        table.append(dict(gate=g.to_dict(), key=g.key(), recall=h["recall"], precision=h["precision"], precision_centre=h["precision_centre"],
                          emitted=h["emitted"], control_ratio=h["control_ratio"]))
    chosen = wt.choose_declared(table)
    report = verdict = None
    if chosen is not None:
        g = wb.Gate.from_dict(chosen["gate"])
        report = half_read(rep, g, label_index, dur)
        report["by_collection"] = {c: T.summarise([read_clip(u, "candidates", g, label_index, dur) for u in rep if u["collection"] == c])
                                   for c in sorted({u["collection"] for u in rep})}
        verdict = wt.void_verdict(report)
    return dict(halves=dict(dev=len(dev), report=len(rep)), dev_table=table, chosen=chosen, report=report, verdict=verdict,
                chosen_at_grid_edge=None if chosen is None else T.grid_edges(chosen["gate"]))


def amendment_pinned(path: Path | None = None, pin: str | None = None) -> str:
    """The amendment's SHA-256, refused unless it is declared and its bytes are the ones pinned in code (``AMENDMENT_SHA256``)."""
    import re
    path = AMENDMENT_FILE if path is None else path
    pin = AMENDMENT_SHA256 if pin is None else pin
    raw = path.read_bytes()
    if not re.search(r"^Declared \d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC", raw[:4000].decode("utf-8", "replace"), re.M):
        raise SystemExit(f"{path.name} is not declared")
    if pin == "PENDING" or sha256(raw) != pin:
        raise SystemExit(f"{path.name} is not the declared amendment pinned in code (AMENDMENT_SHA256)")
    return pin


def chosen_gate(validation: dict) -> wb.Gate:
    """The validation's gate, refused unless one was chosen under the rule and the report half did not void Tier A."""
    if validation.get("kind") != "dm-news-bank-tier-a-validation" or validation.get("chosen") is None:
        raise SystemExit("the Tier A validation chose no gate: Tier A does not run")
    if (validation.get("verdict") or {}).get("void") is not False:
        raise SystemExit("the Tier A validation's report half voided Tier A")
    return wb.Gate.from_dict(validation["chosen"]["gate"])


# ---- run ------------------------------------------------------------------------------------------------------------------------------

def spot_item(item: dict, state, read, gate: wb.Gate, label_index: dict, dur: dict) -> tuple[list[dict], dict]:
    """One bank-train item: its Tier A records and the control's emissions. ``read(state, spans, ids) -> compact``."""
    spans = T.window_spans(len(state.timestamps))
    ids = [label_index[lb] for _, lb in item["candidates"] + item["control"]]
    compact = read(state, spans, ids)
    res = T.segment(compact, spans, [tuple(x) for x in item["candidates"]], label_index, gate, durations=dur)
    ctl = T.segment(compact, spans, [tuple(x) for x in item["control"]], label_index, gate, durations=dur) if item["control"] else dict(spots=[])
    recs = [T.tier_a_record(s, clip=item["clip"], item=item["item"], episode=item["episode"]) for s in res["spots"]]
    return recs, dict(windows=len(spans), frames=len(state.timestamps), method=res["method"], control_emitted=len(ctl["spots"]),
                      control_candidates=len(item["control"]), candidates=len(item["candidates"]), records=len(recs))


def open_store(spec: str) -> S.BankStore:
    return S.BankStore(S.make_store(spec), extra_reads=(ASLLRP_MANIFEST[0], ASLLRP_PAIRS, GLOSS_MAP,
                                                       *(k for k, _, _ in T.TABLES.values())))


def plan_main(a) -> int:
    import dm_bank_extract as X
    import dm_bank_spot as SP
    import word_bank as WBS
    store = open_store(a.store)
    lem = SP.load_lemmas(store, a.lemmas_sha256)
    lem["_sha256"] = a.lemmas_sha256
    s1 = X.load_plan(store, a.s1_plan_sha256)
    s1["_sha256"] = a.s1_plan_sha256
    weeks = S.bank_dev_weeks({c["episode"] for c in lem["clips"].values()}, pinned=lem["weeks_sha256"])
    plan = make_plan(lem, s1, WBS.selector_labels(S.make_store(a.store)), weeks=weeks)
    body = S.json_bytes(plan)
    print(json.dumps(dict(plan["counts"], sha256=sha256(body))), flush=True)
    if a.upload:
        store.put(PLAN_KEY, body)
    return 0


def validate_main(a) -> int:
    import torch
    import word_bank as WBS
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    store = open_store(a.store)
    raw = S.make_store(a.store)
    amendment = None if a.smoke else amendment_pinned()
    if not a.smoke and store.exists(VALIDATION_KEY):
        print(f"{VALIDATION_KEY} exists", flush=True)
        return 0
    model, labels = WBS.load_selector(raw, a.device, cache=Path(a.cache_dir))
    label_index = {g: i for i, g in enumerate(labels)}
    rows, counts = asllrp_inputs(raw, labels)
    if a.smoke:                                          # smoke: a keyed sample of sessions' utterances, timed; nothing written
        rows = sorted(rows, key=lambda u: sha256(f"{SPLIT_SALT}|smoke|{u['name']}".encode()))[:a.smoke]
    dur = durations()
    t0 = time.monotonic()

    def load(u):
        state, native, _ = WBS.load_clip(raw, u["state_key"], u["state_sha256"])
        return u, state
    with ThreadPoolExecutor(a.workers) as pool:
        for k, (u, state) in enumerate(pool.map(load, rows)):
            spans = T.window_spans(len(state.timestamps))
            keep = sorted({label_index[lb] for _, lb in u["candidates"] + u["control"]} | {0})
            u["spans"] = spans
            u["compact"] = wb.compact_reads(WBS.window_logp(model, state, spans, a.device, a.batch), keep)
            if (k + 1) % 200 == 0:
                print(f"validation reads {k + 1}/{len(rows)} ({time.monotonic() - t0:.0f} s)", flush=True)
    secs_reads = time.monotonic() - t0
    result = dict(kind="dm-news-bank-tier-a-validation", selector=dict(run=wb.SELECTOR_RUN, sha256=wb.SELECTOR_CHECKPOINT_SHA256),
                  grid=T.GRID.to_dict(), short_frames=T.SHORT_FRAMES, max_repeats=T.MAX_REPEATS, gate_grid=T.GATE_GRID,
                  rule="a corrected re-measurement: word bank v1's declared gate rule (reports/word_bank_gate_rule.md) unchanged, under the "
                  "amendment reports/dm_tier_a_gate_amendment.md (corrected truth, the fixed detector, session-grouped halves); v1 already "
                  "read every ASLLRP train/val session", rule_sha256=wt.DECLARED_RULE_SHA256, amendment_sha256=amendment,
                  rule_values=wt.DECLARED_RULE, truth_counts=counts, split_salt=SPLIT_SALT, **validate(rows, label_index, dur))
    if a.smoke:
        rate = len(rows) / secs_reads if secs_reads > 0 else 0.
        fails = ([] if len(rows) >= max(1, a.smoke // 2) else [f"{len(rows)} utterances read"]) + \
            ([] if rate >= SMOKE_MIN_ITEMS_PER_SECOND else [f"{rate:.2f} utterances/s < {SMOKE_MIN_ITEMS_PER_SECOND}"]) + \
            ([] if len(result["dev_table"]) == len(T.gate_grid()) else ["the gate grid was not swept"])
        print(f"TIER-A-VALIDATE-SMOKE {len(rows)} utterances, {rate:.2f}/s, halves {result['halves']}: "
              f"{'PASS' if not fails else 'FAIL ' + '; '.join(fails)}", flush=True)
        if fails:
            raise SystemExit("ALERT Tier A validation smoke failed: " + "; ".join(fails))
        return 0
    body = json.dumps(result, indent=1, sort_keys=True, default=float).encode()
    store.put(VALIDATION_KEY, body)
    print(json.dumps(dict(sha256=sha256(body), chosen=result["chosen"], verdict=result["verdict"],
                          report=None if result["report"] is None else {k: result["report"][k] for k in
                                                                        ("precision", "precision_centre", "recall", "control_ratio", "emitted")})),
          flush=True)
    return 0


def run_main(a) -> int:
    import torch
    import word_bank as WBS
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    store = open_store(a.store)
    raw = S.make_store(a.store)
    key = f"{S.BANK_PREFIX}/{STAGE}/shards/{a.shard:03d}-of-{a.shards:03d}"
    if not a.smoke and store.exists(key + ".json"):
        print(f"{key}.json exists: nothing to do", flush=True)
        return 0
    plan_raw = store.get(PLAN_KEY)
    if sha256(plan_raw) != a.plan_sha256:
        raise SystemExit(f"{PLAN_KEY}: SHA-256 differs from --plan-sha256")
    plan = json.loads(plan_raw)
    vraw = store.get(VALIDATION_KEY)
    if sha256(vraw) != a.validation_sha256:
        raise SystemExit(f"{VALIDATION_KEY}: SHA-256 differs from --validation-sha256")
    gate = chosen_gate(json.loads(vraw))
    model, labels = WBS.load_selector(raw, a.device, cache=Path(a.cache_dir))
    label_index = {g: i for i, g in enumerate(labels)}
    dur = durations()
    items = [it for it in plan["items"] if it["index"] % a.shards == a.shard]
    if a.smoke:
        items = items[:a.smoke]
    D.assert_names_training_safe([it["item"] if "@" in it["item"] else it["item"] + ".mp4" for it in items])

    def load(it):
        try:
            rep = json.loads(store.get(S.derived_key("s1", "reports", it["item"], ".json")))
            if rep.get("status") != "converted":
                return it, None, "not_converted"
            state, _, _ = WBS.load_clip(raw, rep["state_key"], rep["state_sha256"])
            return it, state, None
        except Exception as e:                       # noqa: BLE001  a bad clip is counted, never silently dropped
            return it, None, type(e).__name__
    read = lambda state, spans, ids: wb.compact_reads(WBS.window_logp(model, state, spans, a.device, a.batch), ids)   # noqa: E731
    t0, records, counts = time.monotonic(), [], collections.Counter()
    with ThreadPoolExecutor(a.workers) as pool:
        for k, (it, state, err) in enumerate(pool.map(load, items)):
            if state is None:
                counts[f"skipped:{err}"] += 1
                continue
            recs, info = spot_item(it, state, read, gate, label_index, dur)
            records += recs
            for f in ("windows", "frames", "control_emitted", "control_candidates", "candidates", "records"):
                counts[f] += info[f]
            counts["items"] += 1
            counts["greedy"] += info["method"] == "greedy"
            if (k + 1) % 200 == 0:
                print(f"Tier A {k + 1}/{len(items)} items, {len(records)} records ({time.monotonic() - t0:.0f} s)", flush=True)
    secs = time.monotonic() - t0
    summary = dict(shard=a.shard, shards=a.shards, counts=dict(counts), seconds=round(secs, 1), plan_sha256=a.plan_sha256,
                   validation_sha256=a.validation_sha256, gate=gate.to_dict())
    if a.smoke:
        rate = counts["items"] / secs if secs > 0 else 0.
        fails = ([] if counts["items"] >= max(1, int(.9 * len(items))) else [f"{counts['items']} of {len(items)} items read"]) + \
            ([] if rate >= SMOKE_MIN_ITEMS_PER_SECOND else [f"{rate:.2f} items/s < {SMOKE_MIN_ITEMS_PER_SECOND}"])
        print(f"TIER-A-SMOKE {json.dumps(summary)}: {'PASS' if not fails else 'FAIL ' + '; '.join(fails)}", flush=True)
        if fails:
            raise SystemExit("ALERT Tier A smoke failed: " + "; ".join(fails))
        return 0
    body = "".join(json.dumps(r, sort_keys=True) + "\n" for r in records).encode()
    store.put(key + ".jsonl", body)
    store.put(key + ".json", S.json_bytes(dict(summary, records_sha256=sha256(body))))
    print(f"TIER-A-SHARD-DONE {a.shard}/{a.shards} {json.dumps(dict(counts))}", flush=True)
    return 0


def merge_main(a) -> int:
    store = open_store(a.store)
    if store.exists(MERGED_KEY):
        print(f"{MERGED_KEY} exists", flush=True)
        return 0
    body, counts = b"", collections.Counter()
    for k in range(a.shards):
        key = f"{S.BANK_PREFIX}/{STAGE}/shards/{k:03d}-of-{a.shards:03d}"
        if not store.exists(key + ".json"):
            raise SystemExit(f"Tier A shard {k} of {a.shards} has not finished")
        summ = json.loads(store.get(key + ".json"))
        part = store.get(key + ".jsonl")
        if sha256(part) != summ["records_sha256"]:
            raise SystemExit(f"shard {k}: records differ from its summary")
        body += part
        counts.update(summ["counts"])
    store.put(MERGED_KEY, body)
    rate = counts["records"] / counts["candidates"] if counts["candidates"] else None
    ctl = counts["control_emitted"] / counts["control_candidates"] if counts["control_candidates"] else None
    store.put(MERGED_KEY.replace(".jsonl", ".json"), S.json_bytes(dict(counts=dict(counts), own_rate=rate, control_rate=ctl,
                                                                      control_ratio=None if not rate or ctl is None else ctl / rate,
                                                                      records_sha256=sha256(body))))
    print(f"TIER-A-DONE {json.dumps(dict(records=counts['records'], items=counts['items'], control_ratio=None if not rate or ctl is None else round(ctl / rate, 4)))}",
          flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--store", default="r2"); pl.add_argument("--lemmas-sha256", required=True); pl.add_argument("--s1-plan-sha256", required=True)
    pl.add_argument("--upload", action="store_true")
    v = sub.add_parser("validate")
    v.add_argument("--store", default="r2"); v.add_argument("--device", default="cuda"); v.add_argument("--cache-dir", required=True)
    v.add_argument("--workers", type=int, default=8); v.add_argument("--batch", type=int, default=512)
    v.add_argument("--smoke", type=int, default=0, help="smoke: N utterances (keyed sample), timed, nothing written")
    r = sub.add_parser("run")
    r.add_argument("--store", default="r2"); r.add_argument("--device", default="cuda"); r.add_argument("--cache-dir", required=True)
    r.add_argument("--plan-sha256", required=True); r.add_argument("--validation-sha256", required=True)
    r.add_argument("--shard", type=int, default=0); r.add_argument("--shards", type=int, default=1)
    r.add_argument("--workers", type=int, default=8); r.add_argument("--batch", type=int, default=512)
    r.add_argument("--smoke", type=int, default=0, help="smoke: the shard's first N items, timed, nothing written")
    m = sub.add_parser("merge")
    m.add_argument("--store", default="r2"); m.add_argument("--shards", type=int, required=True)
    a = p.parse_args(argv)
    return dict(plan=plan_main, validate=validate_main, run=run_main, merge=merge_main)[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
