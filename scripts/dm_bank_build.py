"""S3 of the DailyMoth news word bank: thresholds from bank-dev, the per-word quality gate, the guarded caption leak check and the bank
in the word-cache state format (``reports/research/dm_news_word_bank.md`` sections 3-4; ``reports/dm_news_bank_build.md``). The pure rules
are ``signtranslator.generation.dm_bank``; nothing here is a reader, recogniser or instrument (``FORBIDDEN_MODULES``).

Subcommands (all write-once under ``dm_bank_source.BANK_PREFIX/s3/``):
- ``fit-thresholds --lemmas-sha256 S --shards N``: the consistency bound from **bank-dev only** (``dm_bank.fit_thresholds``: the 5%
  quantile of the null pseudo-lemmas' consistency; it refuses any episode that is not bank-dev, so an evaluation episode or a bank-train
  episode cannot set a threshold). ``thresholds.json``; its SHA-256 is pinned before ``gate`` runs.
- ``gate --thresholds-sha256 T --shards N``: bank-train only. Each word's assigned Tier B instances (``assign-bank-train.jsonl``), each
  passing the physical checks (``dm_bank.physical_check`` on the S2b flags: tracking, forearm, elbows, core length, fingerspelling, point),
  then ``dm_bank.gate_word`` (support, consistency, specificity; the leak check comes next). ``gate.json``.
- ``leak-check --gate-sha256 G --secret-file PATH`` (**local, on the Mac**, as the filter's own drop list): every instance caption of
  every passing word through ``dailymoth.caption_hits`` (the declared fresh-set rule, both directions) against the three pinned
  evaluation sets and the protected copies (secret by path, never printed or written). The only place evaluation text is opened. It writes
  the blocked instances (clip names, no text, no set name) privately (``~/.sign-translator-ops/private/`` and ``LEAK_KEY``, beside S0's
  caption drop list in the private prefix every training read refuses) and
  prints counts. A word with any blocked instance fails ``caption_leak``.
- ``build --gate-sha256 G --leak-sha256 L``: the passing words' exemplars (instance span plus ``dm_bank.EXEMPLAR_PAD`` each side, 24 fps;
  the prototype's instance first, then by distance), ``exemplars/<entry hash>-<k>.npz``, and ``index.json`` (``dm_bank.bank_entry`` per
  word, the fill table, every pin), last.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data import dailymoth as D  # noqa: E402
from signtranslator.data import dm_bank_source as S  # noqa: E402
from signtranslator.generation import dm_bank as B  # noqa: E402

STAGE = "s3"
THRESHOLDS_KEY = f"{S.BANK_PREFIX}/{STAGE}/thresholds.json"
GATE_KEY = f"{S.BANK_PREFIX}/{STAGE}/gate.json"
#: review N6: the leak check's record lives beside S0's caption drop list, in the private prefix every training read refuses (its key names
#: the mirror); only ``build`` reads it, by this exact key and its SHA-256
PRIVATE_PREFIX = D.CAPTION_DROPS_KEY.rsplit("/", 1)[0]
LEAK_KEY = f"{PRIVATE_PREFIX}/dm-news-bank-v1/leak-check.json"
INDEX_KEY = f"{S.BANK_PREFIX}/{STAGE}/index.json"
PRIVATE_LEAK = Path("~/.sign-translator-ops/private/dm_news_bank_leak_check.json").expanduser()
MAX_EXEMPLARS = 16
FORBIDDEN_MODULES = ("state_to_text", "back_translator", "sign_recognizer", "recognizer_corpora", "text_motion_retrieval", "rerank",
                     "bt_corpora", "evaluate_text_to_motion", "evaluator_diagnostics", "sentence_word_spotting", "score_back_translation",
                     "score_generated_retrieval", "word_retrieval", "validate_", "train_state_to_text", "train_sign_recognizer",
                     "transformers", "fingerspelling_grader", "fs_grader")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def read_pinned(store, key: str, sha: str) -> bytes:
    raw = store.get(key)
    if sha256(raw) != sha:
        raise SystemExit(f"{key}: SHA-256 differs from the pinned {sha[:12]}")
    return raw


def spot_results(store, split: str, shards: int) -> list[dict]:
    out = []
    for k in range(shards):
        key = f"{S.BANK_PREFIX}/s2/spot-{split}/{k:03d}-of-{shards:03d}.jsonl"
        if not store.exists(key):
            raise SystemExit(f"spot shard {k} of {shards} ({split}) missing")
        out += [json.loads(x) for x in store.get(key).decode().splitlines() if x.strip()]
    return out


# ---- thresholds (bank-dev) ----------------------------------------------------------------------------------------------------------

def thresholds_from(results: list[dict], weeks: frozenset) -> dict:
    """``dm_bank.fit_thresholds`` on bank-dev results: every episode any result read (positives, negatives, prototypes) is checked."""
    eps = {m["episode"] for r in results if r.get("status") == "spotted" for m in r["matches"]}
    eps |= {r["prototype"]["episode"] for r in results if r.get("status") == "spotted"}
    real = [r for r in results if r.get("status") == "spotted" and not r.get("null")]
    null = [r for r in results if r.get("status") == "spotted" and r.get("null")]
    return B.fit_thresholds(real, null, episodes=eps, weeks=weeks)


# ---- the gate (bank-train) ------------------------------------------------------------------------------------------------------------

def gate_words(results: list[dict], assigned: list[dict], thresholds: dict, flags_of, *, weeks: frozenset, keep_tier_b: bool = True) -> dict:
    """{lemma: {tier, fails, instances, rejected, ...}} over bank-train. ``flags_of(item) -> (Physical, dominant)``. Every instance's
    episode must be bank-train. **Tier A** words (v3d spans, already through Tier A's own detection gate): the physical checks on each
    instance, then support (``min_instances`` from ``min_episodes``); no Tier B statistic applies. **Tier B** words (only when the Tier B
    decision kept it, ``keep_tier_b``): physical checks, then ``dm_bank.gate_word`` (support, the band's consistency and AUC). A lemma
    that passes through Tier A is not gated again through Tier B."""
    S.assert_split(sorted({a["episode"] for a in assigned}), "bank-train", weeks)
    by = {"A": collections.defaultdict(list), "B": collections.defaultdict(list)}
    for a in assigned:
        by[a["tier"]][a["lemma"]].append(a)

    def physical(instances):
        keep, rejected = [], collections.Counter()
        for inst in instances:
            phys, dom = flags_of(inst["item"])
            fails = B.physical_check(phys, inst["lo"], inst["hi"], dom, thresholds["physical"])
            if fails:
                rejected.update(fails)
            else:
                keep.append(inst)
        return keep, rejected
    out = {}
    for lemma in sorted(by["A"]):
        keep, rejected = physical(by["A"][lemma])
        fails = [] if (len(keep) >= thresholds["min_instances"] and len({i["episode"] for i in keep}) >= thresholds["min_episodes"]) \
            else ["support"]
        out[lemma] = dict(tier="A", fails=fails, instances=keep, rejected=dict(rejected), auc=None, consistency=None, prototype=None)
    if keep_tier_b:
        for r in results:
            if r.get("status") != "spotted" or r.get("null") or (r["lemma"] in out and not out[r["lemma"]]["fails"]):
                continue
            keep, rejected = physical(by["B"].get(r["lemma"], []))
            fails = B.gate_word(r, keep, thresholds, leak_ok=True)
            out[r["lemma"]] = dict(tier="B", fails=fails, instances=keep, rejected=dict(rejected), auc=r["auc"], consistency=r["consistency"],
                                   prototype=r["prototype"])
    return out


# ---- the guarded leak check (Mac, secret by path) -------------------------------------------------------------------------------------

def leak_blocked(gate: dict, caption_of, check) -> tuple[dict, dict]:
    """(gate with ``caption_leak`` applied, counts). ``caption_of(clip) -> caption``; ``check(captions) -> [(index, reason)]`` (the guarded
    ``dailymoth.caption_hits``). A word with **any** instance whose caption hits fails ``caption_leak`` (the gate's rule: every instance's
    caption must pass), and ``support`` too when the clean instances would not carry it. Reasons are counted by kind only, never by set."""
    words = sorted(w for w, g in gate.items() if not g["fails"])
    pairs = [(w, i) for w in words for i in gate[w]["instances"]]
    hits = check([caption_of(i["clip"]) for _, i in pairs])
    bad = {k for k, _ in hits}
    out = {w: dict(g) for w, g in gate.items()}
    blocked = collections.Counter()
    for k, (w, i) in enumerate(pairs):
        if k in bad:
            blocked[w] += 1
    th = dict(min_instances=B.GATE["min_instances"], min_episodes=B.GATE["min_episodes"])
    for w, n in blocked.items():
        kept = [i for k, (x, i) in enumerate(pairs) if x == w and k not in bad]
        fails = ["caption_leak"]
        if len(kept) < th["min_instances"] or len({i["episode"] for i in kept}) < th["min_episodes"]:
            fails.append("support")
        out[w] = dict(out[w], instances=kept, fails=fails)
    kinds = collections.Counter(why.split(":", 1)[-1] for _, why in hits)
    return out, dict(checked=len(pairs), blocked_instances=len(bad), words_blocked=len(blocked), kinds=dict(kinds))


# ---- exemplars and the index --------------------------------------------------------------------------------------------------------

def entry_hash(lemma: str) -> str:
    return sha256(f"{B.BANK_VERSION}|{lemma}".encode())[:16]


def rank_instances(g: dict) -> list[dict]:
    """Tier B: the prototype's own instance first (when it survived), then by distance; Tier A: by the selector's value (higher first);
    then by clip name."""
    proto = g.get("prototype")
    if g.get("tier") == "A" or proto is None:
        return sorted(g["instances"], key=lambda i: (-(i.get("value") or 0.), i["clip"], i["lo"]))
    return sorted(g["instances"], key=lambda i: (not (i["clip"] == proto["clip"] and i["lo"] == proto["lo"] and i["hi"] == proto["hi"]),
                                                 i["distance"] if i["distance"] is not None else np.inf, i["clip"]))


def exemplar(state24, inst: dict) -> tuple[object, dict]:
    """(exemplar state, its record) of one instance: frames ``exemplar_window`` of the 24 fps S1 state."""
    from signtranslator.generation.compositional import take_frames
    T = len(state24.timestamps)
    if not 0 <= inst["lo"] <= inst["hi"] < T:
        raise ValueError(f"{inst['item']}: span outside its clip")
    first, last = B.exemplar_window(inst["lo"], inst["hi"], T)
    st = take_frames(state24, np.arange(first, last + 1))
    return st, dict(seconds=round((last - first + 1) / B.FPS, 6), fraction=list(B.core_fraction(inst["lo"], inst["hi"], first, last)),
                    core_seconds=round((inst["hi"] - inst["lo"] + 1) / B.FPS, 6), episode=inst["episode"], source_item=inst["item"],
                    source_span=[inst["lo"], inst["hi"]])


def private_put(raw_store, key: str, body: bytes) -> str:
    """Write-once to the private leak-check key, and nowhere else."""
    if key != LEAK_KEY:
        raise PermissionError(f"{key}: the private prefix takes the leak check only")
    if raw_store.exists(key):
        if sha256(raw_store.get(key)) != sha256(body):
            raise PermissionError(f"{key}: already stored with other bytes (write-once)")
        return sha256(body)
    raw_store.put(key, body)
    return sha256(body)


def private_leak(raw_store, sha: str) -> dict:
    """The leak check's record, read by its exact key and checked against ``sha``."""
    raw = raw_store.get(LEAK_KEY)
    if sha256(raw) != sha:
        raise SystemExit(f"{LEAK_KEY}: SHA-256 differs from --leak-sha256")
    return json.loads(raw)


def check_leak(leak: dict, gate_sha: str) -> dict:
    """The leak check must be this gate's: its kind and the gate's SHA-256 (review N9: a leak check of another gate is refused)."""
    if leak.get("kind") != "dm-news-bank-leak-check" or leak.get("gate_sha256") != gate_sha:
        raise SystemExit("the leak check was not run on this gate")
    return leak


def build_index(gate: dict, surface: dict, load_state24, put_state, pins: dict) -> dict:
    """The bank index: every passing word's ranked exemplars (at most ``MAX_EXEMPLARS``), written by ``put_state(name, state) -> (key,
    sha)``; the fill table; the pins."""
    entries = {}
    for w in sorted(gate):
        g = gate[w]
        if g["fails"]:
            continue
        ex = []
        for k, inst in enumerate(rank_instances(g)[:MAX_EXEMPLARS]):
            st, rec = exemplar(load_state24(inst["item"]), inst)
            key, digest = put_state(f"{entry_hash(w)}-{k:02d}", st)
            ex.append(dict(rec, state_key=key, state_sha256=digest))
        entries[B.entry_of(w)] = B.validate_entry(B.bank_entry(w, ex))
    return dict(kind="dm-news-bank-index", bank_version=B.BANK_VERSION, via=B.VIA, prefix=B.PREFIX, entries=entries,
                table=B.fill_table(entries, surface), counts=dict(words=len(entries), exemplars=sum(len(e["instances"]) for e in entries.values()),
                                                                  gated=len(gate), refused=sum(1 for g in gate.values() if g["fails"])),
                **pins)


# ---- commands ----------------------------------------------------------------------------------------------------------------------

def open_store(spec: str) -> S.BankStore:
    from signtranslator.data.dm_bank_source import make_store
    return S.BankStore(make_store(spec))


def lemmas_of(store, sha: str) -> dict:
    import dm_bank_spot as SP
    return SP.load_lemmas(store, sha)


def fit_main(a) -> int:
    store = open_store(a.store)
    lem = lemmas_of(store, a.lemmas_sha256)
    weeks = S.bank_dev_weeks({c["episode"] for c in lem["clips"].values()}, pinned=lem["weeks_sha256"])
    th = thresholds_from(spot_results(store, "bank-dev", a.shards), weeks)
    th.update(lemmas_sha256=a.lemmas_sha256, spot=B.SpotParams().to_dict())
    body = S.json_bytes(th)
    store.put(THRESHOLDS_KEY, body)
    print(json.dumps(dict(thresholds_summary(th), sha256=sha256(body))), flush=True)
    return 0


def thresholds_summary(th: dict) -> dict:
    """What ``fit-thresholds`` prints (output only; the stored file is ``th`` itself): per band its bounds (or none) and counts."""
    return dict(bands={k: {x: v.get(x) for x in ("min_auc", "consistency_max", "null_fit", "null_eval", "real")}
                       for k, v in sorted((th.get("bands") or {}).items())}, feature_set=th.get("feature_set"), episodes=th.get("episodes"))


TIERB_KEY = f"{S.BANK_PREFIX}/{STAGE}/tierb-decision.json"
#: SHA-256 of reports/dm_bank_tierb_rule.md AS DECLARED. Set in the declaring commit, together with the rule file's Declared line:
#: stamp the line, compute `shasum -a 256 reports/dm_bank_tierb_rule.md`, write it here, commit both. "PENDING" refuses every S2b spot
#: and every decision.
TIERB_RULE_SHA256 = "1231d0f2348ed6321dcf14b026cbd2d641b6f9064ffae335a6567d6216e2949c"
TIERB_RULE_FILE = ROOT / "reports" / "dm_bank_tierb_rule.md"


def rule_pinned(path: Path | None = None, pin: str | None = None) -> str:
    """The declared rule's SHA-256, refused unless the file is declared and its bytes are the ones pinned in code (``TIERB_RULE_SHA256``)."""
    import dm_bank_spot as SP
    path = TIERB_RULE_FILE if path is None else path
    pin = TIERB_RULE_SHA256 if pin is None else pin
    if not SP.rule_declared(path):
        raise SystemExit(f"{path.name} is not declared")
    got = sha256(path.read_bytes())
    if pin == "PENDING" or got != pin:
        raise SystemExit(f"{path.name} is not the declared rule pinned in code (TIERB_RULE_SHA256): {got[:12]}")
    return got


def code_identity() -> dict:
    """The commit (git, or the launcher's BUNDLE_COMMIT) and the code tree's digest the decision was computed with."""
    import subprocess
    import word_bank as WBS
    commit = os.environ.get("BUNDLE_COMMIT")
    if not commit:
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
            dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
            commit += "+dirty" if dirty else ""
        except (OSError, subprocess.CalledProcessError):
            commit = None
    return dict(commit=commit, code_digest=WBS.code_digest())


def tierb_table(dec: dict) -> str:
    """The per-band table the rule reports (counts and rates only)."""
    lines = ["band | real words | real passing | null-B sets | null-B passing | p0 | U95 (Clopper-Pearson) | N x U95"]
    for band, v in dec["per_band"].items():
        lines.append(" | ".join(str(x) for x in (band, v["real"], v["real_passed"], v["null_eval"], v["null_eval_passed"], v["p0"], v["u95"],
                                                 v["expected_false"])))
    lines.append(f"R = {dec['R']}, E0 = {dec['E0']}, E0/R = {dec['E0_over_R']}, floor share {dec['floor_share']}, median AUC of passing "
                 f"{dec['median_auc_passing']}; checks {dec['checks']}: {dec['decision']}")
    return "\n".join(lines)


def word_gate(r: dict, thresholds: dict, flags_of) -> dict:
    """One spot result (real word or null set) through the full per-word gate on its own accepted positives: physical checks per
    instance, support (``min_instances`` from ``min_episodes``) and the band's bounds (no leak check: bank-dev decides nothing else)."""
    keep = []
    for m in r["matches"]:
        if m["positive"] and m["accepted"]:
            phys, dom = flags_of(m["item"])
            if not B.physical_check(phys, m["lo"], m["hi"], dom, thresholds["physical"]):
                keep.append(m)
    support = len(keep) >= thresholds["min_instances"] and len({m["episode"] for m in keep}) >= thresholds["min_episodes"]
    return dict(band=B.band_of(len(r.get("positives") or ())), passed=bool(support and B.passes_bounds(r, thresholds)), auc=r.get("auc"),
                proto_frames=r["prototype"]["hi"] - r["prototype"]["lo"] + 1)


def tierb_rows(results: list[dict], thresholds: dict, flags_of, labels, *, weeks: frozenset) -> tuple[list[dict], list[dict]]:
    """(real rows, null-B rows) for ``dm_bank.tierb_verdict``: bank-dev words **without a v3d label** and the evaluation half of the null
    sets, each through ``word_gate``. Every episode the results read must be bank-dev."""
    from signtranslator.generation import word_bank as wb
    eps = {m["episode"] for r in results if r.get("status") == "spotted" for m in r["matches"]}
    S.assert_split(sorted(eps), "bank-dev", weeks)
    lab = set(labels)
    real, null = [], []
    for r in results:
        if r.get("status") != "spotted" or not B.band_of(len(r.get("positives") or ())):
            continue
        if r.get("null"):
            if B.null_half(r["lemma"]) == "eval":
                null.append(word_gate(r, thresholds, flags_of))
        else:
            label = wb.entry_label(r["lemma"], lab)
            if label is None or label == "I":
                real.append(word_gate(r, thresholds, flags_of))
    return real, null


def flags_reader(store):
    """``flags_of(item) -> (Physical, dominant)`` from S2b's features files (cached per episode)."""
    import dm_bank_spot as SP
    cache = {}

    def flags_of(item: str):
        ep = D.episode_of_any(item if "@" in item else item + ".mp4")
        if ep not in cache:
            arrays, index = SP.load_episode(store, ep)
            cache[ep] = (arrays, {i["item"]: i for i in index["items"]}, index["dominant"])
        arrays, items, dom = cache[ep]
        it = items[item]
        sl = slice(it["offset"], it["offset"] + it["frames"])
        phys = B.Physical(hand={s: arrays[f"hand_{s}"][sl] for s in ("Left", "Right")},
                          forearm={s: arrays[f"forearm_{s}"][sl] for s in ("Left", "Right")},
                          elbow_in_image={s: arrays[f"elbow_{s}"][sl] for s in ("Left", "Right")},
                          wrist_speed={s: arrays[f"speed_{s}"][sl].astype(np.float64) for s in ("Left", "Right")},
                          finger_speed=arrays["finger_speed"][sl].astype(np.float64), index_extended=arrays["index_extended"][sl])
        return phys, dom
    return flags_of


def decide_main(a) -> int:
    """The Tier B keep/drop decision (reports/dm_bank_tierb_rule.md, which must be declared) on bank-dev: write-once."""
    import word_bank as WBS
    rule_sha = rule_pinned()
    store = open_store(a.store)
    th = json.loads(read_pinned(store, THRESHOLDS_KEY, a.thresholds_sha256))
    lem = lemmas_of(store, th["lemmas_sha256"])
    weeks = S.bank_dev_weeks({c["episode"] for c in lem["clips"].values()}, pinned=lem["weeks_sha256"])
    results = spot_results(store, "bank-dev", a.shards)
    real, null = tierb_rows(results, th, flags_reader(store), WBS.selector_labels(S.make_store(a.store)), weeks=weeks)
    floor = int(round(min(B.CORE_SECONDS) * B.FPS))
    dec = dict(B.tierb_verdict(real, null, floor_frames=floor), thresholds_sha256=a.thresholds_sha256, rule="reports/dm_bank_tierb_rule.md",
               rule_sha256=rule_sha, **code_identity())
    body = S.json_bytes(dec)
    store.put(TIERB_KEY, body)
    print(tierb_table(dec), flush=True)
    print(json.dumps(dict(keep=dec["keep"], sha256=sha256(body))), flush=True)
    return 0


def load_decision(store, sha: str) -> dict:
    dec = json.loads(read_pinned(store, TIERB_KEY, sha))
    if dec.get("kind") != "dm-news-bank-tierb-decision" or not isinstance(dec.get("keep"), bool):
        raise SystemExit("not a Tier B decision")
    return dec


def gate_main(a) -> int:
    import dm_bank_spot as SP
    store = open_store(a.store)
    th = json.loads(read_pinned(store, THRESHOLDS_KEY, a.thresholds_sha256))
    dec = load_decision(store, a.tierb_decision_sha256)
    if dec["thresholds_sha256"] != a.thresholds_sha256:
        raise SystemExit("the Tier B decision was not taken on these thresholds")
    lem = lemmas_of(store, th["lemmas_sha256"])
    weeks = S.bank_dev_weeks({c["episode"] for c in lem["clips"].values()}, pinned=lem["weeks_sha256"])
    results = spot_results(store, "bank-train", a.shards) if dec["keep"] else []
    assigned = [json.loads(x) for x in store.get(f"{S.BANK_PREFIX}/s2/assign-bank-train.jsonl").decode().splitlines() if x.strip()]
    flags_of = flags_reader(store)
    gate = gate_words(results, assigned, th, flags_of, weeks=weeks, keep_tier_b=dec["keep"])
    body = S.json_bytes(dict(kind="dm-news-bank-gate", thresholds_sha256=a.thresholds_sha256, words=gate))
    store.put(GATE_KEY, body)
    fails = collections.Counter(f for g in gate.values() for f in g["fails"])
    print(json.dumps(dict(words=len(gate), passing=sum(not g["fails"] for g in gate.values()), fails=dict(fails), sha256=sha256(body))),
          flush=True)
    return 0


def leak_main(a) -> int:
    """Local only: the evaluation sets are opened here and nowhere else; the secret is read by path."""
    import dm70_fresh_set as F
    import dm70_train_caption_drops as CD
    from signtranslator.data.dm_bank_source import make_store
    raw_store = make_store(a.store)
    store = S.BankStore(raw_store)
    gate = json.loads(read_pinned(store, GATE_KEY, a.gate_sha256))["words"]
    src = S.open_source(store.fetch)
    captions = {r.stem: r.caption for r in src.rows()}
    secret = F.read_secret(a.secret_file)
    fstore = F.GuardedStore(raw_store)
    sets = {n: fstore.get(D.PINNED_EVAL_TEXT_KEYS[n]) for n in D.PINNED_EVAL_TEXT_SETS}
    protected = (CD.protected_texts(fstore, secret), secret)
    out, counts = leak_blocked(gate, lambda clip: captions[clip], lambda caps: D.caption_hits(caps, sets, protected=protected))
    body = S.json_bytes(dict(kind="dm-news-bank-leak-check", gate_sha256=a.gate_sha256, rule="dailymoth.caption_hits (both directions, "
                             "pinned evaluation sets and protected copies)", eval_sets=dict(D.PINNED_EVAL_TEXT_SETS),
                             protected_key_id=F.key_id(secret), counts=dict(checked=counts["checked"],
                             blocked_instances=counts["blocked_instances"], words_blocked=counts["words_blocked"]),
                             words=out))
    CD.write_private(body, PRIVATE_LEAK)
    private_put(raw_store, LEAK_KEY, body)
    print(json.dumps(dict(checked=counts["checked"], blocked_instances=counts["blocked_instances"], words_blocked=counts["words_blocked"],
                          sha256=sha256(body))), flush=True)
    return 0


def build_main(a) -> int:
    from signtranslator.data.dm_bank_source import make_store
    from signtranslator.pose.multichannel import MultichannelMotion
    store = open_store(a.store)
    if store.exists(INDEX_KEY):
        print(f"{INDEX_KEY} exists", flush=True)
        return 0
    gate_doc = json.loads(read_pinned(store, GATE_KEY, a.gate_sha256))
    leak = check_leak(private_leak(make_store(a.store), a.leak_sha256), a.gate_sha256)
    th = json.loads(read_pinned(store, THRESHOLDS_KEY, gate_doc["thresholds_sha256"]))
    lem = lemmas_of(store, th["lemmas_sha256"])
    reports = {}

    def load_state24(item: str):
        if item not in reports:
            reports[item] = json.loads(store.get(S.derived_key("s1", "reports", item, ".json")))
        r = reports[item]
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "s.npz").write_bytes(store.get(r["state_key"]))
            return B.at_rate(MultichannelMotion.load(Path(t) / "s.npz", expected_sha256=r["state_sha256"]))

    def put_state(name: str, st):
        key = f"{S.BANK_PREFIX}/{STAGE}/exemplars/{name}.npz"
        with tempfile.TemporaryDirectory() as t:
            digest = st.save(Path(t) / "s.npz")
            store.put(key, (Path(t) / "s.npz").read_bytes())
        return key, digest
    index = build_index(leak["words"], lem["surface"], load_state24, put_state,
                        dict(gate_sha256=a.gate_sha256, leak_sha256=a.leak_sha256, thresholds_sha256=gate_doc["thresholds_sha256"],
                             lemmas_sha256=th["lemmas_sha256"]))
    body = S.json_bytes(index)
    store.put(INDEX_KEY, body)
    print(json.dumps(dict(index["counts"], sha256=sha256(body))), flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fit-thresholds")
    f.add_argument("--store", default="r2"); f.add_argument("--lemmas-sha256", required=True); f.add_argument("--shards", type=int, default=1)
    dc = sub.add_parser("decide-tierb")
    dc.add_argument("--store", default="r2"); dc.add_argument("--thresholds-sha256", required=True); dc.add_argument("--shards", type=int, default=1)
    g = sub.add_parser("gate")
    g.add_argument("--store", default="r2"); g.add_argument("--thresholds-sha256", required=True); g.add_argument("--shards", type=int, default=1)
    g.add_argument("--tierb-decision-sha256", required=True)
    lk = sub.add_parser("leak-check")
    lk.add_argument("--store", default="r2"); lk.add_argument("--gate-sha256", required=True)
    lk.add_argument("--secret-file", required=True, help="path only; the secret is never printed or written")
    b = sub.add_parser("build")
    b.add_argument("--store", default="r2"); b.add_argument("--gate-sha256", required=True); b.add_argument("--leak-sha256", required=True)
    a = p.parse_args(argv)
    return {"fit-thresholds": fit_main, "decide-tierb": decide_main, "gate": gate_main, "leak-check": leak_main, "build": build_main}[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
