"""Candidate v7 read (rule: ``reports/dm_v7_read_rule.md``): is RC0 candidate v6 with the news bank fill (v7) non-inferior to candidate
v6 on instrument v1's likelihood margin over each form's own blank, with every guard kept, while signing more content words?

Two stages, declared together (the left-margin freeze read's pattern):
- **Stage A** (``--stage A``): ``dm70-fresh-v1-dev`` (927 captions, 48 episodes), draws 221-228: a mechanical go / no-go on point
  estimates. Nothing is adopted.
- **Stage B** (``--stage B``): ``dm70-fresh-v1-test`` (2,000 captions, 230 episodes), draws 201-215: the decision. FLEURS is not read
  for v7 (its rows are v6's, copied). **Refused until stage A's stored verdict says go**: before that its store opens no key of the
  fresh sets, of the fresh baseline read or of the left-margin freeze read's stage B.

**v7 composes the audited medoid** (each bank entry's draw-0 exemplar, the one the signer audit judged and the one that ships) in every
draw; the draws vary the generator's v6 words only. **No v7 reading before declaration:** ``plan``, ``preflight`` and ``run-draw``
refuse unless the rule file is the declared one (``check_declared``) and carries its declaration line. ``repro-measure`` (the GPU dry
run before declaration) reads v6 only: its reader refuses any v7 form (``read_forms``).

**The base is read once, already.** Candidate v6 (R+P+L+FL0.1) was read on these captions and draws by the declared left-margin freeze
read (rule ``8eb6f61f…``; verdicts stage A ``4d04f895…``, stage B ``788e7403…``). This read reuses those stored readings and reads only
v7 on the sentences the fill changes; an unchanged sentence's v7 is v6 bit for bit (its reading is v6's, ``copied_from``). The reuse is
licensed by the **reproduction check**, both stages, every draw: v6 re-composed (CPU) on **every changed sentence** must give the stored
pre-filter state digest exactly; on a **sample of 32 changed sentences per draw** (keyed hash, spread across episodes) v6 is re-read by the
same code path and batch size as v7 (``timed_vocab_read.read_subsets``, blocks of 32) and must give the stored own, deranged and blank
likelihoods within 1e-3 nats, the beam criteria, the same recogniser v2 own and next recall and the same wrist readings; and the
environment (python, torch with its CUDA build, transformers, tokenizers, GPU) must be the stored run's. A reproduction or environment
miss **refuses that pod** (status 5, recorded under ``refused/``; no v7 reading is taken; the draw is re-run on another pod). **Void**
is kept for a control miss after v7's readings exist.

    python scripts/dm_v7_read.py --stage A|B plan --declared-sha SHA --output-file P [--store-key K]   text only: preconditions
    python scripts/dm_v7_read.py --stage A|B preflight --declared-sha SHA --plan P --draws K ...         the pod: pins, environment
    python scripts/dm_v7_read.py --stage A|B run-draw --declared-sha SHA --draw K --plan P --output-dir D --device cuda
    python scripts/dm_v7_read.py --stage A|B control --draw K --plan P --dir D --output-file D/control.json
    python scripts/dm_v7_read.py --stage B stage-a-go [--declared-sha SHA]
    python scripts/dm_v7_read.py --stage A|B verdict --declared-sha SHA --output-file W/verdict.json
    python scripts/dm_v7_read.py --stage A dry-run --output-file F                      dev only, text only, counts only
    python scripts/dm_v7_read.py --stage A compose-check --draw 221 --output-file F      dev only, CPU: every compose, no reader
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "wrist_comp")):
    if p not in sys.path:
        sys.path.insert(0, p)

PROBE = "dm-v7-read"
RULE = ROOT / "reports" / "dm_v7_read_rule.md"
JOB_FILE = "runpod/fleet/dm_v7_read.sh"
STAGES = ("A", "B")
R20 = "acquisition/2026-10-17-v1/youtube-asl-v1/round20"
ROOT_PREFIX = f"{R20}/dm-v7-read"
PREFIXES = {"A": f"{ROOT_PREFIX}/stage-a", "B": f"{ROOT_PREFIX}/stage-b"}
STAGE_A_VERDICT_KEY = f"{PREFIXES['A']}/verdict.json"
# ---- the base: candidate v6 as the left-margin freeze read stored it ---------------------------------------------------------
WF_PREFIX = f"{R20}/wrist-freeze-read"
WF_PREFIXES = {"A": f"{WF_PREFIX}/stage-a", "B": f"{WF_PREFIX}/stage-b"}
WF_RULE_SHA256 = "8eb6f61f1a295e7aa9492e1578047fd2b56787428c73c51ef7b73a10a94ab43c"
WF_VERDICTS = {"A": (f"{WF_PREFIXES['A']}/verdict.json", "4d04f895e143553fac1e23deeb27080cbfe845792ee1ddb6de901566a5d4b681"),
               "B": (f"{WF_PREFIXES['B']}/verdict.json", "788e74034ef8d37578b848442bfede0953bb4f51641a3251735adc25a32814a2")}
BASE = "R+P+L+FL0.1"                    # candidate v6
ARM = "R+P+L+FL0.1+B"                   # candidate v7
V5 = "R+P+L"
VARIANT = {"freeze": {"left": 0.1}}
DECISION = (ARM, BASE)
DRAWS = {"A": tuple(range(221, 229)), "B": tuple(range(201, 216))}
# ---- the bank, frozen before stage A -------------------------------------------------------------------------------------------
BANK_INDEX_SHA256 = "8e8a7c0f6dbe5abbfba0028ceeee7febf903a08d49b7c2b79f2dcd8d3bf72a63"
AUDITED_INDEX_KEY = "acquisition/2026-12-29-v1/dm-news-bank-v1/s3/index-audited.json"
AUDITED_INDEX_SHA256: str | None = None          # pinned by the audit addendum to the rule; None refuses every plan
FILL_SHA256 = "69d39f21473baa97475e427c8c07430ce61798a0a6a90a499ec7986480cdfab3"   # FILL_PHRASES, FILL_HOMOGRAPHS (fill_digest); tested
# ---- the rule's constants -----------------------------------------------------------------------------------------------------
NI_MARGIN = .015
SPECIFIC_MARGIN = .015
CHANGED_MARGIN = .05                              # the coordinator's choice on the power simulation (rule section 11)
BLEU_MARGIN = .50
SPOT_FLOOR = -.02
MIN_CHANGED_B = 350                               # stage B refused below it (reports/dm_v7_power.json)
REPRO_PER_DRAW = 32
REPRO_SALT = "dm-v7-read-repro|"
LIKELIHOOD_TOLERANCE = 1e-3
#: the beam criteria, set before declaration from the GPU dry run's measurement (``repro-measure`` on dev draw 221): 0 flips and no
#: BLEU tolerance means identical hypotheses
REPRO_MAX_FLIP_SHARE = 0.
REPRO_BLEU_TOLERANCE: float | None = None
BANK_INDEX_KEY = "acquisition/2026-12-29-v1/dm-news-bank-v1/s3/index.json"
ENV_KEYS = ("python", "torch", "transformers", "tokenizers", "gpu")
MEDOID = 0                                        # v7's exemplar in every draw: the audited medoid (draw 0 of each entry)
REFUSED = 5                                       # a pod's reproduction or environment miss: refused, recorded, re-run elsewhere
AVATAR_CODE_DIGEST = "5ea19db370026a160479e92528543e839eb7f0bc209c30fe402c85fc5cb6ce64"
FB_PREFIX = f"{R20}/fresh-baseline-read"
BOOT = 10000
ALPHA = .025
SEED = 0
READ_FIELDS = ("hypothesis", "own", "deranged", "tokens", "blank_own", "recall", "recall_mismatched", "wrist", "frames")

STAGE: str | None = None
_STAGE_A_GO = False


# ---- identity ------------------------------------------------------------------------------------------------------------------

def extra_files() -> tuple:
    import wrist_freeze_read as WFR
    return tuple(dict.fromkeys(WFR.EXTRA_FILES + (JOB_FILE, "reports/dm_v7_read_rule.md", "configs/rc0/candidate_v6.json",
                                                  "configs/rc0/candidate_v6_code_pins.json", "configs/rc0/candidate_v5_code_pins.json",
                                                  "configs/rc0/candidate_v4_code_pins.json", "configs/rc0/candidate_v7_dm.json",
                                                  "scripts/wrist_comp/engine.py", "scripts/wrist_comp/stage_guard.py")))


def code_digest() -> str:
    from signtranslator.eval import provenance
    try:
        return provenance.code_digest(extra_files=extra_files())
    except OSError as error:
        raise SystemExit(f"no code digest ({error}): a read that cannot name its code is void")


def rule_sha256() -> str:
    try:
        return hashlib.sha256(RULE.read_bytes()).hexdigest()
    except OSError as error:
        raise SystemExit(f"no rule file ({error})")


def check_declared(sha: str | None) -> str:
    import wrist_freeze_read as WFR
    if not sha:
        raise SystemExit("no declared rule: set DM_DECLARED to the SHA-256 of reports/dm_v7_read_rule.md")
    return WFR.check_declared(sha, rule=RULE)


def declared_time() -> str | None:
    import wrist_freeze_read as WFR
    return WFR.declared_time(RULE)


def fill_digest() -> str:
    from signtranslator.generation import dm_bank as B
    body = json.dumps(dict(phrases=[list(p) for p in B.FILL_PHRASES], homographs=sorted(B.FILL_HOMOGRAPHS)), sort_keys=True)
    return hashlib.sha256(body.encode()).hexdigest()


def environment() -> dict:
    """``provenance.environment`` (compared with the stored run's) plus the CUDA build and cuDNN (recorded)."""
    import torch
    from signtranslator.eval.provenance import environment as env
    out = env()
    out.update(cuda=getattr(torch.version, "cuda", None),
               cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None)
    return out


def environment_misses(here: dict, stored: dict) -> list[str]:
    return [f"environment {k}: {here.get(k)!r}, the stored run's {stored.get(k)!r}" for k in ENV_KEYS if here.get(k) != stored.get(k)]


# ---- the store guard -----------------------------------------------------------------------------------------------------------

def stage_a_verdict_go(raw: bytes | None, *, declared: str | None = None, digest: str | None = None) -> tuple[bool, str]:
    """(go, why) of this read's stored stage-A verdict bytes."""
    if raw is None:
        return False, "stage A's verdict is not stored"
    try:
        v = json.loads(raw)
    except json.JSONDecodeError:
        return False, "stage A's verdict is not JSON"
    if not isinstance(v, dict) or v.get("kind") != f"{PROBE}-stage-a-verdict" or v.get("stage") != "A":
        return False, "the stored object is not stage A's verdict"
    if declared is not None and v.get("declared_rule_sha256") != declared:
        return False, "stage A was read under another rule"
    if digest is not None and v.get("code_digest") != digest:
        return False, "stage A was read by other code"
    if v.get("void") is not False:
        return False, "stage A is void"
    if v.get("choice") != "go" or v.get("go") is not True:
        return False, "stage A said no-go"
    return True, "stage A says go"


def configure(stage: str, inner=None) -> None:
    global STAGE, _STAGE_A_GO
    if stage not in STAGES:
        raise SystemExit(f"--stage must be one of {STAGES}")
    STAGE, _STAGE_A_GO = stage, False
    if stage == "B" and inner is not None:
        raw = inner.get(STAGE_A_VERDICT_KEY) if inner.exists(STAGE_A_VERDICT_KEY) else None
        _STAGE_A_GO = stage_a_verdict_go(raw, declared=rule_sha256(), digest=code_digest())[0]


def allowed(key: str, *, exempt: frozenset = frozenset()) -> bool:
    """What this stage may open (rule section 4):
    - this read's own prefix; of the left-margin freeze read's prefix only this stage's stored inputs, draws, controls and caches, and
      its verdict (stage B: none of it before stage A's go); of the fresh baseline read's prefix nothing in stage A and nothing in stage B
      before stage A's go (it holds the test set's plan with its captions and per-sentence test readings);
    - of the bank's prefix only ``s3/`` (the index, the audited index, the exemplars);
    - of the fresh sets: stage A the dev set's pinned file only; stage B the test and FLEURS files only, and only after stage A's go;
    - everything else as the fresh baseline allows (its engine inputs: resources, bundle, caches, checkpoints, blank template), which
      refuses the DailyMoth mirrors, the protected sets, How2Sign c00/test and every reserve."""
    import dm70_fresh_set as F
    import fresh_baseline_read as FB
    if STAGE not in STAGES:
        raise SystemExit("configure the stage first")
    if key.startswith(f"{ROOT_PREFIX}/"):
        return key.startswith(f"{PREFIXES[STAGE]}/") or key == STAGE_A_VERDICT_KEY
    if key in exempt:
        return True
    if key.startswith(f"{FB_PREFIX}/"):                # the fresh baseline's test plan and per-sentence test readings
        return STAGE == "B" and _STAGE_A_GO
    if key.startswith(f"{WF_PREFIX}/"):
        if not key.startswith(f"{WF_PREFIXES[STAGE]}/"):
            return False
        if STAGE == "B" and not _STAGE_A_GO:
            return False
        rest = key[len(WF_PREFIXES[STAGE]) + 1:]
        return rest == "verdict.json" or rest.split("/", 1)[0] in ("inputs", "draws", "caches")
    from signtranslator.data import dailymoth as D
    low = key.lower()
    if any(n in low for n in D.MIRROR_NAMES) or "dailymoth" in low or low.startswith(D.FILTERED_PREFIX.lower()):
        return False                                    # no DailyMoth bytes: the base's readings and the bank's exemplars carry all
    if key.startswith("acquisition/2026-12-29-v1/dm-news-bank-v1/"):
        return key.startswith("acquisition/2026-12-29-v1/dm-news-bank-v1/s3/")
    if key.startswith(f"{F.OUT_PREFIX}/"):
        dev, test, fleurs = (F.FINAL_SETS[s][0] for s in ("dm70-fresh-v1-dev", "dm70-fresh-v1-test", "fleurs-devtest-fresh-v1"))
        if STAGE == "A":
            return key == dev
        return _STAGE_A_GO and key in (test, fleurs)
    return FB.allowed(key)


class Store:
    """Reads through ``allowed``; writes only under this stage's prefix, write-once (identical bytes accepted)."""

    def __init__(self, inner, exempt: frozenset = frozenset()) -> None:
        self._inner, self.exempt, self.opened = inner, exempt, []

    def check(self, key: str) -> None:
        if not allowed(key, exempt=self.exempt):
            raise SystemExit(f"{key}: refused (stage {STAGE})")

    def get(self, key: str) -> bytes:
        self.check(key)
        self.opened.append(key)
        return self._inner.get(key)

    def exists(self, key: str) -> bool:
        self.check(key)
        return self._inner.exists(key)

    def list(self, prefix: str) -> list:
        self.check(prefix.rstrip("/") + "/x")
        return [k for k in self._inner.list(prefix) if allowed(k, exempt=self.exempt)]

    def put(self, key: str, payload: bytes) -> str:
        if not key.startswith(f"{PREFIXES[STAGE]}/"):
            raise SystemExit(f"{key}: this stage writes under {PREFIXES[STAGE]}/ only")
        digest = hashlib.sha256(payload).hexdigest()
        if self._inner.exists(key):
            if hashlib.sha256(self._inner.get(key)).hexdigest() != digest:
                raise SystemExit(f"{key}: stored with other bytes (write-once)")
            return digest
        return self._inner.put(key, payload)


def open_store(spec: str, stage: str) -> Store:
    import wrist_freeze_read as WFR
    from train_text_to_motion import make_store
    inner = make_store(spec)
    configure(stage, inner)
    WFR.configure(stage)                         # its draws and exemptions are this read's (same draws, same caches)
    return Store(inner, WFR.listed_exemptions(inner, stage))


# ---- the bank -------------------------------------------------------------------------------------------------------------------

def load_audited_index(store) -> dict:
    """The audited index (rule section 9): pinned by the audit addendum, made from the built index by ``dm_bank_audit.audited_index``."""
    import rc_dm_bank as RDB
    if AUDITED_INDEX_SHA256 is None:
        raise SystemExit("the audited bank index is not pinned (AUDITED_INDEX_SHA256): the audit addendum comes first")
    if fill_digest() != FILL_SHA256:
        raise SystemExit("dm_bank.FILL_PHRASES or FILL_HOMOGRAPHS is not the frozen list")
    index = RDB.load_index(store.get(AUDITED_INDEX_KEY), AUDITED_INDEX_SHA256)
    check_audit_index(index)
    return index


def check_audit_index(index: dict) -> None:
    if (index.get("audit") or {}).get("base_index_sha256") != BANK_INDEX_SHA256:
        raise SystemExit("the audited index is not made from the built bank index")


def bank_views(b: dict, res: dict, index: dict) -> tuple[dict, dict]:
    """The engine's views with the bank's entries admitted (``rc_dm_bank.add_views``): typical seconds in the vocabulary, the medoid's own
    core fraction (``MEDOID``, every draw)."""
    import rc_dm_bank as RDB
    return RDB.add_views(b, res, index, MEDOID)


def bank_states(store, index: dict, entries) -> dict:
    """The medoid exemplars' states of ``entries``, each loaded at its pinned SHA-256 (``evaluate_text_to_motion.load_state``, as the
    engine loads the generator's cached states)."""
    import rc_dm_bank as RDB
    from evaluate_text_to_motion import load_state
    return RDB.exemplar_states(index, entries, lambda key, sha: load_state(store, key, sha), MEDOID)[0]


def bank_exemplars(store, index: dict, rows: list[dict], changed, generator_states: dict) -> dict:
    """The medoids the changed sentences fill, conformed to the generator's fixed channel layouts (``rc_dm_bank.conform_exemplars``), so
    they join the generator's word clips as candidate v7 ships them; refused unless every generator state holds that layout."""
    import rc_dm_bank as RDB
    bad = sorted({m for st in generator_states.values() for m in RDB.layout_misses(st)})
    if bad:
        raise SystemExit(f"a generator state is not in the pinned layout: {bad[0]}")
    entries = sorted({w for i in changed for w in rows[i]["words7"] if w.startswith("dm:")})
    return RDB.conform_exemplars(bank_states(store, index, entries))


# ---- text level: the plan ----------------------------------------------------------------------------------------------------

def coverage(text: str, rows6, rows7, lex) -> dict:
    import evaluator_diagnostics as ED
    from signtranslator.eval import content_words as CW
    u6 = [u for u in ED.sentence_units(text, rows6, lex) if u["cls"] in CW.CONTENT_CLASSES]
    u7 = [u for u in ED.sentence_units(text, rows7, lex) if u["cls"] in CW.CONTENT_CLASSES]
    return dict(content=len(u6), signed6=sum(u["signed"] for u in u6), signed7=sum(u["signed"] for u in u7),
                unsigned=sum(a["signed"] and not b["signed"] for a, b in zip(u6, u7)))


def meaning_regressed(text: str, rows6, rows7) -> bool:
    import meaning_pack_read as MPR
    m6, m7 = MPR.meaning_record(text, rows6), MPR.meaning_record(text, rows7)
    if m6 is None or m7 is None:
        return (m6 is None) != (m7 is None)
    return (m7["missing"] > m6["missing"] or bool(set(m7["missing_items"]) - set(m6["missing_items"])) or m7["conflicts"] > m6["conflicts"])


def form_timing(text: str, words, b: dict, res: dict, official: dict) -> dict:
    """T*'s frames of a form's words (``meaning_pack_read.form_frames``) with its weights and cores; ``floor`` whether every core meets
    T*'s floor."""
    import meaning_pack_read as MPR
    import round15_stage2 as r2
    from signtranslator.generation import compositional_grammar as cg
    gr = float(cg.gap_ratio(b["model"]["timing"]))
    groups = [None] * len(words)
    weights = [float(x) for x in r2.plan_words(list(words), b["plan_model"], res["vocab"])["weights"]] if words else []
    cores = MPR.sign_cores(words, b, res) if words else []
    fr = MPR.form_frames(official, words, groups, weights, gr, cores, timing="tstar")
    x = dict(words=list(words), groups=groups, weights=weights, cores=cores, **fr)
    x["floor"] = (not words) or MPR.floor_holds(x, gr)
    return x


def sentence_plan(text: str, res: dict, b: dict, index: dict, lex, stored: dict) -> dict:
    """One sentence, text only: v6's rows (R+P+L), v7's (the bank fill), whether v7 changes it; v6's words and frames equal to the stored
    base's; v7's T* frames under the bank's views (the medoid's core), checked by T*'s rule (not shorter than the official form, every
    core at its floor) with its added frames; coverage and the meaning guard."""
    import lexical_miss_read as X
    import meaning_pack_read as MPR
    from signtranslator.generation import dm_bank as B
    rows6, words6, groups6 = X.selection(text, res, V5)
    if list(words6) != list(stored["words"]) or any(g is not None for g in groups6):
        raise SystemExit("v6's words are not the stored base's")
    rows7 = B.bank_fill(rows6, text, index["table"])
    old, new = [r.get("entry") for r in rows6], [r.get("entry") for r in rows7]
    if len(old) != len(new) or any(o is not None and o != n for o, n in zip(old, new)):
        raise SystemExit("the bank fill changed a planned sign")
    from signtranslator.generation import vocabulary_expansion as VE
    words7 = list(VE.words_and_groups(rows7)[0])
    changed = words7 != list(words6)
    out = dict(changed=changed, words6=list(words6), words7=words7, frames6=int(stored["frames"]), coverage=coverage(text, rows6, rows7, lex),
               meaning_regressed=meaning_regressed(text, rows6, rows7) if changed else False,
               filled=sorted({w[len(B.PREFIX):] for w in words7 if w.startswith(B.PREFIX)}))
    if not changed:
        return out
    official = MPR.timing_record(text, res, b, "tstar")["official"]
    v6 = form_timing(text, words6, b, res, official)
    if v6["frames"] != out["frames6"]:
        raise SystemExit("T*'s rule does not give v6's stored frames")
    b7, r7 = bank_views(b, res, index)
    if form_timing(text, words6, b7, r7, official)["frames"] != out["frames6"]:
        raise SystemExit("under the bank's views T* does not give v6's frames on v6's words")
    x = form_timing(text, words7, b7, r7, official)
    out["v7"] = dict(frames=int(x["frames"]), vt_frames=int(x["vt_frames"]), added=int(x["frames"] - out["frames6"]),
                     shorter_than_official=bool(x["frames"] < official["frames"]), floor=bool(x["floor"]))
    return out


def repro_sample(ids: list[str], episodes: list[str], changed: list[int], draw: int, n: int = REPRO_PER_DRAW) -> list[int]:
    """``n`` changed sentences for draw ``draw``'s reproduction check: by keyed hash, one episode at a time (round robin over the
    episodes in hash order), so the sample spreads across episodes."""
    key = lambda i: hashlib.sha256(f"{REPRO_SALT}{draw}|{ids[i]}".encode()).hexdigest()   # noqa: E731
    by_ep = collections.defaultdict(list)
    for i in sorted(changed, key=key):
        by_ep[episodes[i]].append(i)
    order = sorted(by_ep, key=lambda e: key(by_ep[e][0]))
    out = []
    while len(out) < min(n, len(changed)):
        for e in order:
            if by_ep[e] and len(out) < n:
                out.append(by_ep[e].pop(0))
    return sorted(out)


def load_records(store) -> list[dict]:
    """The stage's sentences in the stored base's order: stage A the dev set; stage B the test set then FLEURS (the baseline's)."""
    import dm70_fresh_set as F
    import fresh_baseline_read as FB
    import vocab_gate as G
    if STAGE == "B":
        return FB.load_records(store)
    key, sha = F.FINAL_SETS["dm70-fresh-v1-dev"][0], F.FINAL_SETS["dm70-fresh-v1-dev"][1]
    recs = json.loads(G.pinned(store, (key, sha)))["records"]
    import wrist_freeze_read as WFR
    if len(recs) != WFR.N_DEV:
        raise SystemExit(f"the dev set holds {len(recs)} records, not {WFR.N_DEV}")
    return [dict(r, stratum="natural", id="dm70-" + r["clip"].rsplit(".mp4", 1)[0]) for r in recs]


def check_base_verdict(v: dict, stage: str) -> None:
    """The base's stored verdict: the declared left-margin freeze read's, not void; stage A's said go, stage B's adopted FL0.1."""
    if v.get("declared_rule_sha256") != WF_RULE_SHA256 or v.get("void") is not False:
        raise SystemExit("the base's stored verdict is not the declared left-margin freeze read's")
    if stage == "A" and v.get("go") is not True:
        raise SystemExit("the base's stage A did not say go")
    if stage == "B" and v.get("adopted") is not True:
        raise SystemExit("the base's stage B did not adopt FL0.1: candidate v6 is not on")


def code_pin_misses() -> list[str]:
    """RC0's pins: candidate v4's, v5's and v6's code pins (``rc_translate``) and the avatar's code digest."""
    import rc_translate as rc
    out = [f"v4 pin: {m}" for m in rc.mpack_code_misses()] + [f"v5 pin: {m}" for m in rc.lmiss_code_misses()]
    out += [f"v6 pin: {m}" for m in rc.wfreeze_code_misses()]
    if rc.avatar_code_digest() != AVATAR_CODE_DIGEST:
        out.append("the avatar's code digest is not RC0's")
    return out


def stored_base(store) -> dict:
    """The left-margin freeze read's stored entries (v6's words and frames per sentence) and its verdict, both checked."""
    import vocab_gate as G
    v = json.loads(G.pinned(store, WF_VERDICTS[STAGE]))
    check_base_verdict(v, STAGE)
    entries = json.loads(store.get(f"{WF_PREFIXES[STAGE]}/inputs/entries.json"))
    return dict(verdict=v, entries=entries)


def preconditions(rows: list[dict], natural: list[int], changed: list[int], stage: str) -> list[str]:
    """The plan's text-level preconditions (rule section 5) on the natural sentences: coverage up and nothing unsigned, the meaning guard,
    T*'s rule on every changed sentence, and (stage B) at least ``MIN_CHANGED_B`` changed sentences."""
    fails = []
    cov = {k: sum(rows[i]["coverage"][k] for i in natural) for k in ("signed6", "signed7", "unsigned")}
    if not cov["signed7"] > cov["signed6"] or cov["unsigned"]:
        fails.append("coverage: v7 does not sign more content words, or unsigns one v6 signs")
    if any(rows[i]["meaning_regressed"] for i in natural):
        fails.append("meaning guard v2: a sentence loses a critical item or gains a conflict")
    bad_t = [i for i in changed if rows[i]["v7"]["shorter_than_official"] or not rows[i]["v7"]["floor"]]
    if bad_t:
        fails.append(f"T* timing: {len(bad_t)} changed sentences break T*'s rule")
    if stage == "B" and len(changed) < MIN_CHANGED_B:
        fails.append(f"changed subset: {len(changed)} sentences, under the minimum {MIN_CHANGED_B}")
    return fails


def make_plan(store) -> dict:
    """The stage's plan (text only; rule sections 3-5): refused when a pin or a precondition fails."""
    import meaning_pack_read as MPR
    import stacked_read as S
    import timing_floor_cap_read as TFC
    from signtranslator.eval import content_words as CW
    pins = code_pin_misses()
    if pins:
        raise SystemExit(f"RC0's pins do not hold: {pins[0]}")
    res = MPR.resources(store)
    b = S.bundle(store, res)
    TFC.check_bundle(b)
    index = load_audited_index(store)
    base = stored_base(store)
    records = load_records(store)
    sents = base["entries"]["sentences"]
    ids = [r["id"] for r in records]
    if [s["id"] for s in sents] != ids:
        raise SystemExit("the stored base's sentences are not this set's, in this order")
    lex = CW.load_lexicon()
    draws = DRAWS[STAGE]
    natural = [i for i, r in enumerate(records) if r["stratum"] == "natural"]
    nat = set(natural)
    rows = [sentence_plan(r["text"], res, b, index, lex, s["forms"][BASE]) if i in nat else dict(changed=False, fleurs=True)
            for i, (r, s) in enumerate(zip(records, sents))]                   # FLEURS: not read for v7 (v6's rows, copied)
    changed = [i for i in natural if rows[i]["changed"]]
    fails = preconditions(rows, natural, changed, STAGE)
    if fails:
        raise SystemExit("precondition refused: " + "; ".join(fails))
    cov = {k: sum(rows[i]["coverage"][k] for i in natural) for k in ("content", "signed6", "signed7", "unsigned")}
    eps = [r["video"] for r in records]
    added = [rows[i]["v7"]["added"] for i in changed]
    return dict(kind=f"{PROBE}-plan", stage=STAGE, draws=list(draws), base=BASE, arm=ARM, decision=list(DECISION),
                base_verdict=dict(key=WF_VERDICTS[STAGE][0], sha256=WF_VERDICTS[STAGE][1]), base_rule_sha256=WF_RULE_SHA256,
                audited_index=dict(key=AUDITED_INDEX_KEY, sha256=AUDITED_INDEX_SHA256), bank_index_sha256=BANK_INDEX_SHA256,
                fill_sha256=FILL_SHA256, sentences=len(records), natural=len(natural), changed=changed,
                changed_count=len(changed), coverage=cov, added_frames=dict(mean=round(float(np.mean(added)), 3) if added else 0.,
                                                                             max=int(max(added)) if added else 0),
                medoid=MEDOID, repro={str(k): repro_sample(ids, eps, changed, k) for k in draws}, rows=rows, rule_sha256=rule_sha256(),
                code_digest=code_digest())


# ---- a draw ---------------------------------------------------------------------------------------------------------------------

def compose(b, res, states, words, frames, *, sid, hz, order, margin, template):
    """(pre-filter digest, filtered state) of one form, exactly as the left-margin freeze read composed and stored it
    (``wrist_freeze_read.compose_forms``): with words, ``engine.compose_variant`` with FL0.1, then the finger filter; with **no word**,
    the blank at the form's frames (``stacked_read.blank_of``), its digest that blank's, and no filter. v7 composes the same way."""
    import engine as ENG
    import stacked_read as S
    from signtranslator.generation import wrist_composition as WC
    from signtranslator.generation.composition_v2 import finger_filter_state
    if not words:
        st = S.blank_of(template, int(frames))
        return WC.state_digest(st), st
    st, _ = ENG.compose_variant(b, res, states, list(words), [None] * len(words), int(frames), VARIANT, margin=margin, sample_id=sid)
    return WC.state_digest(st), finger_filter_state(st, hz, order=order)


def stored_draw(store, draw: int) -> tuple[dict, dict]:
    """(the base's stored run, its control) for ``draw``."""
    folder = f"{WF_PREFIXES[STAGE]}/draws/draw{draw}/"
    return json.loads(store.get(f"{folder}run-draw{draw}.json")), json.loads(store.get(folder + "control.json"))


def same_reading(new: dict, old: dict) -> list[str]:
    """The reproduction check on one sentence's v6 reading, its hypothesis aside (``beam_check``): likelihoods within 1e-3 nats, recogniser
    v2's recalls, the tokens, frames and wrist readings identical."""
    out = []
    for f in ("own", "deranged", "blank_own"):
        if new.get(f) is None or old.get(f) is None or abs(float(new[f]) - float(old[f])) > LIKELIHOOD_TOLERANCE:
            out.append(f"{f} {new.get(f)} against the stored {old.get(f)}")
    for f in ("recall", "recall_mismatched", "tokens", "frames", "wrist"):
        if new.get(f) != old.get(f):
            out.append(f"{f} differs")
    return out


def beam_check(new_hyps: list[str], old_hyps: list[str], refs: list[str]) -> dict:
    """The sample's beam-4 hypotheses against the stored ones: flips (any difference), their share, the corpus-BLEU difference, and each
    sentence's BLEU change; ``misses`` against ``REPRO_MAX_FLIP_SHARE`` and ``REPRO_BLEU_TOLERANCE``."""
    from sentence_exposure_diagnostic import bleu_from_stats, bleu_stats
    a, b = bleu_stats(list(new_hyps), list(refs)), bleu_stats(list(old_hyps), list(refs))
    flips = sum(x != y for x, y in zip(new_hyps, old_hyps))
    share = flips / max(1, len(new_hyps))
    corpus = float(bleu_from_stats(a.sum(0)) - bleu_from_stats(b.sum(0)))
    per = [float(bleu_from_stats(a[i]) - bleu_from_stats(b[i])) for i in range(len(new_hyps))]
    misses = []
    if share > REPRO_MAX_FLIP_SHARE:
        misses.append(f"beam: {flips} of {len(new_hyps)} hypotheses differ (share {share:.3f} > {REPRO_MAX_FLIP_SHARE})")
    if REPRO_BLEU_TOLERANCE is not None and abs(corpus) > REPRO_BLEU_TOLERANCE:
        misses.append(f"beam: the sample's corpus BLEU moves {corpus:+.3f} (> {REPRO_BLEU_TOLERANCE})")
    return dict(flips=flips, share=round(share, 4), corpus_bleu_difference=round(corpus, 4),
                sentence_bleu_change=dict(max_abs=round(max(map(abs, per)) if per else 0., 4), nonzero=sum(x != 0 for x in per)), misses=misses)


def read_forms(store, forms: dict, todo: dict, texts, device, template, kinds, *, arm_allowed: bool) -> dict:
    """``timed_vocab_read.read_subsets`` (v1's hypothesis and likelihoods, the blank at the form's length, recogniser v2, the wrist
    readings; blocks of 32 of the listed sentences). v7 (``ARM``) is read only where ``arm_allowed``: never by the measurement."""
    import timed_vocab_read as TV
    if set(forms) - {BASE, ARM} or (ARM in forms and not arm_allowed):
        raise SystemExit("this step reads v6 only: v7 is not read before the declared draws")
    return TV.read_subsets(store, forms, todo, texts, device, template, kinds)


def engine_inputs(store) -> tuple[dict, dict, object]:
    """(res, b, blank template): the engine's text resources, the bundle (T*'s check) and the blank's layout."""
    import meaning_pack_read as MPR
    import stacked_read as S
    import timing_floor_cap_read as TFC
    res = MPR.resources(store)
    b = S.bundle(store, res)
    TFC.check_bundle(b)
    return res, b, S.blank_template(store, res["manifest"])


def base_states(store, stored: dict) -> dict:
    """The generator's word states the base's draw used: its stacked, timed and extra caches, each at its stored SHA-256."""
    import stacked_read as S
    states = {}
    for part in ("stacked", "timed", "extra"):
        st, _ = S.load_cache_states(store, stored["caches"][part]["key"], stored["caches"][part]["sha256"])
        states.update(st)
    return states


def composition(store) -> tuple[float, int, int]:
    """(core margin, finger-filter Hz, order) of the base's stored plan."""
    wf_plan = json.loads(store.get(f"{WF_PREFIXES[STAGE]}/inputs/plan.json"))
    hz, order = wf_plan["finger"]
    return float(wf_plan["base_options"][wf_plan["base_options"].index("--core-margin") + 1]), hz, order


def sample_id(i: int) -> str:
    import stacked_read as S
    return f"round15-eval-{S.VARIANT}@predicted:{i}"


def reproduction(env: dict, stored: dict, control: dict, changed: list[int], sample: list[int], compose_v6, read_v6, texts) -> dict:
    """The reproduction check of one draw (rule section 6), before any v7 reading: the environment against the stored run's; the stored
    draw a reproduced declared one; v6 re-composed on every changed sentence at its stored pre-filter digest; v6 re-read on the sample
    (``read_v6``: {i: state} -> {i: reading}) within the tolerances and beam criteria. Returns the misses, the counts and v6's states."""
    misses = environment_misses(env, stored["environment"])
    if control.get("reproduced") is not True or stored.get("smoke") or stored.get("rule_sha256") != WF_RULE_SHA256:
        misses.append("the base's stored draw is not a reproduced declared draw")
    v6, digest_misses = {}, []
    for i in changed:
        d6, v6[i] = compose_v6(i)
        if d6 != stored["rows"][i]["forms"][BASE].get("state_sha256"):
            digest_misses.append(stored["rows"][i]["id"])
    if digest_misses:
        misses.append(f"v6 re-composed: {len(digest_misses)} changed sentences off their stored state digest")
    new = read_v6({i: v6[i] for i in sample})
    read_misses = {stored["rows"][i]["id"]: m for i in sample if (m := same_reading(new[i], stored["rows"][i]["forms"][BASE]))}
    if read_misses:
        misses.append(f"reproduction: {len(read_misses)} of {len(sample)} sampled sentences differ from the stored base")
    beams = beam_check([new[i]["hypothesis"] for i in sample], [stored["rows"][i]["forms"][BASE]["hypothesis"] for i in sample],
                       [texts[i] for i in sample])
    misses += beams["misses"]
    return dict(misses=misses, digest_misses=len(digest_misses), read_misses=len(read_misses), sample=len(sample), changed=len(changed),
                beams={k: v for k, v in beams.items() if k != "misses"}, stored_environment=stored["environment"])


def declared_gate(sha: str | None) -> str:
    """No v7 reading and no plan before declaration: the rule file is the declared one and carries its declaration line."""
    declared = check_declared(sha)
    if declared_time() is None:
        raise SystemExit("the rule carries no 'Declared YYYY-MM-DD HH:MM UTC' line: nothing is read")
    return declared


def run_draw(args) -> int:
    """One draw (GPU), after declaration: the reproduction check (a miss refuses this pod: status 5, recorded, no v7 reading), then v7
    on the changed natural sentences, composed with the audited medoid; the shard holds every sentence: v6 as stored, v7 read (changed)
    or copied from v6 (unchanged; FLEURS)."""
    from tok_probes import write_report_once
    declared = declared_gate(args.declared_sha)
    pins = code_pin_misses()
    if pins:
        raise SystemExit(f"RC0's pins do not hold: {pins[0]}")
    store = open_store(args.store, args.stage)
    plan_raw = Path(args.plan).read_bytes()
    plan = json.loads(plan_raw)
    k = int(args.draw)
    if k not in plan["draws"] or plan["stage"] != STAGE or plan.get("rule_sha256") != declared:
        raise SystemExit(f"draw {k} is not this stage's declared plan's")
    stored, control = stored_draw(store, k)
    res, b, template = engine_inputs(store)
    index = load_audited_index(store)
    records = load_records(store)
    if [r["id"] for r in stored["rows"]] != [r["id"] for r in records]:
        raise SystemExit("the stored rows are not this set's, in this order")
    states = base_states(store, stored)
    changed = plan["changed"]
    states.update(bank_exemplars(store, index, plan["rows"], changed, states))
    b7, r7 = bank_views(b, res, index)
    margin, hz, order = composition(store)
    texts, kinds = [r["text"] for r in records], [r["stratum"] for r in records]
    sample = plan["repro"][str(k)]
    env = environment()

    def compose_v6(i):
        return compose(b, res, states, plan["rows"][i]["words6"], plan["rows"][i]["frames6"], sid=sample_id(i), hz=hz, order=order, margin=margin,
                       template=template)

    def read_v6(sts):
        return read_forms(store, {BASE: sts}, {BASE: list(sts)}, texts, args.device, template, kinds, arm_allowed=False)[BASE]
    rep = reproduction(env, stored, control, changed, sample, compose_v6, read_v6, texts)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    common = dict(stage=STAGE, draw=k, plan_sha256=hashlib.sha256(plan_raw).hexdigest(), code_digest=code_digest(), rule_sha256=declared,
                  environment=env, base_run=dict(code_digest=stored["code_digest"], rule_sha256=stored["rule_sha256"]))
    if rep["misses"]:
        write_report_once(out / f"refused-draw{k}.json", dict(common, kind=f"{PROBE}-refused", reproduction=rep, v7_read=False,
                                                              note="refused on this pod: no v7 reading taken; re-run the draw on another pod"))
        print(json.dumps(dict(draw=k, refused=True, misses=len(rep["misses"]))), flush=True)
        return REFUSED
    v7, d7 = {}, {}
    for i in changed:
        d7[i], v7[i] = compose(b7, r7, states, plan["rows"][i]["words7"], plan["rows"][i]["v7"]["frames"], sid=sample_id(i), hz=hz,
                               order=order, margin=margin, template=template)
    reads = read_forms(store, {ARM: v7}, {ARM: list(changed)}, texts, args.device, template, kinds, arm_allowed=True)[ARM]
    rows = []
    for i, srow in enumerate(stored["rows"]):
        base = dict(srow["forms"][BASE])
        arm = (dict({f: reads[i][f] for f in READ_FIELDS}, state_sha256=d7[i], words=plan["rows"][i]["words7"], copied_from=None)
               if i in v7 else dict(base, copied_from=BASE))
        rows.append(dict(id=srow["id"], stratum=srow["stratum"], forms={BASE: base, ARM: arm}))
    write_report_once(out / f"run-draw{k}.json", dict(common, kind=f"{PROBE}-draw", rows=rows, reproduction=rep, reproduced=True,
                                                      medoid=MEDOID))
    print(json.dumps(dict(draw=k, changed=len(changed), reproduced=True)), flush=True)      # counts only
    return 0


def run_preflight(args) -> int:
    """The pod's preflight (after declaration, before any draw): the declared rule, RC0's pins and the avatar digest, the stored plan
    made by this code under this rule, and this pod's environment equal to the stored base run's for each of its draws. A miss refuses
    the pod (status 5): another pod runs its draws."""
    declared = declared_gate(args.declared_sha)
    misses = code_pin_misses()
    store = open_store(args.store, args.stage)
    plan = json.loads(Path(args.plan).read_bytes())
    if plan.get("rule_sha256") != declared or plan.get("code_digest") != code_digest() or plan.get("stage") != STAGE:
        misses.append("the plan was not made by this code under the declared rule for this stage")
    env = environment()
    for k in args.draws:
        stored, _ = stored_draw(store, int(k))
        misses += [f"draw {k}: {m}" for m in environment_misses(env, stored["environment"])]
    print(json.dumps(dict(preflight="clear" if not misses else "refused", misses=len(misses))), flush=True)
    for m in misses:
        print(f"PREFLIGHT {m}", flush=True)
    return 0 if not misses else REFUSED


def control_rows(shard: dict, plan: dict, *, draw: int, plan_sha256: str | None = None) -> list[str]:
    """What must hold of one draw's shard: its plan (by SHA-256) and draw; reproduced; every changed sentence's v7 read (never copied)
    on the plan's words and frames, its state not v6's; every unchanged sentence's v7 a copy of v6."""
    out = []
    if shard.get("draw") != draw or shard.get("stage") != plan.get("stage"):
        out.append("another draw or stage")
    if plan_sha256 is not None and shard.get("plan_sha256") != plan_sha256:
        out.append("the shard was read under another plan")
    if shard.get("reproduced") is not True:
        out.append("the reproduction check did not hold")
    changed = set(plan["changed"])
    rows = shard.get("rows") or []
    if len(rows) != plan["sentences"]:
        out.append(f"{len(rows)} rows, not {plan['sentences']}")
    for i, row in enumerate(rows):
        a, v = row["forms"].get(ARM) or {}, row["forms"].get(BASE) or {}
        if i in changed:
            if a.get("copied_from") is not None:
                out.append(f"{row['id']}: v7 is a copy on a changed sentence")
            if a.get("words") != plan["rows"][i]["words7"]:
                out.append(f"{row['id']}: v7's words are not the plan's")
            if a.get("state_sha256") == v.get("state_sha256"):
                out.append(f"{row['id']}: v7's state is v6's on a changed sentence")
            if a.get("frames") != plan["rows"][i]["v7"]["frames"]:
                out.append(f"{row['id']}: v7's frames are not the plan's")
        elif a.get("copied_from") != BASE:
            out.append(f"{row['id']}: v7 read on an unchanged sentence")
    return out


# ---- the verdict ---------------------------------------------------------------------------------------------------------------

def figures(shards: dict, records: list[dict], idx, rs) -> dict:
    """v7 − v6 on ``idx``: margin, sentence-specific margin, spotting, BLEU, own and blank, each wrist reading, the wrist guard."""
    import fresh_baseline_read as FB
    import lexical_miss_confirm_read as LC
    import modality_read as M

    def diff(field):
        return M.twoway(FB.matrix(shards, None, ARM, field, idx) - FB.matrix(shards, None, BASE, field, idx), rs, level=ALPHA)
    refs = [records[i]["text"] for i in idx]
    out = {f: diff(f) for f in ("margin", "specific", "spotting", "own", "blank_own")}
    out["bleu"] = M.twoway_bleu(FB.hypotheses(shards, None, ARM, idx), FB.hypotheses(shards, None, BASE, idx), refs, rs, level=ALPHA)
    wrist = {}
    for rate in ("raw", "3hz"):
        wrist[rate] = {}
        for side in LC.WRIST_SIDES:
            A_ = FB.wrist_matrix(shards, None, ARM, rate, side, idx)
            B_ = FB.wrist_matrix(shards, None, BASE, rate, side, idx)
            d = M.twoway(A_ - B_, rs, level=ALPHA)
            wrist[rate][side] = dict(difference=d["difference"], lower=d["lower_adjusted"], se=d["se"], arm_level=round(FB.mean_point(A_), 5),
                                     base_level=round(FB.mean_point(B_), 5), arm_side=FB.span_side(FB.mean_point(A_), rate, side))
    out["wrist"] = wrist
    out["wrist_guard"] = FB.wrist_guard(shards, None, records, ARM, BASE, idx, rs)
    return out


def verdict(plan: dict, shards: dict, controls: dict, records: list[dict], *, declared: str, boot: int = BOOT,
            stage_a_raw: bytes | None = None) -> dict:
    """The stage's verdict (rule sections 7 and 8)."""
    import fresh_baseline_read as FB
    import modality_read as M
    draws = DRAWS[STAGE]
    present = [k for k in draws if k in shards and k in controls]
    if any(controls[k].get("rule_sha256") != declared for k in present):
        raise SystemExit("a draw's control names another rule")
    if present and {controls[k].get("code_digest") for k in present} != {code_digest()}:
        raise SystemExit("the draws were read by other code")
    if declared_time() is None:
        raise SystemExit("the rule carries no declaration line: no verdict")
    out = dict(kind=f"{PROBE}-stage-{STAGE.lower()}-verdict", stage=STAGE, decision=list(DECISION), draws=list(draws), draws_read=present,
               sentences=len(records), code_digest=code_digest(), declared_rule_sha256=declared, declared_utc=declared_time(),
               plan_sha256=plan.get("_sha256"), base_verdict=plan.get("base_verdict"), audited_index=plan.get("audited_index"),
               estimand="seen host, single signer, the host's own exemplars; no DailyMoth-trained reader decides")
    if STAGE == "B":
        ok, why = stage_a_verdict_go(stage_a_raw, declared=declared, digest=code_digest())
        if not ok:
            raise SystemExit(f"stage B has no verdict: {why}")
        out["stage_a"] = dict(key=STAGE_A_VERDICT_KEY, sha256=hashlib.sha256(stage_a_raw).hexdigest())
    void = [f"draw {k}: {m}" for k in present for m in (controls[k].get("misses") or [])]
    missing = [k for k in draws if k not in present]
    if void:
        return dict(out, void=True, void_reasons=void, adopted=False if STAGE == "B" else None, go=False if STAGE == "A" else None,
                    choice="no-go" if STAGE == "A" else None, outcome="void: no figure is reported; not retried")
    if missing:
        raise SystemExit(f"draws {missing[:5]} are not final: no verdict")
    idx = [i for i, r in enumerate(records) if r["stratum"] == "natural"]
    changed = [i for i in plan["changed"] if records[i]["stratum"] == "natural"]
    with FB.swapped(FB, DRAWS=draws):
        rs = M.resamples(len(draws), [records[i]["video"] for i in idx], boot)
        rs_c = M.resamples(len(draws), [records[i]["video"] for i in changed], boot)
        whole = figures(shards, records, idx, rs)
        sub = figures(shards, records, changed, rs_c)
    out.update(void=False, figures=dict(whole=whole, changed=sub), changed_count=len(changed), clusters=len({records[i]["video"] for i in idx}))
    if STAGE == "A":
        checks = stage_a_checks(whole, sub)
        go = all(checks.values())
        return dict(out, checks=checks, go=go, choice="go" if go else "no-go", note="point estimates (rule section 7); nothing adopted",
                    outcome="go: stage B may run" if go else f"no-go: {[k for k, v in checks.items() if not v]}; stage B does not run")
    checks = stage_b_checks(whole, sub)
    adopted = all(checks.values())
    superior = adopted and whole["margin"]["lower_adjusted"] > 0
    return dict(out, checks=checks, adopted=adopted, superior=superior,
                outcome=("v7 passes: adopted" + (" and superior" if superior else " (non-inferior)")) if adopted
                else f"not adopted: {[k for k, v in checks.items() if not v]}",
                note="no harm plus the coverage gain (the plan's precondition); a news-capable reader would be needed to show the benefit")


def stage_a_checks(whole: dict, sub: dict) -> dict:
    """Stage A's go (rule section 7): point estimates of v7 - v6, whole set and changed subset."""
    import lexical_miss_confirm_read as LC
    return dict(margin=whole["margin"]["difference"] >= -NI_MARGIN, specific=whole["specific"]["difference"] >= -SPECIFIC_MARGIN,
                changed_margin=sub["margin"]["difference"] >= -CHANGED_MARGIN,
                changed_specific=sub["specific"]["difference"] >= -CHANGED_MARGIN,
                spotting=whole["spotting"]["difference"] >= SPOT_FLOOR, bleu=whole["bleu"]["difference"] >= -BLEU_MARGIN,
                **{f"wrist_{s_}": whole["wrist"]["raw"][s_]["difference"] <= LC.WRIST_MARGIN[s_] for s_ in ("pooled", "left", "right")})


def stage_b_checks(whole: dict, sub: dict) -> dict:
    """Stage B's decision (rule section 8): one-sided 97.5% lower bounds (spotting: the bootstrap's 2.5th percentile), the wrist guard."""
    return dict(primary_non_inferior=whole["margin"]["lower_adjusted"] > -NI_MARGIN,
                specific=whole["specific"]["lower_adjusted"] > -SPECIFIC_MARGIN,
                changed_margin=sub["margin"]["lower_adjusted"] > -CHANGED_MARGIN,
                changed_specific=sub["specific"]["lower_adjusted"] > -CHANGED_MARGIN,
                bleu=whole["bleu"]["lower_adjusted"] > -BLEU_MARGIN, spotting=whole["spotting"]["ci95"][0] > SPOT_FLOOR,
                wrist_guard=bool(whole["wrist_guard"]["holds"]))


def check_bootstrap(n: int) -> None:
    if n != BOOT:
        raise SystemExit(f"--bootstrap {n}: a declared verdict reads the rule's {BOOT} resamples")


# ---- commands --------------------------------------------------------------------------------------------------------------------

def run_plan(args) -> int:
    from tok_probes import write_report_once
    declared_gate(args.declared_sha)
    store = open_store(args.store, args.stage)
    plan = make_plan(store)
    write_report_once(Path(args.output_file), plan)
    if args.store_key:
        store.put(args.store_key, Path(args.output_file).read_bytes())
    print(json.dumps(dict(stage=STAGE, changed=plan["changed_count"], coverage=plan["coverage"])), flush=True)
    return 0


def run_control(args) -> int:
    from tok_probes import write_report_once
    configure(args.stage)
    plan = json.loads(Path(args.plan).read_bytes())
    shard = json.loads((Path(args.dir) / f"run-draw{args.draw}.json").read_text())
    misses = control_rows(shard, plan, draw=int(args.draw), plan_sha256=hashlib.sha256(Path(args.plan).read_bytes()).hexdigest())
    out = dict(kind=f"{PROBE}-control", draw=int(args.draw), misses=misses, reproduced=not misses, code_digest=code_digest(),
               rule_sha256=rule_sha256(), plan_sha256=hashlib.sha256(Path(args.plan).read_bytes()).hexdigest())
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(draw=int(args.draw), misses=len(misses))), flush=True)
    return 0 if not misses else 3


def run_stage_a_go(args) -> int:
    store = open_store(args.store, "B")
    raw = store.get(STAGE_A_VERDICT_KEY) if store.exists(STAGE_A_VERDICT_KEY) else None
    ok, why = stage_a_verdict_go(raw, declared=args.declared_sha, digest=code_digest() if args.declared_sha else None)
    print(json.dumps(dict(stage_a_go=ok, reason=why)), flush=True)
    return 0 if ok else 4


def run_verdict(args) -> int:
    from tok_probes import write_report_once
    declared = check_declared(args.declared_sha)
    check_bootstrap(args.bootstrap)
    store = open_store(args.store, args.stage)
    base = PREFIXES[STAGE] + "/"
    if store.exists(f"{base}verdict.json"):
        raise SystemExit("the verdict stands (write-once)")
    plan_raw = store.get(f"{base}inputs/plan.json")
    plan = dict(json.loads(plan_raw), _sha256=hashlib.sha256(plan_raw).hexdigest())
    records = load_records(store)
    shards, controls = {}, {}
    for k in DRAWS[STAGE]:
        folder = f"{base}draws/draw{k}/"
        if store.exists(folder + "control.json"):
            shards[k] = json.loads(store.get(f"{folder}run-draw{k}.json"))
            controls[k] = json.loads(store.get(folder + "control.json"))
    kw = {}
    if STAGE == "B":
        kw["stage_a_raw"] = store.get(STAGE_A_VERDICT_KEY) if store.exists(STAGE_A_VERDICT_KEY) else None
    out = verdict(plan, shards, controls, records, declared=declared, boot=args.bootstrap, **kw)
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(verdict="written", stage=STAGE, void=out["void"])), flush=True)          # no figure
    return 2 if out["void"] else 0


def run_repro_measure(args) -> int:
    """The GPU dry run before declaration (rule section 10; stage A, dev draw 221 only, never the test set): v6 re-composed on every changed
    dev sentence (digests) and re-read on the draw's sample by v7's code path and batch size, set against the stored whole-set reads:
    likelihood differences, beam flips, sentence and corpus BLEU change, recogniser v2 and wrist identity. MEASURES only: it sets nothing
    and decides nothing; the rule's reproduction criteria are written from it before declaration. Uses the built index (the audit's
    removals cannot add a changed sentence, so its changed set holds the audited one's)."""
    import meaning_pack_read as MPR
    import rc_dm_bank as RDB
    import stacked_read as S
    import timing_floor_cap_read as TFC
    from signtranslator.eval import content_words as CW
    if args.stage != "A" or int(args.draw) != DRAWS["A"][0]:
        raise SystemExit("the dry run reads dev draw 221 only")
    store = open_store(args.store, "A")
    k = int(args.draw)
    index = RDB.load_index(store.get(BANK_INDEX_KEY), BANK_INDEX_SHA256)
    res = MPR.resources(store)
    b = S.bundle(store, res)
    TFC.check_bundle(b)
    base = stored_base(store)
    records = load_records(store)
    stored, control = stored_draw(store, k)
    ids = [r["id"] for r in records]
    if [r["id"] for r in stored["rows"]] != ids or [s_["id"] for s_ in base["entries"]["sentences"]] != ids:
        raise SystemExit("the stored rows are not this set's, in this order")
    lex = CW.load_lexicon()
    rows = [sentence_plan(r["text"], res, b, index, lex, s_["forms"][BASE]) for r, s_ in zip(records, base["entries"]["sentences"])]
    changed = [i for i, x in enumerate(rows) if x["changed"]]
    sample = repro_sample([r["id"] for r in records], [r["video"] for r in records], changed, k)
    wf_plan = json.loads(store.get(f"{WF_PREFIXES['A']}/inputs/plan.json"))
    states = {}
    for part in ("stacked", "timed", "extra"):
        st, _ = S.load_cache_states(store, stored["caches"][part]["key"], stored["caches"][part]["sha256"])
        states.update(st)
    margin = float(wf_plan["base_options"][wf_plan["base_options"].index("--core-margin") + 1])
    hz, order = wf_plan["finger"]
    template = S.blank_template(store, res["manifest"])
    v6, off = {}, 0
    for i in changed:
        d6, st6 = compose(b, res, states, rows[i]["words6"], rows[i]["frames6"], sid=sample_id(i), hz=hz, order=order, margin=margin,
                          template=template)
        off += d6 != stored["rows"][i]["forms"][BASE]["state_sha256"]
        v6[i] = st6
    texts = [r["text"] for r in records]
    new = read_forms(store, {BASE: {i: v6[i] for i in sample}}, {BASE: list(sample)}, texts, args.device, template,
                     [r["stratum"] for r in records], arm_allowed=False)[BASE]
    old = [stored["rows"][i]["forms"][BASE] for i in sample]
    diffs = {f: [abs(float(new[i][f]) - float(o[f])) for i, o in zip(sample, old)] for f in ("own", "deranged", "blank_own")}
    out = dict(kind=f"{PROBE}-repro-measure", stage="A", draw=k, changed=len(changed), sample=len(sample), digest_misses=int(off),
               likelihood={f: dict(max=round(max(v), 6), mean=round(float(np.mean(v)), 6), over_tolerance=sum(x > LIKELIHOOD_TOLERANCE for x in v))
                           for f, v in diffs.items()},
               beams={k_: v for k_, v in beam_check([new[i]["hypothesis"] for i in sample], [o["hypothesis"] for o in old],
                                                    [texts[i] for i in sample]).items() if k_ != "misses"},
               identical=dict(recall=sum(new[i]["recall"] == o["recall"] for i, o in zip(sample, old)),
                              recall_mismatched=sum(new[i]["recall_mismatched"] == o["recall_mismatched"] for i, o in zip(sample, old)),
                              wrist=sum(new[i]["wrist"] == o["wrist"] for i, o in zip(sample, old)),
                              tokens=sum(new[i]["tokens"] == o["tokens"] for i, o in zip(sample, old))),
               environment=environment(), stored_environment=stored["environment"],
               environment_misses=environment_misses(environment(), stored["environment"]), code_digest=code_digest())
    Path(args.output_file).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(dict(sample=len(sample), digest_misses=int(off), flips=out["beams"]["flips"])), flush=True)   # counts only
    return 0


def run_compose_check(args) -> int:
    """CPU only, stage A, one dev draw, no reader (before the GPU measurement): the sample selection, v6 re-composed on every changed
    sentence against its stored digest (the reproduction check with the stored readings standing in for the reader), and v7 composed
    on every changed sentence with the conformed medoids, each at the plan's frames and not v6's state. Built index (as the
    measurement); counts only."""
    import rc_dm_bank as RDB
    from signtranslator.eval import content_words as CW
    if args.stage != "A":
        raise SystemExit("the compose check is stage A's (dev)")
    store = open_store(args.store, "A")
    k = int(args.draw)
    index = RDB.load_index(store.get(BANK_INDEX_KEY), BANK_INDEX_SHA256)
    res, b, template = engine_inputs(store)
    base = stored_base(store)
    records = load_records(store)
    stored, control = stored_draw(store, k)
    lex = CW.load_lexicon()
    rows = [sentence_plan(r["text"], res, b, index, lex, s_["forms"][BASE]) for r, s_ in zip(records, base["entries"]["sentences"])]
    changed = [i for i, x in enumerate(rows) if x["changed"]]
    sample = repro_sample([r["id"] for r in records], [r["video"] for r in records], changed, k)
    states = base_states(store, stored)
    margin, hz, order = composition(store)

    def compose_v6(i):
        return compose(b, res, states, rows[i]["words6"], rows[i]["frames6"], sid=sample_id(i), hz=hz, order=order, margin=margin,
                       template=template)
    rep = reproduction(dict(stored["environment"]), stored, control, changed, sample, compose_v6,
                       lambda sts: {i: dict(stored["rows"][i]["forms"][BASE]) for i in sts}, [r["text"] for r in records])
    states.update(bank_exemplars(store, index, rows, changed, states))
    b7, r7 = bank_views(b, res, index)
    fails = collections.Counter()
    for i in changed:
        try:
            d7, st = compose(b7, r7, states, rows[i]["words7"], rows[i]["v7"]["frames"], sid=sample_id(i), hz=hz, order=order, margin=margin,
                             template=template)
            if len(st.timestamps) != rows[i]["v7"]["frames"] or d7 == stored["rows"][i]["forms"][BASE]["state_sha256"]:
                fails["frames or digest"] += 1
        except Exception as error:                     # counted by kind: the check reports, it does not stop at the first
            fails[type(error).__name__] += 1
    out = dict(kind=f"{PROBE}-compose-check", stage="A", draw=k, index_sha256=BANK_INDEX_SHA256, changed=len(changed),
               v6_empty_changed=sum(not rows[i]["words6"] for i in changed), sample=len(sample),
               sample_episodes=len({records[i]["video"] for i in sample}), reproduction_misses=rep["misses"],
               v6_digest_misses=rep["digest_misses"], v7_composed=len(changed) - sum(fails.values()), v7_failures=dict(fails),
               code_digest=code_digest())
    Path(args.output_file).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k_: out[k_] for k_ in ("changed", "v6_digest_misses", "v7_composed")}), flush=True)
    return 0 if not rep["misses"] and not fails else 1


def run_dry_run(args) -> int:
    """Stage A only, text only, counts only (no instrument, no draw): the plan's preconditions on the dev set with the audited index."""
    if args.stage != "A":
        raise SystemExit("the dry run is stage A's: the test set's text is not opened before stage A's go")
    store = open_store(args.store, "A")
    plan = make_plan(store)
    out = dict(kind=f"{PROBE}-dry-run", stage="A", sentences=plan["sentences"], changed=plan["changed_count"], coverage=plan["coverage"],
               added_frames=plan["added_frames"], reads_per_draw=plan["changed_count"] + REPRO_PER_DRAW, draws=len(DRAWS["A"]),
               opened=sorted(set(store.opened)))
    Path(args.output_file).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("changed", "reads_per_draw")}), flush=True)
    return 0


def run_fetch(args) -> int:
    store = open_store(args.store, args.stage)
    Path(args.output_file).write_bytes(store.get(args.key))
    return 0


def run_put(args) -> int:
    store = open_store(args.store, args.stage)
    store.put(args.key, Path(args.file).read_bytes())
    return 0


def run_put_dir(args) -> int:
    store = open_store(args.store, args.stage)
    for path in sorted(p for p in Path(args.dir).rglob("*") if p.is_file()):
        store.put(f"{args.prefix}/{path.relative_to(args.dir).as_posix()}", path.read_bytes())
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--stage", required=True, choices=STAGES)
    p.add_argument("--store", default="r2")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("plan")
    q.add_argument("--declared-sha", required=True)
    q.add_argument("--output-file", required=True)
    q.add_argument("--store-key")
    q = sub.add_parser("preflight")
    q.add_argument("--declared-sha", required=True)
    q.add_argument("--plan", required=True)
    q.add_argument("--draws", type=int, nargs="+", required=True)
    q = sub.add_parser("run-draw")
    q.add_argument("--declared-sha", required=True)
    q.add_argument("--draw", type=int, required=True)
    q.add_argument("--plan", required=True)
    q.add_argument("--output-dir", required=True)
    q.add_argument("--device", default="cuda")
    q = sub.add_parser("control")
    q.add_argument("--draw", type=int, required=True)
    q.add_argument("--plan", required=True)
    q.add_argument("--dir", required=True)
    q.add_argument("--output-file", required=True)
    q = sub.add_parser("stage-a-go")
    q.add_argument("--declared-sha")
    q = sub.add_parser("verdict")
    q.add_argument("--declared-sha", required=True)
    q.add_argument("--output-file", required=True)
    q.add_argument("--bootstrap", type=int, default=BOOT)
    q = sub.add_parser("fetch")
    q.add_argument("--key", required=True)
    q.add_argument("--output-file", required=True)
    q = sub.add_parser("put")
    q.add_argument("--file", required=True)
    q.add_argument("--key", required=True)
    q = sub.add_parser("put-dir")
    q.add_argument("--dir", required=True)
    q.add_argument("--prefix", required=True)
    q = sub.add_parser("repro-measure")
    q.add_argument("--draw", type=int, default=221)
    q.add_argument("--output-file", required=True)
    q.add_argument("--device", default="cuda")
    q = sub.add_parser("compose-check")
    q.add_argument("--draw", type=int, default=221)
    q.add_argument("--output-file", required=True)
    q = sub.add_parser("dry-run")
    q.add_argument("--output-file", required=True)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return {"plan": run_plan, "preflight": run_preflight, "run-draw": run_draw, "control": run_control, "stage-a-go": run_stage_a_go, "verdict": run_verdict,
            "dry-run": run_dry_run, "repro-measure": run_repro_measure, "compose-check": run_compose_check,
            "fetch": run_fetch, "put": run_put, "put-dir": run_put_dir}[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
