"""Timing floor and cap read (rule: ``reports/timing_floor_cap_rule.md``): may RC0's timing rule V_t give way to T*, V_t with a sign floor
and an expansion cap (``signtranslator.generation.timing_floor_cap.star_frames``)? RC0 (configs/rc0/candidate_v2.json) is official + finger
filter F + the vocabulary fixes timed by V_t (the timed vocabulary read's verdict 09c0d858). Two timing defects remain: V_t stretches a
sentence whose official plan is one light sign far beyond any real length (I053), and nothing keeps a sign's core from being squeezed by
the text-predicted length (I054). T* caps V_t's lengthening at 1.75 x the official length and then lengthens the sentence until no sign is
squeezed below 0.365 of its own sign-fitted core. Eval only: nothing trains; the only generation is the word cache of the entries the
stacked and timed reads' stored caches lack (the official recipe, the same draws and seeds).

**The rule is ``reports/timing_floor_cap_rule.md``.** A declared read refuses to start unless that file exists, does not read as unfinished
in its first 4,000 bytes (``tok_rt_read.check_declared``), and its SHA-256 is the one the job is given (``TFC_DECLARED``). This code computes
the rule's conditions and changes none.

**Forms** (``FORMS``; every one RC0's words, candidate_v1's vocabulary options, composed by the stacked read's engine at its own frame count,
``timed_vocab_read.compose_at``, finger filter E on every form):
- ``B+F+Vt``: RC0, at V_t's frames (``timed_vocabulary.timed_frames``): the base;
- ``B+F+Vt*``: at T*'s frames: the decision arm;
- ``B+F+Vt+floor``: V_t's frames floored, no cap (report only);
- ``B+F+Vt+cap``: V_t's frames capped, no floor (report only).
The forms differ in frames only. Each form's blank is the blank at that form's own length (duration-matched per form and sentence).

**Sentences** (``sentence-set``): fresh OpenASL v1.0 captions: outside every text and video the timed vocabulary read excluded and outside
both of its sets (790dc77d, 8620e222), 3-40 tokens, one per normalised text. Three pinned strata: the natural set (the pool-wide estimand),
the changed stratum (captions whose T* frames differ from RC0's: power for the changed-subset guard) and the capped stratum (captions where
the cap binds: report only).

**Draws** 201-232 (the stacked read's). Each draw's cache has three pinned parts: the stacked read's stored cache, the timed read's stored
extra cache (both declared reuse: the same sampling code, recipe, seeds) and this read's extra cache of every entry both lack, built here.

**Verdict**: B+F+Vt* against B+F+Vt, paired per draw and sentence; every bound the two-way bootstrap over the 32 draws and the videos.
Primary (natural set): likelihood margin over each form's own blank, non-inferiority at -0.015 nats; guards: the same margin on every
sentence T* changes (natural and changed strata) at -0.03 nats, sentence-specific margin, recogniser v2 spotting (own minus next-sentence
recall), BLEU, the wrist floor, and the length guard (share of natural sentences over twice the official length).

    python scripts/timing_floor_cap_read.py derive --output-file F           How2Sign c02/c04 train text and ASLLRP train timings: the constants and the rule's effect
    python scripts/timing_floor_cap_read.py sentence-set --output-file F
    python scripts/timing_floor_cap_read.py dry-run                          real R2, read-only: counts only
    python scripts/timing_floor_cap_read.py inputs --expect-gpu NVIDIA_L40S --set-file W/set.json [--upload-set]
    python scripts/timing_floor_cap_read.py entries --output-file W/entries.json --extra-file W/extra.json [--smoke] [--store-key K --extra-key K2]
    python scripts/timing_floor_cap_read.py plan --output-file W/plan.json [--smoke] [--store-key K]
    python scripts/timing_floor_cap_read.py preflight --declared-sha SHA --prefix D --pod 0 --out-dir W/out --todo-file W/todo.txt
    python scripts/timing_floor_cap_read.py start --prefix D --run <UTC>p0 --out-dir W/out
    python scripts/timing_floor_cap_read.py run-draw --draw K --plan P --entries E --extra-cache-key K --extra-cache-sha256 S --output-dir W/out/draw<K>
    python scripts/timing_floor_cap_read.py control --draw K --plan P --entries E --dir W/out/draw<K> --output-file W/out/draw<K>/control.json
    python scripts/timing_floor_cap_read.py verdict --declared-sha SHA --prefix D --output-file W/verdict/verdict.json
    python scripts/timing_floor_cap_read.py power --output-file F            the planning model's simulated level and power
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import modality_read as M  # noqa: E402
import stacked_read as S  # noqa: E402
import timed_vocab_read as TV  # noqa: E402
import vocab_gate as G  # noqa: E402
import vocab_gate_v2 as G2  # noqa: E402
from signtranslator.generation import timed_vocabulary as TVL  # noqa: E402
from signtranslator.generation import timing_floor_cap as TFL  # noqa: E402

PROBE = "timing-floor-cap-read"
JOB_FILE = "runpod/fleet/timing_floor_cap_read.sh"
RULE = ROOT / "reports" / "timing_floor_cap_rule.md"
RC0_FILE = "configs/rc0/candidate_v2.json"
EXTRA_FILES = (JOB_FILE, "reports/timing_floor_cap_rule.md", M.CANDIDATE_FILE, RC0_FILE)
O = G.O
R20 = f"{O}/round20"
PREFIX = f"{R20}/timing-floor-cap-read"
# ---- RC0 and the timed read whose sets are excluded and whose extra caches are reused ------------------------------------------
RC0_SHA256 = "b142e5a446517d6e0359f2c2374f421d9546fa55536e18137cfe7c1c3b5d3772"   # canonical SHA-256 of configs/rc0/candidate_v2.json (G.canonical_sha256)
TIMED_VERDICT = (f"{TV.PREFIX}/verdict.json", "09c0d858f26a6bd4b19ae29f4818468ad966333d3baf93d88f8f672ee790f1d8")   # RC0's switch; never opened here
TIMED_SETS = {"timed-natural": (TV.SET_KEY, TV.SET_SHA, TV.SET_SENTENCES), "timed-changed": (TV.CHANGED_KEY, TV.CHANGED_SHA, TV.CHANGED_SENTENCES)}
TIMED_EXTRA = (f"{TV.PREFIX}/inputs/extra.json", "3ccce1e3864dfda92800a4f5c4beca1b45e5afb1df4feeac446fffdb336fc481")   # its extra caches' entries
TIMED_EXTRA_COUNT = 353
#: The timed read's accepted extra cache of each draw (its lowest-n complete caches/draw<K>/index.json; all 32 in the first folder), pinned.
TIMED_CACHES = {201: "b51a9b4162594dbfd393d6c4f0b86e3d36e85544178d5a7f5997a417fd3a77af", 202: "fcc5c4989e08a530233b034df30429721332f9f1a561f80d57c3d3907bfa9d58",
                203: "a5fbd442f7f85a6bded73d0e6e5e1969d1ca61c99f84e1ccb87c52671e5216df", 204: "50e565269f7a73809aa7339077e02e6d69fd0e61bb79bbaf2a465310bb71d494",
                205: "bc60949b41b2012d5f8fc82dfcda95d8edb11a64bc7df342f26698c8a7600e3c", 206: "2585a544fd65c23e37067b30b72597d649493f90a797a50aadc28298adad956f",
                207: "bf8d2987ec3759387810e5a9ad5bb85dd3d49061508fb087c188fbd424a6254a", 208: "44b582ddcc16f5d822fffc846f0fc98cdae204328a7406b41c2d490668a5ca5c",
                209: "49277ac2f2d49cda4916658b88ce0eff3c614968d7bf5acaaf9aa1e518b4bfaa", 210: "13a221bde245f917a5abadc1b7c9c61de85084aa80b71b70c53c974e34acb463",
                211: "c21008cf1819de3d6abeeede97ee29a2ec33831c6e6d86737627cd5a6b1aa1b7", 212: "5ecad64d9a0c53d782a21b0dc2cb8843e9b3dfd06c99ef87d59d53b1d4631d34",
                213: "0785b992c4f2630734bea368977984fe3ab29e5cceb2d2fa0dc664136ad63929", 214: "8923a9935ca4b12570545141feb6e4722ddf40775ee63ead0267464b80e0fbc0",
                215: "fa6bde992c390225954905df6b818a6fed40401c8838af79fb15370c55b84292", 216: "93c20e491fc30e5194051df4bfb694c51635c2911ee5838cd5543fd7f4a4f250",
                217: "ece0646fc44a74da645c4dc79e855dd20b066e4873e2e8e4b3a1b16c82c68512", 218: "4b400f2652e334994eee4431fa180a62febffa485e8e6273f5733971a37f1145",
                219: "0c323e4ab2df4e173b0166a7eb0975ffb4b0870e080a22bc2c8db854f48f5cc7", 220: "21259fbb5f35087671ca356d522d97e6711c1dbace4c65dd4b3bcbda25ac0263",
                221: "d5bd89cf8b8501ded77f3995e890db8fe06bcd26b2587df1835ee63b4dba22cc", 222: "853ecee58507fd997905a00bdc10d1d60d60f360cbcacc35dab4b0f71b7b9cbf",
                223: "32a97f1a1824cacaf3ddec4bc3c9b0fafb3b4e5bde06eefcec7bcbe6f50aa5f7", 224: "7d98df2e29893332d87e195e5de7508c1a7cf4bd24980a08c794aa139e808a51",
                225: "9721dab5a23f8026fd148e6ad097c54c59c3a4652b0762ec311b9d72b61c3967", 226: "f2d67e87c6bdc269d2a3ebfe6b829848afa1e1271abdb46986e8ec825f277455",
                227: "ad9cde6a8c076dc6259ed77a5b3da01151a2ee5ef9df9623891770e9cba94d06", 228: "5ebf7ccc2256d05c53f139fb66d920ce59e4e7e347d06df97fc57bacd1f131be",
                229: "00ef0e459243af7b9d23d9526ee6f566d19e9cb31d243819cd0a578e967e8268", 230: "f6c6a8795ee4f9c3b46cb04b248f0d9ee133d4ef60dcfa8ef676d2c8da8084ec",
                231: "367508e4dd5025d514b425d14a825b2f42d25e0e0701f676b6617c61b63b2623", 232: "7633341d2ded221ef5ae69f42956ca400704a797c3c919ada2a72339cc1e89e2"}
STACKED_ENTRIES = M.STACKED_ENTRIES
OPENASL = M.OPENASL
SET_NAME = "openasl-unread-pool-2"
SET_SALT = "timing-floor-cap-read"
SET_SENTENCES = 800
PER_VIDEO = 2
MIN_TOKENS, MAX_TOKENS = M.MIN_TOKENS, M.MAX_TOKENS
SET_KEY = f"{PREFIX}/inputs/fresh-set.json"
SET_SHA = "6c94f80068d83d05c272919298aec170b53b777e678d1266258bbb4bfc592a23"   # `sentence-set`, built 2026-12-25 from the pinned inputs
CHANGED_NAME = "openasl-tstar-changed"
CHANGED_SALT = "timing-floor-cap-read|changed"
CHANGED_SENTENCES = 300
CHANGED_KEY = f"{PREFIX}/inputs/changed-set.json"
CHANGED_SHA = "ce33751d86829b83427c7a355b2dfd4a0f9b616362923ed7835bddc644f77d18"   # `sentence-set`, built 2026-12-25 from the pinned inputs
CAPPED_NAME = "openasl-cap-binds"
CAPPED_SALT = "timing-floor-cap-read|capped"
CAPPED_SENTENCES = 100
CAPPED_KEY = f"{PREFIX}/inputs/capped-set.json"
CAPPED_SHA = "3344a1fbd25e413b9e6bbd44feff5c4fac4617e2d0081845bae3282748fba6a4"   # `sentence-set`, built 2026-12-25 from the pinned inputs
STRATA = ("natural", "changed", "capped")
# ---- forms ---------------------------------------------------------------------------------------------------------------------
BASE, ARM, FLOOR_ONLY, CAP_ONLY = "B+F+Vt", "B+F+Vt*", "B+F+Vt+floor", "B+F+Vt+cap"
FORMS = (BASE, ARM, FLOOR_ONLY, CAP_ONLY)
DECISION = (ARM, BASE)                               # the arm, against RC0
DRAWS = TV.DRAWS
PODS = {p: DRAWS[p::5] for p in range(5)}            # 7, 7, 6, 6, 6 draws: five L40S at $5.45/h
SMOKE_DRAW = 201
SMOKE_SENTENCES = 5
CACHE_N = 16
CACHE_PARTS = ("stacked", "timed", "extra")
RECIPE_KEYS = M.RECIPE_KEYS
# ---- the rule's constants (reports/timing_floor_cap_rule.md); changed only before the declaration ------------------------------
NI_MARGIN = .015
SPECIFIC_MARGIN = .015
BLEU_MARGIN = .50
SPOT_FLOOR = -.02
CHANGED_MARGIN = .03                                 # the changed-subset guard: the margin on every sentence T* changes (natural + changed)
LONG_RATIO = 2.                                      # the length guard: frames over 2 x the official frames
LONG_SHARE_MAX = .01                                 # ... in at most 1% of the natural set, and never in more of it than RC0 (a precondition)
BLANK_EXCESS = .015                                  # the outcome states it when raw blank's drop exceeds raw own's by more (changed subset)
ALPHA = .025
BOOT = 10000
LIKELIHOOD_TOLERANCE = 1e-3
READ_KEYS = ("hypothesis", "own", "deranged", "tokens", "blank_own", "recall", "recall_mismatched", "wrist")
KEPT_FOLDERS = ("smoke", "partial", "logs", "void", "started", "inputs", "caches", "draws")
DECLARED_LINE = S.DECLARED_LINE
NOT_DECIDED = "eval only: the declared rule's outcome, computed here; nothing trains"
STACKED_CACHE = re.compile(rf"^{re.escape(S.PREFIX)}/caches/draw(\d+)/(index\.json|states/[^/]+)$")
TIMED_CACHE = re.compile(rf"^{re.escape(TV.PREFIX)}/caches/draw(\d+)/(index\.json|states/[^/]+)$")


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
        raise SystemExit("no declared rule: set TFC_DECLARED to the SHA-256 of reports/timing_floor_cap_rule.md")
    return T.check_declared(sha, rule=rule)


def rc0_config(path: Path | None = None) -> dict:
    """RC0 (configs/rc0/candidate_v2.json), pinned by its canonical SHA-256: the official base, finger filter E, candidate_v1's vocabulary
    options and V_t, switched on by the timed read's verdict. Its words and filter are this read's in every form."""
    c = json.loads((path or ROOT / RC0_FILE).read_bytes())
    if G.canonical_sha256(c) != RC0_SHA256:
        raise SystemExit(f"{RC0_FILE} is not the pinned RC0")
    v1 = M.candidate()
    tv, sw = c.get("timed_vocabulary") or {}, c.get("switch") or {}
    if (c["finger_filter"]["hz"], c["finger_filter"]["order"]) != (v1["finger_filter"]["hz"], v1["finger_filter"]["order"]) \
            or c["vocabulary_gate"] != v1["vocabulary_gate"] or c["composition"] != v1["composition"] \
            or tv.get("rule") != "timed_vocabulary.timed_frames" or tv.get("empty_density") != TVL.EMPTY_DENSITY \
            or sw.get("verdict_key") != TIMED_VERDICT[0] or sw.get("decision") != ["B+F+Vt", "B"]:
        raise SystemExit("RC0 is not candidate_v1's words and filter timed by V_t under the timed read's verdict")
    return c


# ---- the store: what this read may open ----------------------------------------------------------------------------------------

def allowed(key: str) -> bool:
    """Under round20/: this read's prefix; D20, C20 and the rater draw (texts only, for exclusion); the stacked read's set, entry list and
    stored word caches of draws 201-232; the modality read's set; the timed read's two sets (texts, for exclusion), its extra entry list and
    its extra caches of draws 201-232; both gates and their void folders; a10's stored D20 cache and shard (the engine's reproduction
    check). Nothing else under round20/: no draw, consensus, log, plan or verdict of another read; no reserve. FLORES devtest: its metadata
    only."""
    if "reserve" in key.lower():
        return False
    if key.startswith("acquisition/2026-10-30-v1/2m-flores-asl/files/data/devtest/"):
        return key == M.FLORES_DEVTEST[0]
    if not key.startswith(f"{R20}/"):
        return True
    for pattern in (STACKED_CACHE, TIMED_CACHE):
        m = pattern.match(key)
        if m:
            return int(m.group(1)) in DRAWS
    exact = {G.D20[0], M.C20[0], G.RATER_EXPORT[0], S.SET_KEY, STACKED_ENTRIES[0], M.SET_KEY, M.GATE_V1[0], M.GATE_V2[0], S.A10_SHARD[0],
             TV.SET_KEY, TV.CHANGED_KEY, TIMED_EXTRA[0]}
    prefixes = (f"{PREFIX}/", f"{G.PREFIX}/void/", f"{G2.PREFIX}/void/", S.A10_CACHE[0].rsplit("/", 1)[0] + "/")
    return key in exact or key.startswith(prefixes)


class Store(M.Store):
    """The read's store: every read checked by ``allowed``; writes only under ``PREFIX``."""

    def _check(self, key: str) -> None:
        if not allowed(key):
            raise SystemExit(f"{key}: outside what the timing floor and cap read may open")

    def list(self, prefix: str) -> list[str]:
        self._check(prefix)
        return [k for k in self._store.list(prefix) if allowed(k)]

    def put(self, key: str, payload: bytes):
        if not key.startswith(f"{PREFIX}/"):
            raise SystemExit(f"{key}: the timing floor and cap read writes only under {PREFIX}/")
        return self._store.put(key, payload)


def open_store(spec: str) -> Store:
    from train_text_to_motion import make_store
    return Store(make_store(spec))


# ---- timing: each form's frames ------------------------------------------------------------------------------------------------

def resources(store) -> dict:
    return M.resources(store)


def check_bundle(b: dict) -> None:
    """The cores T* floors are the composition's: ``round15_stage2.sign_core`` cuts each generated clip at its entry's fraction (else the
    pooled one), widened by the core margin; no activity rule and no minimum seconds (either would change a core)."""
    f = b["fractions"]
    if f.get("activity") or f.get("min_seconds"):
        raise SystemExit("the bundle's core fractions carry an activity rule or minimum seconds: T*'s cores are not the composition's")


def sign_cores(words, b: dict, res: dict) -> list[int]:
    """Each word's sign-fitted core frames (text only): ``timing_floor_cap.core_frames`` of its generated clip at its listed seconds."""
    return [TFL.core_frames(float(res["vocab"][w]), b["fractions"]["entries"].get(w) or b["fractions"]["all"], TFL.CORE_MARGIN) for w in words]


def timing_record(text: str, res: dict, b: dict) -> dict:
    """One sentence's timing (text only): the official frames, sign count and body weight; RC0's words (candidate_v1's options), their
    plan weights and sign-fitted cores; each form's frames: RC0 V_t's (``timed_vocab_read.timing_record``), T*'s, the floor alone, the cap
    alone."""
    import round15_stage2 as r2
    from signtranslator.generation import compositional_grammar as cg
    tv = TV.timing_record(text, res, b)
    off, vt = tv["official"], tv["forms"]["B+F+Vt"]
    words = list(vt["words"])
    weights = [float(x) for x in r2.plan_words(words, b["plan_model"], res["vocab"])["weights"]] if words else []   # unrounded: the render's own
    cores = sign_cores(words, b, res)
    gr = cg.gap_ratio(b["model"]["timing"])
    f0, fv = off["frames"], vt["frames"]
    frames = {BASE: fv, ARM: TFL.star_frames(f0, fv, weights, gr, cores), FLOOR_ONLY: TFL.floored_frames(weights, gr, cores, fv),
              CAP_ONLY: TFL.capped_frames(f0, fv)}
    return dict(official=dict(off, words=list(tv["forms"]["B"]["words"])), words=words, n=vt["n"], w=vt["w"], weights=weights, cores=cores,
                gap_ratio=float(gr), frames={f: frames[f] for f in FORMS})


def check_timing(rec: dict) -> list[str]:
    """What must hold of one sentence's timing record (recomputed from its own counts, weights and cores): RC0's frames V_t's; T* the cap
    then the floor; the floor alone and the cap alone; no form shorter than the official form; T*'s every core at least its floor; T*
    either at the cap (or V_t's frames) or at the smallest floored length; the floor never raising the density."""
    out = []
    off, fr, words = rec["official"], rec["frames"], rec["words"]
    if len(rec["weights"]) != len(words) or len(rec["cores"]) != len(words) or rec["n"] != len(words):
        out.append("weights, cores and words differ in number")
        return out
    same = words == off["words"]
    if fr[BASE] != TVL.timed_frames(off["frames"], off["n"], off["w"], rec["n"], rec["w"], same=same):
        out.append("RC0 is not at V_t's frames")
    if any(fr[f] < off["frames"] for f in FORMS):
        out.append("a form shorter than the official form")
    try:
        cap = TFL.capped_frames(off["frames"], fr[BASE])
        want = {ARM: TFL.floored_frames(rec["weights"], rec["gap_ratio"], rec["cores"], cap),
                FLOOR_ONLY: TFL.floored_frames(rec["weights"], rec["gap_ratio"], rec["cores"], fr[BASE]), CAP_ONLY: cap}
    except ValueError as error:
        return out + [f"the rule refuses the record: {error}"]
    for f, x in want.items():
        if fr[f] != x:
            out.append(f"{f}: not the rule's frames")
    if words:
        cores = TFL.plan_cores(rec["weights"], rec["gap_ratio"], fr[ARM])
        if any(c < k for c, k in zip(cores, TFL.floor_needs(rec["cores"]))):
            out.append(f"{ARM}: a core below its floor")
        if fr[FLOOR_ONLY] < fr[BASE] or fr[ARM] < fr[CAP_ONLY]:
            out.append("the floor shortened a form")
    if fr[CAP_ONLY] > max(off["frames"], math.ceil(TFL.CAP_RATIO * off["frames"] - 1e-9)) or fr[CAP_ONLY] > fr[BASE]:
        out.append(f"{CAP_ONLY}: over the cap or over V_t")
    return out


def rule_constants() -> dict:
    return dict(cap_ratio=TFL.CAP_RATIO, floor_fraction=TFL.FLOOR_FRACTION, single_fraction=TFL.SINGLE_FRACTION, core_margin=TFL.CORE_MARGIN,
                empty_density=TVL.EMPTY_DENSITY)


def star_changes(rec: dict) -> bool:
    """T*'s frames are not RC0's (text only)."""
    return rec["frames"][ARM] != rec["frames"][BASE]


def cap_binds(rec: dict) -> bool:
    """The cap shortens V_t (text only)."""
    return rec["frames"][CAP_ONLY] != rec["frames"][BASE]


def length_precondition(natural: list[dict]) -> dict:
    """The declared precondition (rule section 5): on the natural set (text only), T*'s share of sentences over ``LONG_RATIO`` x the
    official frames at most ``LONG_SHARE_MAX`` and at most RC0's. Checked before any spend (``inputs``) and in the plan."""
    arm, base = long_share(natural, ARM), long_share(natural, BASE)
    return dict(arm=round(arm, 4), base=round(base, 4), limit=LONG_SHARE_MAX, sentences=len(natural),
                passes=bool(arm <= LONG_SHARE_MAX and arm <= base))


def check_precondition(natural: list[dict]) -> dict:
    out = length_precondition(natural)
    if not out["passes"]:
        raise SystemExit(f"the length precondition fails: T* runs over {LONG_RATIO:g}x the official length in {out['arm']} of the natural set "
                         f"(RC0 {out['base']}, limit {LONG_SHARE_MAX}): the read does not start")
    return out


def long_share(recs: list[dict], form: str) -> float:
    """The share of sentences whose ``form`` frames exceed ``LONG_RATIO`` x the official frames."""
    return float(np.mean([r["frames"][form] > LONG_RATIO * r["official"]["frames"] for r in recs])) if recs else 0.


# ---- the fresh sentences: three strata ---------------------------------------------------------------------------------------

def exclusions(store) -> tuple[dict, set]:
    """The timed read's exclusions (``timed_vocab_read.exclusions``: every pinned source's texts, the modality read's 600, YouTube-ASL's
    and the project manifests' videos) plus the texts of both of the timed read's sets (pinned)."""
    from round20_lib import text_key
    texts, videos = TV.exclusions(store)
    for name, (key, sha, n) in TIMED_SETS.items():
        body = json.loads(G.pinned(store, (key, sha)))
        texts[name] = {text_key(r["text"]) for r in body["records"]} - {""}
        if len(texts[name]) != n:
            raise SystemExit(f"the {name} set holds {len(texts[name])} texts, not {n}")
    return texts, videos


def pool(store) -> tuple[list[dict], dict]:
    texts, videos = exclusions(store)
    return TV.eligible(M.openasl_rows(G.pinned(store, OPENASL)), texts, videos)


def draw_strata(rows: list[dict], timing) -> tuple[list[dict], list[dict], list[dict], dict]:
    """(natural, changed, capped, counts). Natural: the first ``SET_SENTENCES`` in the order of SHA-256(salt | clip id), at most 2 per video,
    no arm filter. Changed: outside the natural clips, captions whose T* frames are not RC0's (``timing(text)``), videos the natural set does
    not use first. Capped: outside both, captions where the cap binds, videos neither uses first."""
    natural = TV.draw_set(rows, n=SET_SENTENCES, per_video=PER_VIDEO, salt=SET_SALT)
    changed, c1 = TV.draw_changed(rows, natural, lambda t: star_changes(timing(t)), n=CHANGED_SENTENCES, per_video=PER_VIDEO, salt=CHANGED_SALT)
    capped, c2 = TV.draw_changed(rows, natural + changed, lambda t: cap_binds(timing(t)), n=CAPPED_SENTENCES, per_video=PER_VIDEO,
                                 salt=CAPPED_SALT)
    return natural, changed, capped, dict(changed=c1, capped=c2)


def stratum_payload(stratum: str, chosen: list[dict], counts: dict) -> dict:
    rules = {"natural": (f"OpenASL captions outside YouTube-ASL's videos and every video of r10, r14b and r19; one row per normalised text; no text of "
                         f"{', '.join(M.EXCLUDED)}, of the modality read's set ({M.SET_SHA[:8]}) or of the timed read's sets ({TV.SET_SHA[:8]}, "
                         f"{TV.CHANGED_SHA[:8]}); {MIN_TOKENS}-{MAX_TOKENS} tokens; ordered by SHA-256('{SET_SALT}|' + clip id), at most {PER_VIDEO} "
                         f"per video, the first {SET_SENTENCES}"),
             "changed": (f"the natural set's pool outside its clips, captions whose T* frames are not RC0's, at most {PER_VIDEO} per video, videos "
                         f"the natural set does not use first, each tier ordered by SHA-256('{CHANGED_SALT}|' + clip id), the first {CHANGED_SENTENCES}"),
             "capped": (f"the pool outside the natural and changed clips, captions where the cap binds, at most {PER_VIDEO} per video, videos neither "
                        f"uses first, each tier ordered by SHA-256('{CAPPED_SALT}|' + clip id), the first {CAPPED_SENTENCES}; report only")}
    names = {"natural": SET_NAME, "changed": CHANGED_NAME, "capped": CAPPED_NAME}
    return dict(kind=f"{PROBE}-{stratum}-set", set=names[stratum], source="OpenASL v1.0 English captions (CC BY-NC-ND 4.0, research use)",
                rule=rules[stratum], pins=dict(openasl=OPENASL[1], youtube_asl_ids=M.YOUTUBE_ASL_IDS[1], modality_set=M.SET_SHA,
                                               timed_sets=[TV.SET_SHA, TV.CHANGED_SHA], gate_v1=M.GATE_V1[1],
                                               excluded={k: p[1] for k, (p, _) in M.EXCLUDED.items()},
                                               rule=dict(cap_ratio=TFL.CAP_RATIO, floor_fraction=TFL.FLOOR_FRACTION,
                                                         single_fraction=TFL.SINGLE_FRACTION)),
                counts=counts, sentences=len(chosen), videos=len({r["yid"] for r in chosen}),
                records=[dict(id=f"openasl-{r['vid']}", text=r["raw-text"], video=r["yid"], split=r["split"]) for r in chosen])


def set_bytes(payload: dict) -> bytes:
    return json.dumps(payload, indent=1, sort_keys=True).encode()


def timing_memo(res: dict, b: dict):
    @functools.lru_cache(maxsize=None)
    def timing(text: str) -> dict:
        return timing_record(text, res, b)
    return timing


def build_sets(store, res: dict | None = None, b: dict | None = None) -> dict:
    """{stratum: set bytes}, rebuilt from the pinned inputs."""
    rows, counts = pool(store)
    res = res or resources(store)
    b = b or S.bundle(store, res)
    check_bundle(b)
    natural, changed, capped, more = draw_strata(rows, timing_memo(res, b))
    return {"natural": set_bytes(stratum_payload("natural", natural, counts)),
            "changed": set_bytes(stratum_payload("changed", changed, more["changed"])),
            "capped": set_bytes(stratum_payload("capped", capped, more["capped"]))}


SET_PINS = {"natural": ("SET_KEY", "SET_SHA", "SET_SENTENCES"), "changed": ("CHANGED_KEY", "CHANGED_SHA", "CHANGED_SENTENCES"),
            "capped": ("CAPPED_KEY", "CAPPED_SHA", "CAPPED_SENTENCES")}


def pin_of(stratum: str) -> tuple[str, str, int]:
    k, s, n = SET_PINS[stratum]
    return globals()[k], globals()[s], globals()[n]


def load_records(store) -> list[dict]:
    """The read's sentences: the natural set, then the changed stratum, then the capped stratum, each with its ``stratum``."""
    out = []
    for stratum in STRATA:
        key, sha, _ = pin_of(stratum)
        if sha == "PENDING":
            raise SystemExit(f"the {stratum} set is not pinned: run sentence-set and commit its SHA-256 before any job")
        out += [dict(r, stratum=stratum) for r in json.loads(G.pinned(store, (key, sha)))["records"]]
    return out


def run_sentence_set(args) -> int:
    store = open_store(args.store)
    sets = build_sets(store)
    out = {}
    for stratum, data in sets.items():
        path = args.output_file if stratum == "natural" else f"{args.output_file}.{stratum}.json"
        with open(path, "xb") as f:
            f.write(data)
        out[stratum] = hashlib.sha256(data).hexdigest()
    print(json.dumps(dict(sets=out)), flush=True)
    return 0


def run_inputs(args) -> int:
    """Before any spend: the GPU type, RC0's pin, every set rebuilt to its pin (stored write-once, or the stored one byte-identical), the code
    digest."""
    import parent_controls as PC
    PC.check_gpu(args.expect_gpu)
    rc0_config()
    store = open_store(args.store)
    sets = build_sets(store)
    for stratum, body in sets.items():
        key, pin, _ = pin_of(stratum)
        if hashlib.sha256(body).hexdigest() != pin:
            raise SystemExit(f"{key} rebuilt has SHA-256 {hashlib.sha256(body).hexdigest()}, not the pinned {pin}")
        if store.exists(key):
            if store.get(key) != body:
                raise SystemExit(f"{key} stands with other bytes")
        elif args.upload_set:
            store.put(key, body)
    res = resources(store)
    b = S.bundle(store, res)
    check_precondition([timing_record(r["text"], res, b) for r in json.loads(sets["natural"])["records"]])
    Path(args.set_file).write_bytes(sets["natural"])
    print(json.dumps(dict(inputs="clear", code_digest=code_digest(), sets={s: pin_of(s)[1][:8] for s in STRATA})), flush=True)
    return 0


# ---- composition and reads ---------------------------------------------------------------------------------------------------

def compose_at(b: dict, res: dict, states: dict, words, frames: int, *, margin: float, sample_id: str):
    """``timed_vocab_read.compose_at`` (the stacked read's engine at exactly ``frames`` frames), recording the rendered plan's core frames
    (``cores``) and the core windows it resampled (``windows``: each cached sample's sign-fitted core, in frames)."""
    from functools import partial
    import round15_stage2 as r2
    from round20_lib import cached_material
    from signtranslator.generation.compositional import CORE_RULE
    planned = r2.plan_words(list(words), b["plan_model"], res["vocab"])
    job = dict(mode="core_crossfade", words=list(words), generate=planned["generate"], targets=planned["targets"],
               weights=planned["weights"], block="matched")
    cores = partial(r2.sign_core, fractions=b["fractions"], margin=margin, tighten=False)
    material = cached_material(job, states, cores=cores, rule=dict(CORE_RULE, margin=margin))
    state, fp = r2.render_form(material, job, frames / TVL.FPS, b["model"], timing="sign-fitted", total_fit="pad", sample_id=sample_id)
    if fp["frames"] != frames or len(state.timestamps) != frames:
        raise SystemExit(f"composed {fp['frames']} frames, not the planned {frames}")
    return state, dict(frames=fp["frames"], fit=fp["fit"], cores=[int(x) for x in fp["cores"]],
                       windows=[len(c.timestamps) for c in material["parts"]["cores"]])


def compose_forms(b: dict, res: dict, states: dict, sentences: list[dict], plan: dict, template) -> tuple[dict, dict]:
    """({form: [state per sentence]}, {form: [record per sentence]}): RC0's words at each form's recorded frames (``compose_at``), the
    finger filter on every form; equal frames share one state; a sentence with no word is the blank at its frames."""
    from signtranslator.generation.composition_v2 import finger_filter_state
    margin = float(plan["base_options"][plan["base_options"].index("--core-margin") + 1])
    hz, order = plan["finger"]
    out, rec = {f: [] for f in FORMS}, {f: [] for f in FORMS}
    for i, s in enumerate(sentences):
        done = {}
        for f in FORMS:
            frames = s["frames"][f]
            if frames not in done:
                if s["words"]:
                    st, fp = compose_at(b, res, states, s["words"], frames, margin=margin, sample_id=f"round15-eval-{S.VARIANT}@predicted:{i}")
                    st = finger_filter_state(st, hz, order=order)
                else:
                    st, fp = S.blank_of(template, frames), dict(frames=frames, fit="empty", cores=[], windows=[])
                done[frames] = (st, fp)
            st, fp = done[frames]
            out[f].append(st)
            rec[f].append(dict(fp, words=list(s["words"]), empty=not s["words"]))
    return out, rec


def copy_source(s: dict, form: str) -> str | None:
    """The decision form whose state ``form``'s is on this sentence (equal frames: the same words, filter and frames), or None (read)."""
    if form == BASE:
        return None
    fr = s["frames"]
    if fr[form] == fr[BASE]:
        return BASE
    if form != ARM and fr[form] == fr[ARM]:
        return ARM
    return None


def read_plan(sentences: list[dict]) -> dict:
    """{form: [sentence indices it is read on]}: RC0 on every sentence; every other form only where its frames are neither RC0's nor (for
    the report forms) T*'s; elsewhere its state is that form's and it takes its reads (``copied_from``)."""
    return {f: [i for i, s in enumerate(sentences) if copy_source(s, f) is None] for f in FORMS}


def fill_copies(reads: dict, sentences: list[dict]) -> dict:
    """Every form's reads on every sentence: a sentence a form was not read on takes its copy source's reads, marked ``copied_from``."""
    out = {f: [None] * len(sentences) for f in FORMS}
    for f in FORMS:
        for i, s in enumerate(sentences):
            src = copy_source(s, f)
            out[f][i] = dict(reads[f][i]) if src is None else dict(reads[src][i], copied_from=src)
    return out


# ---- entries, caches, plan ---------------------------------------------------------------------------------------------------

def smoke_texts(res: dict, b: dict) -> list[dict]:
    """The smoke's sentences, How2Sign c02 train records in manifest order (no evaluation set): the first ``SMOKE_SENTENCES`` whose T*
    frames are not RC0's, then the first where the cap binds and the first single-sign one T* changes (each once)."""
    first, cap, single = [], None, None
    for r in res["manifest"]["records"]:
        if r.get("corpus") == G.H2S and r.get("partition") == "train" and r.get("signer_component") == "c02" and r.get("text"):
            rec = timing_record(r["text"], res, b)
            item = dict(id=f"smoke-{r['sign']}", text=r["text"])
            if star_changes(rec) and len(first) < SMOKE_SENTENCES:
                first.append(item)
            if cap is None and cap_binds(rec):
                cap = item
            if single is None and len(rec["words"]) == 1 and star_changes(rec):
                single = item
            if len(first) == SMOKE_SENTENCES and cap and single:
                break
    out = []
    for item in first + [cap, single]:
        if item is not None and item not in out:
            out.append(item)
    return out


def cached_lists(store) -> dict:
    """{part: {entry: seconds}} of the two stored parts: the stacked read's entry list and the timed read's extra list (both pinned)."""
    timed = json.loads(G.pinned(store, TIMED_EXTRA))["entries"]
    if len(timed) != TIMED_EXTRA_COUNT:
        raise SystemExit(f"the timed read's extra list holds {len(timed)} entries, not {TIMED_EXTRA_COUNT}")
    return dict(stacked=json.loads(G.pinned(store, STACKED_ENTRIES))["entries"], timed=timed)


def entries_payload(records: list[dict], res: dict, b: dict, cached: dict, *, smoke: bool) -> tuple[dict, dict]:
    """(entries.json, extra.json): every entry the sentences sign (with its seconds) and each sentence's timing record; the extra list is
    the entries neither stored part holds, built by this read. An entry a stored part holds at other seconds refuses."""
    check_bundle(b)
    per, entries = [], {}
    for r in records:
        rec = timing_record(r["text"], res, b)
        misses = check_timing(rec)
        if misses:
            raise SystemExit(f"{r['id']}: {misses[0]}")
        per.append(dict(id=r["id"], stratum=r.get("stratum", "natural"), **rec))
        for w in rec["words"]:
            entries[w] = float(res["vocab"][w])
    held = {}
    for part in cached.values():
        held.update(part)
    clash = sorted(w for w in set(entries) & set(held) if float(held[w]) != entries[w])
    if clash:
        raise SystemExit(f"{clash[0]}: other seconds than the stored caches' entry lists")
    extra = {w: s for w, s in sorted(entries.items()) if w not in held}
    if not extra:
        raise SystemExit("every entry is in the stored caches: no extra cache (the job assumes one)")
    payload = dict(kind=f"{PROBE}-entries", smoke=smoke, entries=dict(sorted(entries.items())), extra=sorted(extra), sentences=per,
                   stacked_entries_sha256=STACKED_ENTRIES[1], timed_extra_sha256=TIMED_EXTRA[1],
                   sets=None if smoke else {s: pin_of(s)[1] for s in STRATA}, rule=rule_constants())
    return payload, dict(entries=extra)


def run_entries(args) -> int:
    store = open_store(args.store)
    res = resources(store)
    b = S.bundle(store, res)
    records = smoke_texts(res, b) if args.smoke else load_records(store)
    payload, extra = entries_payload(records, res, b, cached_lists(store), smoke=args.smoke)
    for path, body, key in ((args.output_file, payload, args.store_key), (args.extra_file, extra, args.extra_key)):
        data = json.dumps(body, indent=1, sort_keys=True).encode()
        with open(path, "xb") as f:
            f.write(data)
        if not args.smoke:
            M.store_once(store, key, data)
    print(json.dumps(dict(entries=len(payload["entries"]), extra=len(extra["entries"]))), flush=True)
    return 0


def timed_complete(index: dict, draw: int) -> list[str]:
    """What must hold of a reused timed-read extra cache: draw ``draw``'s, built from the timed read's extra list (all 353 entries), best of
    16 with a chosen sample of 16 for every entry, the official recipe."""
    st = index.get("settings") or {}
    misses = []
    if st.get("draw") != draw or st.get("entries_file") != TIMED_EXTRA[1] or st.get("samples") != CACHE_N or not M.official_recipe(st):
        misses.append("not the timed read's official best-of-16 extra cache of this draw")
    rows = index.get("entries") or []
    if len(rows) != TIMED_EXTRA_COUNT or any(str(CACHE_N) not in (r.get("chosen") or {}) for r in rows):
        misses.append("an incomplete cache (an entry missing, or without its best-of-16 choice)")
    return misses


def timed_key(draw: int) -> str:
    return f"{TV.PREFIX}/caches/draw{draw}/index.json"


def stored_caches(store, draws) -> dict:
    """{draw: {stacked: SHA-256, timed: SHA-256}}: the stacked read's stored index (``timed_vocab_read.stored_caches``: stored and complete)
    and the timed read's accepted extra index, which must be the pinned one (``TIMED_CACHES``) and complete."""
    out = TV.stored_caches(store, draws)
    for k in draws:
        key = timed_key(k)
        if not store.exists(key):
            raise SystemExit(f"{key} is not stored")
        raw = store.get(key)
        if hashlib.sha256(raw).hexdigest() != TIMED_CACHES[k]:
            raise SystemExit(f"{key} is not the pinned timed extra cache of draw {k}")
        misses = timed_complete(json.loads(raw), k)
        if misses:
            raise SystemExit(f"{key}: {misses[0]}")
        out[str(k)]["timed"] = TIMED_CACHES[k]
    return out


def natural_timing(store) -> list[dict]:
    """The natural set's timing records (text only), from the stored, pinned set."""
    res = resources(store)
    b = S.bundle(store, res)
    check_bundle(b)
    return [timing_record(r["text"], res, b) for r in load_records(store) if r["stratum"] == "natural"]


def make_plan(store, *, smoke: bool = False) -> dict:
    import w2b_finger_read as W2B
    changed = TV.sampling_path_misses()
    if changed:
        raise SystemExit(f"{changed[0]} is not the sampling code the stored caches were made with: the reuse does not hold")
    c = rc0_config()
    preconditions = None if smoke else dict(length=check_precondition(natural_timing(store)))
    _, _, union = M.gates(store)
    draws = [SMOKE_DRAW] if smoke else list(DRAWS)
    return dict(kind=f"{PROBE}-plan", smoke=smoke, base="official", base_options=W2B.ARMS["official"],
                finger=[float(c["finger_filter"]["hz"]), int(c["finger_filter"]["order"])], forms=list(FORMS), decision=list(DECISION),
                rc0_sha256=G.canonical_sha256(c), candidate_sha256=M.CANDIDATE_SHA256, rc0_switch=list(TIMED_VERDICT),
                gates=dict(v1=dict(key=M.GATE_V1[0], sha256=M.GATE_V1[1]), v2=dict(key=M.GATE_V2[0], sha256=M.GATE_V2[1]),
                           union_fix_targets_sha256=union["fix_targets_sha256"]),
                timing=dict(rc0_rule="timed_vocabulary.timed_frames", rule="timing_floor_cap.star_frames", empty_density=TVL.EMPTY_DENSITY,
                            cap_ratio=TFL.CAP_RATIO, floor_fraction=TFL.FLOOR_FRACTION, single_fraction=TFL.SINGLE_FRACTION,
                            core_margin=TFL.CORE_MARGIN, duration=list(S.DURATION_PIN), stage2_model=S.MODEL_SHA),
                stacked_entries_sha256=STACKED_ENTRIES[1], timed_extra_sha256=TIMED_EXTRA[1], caches=stored_caches(store, draws),
                sampling_path=dict(TV.SAMPLING_SHA), draws=draws, sets=None if smoke else {s: pin_of(s)[1] for s in STRATA},
                changed_margin=CHANGED_MARGIN, long_ratio=LONG_RATIO, long_share_max=LONG_SHARE_MAX, preconditions=preconditions, nmm=False,
                meaning_guard=False)


def run_plan(args) -> int:
    from tok_probes import write_report_once
    store = open_store(args.store)
    plan = make_plan(store, smoke=args.smoke)
    write_report_once(Path(args.output_file), plan)
    if not args.smoke:
        M.store_once(store, args.store_key, Path(args.output_file).read_bytes())
    print(json.dumps(dict(plan="written", draws=len(plan["draws"]))), flush=True)
    return 0


def run_extra_prefix(args) -> int:
    folder, _ = TV.extra_folder(open_store(args.store), args.draw, PREFIX)
    print(folder, flush=True)
    return 0


def cache_misses(parts: dict, draw: int, needed, *, smoke: bool = False) -> list[str]:
    """What must hold of a draw's three cache parts ({part: index}): every one the official recipe at this draw (every recipe key equal
    across parts), the stored parts best of 16 (the timed part built from the timed read's extra list), the extra part best of 16 (the
    smoke's best of 4), no entry in two parts, every needed entry in one."""
    misses = []
    settings = {p: (parts[p].get("settings") or {}) for p in CACHE_PARTS if p in parts}
    if sorted(settings) != sorted(CACHE_PARTS):
        return [f"cache parts {sorted(settings)}, not {list(CACHE_PARTS)}"]
    first = settings["stacked"]
    if any(any(s.get(k) != first.get(k) for k in RECIPE_KEYS) for s in settings.values()):
        misses.append("the cache parts differ in their recipe")
    if any(s.get("draw") != draw for s in settings.values()):
        misses.append("a cache of another draw")
    if not all(M.official_recipe(s) for s in settings.values()):
        misses.append("a cache not of the official recipe")
    want = dict(stacked=CACHE_N, timed=CACHE_N, extra=4 if smoke else CACHE_N)
    if any(settings[p].get("samples") != want[p] for p in CACHE_PARTS):
        misses.append("a cache not best of its declared samples")
    if settings["timed"].get("entries_file") != TIMED_EXTRA[1]:
        misses.append("the timed part is not built from the timed read's extra list")
    held = {p: {r["entry"] for r in parts[p].get("entries") or []} for p in CACHE_PARTS}
    for i, p in enumerate(CACHE_PARTS):
        for q in CACHE_PARTS[i + 1:]:
            if held[p] & held[q]:
                misses.append(f"{sorted(held[p] & held[q])[0]}: in two cache parts")
    union = set().union(*held.values())
    if set(needed) - union:
        misses.append(f"{sorted(set(needed) - union)[0]}: in no cache part")
    return misses


def draw_rows(records: list[dict], sentences: list[dict], recs: dict, reads: dict) -> list[dict]:
    """The shard's rows: per sentence its id, stratum, official frames and every form (composition record and reads)."""
    return [dict(id=r["id"], stratum=r.get("stratum", "natural"), official_frames=s["official"]["frames"],
                 forms={f: dict(recs[f][i], **reads[f][i]) for f in FORMS}) for i, (r, s) in enumerate(zip(records, sentences))]


def run_draw(args) -> int:
    from tok_probes import environment, write_report_once
    store = open_store(args.store)
    plan_raw, entries_raw = Path(args.plan).read_bytes(), Path(args.entries).read_bytes()
    plan, entries = json.loads(plan_raw), json.loads(entries_raw)
    if args.draw not in plan["draws"]:
        raise SystemExit(f"draw {args.draw} is not this plan's")
    res = resources(store)
    b = S.bundle(store, res)
    check_bundle(b)
    records = smoke_texts(res, b) if args.smoke else load_records(store)
    if [r["id"] for r in records] != [s["id"] for s in entries["sentences"]]:
        raise SystemExit("the entries list is not this set's")
    if [r.get("stratum", "natural") for r in records] != [s.get("stratum", "natural") for s in entries["sentences"]]:
        raise SystemExit("the entries list's strata are not this set's")
    keys = dict(stacked=(f"{S.PREFIX}/caches/draw{args.draw}/index.json", plan["caches"][str(args.draw)]["stacked"]),
                timed=(timed_key(args.draw), plan["caches"][str(args.draw)]["timed"]),
                extra=(args.extra_cache_key, args.extra_cache_sha256))
    states, indexes = {}, {}
    for part, (key, sha) in keys.items():
        st, indexes[part] = S.load_cache_states(store, key, sha)
        states.update(st)
    misses = cache_misses(indexes, args.draw, entries["entries"], smoke=args.smoke)
    if misses:
        raise SystemExit(f"draw {args.draw}: {misses[0]}")
    template = S.blank_template(store, res["manifest"])
    forms, recs = compose_forms(b, res, states, entries["sentences"], plan, template)
    texts = [r["text"] for r in records]
    todo = read_plan(entries["sentences"])
    reads = fill_copies(TV.read_subsets(store, forms, todo, texts, args.device, template, [s.get("stratum", "natural") for s in entries["sentences"]]),
                        entries["sentences"])
    rows = draw_rows(records, entries["sentences"], recs, reads)

    def about(key, sha, index):
        st = index["settings"]
        return dict(key=key, sha256=sha, draw=st.get("draw"), samples=st.get("samples"), recipe={k: st.get(k) for k in RECIPE_KEYS},
                    entries_file=st.get("entries_file"), entries_listed=G.canonical_sha256(sorted(r["entry"] for r in index["entries"])))
    shard = dict(kind=f"{PROBE}-draw", draw=args.draw, smoke=args.smoke, plan_sha256=hashlib.sha256(plan_raw).hexdigest(),
                 entries_sha256=hashlib.sha256(entries_raw).hexdigest(), forms=list(FORMS),
                 caches={p: about(*keys[p], indexes[p]) for p in CACHE_PARTS}, sets=None if args.smoke else {s: pin_of(s)[1] for s in STRATA},
                 rows=rows, code_digest=code_digest(), rule_sha256=rule_sha256(), environment=environment())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_report_once(out / f"run-draw{args.draw}.json", shard)
    print(json.dumps(dict(draw=args.draw, sentences=len(rows), forms=len(FORMS))), flush=True)       # counts only
    return 0


# ---- per-draw control (structure; nothing here compares with an instrument figure) ----------------------------------------------

def control_rows(shard: dict, plan: dict, entries: dict, *, draw: int, smoke: bool = False, extra_key: str | None = None) -> list[str]:
    """What must hold of one draw's read: its plan, entries, sets and order; every cache part this draw's official cache (the stored ones
    the plan's); every form on every sentence with the entries list's words at the entries list's frames; each sentence's timing record
    holding the rule (``check_timing``); copies only where a form's frames are its source's, with the source's reads; finite likelihoods."""
    misses = []
    if shard.get("plan_sha256") != plan.get("_sha256"):
        misses.append("another plan")
    if shard.get("entries_sha256") != entries.get("_sha256"):
        misses.append("another entries list")
    if shard.get("forms") != list(FORMS) or shard.get("draw") != draw or draw not in plan["draws"]:
        misses.append("another draw or other forms")
    sets = {s: pin_of(s)[1] for s in STRATA}
    if not smoke and (shard.get("sets") != sets or entries.get("sets") != sets or plan.get("sets") != sets):
        misses.append("another sentence set")
    if entries.get("rule") != rule_constants():
        misses.append("another rule constant")
    caches = shard.get("caches") or {}
    for part in CACHE_PARTS:
        c = caches.get(part) or {}
        want = 4 if smoke and part == "extra" else CACHE_N
        if c.get("draw") != draw or not M.official_recipe(c.get("recipe") or {}) or c.get("samples") != want:
            misses.append(f"the {part} cache is not this draw's official cache")
    for part in ("stacked", "timed"):
        if (caches.get(part) or {}).get("sha256") != (plan["caches"].get(str(draw)) or {}).get(part):
            misses.append(f"the {part} cache is not the plan's")
    if (caches.get("timed") or {}).get("entries_file") != TIMED_EXTRA[1]:
        misses.append("the timed cache is not built from the timed read's extra list")
    extra = caches.get("extra") or {}
    if not smoke and extra.get("key") != (extra_key or f"{PREFIX}/caches/draw{draw}/index.json"):
        misses.append("the extra cache is not this read's accepted cache of this draw (the lowest-n complete caches/draw<K>[-r<n>]/)")
    if extra.get("entries_listed") != G.canonical_sha256(sorted(entries.get("extra") or [])):
        misses.append("the extra cache does not hold exactly the entries list's extra entries")
    expected = {s["id"]: s for s in entries["sentences"]}
    rows = shard.get("rows") or []
    if [r.get("id") for r in rows] != [s["id"] for s in entries["sentences"]]:
        misses.append("not the set's sentences in order")
    for row in rows:
        forms, want = row.get("forms") or {}, expected.get(row.get("id"))
        if want is None or row.get("stratum") != want.get("stratum", "natural") or sorted(forms) != sorted(FORMS):
            misses.append(f"{row.get('id')}: a form missing, or not its stratum")
            continue
        if row.get("official_frames") != want["official"]["frames"]:
            misses.append(f"{row['id']}: not the entries list's official frames")
        for m in check_timing(want):
            misses.append(f"{row['id']}: {m}")
        for f, x in forms.items():
            if not all(np.isfinite(float(x.get(k) if x.get(k) is not None else np.nan)) for k in ("own", "deranged", "blank_own")):
                misses.append(f"{row['id']} {f}: a likelihood is missing")
            if x.get("words") != want["words"]:
                misses.append(f"{row['id']} {f}: other words than the entries list's")
            if x.get("frames") != want["frames"][f]:
                misses.append(f"{row['id']} {f}: not at the entries list's frames")
            elif x.get("cores") != (TFL.plan_cores(want["weights"], want["gap_ratio"], x["frames"]) if want["words"] else []):
                misses.append(f"{row['id']} {f}: the rendered cores are not the plan's")
            if x.get("windows") != list(want["cores"]):
                misses.append(f"{row['id']} {f}: the resampled core windows are not the recorded cores")
        for f in FORMS:
            src = copy_source(want, f)
            if x_copied(forms[f]) != src:
                misses.append(f"{row['id']} {f}: copied where its state is not its source's, or read where it is")
            elif src is not None and any(forms[f].get(k) != forms[src].get(k) for k in READ_KEYS):
                misses.append(f"{row['id']} {f}: its copied reads are not {src}'s")
    if not rows:
        misses.append("no sentence")
    return misses


def x_copied(x: dict) -> str | None:
    return x.get("copied_from") or None


def run_control(args) -> int:
    from tok_probes import environment, write_report_once
    plan = json.loads(Path(args.plan).read_bytes())
    plan["_sha256"] = hashlib.sha256(Path(args.plan).read_bytes()).hexdigest()
    entries = json.loads(Path(args.entries).read_bytes())
    entries["_sha256"] = hashlib.sha256(Path(args.entries).read_bytes()).hexdigest()
    shard = json.loads((Path(args.dir) / f"run-draw{args.draw}.json").read_bytes())
    extra_key = None if args.smoke else TV.complete_extra(open_store(args.store), args.draw, PREFIX)
    misses = control_rows(shard, plan, entries, draw=args.draw, smoke=args.smoke, extra_key=extra_key)
    if not args.smoke and extra_key is None:
        misses.append("no complete extra cache of this draw")
    out = dict(kind=f"{PROBE}-control", draw=args.draw, smoke=args.smoke, reproduced=not misses, misses=misses[:50], missed=len(misses),
               code_digest=code_digest(), rule_sha256=rule_sha256(), environment=environment(), plan_sha256=plan["_sha256"],
               extra_cache=extra_key)
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(control=args.draw, reproduced=out["reproduced"], missed=len(misses))), flush=True)
    if misses and getattr(args, "void_prefix", None) and not args.smoke:
        store = open_store(args.store)
        key = f"{args.void_prefix.rstrip('/')}/draw{args.draw}-{code_digest()}.json"
        if not store.exists(key):
            store.put(key, json.dumps(out, indent=1, sort_keys=True).encode())
    return 0 if not misses else 3


def run_smoke_check(args) -> int:
    """Per pod, before anything else: a10's stored D20 composition reproduced by this read's engine (``compose_at`` at the official frames
    in place of ``stacked_read.compose_one``): plan, motion row and the blank's likelihood, with this read's store."""
    import types
    store = open_store(args.store)
    real_store, real_compose = S.open_store, S.compose_one

    def compose_one(b, res, states, text, words, groups, rows, *, margin, cap, sample_id):
        if cap is not None or any(g is not None for g in groups):
            raise SystemExit("the reproduction check composes the official form only")
        return TV.compose_at(b, res, states, words, TV.official_frames(b, text), margin=margin, sample_id=sample_id)
    try:
        S.open_store, S.compose_one = (lambda spec: store), compose_one
        return S.run_smoke_check(types.SimpleNamespace(store=args.store, output_file=args.output_file, device=args.device))
    finally:
        S.open_store, S.compose_one = real_store, real_compose


# ---- the verdict -----------------------------------------------------------------------------------------------------------------

def values(shards: dict, form: str, field: str, idx) -> np.ndarray:
    """(draws, sentences of ``idx``) of one per-sentence field of a form; ``margin`` (own minus the blank at the form's own length),
    ``specific`` (own minus deranged) and ``spotting`` (own-word recall minus next-sentence recall) are derived."""
    rows = []
    for k in DRAWS:
        vals = []
        for i in idx:
            x = shards[k]["rows"][i]["forms"][form]
            if field == "margin":
                v = None if x.get("own") is None or x.get("blank_own") is None else x["own"] - x["blank_own"]
            elif field == "specific":
                v = None if x.get("own") is None or x.get("deranged") is None else x["own"] - x["deranged"]
            elif field == "spotting":
                v = None if x.get("recall") is None or x.get("recall_mismatched") is None else x["recall"] - x["recall_mismatched"]
            else:
                v = x.get(field)
            vals.append(np.nan if v is None else float(v))
        rows.append(vals)
    return np.asarray(rows, float)


def wrist_means(shards: dict, form: str, idx) -> dict:
    """{rate: {side: the mean over draws of each draw's mean over the sentences of ``idx``}} of a form's six span readings."""
    import round15_compose_eval as CE
    out = {}
    for rate in CE.SPAN_RATES:
        out[rate] = {}
        for side in CE.SPAN_SIDES:
            Mx = np.array([[np.nan if (shards[k]["rows"][i]["forms"][form]["wrist"].get(rate) or {}).get(side) is None
                            else shards[k]["rows"][i]["forms"][form]["wrist"][rate][side] for i in idx] for k in DRAWS], float)
            out[rate][side] = float(np.nanmean(np.nanmean(Mx, 1)))
    return out


def resamples_of(records: list[dict], idx, boot: int):
    return M.resamples(len(DRAWS), [records[i]["video"] for i in idx], boot)


def length_read(shards: dict, idx) -> dict:
    """Text only (the same every draw), on the sentences ``idx``: each form's mean frames and density, its frames over the official frames
    (median, 95th and 99th percentiles, max) and its share over ``LONG_RATIO`` x the official frames."""
    rows = [shards[DRAWS[0]]["rows"][i] for i in idx]
    out = {}
    for f in FORMS:
        fr = np.array([r["forms"][f]["frames"] for r in rows], float)
        ratio = fr / np.array([r["official_frames"] for r in rows], float)
        d = np.array([TVL.density(len(r["forms"][f]["words"]), r["forms"][f]["frames"]) for r in rows])
        out[f] = dict(frames_mean=round(float(fr.mean()), 2), density_mean=round(float(d.mean()), 4),
                      ratio=dict(median=round(float(np.median(ratio)), 4), p95=round(float(np.percentile(ratio, 95)), 4),
                                 p99=round(float(np.percentile(ratio, 99)), 4), max=round(float(ratio.max()), 4)),
                      long_share=round(float(np.mean(ratio > LONG_RATIO)), 4))
    return out


def length_guard(shards: dict, natural) -> dict:
    """The length guard (natural set): T*'s share of sentences over ``LONG_RATIO`` x the official frames at most ``LONG_SHARE_MAX`` and at
    most RC0's."""
    rows = [shards[DRAWS[0]]["rows"][i] for i in natural]
    share = {f: float(np.mean([r["forms"][f]["frames"] > LONG_RATIO * r["official_frames"] for r in rows])) for f in (ARM, BASE)}
    return dict(arm=round(share[ARM], 4), base=round(share[BASE], 4), limit=LONG_SHARE_MAX,
                passes=bool(share[ARM] <= LONG_SHARE_MAX and share[ARM] <= share[BASE]))


def compare(shards: dict, records: list[dict], arm: str, base: str, idx, *, boot: int, report_only: bool) -> dict:
    """One arm against one base on the sentences ``idx``, paired per draw and sentence; every bound the two-way bootstrap over the draws and
    those sentences' videos (one set of resamples for every condition)."""
    rs = resamples_of(records, idx, boot)

    def diff(field, level=ALPHA):
        return M.twoway(values(shards, arm, field, idx) - values(shards, base, field, idx), rs, level=level)
    lik = diff("margin")
    spec = diff("specific")
    spot = diff("spotting")
    hyps = {f: [[shards[k]["rows"][i]["forms"][f]["hypothesis"] for i in idx] for k in DRAWS] for f in (arm, base)}
    bleu = M.twoway_bleu(hyps[arm], hyps[base], [records[i]["text"] for i in idx], rs, level=ALPHA)
    wrist = S.wrist_floor(wrist_means(shards, base, idx), wrist_means(shards, arm, idx))
    checks = dict(non_inferior=bool(lik["lower_adjusted"] > -NI_MARGIN), bleu_guard=bool(bleu["lower_adjusted"] > -BLEU_MARGIN),
                  spotting_guard=bool(spot["ci95"][0] > SPOT_FLOOR), sentence_specific=bool(spec["lower_adjusted"] > -SPECIFIC_MARGIN),
                  wrist_floor=wrist["passes"])
    return dict(arm=arm, base=base, units="draws and videos", sentences=len(idx), checks=checks, passes=all(checks.values()),
                superior=bool(all(checks.values()) and lik["lower_adjusted"] > 0.), likelihood_margin=lik, sentence_specific=spec,
                spotting=spot, bleu=bleu, wrist=wrist, raw_own=diff("own"), raw_blank=diff("blank_own"), report_only=report_only)


def margin_only(shards: dict, records: list[dict], arm: str, base: str, idx, *, boot: int) -> dict:
    """The likelihood margin over each form's own blank, arm against base on ``idx``, with the raw own and blank differences."""
    if not idx:
        return dict(arm=arm, base=base, sentences=0)
    rs = resamples_of(records, idx, boot)

    def diff(field):
        return M.twoway(values(shards, arm, field, idx) - values(shards, base, field, idx), rs, level=ALPHA)
    return dict(arm=arm, base=base, sentences=len(idx), likelihood_margin=diff("margin"), raw_own=diff("own"), raw_blank=diff("blank_own"))


def strata(shards: dict) -> dict:
    """{name: sentence indices}: natural, changed subset (every changed-stratum sentence and every natural sentence whose T* frames are not
    RC0's), capped (the capped stratum), cap_binds (every sentence of any stratum where the cap binds). Text only, the same every draw."""
    rows = shards[DRAWS[0]]["rows"]
    fr = lambda r, f: r["forms"][f]["frames"]   # noqa: E731
    return dict(natural=[i for i, r in enumerate(rows) if r["stratum"] == "natural"],
                changed=[i for i, r in enumerate(rows) if r["stratum"] == "changed" or (r["stratum"] == "natural" and fr(r, ARM) != fr(r, BASE))],
                capped=[i for i, r in enumerate(rows) if r["stratum"] == "capped"],
                cap_binds=[i for i, r in enumerate(rows) if fr(r, CAP_ONLY) != fr(r, BASE)])


def void_reasons(plan: dict, shards: dict, controls: dict, records: list[dict], *, entries_sha256: str | None = None,
                 extra_sha256: str | None = None, extra_keys: dict | None = None) -> list[str]:
    """Why the stored draws cannot be read together: a control that did not hold; a smoke; another plan; not the sets' sentences in order
    or strata; another entries list than the stored one; an extra cache built from another list than the stored one or not the draw's
    accepted one; any form's frames or blank likelihoods differing between draws (another environment)."""
    signs, kinds = [r["id"] for r in records], [r["stratum"] for r in records]
    wrong, first = [], None
    for k in sorted(shards):
        c, sh = controls.get(k) or {}, shards[k]
        if c.get("reproduced") is not True:
            wrong.append(f"draw {k}: its control did not hold")
        if c.get("smoke") or sh.get("smoke"):
            wrong.append(f"draw {k}: a smoke's read")
        if c.get("plan_sha256") != plan.get("_sha256") or sh.get("plan_sha256") != plan.get("_sha256"):
            wrong.append(f"draw {k}: read under another plan")
        if [r["id"] for r in sh["rows"]] != signs or [r.get("stratum") for r in sh["rows"]] != kinds:
            wrong.append(f"draw {k}: not the fresh sets in their order")
            continue
        if entries_sha256 is not None and sh.get("entries_sha256") != entries_sha256:
            wrong.append(f"draw {k}: read from another entries list than the stored inputs/entries.json")
        if extra_sha256 is not None and ((sh.get("caches") or {}).get("extra") or {}).get("entries_file") != extra_sha256:
            wrong.append(f"draw {k}: its extra cache was built from another list than the stored inputs/extra.json")
        if extra_keys is not None and (((sh.get("caches") or {}).get("extra") or {}).get("key") != extra_keys.get(k)
                                       or c.get("extra_cache") != extra_keys.get(k)):
            wrong.append(f"draw {k}: its extra cache is not the draw's accepted (lowest-n complete) one")
        frames = [[r["forms"][f]["frames"] for f in FORMS] + [r.get("official_frames")] for r in sh["rows"]]
        blank = [[r["forms"][f]["blank_own"] for f in FORMS] for r in sh["rows"]]
        if first is None:
            first = (k, blank, frames)
        else:
            if frames != first[2]:
                wrong.append(f"draw {k}: the forms' lengths differ from draw {first[0]}'s")
            if any(abs(a - b) > LIKELIHOOD_TOLERANCE for x, y in zip(blank, first[1]) for a, b in zip(x, y)):
                wrong.append(f"draw {k}: the blank's likelihoods differ from draw {first[0]}'s (another environment)")
    return wrong


def verdict(plan: dict, shards: dict, controls: dict, records: list[dict], set_counts: dict, *, declared: str, boot: int = BOOT,
            entries_sha256: str | None = None, extra_sha256: str | None = None, extra_keys: dict | None = None) -> dict:
    """The rule's verdict (section 5 of reports/timing_floor_cap_rule.md). ``records``: the natural set, the changed stratum, the capped
    stratum, each with its ``stratum``. Refused: controls under another rule, draws read by more than one code or by other code than this, a
    draw missing, the sets not their declared sizes. Void (written, nothing adopted): a control miss, a smoke, another plan, set, entries list
    or extra list, an environment difference. The primary and its guards read the natural set; the changed-subset guard every sentence T*
    changes in the natural set and the changed stratum; the capped stratum is report only."""
    present = [k for k in DRAWS if k in shards and k in controls]
    other_rule = [k for k in present if controls[k].get("rule_sha256") != declared]
    if other_rule:
        raise SystemExit(f"draw {other_rule[0]}: its control names rule {controls[other_rule[0]].get('rule_sha256')}, not the declared {declared}")
    digests = {controls[k].get("code_digest") for k in present}
    if present and digests != {code_digest()}:
        raise SystemExit(f"the draws were read by code {sorted(map(str, digests))}, not this code {code_digest()}")
    out = dict(kind=f"{PROBE}-verdict", forms=list(FORMS), decision=list(DECISION), candidate="RC0's words at T* (V_t capped, then floored)",
               draws=list(DRAWS), draws_read=present, sentences=len(records), code_digest=code_digest(), note=NOT_DECIDED, set_counts=set_counts,
               plan_sha256=plan.get("_sha256"),
               rule=dict(sha256=rule_sha256(), declared_sha256=declared, declared_utc=declared_time(), ni_margin=NI_MARGIN,
                         changed_margin=CHANGED_MARGIN, specific_margin=SPECIFIC_MARGIN, bleu_margin=BLEU_MARGIN, spotting_floor=SPOT_FLOOR,
                         long_ratio=LONG_RATIO, long_share_max=LONG_SHARE_MAX, blank_excess=BLANK_EXCESS, alpha_one_sided=ALPHA, bootstrap=boot, **rule_constants()))
    void = void_reasons(plan, {k: shards[k] for k in present}, controls, records, entries_sha256=entries_sha256, extra_sha256=extra_sha256,
                        extra_keys=extra_keys)
    missing = [k for k in DRAWS if k not in present]
    if void:
        return dict(out, void=True, void_reasons=void, missing_draws=missing, adopted=False,
                    outcome="void: T* is not adopted; RC0 keeps V_t; not retried")
    if missing:
        raise SystemExit(f"draws {missing[:5]} are not final: no verdict")
    idx = strata(shards)
    sizes = {s: sum(r["stratum"] == s for r in records) for s in STRATA}
    if sizes != {s: pin_of(s)[2] for s in STRATA}:
        raise SystemExit(f"strata of {sizes}, not the declared {({s: pin_of(s)[2] for s in STRATA})}")
    primary = compare(shards, records, *DECISION, idx["natural"], boot=boot, report_only=False)
    sub = margin_only(shards, records, *DECISION, idx["changed"], boot=boot)
    sub["passes"] = bool(sub["likelihood_margin"]["lower_adjusted"] > -CHANGED_MARGIN)
    long = length_guard(shards, idx["natural"])
    if not (long["passes"] and ((plan.get("preconditions") or {}).get("length") or {}).get("passes")):
        raise SystemExit("the length precondition does not hold on the plan or on the read's frames: the read should not have started")
    checks = dict(primary["checks"], changed_subset=sub["passes"])
    primary = dict(primary, checks=checks, passes=all(checks.values()), superior=bool(all(checks.values()) and
                                                                                     primary["likelihood_margin"]["lower_adjusted"] > 0.),
                   changed_subset=sub)
    lengthened = [i for i in idx["changed"] if shards[DRAWS[0]]["rows"][i]["forms"][ARM]["frames"] > shards[DRAWS[0]]["rows"][i]["forms"][BASE]["frames"]]
    shortened = [i for i in idx["changed"] if shards[DRAWS[0]]["rows"][i]["forms"][ARM]["frames"] < shards[DRAWS[0]]["rows"][i]["forms"][BASE]["frames"]]
    own, blank = sub["raw_own"]["difference"], sub["raw_blank"]["difference"]
    blank_reading = dict(own_drop=round(-own, 6), blank_drop=round(-blank, 6), excess=round(own - blank, 6), limit=BLANK_EXCESS,
                         rests_on_blank=bool(blank < 0 and own - blank > BLANK_EXCESS),   # the blank fell, and by more than own
                         floor_lengthened=margin_only(shards, records, *DECISION, lengthened, boot=boot),
                         cap_shortened=margin_only(shards, records, *DECISION, shortened, boot=boot))
    report = {"changed: B+F+Vt+floor against B+F+Vt (the floor alone)": margin_only(shards, records, FLOOR_ONLY, BASE, idx["changed"], boot=boot),
              "changed: B+F+Vt+cap against B+F+Vt (the cap alone)": margin_only(shards, records, CAP_ONLY, BASE, idx["changed"], boot=boot),
              "capped: B+F+Vt* against B+F+Vt": margin_only(shards, records, ARM, BASE, idx["capped"], boot=boot),
              "capped: B+F+Vt+cap against B+F+Vt (the cap alone)": margin_only(shards, records, CAP_ONLY, BASE, idx["capped"], boot=boot),
              "cap binds, every stratum: B+F+Vt+cap against B+F+Vt": margin_only(shards, records, CAP_ONLY, BASE, idx["cap_binds"], boot=boot),
              "natural: B+F+Vt+floor against B+F+Vt": compare(shards, records, FLOOR_ONLY, BASE, idx["natural"], boot=boot, report_only=True)}
    rs = resamples_of(records, idx["natural"], boot)
    levels = {f: M.twoway(values(shards, f, "margin", idx["natural"]), rs, level=ALPHA) for f in FORMS}
    adopted = primary["passes"]
    return dict(out, void=False, primary=primary, report_only=report, changed_subset_raw=blank_reading,
                preconditions_met_before_reading=dict(plan["preconditions"], length_on_the_read=long),
                lengths={s: length_read(shards, i) for s, i in idx.items() if i},
                subsets={s: len(i) for s, i in idx.items()},
                headline=dict(difference=primary["likelihood_margin"], forms=levels, superiority_claimed=primary["superior"]), adopted=adopted,
                estimand=("the pool-wide effect on fresh OpenASL captions (natural set); the changed-subset guard: the effect on captions T* "
                          "changes (natural and changed strata); the capped stratum: report only"),
                outcome=("B+F+Vt* passes: T* may replace V_t's timing in RC0 (non-inferior" + (", superior on the duration-matched margin"
                                                                                                  if primary["superior"] else "")
                         + ")" + ("; its non-inferiority rests partly on the blank reading worse at the longer length (on the changed subset raw "
                                  f"blank's drop exceeds raw own's by more than {BLANK_EXCESS} nats)" if blank_reading["rests_on_blank"] else "")
                         + "; a configuration that switches it on must cite this verdict" if adopted
                         else "B+F+Vt* fails: RC0 keeps V_t"))


def run_verdict(args) -> int:
    from tok_probes import write_report_once
    declared = check_declared(args.declared_sha)
    if args.bootstrap != BOOT:
        raise SystemExit(f"--bootstrap {args.bootstrap}: a declared verdict reads the rule's {BOOT} resamples")
    store = open_store(args.store)
    base = args.prefix.rstrip("/") + "/"
    if store.exists(f"{base}verdict.json"):
        raise SystemExit("the verdict stands (write-once)")
    plan_raw = store.get(f"{base}inputs/plan.json")
    if plan_raw != json.dumps(make_plan(store), indent=1, sort_keys=True, default=float).encode():
        raise SystemExit("the stored plan is not the plan this code makes now")
    plan = dict(json.loads(plan_raw), _sha256=hashlib.sha256(plan_raw).hexdigest())
    records = load_records(store)
    counts = {s: json.loads(G.pinned(store, pin_of(s)[:2]))["counts"] for s in STRATA}
    entries_sha = hashlib.sha256(store.get(f"{base}inputs/entries.json")).hexdigest()
    extra_sha = hashlib.sha256(store.get(f"{base}inputs/extra.json")).hexdigest()
    shards, controls = {}, {}
    for k in DRAWS:
        folder = f"{base}draws/draw{k}/"
        if not store.exists(folder + "control.json"):
            continue
        shards[k] = json.loads(store.get(f"{folder}run-draw{k}.json"))
        controls[k] = json.loads(store.get(folder + "control.json"))
    extra_keys = {k: TV.complete_extra(store, k, PREFIX) for k in DRAWS}
    out = dict(verdict(plan, shards, controls, records, counts, declared=declared, boot=args.bootstrap, entries_sha256=entries_sha,
                       extra_sha256=extra_sha, extra_keys=extra_keys), declared_rule_sha256=declared)
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(verdict="written", void=out["void"])), flush=True)          # no figure, no adoption
    return 2 if out["void"] else 0


# ---- power: the planning model from the timed read's stored verdict -----------------------------------------------------------

#: The timed read's "changed: B+F+t against B" (its stored verdict 09c0d858, 451 sentences x 32 draws): the official words at V_t's longer
#: frames (+1.2 s on average) against the official length, F on one side: a timing-only change, as T* against RC0 is. Its two-way SE 0.004053
#: and the SD of its 32 per-draw means 0.005046 give a sentence SD of 0.0840 (``timed_vocab_read.planning_figures``).
TIMING_PLANNING = dict(sentences=451, draws=32, se=.004053, per_draw_sd=.005046, difference=-.000824)


def planning_sd(p: dict = TIMING_PLANNING) -> dict:
    return TV.planning_figures(p, sentences=p["sentences"], draws=p["draws"])


def simulate(*, sentences: int, changed_share: float, changed: int, draws: int = len(DRAWS), truth: float = 0., inflate: float = 1.,
             reps: int = 1000, boot: int = 1000, seed: int = 0) -> dict:
    """Simulated reads decided as the verdict decides: the natural set (``sentences``, a ``changed_share`` of them changed by T*; an
    unchanged sentence's difference is exactly 0, its states being equal) and the changed subset (``changed`` sentences: the natural set's
    changed ones plus the stratum). Per changed sentence and draw D = truth + s_i + d_u: s_i with the planning sentence SD (``inflate`` times),
    20% shared by a video's sentences; d_u the planning per-draw SD, not shrunk. Videos as ``modality_read.planned_clusters`` (a third
    holding two sentences). Returns the primary's pass share (-``NI_MARGIN``), the changed guard's (-``CHANGED_MARGIN``), its level and SE."""
    fig = planning_sd()
    s_sd, d_sd = fig["sentence_sd"] * inflate, fig["draw_sd"]
    rng = np.random.default_rng(seed)
    nat_clusters = M.planned_clusters(sentences, int(round(sentences * .67)))
    ch_clusters = M.planned_clusters(changed, int(round(changed * .67)))
    n_ch = int(round(sentences * changed_share))
    hits = dict(p1=0, changed_guard=0, level=0)
    ses = []
    for k in range(reps):
        rs_n, rs_c = M.resamples(draws, nat_clusters, boot, seed=k), M.resamples(draws, ch_clusters, boot, seed=10 ** 6 + k)

        def matrix(clusters, mask):
            of = np.asarray(clusters)
            sv = rng.normal(0, np.sqrt(.2) * s_sd, of.max() + 1)[of] + rng.normal(0, np.sqrt(.8) * s_sd, len(of))
            D = truth + sv[None, :] + rng.normal(0, d_sd, draws)[:, None]
            return D * mask[None, :]
        nat = matrix(nat_clusters, (np.arange(sentences) < n_ch).astype(float))
        ch = matrix(ch_clusters, np.ones(changed))
        hits["p1"] += M.twoway(nat, rs_n, level=ALPHA)["lower_adjusted"] > -NI_MARGIN
        r = M.twoway(ch, rs_c, level=ALPHA)
        hits["changed_guard"] += r["lower_adjusted"] > -CHANGED_MARGIN
        hits["level"] += r["lower_adjusted"] > truth
        ses.append(r["se"])
    return dict({k: round(v / reps, 4) for k, v in hits.items()}, se=round(float(np.mean(ses)), 5), sentences=sentences,
                changed_share=changed_share, changed=changed, truth=truth, inflate=inflate, reps=reps, boot=boot, figures=fig)


def run_power(args) -> int:
    from tok_probes import write_report_once
    out = {}
    for n in [int(x) for x in args.changed.split(",")]:
        for infl in (1., 1.5, 2.):
            for truth in (0., -.02, -.03):
                key = f"changed{n}-x{infl:g}-truth{truth:g}"
                out[key] = simulate(sentences=SET_SENTENCES, changed_share=args.share, changed=n, truth=truth, inflate=infl, reps=args.reps,
                                    boot=args.boot)
                print(key, {x: out[key][x] for x in ("p1", "changed_guard", "level", "se")}, flush=True)
    write_report_once(Path(args.output_file), dict(kind=f"{PROBE}-power", level=ALPHA, margin=NI_MARGIN, changed_margin=CHANGED_MARGIN,
                                                   planning=TIMING_PLANNING, results=out))
    return 0


# ---- the derivation: How2Sign c02/c04 train text and ASLLRP train timings, no instrument ---------------------------------------

#: W5's density-speed fit (reports/timed_vocab_rule.md section 1): raw pooled wrist speed, shoulder widths per second, per entry per second.
W5_SLOPE = 1.236


def asllrp_ratios(prep_train, res: dict, b: dict) -> dict:
    """Per ASLLRP train occurrence of a vocabulary entry (``round15_stage2_fit.fit_model``'s ``prep['train']``, its timed signs): continuous
    seconds over the entry's sign-fitted span seconds ((end - start fraction) x its generated clip's seconds), by position in the utterance."""
    out = {"all": [], "first": [], "medial": [], "final": [], "single": []}
    for r in prep_train:
        timed = sorted((x for x in r["timed"] if x[2] is not None and x[3] is not None), key=lambda x: x[2])
        for k, (e, _, a, z) in enumerate(timed):
            if e is None or e not in res["vocab"]:
                continue
            f = b["fractions"]["entries"].get(e) or b["fractions"]["all"]
            span = (float(f[1]) - float(f[0])) * TFL.clip_frames(float(res["vocab"][e])) / TFL.FPS
            pos = "single" if len(timed) == 1 else "first" if k == 0 else "final" if k == len(timed) - 1 else "medial"
            out["all"].append((z - a) / span)
            out[pos].append((z - a) / span)
    q = lambda v: dict(n=len(v), **{f"p{p}": round(float(np.percentile(v, p)), 4) for p in (10, 25, 50, 75, 90)}) if v else dict(n=0)  # noqa: E731
    return {k: q(v) for k, v in out.items()}


def derivation(recs: list[dict], real: list[float | None], b: dict) -> dict:
    """Text-only figures on the train sentences: the cap's quantile (real over predicted seconds), and per rule (RC0's V_t, the cap alone,
    the floor alone, T*) the frames over the official frames, the share over 2x, the density against V_t and W5's predicted wrist effect."""
    f0 = np.array([r["official"]["frames"] for r in recs], float)
    changed_v = np.array([r["words"] != r["official"]["words"] for r in recs])
    ratio_real = np.array([s * TFL.FPS / f for s, f in zip(real, f0) if s])
    single = [r for r in recs if len(r["words"]) == 1]
    one = [s * TFL.FPS / r["cores"][0] for s, r in zip(real, recs) if s and len(r["words"]) == 1]
    out = dict(sentences=len(recs), v_changed=int(changed_v.sum()),
               single_sign=dict(sentences=len(single), floored=sum(r["frames"][FLOOR_ONLY] != r["frames"][BASE] for r in single),
                                real_over_core={f"p{p}": round(float(np.percentile(one, p)), 4) for p in (25, 50, 75)} if one else None),
               real_over_predicted={f"p{p}": round(float(np.percentile(ratio_real, p)), 4) for p in (50, 90, 95, 99)}, rules={})
    dens = lambda f: np.array([TVL.density(r["n"], r["frames"][f]) for r in recs])   # noqa: E731
    base = dens(BASE)
    for f in FORMS:
        fr = np.array([r["frames"][f] for r in recs], float)
        d = dens(f)
        ch = fr != np.array([r["frames"][BASE] for r in recs], float)
        out["rules"][f] = dict(changed_share=round(float(ch.mean()), 4), ratio_p95=round(float(np.percentile(fr / f0, 95)), 4),
                               ratio_p99=round(float(np.percentile(fr / f0, 99)), 4), ratio_max=round(float((fr / f0).max()), 4),
                               long_share=round(float(np.mean(fr > LONG_RATIO * f0)), 4),
                               long_share_v_changed=round(float(np.mean((fr > LONG_RATIO * f0)[changed_v])), 4),
                               density_mean=round(float(d.mean()), 4), density_vs_rc0=round(float((d - base).mean()), 4),
                               rising_share_vs_rc0=round(float(np.mean(d > base + 1e-9)), 4),
                               predicted_wrist_raw_pooled=round(W5_SLOPE * float((d - base).mean()), 4),
                               seconds_added_vs_rc0=round(float((fr - np.array([r["frames"][BASE] for r in recs])).mean() / TFL.FPS), 4),
                               seconds_added_where_changed=round(float((fr - np.array([r["frames"][BASE] for r in recs]))[ch].mean() / TFL.FPS), 4)
                               if ch.any() else 0.)
    return out


def run_derive(args) -> int:
    import round15_stage2_fit as fit
    from signtranslator.generation.compositional import ROUND15_CORPORA
    from tok_probes import write_report_once
    store = open_store(args.store)
    res = resources(store)
    b = S.bundle(store, res)
    check_bundle(b)
    model, prep = fit.fit_model(store, G.R10[0], G.R10[1], ROUND15_CORPORA)
    if model["sha256"] != S.MODEL_SHA:
        raise SystemExit("the stage-2 model is not the pinned one")
    texts, real = [], []
    for r in res["manifest"]["records"]:
        if r.get("corpus") == G.H2S and r.get("partition") == "train" and r.get("signer_component") in ("c02", "c04") and r.get("text"):
            texts.append(r["text"])
            real.append((r.get("continuous") or {}).get("seconds"))
    recs = [timing_record(t, res, b) for t in texts]
    out = dict(kind=f"{PROBE}-derivation", source="How2Sign train, signers c02 and c04 (text and real durations; no instrument); ASLLRP train timings",
               asllrp=asllrp_ratios(prep["train"], res, b), **derivation(recs, real, b), cap_ratio=TFL.CAP_RATIO, floor_fraction=TFL.FLOOR_FRACTION,
               model_sha256=model["sha256"], code_digest=code_digest())
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(derived=args.output_file, floor_fraction=out["asllrp"]["all"]["p50"], cap=out["real_over_predicted"]["p95"])), flush=True)
    return 0


# ---- the dry run: real R2, read-only, counts only -----------------------------------------------------------------------------

def run_dry_run(args) -> int:
    """The pool, the three strata, the entries and the plan's inputs from the real store, read-only: counts and text-only rule figures only
    (no text, no instrument)."""
    store = open_store(args.store)
    rows, counts = pool(store)
    res = resources(store)
    b = S.bundle(store, res)
    check_bundle(b)
    timing = timing_memo(res, b)
    natural, changed, capped, more = draw_strata(rows, timing)
    sets = {"natural": stratum_payload("natural", natural, counts), "changed": stratum_payload("changed", changed, more["changed"]),
            "capped": stratum_payload("capped", capped, more["capped"])}
    recs = {s: [dict(timing(r["raw-text"]), stratum=s) for r in rows_] for s, rows_ in (("natural", natural), ("changed", changed), ("capped", capped))}
    allrecs = recs["natural"] + recs["changed"] + recs["capped"]
    cached = cached_lists(store)
    held = set(cached["stacked"]) | set(cached["timed"])
    words = {w for r in allrecs for w in r["words"]}
    todo = read_plan(allrecs)
    nat = recs["natural"]
    dn = lambda f: float(np.mean([TVL.density(r["n"], r["frames"][f]) for r in nat]))   # noqa: E731
    out = dict(sets={s: dict(sha256=hashlib.sha256(set_bytes(p)).hexdigest(), sentences=p["sentences"], videos=p["videos"], counts=p["counts"])
                     for s, p in sets.items()},
               pool=counts, natural_changed=sum(star_changes(r) for r in nat), natural_cap_binds=sum(cap_binds(r) for r in nat),
               changed_subset=sum(star_changes(r) for r in nat) + len(changed),
               changed_stratum_cap_binds=sum(cap_binds(r) for r in recs["changed"]),
               natural_long_share={f: round(long_share(nat, f), 4) for f in FORMS},
               over_cap_by_floor={k: sum(r["frames"][ARM] > max(r["official"]["frames"], math.ceil(TFL.CAP_RATIO * r["official"]["frames"] - 1e-9))
                                         for r in v) for k, v in recs.items()},
               length_precondition=length_precondition(nat),
               natural_density={f: round(dn(f), 4) for f in FORMS},
               predicted_wrist_raw_pooled=round(W5_SLOPE * (dn(ARM) - dn(BASE)), 4),
               natural_empty=sum(1 for r in nat if not r["words"]),
               single_sign_floored={k: sum(len(r["words"]) == 1 and r["frames"][ARM] != r["frames"][BASE] for r in v) for k, v in recs.items()},
               single_sign={k: sum(len(r["words"]) == 1 for r in v) for k, v in recs.items()},
               entries=len(words), extra=len(words - held), reads_per_draw={f: len(v) for f, v in todo.items()},
               reads_total=sum(len(v) for v in todo.values()), timing_misses=sum(len(check_timing(r)) for r in allrecs),
               stacked_caches_complete=sum(store.exists(f"{S.PREFIX}/caches/draw{k}/index.json")
                                           and not TV.stacked_complete(json.loads(store.get(f"{S.PREFIX}/caches/draw{k}/index.json")), k)
                                           for k in DRAWS),
               timed_caches_pinned=sum(hashlib.sha256(store.get(timed_key(k))).hexdigest() == TIMED_CACHES[k] for k in DRAWS),
               rc0_sha256=G.canonical_sha256(rc0_config()))
    print(json.dumps(out, indent=1), flush=True)
    return 0


# ---- preflight, start markers, first read stands, uploads (the timed read's, for five pods) -------------------------------------

def draw_state(store, base: str) -> dict:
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


def check_rerun(store, prefix: str, pod: int, digest: str, place: dict, cause: str | None, out: Path, abandoned=(), recover=()) -> list[int]:
    """As the timed read's: nothing outside the kept folders; no void; a marker of this pod without its log refuses unless named abandoned
    (with 'pod <id>'); any earlier run needs a cause; a seen draw is recovered, never read again; every stored control by this code in this
    environment record. Returns the draws still to read."""
    import tok_rt_read as T
    base = prefix.rstrip("/") + "/"
    stray = [k for k in store.list(base) if k[len(base):].split("/", 1)[0] not in KEPT_FOLDERS]
    if stray:
        raise SystemExit(f"{stray[0]} stands outside {', '.join(f'{f}/' for f in KEPT_FOLDERS)}: a verdict or other file stands (write-once)")
    if store.list(f"{base}void/"):
        raise SystemExit("the read was voided: a rerun needs new code and a new declaration")
    mixed = [key for folder in ("draws/", "partial/") for key in store.list(f"{base}{folder}") if key.endswith("/control.json")
             and (T.body_of(store, key).get("code_digest") != digest or T.body_of(store, key).get("environment") != place)]
    if mixed:
        raise SystemExit(f"{mixed[0]}: a stored control.json was written by other code or in another environment record")
    if cause is not None and not cause.strip():
        raise SystemExit("--rerun-cause is blank")
    T.check_abandoned(abandoned, cause)
    markers = [m for m in T.started_markers(store, base) if TV.pod_of_run(m["run"]) == pod]
    running = [m["run"] for m in markers if not m["logged"] and m["run"] not in abandoned]
    if running:
        raise SystemExit(f"pod {pod}'s read started in run {running[0]} and that run has no log: it may still be running")
    state = draw_state(store, base)
    seen = sorted(k for k in PODS[pod] if state[k]["seen"] and not state[k]["final"])
    named = {}
    for source in recover:
        m = re.fullmatch(r"(?:partial/\d{8}T\d{6}Zp[0-4]/draw|draws/draw)(\d+)", source.strip("/"))
        k = int(m.group(1)) if m else None
        if k not in seen or source.strip("/") not in state[k]["seen"]:
            raise SystemExit(f"--recover {source}: not a seen, unfinished draw of pod {pod}")
        named[k] = source
    unnamed = [k for k in seen if k not in named]
    if unnamed:
        raise SystemExit(f"draw {unnamed[0]} was read under {state[unnamed[0]]['seen'][0]}: its first read stands; name it in RECOVER_DRAWS")
    earlier = [m["key"] for m in markers] + [k for k in T.declared_logs(store, base) if TV.pod_of_run(k.rsplit("/", 1)[1][:-len(".log")]) == pod]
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
                       tuple(args.abandoned_run or ()), tuple(args.recover or ()))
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
    pod = TV.pod_of_run(args.run)
    if pod is None:
        raise SystemExit(f"--run {args.run}: <UTC>p<pod>")
    rerun = Path(args.out_dir) / "rerun.json"
    known = set(json.loads(rerun.read_bytes()).get("earlier", [])) if rerun.exists() else set()
    key = f"{base}started/v1-{code_digest()}-{args.run}.json"
    others = [m["key"] for m in T.started_markers(store, base) if TV.pod_of_run(m["run"]) == pod and m["key"] not in known]
    if store.exists(key) or others:
        raise SystemExit(f"{key if store.exists(key) else others[0]}: another start of pod {pod}'s read")
    store.put(key, json.dumps(dict(kind=f"{PROBE}-started", pod=pod, run=args.run, code_digest=code_digest(), rule_sha256=rule_sha256(),
                                   environment=environment(), started_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
                              indent=1, sort_keys=True).encode())
    others = [m["key"] for m in T.started_markers(store, base) if TV.pod_of_run(m["run"]) == pod and m["key"] not in known and m["key"] != key]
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


def run_upload(args) -> int:
    store = open_store(args.store)
    keys = TV.ordered_uploads(Path(args.out_dir), args.prefix)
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
    """A seen draw's first read stands: only after the declared preflight that names it; its shard from the source; its control re-run on
    that shard if none stands; a resumed upload, control.json last. Nothing is read again."""
    from tok_probes import write_report_once
    import types
    rule = check_declared(args.declared_sha)
    pre = Path(args.preflight_file)
    if not pre.exists():
        raise SystemExit("recover-draw runs only after the declared preflight")
    body = json.loads(pre.read_bytes())
    if body.get("declared_rule_sha256") != rule or args.source.strip("/") not in [x.strip("/") for x in body.get("recover", [])]:
        raise SystemExit(f"the preflight did not clear {args.source} under the declared rule")
    store = open_store(args.store)
    base = args.prefix.rstrip("/") + "/"
    m = re.fullmatch(r"(?:partial/\d{8}T\d{6}Zp[0-4]/draw|draws/draw)(\d+)", args.source.strip("/"))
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
            if "/" in name or not (name.startswith("run-draw") or name == "control.json"):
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
        code = run_control(types.SimpleNamespace(store=args.store, plan=args.plan, entries=args.entries, draw=k, dir=str(out),
                                                 output_file=str(out / "control.json"), smoke=False, void_prefix=args.void_prefix))
    up = run_upload(types.SimpleNamespace(store=args.store, out_dir=str(out), prefix=f"{base}draws/draw{k}", partial=False, resume=True))
    return code or up


def run_upload_log(args) -> int:
    store = open_store(args.store)
    if store.exists(args.key):
        raise SystemExit(f"{args.key} exists (write-once)")
    store.put(args.key, Path(args.file).read_bytes())
    print(json.dumps(dict(log=args.key)), flush=True)
    return 0


def run_exists(args) -> int:
    return 0 if open_store(args.store).exists(args.key) else 1


def run_index_sha(args) -> int:
    print(hashlib.sha256(open_store(args.store).get(args.key)).hexdigest(), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    dv = sub.add_parser("derive")
    dv.add_argument("--output-file", required=True)
    s = sub.add_parser("sentence-set")
    s.add_argument("--output-file", required=True)
    dr = sub.add_parser("dry-run")
    i = sub.add_parser("inputs")
    i.add_argument("--expect-gpu")
    i.add_argument("--set-file", required=True)
    i.add_argument("--upload-set", action="store_true")
    e = sub.add_parser("entries")
    e.add_argument("--output-file", required=True)
    e.add_argument("--extra-file", required=True)
    e.add_argument("--smoke", action="store_true")
    e.add_argument("--store-key")
    e.add_argument("--extra-key")
    pl = sub.add_parser("plan")
    pl.add_argument("--output-file", required=True)
    pl.add_argument("--smoke", action="store_true")
    pl.add_argument("--store-key")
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
    rd.add_argument("--extra-cache-key", required=True)
    rd.add_argument("--extra-cache-sha256", required=True)
    rd.add_argument("--output-dir", required=True)
    rd.add_argument("--device", default="cuda")
    rd.add_argument("--smoke", action="store_true")
    c = sub.add_parser("control")
    c.add_argument("--draw", type=int, required=True)
    c.add_argument("--plan", required=True)
    c.add_argument("--entries", required=True)
    c.add_argument("--dir", required=True)
    c.add_argument("--output-file", required=True)
    c.add_argument("--smoke", action="store_true")
    c.add_argument("--void-prefix")
    sc = sub.add_parser("smoke-check")
    sc.add_argument("--output-file", required=True)
    sc.add_argument("--device", default="cuda")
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
    r.add_argument("--entries", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--declared-sha", required=True)
    r.add_argument("--preflight-file", required=True)
    r.add_argument("--void-prefix")
    v = sub.add_parser("verdict")
    v.add_argument("--prefix", required=True)
    v.add_argument("--declared-sha", required=True)
    v.add_argument("--output-file", required=True)
    v.add_argument("--bootstrap", type=int, default=BOOT)
    pw = sub.add_parser("power", help="the planning model's simulated level and power (rule section 6); no store")
    pw.add_argument("--changed", default="300,450,600")
    pw.add_argument("--share", type=float, default=.2)
    pw.add_argument("--reps", type=int, default=1000)
    pw.add_argument("--boot", type=int, default=1000)
    pw.add_argument("--output-file", required=True)
    ot = sub.add_parser("others")
    ot.add_argument("--prefix", required=True)
    ot.add_argument("--run", required=True)
    log = sub.add_parser("upload-log")
    log.add_argument("--file", required=True)
    log.add_argument("--key", required=True)
    ex = sub.add_parser("exists")
    ex.add_argument("--key", required=True)
    ix = sub.add_parser("index-sha")
    ix.add_argument("--key", required=True)
    xp = sub.add_parser("extra-prefix", help="the draw's extra-cache folder (caches/draw<K>/ or a retry folder)")
    xp.add_argument("--draw", type=int, required=True)
    for q in (dv, s, dr, i, e, pl, pre, st, rd, c, sc, u, r, v, ot, log, ex, ix, xp):
        q.add_argument("--store", default="r2")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return {"derive": run_derive, "sentence-set": run_sentence_set, "dry-run": run_dry_run, "inputs": run_inputs, "entries": run_entries,
            "plan": run_plan, "preflight": run_preflight, "start": run_start, "run-draw": run_draw, "control": run_control,
            "smoke-check": run_smoke_check, "upload": run_upload, "recover-draw": run_recover_draw, "verdict": run_verdict, "power": run_power,
            "others": run_others, "upload-log": run_upload_log, "exists": run_exists, "index-sha": run_index_sha,
            "extra-prefix": run_extra_prefix}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
