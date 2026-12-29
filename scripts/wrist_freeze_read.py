"""Left-margin freeze read (rule: ``reports/wrist_freeze_rule.md``): does RC0 v5 with the left-margin freeze FL0.1 keep instrument v1's
likelihood margin (non-inferiority) and every guard while lowering the pooled and left wrist speed, on fresh DailyMoth captions?

Two stages, declared together:
- **Stage A** (``--stage A``): ``dm70-fresh-v1-dev`` (927 captions, 48 episodes), draws 221-228; forms R+P+L (RC0 v5) and FL0.1; a
  mechanical go / no-go on point estimates. Nothing is adopted.
- **Stage B** (``--stage B``): ``dm70-fresh-v1-test`` (2,000 captions, 230 episodes) and the FLEURS stratum, the held fresh baseline
  (``scripts/fresh_baseline_read.py``) embedded: R+P, R+P+L, official, FL0.1 on the baseline's draws 201-216 (201-215 when the smoke's
  measured rate says the busiest pod would pass its budget: ``draws-decision``), the one-time real and blank reference, the baseline's
  report-only section; the decision FL0.1 against R+P+L. **Refused until stage A's stored verdict says go**: before that its store
  opens no key of the fresh sets.

The engine is the fresh baseline's (itself the meaning pack read's), rebound here as the baseline rebinds the meaning pack read
(``bound()`` restores every name on exit). FL0.1 is composed by ``scripts/wrist_comp/engine.compose_variant`` with
``{"freeze": {"left": 0.1}}`` on exactly R+P+L's words, plan and frames; its state is reused only under a key that holds the variant
(``wrist_composition.variant_key``), so it is never R+P+L's state, and each draw's control checks that FL0.1's state differs from R+P+L's
exactly where the freeze holds a frame (review B2).

    python scripts/wrist_freeze_read.py --stage A|B dry-run                         real R2, read-only, counts only: no instrument
    python scripts/wrist_freeze_read.py --stage A|B inputs | entries | plan | preflight | start | run-draw | control | smoke-check |
        upload | recover-draw | others | upload-log | exists | index-sha | extra-prefix        the engine's steps, on this stage
    python scripts/wrist_freeze_read.py --stage B draws-decision --smoke-shard F --seconds S       once, from a smoke's run-draw
    python scripts/wrist_freeze_read.py --stage B stage-a-go                        exit 0 only if stage A's stored verdict says go
    python scripts/wrist_freeze_read.py --stage B reference-start | run-reference   the baseline's one-time reference
    python scripts/wrist_freeze_read.py --stage A|B verdict --declared-sha SHA --output-file W/verdict/verdict.json
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "wrist_comp")]

import fresh_baseline_read as FB  # noqa: E402   (imports the meaning pack read and the lexical-miss reads first)
import dm70_fresh_set as F  # noqa: E402
import lexical_miss_confirm_read as LC  # noqa: E402
import lexical_miss_read as X  # noqa: E402
import meaning_pack_read as MPR  # noqa: E402
import modality_read as M  # noqa: E402
import stacked_read as S  # noqa: E402
import w5_variant_verdict as W5  # noqa: E402
import engine as ENG  # noqa: E402
import stage_guard as SG  # noqa: E402

PROBE = "wrist-freeze-read"
JOB_FILE = "runpod/fleet/wrist_freeze.sh"
RULE = ROOT / "reports" / "wrist_freeze_rule.md"
R20 = X.R20
ROOT_PREFIX = SG.PREFIX
PREFIXES = {"A": f"{ROOT_PREFIX}/stage-a", "B": f"{ROOT_PREFIX}/stage-b"}
EXTRA_FILES = FB.EXTRA_FILES + (JOB_FILE, "reports/wrist_freeze_rule.md", "scripts/wrist_comp/engine.py", "scripts/wrist_comp/stage_guard.py",
                                "scripts/fresh_baseline_read.py", "runpod/fleet/fresh_baseline.sh")
STAGES = ("A", "B")
# ---- forms -------------------------------------------------------------------------------------------------------------------
V4, V5, OFFICIAL = FB.V4, FB.V5, FB.OFFICIAL
FREEZE = "R+P+L+FL0.1"
VARIANT = {"freeze": {"left": 0.1}}
FB_FORMS = FB.FORMS                                     # the baseline's composed forms, as its own functions read them
FORMS_OF = {"A": (V5, FREEZE), "B": FB_FORMS + (FREEZE,)}
DECISION = (FREEZE, V5)
# ---- sets --------------------------------------------------------------------------------------------------------------------
N_DEV = 927                                             # the dev pool as built (declared set rule; the dry run counts it)
SETS_OF = {"A": {"natural": (F.FINAL_SETS["dm70-fresh-v1-dev"][0], F.FINAL_SETS["dm70-fresh-v1-dev"][1], N_DEV)}, "B": dict(FB.SETS)}
STRATA_OF = {"A": ("natural",), "B": FB.STRATA}
# ---- draws and pods ----------------------------------------------------------------------------------------------------------
DRAWS_A = SG.STAGE_A_DRAWS                              # 221-228
DRAWS_B = SG.STAGE_B_DRAWS                              # 201-216, the held baseline's
FALLBACK_DRAWS_B = DRAWS_B[:15]                         # 201-215
SMOKE_DRAW = {"A": DRAWS_A[0], "B": DRAWS_B[0]}
PODS_N = 5
BUDGET_HOURS = 30.
FALLBACK_ABOVE_HOURS = 29.5                             # the smoke's projection of the busiest pod above this: 15 draws
#: stage B per draw, from the dry run (text only, committed): reads (the baseline's 5,949 and FL0.1 on every caption) and the extra cache
STAGE_B_READS_PER_DRAW = 5949 + 2450
STAGE_B_EXTRA_ENTRIES = 290
CACHE_SAMPLES_PER_HOUR, CACHE_N, SMOKE_HOURS = FB.CACHE_SAMPLES_PER_HOUR, FB.CACHE_N, FB.SMOKE_HOURS
# ---- the rule's bars -----------------------------------------------------------------------------------------------------------
NI_MARGIN = .015
SPECIFIC_MARGIN = .015
BLEU_MARGIN = .50
SPOT_FLOOR = -.02
WRIST_DELTA = dict(LC.WRIST_MARGIN)                     # 2.5% of the span's width: pooled .01716, left .01763, right .02031
AIM_SIDES = ("pooled", "left")
BOOT = FB.BOOT
ALPHA = FB.ALPHA
STAGE_A_VERDICT_KEY = f"{PREFIXES['A']}/verdict.json"
DRAWS_DECISION_KEY = f"{PREFIXES['B']}/inputs/draws.json"

STAGE: str | None = None
_STAGE_A_GO = False
_DRAWS_B_DECIDED: tuple | None = None
_FB_ALLOWED = FB.allowed
_FB_TIMING_RECORD = FB.timing_record
_FB_CHECK_TIMING = FB.check_timing
_FB_TEXT_REPORT = FB.text_report
_FB_RULE_CONSTANTS = FB.rule_constants
_FB_COPY_SOURCE = FB.copy_source
_MPR_COMPOSE_AT = MPR.compose_at
_MPR_CONTROL_ROWS = MPR.control_rows
_MPR_MAKE_PLAN = MPR.make_plan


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


def check_declared(sha: str | None, *, rule: Path | None = None) -> str:
    import tok_rt_read as T
    if not sha:
        raise SystemExit("no declared rule: set WF_DECLARED to the SHA-256 of reports/wrist_freeze_rule.md")
    return T.check_declared(sha, rule=rule or RULE)


def declared_time(rule: Path | None = None) -> str | None:
    m = MPR.DECLARED_LINE.search((rule or RULE).read_text()[:4000])
    return f"{m.group(1)} UTC" if m else None


# ---- the stage -------------------------------------------------------------------------------------------------------------------

def stage_a_verdict_go(raw: bytes | None, *, declared: str | None = None, digest: str | None = None) -> tuple[bool, str]:
    """(go, why) of stage A's stored verdict bytes: of this read's kind, stage A, not void, outcome go, under the declared rule and code
    when given."""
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


def draws_b() -> tuple:
    return _DRAWS_B_DECIDED if _DRAWS_B_DECIDED is not None else DRAWS_B


def configure(stage: str, inner=None) -> None:
    """Set the stage. Stage B reads, from the raw store, stage A's verdict (its fresh-set keys open only if it says go) and the stored
    draws decision (16 draws until one is stored)."""
    global STAGE, _STAGE_A_GO, _DRAWS_B_DECIDED
    if stage not in STAGES:
        raise SystemExit(f"--stage must be one of {STAGES}")
    STAGE, _STAGE_A_GO, _DRAWS_B_DECIDED = stage, False, None
    if stage == "B" and inner is not None:
        raw = inner.get(STAGE_A_VERDICT_KEY) if inner.exists(STAGE_A_VERDICT_KEY) else None
        _STAGE_A_GO = stage_a_verdict_go(raw)[0]
        if inner.exists(DRAWS_DECISION_KEY):
            _DRAWS_B_DECIDED = tuple(json.loads(inner.get(DRAWS_DECISION_KEY))["draws"])


def stage_draws() -> tuple:
    return DRAWS_A if STAGE == "A" else draws_b()


def allowed(key: str, names: frozenset | None = None, mode: str = "read") -> bool:
    """Stage A: of the fresh-set prefix only the dev set and its clips' states and reports (``stage_guard``, mode A), never the test set
    or FLEURS; stage B: the fresh baseline's guard (which refuses the dev set), and the fresh-set prefix only once stage A's stored verdict
    says go. Both: this read's whole prefix (stage B reads stage A's verdict), and everything else as the baseline allows."""
    if key.startswith(f"{ROOT_PREFIX}/"):
        return True
    if key.startswith(f"{F.OUT_PREFIX}/"):
        if STAGE == "A":
            return SG.allowed(key, "A", names=names)
        if not _STAGE_A_GO:
            return False
    return _FB_ALLOWED(key, names, mode)


# ---- forms ---------------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def native():
    """The baseline's own forms for the baseline's functions (its timing record, timing check, text report and coverage)."""
    with FB.swapped(FB, FORMS=FB_FORMS):
        yield


def timing_record(text: str, res: dict, b: dict, timing: str) -> dict:
    """The baseline's record (R+P, R+P+L, official) and FL0.1: exactly R+P+L's words, groups, weights, cores and frames (text only)."""
    with native():
        rec = _FB_TIMING_RECORD(text, res, b, timing)
    forms = dict(rec["forms"])
    forms[FREEZE] = dict(forms[V5])
    return dict(rec, forms=forms)


FREEZE_FIELDS = ("words", "groups", "weights", "cores", "frames", "vt_frames", "n", "w")


def check_timing(rec: dict) -> list[str]:
    """The baseline's timing check on its forms, and FL0.1 equal to R+P+L in every timing field."""
    forms = rec.get("forms") or {}
    if FREEZE not in forms or V5 not in forms:
        return ["FL0.1 or R+P+L missing"]
    out = [f"FL0.1: {k} is not R+P+L's" for k in FREEZE_FIELDS if forms[FREEZE].get(k) != forms[V5].get(k)]
    with native():
        out += _FB_CHECK_TIMING(dict(rec, forms={f: forms[f] for f in FB_FORMS}))
    return out


def text_report(natural: list[dict], changed: list[dict]) -> dict:
    with native():
        return _FB_TEXT_REPORT(natural, changed)


def copy_source(s: dict, form: str) -> str | None:
    """FL0.1 is always read, never a copy; the other forms as the baseline copies them (R+P+L from R+P where equal, stage B only)."""
    if form == FREEZE:
        return None
    if STAGE == "A":
        return None
    return _FB_COPY_SOURCE(s, form)


def rule_constants() -> dict:
    return dict(_FB_RULE_CONSTANTS(), probe=PROBE, stage=STAGE, forms=list(FORMS_OF[STAGE]), freeze=FREEZE, variant=VARIANT,
                decision=list(DECISION), draws=list(stage_draws()), ni_margin=NI_MARGIN, specific_margin=SPECIFIC_MARGIN,
                bleu_margin=BLEU_MARGIN, spot_floor=SPOT_FLOOR, wrist_delta=WRIST_DELTA, aim_sides=list(AIM_SIDES),
                sets={s: SETS_OF[STAGE][s][1] for s in STRATA_OF[STAGE]})


def compose_forms(b: dict, res: dict, states: dict, sentences: list[dict], plan: dict, template) -> tuple[dict, dict]:
    """Each form's words at its recorded frames: R+P, R+P+L and official as the baseline composes them (``meaning_pack_read.compose_at``;
    the finger filter on all but the official form); FL0.1 by ``engine.compose_variant`` with the freeze, then the finger filter. A state
    is reused only under (words, groups, frames, variant, filter). Each composed form's record carries its pre-filter state digest; FL0.1's
    its frozen margin frames, so the control can tell a copy from a freeze."""
    from signtranslator.generation import wrist_composition as WC
    from signtranslator.generation.composition_v2 import finger_filter_state
    margin = float(plan["base_options"][plan["base_options"].index("--core-margin") + 1])
    hz, order = plan["finger"]
    forms_ = FORMS_OF[STAGE]
    out, rec = {f: [] for f in forms_}, {f: [] for f in forms_}
    for i, s in enumerate(sentences):
        done = {}
        sid = f"round15-eval-{S.VARIANT}@predicted:{i}"
        for f in forms_:
            x = s["forms"][f]
            filtered = f != OFFICIAL
            variant = VARIANT if f == FREEZE else None
            key = (WC.variant_key(x["words"], x["groups"], x["frames"], variant), filtered)
            if key not in done:
                if x["words"] and variant:
                    st, vr = ENG.compose_variant(b, res, states, x["words"], x["groups"], x["frames"], variant, margin=margin, sample_id=sid)
                    fp = dict(frames=vr["frames"], fit=vr["fit"], cores=vr["cores"], windows=vr["window_frames"],
                              frozen_frames=int(vr.get("frozen_frames", 0)))
                elif x["words"]:
                    st, fp = _MPR_COMPOSE_AT(b, res, states, x["words"], x["groups"], x["frames"], margin=margin, sample_id=sid)
                    fp = dict(fp)
                else:
                    st, fp = S.blank_of(template, x["frames"]), dict(frames=x["frames"], fit="empty", cores=[], windows=[])
                    if variant:
                        fp["frozen_frames"] = 0
                fp["state_sha256"] = WC.state_digest(st)
                if filtered and x["words"]:
                    st = finger_filter_state(st, hz, order=order)
                done[key] = (st, fp)
            st, fp = done[key]
            out[f].append(st)
            rec[f].append(dict(fp, words=list(x["words"]), groups=list(x["groups"]), empty=not x["words"], filtered=filtered,
                               variant=variant))
    return out, rec


def control_rows(shard: dict, plan: dict, entries: dict, *, draw: int, smoke: bool = False, extra_key: str | None = None) -> list[str]:
    """The engine's control, and per caption: FL0.1 read, never copied; its state R+P+L's exactly when the freeze held no frame, and not
    R+P+L's whenever it held one."""
    misses = _MPR_CONTROL_ROWS(shard, plan, entries, draw=draw, smoke=smoke, extra_key=extra_key)
    for row in shard.get("rows") or []:
        forms = row.get("forms") or {}
        x, v = forms.get(FREEZE) or {}, forms.get(V5) or {}
        if x.get("copied_from") is not None:
            misses.append(f"{row.get('id')}: FL0.1 is a copy")
        if x.get("variant") != VARIANT:
            misses.append(f"{row.get('id')}: FL0.1 was not composed with the freeze")
        same = x.get("state_sha256") is not None and x.get("state_sha256") == v.get("state_sha256")
        held = int(x.get("frozen_frames") or 0)
        if same and held:
            misses.append(f"{row.get('id')}: FL0.1's state is R+P+L's although the freeze held {held} frames")
        if not same and not held and x.get("words"):
            misses.append(f"{row.get('id')}: FL0.1's state differs from R+P+L's although the freeze held no frame")
    return misses


def make_plan(store, *, smoke: bool = False) -> dict:
    """The engine's plan, with the stage, the variant and (stage B) the stored draws decision; stage B's declared plan refuses until the
    draws decision is stored."""
    if STAGE == "B" and not smoke and _DRAWS_B_DECIDED is None:
        raise SystemExit(f"{DRAWS_DECISION_KEY} is not stored: run draws-decision from a smoke first")
    plan = _MPR_MAKE_PLAN(store, smoke=smoke)
    return dict(plan, stage=STAGE, variant=VARIANT, probe=PROBE,
                draws_decision=None if (smoke or STAGE == "A") else dict(key=DRAWS_DECISION_KEY, draws=list(draws_b())))


# ---- the rebinding -------------------------------------------------------------------------------------------------------------

def _names() -> dict:
    """The baseline module's names for this stage (its NAMES dict carries values bound at import, so it is replaced too)."""
    stage = STAGE
    draws = stage_draws()
    pods = {p: draws[p::PODS_N] for p in range(PODS_N)}
    prefix = PREFIXES[stage]
    names = dict(PROBE=PROBE, PREFIX=prefix, JOB_FILE=JOB_FILE, RULE=RULE, EXTRA_FILES=EXTRA_FILES, FORMS=FORMS_OF[stage], DRAWS=draws,
                 PODS=pods, SETS=SETS_OF[stage], STRATA=STRATA_OF[stage], DECISION=DECISION)
    fb_names = dict(FB.NAMES, **{k: v for k, v in names.items() if k in FB.NAMES})
    return dict(names, NAMES=fb_names, code_digest=code_digest, rule_sha256=rule_sha256, check_declared=check_declared,
                declared_time=declared_time, allowed=allowed, timing_record=timing_record, check_timing=check_timing,
                text_report=text_report, copy_source=copy_source, rule_constants=rule_constants, compose_forms=compose_forms)


@contextlib.contextmanager
def bound():
    """The baseline's names for this stage, then the baseline's own rebinding of the meaning pack engine; the engine's control and plan,
    and its smoke draw, are this read's. Every name restored on exit."""
    if STAGE not in STAGES:
        raise SystemExit("configure the stage first")
    with FB.swapped(FB, **_names()):
        with FB.bound():
            with FB.swapped(MPR, control_rows=control_rows, make_plan=make_plan, SMOKE_DRAW=SMOKE_DRAW[STAGE]):
                yield


# ---- commands of this read ---------------------------------------------------------------------------------------------------

def run_inputs(args) -> int:
    """Before any spend. Stage A: the GPU, the frozen lever, RC0 v5's switch, the dev set at its pin and size, the stored caches of draws
    221-228, the code digest. Stage B: stage A's stored verdict says go (under the declared rule when given), then the baseline's inputs."""
    if STAGE == "B":
        store = FB.open_store(args.store)
        ok, why = stage_a_verdict_go(store.get(STAGE_A_VERDICT_KEY) if store.exists(STAGE_A_VERDICT_KEY) else None)
        if not ok:
            raise SystemExit(f"stage B refuses: {why}")
        return FB.run_inputs(args)
    import parent_controls as PC
    PC.check_gpu(args.expect_gpu)
    LC.check_frozen()
    store = FB.open_store(args.store)
    base = FB.base_timing(store)
    records = FB.load_records(store)
    MPR.stored_caches(store, list(DRAWS_A))
    Path(args.set_file).write_text(json.dumps(dict(sets={s: SETS_OF["A"][s][1] for s in STRATA_OF["A"]})))
    print(json.dumps(dict(inputs="clear", stage="A", base=base["timing"], records=len(records), code_digest=code_digest())), flush=True)
    return 0


def run_stage_a_go(args) -> int:
    store = FB.open_store(args.store)
    ok, why = stage_a_verdict_go(store.get(STAGE_A_VERDICT_KEY) if store.exists(STAGE_A_VERDICT_KEY) else None,
                                 declared=args.declared_sha, digest=code_digest() if args.declared_sha else None)
    print(json.dumps(dict(stage_a_go=ok, reason=why)), flush=True)
    return 0 if ok else 1


def smoke_reads(shard: dict) -> int:
    """The form reads a smoke draw made (every read form of every caption; a copy is not a read)."""
    return sum(1 for r in shard["rows"] for x in r["forms"].values() if x.get("copied_from") is None)


def draws_decision(seconds: float, reads: int) -> dict:
    """The 15-draw fallback, from a smoke's measured rate alone: the busiest pod's hours at 16 draws (4 on pod 0) = 4 x (the stage's
    reads per draw x seconds per read + its extra cache) + a smoke; above ``FALLBACK_ABOVE_HOURS``: draws 201-215 (3 per pod)."""
    if reads <= 0 or seconds <= 0:
        raise SystemExit("a smoke with no read or no time decides nothing")
    per_read = seconds / reads
    cache_h = STAGE_B_EXTRA_ENTRIES * CACHE_N / CACHE_SAMPLES_PER_HOUR
    per_draw = STAGE_B_READS_PER_DRAW * per_read / 3600 + cache_h
    busiest = max(len(DRAWS_B[p::PODS_N]) for p in range(PODS_N))
    projected = busiest * per_draw + SMOKE_HOURS
    draws = list(DRAWS_B) if projected <= FALLBACK_ABOVE_HOURS else list(FALLBACK_DRAWS_B)
    return dict(kind=f"{PROBE}-draws-decision", seconds_per_read=round(per_read, 4), smoke_seconds=round(seconds, 1), smoke_reads=reads,
                hours_per_draw=round(per_draw, 3), busiest_pod_draws_at_16=busiest, projected_busiest_hours_at_16=round(projected, 2),
                limit_hours=FALLBACK_ABOVE_HOURS, draws=draws)


def run_draws_decision(args) -> int:
    """Stage B, once (write-once): the draws decision from one smoke's ``run-draw`` (its shard and wall seconds)."""
    from tok_probes import environment
    if STAGE != "B":
        raise SystemExit("the draws decision is stage B's")
    store = FB.open_store(args.store)
    if store.exists(DRAWS_DECISION_KEY):
        print(json.dumps(dict(draws_decision="stands")), flush=True)
        return 0
    shard = json.loads(Path(args.smoke_shard).read_text())
    if not shard.get("smoke") or shard.get("draw") != SMOKE_DRAW["B"]:
        raise SystemExit("the decision reads a stage-B smoke's draw only")
    body = dict(draws_decision(float(args.seconds), smoke_reads(shard)), code_digest=code_digest(), environment=environment())
    store.put(DRAWS_DECISION_KEY, json.dumps(body, indent=1, sort_keys=True).encode())
    print(json.dumps(dict(draws=len(body["draws"]))), flush=True)       # counts only
    return 0


def _diff(shards, f, field, idx, rs):
    return M.twoway(FB.matrix(shards, None, f, field, idx) - FB.matrix(shards, None, V5, field, idx), rs, level=ALPHA)


def decision_figures(shards: dict, records: list[dict], idx, rs) -> dict:
    """FL0.1 against R+P+L on the captions ``idx``: margin, sentence-specific margin, spotting (own - next recall), BLEU, each wrist
    reading's difference with its one-sided 97.5% bounds, FL0.1's raw levels against the span, and the project-wide wrist guard."""
    refs = [records[i]["text"] for i in idx]
    out = {k: _diff(shards, FREEZE, k, idx, rs) for k in ("margin", "specific", "spotting", "own", "blank_own")}
    out["bleu"] = M.twoway_bleu(FB.hypotheses(shards, None, FREEZE, idx), FB.hypotheses(shards, None, V5, idx), refs, rs, level=ALPHA)
    wrist = {}
    for rate in ("raw", "3hz"):
        wrist[rate] = {}
        for side in LC.WRIST_SIDES:
            A = FB.wrist_matrix(shards, None, FREEZE, rate, side, idx)
            B = FB.wrist_matrix(shards, None, V5, rate, side, idx)
            d = M.twoway(A - B, rs, level=ALPHA)
            up = -M.twoway(-(A - B), rs, level=ALPHA)["lower_adjusted"]
            lev = FB.mean_point(A)
            wrist[rate][side] = dict(difference=d["difference"], lower=d["lower_adjusted"], upper=round(float(up), 6), se=d["se"],
                                     arm_level=round(lev, 5), base_level=round(FB.mean_point(B), 5),
                                     arm_side=FB.span_side(lev, rate, side))
    out["wrist"] = wrist
    out["wrist_guard"] = FB.wrist_guard(shards, None, records, FREEZE, V5, idx, rs)
    return out


def _refusals(shards: dict, controls: dict, declared: str) -> list:
    present = [k for k in stage_draws() if k in shards and k in controls]
    other = [k for k in present if controls[k].get("rule_sha256") != declared]
    if other:
        raise SystemExit(f"draw {other[0]}: its control names another rule")
    if present and {controls[k].get("code_digest") for k in present} != {code_digest()}:
        raise SystemExit("the draws were read by other code")
    return present


def verdict(plan: dict, shards: dict, controls: dict, records: list[dict], *, declared: str, entries: dict, boot: int = BOOT,
            reference: dict | None = None, ref_control: dict | None = None, units: dict | None = None,
            stage_a_raw: bytes | None = None) -> dict:
    """The stage's verdict (rule sections 5-6). Refused: another rule or code, a draw missing, the set not at its size, (stage B) stage A
    not go. Void (written, no figure): the engine's ``void_reasons``. Stage A: go when the point estimates of FL0.1 - R+P+L reach the bars
    (margin, specific >= -0.015, spotting >= -0.02) and the pooled and left wrist differences are at most -delta. Stage B: adopted when
    the margin's one-sided 97.5% bound is above -0.015, the specific bound above -0.015, BLEU's above -0.50, spotting's 2.5th percentile
    above -0.02, the project-wide wrist guard holds and the pooled and left upper bounds are below -delta; the baseline's report (report
    only) beside it."""
    draws = stage_draws()
    present = _refusals(shards, controls, declared)
    out = dict(kind=f"{PROBE}-stage-{STAGE.lower()}-verdict", stage=STAGE, forms=list(FORMS_OF[STAGE]), decision=list(DECISION), draws=list(draws),
               draws_read=present, sentences=len(records), code_digest=code_digest(), plan_sha256=plan.get("_sha256"),
               base_timing=plan.get("base_timing"), declared_rule_sha256=declared, declared_utc=declared_time(),
               rule=dict(rule_constants(), sha256=rule_sha256(), bootstrap=boot))
    if STAGE == "B":
        ok, why = stage_a_verdict_go(stage_a_raw, declared=declared, digest=code_digest())
        if not ok:
            raise SystemExit(f"stage B has no verdict: {why}")
        out["stage_a"] = dict(key=STAGE_A_VERDICT_KEY, sha256=hashlib.sha256(stage_a_raw).hexdigest())
        out["draws_decision"] = plan.get("draws_decision")
    void = MPR.void_reasons(plan, {k: shards[k] for k in present}, controls, records)
    missing = [k for k in draws if k not in present]
    if void:
        return dict(out, void=True, void_reasons=void, missing_draws=missing, adopted=False if STAGE == "B" else None,
                    go=False if STAGE == "A" else None, choice="no-go" if STAGE == "A" else None,
                    outcome="void: no figure is reported; not retried")
    if missing:
        raise SystemExit(f"draws {missing[:5]} are not final: no verdict")
    sizes = {s: sum(r["stratum"] == s for r in records) for s in STRATA_OF[STAGE]}
    if sizes != {s: SETS_OF[STAGE][s][2] for s in STRATA_OF[STAGE]}:
        raise SystemExit(f"strata of {sizes}, not the pinned sizes")
    idx = [i for i, r in enumerate(records) if r["stratum"] == "natural"]
    rs = M.resamples(len(draws), [records[i]["video"] for i in idx], boot)
    fig = decision_figures(shards, records, idx, rs)
    raw = fig["wrist"]["raw"]
    out.update(void=False, figures=fig, clusters=len({records[i]["video"] for i in idx}))
    if STAGE == "A":
        checks = dict(margin=fig["margin"]["difference"] >= -NI_MARGIN, specific=fig["specific"]["difference"] >= -SPECIFIC_MARGIN,
                      spotting=fig["spotting"]["difference"] >= SPOT_FLOOR,
                      **{f"wrist_{s}": raw[s]["difference"] <= -WRIST_DELTA[s] for s in AIM_SIDES})
        go = all(checks.values())
        return dict(out, checks=checks, go=go, choice="go" if go else "no-go", note="point estimates (rule section 5.3); nothing adopted",
                    arm_inside_span={s: raw[s]["arm_side"] == "inside" for s in LC.WRIST_SIDES},
                    outcome="go: stage B may run" if go else f"no-go: {[k for k, v in checks.items() if not v]}; stage B does not run")
    checks = dict(primary_non_inferior=fig["margin"]["lower_adjusted"] > -NI_MARGIN,
                  specific=fig["specific"]["lower_adjusted"] > -SPECIFIC_MARGIN,
                  bleu=fig["bleu"]["lower_adjusted"] > -BLEU_MARGIN,
                  spotting=fig["spotting"]["ci95"][0] > SPOT_FLOOR,
                  wrist_guard=bool(fig["wrist_guard"]["holds"]),
                  **{f"wrist_aim_{s}": raw[s]["upper"] < -WRIST_DELTA[s] for s in AIM_SIDES})
    adopted = all(checks.values())
    superior = adopted and fig["margin"]["lower_adjusted"] > 0
    levels = {s: raw[s]["arm_level"] for s in LC.WRIST_SIDES}
    inside = {s: raw[s]["arm_side"] == "inside" for s in LC.WRIST_SIDES}
    baseline = None
    if reference is not None and ref_control is not None and units is not None:
        baseline = FB.report(plan, shards, controls, records, reference, ref_control, declared=declared, entries=entries, units=units, boot=boot)
    return dict(out, checks=checks, adopted=adopted, superior=superior,
                outcome=("FL0.1 passes: adopted" + (" and superior" if superior else " (non-inferior)")) if adopted
                else f"not adopted: {[k for k, v in checks.items() if not v]}",
                ledger_row=dict(lever="FL0.1 (left-margin freeze, tau 0.1)", set="dm70-fresh-v1-test", arm_level=levels, inside_span=inside,
                                release_bar_met=all(inside.values()) if adopted else None,
                                note="the ledger takes the adopted arm's level on its own read's set"),
                baseline=baseline if baseline is not None else dict(reported=False, reason="the reference is not stored"))


def run_verdict(args) -> int:
    """The stage's verdict (CPU), write-once: the stored plan must be the plan this code makes now; every draw's shard and control; stage
    B: stage A's stored verdict (go, same rule and code), the reference if stored, the content units."""
    from tok_probes import write_report_once
    declared = check_declared(args.declared_sha)
    if args.bootstrap != BOOT:
        raise SystemExit(f"--bootstrap {args.bootstrap}: a declared verdict reads the rule's {BOOT} resamples")
    store = FB.open_store(args.store)
    base = PREFIXES[STAGE] + "/"
    if store.exists(f"{base}verdict.json"):
        raise SystemExit("the verdict stands (write-once)")
    plan_raw = store.get(f"{base}inputs/plan.json")
    if plan_raw != json.dumps(MPR.make_plan(store), indent=1, sort_keys=True, default=float).encode():
        raise SystemExit("the stored plan is not the plan this code makes now")
    plan = dict(json.loads(plan_raw), _sha256=hashlib.sha256(plan_raw).hexdigest())
    records = FB.load_records(store)
    entries_raw = store.get(f"{base}inputs/entries.json")
    entries = dict(json.loads(entries_raw), _sha256=hashlib.sha256(entries_raw).hexdigest())
    shards, controls = {}, {}
    for k in stage_draws():
        folder = f"{base}draws/draw{k}/"
        if store.exists(folder + "control.json"):
            shards[k] = json.loads(store.get(f"{folder}run-draw{k}.json"))
            controls[k] = json.loads(store.get(folder + "control.json"))
    kw = {}
    if STAGE == "B":
        kw["stage_a_raw"] = store.get(STAGE_A_VERDICT_KEY) if store.exists(STAGE_A_VERDICT_KEY) else None
        if store.exists(f"{base}reference/control.json"):
            kw["reference"] = json.loads(store.get(f"{base}reference/reference.json"))
            kw["ref_control"] = json.loads(store.get(f"{base}reference/control.json"))
            with native():
                kw["units"] = FB.sentence_units(records, MPR.resources(store))
    out = verdict(plan, shards, controls, records, declared=declared, entries=entries, boot=args.bootstrap, **kw)
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(verdict="written", stage=STAGE, void=out["void"])), flush=True)          # no figure
    return 2 if out["void"] else 0


# ---- the dry run: real R2, read-only, counts only ------------------------------------------------------------------------------

def run_dry_run(args) -> int:
    """Everything before any spend, from the real store, read-only, counts only (no caption, no instrument): RC0 v5's switch, the stage's
    sets at their pins and sizes, every caption's forms and frames (text only, FL0.1 equal to R+P+L), the extra entries against the stored
    caches of the stage's draws, the reads per draw, the clusters, the cost. Stage B also counts the stage-A gate (closed until stage A's
    verdict says go) without opening the test set's captions through the read's store."""
    LC.check_frozen()
    store = FB.open_store(args.store, mode="dry-run")
    base = FB.base_timing(store)
    out = dict(kind=f"{PROBE}-dry-run", stage=STAGE, base=base, code_digest=code_digest())
    if STAGE == "B" and not _STAGE_A_GO:
        try:
            FB.load_records(store)
            out["stage_b_gate"] = "OPEN: the test set was readable before stage A's go (a defect)"
        except SystemExit:
            out["stage_b_gate"] = "closed: the test set is refused until stage A's stored verdict says go"
        from train_text_to_motion import make_store
        raw = make_store(args.store)
        recs = []
        for s in STRATA_OF["B"]:
            key, sha, n = SETS_OF["B"][s]
            body = json.loads(raw.get(key))
            recs += [dict(stratum=s, video=r["document"] if s == "fleurs" else r["video"], text=r["text"]) for r in body["records"]]
            out.setdefault("sets", {})[s] = dict(records=len(body["records"]), pinned=n, sha256_ok=hashlib.sha256(raw.get(key)).hexdigest() == sha)
    else:
        recs = FB.load_records(store)
        out["sets"] = {s: dict(records=sum(r["stratum"] == s for r in recs), pinned=SETS_OF[STAGE][s][2]) for s in STRATA_OF[STAGE]}
    res = MPR.resources(store)
    b = S.bundle(store, res)
    memo, xs = {}, []
    for r in recs:
        if r["text"] not in memo:
            memo[r["text"]] = timing_record(r["text"], res, b, "tstar")
        xs.append(dict(memo[r["text"]], stratum=r["stratum"]))
    out["timing_misses"] = sum(len(check_timing(x)) for x in xs)
    forms_ = FORMS_OF[STAGE]
    words = {w for x in xs for f in forms_ for w in x["forms"][f]["words"]}
    held = set().union(*MPR.cached_lists(store).values())
    out.update(entries=len(words), extra=len(words - held), clusters={s: len({r["video"] for r in recs if r["stratum"] == s}) for s in STRATA_OF[STAGE]},
               reads_per_draw={f: sum(1 for x in xs if copy_source(x, f) is None) for f in forms_},
               empty={f: sum(not x["forms"][f]["words"] for x in xs) for f in forms_},
               signs_per_caption=round(float(np.mean([len(x["forms"][V5]["words"]) for x in xs])), 3),
               frames_mean=round(float(np.mean([x["forms"][V5]["frames"] for x in xs])), 2))
    out["reads_total"] = sum(out["reads_per_draw"].values())
    draws = stage_draws()
    out["stored_caches_complete"] = len(MPR.stored_caches(store, list(draws)))
    cache_h = out["extra"] * CACHE_N / CACHE_SAMPLES_PER_HOUR
    per = [out["reads_total"] * s / 3600 + cache_h for s in FB.READ_SECONDS]
    busiest = max(len(draws[p::PODS_N]) for p in range(PODS_N))
    out["cost"] = dict(hours_per_draw=[round(x, 2) for x in per], draws=len(draws), l40s_hours=[round(len(draws) * x + (PODS_N + 1) * SMOKE_HOURS, 1) for x in per],
                       busiest_pod_hours=[round(busiest * x + SMOKE_HOURS, 1) for x in per], dollars=[round((len(draws) * x + (PODS_N + 1) * SMOKE_HOURS)
                                                                                                         * FB.L40S_PER_HOUR) for x in per],
                       note="stage B adds the baseline's one-time reference (2.5-3.6 h) on a freed pod")
    print(json.dumps(out, indent=1, default=str), flush=True)
    return 0


# ---- main ------------------------------------------------------------------------------------------------------------------------

ENGINE_COMMANDS = {"entries": "run_entries", "plan": "run_plan", "preflight": "run_preflight", "start": "run_start", "run-draw": "run_draw",
                   "control": "run_control", "smoke-check": "run_smoke_check", "upload": "run_upload", "recover-draw": "run_recover_draw",
                   "others": "run_others", "upload-log": "run_upload_log", "exists": "run_exists", "index-sha": "run_index_sha",
                   "extra-prefix": "run_extra_prefix"}
OWN = {"inputs": run_inputs, "dry-run": run_dry_run, "verdict": run_verdict, "stage-a-go": run_stage_a_go, "draws-decision": run_draws_decision}
REFERENCE_COMMANDS = {"reference-start": "run_reference_start", "run-reference": "run_reference"}


def build_parser() -> argparse.ArgumentParser:
    p = FB.build_parser()
    p.description = __doc__.split("\n\n")[0]
    sub = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))
    for name in ("verdict", "stage-a-go", "draws-decision"):        # the engine's own verdict is not this read's
        sub.choices.pop(name, None)
    v = sub.add_parser("verdict")
    v.add_argument("--declared-sha", required=True)
    v.add_argument("--output-file", required=True)
    v.add_argument("--bootstrap", type=int, default=BOOT)
    g = sub.add_parser("stage-a-go")
    g.add_argument("--declared-sha")
    d = sub.add_parser("draws-decision")
    d.add_argument("--smoke-shard", required=True)
    d.add_argument("--seconds", type=float, required=True)
    for q in (v, g, d):
        q.add_argument("--store", default="r2")
    return p


def split_stage(argv) -> tuple[str, list[str]]:
    argv = list(argv)
    if len(argv) < 2 or argv[0] != "--stage":
        raise SystemExit("usage: wrist_freeze_read.py --stage A|B <command> ...")
    return argv[1], argv[2:]


def main(argv=None) -> int:
    LC.check_frozen()
    stage, rest = split_stage(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(rest)
    if args.command not in set(ENGINE_COMMANDS) | set(OWN) | set(REFERENCE_COMMANDS):
        raise SystemExit(f"{args.command}: not a command of this read")
    if args.command in REFERENCE_COMMANDS and stage != "B":
        raise SystemExit("the reference is stage B's")
    configure(stage, FB.open_store(args.store)._store if getattr(args, "store", None) else None)    # the raw store: this read's prefix only
    with bound():
        if args.command in OWN:
            return OWN[args.command](args)
        if args.command in REFERENCE_COMMANDS:
            return getattr(FB, REFERENCE_COMMANDS[args.command])(args)
        return getattr(MPR, ENGINE_COMMANDS[args.command])(args)


if __name__ == "__main__":
    raise SystemExit(main())
