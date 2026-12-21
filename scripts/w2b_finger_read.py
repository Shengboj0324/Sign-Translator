"""W2(b) finger-filter read: on W5's 24 stored word draws (9-32), does a zero-phase finger low-pass keep instrument v1's reading of the
composition form it is applied to? Eval only: nothing trains, nothing generates (the draws' caches are W5's, read as stored).

**The rule is ``reports/w2b_finger_rule.md``.** A declared read refuses to start unless that file exists, does not read as a draft or as
not yet declared in its first 4,000 bytes, and its SHA-256 is the one the job is given (``W2B_DECLARED``; ``tok_rt_read.check_declared``).
This code computes the rule's conditions and changes none of them.

**Base arm** (``base_arm``, fixed before W5's result is known): W5's stored verdict (``W5_VERDICT``, written by its declared commit
``W5_DECLARED``) adopts an arm -> that arm; adopts none, or is void -> the official form. No verdict stored -> no read.

**Per draw** (``runpod/fleet/w2b_finger_read.sh``): one ``round15_compose_eval.py run`` on the draw's stored cache (the attempt W5's verdict
read), with the base arm's own options, W5's list (``--wrist-span-read`` included), on the 240 non-rater D20 sentences (``SET_KEY``, built by
``sentence-set``), with ``--finger-filter-report 5,4 --finger-filter-report 1.9,1``: arms E and W are the base form's @predicted states
filtered, paired with it in the same run. Then ``control``: the base form against W5's stored shard of that draw and arm, by sign: motion
and plans exactly, the own-reference likelihoods of the base form, ``real``, ``blank`` and ``blank@predicted`` within ``LIKELIHOOD_TOLERANCE``
(another batch shape than W5's 500). A miss voids the draw (status 3, a void marker): the pod stops.

**Verdict** (``verdict``): per arm, over the 24 draws and 240 sentences, two-way percentile bootstrap (draws and sentences, independently,
``w5_variant_verdict.twoway_mean``), each instrument condition one-sided at ``ALPHA / 2`` (Bonferroni over the two arms):
(a1) dominant-hand finger speed ratio, filtered over unfiltered: 95% upper bound at most ``SPEED_RATIO_CAP``;
(a2) two-view agreement on real single-camera D20 (fixed, pinned: ``TWO_VIEW``): the filtered lower bound above raw's upper bound;
(b) likelihood over blank: per sentence own(filtered) - own(base @predicted) (the blank is shared): lower bound above ``-LIKELIHOOD_MARGIN``;
(c) sentence-specific likelihood: per sentence (own - deranged)(filtered) - (own - deranged)(base): lower bound above ``-SPECIFIC_MARGIN``;
(d) recogniser v2 spotting, own-word recall filtered - base: 95% lower bound above ``SPOT_FLOOR``.
An arm passing all five is eligible; both eligible -> E (the smaller change); one -> it; none -> no finger filter.

**Write-once, first read stands.** A draw whose ``draws/draw<K>/control.json`` stands is final and never read again. A draw whose read left
its shard under ``partial/<run>/draw<K>/`` was seen: it is never read again either; ``recover-draw`` finishes it from that shard (merged if
needed, control re-run, files promoted with ``recovered-from.json``). Each pod writes a start marker ``started/v1-<digest>-<run>.json`` (run =
``<UTC>p<pod>``) before its first declared read; a marker of the same pod without its log refuses a second pod for those draws. Outcome
figures never go to stdout or a log: the runs' own output stays on the pod's disk; the job prints counts and status.

    python scripts/w2b_finger_read.py sentence-set --output-file F
    python scripts/w2b_finger_read.py inputs --expect-gpu NVIDIA_L40S --set-file W/set.json [--upload-set]
    python scripts/w2b_finger_read.py plan --output-file W/plan.json --sh-file W/plan.sh [--smoke]
    python scripts/w2b_finger_read.py preflight --declared-sha SHA --prefix D --pod 0 --out-dir W/out --todo-file W/todo.txt [--rerun-cause T]
    python scripts/w2b_finger_read.py start --prefix D --run <UTC>p0 --out-dir W/out
    python scripts/w2b_finger_read.py control --shard S --draw K --plan W/plan.json --output-file C [--void-prefix V]
    python scripts/w2b_finger_read.py upload --out-dir DIR --prefix KEY [--partial]
    python scripts/w2b_finger_read.py recover-draw --prefix D --from partial/<run>/draw<K> --draw K --plan W/plan.json --out-dir W/recover
    python scripts/w2b_finger_read.py verdict --declared-sha SHA --prefix D --output-file W/verdict/verdict.json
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

import tok_probes as P  # noqa: E402
import tok_rt_read as T  # noqa: E402
import w5_variant_verdict as V  # noqa: E402
from signtranslator.eval import provenance  # noqa: E402

PROBE = "w2b-finger-read"
JOB_FILE = "runpod/fleet/w2b_finger_read.sh"
RULE = ROOT / "reports" / "w2b_finger_rule.md"
EXTRA_FILES = (JOB_FILE, "reports/w2b_finger_rule.md")
O = "acquisition/2026-10-17-v1/youtube-asl-v1"
PREFIX = f"{O}/round20/w2b-fingers"
W5 = V.OUT
W5_VERDICT = f"{W5}/w5-verdict.json"
W5_DECLARED = "49ce09bc9dcf55d401dce8c384fbf33d0b816a9b"          # runpod/fleet/w5_variants.sh W5_DECLARED: the verdict must name it
R10 = V.R10
R10_SHA = "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"
D20_KEY = f"{O}/round20/d20.json"
D20_SHA = V.D20_SHA
RATER_EXPORT = f"{O}/round20/rater-read-1/w14b-n16-predicted/index.json"
RATER_EXPORT_SHA = "1fec2287838e34392b9c11ff821b1ccc76ac55f70c9b7e86fa75a4f97af34d06"
SET_NAME = "D20-nonrater"
SET_KEY = f"{PREFIX}/inputs/d20-nonrater.json"
SET_SHA = "6aab179407b0f5cf878e1735bd8cfe720b6a95ee7de315b77b8b77d09065cb97"   # `sentence-set`, built 2026-12-21 from D20 and the rater export
SET_SENTENCES = 240
# the smoke reads none of the 24 draws: a10's stored cache (the draw the local CPU read already covered) against a10's stored shard, as "draw 0"
SMOKE_CACHE = (f"{O}/round20/phase-a/cache-w14b-r10/index.json", "d316d544b3a76099e6b5960a8c521ec57aa232f583379b09043b8ec17fc9756a")
SMOKE_SHARD = (f"{O}/round20/phase-a/a10-predicted-gains-r10-shard0.json", "659b4f0050e19c0e27e5f924dc56f172ffe9d726330fc1246ebbe886b56cbc49")
SMOKE_DRAW = 0
DRAWS = V.DRAWS                                                     # 9..32, W5's
PODS = {0: tuple(range(9, 21)), 1: tuple(range(21, 33))}            # pod -> its draws
ARMS = {"official": ["--core-margin", "0.1"], "v1": ["--core-margin", "0"], "v2": ["--core-margin", "0", "--core-squeeze-cap", "1.5"],
        "v3": ["--core-margin", "0", "--core-squeeze-cap", "1.25"]}          # W5's arms (w5_variants.sh), by name
FILTERS = {"E": (5.0, 4), "W": (1.9, 1)}                            # composition_v2.FINGER_FILTER_EDGE and FINGER_FILTER_W2B
PREFERENCE = ("E", "W")                                             # both eligible: the smaller change
VARIANT = "core_crossfade"
FORM = V.FORM                                                       # core_crossfade@predicted, the base form
BLANK_PREDICTED, BLANK_CAPPED = V.BLANK_PREDICTED, V.BLANK_CAPPED
CONTROL_FORMS = ("real", "blank", BLANK_PREDICTED, FORM)
LIKELIHOOD_TOLERANCE = 1e-3          # the base form's per-clip likelihoods against W5's stored read of the same clip (another batch shape)
# the rule's constants (reports/w2b_finger_rule.md); changed only before the declaration
LIKELIHOOD_MARGIN = .015
SPECIFIC_MARGIN = .015
SPOT_FLOOR = -.02
SPEED_RATIO_CAP = .85
ALPHA = .025
BOOT = 10000
# (a2): two-view velocity agreement on real single-camera D20, both views filtered (scripts/w2b/evalreal.py, 417 clips, 2,000 clip
# resamples, seed 0; its output data/evalreal.json sha256 dec08d10de1e854f...): est and 95% interval, fixed before this rule
TWO_VIEW_SOURCE = "reports/w2b_finger_filter.md section 2; scratch data/evalreal.json sha256 dec08d10de1e854f"
TWO_VIEW = {"raw": (.0147, .0107, .0186), "E": (.0411, .0349, .047), "W": (.0658, .0552, .076)}
KEPT_FOLDERS = ("smoke", "partial", "logs", "void", "started", "inputs", "plans", "draws")
DECLARED_LINE = re.compile(r"^\**Declared (\d{4}-\d{2}-\d{2} \d{2}:\d{2}) UTC", re.M | re.I)
NOT_DECIDED = "eval only: the declared rule's outcome, computed here; nothing trains, and it is report only for raters"


def fingers_form(name: str) -> str:
    hz, order = FILTERS[name]
    return f"{VARIANT}@fingers-{float(hz):g}-{int(order)}"


@functools.lru_cache(maxsize=1)
def code_digest() -> str:
    try:
        return provenance.code_digest(extra_files=EXTRA_FILES)
    except OSError as error:
        raise SystemExit(f"no code digest ({error}): a read that cannot name its code is void")


def rule_sha256() -> str:
    try:
        return hashlib.sha256(RULE.read_bytes()).hexdigest()
    except OSError as error:
        raise SystemExit(f"no rule file ({error})")


def last_modified(store, key: str) -> str | None:
    """The stored object's LastModified time (UTC, ISO), as the store keeps it: R2's head, a directory store's file time."""
    from datetime import datetime, timezone
    if hasattr(store, "s3") and hasattr(store, "bucket"):
        return store.s3.head_object(Bucket=store.bucket, Key=key)["LastModified"].astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")   # s3: a property (the client)
    root = getattr(store, "root", None)
    if root is not None:
        return datetime.fromtimestamp((Path(root) / key).stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return None


def declared_time(rule: Path = RULE) -> str | None:
    """The rule's declaration time from its declaration line ("Declared YYYY-MM-DD HH:MM UTC"), or None while it is not declared."""
    m = DECLARED_LINE.search(rule.read_text()[:4000])
    return f"{m.group(1)} UTC" if m else None


def check_declared(sha: str | None, *, rule: Path = RULE) -> str:
    if not sha:
        raise SystemExit("no declared rule: set W2B_DECLARED to the SHA-256 of reports/w2b_finger_rule.md")
    return T.check_declared(sha, rule=rule)


# ---- the sentence set --------------------------------------------------------------------------------------------------------

def nonrater_payload(d20: dict, records: list[dict], rater_signs: set) -> dict:
    """D20's sentences outside the rater draw, in D20's order (``records``: D20's manifest records, ``load_sentence_set``)."""
    from round20_lib import set_payload
    if d20.get("set") != "D20" or len(records) != len(d20["records"]):
        raise SystemExit("not D20")
    if len(rater_signs) != 260 or not rater_signs <= {r["sign"] for r in records}:
        raise SystemExit(f"the rater draw is {len(rater_signs)} signs, not D20's 260")
    kept = [r for r in records if r["sign"] not in rater_signs]
    for r in kept:
        if r.get("signer_component") not in ("c01", "c03", "c05"):
            raise SystemExit(f"{r['sign']}: signer group {r.get('signer_component')}")
    if len(kept) != SET_SENTENCES:
        raise SystemExit(f"{len(kept)} sentences, not {SET_SENTENCES}")
    return set_payload(SET_NAME, kept, manifest_key=R10, manifest_sha256=R10_SHA,
                       rule=f"D20 ({D20_SHA[:8]}) minus the rater draw ({RATER_EXPORT_SHA[:8]}), D20's order",
                       counts=dict(d20=len(records), rater=260, kept=len(kept)))


def set_bytes(payload: dict) -> bytes:
    return json.dumps(payload, indent=1, sort_keys=True).encode()


def build_set(store) -> bytes:
    from round20_lib import load_sentence_set
    from s2_lib import load_manifest_at
    d20 = T.pinned_json(store, D20_KEY, D20_SHA)
    export = T.pinned_json(store, RATER_EXPORT, RATER_EXPORT_SHA)
    manifest = load_manifest_at(store, R10, R10_SHA)
    records = load_sentence_set(d20, manifest, R10, R10_SHA)
    return set_bytes(nonrater_payload(d20, records, {r["sign"] for r in export["states"]}))


def run_sentence_set(args) -> int:
    from train_text_to_motion import make_store
    data = build_set(make_store(args.store))
    with open(args.output_file, "xb") as f:
        f.write(data)
    print(json.dumps(dict(sentence_set=args.output_file, sha256=hashlib.sha256(data).hexdigest(), sentences=SET_SENTENCES)), flush=True)
    return 0


def run_inputs(args) -> int:
    """Before any spend: the GPU type, the set rebuilt to its pin (stored write-once, or the stored one byte-identical), the pins."""
    import parent_controls as PC
    from train_text_to_motion import make_store
    PC.check_gpu(args.expect_gpu)
    store = make_store(args.store)
    data = build_set(store)
    P.check_sha(data, SET_SHA, "the non-rater sentence set, rebuilt")
    if store.exists(SET_KEY):
        if store.get(SET_KEY) != data:
            raise SystemExit(f"{SET_KEY} stands with other bytes")
    elif args.upload_set:
        store.put(SET_KEY, data)
    Path(args.set_file).write_bytes(data)
    print(json.dumps(dict(inputs="clear", gpu=P.environment().get("gpu"), code_digest=code_digest(), sentence_set=SET_SHA[:8])), flush=True)
    return 0


# ---- the base arm and the plan -------------------------------------------------------------------------------------------------

def base_arm(w5: dict | None) -> str:
    """The rule's choice, fixed before W5's result: W5's adopted arm, else the official form. No verdict, or one not W5's declared read: refused."""
    if w5 is None:
        raise SystemExit(f"{W5_VERDICT} is not stored: the base arm is W5's verdict's, so nothing is read before it")
    if w5.get("kind") != "w5-variant-verdict" or w5.get("declared") != W5_DECLARED:
        raise SystemExit(f"{W5_VERDICT} is not W5's declared verdict (declared {w5.get('declared')!r})")
    if w5.get("void"):
        return "official"
    adopted = w5.get("adopted")
    if adopted is None:
        return "official"
    if adopted not in ARMS or adopted == "official":
        raise SystemExit(f"W5 adopted {adopted!r}, not one of its variants")
    return adopted


def make_plan(store, *, smoke: bool = False) -> dict:
    """The base arm, and per draw the attempt W5's verdict read, its cache and W5's stored shard of the base arm, with their hashes. A smoke's
    plan reads none of the 24 draws and needs no W5 verdict: the official form on a10's stored cache against a10's stored shard (``SMOKE_DRAW``)."""
    if smoke:
        for key, sha in (SMOKE_CACHE, SMOKE_SHARD):
            P.check_sha(store.get(key), sha, key)
        return dict(kind=f"{PROBE}-plan", smoke=True, base_arm="official", options=ARMS["official"], w5_verdict=None,
                    draws={str(SMOKE_DRAW): dict(attempt=None, cache_key=SMOKE_CACHE[0], cache_sha256=SMOKE_CACHE[1], w5_shard_key=SMOKE_SHARD[0],
                                                 w5_shard_sha256=SMOKE_SHARD[1])})
    raw = store.get(W5_VERDICT) if store.exists(W5_VERDICT) else None
    w5 = json.loads(raw) if raw is not None else None
    arm = base_arm(w5)
    attempts = w5.get("attempts") or {}
    out = dict(kind=f"{PROBE}-plan", smoke=False, base_arm=arm, options=ARMS[arm],
               w5_verdict=dict(key=W5_VERDICT, sha256=hashlib.sha256(raw).hexdigest(), last_modified=last_modified(store, W5_VERDICT)), draws={})
    for k in DRAWS:
        a = attempts.get(str(k))
        if a not in V.ATTEMPTS:
            raise SystemExit(f"draw {k}: W5's verdict names no attempt")
        ck, sk = V.cache_key(k, a), V.report_key(k, a, arm)[:-len(".json")] + "-shard0.json"
        for key in (ck, sk):
            if not store.exists(key):
                raise SystemExit(f"draw {k}: {key} is not stored")
        out["draws"][str(k)] = dict(attempt=a, cache_key=ck, cache_sha256=hashlib.sha256(store.get(ck)).hexdigest(),
                                    w5_shard_key=sk, w5_shard_sha256=hashlib.sha256(store.get(sk)).hexdigest())
    return out


def plan_shell(plan: dict) -> str:
    """The plan as shell assignments for the job (no figure: arm, options, keys and hashes)."""
    lines = [f"BASE_ARM={plan['base_arm']}", f"BASE_OPTIONS='{' '.join(plan['options'])}'"]
    for k, d in plan["draws"].items():
        lines += [f"CACHE_KEY_{k}={d['cache_key']}", f"CACHE_SHA_{k}={d['cache_sha256']}"]
    return "\n".join(lines) + "\n"


def run_plan(args) -> int:
    from train_text_to_motion import make_store
    plan = make_plan(make_store(args.store), smoke=args.smoke)
    P.write_report_once(Path(args.output_file), plan)
    Path(args.sh_file).write_text(plan_shell(plan))
    print(json.dumps(dict(plan="written", base_arm=plan["base_arm"], draws=len(plan["draws"]))), flush=True)
    return 0


# ---- preflight, start markers, first read stands -------------------------------------------------------------------------------

def draw_state(store, base: str) -> dict:
    """Per draw: ``final`` (``draws/draw<K>/control.json`` stands) and ``seen`` (a shard of that draw stands under ``partial/<run>/draw<K>/``:
    its outcome could be read; never read again, ``recover-draw`` finishes it)."""
    out = {k: dict(final=store.exists(f"{base}draws/draw{k}/control.json"), seen=[]) for k in DRAWS}
    for k in DRAWS:                                     # a cut upload: keys under draws/draw<K>/ without its control.json
        if not out[k]["final"] and store.list(f"{base}draws/draw{k}/"):
            out[k]["seen"].append(f"draws/draw{k}")
    root = f"{base}partial/"
    for key in store.list(root):
        parts = key[len(root):].split("/")
        if len(parts) == 3 and parts[1].startswith("draw") and parts[2].startswith("run-") and parts[2].endswith("-shard0.json"):
            k = int(parts[1][len("draw"):])
            if k in out:
                out[k]["seen"].append(f"partial/{parts[0]}/draw{k}")
    return out


def pod_of_run(run: str) -> int | None:
    m = re.fullmatch(r"\d{8}T\d{6}Zp([01])", run)
    return int(m.group(1)) if m else None


def check_rerun(store, prefix: str, pod: int, digest: str, place: dict, cause: str | None, out: Path, abandoned=(), recover=()) -> list[int]:
    """Before a pod's declared reads: nothing outside the kept folders; this code never voided; a start marker of this pod without its log
    refuses (it may still run), unless named abandoned (with 'pod <id>' in the cause); any earlier marker, log or void needs a cause, written
    once to ``out/rerun.json``; a seen draw must be recovered, not read. Returns the draws still to read."""
    base = prefix.rstrip("/") + "/"
    stray = [k for k in store.list(base) if k[len(base):].split("/", 1)[0] not in KEPT_FOLDERS]
    if stray:
        raise SystemExit(f"{stray[0]} stands outside {', '.join(f'{f}/' for f in KEPT_FOLDERS)}: a verdict or other file stands (write-once)")
    if store.exists(f"{base}void/read-{digest}.json") or any(store.exists(f"{base}void/draw{k}-{digest}.json") for k in PODS[pod]):
        raise SystemExit("this code's read was voided: a rerun needs new code")
    stored_controls = mixed_controls(store, base, digest, place)
    if stored_controls:
        raise SystemExit(f"{stored_controls[0]}: a stored control.json was written by other code or in another environment record; every draw of "
                         "this read, on both pods, is read by one code in one environment record")
    if cause is not None and not cause.strip():
        raise SystemExit("--rerun-cause is blank")
    T.check_abandoned(abandoned, cause)
    markers = [m for m in T.started_markers(store, base) if pod_of_run(m["run"]) == pod]
    running = [m["run"] for m in markers if not m["logged"] and m["run"] not in abandoned]
    if running:
        raise SystemExit(f"pod {pod}'s read started in run {running[0]} and that run has no log: it may still be running. If its pod is gone, "
                         f"name it --abandoned-run {running[0]} (with a cause naming the pod)")
    state = draw_state(store, base)
    seen = sorted(k for k in PODS[pod] if state[k]["seen"] and not state[k]["final"])
    named = {}
    for source in recover:
        k = recover_draw_of(source)
        if k not in seen or source.strip("/") not in state[k]["seen"]:
            raise SystemExit(f"--recover {source}: not a seen, unfinished draw of pod {pod}")
        named[k] = source
    unnamed = [k for k in seen if k not in named]
    if unnamed:
        raise SystemExit(f"draw {unnamed[0]} was read under {state[unnamed[0]]['seen'][0]}: its first read stands; name it in RECOVER_DRAWS "
                         "(recover-draw, after this preflight), never read it again")
    earlier = [m["key"] for m in markers] + [k for k in T.declared_logs(store, base) if pod_of_run(k.rsplit("/", 1)[1][:-len(".log")]) == pod]
    voided = store.list(f"{base}void/")
    if (earlier or voided) and not cause:
        raise SystemExit(f"{len(earlier)} earlier declared runs of pod {pod} and {len(voided)} void markers: a rerun needs --rerun-cause")
    moved = [m["key"] for m in markers if m["code_digest"] != digest or m["environment"] != place]
    final = [k for k in PODS[pod] if state[k]["final"]]
    if moved and final:
        raise SystemExit(f"{moved[0]}: this pod's final draws were read under other code or another environment record; the rest must be read "
                         "by the same code in the same environment record")
    if cause and not (out / "rerun.json").exists():
        P.write_report_once(out / "rerun.json", dict(kind=f"{PROBE}-rerun", pod=pod, cause=cause, earlier=earlier, voided=voided, final=final,
                                                     abandoned=sorted(abandoned), code_digest=digest, rule_sha256=rule_sha256()))
    return [k for k in PODS[pod] if not state[k]["final"] and k not in named]


def mixed_controls(store, base: str, digest: str, place: dict) -> list[str]:
    """Every stored control.json under draws/ and partial/ (both pods) whose code digest or environment record is not ``digest`` / ``place``."""
    out = []
    for folder in ("draws/", "partial/"):
        for key in store.list(f"{base}{folder}"):
            if key.endswith("/control.json"):
                body = T.body_of(store, key)
                if body.get("code_digest") != digest or body.get("environment") != place:
                    out.append(key)
    return out


def recover_draw_of(source: str) -> int:
    m = re.fullmatch(r"(?:partial/\d{8}T\d{6}Zp[01]/draw|draws/draw)(\d+)", source.strip("/"))
    if not m:
        raise SystemExit(f"{source}: partial/<run>/draw<K> or draws/draw<K>")
    return int(m.group(1))


def run_preflight(args) -> int:
    from train_text_to_motion import make_store
    rule = check_declared(args.declared_sha)
    store = make_store(args.store)
    if store.exists(f"{args.prefix.rstrip('/')}/verdict.json"):
        raise SystemExit("the verdict stands: this read is finished (write-once)")
    todo = check_rerun(store, args.prefix, args.pod, code_digest(), P.environment(), args.rerun_cause, Path(args.out_dir),
                       tuple(args.abandoned_run or ()), tuple(args.recover or ()))
    Path(args.todo_file).write_text(" ".join(str(k) for k in todo))
    P.write_report_once(Path(args.out_dir) / "preflight.json", dict(kind=f"{PROBE}-preflight", pod=args.pod, declared_rule_sha256=rule,
                                                                     code_digest=code_digest(), recover=sorted(args.recover or ()), todo=todo))
    print(json.dumps(dict(preflight="clear", pod=args.pod, draws_to_read=len(todo), code_digest=code_digest(), rule_sha256=rule)), flush=True)
    return 0


def run_start(args) -> int:
    """The write-once start marker of this pod's run, before its first declared read; refuses if another marker of this pod appeared
    after the preflight."""
    from datetime import datetime, timezone
    from train_text_to_motion import make_store
    store = make_store(args.store)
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
                                   environment=P.environment(), started_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
                              indent=1, sort_keys=True).encode())
    others = [m["key"] for m in T.started_markers(store, base) if pod_of_run(m["run"]) == pod and m["key"] not in known and m["key"] != key]
    if others:          # two runs of one pod that listed at the same moment: both stop
        raise SystemExit(f"{others[0]}: another start of pod {pod}'s read at the same time")
    print(json.dumps(dict(started=key)), flush=True)
    return 0


def check_others(store, prefix: str, run: str) -> None:
    """Before each draw: any void marker of the read stops this pod. Only a void stops it: a failure of the other pod does not, so one
    transient failure can't stop both pods for good (each pod's own rerun is its preflight's business)."""
    base = prefix.rstrip("/") + "/"
    if pod_of_run(run) is None:
        raise SystemExit(f"--run {run}: <UTC>p<pod>")
    voided = store.list(f"{base}void/")
    if voided:
        raise SystemExit(f"{voided[0]}: the read is void; this pod stops")


def run_others(args) -> int:
    from train_text_to_motion import make_store
    check_others(make_store(args.store), args.prefix, args.run)
    print(json.dumps(dict(others="clear")), flush=True)
    return 0


# ---- the per-draw control ------------------------------------------------------------------------------------------------------

def control_rows(mine: dict, stored: dict) -> dict:
    """The base form of this run (one shard) against W5's stored shard of the same draw and arm, by sign: motion and plans exactly; the own
    likelihoods of ``CONTROL_FORMS`` within ``LIKELIHOOD_TOLERANCE`` with equal token counts. Hypotheses and spotting: counts, report only."""
    theirs = {c["sign"]: c for c in stored["clips"]}
    misses, largest, hyps, spots = [], 0., 0, 0
    if not mine.get("clips"):
        misses.append("no clips")
    for c in mine.get("clips", []):
        s = theirs.get(c["sign"])
        if s is None:
            misses.append(f"{c['sign']}: not in W5's read")
            continue
        if c.get("entries") != s.get("entries"):
            misses.append(f"{c['sign']}: other words")
        if c["motion"].get(FORM) != s["motion"].get(FORM):
            misses.append(f"{c['sign']}: base-form motion differs")
        if (c["plans"].get(VARIANT) or {}).get("predicted") != (s["plans"].get(VARIANT) or {}).get("predicted"):
            misses.append(f"{c['sign']}: base-form plan differs")
        for f in CONTROL_FORMS:
            a, b = (c.get("likelihood") or {}).get(f), (s.get("likelihood") or {}).get(f)
            if a is None or b is None:
                misses.append(f"{c['sign']}: no {f} likelihood")
                continue
            gap = abs(float(a[0]) - float(b[0]))
            largest = max(largest, gap)
            if not gap <= LIKELIHOOD_TOLERANCE or a[2] != b[2]:
                misses.append(f"{c['sign']}: {f} likelihood off by {gap:.2e}")
        hyps += c["hypotheses"].get(FORM) != s["hypotheses"].get(FORM)
        spots += (c.get("spotting") or {}).get(FORM) != (s.get("spotting") or {}).get(FORM)
    return dict(reproduced=not misses, misses=misses[:50], missed=len(misses), clips=len(mine.get("clips", [])),
                largest_likelihood_gap=float(largest), hypotheses_differ=int(hyps), spotting_differs=int(spots))


def run_control(args) -> int:
    from train_text_to_motion import make_store
    store = make_store(args.store)
    plan = json.loads(Path(args.plan).read_bytes())
    d = plan["draws"][str(args.draw)]
    mine = json.loads(Path(args.shard).read_bytes())
    stored = T.pinned_json(store, d["w5_shard_key"], d["w5_shard_sha256"])
    st = (mine.get("settings") or {}).get("round20") or {}
    wrong = []
    want_draw = None if args.draw == SMOKE_DRAW else args.draw          # a10's cache names no draw
    if (st.get("word_cache") or {}).get("sha256") != d["cache_sha256"] or (st.get("word_cache") or {}).get("draw") != want_draw:
        wrong.append("the run's cache is not the draw's")
    if st.get("finger_filter_report") != [list(FILTERS[n]) for n in ("E", "W")]:
        wrong.append(f"the run's finger filters are {st.get('finger_filter_report')}")
    out = dict(kind=f"{PROBE}-control", draw=args.draw, base_arm=plan["base_arm"], smoke=plan["smoke"], code_digest=code_digest(),
               rule_sha256=rule_sha256(), environment=P.environment(), **control_rows(mine, stored))
    if wrong:
        out.update(reproduced=False, misses=wrong + out["misses"], missed=out["missed"] + len(wrong))
    P.write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(control=args.draw, reproduced=out["reproduced"], missed=out["missed"])), flush=True)
    if not out["reproduced"]:
        if args.void_prefix and not plan["smoke"]:
            key = f"{args.void_prefix.rstrip('/')}/draw{args.draw}-{code_digest()}.json"
            if not store.exists(key):
                store.put(key, json.dumps(out, indent=1, sort_keys=True).encode())
        return 3
    return 0


# ---- uploads -------------------------------------------------------------------------------------------------------------------

def upload_rank(rel: str) -> tuple:
    """A recovery's mark first, a run's own notes, then inside a draw its shard, its merged report and control.json last (the draw's commit
    key); verdict.json last of all."""
    name = rel.split("/")[-1]
    if name == "recovered-from.json":
        return (0, rel)
    if name.endswith("-shard0.json"):
        return (2, rel)
    if name.startswith("run-"):
        return (3, rel)
    if name == "control.json":
        return (4, rel)
    if name == "verdict.json":
        return (9, rel)
    return (1, rel)


def ordered_uploads(out_dir: Path, prefix: str) -> list[tuple[Path, str]]:
    paths = [q for q in Path(out_dir).rglob("*") if q.is_file() and q.suffix == ".json" and ".tmp" not in q.name]
    rels = sorted((str(q.relative_to(out_dir)) for q in paths), key=upload_rank)
    return [(Path(out_dir) / rel, f"{prefix.rstrip('/')}/{rel}") for rel in rels]


def run_upload(args) -> int:
    """Everything under ``--out-dir`` to ``--prefix`` in ``upload_rank`` order. Final (default): write-once, refused whole if any key stands;
    ``--partial``: a failure's work, keys already stored left alone."""
    from train_text_to_motion import make_store
    store = make_store(args.store)
    keys = ordered_uploads(Path(args.out_dir), args.prefix)
    if not keys:
        if args.partial:
            print(json.dumps(dict(uploaded=0)), flush=True)
            return 0
        raise SystemExit(f"{args.out_dir}: nothing to upload")
    taken = {k for _, k in keys if store.exists(k)}
    if getattr(args, "resume", False):                # a cut final upload, resumed: stored keys must be byte-identical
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


def merge_quietly(shard: Path, output: Path, log: Path, store: str) -> None:
    """``round15_compose_eval.py merge --report-only`` of one shard, its stdout (which carries figures) to ``log`` on local disk only."""
    import contextlib
    import round15_compose_eval as CE
    with open(log, "a") as f, contextlib.redirect_stdout(f):
        code = CE.main(["merge", "--report-only", "--store", store, "--shard-files", str(shard), "--output-file", str(output)])
    if code:
        raise SystemExit(f"the merge of {shard.name} failed")


def run_recover_draw(args) -> int:
    """A seen draw's first read stands. Only after the declared preflight (its ``preflight.json`` names this source under the declared rule):
    the draw's files from ``--from`` (``partial/<run>/draw<K>`` or a cut ``draws/draw<K>``) and whatever of it ``draws/draw<K>/`` already
    holds (the same name with other bytes refuses); merged here if no report stands; its stored control.json kept as it is (first read
    stands), else the control run on its shard; then a resumed upload to ``draws/draw<K>/`` (stored keys skipped if byte-identical, refused
    if any differs), control.json last. Nothing is read again. Returns the control's status (3: the draw is void) or the upload's."""
    from train_text_to_motion import make_store
    rule = check_declared(args.declared_sha)
    pre = Path(args.preflight_file)
    if not pre.exists():
        raise SystemExit("recover-draw runs only after the declared preflight: no preflight.json")
    body = json.loads(pre.read_bytes())
    if body.get("declared_rule_sha256") != rule or args.source.strip("/") not in [x.strip("/") for x in body.get("recover", [])]:
        raise SystemExit(f"the preflight did not clear {args.source} under the declared rule")
    store = make_store(args.store)
    base = args.prefix.rstrip("/") + "/"
    k = recover_draw_of(args.source)
    if k != args.draw:
        raise SystemExit(f"--from {args.source} is not draw {args.draw}")
    if store.exists(f"{base}draws/draw{k}/control.json"):
        raise SystemExit(f"draw {k} is final")
    files = {}
    for loc in dict.fromkeys((args.source.strip("/"), f"draws/draw{k}")):
        folder = f"{base}{loc}/"
        for key in store.list(folder):
            name = key[len(folder):]
            if "/" in name or not (name.startswith("run-") or name == "control.json") or not name.endswith(".json"):
                continue
            data = store.get(key)
            if name in files and files[name] != data:
                raise SystemExit(f"{name}: two stored copies with other bytes")
            files[name] = data
    shard = [n for n in files if n.endswith("-shard0.json")]
    report = [n for n in files if n.startswith("run-") and not n.endswith("-shard0.json")]
    if len(shard) != 1 or len(report) > 1:
        raise SystemExit(f"draw {k}: needs its one shard (found {sorted(files)})")
    out = Path(args.out_dir) / f"draw{k}"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    if not report:                                       # the read stopped before its merge: merged here, its printed figures to a file
        report = [shard[0][:-len("-shard0.json")] + ".json"]
        merge_quietly(out / shard[0], out / report[0], out.parent / f"merge-draw{k}.log", args.store)
    P.write_report_once(out / "recovered-from.json", dict(kind=f"{PROBE}-recovered", source=args.source.strip("/"), copied=sorted(files)))
    if "control.json" in files:                          # the first control stands, if this code wrote it
        first = json.loads(files["control.json"])
        if first.get("code_digest") != code_digest():
            raise SystemExit(f"draw {k}: its stored control.json was written by other code ({first.get('code_digest')}), not {code_digest()}")
        code = 0 if first.get("reproduced") is True else 3
    else:
        code = run_control(argparse.Namespace(store=args.store, plan=args.plan, draw=k, shard=str(out / shard[0]),
                                              output_file=str(out / "control.json"), void_prefix=args.void_prefix))
    up = run_upload(argparse.Namespace(store=args.store, out_dir=str(out), prefix=f"{base}draws/draw{k}", partial=False, resume=True))
    return code or up


# ---- the verdict ---------------------------------------------------------------------------------------------------------------

def per_clip(shard: dict, signs: list[str]) -> list[dict]:
    rows = {c["sign"]: c for c in shard["clips"]}
    if sorted(rows) != sorted(signs) or len(rows) != len(signs):
        raise SystemExit("a draw's shard holds other clips than the set")
    return [rows[s] for s in signs]


def matrices(shards: dict, signs: list[str], arm: str) -> dict:
    """(K, S) matrices of the per-sentence differences of one arm against the base form, over the draws in ``shards`` (sorted)."""
    f = fingers_form(arm)
    out = {k: [] for k in ("likelihood", "specific", "spotting", "speed_filtered", "speed_base")}
    for k in sorted(shards):
        rows = per_clip(shards[k], signs)
        lik, spec, spot, sf, sb = [], [], [], [], []
        for r in rows:
            a, b = r["likelihood"].get(f), r["likelihood"].get(FORM)
            lik.append(np.nan if a is None or b is None else a[0] - b[0])
            spec.append(np.nan if a is None or b is None else (a[0] - a[1]) - (b[0] - b[1]))
            x, y = (r.get("spotting") or {}).get(f), (r.get("spotting") or {}).get(FORM)
            xr, yr = (x or {}).get("own", {}).get("recall"), (y or {}).get("own", {}).get("recall")
            spot.append(np.nan if xr is None or yr is None else xr - yr)
            speeds = ((r.get("fingers") or {}).get(VARIANT) or {}).get("speed") or {}
            sf.append(np.nan if speeds.get(f) is None else speeds[f])
            sb.append(np.nan if speeds.get(FORM) is None else speeds[FORM])
        for key, values in zip(out, (lik, spec, spot, sf, sb)):
            out[key].append(values)
    return {k: np.array(v, float) for k, v in out.items()}


def twoway_ratio(A: np.ndarray, B: np.ndarray, *, boot: int, seed: int = 0) -> dict:
    """The mean over draws of each draw's ratio of sentence sums, sum A / sum B over sentences with both; the same two-way resamples as
    ``V.twoway_mean``. The 95% upper bound is the 97.5th percentile."""
    ok = np.isfinite(A) & np.isfinite(B)
    a, b = np.where(ok, A, 0.), np.where(ok, B, 0.)
    K, S = A.shape
    per_draw = a.sum(1) / b.sum(1)
    draws, w = V.resamples(K, S, boot, seed)
    with np.errstate(invalid="ignore", divide="ignore"):         # a resample holding none of a draw's sentences: that draw is skipped
        per = (a @ w.T) / (b @ w.T)
    means = np.nanmean(np.take_along_axis(per, draws.T, axis=0), axis=0)
    return dict(ratio=round(float(per_draw.mean()), 6), ci95=[round(float(np.nanpercentile(means, 2.5)), 6), round(float(np.nanpercentile(means, 97.5)), 6)],
                per_draw=[round(float(x), 6) for x in per_draw])


def arm_conditions(m: dict, arm: str, *, boot: int) -> dict:
    """The five conditions of one arm (``m``: its ``matrices``)."""
    level = ALPHA / len(FILTERS)
    lik = V.twoway_mean(m["likelihood"], boot=boot, level=level)
    spec = V.twoway_mean(m["specific"], boot=boot, level=level)
    spot = V.twoway_mean(m["spotting"], boot=boot, level=.025) if np.isfinite(m["spotting"]).any() else None
    speed = twoway_ratio(m["speed_filtered"], m["speed_base"], boot=boot)
    raw, mine = TWO_VIEW["raw"], TWO_VIEW[arm]
    checks = dict(finger_speed=bool(speed["ci95"][1] <= SPEED_RATIO_CAP),
                  two_view_agreement=bool(mine[1] > raw[2]),
                  likelihood_over_blank=bool(lik["lower_adjusted"] > -LIKELIHOOD_MARGIN),
                  sentence_specific=bool(spec["lower_adjusted"] > -SPECIFIC_MARGIN),
                  spotting_guard=bool(spot is not None and spot["ci95"][0] > SPOT_FLOOR))
    return dict(filter=list(FILTERS[arm]), form=fingers_form(arm), checks=checks, passes=all(checks.values()), finger_speed_ratio=speed,
                two_view_agreement=dict(filtered=list(mine), raw=list(raw), source=TWO_VIEW_SOURCE), likelihood_over_blank=lik,
                sentence_specific=spec, spotting=spot)


def adopt(passed: list[str]) -> str | None:
    for name in PREFERENCE:
        if name in passed:
            return name
    return None


def void_reasons(plan: dict, reports: dict, shards: dict, controls: dict, signs: list[str]) -> list[str]:
    wrong = []
    first = None
    for k in sorted(shards):
        c, rep, s = controls.get(k) or {}, reports[k], shards[k]
        if c.get("reproduced") is not True:
            wrong.append(f"draw {k}: its control did not reproduce W5's read")
        if c.get("smoke") or c.get("base_arm") != plan["base_arm"]:
            wrong.append(f"draw {k}: its control is a smoke's or another arm's")
        st, r20 = rep.get("settings") or {}, (rep.get("settings") or {}).get("round20") or {}
        d = plan["draws"][str(k)]
        cache = r20.get("word_cache") or {}
        if cache.get("sha256") != d["cache_sha256"] or cache.get("draw") != k or cache.get("n") != V.CACHE_N or cache.get("no_decoder_gains"):
            wrong.append(f"draw {k}: its cache is not W5's draw {k}, best of {V.CACHE_N}, gains on")
        margin, cap = V.ARMS[plan["base_arm"]]
        if st.get("core_margin") != margin or r20.get("core_squeeze_cap") != cap:
            wrong.append(f"draw {k}: the base arm's options are not {plan['base_arm']}'s")
        if r20.get("finger_filter_report") != [list(FILTERS[n]) for n in ("E", "W")] or r20.get("finger_filter") is not None:
            wrong.append(f"draw {k}: finger filters {r20.get('finger_filter_report')}")
        if (r20.get("sentences") or {}).get("sha256") != SET_SHA or rep.get("signs") != signs:
            wrong.append(f"draw {k}: not the non-rater set in its order")
        if not r20.get("predicted_duration") or st.get("timing") != "sign-fitted" or st.get("recognizer_run") != "sign-recognizer-v2":
            wrong.append(f"draw {k}: timing or recogniser not W5's")
        if s.get("settings") != st:
            wrong.append(f"draw {k}: its shard is not its report's")
        lik = {f: rep["likelihood"]["per_form"].get(f) for f in ("real", "blank")}
        if first is None:
            first = lik
        elif lik != first:
            wrong.append(f"draw {k}: real or blank likelihoods differ from draw {sorted(shards)[0]}'s (another environment)")
    return wrong


def verdict(plan: dict, reports: dict, shards: dict, controls: dict, signs: list[str], *, declared: str, boot: int = BOOT) -> dict:
    """``reports`` / ``shards`` / ``controls``: {draw: merged report / its one shard / its control}; ``declared``: the declared rule's SHA-256.
    Refused: a control under another rule, or draws read by more than one code or by other code than this. A void (a control miss
    included) is written whatever draws are missing; otherwise every declared draw must be there."""
    present = [k for k in DRAWS if k in reports and k in shards and k in controls]
    other_rule = [k for k in present if controls[k].get("rule_sha256") != declared]
    if other_rule:
        raise SystemExit(f"draw {other_rule[0]}: its control names rule {controls[other_rule[0]].get('rule_sha256')}, not the declared {declared}")
    digests = {controls[k].get("code_digest") for k in present}
    if present and digests != {code_digest()}:
        raise SystemExit(f"the draws were read by code {sorted(map(str, digests))}, not this code {code_digest()}")
    missing = [k for k in DRAWS if k not in present]
    if len(signs) != SET_SENTENCES:
        raise SystemExit(f"{len(signs)} sentences, not {SET_SENTENCES}")
    out = dict(kind=f"{PROBE}-verdict", base_arm=plan["base_arm"], w5_verdict=plan["w5_verdict"], draws=list(DRAWS), draws_read=present,
               sentences=len(signs),
               rule=dict(sha256=rule_sha256(), declared_sha256=declared, declared_utc=declared_time(), likelihood_margin=LIKELIHOOD_MARGIN,
                         specific_margin=SPECIFIC_MARGIN, spotting_floor=SPOT_FLOOR, speed_ratio_cap=SPEED_RATIO_CAP, alpha_one_sided=ALPHA,
                         arms=len(FILTERS), level_per_arm=ALPHA / len(FILTERS), bootstrap=boot, preference=list(PREFERENCE)),
               code_digest=code_digest(), note=NOT_DECIDED,
               controls={str(k): dict(reproduced=controls[k].get("reproduced"), missed=controls[k].get("missed"),
                                      hypotheses_differ=controls[k].get("hypotheses_differ"),
                                      largest_likelihood_gap=controls[k].get("largest_likelihood_gap")) for k in present})
    void = void_reasons(plan, {k: reports[k] for k in present}, {k: shards[k] for k in present}, controls, signs)
    if void:
        return dict(out, void=True, void_reasons=void, missing_draws=missing, passed=[], adopted=None,
                    outcome="void: no finger filter is adopted; not retried")
    if missing:
        raise SystemExit(f"draws {missing[:5]} are not final: no verdict")
    arms = {name: arm_conditions(matrices(shards, signs, name), name, boot=boot) for name in FILTERS}
    passed = [n for n in PREFERENCE if arms[n]["passes"]]
    adopted = adopt(passed)
    return dict(out, void=False, arms=arms, passed=passed, adopted=adopted,
                outcome=(f"{adopted} ({fingers_form(adopted)}) is adopted on {plan['base_arm']}" if adopted else "none passes: no finger filter"))


def run_verdict(args) -> int:
    from train_text_to_motion import make_store
    declared = check_declared(args.declared_sha)
    if args.bootstrap != BOOT:
        raise SystemExit(f"--bootstrap {args.bootstrap}: a declared verdict reads the rule's {BOOT} resamples")
    store = make_store(args.store)
    base = args.prefix.rstrip("/") + "/"
    if store.exists(f"{base}verdict.json"):
        raise SystemExit("the verdict stands (write-once)")
    plan = make_plan(store)                              # the same plan every pod used: W5's verdict, its attempts, the caches' hashes
    signs = [r["sign"] for r in T.pinned_json(store, SET_KEY, SET_SHA)["records"]]
    reports, shards, controls = {}, {}, {}
    for k in DRAWS:
        folder = f"{base}draws/draw{k}/"
        if not store.exists(folder + "control.json"):
            continue
        names = [n[len(folder):] for n in store.list(folder)]
        rep = [n for n in names if n.startswith("run-") and not n.endswith("-shard0.json")]
        sh = [n for n in names if n.endswith("-shard0.json")]
        if len(rep) != 1 or len(sh) != 1:
            raise SystemExit(f"{folder}: one merged report and one shard, found {names}")
        reports[k], shards[k] = json.loads(store.get(folder + rep[0])), json.loads(store.get(folder + sh[0]))
        controls[k] = json.loads(store.get(folder + "control.json"))
    out = dict(verdict(plan, reports, shards, controls, signs, declared=declared, boot=args.bootstrap), declared_rule_sha256=declared)
    P.write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(verdict="written", void=out["void"])), flush=True)          # no figure, no adoption, in stdout
    return 2 if out["void"] else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sentence-set")
    s.add_argument("--store", default="r2")
    s.add_argument("--output-file", required=True)
    i = sub.add_parser("inputs")
    i.add_argument("--store", default="r2")
    i.add_argument("--expect-gpu")
    i.add_argument("--set-file", required=True)
    i.add_argument("--upload-set", action="store_true")
    pl = sub.add_parser("plan")
    pl.add_argument("--store", default="r2")
    pl.add_argument("--output-file", required=True)
    pl.add_argument("--sh-file", required=True)
    pl.add_argument("--smoke", action="store_true")
    pre = sub.add_parser("preflight")
    pre.add_argument("--store", default="r2")
    pre.add_argument("--declared-sha", required=True)
    pre.add_argument("--prefix", required=True)
    pre.add_argument("--pod", type=int, required=True, choices=sorted(PODS))
    pre.add_argument("--out-dir", required=True)
    pre.add_argument("--todo-file", required=True)
    pre.add_argument("--rerun-cause")
    pre.add_argument("--abandoned-run", nargs="*")
    pre.add_argument("--recover", nargs="*", help="seen draws (partial/<run>/draw<K> or draws/draw<K>) that recover-draw finishes after this preflight")
    st = sub.add_parser("start")
    st.add_argument("--store", default="r2")
    st.add_argument("--prefix", required=True)
    st.add_argument("--run", required=True)
    st.add_argument("--out-dir", required=True)
    c = sub.add_parser("control")
    c.add_argument("--store", default="r2")
    c.add_argument("--shard", required=True)
    c.add_argument("--draw", type=int, required=True)
    c.add_argument("--plan", required=True)
    c.add_argument("--output-file", required=True)
    c.add_argument("--void-prefix")
    u = sub.add_parser("upload")
    u.add_argument("--store", default="r2")
    u.add_argument("--out-dir", required=True)
    u.add_argument("--prefix", required=True)
    u.add_argument("--partial", action="store_true")
    u.add_argument("--resume", action="store_true", help="a cut final upload: stored keys skipped if byte-identical, refused if any differs")
    r = sub.add_parser("recover-draw")
    r.add_argument("--store", default="r2")
    r.add_argument("--prefix", required=True)
    r.add_argument("--from", dest="source", required=True)
    r.add_argument("--draw", type=int, required=True)
    r.add_argument("--plan", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--void-prefix")
    r.add_argument("--declared-sha", required=True)
    r.add_argument("--preflight-file", required=True, help="this job's declared preflight.json")
    v = sub.add_parser("verdict")
    v.add_argument("--store", default="r2")
    v.add_argument("--prefix", required=True)
    v.add_argument("--declared-sha", required=True)
    v.add_argument("--output-file", required=True)
    v.add_argument("--bootstrap", type=int, default=BOOT)
    ot = sub.add_parser("others", help="before each draw: the read's void markers")
    ot.add_argument("--store", default="r2")
    ot.add_argument("--prefix", required=True)
    ot.add_argument("--run", required=True)
    log = sub.add_parser("upload-log")
    log.add_argument("--store", default="r2")
    log.add_argument("--file", required=True)
    log.add_argument("--key", required=True)
    return p


def main(argv=None) -> int:
    import w3_read as W3
    args = build_parser().parse_args(argv)
    return {"sentence-set": run_sentence_set, "inputs": run_inputs, "plan": run_plan, "preflight": run_preflight, "start": run_start,
            "control": run_control, "upload": run_upload, "recover-draw": run_recover_draw, "verdict": run_verdict, "others": run_others,
            "upload-log": W3.run_upload_log}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
