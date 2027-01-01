"""The grammar read (``reports/grammar_read_rule.md``): the negation headshake N1 judged once on ASLLRP's test partition (Ben), and
the development tools of WF3, withdrawn before declaration.

- **N1** (``signtranslator/grammar/negation_nmm.py``): the negation headshake alone. The declared read's lever.
- **WF3** (``signtranslator/planning/wh_final.py``): wh-final for *where*, *when*, *why*. Its benefit and no-harm figures on ASLLRP
  train and val (``dev``, ``dev-no-harm``) are kept; it failed its no-harm wrist guard there, so the declared read computes nothing of it.

No instrument is trained, reranked or selected on here. Automatic readers cannot judge either lever: instrument v1 reads 48 arm and
hand points and no face or head, so it cannot see N1; it rewards English order (shuffling the composition's words removes 39-51% of its
lead over blank), so it cannot judge WF3; and the DailyMoth fresh sets hold no question at all (dev: 0 of 927 captions end in "?").

The declared read (N1):

- **Trigger agreement (sentence level), ASLLRP test:** the English trigger against the signer's annotated negative marker (coverage)
  and against any signed negation (support: a headshake drawn only where the signer negated, manually or on the face).
- **No harm, dm70 dev:** on RC0 v6's composed captions (draws 221-228, every marked caption): every channel but the face and the head
  rotation unchanged, instrument v1's input arrays and the wrist readings identical, recogniser v2's spotting difference; a marker
  only where the English holds a negation word.

WF3's development tools (not part of the declared read; train and val only):

- **Benefit:** the oracle-lexical order test (``asl_order_stats.planner_check``'s method): the signer's own aligned signs put in
  English order, reordered by WF3, Kendall tau against the signed order.
- **No harm:** the wrist speed and recogniser v2's spotting of the reordered composition against RC0 v6's, on English wh-questions
  that WF3 changes under RC0 v6's own word plan, composed from the left-margin freeze read's stored dm70 dev caches (draws 221-228).

Subcommands:
    python scripts/grammar_read.py dev --pairs-file P --utterances-file U --output-file OUT          (train/val only; the bars' basis)
    python scripts/grammar_read.py power --dev-file DEV --output-file OUT                            (simulation)
    python scripts/grammar_read.py dev-no-harm --partition train|val --pairs-file P --utterances-file U --output-file OUT   (WF3, dev only)
    python scripts/grammar_read.py dev-n1 --output-file OUT                                          (dm70 dev, the n1 phase's figures)
    python scripts/grammar_read.py verdict --phase corpus|n1|decide --declared SHA [--pairs-file P --utterances-file U] --work-dir W
        [--part-sha256 corpus=SHA,n1=SHA]   (decide)

**Data.** ASLLRP (DAI 2) files are read locally and never committed or uploaded (ASLLRP Data Terms of Use, research only). Outputs
hold aggregates only: no English sentence, gloss sequence or utterance id. **The test partition is opened only by ``verdict``,
after the rule file's SHA-256 equals ``--declared``, the rule carries its ``Declared YYYY-MM-DD HH:MM UTC`` line and its code digest
equals this code's, and only if no part of that phase is stored yet (each phase writes a started marker and its part to R2,
write-once, before the local copy; ``decide`` compares the local parts with the stored ones byte for byte).**
"""
from __future__ import annotations

import argparse
import collections
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "wrist_comp")]

RULE_FILE = ROOT / "reports" / "grammar_read_rule.md"
R20 = "acquisition/2026-10-17-v1/youtube-asl-v1/round20"
OUT_PREFIX = f"{R20}/grammar-read"
VERDICT_KEY = f"{OUT_PREFIX}/verdict.json"
PAIRS_SHA256 = "91c9f83f8b43252c488181682a7ad4b54a0c5721dbe08194e6ad56c8595390ce"
UTTERANCES_SHA256 = "e703e6d1ae3b069b38c50eec1c3d8af40e536cff8ca0df0a57bf5220df972a43"
SEED = 20270101
BOOT = 10_000
ALPHA = .025                           # one-sided
Z95 = 1.959963984540054                # two-sided 95% Wilson
# ---- the bars (the rule's sections 5 and 6; code constants, never read from a file) ----------------------------------------------
WF3_MIN_CHANGED = 8
N1_MIN_GOLD = 20
N1_MIN_TRIGGERED = 20
N1_COVERAGE_FLOOR = .70                # Wilson 95% lower bound of recall of the annotated negative marker (the release bar's 70%)
N1_SUPPORT_FLOOR = .70                 # Wilson 95% lower bound of the triggered utterances' share with any signed negation
WRIST_DELTA = {"pooled": .01716, "left": .01763, "right": .02031}      # wrist_guard_history.margin("raw", side), checked in tests
MOTION_MIN_SENTENCES = 5
SPOT_FLOOR = -.02                      # the project's spotting guard (own - partner recall)
N1_SPOT_CHANGED_FLOOR = -.05           # on N1's marked captions (the v7 rule's changed-subset tolerance)
TEST_UTTERANCES = 339                  # ASLLRP test pairs, counted by build_corpus (join counts), never read
MOTION_DRAWS = tuple(range(221, 229))
WF_STAGE_A = f"{R20}/wrist-freeze-read/stage-a"
FREEZE = "R+P+L+FL0.1"
#: the left-margin freeze read's stored stage-A objects this read reuses, each at its SHA-256 (the stage-A verdict is 4d04f895...)
STAGE_A_PLAN_SHA256 = "7421e753330b1f9470fe1660456af57257d769f080e8a97bcca9beb6eb35cbc1"
STAGE_A_RUN_SHA256 = {
    221: "d01a6eb1af764788afef4a67332c0d7cab8c94ee1ff23726bfcf187bd9f10019", 222: "82be898ea18408c3ad37da655ee4dd26168a4396f5c891ed12c15834adde27c6",
    223: "d30767b2d764b77c6aac7e85ecab692a6694134becb90df0ee364aff0ed4a0d4", 224: "a40c809113c0a97183e56cce4f5fcaa06cdb1d218ecd205a3fa5c4677c8bba21",
    225: "7df3086d4747d07303273ae79ed294017790d55de2df1bd44730007315e0745d", 226: "c73c78393477e1ff49d6fd88722ed2e0a505347f6fee87e7cfaf4a9137057b95",
    227: "7a71cd97e4a53b67be6300a5b3b57e2b954955b6948464ad8628dc17b09c0a6a", 228: "6ca3ff3f16504180bddfa4aaca3f832b493967df0bdccdd282cee7f6f079699f"}
EXTRA_FILES = ("scripts/wrist_comp/engine.py", "scripts/wrist_comp/stage_guard.py")
VARIANT = {"freeze": {"left": .1}}


# ---- small statistics ----------------------------------------------------------------------------------------------------------

def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0., c - h), min(1., c + h)


def boot_lower(values, *, boot: int = BOOT, seed: int = SEED, alpha: float = ALPHA) -> float | None:
    """One-sided (1 - alpha) percentile-bootstrap lower bound of the mean (resampling units)."""
    v = [float(x) for x in values]
    if len(v) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(v, k=len(v))) for _ in range(boot))
    return means[int(math.floor(alpha * boot))]


def boot_ci(values, *, boot: int = BOOT, seed: int = SEED) -> list[float] | None:
    v = [float(x) for x in values]
    if len(v) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(v, k=len(v))) for _ in range(boot))
    return [means[int(.025 * boot)], means[int(.975 * boot) - 1]]


# ---- the corpus ----------------------------------------------------------------------------------------------------------------

def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_inputs(pairs_file, utterances_file) -> tuple[list, list]:
    for path, want in ((pairs_file, PAIRS_SHA256), (utterances_file, UTTERANCES_SHA256)):
        got = sha256_file(path)
        if got != want:
            raise SystemExit(f"{path}: SHA-256 {got}, not the pinned {want}")
    return json.loads(Path(pairs_file).read_text())["pairs"], json.loads(Path(utterances_file).read_text())["items"]


@contextmanager
def partitions(names: tuple):
    """``asllrp_gloss_corpus.build_corpus`` reading ``names`` (restored on exit)."""
    import asllrp_gloss_corpus as agc
    old = agc.READ_PARTITIONS
    agc.READ_PARTITIONS = tuple(names)
    try:
        yield agc
    finally:
        agc.READ_PARTITIONS = old


def corpus_items(pairs, utterances, names: tuple) -> list[dict]:
    """``asl_order_stats.analyse`` of every record of the ``names`` partitions (and none other)."""
    import asl_order_stats as st
    with partitions(names) as agc:
        records, _ = agc.build_corpus(utterances, pairs)
    bad = sorted({r["partition"] for r in records} - set(names))
    if bad:
        raise SystemExit(f"records of {bad} reached the analysis")
    return [st.analyse(r) for r in records]


# ---- WF3: the oracle-lexical order test ----------------------------------------------------------------------------------------

def wf3_rows(items) -> list[dict]:
    """Per utterance with at least two aligned signs: tau of the English order and of WF3's order against the signed order, whether
    WF3 changed the order, and the wh-words it moved (``asl_order_stats.planner_check``'s construction, with ``wh_final.wf3_order``)."""
    import asl_order_stats as st
    from signtranslator.planning import wh_final as WF
    out = []
    for it in items:
        if len(it["aligned"]) < 2:
            continue
        units_eng = sorted(range(len(it["units"])), key=lambda k: (it["eng_pos"][it["aligned"][k]], k))
        units = [it["units"][k] for k in units_eng]
        order, rec = WF.wf3_order(it["rec"]["english"], units)
        english = list(units_eng)
        reordered = [units_eng[k] for k in order]
        tb, tw = st.tau_against_gold(english), st.tau_against_gold(reordered)
        out.append(dict(changed=list(order) != list(range(len(units))), tau_english=tb, tau_wf3=tw, delta=tw - tb,
                        wh=sorted({w for s in rec["sentences"] for w in s["wh"]}), rejected=len(rec["rejected"])))
    return out


def full_wh_rows(items) -> list[dict]:
    """Report only: the unrestricted wh_final rule (every wh-word), the same construction."""
    import asl_order_stats as st
    from signtranslator.planning import asl_order as AO
    out = []
    for it in items:
        if len(it["aligned"]) < 2:
            continue
        units_eng = sorted(range(len(it["units"])), key=lambda k: (it["eng_pos"][it["aligned"][k]], k))
        units = [it["units"][k] for k in units_eng]
        plan = AO.plan(it["rec"]["english"], units, rules=AO.Rules.only("wh_final"))
        tb = st.tau_against_gold(list(units_eng))
        tw = st.tau_against_gold([units_eng[k] for k in plan.order])
        out.append(dict(changed=list(plan.order) != list(range(len(units))), delta=tw - tb))
    return out


def wf3_summary(rows: list[dict], *, boot: int = BOOT) -> dict:
    changed = [r for r in rows if r["changed"]]
    deltas = [r["delta"] for r in changed]
    per_word = collections.defaultdict(lambda: dict(moved=0, up=0, down=0, same=0))
    for r in changed:
        for w in r["wh"] or ["?"]:
            d = per_word[w]
            d["moved"] += 1
            d["up" if r["delta"] > 1e-9 else "down" if r["delta"] < -1e-9 else "same"] += 1
    all_d = [r["delta"] for r in rows]
    return dict(utterances=len(rows), changed=len(changed),
                changed_mean_delta=round(statistics.fmean(deltas), 4) if deltas else None,
                changed_lower=round(boot_lower(deltas, boot=boot), 4) if len(deltas) >= 2 else None,
                changed_ci95=[round(x, 4) for x in boot_ci(deltas, boot=boot)] if len(deltas) >= 2 else None,
                all_mean_delta=round(statistics.fmean(all_d), 4) if all_d else None,
                all_ci95=[round(x, 4) for x in boot_ci(all_d, boot=boot)] if len(all_d) >= 2 else None,
                up=sum(d > 1e-9 for d in deltas), down=sum(d < -1e-9 for d in deltas), same=sum(abs(d) <= 1e-9 for d in deltas),
                exact_english=sum(r["tau_english"] == 1 for r in rows), exact_wf3=sum(r["tau_wf3"] == 1 for r in rows),
                rejected_questions=sum(r["rejected"] for r in rows), per_word=dict(sorted(per_word.items())))


def binomial_upper(k: int, n: int) -> float:
    """P(X >= k) for X ~ Binomial(n, 1/2): the exact one-sided sign test's p-value."""
    return sum(math.comb(n, j) for j in range(k, n + 1)) / 2 ** n if n else 1.


def wf3_primary(summary: dict) -> dict:
    """The rule's section 5: at least WF3_MIN_CHANGED changed utterances whose tau moved (up or down), the exact one-sided sign test
    of up against down below ALPHA, and the mean tau gain over the changed utterances above 0. (A percentile-bootstrap bound of the
    mean alone passed 10% of simulated studies at a true mean of 0 with about 13 skewed gains, so the sign test is added, and both must
    hold: reports/grammar_read_power.json.)"""
    up, down = summary["up"], summary["down"]
    n = up + down
    if n < WF3_MIN_CHANGED:
        return dict(passed=False, resolved=False, reason=f"{n} changed utterances whose tau moved, fewer than {WF3_MIN_CHANGED}")
    p = binomial_upper(up, n)
    lo = summary["changed_lower"]
    ok = p < ALPHA and lo is not None and lo > 0
    return dict(passed=ok, resolved=True, sign_test_p=float(f"{p:.6g}"), sign_test_passed=p < ALPHA, mean_lower_passed=lo is not None and lo > 0,
                reason=f"up {up}, down {down}: sign test p {p:.4g} ({'<' if p < ALPHA else '>='} {ALPHA}); "
                       f"mean gain's one-sided 97.5% lower bound {lo}")


# ---- N1: trigger agreement -----------------------------------------------------------------------------------------------------

def n1_rows(items) -> list[dict]:
    from signtranslator.grammar import nmm_layer as NL
    out = []
    for it in items:
        text = it["rec"]["english"]
        trig = any(s.marker == "negation" for s in NL.english_scopes(text))
        gold = any(m.get("tier") == "negative" for m in it["rec"]["markers"])     # the raw tiers: a marker without a token span counts
        manual = any(c == "negation" for c in it["classes"])
        out.append(dict(triggered=trig, negative_marker=gold, manual_negation=manual))
    return out


def n1_summary(rows: list[dict]) -> dict:
    gold = [r for r in rows if r["negative_marker"]]
    trig = [r for r in rows if r["triggered"]]
    cov_k = sum(r["triggered"] for r in gold)
    sup_k = sum(r["negative_marker"] or r["manual_negation"] for r in trig)
    anyneg = [r for r in rows if r["negative_marker"] or r["manual_negation"]]
    none = [r for r in rows if not (r["negative_marker"] or r["manual_negation"])]
    return dict(utterances=len(rows), negative_marker=len(gold), triggered=len(trig),
                coverage=dict(k=cov_k, n=len(gold), share=round(cov_k / len(gold), 4) if gold else None,
                              wilson95=[round(x, 4) for x in wilson(cov_k, len(gold))] if gold else None),
                support=dict(k=sup_k, n=len(trig), share=round(sup_k / len(trig), 4) if trig else None,
                             wilson95=[round(x, 4) for x in wilson(sup_k, len(trig))] if trig else None),
                any_negation_recall=dict(k=sum(r["triggered"] for r in anyneg), n=len(anyneg)),
                triggered_without_any_negation=dict(k=len(trig) - sup_k, n=len(trig)),
                marker_precision_report_only=dict(k=sum(r["negative_marker"] for r in trig), n=len(trig),
                                                  wilson95=[round(x, 4) for x in wilson(sum(r["negative_marker"] for r in trig), len(trig))]
                                                  if trig else None),
                false_trigger_rate_on_unnegated=dict(k=sum(r["triggered"] for r in none), n=len(none)))


def n1_primary(summary: dict) -> dict:
    """The rule's section 6: coverage's and support's Wilson 95% lower bounds at least their floors, with enough utterances."""
    cov, sup = summary["coverage"], summary["support"]
    if cov["n"] < N1_MIN_GOLD or sup["n"] < N1_MIN_TRIGGERED:
        return dict(passed=False, resolved=False, reason=f"{cov['n']} marked, {sup['n']} triggered: too few")
    c_ok, s_ok = cov["wilson95"][0] >= N1_COVERAGE_FLOOR, sup["wilson95"][0] >= N1_SUPPORT_FLOOR
    return dict(passed=c_ok and s_ok, resolved=True, coverage_passed=c_ok, support_passed=s_ok,
                reason=f"coverage lower {cov['wilson95'][0]} vs {N1_COVERAGE_FLOOR}, support lower {sup['wilson95'][0]} vs {N1_SUPPORT_FLOOR}")


def pinned(store, key: str, sha: str) -> bytes:
    raw = store.get(key)
    if hashlib.sha256(raw).hexdigest() != sha:
        raise SystemExit(f"{key} is not its pinned bytes")
    return raw


# ---- composition (the left-margin freeze read's engine and stored stage-A caches: RC0 v6 = R+P+L+FL0.1, finger filter E) -------------

class Engine:
    """The engine's text resources and bundle (``meaning_pack_read.resources``, ``stacked_read.bundle``, T*'s check), the stored
    stage-A plan's core margin and finger filter, and, per draw, the generator's word states of the stored caches."""

    def __init__(self, store):
        import meaning_pack_read as MPR
        import stacked_read as S
        import timing_floor_cap_read as TFC
        self.store = store
        self.res = MPR.resources(store)
        self.b = S.bundle(store, self.res)
        TFC.check_bundle(self.b)
        plan = json.loads(pinned(store, f"{WF_STAGE_A}/inputs/plan.json", STAGE_A_PLAN_SHA256))
        self.hz, self.order = plan["finger"]
        self.margin = float(plan["base_options"][plan["base_options"].index("--core-margin") + 1])
        self._draw, self._states = None, None

    def run(self, draw: int) -> dict:
        return json.loads(pinned(self.store, f"{WF_STAGE_A}/draws/draw{draw}/run-draw{draw}.json", STAGE_A_RUN_SHA256[draw]))

    def states(self, draw: int) -> dict:
        import stacked_read as S
        if self._draw != draw:
            run = self.run(draw)
            states = {}
            for part in ("stacked", "timed", "extra"):
                st, _ = S.load_cache_states(self.store, run["caches"][part]["key"], run["caches"][part]["sha256"])
                states.update(st)
            self._draw, self._states = draw, states
        return self._states

    def compose(self, draw: int, words, groups, frames: int, sid: str):
        """(pre-filter state, filtered state, frame plan) of ``words`` at ``frames``: ``engine.compose_variant`` with FL0.1, the frame
        plan recomputed exactly as it plans (``round15_stage2._fitted`` on ``plan_words``' weights) and checked against its record."""
        import engine as ENG
        import round15_stage2 as r2
        from signtranslator.generation.composition_v2 import finger_filter_state
        st, vr = ENG.compose_variant(self.b, self.res, self.states(draw), list(words), list(groups), int(frames), VARIANT,
                                     margin=self.margin, sample_id=sid)
        planned = r2.plan_words(list(words), self.b["plan_model"], self.res["vocab"])
        fp = r2._fitted(dict(weights=planned["weights"]), range(len(words)), self.b["model"], int(frames) / 24.)
        if [int(x) for x in fp["cores"]] != vr["cores"] or [int(x) for x in fp["gaps"]] != vr["gaps"] or fp["frames"] != vr["frames"]:
            raise SystemExit("the recomputed frame plan is not the engine's")
        return st, finger_filter_state(st, self.hz, order=self.order), fp


class Spotter:
    """Recogniser v2's own-word and partner recall (``round15_compose_eval.SPOT``), as every declared read spots."""

    def __init__(self, store):
        import validate_sign_recognizer as vsr
        self.model, labels, _ = vsr.load_model(store, "sign-recognizer-v2", "cpu")
        self.labels = set(labels)
        self.index = {g: k for k, g in enumerate(labels)}

    def recall(self, state, own_text: str, other_text: str) -> tuple[float, float]:
        import round15_compose_eval as CE
        import sentence_word_spotting as sws
        from evaluate_text_to_motion import at_rate
        pred = sws.window_predictions(self.model, at_rate(state, CE.FPS), "cpu", windows=CE.SPOT["windows"], hop=CE.SPOT["hop"],
                                      k=CE.SPOT["top_k"])
        own = sws.score_form([pred], [sws.sentence_labels(own_text, self.labels)], self.index)[0]["recall"]
        other = sws.score_form([pred], [sws.sentence_labels(other_text, self.labels)], self.index)[0]["recall"]
        return float(own or 0.), float(other or 0.)


def wrist_raw(state) -> dict:
    import round15_compose_eval as CE
    return {s: float(v) for s, v in CE.span_readings(state)["raw"].items()}


# ---- WF3 no harm: motion and spotting on the partition's English wh-questions --------------------------------------------------

def wf3_questions(texts: list[str], eng: Engine) -> tuple[list[dict], dict]:
    """The questions WF3 changes under RC0 v6's word plan: (candidates with v6's words, groups and frames and WF3's order, counts)."""
    import lexical_miss_read as LMR
    import wrist_freeze_read as WFR
    from signtranslator.grammar import nmm_layer as NL
    from signtranslator.planning import wh_final as WF
    out, counts = [], collections.Counter()
    for t in texts:
        if not any(s.marker == "wh" for s in NL.english_scopes(t)):
            continue
        counts["wh_questions"] += 1
        x = WFR.timing_record(t, eng.res, eng.b, "tstar")["forms"][FREEZE]
        if not x["words"]:
            counts["no_word"] += 1
            continue
        rows, words, groups = LMR.selection(t, eng.res, LMR.ARM)
        if list(words) != list(x["words"]) or list(groups) != list(x["groups"]) or any(g is not None for g in groups):
            raise SystemExit("RC0 v6's words differ between the selection and the timing record")
        order, rec = WF.wf3_plan(t, rows, list(words))
        if not rec["moved"]:
            counts["unchanged"] += 1
            continue
        counts["changed"] += 1
        out.append(dict(text=t, words=list(words), groups=list(groups), frames=int(x["frames"]), order=list(order)))
    return out, dict(counts)


def wf3_no_harm(texts: list[str], store, *, draws=MOTION_DRAWS, log=print) -> dict:
    """Per changed question that every draw's caches cover: v6 and WF3 (the same words reordered, at v6's frames), each draw; the
    per-question means over draws of the raw wrist readings (v6's level and WF3 − v6) and of the spotting difference (own − partner
    recall; the partner is the next covered question, cyclic). Aggregates only."""
    eng = Engine(store)
    cands, counts = wf3_questions(texts, eng)
    for d in draws:
        st = eng.states(d)
        for c in cands:
            c["covered"] = c.get("covered", True) and all(w in st for w in c["words"])
    cov = [c for c in cands if c["covered"]]
    counts["covered"] = len(cov)
    spot = Spotter(store)
    rows = [dict(level={s: [] for s in WRIST_DELTA}, diff={s: [] for s in WRIST_DELTA}, spot=[], cores_min=[]) for _ in cov]
    for d in draws:
        for k, c in enumerate(cov):
            sid = f"grammar-read-wf3:{k}"
            _, v6, fp6 = eng.compose(d, c["words"], c["groups"], c["frames"], sid)
            ww, gg = [c["words"][i] for i in c["order"]], [c["groups"][i] for i in c["order"]]
            _, w3, fp3 = eng.compose(d, ww, gg, c["frames"], sid)
            if len(w3.timestamps) != len(v6.timestamps):
                raise SystemExit("WF3 changed the length")
            a, z = wrist_raw(v6), wrist_raw(w3)
            partner = cov[partner_index(k, len(cov))]["text"]
            o6, p6 = spot.recall(v6, c["text"], partner)
            o3, p3 = spot.recall(w3, c["text"], partner)
            r = rows[k]
            for s in WRIST_DELTA:
                r["level"][s].append(a[s])
                r["diff"][s].append(z[s] - a[s])
            r["spot"].append((o3 - p3) - (o6 - p6))
            # each word's core under WF3 against its own core under v6 (the T* floor holds on v6's cores)
            c6 = {c["words"][i]: int(fp6["cores"][i]) for i in range(len(c["words"]))}
            r["cores_min"].append(min(int(fp3["cores"][j]) / max(c6[w], 1) for j, w in enumerate(ww)))
        log(f"draw {d}: {len(cov)} questions", flush=True)
    per = [dict(level={s: statistics.fmean(v) for s, v in r["level"].items()}, diff={s: statistics.fmean(v) for s, v in r["diff"].items()},
                spot=statistics.fmean(r["spot"]), cores_min=min(r["cores_min"])) for r in rows]
    return dict(counts=counts, questions=per)


def wf3_guard(nh: dict, *, boot: int = BOOT) -> dict:
    """The rule's section 5 (no harm): at least MOTION_MIN_SENTENCES composed questions; the wrist guard
    (``wrist_guard_history.side_rule``: v6's level on these questions against the real-signer span, the one-sided 97.5% bounds of
    WF3 − v6, delta) on the raw pooled, left and right readings; and spotting's mean difference at least SPOT_FLOOR."""
    import wrist_guard_history as WGH
    q = nh["questions"]
    out = dict(counts=nh["counts"], questions=len(q))
    if len(q) < MOTION_MIN_SENTENCES:
        return dict(out, passed=False, resolved=False, reason=f"{len(q)} composed questions, fewer than {MOTION_MIN_SENTENCES}")
    ok = True
    for s in WRIST_DELTA:
        diffs = [x["diff"][s] for x in q]
        lo, hi = boot_one_sided(diffs, boot=boot)
        base = statistics.fmean(x["level"][s] for x in q)
        side, holds = WGH.side_rule(base, lo, hi, WGH.span()["raw"][s], WGH.margin("raw", s))
        out[s] = dict(base=round(base, 5), mean=round(statistics.fmean(diffs), 5), lower=round(lo, 5), upper=round(hi, 5),
                      side=side, delta=WGH.margin("raw", s), passed=holds)
        ok = ok and holds
    sp = [x["spot"] for x in q]
    out["spotting"] = dict(mean=round(statistics.fmean(sp), 5), ci95=[round(v, 5) for v in boot_ci(sp, boot=boot)],
                           floor=SPOT_FLOOR, passed=statistics.fmean(sp) >= SPOT_FLOOR)
    out["cores_min_ratio"] = round(min(x["cores_min"] for x in q), 4)
    passed = ok and out["spotting"]["passed"]
    return dict(out, passed=passed, resolved=True)


def boot_one_sided(values, *, boot: int = BOOT, seed: int = SEED) -> tuple[float, float]:
    """(2.5th, 97.5th) percentiles of the bootstrap mean over units: the one-sided 97.5% lower and upper bounds."""
    v = [float(x) for x in values]
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(v, k=len(v))) for _ in range(boot))
    return means[int(math.floor(ALPHA * boot))], means[int(math.ceil((1 - ALPHA) * boot)) - 1]


# ---- N1 on dm70 dev: construction, instrument identity and spotting ------------------------------------------------------------

def dev_records(store) -> list[dict]:
    import dm70_fresh_set as F
    key, sha = F.FINAL_SETS["dm70-fresh-v1-dev"]
    return json.loads(pinned(store, key, sha))["records"]


def english_negation_word(text: str) -> bool:
    """An independent check of the English (not ``nmm_layer``'s trigger): a negation word of ``content_words.NEGATION`` (not, no, never,
    nothing, nobody, none, cannot and every n't contraction, spaced fragments included) or any token ending in n't."""
    from signtranslator.eval.content_words import NEGATION_WORDS
    from signtranslator.generation.compositional import normalise
    return any(t in NEGATION_WORDS or t.endswith("n't") for t in normalise(text))


def partner_index(i: int, n: int) -> int:
    """The spotting partner of caption ``i`` of ``n``: the next one, cyclic (the stored readings' partner in the natural stratum:
    ``timed_vocab_read.stratum_maps`` with one stratum)."""
    return (i + 1) % n


def n1_caption_problems(st, out, stored: dict, stored_digest_ok: bool, v6_recall: tuple[float, float]) -> list[str]:
    """The identity and reproduction checks of one marked caption on one draw (empty: all hold): RC0 v6's pre-filter digest is the
    stored one; recogniser v2's own and partner recall of v6 are the stored readings; N1 leaves every channel but face and head, instrument
    v1's input (``keypoints2d.from_state``) and the six wrist readings as they were."""
    import numpy as np
    import round15_compose_eval as CE
    from signtranslator.data.keypoints2d import from_state
    from signtranslator.grammar import negation_nmm as N1
    out_ = []
    if not stored_digest_ok:
        out_.append("RC0 v6's digest is not the stored one")
    if abs(v6_recall[0] - float(stored["recall"] or 0.)) > 1e-9 or abs(v6_recall[1] - float(stored["recall_mismatched"] or 0.)) > 1e-9:
        out_.append("recogniser v2 does not reproduce the stored reading of RC0 v6")
    diff = N1.manual_identity(st, out)
    if diff:
        out_.append(f"channels differ: {diff}")
    p0, v0 = from_state(st)
    p1, v1 = from_state(out)
    if not (np.array_equal(p0, p1) and np.array_equal(v0, v1)):
        out_.append("instrument v1's input differs")
    if CE.span_readings(st) != CE.span_readings(out):
        out_.append("a wrist reading differs")
    return out_


def n1_dm70(store, *, draws=MOTION_DRAWS, log=print) -> dict:
    """Every dm70 dev caption, text level: N1's negation markers on RC0 v6's plan words, a problem wherever the English holds no
    negation word (``english_negation_word``, independent of the trigger). On each draw, every marked caption: RC0 v6 re-composed from
    the stored caches, then N1, and ``n1_caption_problems``; recogniser v2's spotting difference (N1 - v6, own minus partner recall,
    the partner ``partner_index``). Aggregates only."""
    import lexical_miss_read as LMR
    import stacked_read as S
    from signtranslator.generation import wrist_composition as WC
    from signtranslator.grammar import negation_nmm as N1
    from signtranslator.grammar import nmm_layer as NL
    from signtranslator.planning import wh_final as WF
    eng = Engine(store)
    records = dev_records(store)
    texts = [r["text"] for r in records]
    n = len(texts)
    counts = collections.Counter()
    problems: list[str] = []
    marked = []
    run0 = eng.run(draws[0])
    if [r["id"] for r in run0["rows"]] != ["dm70-" + Path(r["clip"]).stem for r in records]:
        raise SystemExit("the stored draw's rows are not the dev set's records in order")
    for i, t in enumerate(texts):
        rows, words, groups = LMR.selection(t, eng.res, LMR.ARM)
        if list(words) != list(run0["rows"][i]["forms"][FREEZE]["words"]):
            raise SystemExit(f"caption {i}: the selection's words are not the stored plan's")
        triggered = any(s.marker == "negation" for s in NL.english_scopes(t))
        counts["english_triggered"] += triggered
        counts["english_negation_word"] += english_negation_word(t)
        counts["wf3_changed"] += bool(words) and WF.wf3_plan(t, rows, list(words))[1]["moved"]
        scopes, _ = N1.negation_scopes(t, rows, list(words)) if words else ([], [])
        if scopes and not english_negation_word(t):
            problems.append(f"caption {i}: a negation marker without an English negation word")
        counts["triggered_unplaced"] += bool(triggered and not scopes)
        if scopes:
            marked.append(dict(i=i, rows=rows, words=list(words)))
    counts["marked"] = len(marked)
    spot = Spotter(store)
    per = {m["i"]: [] for m in marked}
    for d in draws:
        run = eng.run(d)
        for m in marked:
            i = m["i"]
            f = run["rows"][i]["forms"][FREEZE]
            if list(f["words"]) != m["words"]:
                raise SystemExit(f"draw {d}, caption {i}: the stored words differ between draws")
            pre, st, fp = eng.compose(d, f["words"], f["groups"], f["frames"], f"round15-eval-{S.VARIANT}@predicted:{i}")
            out, rec = N1.apply_negation(st, fp, texts[i], m["rows"], m["words"])
            counts["headshakes"] += bool(rec["markers"])
            partner = texts[partner_index(i, n)]
            o6, q6 = spot.recall(st, texts[i], partner)
            o1, q1 = spot.recall(out, texts[i], partner)
            problems += [f"draw {d}, caption {i}: {x}" for x in
                         n1_caption_problems(st, out, f, WC.state_digest(pre) == f["state_sha256"], (o6, q6))]
            per[i].append((o1 - q1) - (o6 - q6))
            counts["peak_yaw_max_mdeg"] = max(counts["peak_yaw_max_mdeg"], int(round(1000 * (rec.get("peak_yaw_deg") or 0))))
        log(f"draw {d}: {len(marked)} marked captions", flush=True)
    diffs = [statistics.fmean(v) for v in per.values()]
    return dict(captions=n, draws=list(draws), counts=dict(counts), problems=problems[:50], problem_count=len(problems),
                spot_changed=diffs)


def n1_guard(nd: dict, *, boot: int = BOOT) -> dict:
    """The rule's section 6 (no harm): no construction, identity or reproduction problem; recogniser v2's spotting difference
    (N1 − v6) at least SPOT_FLOOR on the whole dev set (unmarked captions are exactly 0) and at least N1_SPOT_CHANGED_FLOOR on the
    marked captions."""
    d = nd["spot_changed"]           # no marked caption: both spotting differences are 0 and pass (nothing was drawn)
    whole = sum(d) / nd["captions"]
    changed = statistics.fmean(d) if d else 0.
    out = dict(problem_count=nd["problem_count"], marked=len(d), spot_whole=round(whole, 5), spot_changed=round(changed, 5),
               spot_changed_ci95=[round(v, 5) for v in boot_ci(d, boot=boot)] if len(d) >= 2 else None,
               spot_floor=SPOT_FLOOR, spot_changed_floor=N1_SPOT_CHANGED_FLOOR)
    passed = nd["problem_count"] == 0 and whole >= SPOT_FLOOR and changed >= N1_SPOT_CHANGED_FLOOR
    return dict(out, passed=passed)


# ---- entry points --------------------------------------------------------------------------------------------------------------

def rule_sha256() -> str:
    return sha256_file(RULE_FILE)


def rule_head() -> str:
    """The rule file's first 4,000 bytes."""
    return RULE_FILE.read_bytes()[:4000].decode("utf-8", errors="ignore")


def declared_time() -> str | None:
    m = re.search(r"Declared (\d{4}-\d\d-\d\d \d\d:\d\d) UTC", rule_head())
    return m.group(1) if m else None


def pinned_code_digest() -> str | None:
    """The code digest the declared rule names (``Code digest: <64 hex>`` in its first 4,000 bytes)."""
    m = re.search(r"Code digest: `?([0-9a-f]{64})`?", rule_head())
    return m.group(1) if m else None


def check_declared(sha: str | None) -> str:
    if not sha or sha != rule_sha256():
        raise SystemExit(f"the rule's SHA-256 is {rule_sha256()}, not the declared {sha}")
    head = rule_head()
    if re.search(r"draft", head, flags=re.I):
        raise SystemExit("the rule's first 4,000 bytes hold the word 'draft'")
    if re.search(r"not yet declared", head, flags=re.I):
        raise SystemExit("the rule's first 4,000 bytes still say it is not yet declared")
    if declared_time() is None:
        raise SystemExit("the rule carries no 'Declared YYYY-MM-DD HH:MM UTC' line")
    if pinned_code_digest() != code_digest():
        raise SystemExit(f"the rule names code digest {pinned_code_digest()}, this code is {code_digest()}")
    return sha


@__import__("functools").lru_cache(maxsize=1)
def code_digest() -> str:
    from signtranslator.eval import provenance
    return provenance.code_digest(extra_files=EXTRA_FILES)


class Guarded:
    """R2 through the left-margin freeze read's stage-A guard (``wrist_freeze_read.allowed``: of the fresh sets the dev set only,
    never the test set or FLEURS; no protected set, How2Sign c00 or test), minus that read's stage B, the fresh baseline's prefix and
    the v7 read's prefix; writes write-once under this read's prefix only."""

    REFUSED_PREFIXES = (f"{R20}/wrist-freeze-read/stage-b", f"{R20}/fresh-baseline-read", f"{R20}/dm-v7-read")

    def __init__(self, inner, writer=None) -> None:
        import wrist_freeze_read as WFR
        WFR.configure("A", inner)
        self._s, self._w, self._allowed = inner, writer if writer is not None else inner, WFR.allowed

    def check(self, key: str) -> None:
        if key.startswith(f"{OUT_PREFIX}/"):
            return
        if key.startswith(self.REFUSED_PREFIXES) or not self._allowed(key):
            raise SystemExit(f"{key}: outside what the grammar read may open")

    def get(self, key: str) -> bytes:
        self.check(key)
        return self._s.get(key)

    def exists(self, key: str) -> bool:
        self.check(key)
        return self._s.exists(key)

    def list(self, prefix: str) -> list:
        if any(r.startswith(prefix) for r in self.REFUSED_PREFIXES):       # a listing that would name refused keys
            raise SystemExit(f"{prefix}: a listing over a refused prefix")
        self.check(prefix)
        return self._s.list(prefix)

    def stored(self, key: str) -> bytes | None:
        """This read's own stored object (the raw store, not the cache), or None."""
        if not key.startswith(f"{OUT_PREFIX}/"):
            raise SystemExit(f"{key}: not this read's")
        return self._w.get(key) if self._w.exists(key) else None

    def put(self, key: str, payload: bytes) -> str:
        if not key.startswith(f"{OUT_PREFIX}/"):
            raise SystemExit(f"{key}: this read writes under {OUT_PREFIX}/ only")
        if self._w.exists(key):
            raise SystemExit(f"{key} exists: write-once")
        return self._w.put(key, payload)


def open_store(spec: str = "r2"):
    """The guarded store over R2 read through the local object cache (``rc_translate``'s work directory): every object is checked by
    its key's own SHA-256 pins where the callers pin them, exactly as on a plain store."""
    from rc_translate import CachingStore, DEFAULT_WORK_DIR
    from train_text_to_motion import make_store
    inner = make_store(spec)
    return Guarded(CachingStore(inner, DEFAULT_WORK_DIR / "objects") if spec == "r2" else inner, writer=inner)


def run_dev(args) -> int:
    pairs, utterances = load_inputs(args.pairs_file, args.utterances_file)
    items = corpus_items(pairs, utterances, ("train", "val"))
    out = dict(kind="grammar-read-dev", note="ASLLRP train/val aggregates only (test not read); no sentence, gloss or id",
               seed=SEED, boot=args.boot)
    for part in ("train", "val"):
        sub = [i for i in items if i["rec"]["partition"] == part]
        rows = wf3_rows(sub)
        out[part] = dict(wf3=wf3_summary(rows, boot=args.boot), wf3_primary=wf3_primary(wf3_summary(rows, boot=args.boot)),
                         wf3_deltas_changed=sorted(round(r["delta"], 6) for r in rows if r["changed"]),
                         full_wh=dict(changed=sum(r["changed"] for r in full_wh_rows(sub)),
                                      mean_delta_all=round(statistics.fmean([r["delta"] for r in full_wh_rows(sub)]), 4)),
                         n1=n1_summary(n1_rows(sub)))
        out[part]["n1_primary"] = n1_primary(out[part]["n1"])
    write_once(args.output_file, out)
    return 0


def run_dev_no_harm(args) -> int:
    """Before declaration (dev knowledge, stated in the rule): WF3's no-harm figures on ASLLRP train or val English questions."""
    pairs, utterances = load_inputs(args.pairs_file, args.utterances_file)
    if args.partition not in ("train", "val"):
        raise SystemExit("dev: train or val only")
    items = corpus_items(pairs, utterances, (args.partition,))
    nh = wf3_no_harm([it["rec"]["english"] for it in items], open_store(args.store), log=print)
    write_once(args.output_file, dict(kind="grammar-read-dev-no-harm", partition=args.partition, no_harm=nh, guard=wf3_guard(nh),
                                      code_digest=code_digest()))
    return 0


def run_dev_n1(args) -> int:
    """N1's dm70 dev figures (the n1 phase's computation; dm70 dev is development data, so it may run before declaration)."""
    nd = n1_dm70(open_store(args.store))
    write_once(args.output_file, dict(kind="grammar-read-dev-n1", dm70=nd, guard=n1_guard(nd), code_digest=code_digest(),
                                      environment=environment()))
    return 0


#: WF3 was withdrawn before declaration (its no-harm guard failed on ASLLRP train and val questions: rule section 5), so the declared
#: read has no WF3 phase and computes nothing of WF3 on the test partition.
PHASES = ("corpus", "n1", "decide")


def part_key(phase: str) -> str:
    return f"{OUT_PREFIX}/parts/{phase}.json"


def started_key(phase: str, stamp: str) -> str:
    return f"{OUT_PREFIX}/started/{phase}-{stamp}.json"


def check_parts(parts: dict, declared: str, digest: str) -> None:
    """Every part of ``corpus`` and ``n1`` is present and names this rule, this code and its own phase."""
    for ph in PHASES[:-1]:
        p = parts.get(ph)
        if p is None:
            raise SystemExit(f"part {ph} missing")
        if (p.get("rule_sha256"), p.get("code_digest"), p.get("phase")) != (declared, digest, ph):
            raise SystemExit(f"part {ph}: another rule, code or phase")


def environment() -> dict:
    from signtranslator.eval import provenance
    return provenance.environment()


def run_verdict(args, *, store=None) -> int:
    """The declared read, one phase at a time (rule section 7). Each phase refuses unless the rule is declared and names this code,
    refuses if its part (or the verdict) is already stored or its local file exists, writes a started marker, then its part (with the
    machine's environment) write-once to R2 and to the work directory, and prints the part's SHA-256. ``decide`` reads the stored parts,
    checks each against the SHA-256 its phase printed (``--part-sha256 corpus=...,n1=...``: the n1 part is made on a pod, its hash is in
    the pod's log), checks that each names this rule, code and phase, and writes the verdict."""
    import time
    declared = check_declared(args.declared)
    if args.store != "r2" and store is None:
        raise SystemExit("the verdict reads and writes R2 only (write-once there is what makes each phase run once)")
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    path = work / f"{args.phase}.json"
    if path.exists():
        raise SystemExit(f"{path} exists: each phase runs once")
    stamp = dict(rule_sha256=declared, declared=declared_time(), code_digest=code_digest())
    store = open_store(args.store) if store is None else store
    key = VERDICT_KEY if args.phase == "decide" else part_key(args.phase)
    if store.stored(key) is not None:
        raise SystemExit(f"{key} is stored already: each phase runs once")
    expected = {}
    if args.phase == "decide":
        expected = dict(x.split("=", 1) for x in (args.part_sha256 or "").split(",") if x)
        if sorted(expected) != sorted(PHASES[:-1]):
            raise SystemExit(f"decide needs --part-sha256 with {list(PHASES[:-1])}")
    store.put(started_key(args.phase, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"-{time.time_ns() % 10 ** 9:09d}"),
              json.dumps(dict(stamp, phase=args.phase)).encode())
    if args.phase == "corpus":
        pairs, utterances = load_inputs(args.pairs_file, args.utterances_file)
        items = corpus_items(pairs, utterances, ("test",))
        part = dict(stamp, phase="corpus", environment=environment(), n1=n1_summary(n1_rows(items)))
    elif args.phase == "n1":
        part = dict(stamp, phase="n1", environment=environment(), dm70=n1_dm70(store))
    else:
        parts = {}
        for ph in PHASES[:-1]:
            raw = store.stored(part_key(ph))
            if raw is None or hashlib.sha256(raw).hexdigest() != expected[ph]:
                raise SystemExit(f"part {ph}: not stored, or not the part its phase printed")
            parts[ph] = json.loads(raw)
        check_parts(parts, declared, stamp["code_digest"])
        part = decide(parts, stamp)
    data = (json.dumps(part, indent=1, sort_keys=True) + "\n").encode()
    store.put(key, data)
    with open(path, "xb") as f:
        f.write(data)
    print(key, hashlib.sha256(data).hexdigest(), flush=True)
    return 0


def decide(parts: dict, stamp: dict) -> dict:
    """The verdict (rule section 6): N1 adopted if its trigger agreement and its no-harm guard hold. Aggregates only."""
    c = parts["corpus"]
    n1_p = n1_primary(c["n1"])
    n1_g = n1_guard(parts["n1"]["dm70"])
    return dict(stamp, kind="grammar-read-verdict", phase="decide",
                n1=dict(adopted=bool(n1_p["passed"] and n1_g["passed"]), primary=n1_p, guard=n1_g, summary=c["n1"],
                        marker_precision_report_only=c["n1"].get("marker_precision_report_only")),
                wf3=dict(adopted=False, withdrawn_before_declaration="its no-harm wrist guard failed on ASLLRP train and val questions"),
                parts={ph: hashlib.sha256((json.dumps(p, indent=1, sort_keys=True) + "\n").encode()).hexdigest() for ph, p in parts.items()},
                estimand="N1: sentence-level trigger agreement with one native signer (ASLLRP test, Ben) and no measured harm on dm70 dev; "
                         "no automatic reader sees the face or the head's meaning, so comprehension is not judged")


def simulate_wf3(pool_up, pool_down, p_down: float, rate: float, n_utt: int, *, reps: int, boot: int, seed: int) -> dict:
    """Pass rate of ``wf3_primary`` when the test's changed count is Binomial(n_utt, rate) and each changed utterance's tau gain is
    drawn from ``pool_down`` with probability ``p_down``, else from ``pool_up`` (both from train and val)."""
    rng = random.Random(seed)
    passed = unresolved = 0
    for r in range(reps):
        n = sum(rng.random() < rate for _ in range(n_utt))
        deltas = [rng.choice(pool_down) if rng.random() < p_down else rng.choice(pool_up) for _ in range(n)]
        lo = boot_lower(deltas, boot=boot, seed=seed + r) if len(deltas) >= 2 else None
        p = wf3_primary(dict(changed=n, up=sum(d > 1e-9 for d in deltas), down=sum(d < -1e-9 for d in deltas),
                             changed_lower=round(lo, 4) if lo is not None else None))
        passed += p["passed"]
        unresolved += not p["resolved"]
    return dict(p_down=p_down, rate=rate, pass_rate=round(passed / reps, 4), unresolved_rate=round(unresolved / reps, 4))


def simulate_n1(p_cov: float, p_sup: float, g_rate: float, t_rate: float, n_utt: int, *, reps: int, seed: int) -> dict:
    rng = random.Random(seed)
    passed = unresolved = 0
    for _ in range(reps):
        ng = sum(rng.random() < g_rate for _ in range(n_utt))
        nt = sum(rng.random() < t_rate for _ in range(n_utt))
        kc = sum(rng.random() < p_cov for _ in range(ng))
        ks = sum(rng.random() < p_sup for _ in range(nt))
        s = dict(coverage=dict(k=kc, n=ng, wilson95=list(wilson(kc, ng)) if ng else None),
                 support=dict(k=ks, n=nt, wilson95=list(wilson(ks, nt)) if nt else None))
        p = n1_primary(s)
        passed += p["passed"]
        unresolved += not p["resolved"]
    return dict(p_coverage=p_cov, p_support=p_sup, marked_rate=g_rate, triggered_rate=t_rate, pass_rate=round(passed / reps, 4),
                unresolved_rate=round(unresolved / reps, 4))


def run_power(args) -> int:
    dev = json.loads(Path(args.dev_file).read_text())
    deltas = dev["train"]["wf3_deltas_changed"] + dev["val"]["wf3_deltas_changed"]
    up = [d for d in deltas if d > 1e-9]
    down = [d for d in deltas if d <= 1e-9]
    n_utt = args.test_utterances
    n_aligned = round(n_utt * dev["train"]["wf3"]["utterances"] / dev["train"]["n1"]["utterances"])
    wf3 = []
    for rate in (dev["train"]["wf3"]["changed"] / dev["train"]["wf3"]["utterances"], dev["val"]["wf3"]["changed"] / dev["val"]["wf3"]["utterances"]):
        for p_down in (len(down) / len(deltas), .2, .3, .4, .5, .6):
            wf3.append(simulate_wf3(up, down, p_down, rate, n_aligned, reps=args.reps, boot=args.boot, seed=SEED))
    # the null: gains centred on 0 (the changed gains minus their mean), at the train rate
    mean = statistics.fmean(deltas)
    centred = [d - mean for d in deltas]
    null = simulate_wf3(centred, centred, 0., dev["train"]["wf3"]["changed"] / dev["train"]["wf3"]["utterances"], n_aligned,
                        reps=args.reps, boot=args.boot, seed=SEED + 1)
    sign_null = simulate_wf3(up, down, .5, dev["val"]["wf3"]["changed"] / dev["val"]["wf3"]["utterances"], n_aligned,
                             reps=args.reps, boot=args.boot, seed=SEED + 2)
    n1 = []
    tr, va = dev["train"]["n1"], dev["val"]["n1"]
    rates = [(tr["negative_marker"] / tr["utterances"], tr["triggered"] / tr["utterances"]),
             (va["negative_marker"] / va["utterances"], va["triggered"] / va["utterances"])]
    for g, t in rates:
        for pc, ps in ((tr["coverage"]["share"], tr["support"]["share"]), (va["coverage"]["share"], va["support"]["share"]),
                       (.85, .85), (.80, .80), (N1_COVERAGE_FLOOR, N1_SUPPORT_FLOOR)):
            n1.append(simulate_n1(pc, ps, g, t, n_utt, reps=args.reps, seed=SEED))
    write_once(args.output_file, dict(kind="grammar-read-power", test_utterances=n_utt, test_aligned=n_aligned, reps=args.reps, boot=args.boot, seed=SEED,
                                      wf3_pool=dict(up=len(up), down=len(down), mean=round(mean, 4)), wf3=wf3, wf3_null_centred=null, wf3_null_sign=sign_null, n1=n1,
                                      bars=dict(wf3_min_changed=WF3_MIN_CHANGED, n1_coverage_floor=N1_COVERAGE_FLOOR,
                                                n1_support_floor=N1_SUPPORT_FLOOR, n1_min_gold=N1_MIN_GOLD,
                                                n1_min_triggered=N1_MIN_TRIGGERED)))
    return 0


def write_once(path, obj) -> str:
    p = Path(path)
    if p.exists():
        raise SystemExit(f"refusing to overwrite {p}")
    data = (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode()
    p.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    print(p, sha, flush=True)
    return sha


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev")
    d.add_argument("--pairs-file", required=True)
    d.add_argument("--utterances-file", required=True)
    d.add_argument("--output-file", required=True)
    d.add_argument("--boot", type=int, default=BOOT)
    p = sub.add_parser("power")
    p.add_argument("--dev-file", required=True)
    p.add_argument("--output-file", required=True)
    p.add_argument("--test-utterances", type=int, default=TEST_UTTERANCES)
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--boot", type=int, default=2000)
    n = sub.add_parser("dev-no-harm")
    n.add_argument("--partition", required=True)
    n.add_argument("--pairs-file", required=True)
    n.add_argument("--utterances-file", required=True)
    n.add_argument("--output-file", required=True)
    n.add_argument("--store", default="r2")
    v = sub.add_parser("verdict")
    v.add_argument("--phase", choices=PHASES, required=True)
    v.add_argument("--declared", required=True)
    v.add_argument("--pairs-file")
    v.add_argument("--utterances-file")
    v.add_argument("--work-dir", required=True)
    v.add_argument("--store", default="r2")
    v.add_argument("--part-sha256", help="decide: corpus=<sha>,n1=<sha> as each phase printed")
    n1 = sub.add_parser("dev-n1")
    n1.add_argument("--output-file", required=True)
    n1.add_argument("--store", default="r2")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return {"dev": run_dev, "power": run_power, "dev-no-harm": run_dev_no_harm, "dev-n1": run_dev_n1, "verdict": run_verdict}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
