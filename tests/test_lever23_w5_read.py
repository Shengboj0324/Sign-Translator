"""Levers 2 and 3 on W5's draws (scripts/lever23_w5_read.py; docs/NEXT_PHASE_PLAN.md, declared 2026-12-20 19:24 UTC, commit 9135931):
the rule's pin, W5's run line, the decision arm from W5's verdict, the plan, the gates and their edges, the two-way bootstrap, group
membership, the within-sentence join slope, phase 3's consensus distance, first read stands, the order (features, then the marker,
then the outcomes), the R2 layout on a real R2Store over an in-memory boto fake (``s3`` a property), and mutants of the decision
code. Synthetic data only: no R2, no W5 outcome, no instrument."""
import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import lever23_w5_read as X  # noqa: E402
import w5_variant_verdict as V  # noqa: E402

SOURCE = (ROOT / "scripts/lever23_w5_read.py").read_text()


# ---- an in-memory R2: the real R2Store over a boto fake --------------------------------------------------------------------------

class FakeS3:
    """The four boto3 calls R2Store makes, in memory, with LastModified times."""

    def __init__(self):
        self.objects, self.clock = {}, datetime.datetime(2026, 12, 22, 3, 4, 5, tzinfo=datetime.timezone.utc)

    @staticmethod
    def _missing(op, code):
        from botocore.exceptions import ClientError
        return ClientError({"Error": {"Code": code, "Message": "missing"}, "ResponseMetadata": {"HTTPStatusCode": 404}}, op)

    def put_object(self, Bucket, Key, Body, Metadata=None):
        self.clock += datetime.timedelta(seconds=1)
        self.objects[Key] = (bytes(Body), self.clock)
        return {}

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise self._missing("GetObject", "NoSuchKey")
        return {"Body": io.BytesIO(self.objects[Key][0])}

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise self._missing("HeadObject", "404")
        return {"LastModified": self.objects[Key][1], "ContentLength": len(self.objects[Key][0])}

    def list_objects_v2(self, Bucket, Prefix, ContinuationToken=None):
        return {"Contents": [{"Key": k} for k in sorted(self.objects) if k.startswith(Prefix)], "IsTruncated": False}


def r2_store():
    from signtranslator.data.text_motion_dataset import R2Store
    assert isinstance(R2Store.__dict__["s3"], property)              # the client is a property: store.s3, never store.s3()
    store = R2Store(dict(R2_ENDPOINT_URL="https://fake.invalid", R2_BUCKET="fake", AWS_ACCESS_KEY_ID="x", AWS_SECRET_ACCESS_KEY="y"))
    store._client = FakeS3()
    return store


# ---- a synthetic W5 world ------------------------------------------------------------------------------------------------------

S = 24
SIGNS = [f"clip{i:03d}" for i in range(S)]
REFS = [f"w{i} alpha beta gamma delta epsilon" for i in range(S)]
RATER = set(SIGNS[1::2])
EMPTY = {0}
PICKED = (9, 17, 25)                  # each group's central draw (least noise) in the synthetic motion
F = 12
LABELS = np.array([0] * 5 + [-1] * 2 + [1] * 5, np.int16)


def seam_of(k: int, i: int) -> float:
    return 1. + .1 * ((3 * k + i) % 7)


def margin_of(arm: str, k: int, i: int, slope=None) -> float:
    s = {"official": -.02, "v1": .02, "v2": -.02, "v3": 0.}[arm] if slope is None else slope
    return .1 + .001 * i + .05 * (k in PICKED) + s * seam_of(k, i)


def settings(k, arm):
    margin, cap = V.ARMS[arm]
    return dict(core_margin=margin, round20=dict(core_squeeze_cap=cap, word_cache=dict(draw=k, sha256=cache_bytes_sha(k))))


def cache_bytes(k):
    return json.dumps(dict(draw=k, entries=[])).encode()


def cache_bytes_sha(k):
    return hashlib.sha256(cache_bytes(k)).hexdigest()


def put_world(store, *, adopted="v2", void=False, declared=None, slopes=None):
    w5 = dict(kind="w5-variant-verdict", declared=declared or X.W5_DECLARED, void=void, adopted=adopted,
              attempts={str(k): 1 for k in X.DRAWS})
    store.put(X.W5_VERDICT, json.dumps(w5).encode())
    export = json.dumps(dict(states=[dict(sign=s) for s in sorted(RATER)])).encode()
    store.put(X.WB.RATER_EXPORT, export)
    for k in X.DRAWS:
        store.put(V.cache_key(k, 1), cache_bytes(k))
        for arm in X.ARMS:
            blank = [-2. - .01 * i for i in range(S)]
            m = [0. if i in EMPTY else margin_of(arm, k, i, (slopes or {}).get(arm)) for i in range(S)]
            per_form = {X.FORM: [b + x for b, x in zip(blank, m)], "blank@predicted": blank}
            if V.ARMS[arm][1] is not None:
                per_form["blank@capped"] = blank
            hyps = [REFS[i] if k in PICKED else REFS[i].rsplit(" ", 2)[0] + " zz yy" for i in range(S)]
            report = dict(shards=[0], settings=settings(k, arm), signs=SIGNS, references=REFS,
                          likelihood=dict(per_form=per_form), forms={X.FORM: dict(hypotheses=hyps)})
            shard = dict(settings=settings(k, arm), clips=[dict(clip=i, sign=SIGNS[i], likelihood={X.FORM: [9., 9., 9.]},
                                                                spotting={X.FORM: dict(own=dict(recall=.9 if k in PICKED else .6))},
                                                                plans={}, motion={}, frames_reference=F) for i in range(S)])
            store.put(X.report_key(k, 1, arm), json.dumps(report).encode())
            store.put(X.shard_key(k, 1, arm), json.dumps(shard).encode())
    return hashlib.sha256(export).hexdigest()


class FakeComposer:
    """Synthetic composed motion: per clip one base pose sequence; each draw adds noise, least for each group's PICKED draw."""
    store = None

    def __init__(self):
        self.calls = []

    def compose_draw(self, k, clips=None):
        self.calls.append(k)
        arms = {}
        for arm in X.ARMS:
            pts, val, lab, offs, frames, seam, empty = [], [], [], [0], [], [], []
            for i in range(S):
                if i in EMPTY:
                    offs.append(offs[-1]); frames.append(0); seam.append(np.nan); empty.append(True)
                    continue
                base = np.random.default_rng(i).normal(size=(F, 48, 2))
                noise = np.random.default_rng(1000 * k + i).normal(size=(F, 48, 2)) * (.01 if k in PICKED else .3)
                pts.append((base + noise).astype(np.float32)); val.append(np.ones((F, 48), bool)); lab.append(LABELS)
                offs.append(offs[-1] + F); frames.append(F); seam.append(seam_of(k, i)); empty.append(False)
            arms[arm] = dict(points=np.concatenate(pts), valid=np.concatenate(val), labels=np.concatenate(lab), offsets=np.array(offs),
                             frames=np.array(frames), seam=np.array(seam), empty=np.array(empty))
        return dict(arms=arms, checks={a: dict(clips_equal=S - len(EMPTY), empty=len(EMPTY)) for a in X.ARMS}, clips=list(range(S)), keys=[])


@pytest.fixture
def world(monkeypatch):
    store = r2_store()
    sha = put_world(store)
    monkeypatch.setattr(X.WB, "RATER_EXPORT_SHA", sha)
    return store


def read(store, tmp_path, boot=200, composer=None, monkeypatch=None):
    plan = X.make_plan(store)
    X.put_once(store, X.PLAN_KEY, X.dumps(plan), identical_ok=True)
    comp = composer or FakeComposer()
    logs = []
    payload = X.run_read(store, X.stored_plan(store), tmp_path / "work", composer_factory=lambda: comp, boot=boot, log=logs.append)
    return plan, payload, logs, comp


# ---- the rule, the arm, the run line ----------------------------------------------------------------------------------------------

def test_the_declared_section_is_pinned_and_unchanged(tmp_path):
    assert X.check_rule() == X.RULE_SHA256
    text = X.rule_text((ROOT / X.RULE_DOC).read_text())
    for figure in ("9–16, 17–24, 25–32", "10,000 resamples, seed 0", "+0.010 nats", "−0.50", "−0.02", "97.5%", "**both**", "`scripts/phase3/`"):
        assert figure in text, figure
    doc = tmp_path / "plan.md"
    doc.write_text((ROOT / X.RULE_DOC).read_text().replace("exceeds **+0.010 nats**", "exceeds **+0.005 nats**"))
    with pytest.raises(SystemExit, match="the rule moved"):
        X.check_rule(doc)
    assert X.DECLARED_COMMIT.startswith("9135931") and X.W5_DECLARED.startswith("49ce09bc")


def test_w5s_run_line_is_the_jobs():
    job = (ROOT / "runpod/fleet/w5_variants.sh").read_text()
    var = {}
    for name, value in re.findall(r"(?:^|[;\s])([A-Z][A-Z0-9]*)=([^\s;\"']+)", job, re.M):
        var.setdefault(name, value)                     # the first assignment of each
    var["DEV"] = "cpu"                                  # composition never touches the device

    def expand(text):
        return re.sub(r"\$([A-Z][A-Z0-9]*)", lambda m: expand(var[m.group(1)]), text)
    base = expand(re.search(r'^BASE="(.*?)"', job, re.M | re.S).group(1).replace("\\\n", " "))
    assert X.W5_BASE.split() == base.split()
    assert re.search(r"run \$BASE --clips \$CLIPS --word-cache-key \$idx \\\n\s*--word-cache-sha256 \$idxsha --word-cache-n \$N \"\$@\"", job)
    for arm, options in X.ARM_OPTIONS.items():
        assert f"arm $K {arm} {options}\n" in job
    assert var["CLIPS"] == str(X.CLIPS) and var["N"] == str(X.CACHE_N)


def test_each_arms_run_line_parses_to_w5s_settings():
    for arm in X.ARMS:
        x = X.parse_args_of(X.run_line("k/index.json", "a" * 64, arm))
        X.check_arm_args(arm, x)
        assert x.word_cache_key == "k/index.json" and x.wrist_span_read
    with pytest.raises(SystemExit, match="margin"):
        X.check_arm_args("official", X.parse_args_of(X.run_line("k", "a" * 64, "v1")))


def test_the_decision_arm_is_w2bs_function_and_needs_w5s_declared_verdict(tmp_path, monkeypatch):
    assert X.WB.base_arm is not None and "base_arm" in SOURCE and "WB.base_arm(w5)" in SOURCE
    store = r2_store()
    with pytest.raises(SystemExit, match="not stored"):
        X.make_plan(store)
    put_world(store, declared="0" * 40)
    with pytest.raises(SystemExit, match="declared"):
        X.make_plan(store)
    for adopted, void, arm, lever3 in (("v2", False, "v2", ["official", "v2"]), (None, False, "official", ["official"]),
                                       ("v3", True, "official", ["official"])):
        store = r2_store()
        put_world(store, adopted=adopted, void=void)
        p = X.make_plan(store)
        assert p["decision_arm"] == arm and p["lever3_arms"] == lever3
        assert p["w5_verdict"]["key"] == X.W5_VERDICT and p["w5_verdict"]["last_modified"] == "2026-12-22T03:04:06Z"
        assert p["w5_verdict"]["sha256"] == hashlib.sha256(store.get(X.W5_VERDICT)).hexdigest()
        assert p["declared"]["commit"] == X.DECLARED_COMMIT and len(p["draws"]) == 24


def test_the_read_names_only_d20_and_w5s_inputs():
    keys = set(re.findall(r'acquisition/[^"\s]+', SOURCE))
    assert keys == {"acquisition/2026-10-17-v1/youtube-asl-v1"}               # every other key comes from W5's and W2(b)'s pins
    low = SOURCE.lower()
    for name in ("c20", "reserve", "how2sign_test", "test-signer"):
        assert f'"{name}' not in low and f"/{name}" not in low, name
    assert X.D20_SHA == V.D20_SHA and X.PREFIX.endswith("/round20/lever23-w5") and X.W5 == V.OUT


def test_shard_rows_keep_no_outcome():
    raw = json.dumps(dict(settings={"a": 1}, clips=[dict(clip=0, sign="s", plans={}, motion={}, frames_reference=3, likelihood={"f": 1.},
                                                         spotting={"f": 1.}, hypotheses={"f": "x"})])).encode()
    settings, rows = X.shard_rows(raw)
    assert settings == {"a": 1} and set(rows[0]) == {"clip", "sign", "plans", "motion", "frames_reference"}


# ---- the statistics ------------------------------------------------------------------------------------------------------------

def manual_twoway(D, boot, seed=0):
    """The two-way bootstrap written out: groups and sentences resampled independently with numpy's generator at ``seed``."""
    K, S_ = D.shape
    rng = np.random.default_rng(seed)
    g = rng.integers(0, K, (boot, K))
    s = rng.integers(0, S_, (boot, S_))
    means = np.array([np.mean([D[k][s[b]].mean() for k in g[b]]) for b in range(boot)])
    return means


def test_twoway_is_w5s_bootstrap_unrounded_at_the_one_sided_level():
    rng = np.random.default_rng(3)
    D = rng.normal(.02, .05, (3, 40))
    t = X.twoway(D, boot=500)
    means = manual_twoway(D, 500, 0)
    assert np.isclose(t["lower_one_sided_97_5"], np.percentile(means, 2.5), atol=1e-12)
    assert np.isclose(t["upper_one_sided_97_5"], np.percentile(means, 97.5), atol=1e-12)
    assert t["ci95"] == [t["lower_one_sided_97_5"], t["upper_one_sided_97_5"]]
    w5 = V.twoway_mean(D, boot=500, level=.025)
    assert round(t["point"], 6) == w5["difference"] and [round(x, 6) for x in t["ci95"]] == w5["ci95"]
    assert t["lower_one_sided_97_5"] != np.percentile(means, 5)


def test_lever2_uses_each_declared_group_and_the_pick_minus_the_mean_draw():
    m = np.zeros((24, 10))
    m[X.DRAWS.index(18)] = .08                        # group 2's second draw
    groups = [dict(draws=list(g), picks=np.full(10, 1 if n == 1 else 0), ties=0) for n, g in enumerate(X.GROUPS)]
    stats = np.zeros((24, 10, 10), np.int64)
    stats[..., 0] = stats[..., 4] = stats[..., 8] = stats[..., 9] = 5
    for f in (1, 2, 3):
        stats[..., f] = stats[..., 4 + f] = 5 - f
    r = X.lever2_arm(m, stats, np.zeros((24, 10)), dict(groups=groups), boot=50)
    lik = r["consensus"]["likelihood"]
    assert np.allclose(lik["per_group"], [0, .08 - .01, 0]) and np.isclose(lik["point"], .07 / 3)
    assert r["sentences"] == 10 and r["v1_own_pick_report_only"]["likelihood"]["per_group"][1] == pytest.approx(.07)
    with pytest.raises(SystemExit, match="declared groups"):
        X.lever2_arm(m, stats, np.zeros((24, 10)), dict(groups=[dict(g, draws=g["draws"][::-1]) for g in groups]), boot=10)
    assert X.GROUPS == (tuple(range(9, 17)), tuple(range(17, 25)), tuple(range(25, 33)))
    assert sorted(d for g in X.GROUPS for d in g) == list(X.DRAWS)


def test_bleu_and_spotting_follow_the_pick():
    m = np.zeros((24, 6))
    groups = [dict(draws=list(g), picks=np.zeros(6, int), ties=0) for g in X.GROUPS]
    from sentence_exposure_diagnostic import bleu_stats
    refs = ["a b c d e f"] * 6
    stats = np.stack([bleu_stats(refs if k in PICKED else ["a b c x y z"] * 6, refs) for k in X.DRAWS])
    recall = np.where(np.isin(np.array(X.DRAWS), PICKED)[:, None], 1., .5) * np.ones((24, 6))
    r = X.lever2_arm(m, stats, recall, dict(groups=groups), boot=30)["consensus"]
    from sentence_exposure_diagnostic import bleu_from_stats
    good, bad = bleu_from_stats(stats[0].sum(0)), bleu_from_stats(stats[1].sum(0))
    assert r["bleu"]["point"] == pytest.approx(good - (good + 7 * bad) / 8, abs=1e-9) and r["bleu"]["lower_one_sided_97_5"] > 50
    assert r["spotting"]["point"] == pytest.approx(1 - (1 + 7 * .5) / 8)


def test_lever3_slope_is_within_sentence_on_z_scores_and_bootstrapped_at_seed_0():
    rng = np.random.default_rng(0)
    seam = rng.uniform(1, 2, (24, 30))
    m = -.03 * (seam - seam.mean(0)) / seam.std(0) + rng.normal(0, .001, (24, 30)) + np.arange(30) * .1
    r = X.lever3_arm(m, seam, boot=400)
    assert r["slope"] == pytest.approx(-.03, abs=.002) and r["ci95"][1] < 0 and r["sentences"] == 30
    scaled = seam * np.linspace(1, 50, 30)          # each sentence's own scale: a within-sentence z-score does not see it
    assert X.lever3_arm(m, scaled, boot=400)["slope"] == pytest.approx(r["slope"], rel=1e-9)
    # the bootstrap: sentences resampled with numpy's generator at seed 0
    z = (seam - seam.mean(0)) / seam.std(0)
    num, den = (z * (m - m.mean(0))).sum(0), (z * z).sum(0)
    idx = np.random.default_rng(0).integers(0, 30, (400, 30))
    slopes = num[idx].sum(1) / den[idx].sum(1)
    assert r["ci95"] == pytest.approx([np.percentile(slopes, 2.5), np.percentile(slopes, 97.5)], rel=1e-12)
    short = np.full((24, 3), np.nan)
    short[:2] = 1.
    assert X.lever3_arm(np.zeros((24, 3)), short, boot=10)["sentences"] == 0


def test_consensus_is_phase3s_distance_per_group():
    L = X.phase3()
    assert str(ROOT / "scripts" / "phase3") not in sys.path and L.pair_dist.__module__ == "lever23"
    rng = np.random.default_rng(5)
    D, n, F_ = 8, 5, 9
    arrays = []
    base = rng.normal(size=(n, F_, 48, 2))
    for d in range(D):
        pts = (base + rng.normal(size=base.shape) * (.05 if d == 3 else .5)).astype(np.float32)
        val = rng.uniform(size=(n, F_, 48)) > .1
        arrays.append(dict(points=pts.reshape(-1, 48, 2), valid=val.reshape(-1, 48), offsets=np.arange(n + 1) * F_))
    scores, med = X.group_consensus(arrays, range(n))
    # phase 3's own lines (scripts/phase3/lever23.py build_features), on the same pairs
    pb, ph = np.full((n, D, D), np.nan), np.full((n, D, D), np.nan)
    for i in range(n):
        for a in range(D):
            for b in range(a + 1, D):
                sa, sb = slice(i * F_, (i + 1) * F_), slice(i * F_, (i + 1) * F_)
                pb[i, a, b] = pb[i, b, a] = L.pair_dist(arrays[a]["points"][sa], arrays[a]["valid"][sa], arrays[b]["points"][sb], arrays[b]["valid"][sb], list(L.BODY))
                ph[i, a, b] = ph[i, b, a] = L.pair_dist(arrays[a]["points"][sa], arrays[a]["valid"][sa], arrays[b]["points"][sb], arrays[b]["valid"][sb], list(L.HANDS))
    iu = np.triu_indices(D, 1)
    mb, mh = np.nanmedian(pb[:, iu[0], iu[1]]), np.nanmedian(ph[:, iu[0], iu[1]])
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        ref = np.stack([np.nanmean(np.nanmean(np.stack([pb[i] / mb, ph[i] / mh]), 0), 1) for i in range(n)], 1)
    assert np.allclose(scores, ref, equal_nan=True) and med == dict(body_median=mb, hands_median=mh)
    picks, ties = X.consensus_picks(scores)
    assert (picks == 3).all() and ties == 0
    arrays[2] = dict(arrays[2], offsets=np.array([0, 8, 17, 26, 35, 45]))
    with pytest.raises(SystemExit, match="differ in frames"):
        X.group_consensus(arrays, range(n))


def test_consensus_picks_the_lowest_and_the_first_on_a_tie():
    picks, ties = X.consensus_picks(np.array([[3., 1., 2.], [1., 1., np.nan], [2., 5., 2.]]))
    assert list(picks) == [1, 0, -1] and ties == 1


# ---- the gates and their edges ----------------------------------------------------------------------------------------------------

def stats2(lik_lo=.02, lik_hi=.05, bleu_lo=0., spot_lo=0.):
    return dict(likelihood=dict(lower_one_sided_97_5=lik_lo, upper_one_sided_97_5=lik_hi, point=(lik_lo + lik_hi) / 2),
                bleu=dict(lower_one_sided_97_5=bleu_lo, point=bleu_lo + 1), spotting=dict(ci95=[spot_lo, spot_lo + .1], point=spot_lo + .05))


def test_lever2_gates_are_strict_at_every_edge():
    assert X.lever2_outcome(stats2())["outcome"] == "candidate"
    assert X.lever2_outcome(stats2(lik_lo=.010))["outcome"] == "unresolved"          # > +0.010, not >=
    assert X.lever2_outcome(stats2(lik_lo=.0100001))["outcome"] == "candidate"
    assert X.lever2_outcome(stats2(bleu_lo=-.5))["outcome"] == "unresolved"          # > -0.50
    assert X.lever2_outcome(stats2(bleu_lo=-.4999))["outcome"] == "candidate"
    assert X.lever2_outcome(stats2(spot_lo=-.02))["outcome"] == "unresolved"         # > -0.02
    assert X.lever2_outcome(stats2(spot_lo=-.0199))["outcome"] == "candidate"
    assert X.lever2_outcome(stats2(lik_lo=-.02, lik_hi=.010))["outcome"] == "unresolved"   # closed only below +0.010
    assert X.lever2_outcome(stats2(lik_lo=-.02, lik_hi=.0099))["outcome"] == "closed"
    assert X.lever2_outcome(stats2(lik_lo=.02, lik_hi=.05, bleu_lo=-1))["outcome"] == "unresolved"
    s = stats2()
    s["spotting"] = None
    assert X.lever2_outcome(s)["outcome"] == "unresolved"
    s = stats2(lik_lo=.011)
    s["likelihood"]["point"] = .005                                                   # the bound decides, not the point
    s["bleu"]["point"] = -2.
    assert X.lever2_outcome(s)["outcome"] == "candidate"
    s = stats2(lik_lo=.009, lik_hi=.03)
    s["likelihood"]["point"] = .02
    assert X.lever2_outcome(s)["outcome"] == "unresolved"


def slope(s, lo, hi):
    return dict(slope=s, ci95=[lo, hi], sentences=10)


def test_lever3_needs_both_arms_and_strict_bounds():
    neg, pos, flat = slope(-.01, -.02, -.001), slope(.01, .001, .02), slope(-.01, -.02, .005)
    assert X.lever3_outcome(dict(official=neg, v2=neg), ["official", "v2"])["outcome"] == "candidate"
    assert X.lever3_outcome(dict(official=neg, v2=flat), ["official", "v2"])["outcome"] == "unresolved"
    assert X.lever3_outcome(dict(official=flat, v2=neg), ["official", "v2"])["outcome"] == "unresolved"
    assert X.lever3_outcome(dict(official=neg, v2=pos), ["official", "v2"])["outcome"] == "closed"
    assert X.lever3_outcome(dict(official=pos, v2=neg), ["official", "v2"])["outcome"] == "closed"
    assert X.lever3_outcome(dict(official=slope(-.01, -.02, 0.), v2=neg), ["official", "v2"])["outcome"] == "unresolved"   # upper < 0
    assert X.lever3_outcome(dict(official=slope(.01, 0., .02), v2=flat), ["official", "v2"])["outcome"] == "unresolved"    # lower > 0
    assert X.lever3_outcome(dict(official=neg, v1=pos, v2=neg), ["official", "v2"])["outcome"] == "candidate"   # v1 decides nothing
    assert X.lever3_outcome(dict(official=neg), ["official"])["outcome"] == "candidate"
    assert X.lever3_outcome(dict(official=slope(None, None, None)), ["official"])["outcome"] == "unresolved"


def test_constants_are_the_rules():
    assert (X.BOOT, X.SEED, X.LIK_FLOOR, X.BLEU_FLOOR, X.SPOT_FLOOR, X.ONE_SIDED, X.CI95_TAIL) == (10000, 0, .010, -.50, -.02, .025, .025)
    assert X.RSS_CAP == 4 * 2 ** 30 and X.DRAWS == tuple(range(9, 33))


# ---- the read end to end on the R2 fake ---------------------------------------------------------------------------------------------

def test_the_read_end_to_end_on_r2(world, tmp_path, monkeypatch, capsys):
    store = world
    plan, payload, logs, comp = read(store, tmp_path)
    assert comp.calls == list(X.DRAWS)
    assert payload["rows"]["d20_rows_in_w5_reads"] == S and payload["rows"]["rater_draw_rows_in_w5_reads"] == len(RATER)
    assert payload["rows"]["clips_with_words"]["official"] == S - len(EMPTY) and not payload["void_reasons"]
    for line in logs:
        assert not re.search(r"\d\.\d", line), line                    # counts and states only
    monkeypatch.setattr("train_text_to_motion.make_store", lambda spec: store)
    with pytest.raises(SystemExit, match="resamples"):
        X.main(["verdict"])                                              # 200 resamples, not the declared 10,000: refused
    monkeypatch.setattr(X, "BOOT", 200)
    assert X.main(["verdict", "--output-file", str(tmp_path / "v.json")]) == 0
    out = capsys.readouterr().out
    assert not re.search(r"\d\.\d", out)
    v = json.loads(store.get(X.VERDICT_KEY))
    assert v == json.loads((tmp_path / "v.json").read_bytes())
    assert v["kind"] == "lever23-w5-verdict" and v["declared"]["commit"] == X.DECLARED_COMMIT and v["declared"]["section"] == X.RULE_HEADING
    assert v["code_digest"] == X.code_digest() and v["decision_arm"] == "v2" and v["void"] is False
    assert v["lever2"]["outcome"] == "candidate" and v["lever2"]["cost"] and set(v["lever2"]["statistics"]) == set(X.ARMS)
    assert v["lever3"]["outcome"] == "candidate" and v["lever3"]["deciding_arms"] == ["official", "v2"]
    assert v["lever3"]["statistics"]["v1"]["slope"] > 0                    # reported, decides nothing
    w5 = store.s3.head_object(Bucket=store.bucket, Key=X.W5_VERDICT)
    assert v["w5_verdict"]["last_modified"] == w5["LastModified"].strftime("%Y-%m-%dT%H:%M:%SZ")
    assert v["w5_verdict"]["sha256"] == hashlib.sha256(store.get(X.W5_VERDICT)).hexdigest() and v["w5_verdict"]["key"] == X.W5_VERDICT
    keys = sorted(k for k in store.s3.objects if k.startswith(X.PREFIX + "/"))
    assert keys == sorted([X.PLAN_KEY, X.FEATURES_KEY, X.MARKER_KEY, X.STATISTICS_KEY, X.VERDICT_KEY] + [X.motion_key(k) for k in X.DRAWS])
    assert store.s3.objects[X.VERDICT_KEY][1] == max(t for k, (_, t) in store.s3.objects.items() if k.startswith(X.PREFIX))   # last
    # first read stands
    with pytest.raises(SystemExit, match="verdict stands"):
        X.main(["verdict"])
    with pytest.raises(SystemExit, match="verdict stands"):
        X.run_read(store, plan, tmp_path / "work", composer_factory=FakeComposer)
    with pytest.raises(SystemExit, match="verdict stands"):
        X.main(["plan"])


def test_features_are_stored_before_the_marker_and_the_marker_before_any_outcome(world, tmp_path, monkeypatch):
    store = world
    seen = {}

    def opened(st, plan, **kw):
        seen.update(features=st.exists(X.FEATURES_KEY), marker=st.exists(X.MARKER_KEY), stats=st.exists(X.STATISTICS_KEY))
        raise RuntimeError("cut after the marker")
    monkeypatch.setattr(X, "load_outcomes", opened)
    with pytest.raises(RuntimeError):
        read(store, tmp_path)
    assert seen == dict(features=True, marker=True, stats=False)
    with pytest.raises(SystemExit, match="first read stands"):           # the outcomes were opened: no rerun
        read(store, tmp_path)


def test_a_cut_before_the_marker_resumes_without_recomposing(world, tmp_path):
    store = world
    comp = FakeComposer()
    real = X.make_features
    calls = []

    def cut(work, **kw):
        calls.append(1)
        raise RuntimeError("cut before the features")
    X.make_features = cut
    try:
        with pytest.raises(RuntimeError):
            read(store, tmp_path, composer=comp)
    finally:
        X.make_features = real
    assert not store.exists(X.MARKER_KEY) and comp.calls == list(X.DRAWS)
    comp2 = FakeComposer()
    read(store, tmp_path, composer=comp2)
    assert comp2.calls == []                                           # the proven draws are reused, their records re-stored identically
    (tmp_path / "work" / "motion" / "draw9" / "v1" / "seam.npy").write_bytes(b"x")
    assert X.local_record(tmp_path / "work", 9, X.stored_plan(store)["draws"]["9"]) is None


def test_the_plan_refuses_when_w5s_verdict_or_an_input_moves(world, tmp_path):
    store = world
    X.put_once(store, X.PLAN_KEY, X.dumps(X.make_plan(store)))
    assert X.stored_plan(store)["decision_arm"] == "v2"
    store.put(X.report_key(20, 1, "v3"), b"{}")
    with pytest.raises(SystemExit, match="differs from the plan made now"):
        X.stored_plan(store)
    with pytest.raises(SystemExit, match="write-once"):
        X.put_once(store, X.PLAN_KEY, b"other")


def test_void_reasons_make_a_void_verdict(world, tmp_path, monkeypatch):
    store = world
    plan, payload, _, _ = read(store, tmp_path)
    payload = dict(payload, void_reasons=["draw 9 v1: another clip set"])
    v = X.make_verdict(plan, payload)
    assert v["void"] and v["lever2"]["outcome"] == "void" and v["lever3"]["outcome"] == "void"


def test_no_adopted_arm_decides_on_the_official_arm(tmp_path, monkeypatch):
    store = r2_store()
    monkeypatch.setattr(X.WB, "RATER_EXPORT_SHA", put_world(store, adopted=None, slopes=dict(v2=.05)))
    plan, payload, _, _ = read(store, tmp_path)
    v = X.make_verdict(plan, payload)
    assert v["decision_arm"] == "official" and v["lever3"]["deciding_arms"] == ["official"] and v["lever3"]["outcome"] == "candidate"
    store = r2_store()
    monkeypatch.setattr(X.WB, "RATER_EXPORT_SHA", put_world(store, adopted="v2", slopes=dict(v2=.05)))
    plan, payload, _, _ = read(store, tmp_path / "b")
    assert X.make_verdict(plan, payload)["lever3"]["outcome"] == "closed"


# ---- mutants of the decision code: each must break the battery --------------------------------------------------------------------

MUTANTS = [
    ("bool(lik[\"lower_one_sided_97_5\"] > LIK_FLOOR)", "bool(lik[\"lower_one_sided_97_5\"] >= LIK_FLOOR)"),
    ("bool(bleu[\"lower_one_sided_97_5\"] > BLEU_FLOOR)", "bool(bleu[\"lower_one_sided_97_5\"] >= BLEU_FLOOR)"),
    ("spot_lb is not None and spot_lb > SPOT_FLOOR", "spot_lb is not None and spot_lb >= SPOT_FLOOR"),
    ("elif lik[\"upper_one_sided_97_5\"] < LIK_FLOOR:", "elif lik[\"upper_one_sided_97_5\"] <= LIK_FLOOR:"),
    ("bool(lik[\"lower_one_sided_97_5\"] > LIK_FLOOR)", "bool(lik[\"point\"] > LIK_FLOOR)"),
    ("bool(bleu[\"lower_one_sided_97_5\"] > BLEU_FLOOR)", "bool(bleu[\"point\"] > BLEU_FLOOR)"),
    ("spot_lb = spot[\"ci95\"][0]", "spot_lb = spot[\"ci95\"][1]"),
    ("ONE_SIDED = .025", "ONE_SIDED = .05"),
    ("CI95_TAIL = .025", "CI95_TAIL = .05"),
    ("LIK_FLOOR = .010", "LIK_FLOOR = .0"),
    ("return s.get(\"slope\") is not None and s[\"slope\"] < 0 and s[\"ci95\"][1] < 0",
     "return s.get(\"slope\") is not None and s[\"slope\"] < 0 and s[\"ci95\"][1] <= 0"),
    ("return s.get(\"slope\") is not None and s[\"slope\"] > 0 and s[\"ci95\"][0] > 0",
     "return s.get(\"slope\") is not None and s[\"slope\"] > 0 and s[\"ci95\"][0] >= 0"),
    ("if rows and all(negative(s) for s in rows.values()):", "if rows and any(negative(s) for s in rows.values()):"),
    ("elif any(positive(s) for s in rows.values()):", "elif all(positive(s) for s in rows.values()):"),
    ("lever3_arms=sorted({\"official\", arm}, key=ARMS.index)", "lever3_arms=[arm]"),
    ("GROUPS = (tuple(range(9, 17)), tuple(range(17, 25)), tuple(range(25, 33)))",
     "GROUPS = (tuple(range(9, 18)), tuple(range(18, 25)), tuple(range(25, 33)))"),
    ("            rows = [idx[k] for k in g[\"draws\"]]\n", "            rows = list(range(8))\n"),
    ("lik.append(mg[p, np.arange(len(cols))] - mg.mean(0))", "lik.append(mg[p, np.arange(len(cols))] - mg.min(0))"),
    ("best = np.flatnonzero(col == col.min())", "best = np.flatnonzero(col == col.max())"),
    ("        sd = x.std()\n", "        sd = 1.\n"),
    ("means = np.take_along_axis(per, groups.T, axis=0).mean(0)", "means = per.mean(0)"),
    ("BOOT = 10000\n", "BOOT = 1000\n"),
    ("SEED = 0\n", "SEED = 1\n"),
    ("    rng = np.random.default_rng(seed)\n    draws = rng.integers(0, S, (boot, S))", "    rng = np.random.default_rng(seed + 1)\n    draws = rng.integers(0, S, (boot, S))"),
    ("    if stats.get(\"bootstrap\") != BOOT or stats.get(\"seed\") != SEED:", "    if False:"),
    ("    if store.exists(MARKER_KEY) or store.exists(STATISTICS_KEY):", "    if store.exists(STATISTICS_KEY):"),
    ("spot.append(rg[p, np.arange(len(cols))] - np.nanmean(rg, 0))", "spot.append(rg[p, np.arange(len(cols))] - np.nanmin(rg, 0))"),
    ("return bleu_from_stats(A) - float(np.mean([bleu_from_stats(b) for b in B]))", "return bleu_from_stats(A) - float(np.min([bleu_from_stats(b) for b in B]))"),
    ("M = np.nanmean(np.stack([pair_b[i] / mb, pair_h[i] / mh]), 0)", "M = np.nanmean(np.stack([pair_b[i] / mb, pair_h[i]]), 0)"),
]


def battery(mod) -> bool:
    """The decision expectations, on a module built from (possibly mutated) source; True when every one holds."""
    global X
    saved, X = X, mod
    try:
        test_lever2_gates_are_strict_at_every_edge()
        test_lever3_needs_both_arms_and_strict_bounds()
        test_constants_are_the_rules()
        test_twoway_is_w5s_bootstrap_unrounded_at_the_one_sided_level()
        test_lever2_uses_each_declared_group_and_the_pick_minus_the_mean_draw()
        test_lever3_slope_is_within_sentence_on_z_scores_and_bootstrapped_at_seed_0()
        test_consensus_picks_the_lowest_and_the_first_on_a_tie()
        test_bleu_and_spotting_follow_the_pick()
        test_consensus_is_phase3s_distance_per_group()
        store = r2_store()
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mod.WB, "RATER_EXPORT_SHA", put_world(store))
            assert mod.make_plan(store)["lever3_arms"] == ["official", "v2"]
            store.put(mod.PLAN_KEY, mod.dumps(mod.make_plan(store)))
            store.put(mod.STATISTICS_KEY, mod.dumps(dict(code_digest=mod.code_digest(), plan_sha256=mod.sha256(store.get(mod.PLAN_KEY)),
                                                         bootstrap=200, seed=0)))
            mp.setattr("train_text_to_motion.make_store", lambda spec: store)
            assert refuses(lambda: mod.main(["verdict"]), "resamples")
            fresh = r2_store()
            fresh.put(mod.MARKER_KEY, b"{}")
            assert refuses(lambda: mod.run_read(fresh, {}, Path("/nonexistent-l23"), composer_factory=FakeComposer), "first read stands")
        return True
    except (AssertionError, SystemExit):
        return False
    finally:
        X = saved


def refuses(fn, match: str = "") -> bool:
    """True when ``fn`` stops with a SystemExit whose message holds ``match``; any other end is False."""
    try:
        fn()
    except SystemExit as error:
        return match in str(error)
    except Exception:
        return False
    return False


def module_from(source: str):
    mod = types.ModuleType("lever23_mutant")
    mod.__file__ = str(ROOT / "scripts/lever23_w5_read.py")
    exec(compile(source, "lever23_mutant", "exec"), mod.__dict__)
    return mod


def test_the_battery_holds_on_the_code():
    assert battery(module_from(SOURCE))


@pytest.mark.parametrize("old,new", MUTANTS)
def test_every_mutant_is_killed(old, new):
    assert SOURCE.count(old) == 1, old
    assert not battery(module_from(SOURCE.replace(old, new)))
