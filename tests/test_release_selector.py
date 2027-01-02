"""The release-clean best-of-16 selector (reports/release_licence_audit.md): the ``entry`` label space and the
release check (``recognizer_corpora``), a local training smoke on a tiny mixed store (``train_sign_recognizer.py
--release-clean``: ASLLVD and RIT text records of the generator mix only, How2Sign template; YouTube, Sem-Lex, ASL
Citizen labels and gloss maps refused), the held-out accuracy read against a comparator with another label space,
the D20-free sentence set, and the word cache's paired second selector (same samples, another choice)."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import release_selector as rs  # noqa: E402
import train_sign_recognizer as trainer  # noqa: E402
from signtranslator.generation import recognizer_corpora as rc  # noqa: E402
from tests.test_recognizer_v3_pipeline import TINY, TWO_VIEW, record, world  # noqa: F401,E402  (fixture)
from tests.test_round15_stage2 import stage2_store, generator_store  # noqa: F401,E402  (fixtures)
from tests.test_round15_compositional import stubbed  # noqa: F401,E402
from tests.test_round20_eval import put_gains  # noqa: E402

SHA = "a" * 64


# ---- recognizer_corpora: the entry mapping, corpus filters and the release check --------------------------------------

def test_corpus_filter_specs_parse_strictly_and_old_specs_are_unchanged():
    s = rc.parse_corpus_spec(f"mix.json@{SHA}:entry:1:corpus=rit-text-r6")
    assert (s.mapping, s.weight, s.corpus) == ("entry", 1., "rit-text-r6")
    assert s.to_dict() == dict(key="mix.json", sha256=SHA, mapping="entry", weight=1., corpus="rit-text-r6")
    old = rc.parse_corpus_spec(f"k@{SHA}:signbank:2")
    assert old.corpus is None and "corpus" not in old.to_dict()          # earlier runs' recorded specs are unchanged
    for bad in (f"k@{SHA}:label:1:2", f"k@{SHA}:entry:1:rit", f"k@{SHA}:entry:x:corpus=rit",
                f"k@{SHA}:entry:1:corpus=", f"k@{SHA}:entry:1:corpus=a b", f"k@{SHA}:entry:1:corpus=a:b"):
        with pytest.raises(ValueError):
            rc.parse_corpus_spec(bad)


def test_the_entry_label_is_the_generators_entry_upper_cased():
    from round20_lib import entry_label
    from signtranslator.generation.compositional import normalise
    for text, label in (("book", "BOOK"), ("A lot", "A LOT"), ("don’t know", "DON'T KNOW"), ("", None), ("--", None)):
        assert rc.entry_label_of(dict(text=text)) == label
        if label:                       # round20_lib.entry_label finds it from the entry the selection produces
            assert entry_label(" ".join(normalise(text)), {label}) == label
    m = rc.label_mapper("entry", {"BOOK"})
    assert m(dict(text="Book")) == "BOOK" and m(dict(text="cat")) is None


def test_filter_corpus_and_entry_labels():
    manifest = dict(records=[
        dict(rec_(1, "asllvd-text-v1", "book"), partition="train"), dict(rec_(2, "asllvd-text-v1", "cat"), partition="val"),
        dict(rec_(3, "rit-text-r6", "go"), partition="train"), dict(rec_(4, "youtube-asl-v1", "a sentence"), partition="train")])
    lvd = rc.filter_corpus(manifest, "asllvd-text-v1")
    assert [r["sign"] for r in lvd["records"]] == ["s1", "s2"] and rc.filter_corpus(manifest, None) is manifest
    with pytest.raises(ValueError, match="no record"):
        rc.filter_corpus(manifest, "asllvd-text")
    assert rc.entry_labels([lvd, rc.filter_corpus(manifest, "rit-text-r6")]) == ["BOOK", "GO"]   # train only


def rec_(k, corpus, text):
    return dict(sign=f"s{k}", corpus=corpus, text=text, continuous=dict(status="converted", state_key="x", state_sha256=SHA,
                                                                       available_channels=["body"], seconds=1.))


@pytest.mark.parametrize("labelled,others,message", [
    ([("asllvd-text-v1", "entry"), ("youtube-asl-v1", "entry")], [], "youtube-asl-v1: not a release-clean"),
    ([("semlex-text-v2", "entry")], [], "semlex-text-v2"),
    ([("asl-citizen-video-estimate-v1", "label")], [], "mapping 'label'"),
    ([("rit-text-r6", "signbank")], [], "mapping 'signbank'"),
    ([("wlasl-text-r6", "entry")], [], "wlasl-text-r6"),
    ([("asllvd-text-v1", "entry")], ["youtube-asl-v1"], "youtube-asl-v1: not releasable"),
    ([("how2sign-two-view-text-v1", "entry")], [], "how2sign-two-view-text-v1: not a release-clean labelled"),
])
def test_the_release_check_refuses_everything_outside_how2sign_and_asllrp(labelled, others, message):
    with pytest.raises(ValueError, match=message):
        rc.release_check(labelled, others)


def test_the_release_check_passes_asllvd_rit_and_a_how2sign_template():
    rc.release_check([("asllvd-text-v1", "entry"), ("rit-text-r6", "entry")], ["how2sign-two-view-text-v1"])
    # T-c′ (clean retrain stage 1b GO) is the only release-clean tokenizer; d2's decoded copies still block release_ready
    assert rc.RELEASE_CLEAN_TOKENIZERS == frozenset({"training-runs/tokens-rvq-clean-s1b-d2c/checkpoints/step-00002000.pt"})
    assert "training-runs/tokens-rvq-d0b-r3d-d2/checkpoints/step-00005000.pt" not in rc.RELEASE_CLEAN_TOKENIZERS


# ---- training smoke on a tiny generator mix -------------------------------------------------------------------------

def text_record(store, sign, text, partition, *, corpus, performer, layout=None, **extra):
    r = record(store, sign, text.upper(), partition, performer=performer, corpus=corpus, layout=layout, **extra)
    r["text"] = text
    return r


@pytest.fixture()
def gen(world):  # noqa: F811
    """A generator mix as round10-mixed-v1 holds it: ASLLVD and RIT one-word text records, YouTube and Sem-Lex records
    (never to be read by a release-clean run), and How2Sign (train c01 for the template, a c00 test record)."""
    s = world["store"]
    recs = []
    for g in ("book", "cat", "dog"):
        recs.append(text_record(s, f"lvd-{g}", g, "train", corpus="asllvd-text-v1", performer="8" * 64))
        for p in "9f":                                        # two validation signers: signer-disjoint halves
            recs.append(text_record(s, f"lvd-v{p}-{g}", g, "val", corpus="asllvd-text-v1", performer=p * 64))
        recs.append(text_record(s, f"lvd-t-{g}", g, "test", corpus="asllvd-text-v1", performer="a" * 64))
    for g in ("book", "go", "a lot"):
        recs.append(text_record(s, f"rit-{g}", g, "train", corpus="rit-text-r6", performer="1" * 64))
        for p in "23":
            recs.append(text_record(s, f"rit-v{p}-{g}", g, "val", corpus="rit-text-r6", performer=p * 64))
    recs.append(text_record(s, "yt-1", "a whole caption", "train", corpus="youtube-asl-v1", performer="4" * 64))
    recs.append(text_record(s, "yt-2", "book", "train", corpus="youtube-asl-v1", performer="4" * 64))
    recs.append(text_record(s, "sem-1", "cat", "train", corpus="semlex-text-v2", performer="5" * 64))
    recs.append(text_record(s, "gen-h2s-1", "a How2Sign sentence.", "train", corpus="how2sign-two-view-text-v1",
                            performer="c" * 64, signer_component="c01", layout=TWO_VIEW))
    recs.append(text_record(s, "gen-h2s-test", "a test sentence.", "test", corpus="how2sign-two-view-text-v1",
                            performer="c" * 64, signer_component="c00"))
    world["gen"] = s.manifest("gen.json", "gen-mix", recs)
    world["gen_template"] = f"gen.json@{world['gen']}:how2sign-two-view-text-v1"
    return world


def clean_args(w, run="clean", *extra, corpora=None):
    corpora = corpora if corpora is not None else [f"gen.json@{w['gen']}:entry:1:corpus=rit-text-r6"]
    return ["--store", f"dir:{w['root']}", "--manifest-key", "gen.json", "--manifest-sha256", w["gen"], "--run", run,
            "--steps", "4", "--augment", "--validity-dropout", ".3", "--release-clean", "--primary-corpus",
            "asllvd-text-v1", *[x for c in corpora for x in ("--corpus", c)], "--conform-template", w["gen_template"],
            *TINY, *extra]


def test_release_clean_training_smoke(gen, monkeypatch):
    w = gen
    read = []
    import signtranslator.data_engineering.corpus_manifest as cm
    original = cm.load_sample

    def spy(r, *a, **k):
        read.append(r.get("sign"))
        return original(r, *a, **k)
    monkeypatch.setattr(cm, "load_sample", spy)
    monkeypatch.setattr("signtranslator.generation.sign_recognizer.load_sample", spy)
    assert trainer.main(clean_args(w)) == 0
    run = json.loads((w["root"] / "training-runs/clean/run.json").read_text())
    assert run["labels"] == ["A LOT", "BOOK", "CAT", "DOG", "GO"]          # the generator's entries, upper-cased
    data = run["data"]
    assert set(data["corpora"]) == {"asllvd-text-v1", "rit-text-r6"}
    assert data["corpora"]["asllvd-text-v1"]["counts"]["drop:test_partition"] == 3
    parts = data["partitions"]
    assert parts["train"] == 6 and parts["select:asllvd-text-v1"] == parts["gate:asllvd-text-v1"] == 3
    assert parts["select:rit-text-r6"] == parts["gate:rit-text-r6"] == 3
    release = data["release"]
    assert release["clean_data"] and release["release_ready"] and release["blockers"] == []
    assert release["template_corpus"] == "how2sign-two-view-text-v1" and release["recon_tokenizer"] is None
    assert run["args"]["release_clean"] is True and run["args"]["labels_from_run"] is None
    assert not any(s.startswith(("yt-", "sem-", "gen-h2s-test", "lvd-t-")) for s in read)   # nothing outside the clean data
    best = json.loads((w["root"] / "training-runs/clean/best.json").read_text())
    assert not any(k.startswith("gate:") for k in best["validation"])         # selection never reads the gate halves
    assert trainer.main(clean_args(w)) == 0                                  # resumes on the same data


@pytest.mark.parametrize("change,message", [
    (lambda a: [x for x in a if x != "--release-clean"], "--primary-corpus"),
    (lambda a: a[:a.index("--primary-corpus")] + a[a.index("--primary-corpus") + 2:], "needs --primary-corpus"),
    (lambda a: a + ["--labels-from-run", "v2"], "--labels-from-run is refused"),
])
def test_release_clean_option_refusals(gen, change, message):
    with pytest.raises(SystemExit, match=message):
        trainer.main(change(clean_args(gen, "bad")))
    assert not (gen["root"] / "training-runs/bad/run.json").exists()


@pytest.mark.parametrize("spec,message", [
    ("gen.json@{sha}:entry:1:corpus=youtube-asl-v1", "youtube-asl-v1: not a release-clean"),
    ("gen.json@{sha}:entry:1:corpus=semlex-text-v2", "semlex-text-v2: not a release-clean"),
    ("gen.json@{sha}:signbank:1:corpus=rit-text-r6", "mapping 'signbank'"),
    ("gen.json@{sha}:entry:1:corpus=nope", "no record of that corpus"),
    ("gen.json@{sha}:entry", "a release-clean"),                              # the whole mix: YouTube among it
])
def test_release_clean_refuses_non_releasable_corpora(gen, spec, message):
    with pytest.raises(SystemExit, match=message):
        trainer.main(clean_args(gen, "bad", corpora=[spec.format(sha=gen["gen"])]))
    assert not (gen["root"] / "training-runs/bad/run.json").exists()


def test_release_clean_refuses_a_non_releasable_template_and_needs_the_option_for_entry_specs(gen):
    args = clean_args(gen, "bad")
    args[args.index(gen["gen_template"])] = f"gen.json@{gen['gen']}:youtube-asl-v1"
    with pytest.raises(SystemExit, match="youtube-asl-v1: not releasable"):
        trainer.main(args)
    plain = [x for x in clean_args(gen, "bad2") if x not in ("--release-clean",)]
    plain = plain[:plain.index("--primary-corpus")] + plain[plain.index("--primary-corpus") + 2:]
    with pytest.raises(SystemExit, match="need --release-clean"):
        trainer.main(plain)


def test_accuracy_read_against_a_comparator_with_another_label_space(gen, tmp_path):
    w = gen
    assert trainer.main(["--store", f"dir:{w['root']}", "--manifest-key", "cit.json", "--manifest-sha256", w["cit"],
                         "--run", "base", "--steps", "4", "--gloss-map-key", "map.json",
                         "--corpus", f"lvd.json@{w['lvd']}:signbank", "--conform-template", w["template"], *TINY]) == 0
    # the comparator (an ASL Citizen-style label space, as v3d's): BOOK, CAT, DOG; no GO, no A LOT
    assert trainer.main(clean_args(w)) == 0
    out = tmp_path / "acc.json"
    assert rs.main(["accuracy", "--store", f"dir:{w['root']}", "--run", "clean", "--baseline-run", "base", "--bootstrap",
                    "50", "--cache-dir", str(tmp_path / "c"), "--output-file", str(out)]) == 0
    report = json.loads(out.read_text())
    rows = report["rows"]
    assert report["clips"] == 6 and {r["corpus"] for r in rows} == {"asllvd-text-v1", "rit-text-r6"}
    assert all(r["sign"].startswith(("lvd-v", "rit-v")) for r in rows)         # gate halves of validation only
    assert all(r["rank"] is not None for r in rows)
    for r in rows:                                                             # the comparator labels only its own
        assert (r["baseline_rank"] is None) == (r["entry"] in ("GO", "A LOT"))
    paired = report["overall"]["paired"]
    assert paired["clips"] == sum(r["baseline_rank"] is not None for r in rows)
    assert report["overall"]["selector"]["clips"] == 6
    with pytest.raises(SystemExit, match="written once"):
        rs.main(["accuracy", "--store", f"dir:{w['root']}", "--run", "clean", "--baseline-run", "base", "--bootstrap", "5",
                 "--cache-dir", str(tmp_path / "c"), "--output-file", str(out)])
    with pytest.raises(SystemExit, match="not a release-clean run"):
        rs.main(["accuracy", "--store", f"dir:{w['root']}", "--run", "base", "--baseline-run", "base", "--bootstrap", "5",
                 "--cache-dir", str(tmp_path / "c"), "--output-file", str(tmp_path / "x.json")])


def test_paired_summary_bootstraps_over_entries():
    rows = [dict(entry="A", rank=1, baseline_rank=3), dict(entry="A", rank=1, baseline_rank=1),
            dict(entry="B", rank=7, baseline_rank=1), dict(entry="C", rank=2, baseline_rank=None)]
    out = rs.paired_summary(rows, bootstrap=200)
    assert out["selector"] == dict(clips=4, top1=0.5, top5=0.75) and out["baseline"]["clips"] == 3
    p = out["paired"]
    assert p["clips"] == 3 and p["entries"] == 2
    assert p["top1"]["difference"] == pytest.approx((2 - 2) / 3, abs=1e-4)
    assert p["top5"]["difference"] == pytest.approx((2 - 3) / 3, abs=1e-4)
    assert p["top5"]["ci95"][0] <= p["top5"]["difference"] <= p["top5"]["ci95"][1]


# ---- the D20-free sentence set --------------------------------------------------------------------------------------

def d20_like(n=6):
    records = [dict(sign=f"s{k}", text=f"text {k}", signer_component="c01", state_key=f"k{k}", state_sha256=SHA)
               for k in range(n)]
    return dict(kind="round20-sentence-set", set="D20", manifest_key="mix.json", manifest_sha256="b" * 64,
                records=records, sentences=n)


def test_the_free_set_is_d20_without_the_rater_draw_in_d20_order(tmp_path):
    d20 = d20_like()
    payload = json.dumps(d20).encode()
    sha = hashlib.sha256(payload).hexdigest()
    draw = dict(sentences_sha256=sha, signs=["s4", "s1"], pilot=["s4"], main=["s1"])
    out = rs.free_set(d20, draw, d20_sha=sha)
    assert [r["sign"] for r in out["records"]] == ["s0", "s2", "s3", "s5"] and out["set"] == "D20-free"
    assert out["counts"] == dict(d20=6, excluded_rater_draw=2, kept=4) and out["sentences"] == 4
    assert out["records"][0] == d20["records"][0] and out["kind"] == "round20-sentence-set"
    import round20_lib as lib
    assert set(out) >= set(lib.set_payload("x", [], manifest_key="m", manifest_sha256="s", rule="r", counts={}))
    for bad, message in ((dict(draw, sentences_sha256="c" * 64), "another sentence set"),
                         (dict(draw, signs=["s1", "zz"]), "distinct D20 clips"),
                         (dict(draw, signs=["s1", "s1"]), "distinct D20 clips"),
                         (dict(draw, signs=[]), "distinct D20 clips")):
        with pytest.raises(SystemExit, match=message):
            rs.free_set(d20, bad, d20_sha=sha)
    with pytest.raises(SystemExit, match="must be D20"):
        rs.free_set(dict(d20, set="C20"), draw, d20_sha=sha)


def test_free_set_command_pins_its_inputs_and_writes_once(tmp_path):
    from train_text_to_motion import make_store
    store = make_store(f"dir:{tmp_path / 'store'}")
    d20 = json.dumps(d20_like()).encode()
    store.put("d20.json", d20)
    sha = hashlib.sha256(d20).hexdigest()
    draw = json.dumps(dict(sentences_sha256=sha, signs=["s0"])).encode()
    store.put("draw.json", draw)
    common = ["free-set", "--store", f"dir:{tmp_path / 'store'}", "--d20-key", "d20.json", "--d20-sha256", sha,
              "--draw-key", "draw.json"]
    with pytest.raises(SystemExit, match="does not match its pin"):            # the draw's pin is the real one
        rs.main(common + ["--output-file", str(tmp_path / "a.json")])
    common += ["--draw-sha256", hashlib.sha256(draw).hexdigest()]
    assert rs.main(common + ["--output-file", str(tmp_path / "a.json")]) == 0
    assert json.loads((tmp_path / "a.json").read_text())["counts"]["kept"] == 5
    with pytest.raises(SystemExit, match="written once"):
        rs.main(common + ["--output-file", str(tmp_path / "a.json")])


# ---- the word cache: a second selector reads the same samples ---------------------------------------------------------

def test_a_paired_cache_shares_every_sample_and_differs_only_in_the_choice(tmp_path, stage2_store, monkeypatch):  # noqa: F811
    import validate_sign_recognizer as vsr
    from scripts.round20_word_cache import main as cache_main
    store, sha, *_ = stage2_store
    put_gains(store)
    labels = {"v3": ["CUT", "ONION", "SALT", "HEAT", "KNIFE", "HALF", "NOW", "STIR"], "clean": ["CUT", "SALT", "STIR"]}
    monkeypatch.setattr(vsr, "load_model", lambda store, run, device: (run, labels[run], {"checkpoint_key": f"{run}.pt"}))

    def logits_of(model, states, device, batch=64):                # opposite readers of the right hand's activity
        out = torch.zeros(len(states), len(labels[model]))
        for i, s in enumerate(states):
            rh = s.channels["right_hand"]
            level = float(np.abs(rh.values[rh.valid]).mean()) if rh.valid.any() else 0.
            out[i, 0] = 10 * level if model == "v3" else -10 * level
        return out
    monkeypatch.setattr(vsr, "logits_of", logits_of)
    common = ["--store", f"dir:{tmp_path / 'store'}", "--mix-key", "mix.json", "--mix-sha256", sha, "--clips", "5",
              "--limit", "3", "--checkpoint-key", "prior.pt", "--samples", "3", "--choose", "1,3", "--device", "cpu"]
    assert cache_main(["run", "--prefix", "cache/alone", "--recognizer-run", "v3", *common]) == 0
    assert cache_main(["run", "--prefix", "cache/v3", "--recognizer-run", "v3", "--alt-recognizer-run", "clean",
                       "--alt-prefix", "cache/clean", *common]) == 0
    for prefix in ("cache/alone", "cache/v3", "cache/clean"):
        assert cache_main(["merge", "--store", f"dir:{tmp_path / 'store'}", "--prefix", prefix]) == 0
    alone, v3, clean = (json.loads(store.get(f"{p}/index.json")) for p in ("cache/alone", "cache/v3", "cache/clean"))
    def keyless(rows):
        return [dict(r, chosen={n: {k: v for k, v in c.items() if k != "state_key"} for n, c in r["chosen"].items()})
                for r in rows]
    assert keyless(v3["entries"]) == keyless(alone["entries"])      # the main cache is the single-recogniser cache
    assert {k: v for k, v in v3["settings"].items() if k != "paired_cache"} == alone["settings"]
    assert v3["settings"]["paired_cache"]["prefix"] == "cache/clean" and clean["settings"]["recognizer_run"] == "clean"
    assert clean["settings"]["paired_cache"]["recognizer_run"] == "v3"
    differ = 0
    for a, b in zip(v3["entries"], clean["entries"]):
        assert a["entry"] == b["entry"] and a["seeds"] == b["seeds"] and a["seconds"] == b["seconds"]
        if a["label"] and b["label"]:
            assert np.argsort(a["scores"]).tolist() == np.argsort(b["scores"])[::-1].tolist()   # read the other way
            differ += a["chosen"]["3"]["index"] != b["chosen"]["3"]["index"]
        if not b["label"]:
            assert b["scorer"] == "prior_pmi"
        k = b["chosen"]["3"]["index"]                              # the same sample is the same state in both caches
        if a["chosen"]["3"]["index"] == k:
            assert a["chosen"]["3"]["state_sha256"] == b["chosen"]["3"]["state_sha256"]
    assert differ >= 1
    with pytest.raises(SystemExit):
        cache_main(["run", "--prefix", "cache/x", "--recognizer-run", "v3", "--alt-recognizer-run", "clean", *common])
    with pytest.raises(SystemExit, match="exists"):
        cache_main(["run", "--prefix", "cache/new", "--recognizer-run", "v3", "--alt-recognizer-run", "clean",
                    "--alt-prefix", "cache/clean", *common])
    assert not store.exists("cache/new/shard-0-of-1.json")


def test_fresh_draws_take_d20_or_the_pinned_free_set_only(tmp_path):
    from scripts.round20_word_cache import main as cache_main
    common = ["run", "--store", f"dir:{tmp_path / 'store'}", "--prefix", "c", "--checkpoint-key", "p.pt", "--draw", "1",
              "--device", "cpu"]
    with pytest.raises(SystemExit) as stop:
        cache_main(common + ["--sentences-key", "other.json", "--sentences-sha256", "0" * 64])
    assert stop.value.code == 2                                       # refused by the argument check
    with pytest.raises(Exception) as later:                           # the free set passes it; the empty store stops later
        cache_main(common + ["--sentences-key", rs.FREE_SET_KEY, "--sentences-sha256", rs.FREE_SET_SHA])
    assert not (isinstance(later.value, SystemExit) and later.value.code == 2)
