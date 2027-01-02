"""Clean retrain stage 2: the CPU refits (docs/research/clean_retrain_stage2_plan.md 1.1 rows 4, 7, 8 and 12; 5.1 item
6) and pre-tests PT4 and PT5's vocabulary part (reports/clean_retrain_s2_prep_bars.md). Report only: every refit lives
under a new name; no RC0 pin, configuration or constant changes.

Subcommands:
- ``vocab``: r-clean, ``compositional.training_vocabulary`` of the clean prior mix over ASLLVD and RIT train records
  (their median seconds), against r10 (PT5 bar 1: 2,100 ± 21 entries).
- ``stage2``: control A (``round15_stage2_fit.fit_model`` on round10 reproduces ``42389ca4…``) and the clean refit
  (``fit_model_clean``: the clean mix, corpora ASLLVD and RIT, **no ASL Citizen gloss map and no ASL-LEX 2.0**: neither
  key is read), with a comparison of their tables (PT4).
- ``density``: control B (``EMPTY_DENSITY`` re-derived with r10: 1.2824) and the clean constant with r-clean (PT4).

Inputs: R2 (read only) with ``--local KEY=PATH`` overrides for pre-fetched copies; every payload is SHA-checked where a
pin exists. Writes one JSON per subcommand (``--output-file``, refuses to overwrite).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

ACQ = "acquisition/2026-10-17-v1"
R10 = (f"{ACQ}/youtube-asl-v1/round10-mixed-v1/manifest.json",
       "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a")
CLEAN_MIX = (f"{ACQ}/derived/clean-retrain-s2/clean-prior-core-v1/manifest.json",
             "6548426986dfaf644a6d9c2fb138230a9cb03e9757526af77aaa62d90b294584")
CLEAN_CORPORA = ("asllvd-text-v1", "rit-text-r6")
RC0_STAGE2_SHA = "42389ca48d48ac9923843557d66cd3e98c0faf0d5df54a3d5752ddb41f4e6f21"
RC0_EMPTY_DENSITY = 1.2824
DURATION = dict(intercept=-0.083, slope=0.3691)          # RC0's duration model (configs/rc0/candidate_v6.json)
PLAN_CLEAN_ENTRIES = 2100
#: the two inputs the clean stage-2 model must not read (plan 1.1 row 8)
NON_CLEAN_STAGE2_INPUTS = ("citizen_map", "asllex")


class OverlayStore:
    """A read-only store: keys in ``local`` come from local files, everything else from ``base``."""

    def __init__(self, base, local: dict[str, str]):
        self.base, self.local, self.read = base, dict(local), []

    def get(self, key: str) -> bytes:
        self.read.append(key)
        return Path(self.local[key]).read_bytes() if key in self.local else self.base.get(key)

    def exists(self, key: str) -> bool:
        return key in self.local or self.base.exists(key)

    def list(self, prefix: str):
        return self.base.list(prefix)


def manifest_at(store, key: str, sha: str) -> dict:
    payload = store.get(key)
    digest = hashlib.sha256(payload).hexdigest()
    if digest != sha:
        raise SystemExit(f"{key}: SHA-256 {digest}, expected {sha}")
    return json.loads(payload)


def clean_vocabulary(manifest) -> dict[str, float]:
    """r-clean: {entry: typical seconds} of the clean mix's ASLLVD and RIT train records."""
    from signtranslator.generation.compositional import training_vocabulary
    bad = {r.get("corpus") for r in manifest["records"] if r.get("partition") == "train"} - {
        "how2sign-two-view-text-v1", "asllrp-dai2-plan-v2", *CLEAN_CORPORA}
    if bad:
        raise SystemExit(f"the clean mix holds non-clean corpora: {sorted(bad)}")
    return training_vocabulary(manifest, CLEAN_CORPORA)


def vocab_report(r_clean: dict, r10: dict) -> dict:
    common = set(r_clean) & set(r10)
    changed = {e: (r10[e], r_clean[e]) for e in sorted(common) if abs(r10[e] - r_clean[e]) > 1e-9}
    return dict(entries=len(r_clean), r10_entries=len(r10), in_both=len(common), only_clean=len(set(r_clean) - set(r10)),
                r10_only=len(set(r10) - set(r_clean)), seconds_changed=len(changed),
                seconds_changed_median_abs=round(statistics.median(abs(a - b) for a, b in changed.values()), 4) if changed else 0.,
                sha256=hashlib.sha256(json.dumps(r_clean, sort_keys=True).encode()).hexdigest(),
                bar=dict(rule=f"{PLAN_CLEAN_ENTRIES} +/- 21 entries", passes=abs(len(r_clean) - PLAN_CLEAN_ENTRIES) <= 21))


# ---- the stage-2 model ----------------------------------------------------------------------------------------------

def load_clean_inputs(store, mix_key: str, mix_sha256: str) -> tuple[dict, dict]:
    """``round15_stage2_fit.load_inputs`` without the ASL Citizen gloss map and ASL-LEX 2.0: neither key is read; they
    enter the fit as empty (no exact citizen codes, no ASL-LEX rows)."""
    import round15_stage2_fit as fit
    keys = {k: v for k, v in fit.KEYS.items() if k not in NON_CLEAN_STAGE2_INPUTS}
    shas, data = {}, {}
    for name, key in list(keys.items()) + [("mix", mix_key)]:
        payload = store.get(key)
        shas[key] = hashlib.sha256(payload).hexdigest()
        data[name] = payload
    if shas[mix_key] != mix_sha256:
        raise SystemExit(f"{mix_key} does not match its SHA-256")
    parsed = dict(utterances=json.loads(data["utterances"])["items"], pairs=json.loads(data["pairs"])["pairs"],
                  citizen_map={"mapping": {}}, signbank_lexicon=json.loads(data["signbank_lexicon"]), asllex=[],
                  manifest=json.loads(data["mix"]))
    return parsed, shas


def fit_model_clean(store, mix_key: str, mix_sha256: str, corpora=CLEAN_CORPORA) -> tuple[dict, dict]:
    """The clean stage-2 model (plan 1.1 row 8): ``fit_model``'s fit on the clean mix's ASLLVD and RIT records with no
    ASL Citizen gloss map and no ASL-LEX. The model records its inputs (none of the two) and ``clean_inputs``."""
    import round15_stage2_fit as fit
    parsed, shas = load_clean_inputs(store, mix_key, mix_sha256)
    prep = fit.prepare(parsed, tuple(corpora))
    model = fit.fit_stage2(prep["train"], prep["vocab"], prep["lexicon"], prep["annotated"])
    model.update(inputs=dict(sorted(shas.items())), corpora=list(corpora), mix_key=mix_key,
                 clean_inputs=dict(removed=list(NON_CLEAN_STAGE2_INPUTS), rule="docs/research/clean_retrain_stage2_plan.md 1.1 row 8"))
    from signtranslator.generation import compositional_grammar as cg
    model["sha256"] = cg.model_sha256(model)
    return model, prep


def check_clean_model(model: dict) -> list[str]:
    """What must hold of a clean stage-2 model: no recorded input is the citizen map or ASL-LEX, no lexicon entry comes
    from an ASL-LEX tier, the corpora are the clean ones."""
    import round15_stage2_fit as fit
    out = []
    banned = {fit.KEYS[k] for k in NON_CLEAN_STAGE2_INPUTS}
    if banned & set(model.get("inputs") or {}):
        out.append("a non-clean input is recorded")
    if any(v.get("tier", "").startswith("asllex") for v in (model.get("lexicon") or {}).values()):
        out.append("an ASL-LEX lexicon tier")
    if tuple(model.get("corpora") or ()) != CLEAN_CORPORA:
        out.append("corpora are not ASLLVD and RIT")
    return out


def compare_models(a: dict, b: dict) -> dict:
    """Report: lexicon size by tier, structure and timing table sizes and shared values, A (RC0) against B (clean)."""
    def tiers(m):
        return dict(sorted(collections.Counter(v["tier"] for v in m["lexicon"].values()).items()))

    def sizes(d):
        return {k: (len(v) if isinstance(v, (dict, list)) else v) for k, v in sorted(d.items())}
    la, lb = a["lexicon"], b["lexicon"]
    shared = set(la) & set(lb)
    return dict(lexicon=dict(rc0=len(la), clean=len(lb), rc0_tiers=tiers(a), clean_tiers=tiers(b), shared_keys=len(shared),
                             same_target=sum(la[k]["entry"] == lb[k]["entry"] for k in shared)),
                structure=dict(rc0=sizes(a["structure"]), clean=sizes(b["structure"])),
                timing=dict(rc0=sizes(a["timing"]), clean=sizes(b["timing"]),
                            scalars={k: [a["timing"][k], b["timing"].get(k)] for k in sorted(a["timing"])
                                     if isinstance(a["timing"][k], (int, float))}),
                train_utterances=[a["train_utterances"], b["train_utterances"]])


# ---- EMPTY_DENSITY ---------------------------------------------------------------------------------------------------

def train_texts(manifest) -> list[str]:
    """How2Sign c02 and c04 train captions (``timed_vocab_read.train_texts``'s set; text only)."""
    return [r["text"] for r in manifest["records"] if r.get("corpus") == "how2sign-two-view-text-v1"
            and r.get("partition") == "train" and r.get("signer_component") in ("c02", "c04") and r.get("text")]


def empty_density(texts, vocab) -> dict:
    """``timed_vocab_read.derivation``'s ``empty_density``: the median of n0 x 24 / F0 over the sentences whose official
    selection (round 15 stage 1, no options) is not empty; F0 the official frames of RC0's duration model."""
    import modality_read as M
    from signtranslator.generation import timed_vocabulary as TVL
    from signtranslator.generation.composition_v2 import predicted_seconds
    dens, empty = [], 0
    for t in texts:
        _, words, _ = M.selection(t, vocab, None)
        f0 = TVL.official_frames(predicted_seconds(DURATION, t))
        if words:
            dens.append(len(words) * TVL.FPS / f0)
        else:
            empty += 1
    import numpy as np
    return dict(sentences=len(texts), official_nonempty=len(dens), official_empty=empty,
                empty_density=round(float(np.median(dens)), 4), official_density_mean=round(float(np.mean(dens)), 4))


CLEAN_EMPTY_DENSITY = 1.1818          # PT4's clean re-derivation (reports/clean_retrain_s2_pt4_density.json); the draft rule's value


class clean_empty_density:
    """Context manager: ``timed_vocabulary.timed_frames``' default ``empty_density`` set to the clean build's value inside
    the block (callers such as ``meaning_pack_read.form_frames`` pass none), restored on exit. The module constant
    ``EMPTY_DENSITY`` (RC0's 1.2824) is never changed."""

    def __init__(self, value: float = CLEAN_EMPTY_DENSITY):
        self.value = float(value)

    def __enter__(self):
        from signtranslator.generation import timed_vocabulary as TVL
        self.saved = dict(TVL.timed_frames.__kwdefaults__)
        TVL.timed_frames.__kwdefaults__["empty_density"] = self.value
        return self

    def __exit__(self, *exc):
        from signtranslator.generation import timed_vocabulary as TVL
        TVL.timed_frames.__kwdefaults__.clear()
        TVL.timed_frames.__kwdefaults__.update(self.saved)
        return False


# ---- main ------------------------------------------------------------------------------------------------------------

def write_once(path: str, payload: dict) -> None:
    p = Path(path)
    if p.exists():
        raise SystemExit(f"{p} exists (write-once)")
    p.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=("vocab", "stage2", "density"))
    ap.add_argument("--store", default="r2")
    ap.add_argument("--local", action="append", default=[], help="KEY=PATH: read KEY from a local copy (SHA-checked)")
    ap.add_argument("--output-file", required=True)
    ap.add_argument("--model-dir", help="stage2: write both models here (local; ASLLRP-derived terms)")
    a = ap.parse_args(argv)
    from train_text_to_motion import make_store
    store = OverlayStore(make_store(a.store), dict(x.split("=", 1) for x in a.local))
    clean = manifest_at(store, *CLEAN_MIX)
    r_clean = clean_vocabulary(clean)
    out = dict(kind=f"clean-s2-refit-{a.command}", clean_mix=list(CLEAN_MIX))
    if a.command == "vocab":
        from signtranslator.generation.compositional import ROUND15_CORPORA, training_vocabulary
        r10 = training_vocabulary(manifest_at(store, *R10), ROUND15_CORPORA)
        out.update(vocab_report(r_clean, r10), r_clean=r_clean)
    elif a.command == "stage2":
        import round15_stage2_fit as fit
        control, _ = fit.fit_model(store, *R10)
        store.read.clear()
        model, prep = fit_model_clean(store, *CLEAN_MIX)
        banned_read = sorted({fit.KEYS[k] for k in NON_CLEAN_STAGE2_INPUTS} & set(store.read))
        out.update(control=dict(sha256=control["sha256"], reproduces=control["sha256"] == RC0_STAGE2_SHA),
                   clean=dict(sha256=model["sha256"], inputs=model["inputs"], problems=check_clean_model(model),
                              vocabulary=len(prep["vocab"])),
                   clean_fit_read=sorted(set(store.read)), banned_read=banned_read,
                   comparison=compare_models(control, model),
                   bar=dict(passes=control["sha256"] == RC0_STAGE2_SHA and not check_clean_model(model) and not banned_read))
        if a.model_dir:
            for name, m in (("rc0-42389ca4", control), (f"clean-{model['sha256'][:8]}", model)):
                Path(a.model_dir, f"stage2-{name}.json").write_text(json.dumps(m, sort_keys=True))
    else:
        m10 = manifest_at(store, *R10)
        from signtranslator.generation.compositional import ROUND15_CORPORA, training_vocabulary
        r10 = training_vocabulary(m10, ROUND15_CORPORA)
        texts = train_texts(m10)
        control = empty_density(texts, r10)
        cleaned = empty_density(texts, r_clean)
        out.update(control=dict(control, reproduces=control["empty_density"] == RC0_EMPTY_DENSITY),
                   clean=cleaned, bar=dict(passes=control["empty_density"] == RC0_EMPTY_DENSITY))
    write_once(a.output_file, out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("r_clean",)}, sort_keys=True)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
