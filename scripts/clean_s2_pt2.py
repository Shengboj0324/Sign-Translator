"""Clean retrain stage 2, pre-test PT2 (reports/clean_retrain_s2_prep_bars.md, PT2; no bar, a measurement): does
copying grow with exposure? Mac CPU only; reads R2, writes nothing to R2; no instrument reads anything.

- **Entries:** the 100 r-clean entries (``compositional.training_vocabulary`` of round10 over ASLLVD and RIT train
  records) with the smallest SHA-256(``clean-s2-pt2|`` + entry).
- **Samples:** 16 per entry from L11c step 20000, F12 step 60000 and W14b step 30000 (SHA-pinned), each generated as
  the composition generates a word (``generate_rvq_motion``, guidance 1.5, part temperatures body/hands 1.1, face 1.0)
  at the entry's r-clean typical seconds, resampled to 24 fps, **without decoder gains** (``load_generator(...,
  decoder_gains=False)``; ``make_post(None)`` smooths the head only). Seeds ``rerank_seeds(draw_seed(e, 900), 16)``.
- **Copy:** ``signtranslator.eval.copy_share`` (W2's definition). References: every ASLLVD and RIT train clip of
  round10 as the prior is served it (the trimmed window, conformed to How2Sign's first train record's layout, 24 fps);
  thresholds from their d2 round trips (pre-gain; all three priors decode with d2).

Subcommands (run in this order, one process at a time): ``generate --checkpoint {w14b,l11c,f12}``, ``references``,
``cache`` (the stored no-gains W14b cache's best-of-16 states of clean entries, report only), ``measure`` (writes the
report JSON). Intermediate features live in ``--work`` (scratch).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.eval import copy_share as CS  # noqa: E402

O = "acquisition/2026-10-17-v1/youtube-asl-v1"
R10 = (f"{O}/round10-mixed-v1/manifest.json", "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a")
CHECKPOINTS = {
    "l11c": ("training-runs/tokens-rvq-d0b-prior-r11-l11c/checkpoints/step-00020000.pt",
             "0dc0b2122180da8438d8a414939efe2af0c782203d6dc597fa4ef032ba2e784c",
             "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"),
    "f12": ("training-runs/tokens-rvq-d0b-prior-r12-f12/checkpoints/step-00060000.pt",
            "99b235d30db16491f5f2d5713f4dd99b570a535d990e878b24f04173874aa51e",
            "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"),
    "w14b": ("training-runs/tokens-rvq-d0b-prior-r14b-w14b/checkpoints/step-00030000.pt",
             "0a689471fc6ea90277ba29fd96650119e404da6ccc63907978b9e3edaa71e563",
             "710a3941dce4abf099a336705203a719f441c8cac5847b0e59ed7679d515eb7d"),
}
# expected ASLLVD clip views at each checkpoint (reports/clean_retrain_stage2_plan_calc.json, exposure.w14b_chain)
VIEWS = {"l11c": 94.9, "f12": 169.5, "w14b": 197.2}
D2 = ("training-runs/tokens-rvq-d0b-r3d-d2/checkpoints/step-00005000.pt",
      "021ee00a777261f915c2738efb671115c71eaf790f953ffc791931761dda08de")
CACHE = (f"{O}/round20/phase-a/cache-w14b-nogains-r10/index.json",)       # report only; its SHA-256 is recorded
CORPORA = ("asllvd-text-v1", "rit-text-r6")
H2S = "how2sign-two-view-text-v1"
SALT = "clean-s2-pt2|"
DRAW = 900
SAMPLES = 16
ENTRIES = 100
GUIDANCE = 1.5
TEMPERATURE = {"body": 1.1, "left_hand": 1.1, "right_hand": 1.1, "face": 1.0}
FPS = 24



def nonmanual_of(state) -> dict:
    """Guard N's measures of one state at 24 fps (``nonmanual_activity.state_activity``, the one definition), under the
    key names of this script's file."""
    from signtranslator.eval import nonmanual_activity as N
    s24 = CS.at_24(state)
    act = N.state_activity(s24, 24.)
    return dict(seconds=len(s24.timestamps) / 24., face_velocity_rms=act["face_rms"], blink_events_per_s=act["blink_rate"])

def store_():
    from signtranslator.data.text_motion_dataset import R2Store
    return R2Store(os.environ)


def manifest(local: str | None):
    raw = Path(local).read_bytes() if local else store_().get(R10[0])
    if hashlib.sha256(raw).hexdigest() != R10[1]:
        raise SystemExit("round10 manifest SHA-256 mismatch")
    return json.loads(raw)


def entry_of(text: str) -> str:
    from signtranslator.generation.compositional import normalise
    return " ".join(normalise(text))


def clean_records(man):
    from signtranslator.data_engineering.corpus_manifest import usable_channels
    return [r for r in man["records"] if r.get("corpus") in CORPORA and r.get("partition") == "train" and r.get("text")
            and usable_channels(r, "continuous")]


def chosen_entries(vocab) -> list[str]:
    return sorted(vocab, key=lambda e: hashlib.sha256((SALT + e).encode()).hexdigest())[:ENTRIES]


def template_of(man, cache, fetch):
    from signtranslator.data_engineering.corpus_manifest import load_sample
    r = next(r for r in man["records"] if r.get("corpus") == H2S and r.get("partition") == "train")
    return load_sample(r, "continuous", cache=cache, fetch=fetch)


def save(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **obj) if isinstance(obj, dict) and all(isinstance(v, np.ndarray) for v in obj.values()) \
            else f.write(json.dumps(obj, sort_keys=True).encode())
    os.replace(tmp, path)


def cmd_generate(args) -> int:
    import torch
    torch.set_num_threads(1)
    from signtranslator.generation.compositional import training_vocabulary
    from signtranslator.generation.motion_rvq import generate_rvq_motion
    from signtranslator.generation.rerank import rerank_seeds
    from signtranslator.pose.resample import resample_motion
    from evaluate_text_to_motion import load_generator
    from exposure_diagnostic import make_post
    from round20_lib import draw_seed
    store = store_()
    man = manifest(args.manifest)
    vocab = training_vocabulary(man, CORPORA)
    entries = chosen_entries(vocab)
    key, sha, mix = CHECKPOINTS[args.checkpoint]
    payload = store.get(key)
    if hashlib.sha256(payload).hexdigest() != sha:
        raise SystemExit(f"{key}: SHA-256 mismatch")
    del payload
    _, _, sample = load_generator(store, key, mix, "cpu", temperature=TEMPERATURE, decoder_gains=False)
    if sample.decoder_gains is not None:
        raise SystemExit("decoder gains are on")
    post = make_post(None)
    work = Path(args.work) / args.checkpoint
    work.mkdir(parents=True, exist_ok=True)
    nm, times = {}, {}
    for j, e in enumerate(entries):
        out = work / f"{hashlib.sha256(e.encode()).hexdigest()[:20]}.npz"
        meta = out.with_suffix(".json")
        if out.exists() and meta.exists():
            m = json.loads(meta.read_text())
            nm[e], times[e] = m["nonmanual"], m["seconds_taken"]
            continue
        start = time.time()
        seeds = rerank_seeds(draw_seed(e, DRAW), SAMPLES)
        feats, acts = {}, []
        for k, s in enumerate(seeds):
            raw = generate_rvq_motion(sample.prior, sample.tokenizer, [e], fps=FPS, durations=[float(vocab[e])],
                                      guidance=GUIDANCE, temperature=TEMPERATURE, seed=s)
            state = post(resample_motion(raw[0], FPS))
            feats[f"s{k}"] = CS.copy_features(state).astype(np.float32)
            acts.append(nonmanual_of(state))
        taken = round(time.time() - start, 1)
        save(out, feats)
        save(meta, dict(entry=e, seeds=list(map(int, seeds)), seconds=float(vocab[e]), nonmanual=acts,
                        seconds_taken=taken))
        nm[e], times[e] = acts, taken
        print(f"{args.checkpoint} {j + 1}/{len(entries)} {e!r} {taken} s", flush=True)
    if args.checkpoint == "w14b" and args.nonmanual_file:
        save(Path(args.nonmanual_file), nm)
    print(json.dumps(dict(checkpoint=args.checkpoint, entries=len(nm), mean_seconds_per_entry=float(np.mean(list(times.values()))))))
    return 0


def cmd_references(args) -> int:
    import torch
    torch.set_num_threads(1)
    from signtranslator.data.layout_adapter import conform
    from signtranslator.data_engineering.corpus_manifest import ContentCache, load_sample
    from evaluate_text_to_motion import at_rate
    from tokenizer_recognisability_check import round_trip
    import diagnose_tokenizer as dt
    store = store_()
    man = manifest(args.manifest)
    cache = ContentCache(Path(args.work) / "cache", int(args.cache_bytes))
    template = template_of(man, cache, store.get)
    if hashlib.sha256(store.get(D2[0])).hexdigest() != D2[1]:
        raise SystemExit("d2 SHA-256 mismatch")
    d2, _ = dt.load_tokenizer(store, D2[0])
    out = Path(args.work) / "refs"
    out.mkdir(parents=True, exist_ok=True)
    records = clean_records(man)
    start = time.time()
    with torch.no_grad():
        for j, r in enumerate(records):
            path = out / f"{hashlib.sha256(r['sign'].encode()).hexdigest()[:24]}.npz"
            if path.exists():
                continue
            state = at_rate(conform(load_sample(r, "continuous", cache=cache, fetch=store.get), template), FPS)
            rt = round_trip(d2, d2.config.motion, state, FPS)
            save(path, dict(real=CS.copy_features(state).astype(np.float32), rt=CS.copy_features(rt).astype(np.float32)))
            if (j + 1) % 500 == 0:
                print(f"references {j + 1}/{len(records)} {time.time() - start:.0f} s", flush=True)
    print(f"references done {len(records)} {time.time() - start:.0f} s", flush=True)
    return 0


def cmd_cache(args) -> int:
    from signtranslator.generation.compositional import training_vocabulary
    from evaluate_text_to_motion import load_state
    store = store_()
    man = manifest(args.manifest)
    vocab = training_vocabulary(man, CORPORA)
    raw = store.get(CACHE[0])
    sha = hashlib.sha256(raw).hexdigest()
    index = json.loads(raw)
    out = Path(args.work) / "cache-w14b-nogains"
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for row in index["entries"]:
        e = row["entry"]
        if e not in vocab or "16" not in row["chosen"]:
            continue
        c = row["chosen"]["16"]
        state = load_state(store, c["state_key"], c["state_sha256"])
        path = out / f"{hashlib.sha256(e.encode()).hexdigest()[:20]}.npz"
        save(path, dict(s0=CS.copy_features(state).astype(np.float32)))
        rows[e] = dict(index=c["index"], seconds=row["seconds"], state_sha256=c["state_sha256"])
    save(out / "rows.json", dict(index_key=CACHE[0], index_sha256=sha, entries=rows))
    print(json.dumps(dict(cache_entries=len(index["entries"]), clean_entries=len(rows), index_sha256=sha)))
    return 0


def load_refs(work: Path, records):
    """{corpus: [(entry, real, rt)]} and {entry: [(corpus, real)]}."""
    by_corpus, by_entry = {c: [] for c in CORPORA}, {}
    for r in records:
        z = np.load(work / "refs" / f"{hashlib.sha256(r['sign'].encode()).hexdigest()[:24]}.npz")
        e = entry_of(r["text"])
        by_corpus[r["corpus"]].append((e, z["real"].astype(np.float64), z["rt"].astype(np.float64)))
        by_entry.setdefault(e, []).append((r["corpus"], z["real"].astype(np.float64)))
    return by_corpus, by_entry


def score(folder: Path, entries, by_entry, thr, n_samples, refs_of=None):
    """Copy flags per entry; ``refs_of`` (report-only control) maps an entry to the entry whose train clips serve as
    its references instead of its own."""
    flags, one = {}, {}
    for e in entries:
        path = folder / f"{hashlib.sha256(e.encode()).hexdigest()[:20]}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        samples = [z[f"s{k}"].astype(np.float64) for k in range(n_samples)]
        flags[e], one[e] = CS.copy_flags(samples, by_entry[(refs_of or {}).get(e, e)], thr)
    return flags, one


def summarise(flags, one) -> dict:
    shares = CS.entry_shares(flags)
    multi = [v for e, v in shares.items() if not one[e]]
    single = [v for e, v in shares.items() if one[e]]
    return dict(all=CS.bootstrap_mean(list(shares.values())),
                multi_clip_entries=CS.bootstrap_mean(multi) if multi else None,
                one_clip_entries=dict(entries=len(single), mean=float(np.mean(single)) if single else None,
                                      copies=int(sum(sum(flags[e]) for e in flags if one[e]))),
                per_entry=shares)


def cmd_measure(args) -> int:
    from signtranslator.generation.compositional import training_vocabulary
    man = manifest(args.manifest)
    vocab = training_vocabulary(man, CORPORA)
    entries = chosen_entries(vocab)
    work = Path(args.work)
    records = clean_records(man)
    by_corpus, by_entry = load_refs(work, records)
    loo = CS.loo_distances(by_corpus)
    thr = CS.thresholds(loo)
    out = dict(kind="clean-retrain-s2-pt2", bars="reports/clean_retrain_s2_prep_bars.md (e72a41f), PT2",
               note="no bar: a measurement; it sets the F12 leg's schedule (plan 3.2) and W2's baseline",
               entries=dict(count=len(entries), salt=SALT, vocabulary=len(vocab), chosen=entries,
                            one_clip=[e for e in entries if len(by_entry[e]) == 1]),
               generation=dict(draw=DRAW, samples=SAMPLES, guidance=GUIDANCE, temperature=TEMPERATURE, decoder_gains=False,
                               seconds="r-clean typical seconds", device="cpu"),
               references=dict(records=len(records), per_corpus={c: len(v) for c, v in by_corpus.items()},
                               loo_clips={c: len(v) for c, v in loo.items()},
                               loo_quantiles={c: [float(np.percentile(v, q)) for q in (1, 5, 25, 50)] for c, v in loo.items()}),
               thresholds_d2=thr, checkpoints={}, views=VIEWS)
    shares_by_views = {}
    for name in ("l11c", "f12", "w14b"):
        folder = work / name
        flags, one = score(folder, entries, by_entry, thr, SAMPLES)
        if not flags:
            continue
        times = [json.loads((folder / f"{hashlib.sha256(e.encode()).hexdigest()[:20]}.json").read_text())["seconds_taken"]
                 for e in flags]
        s = summarise(flags, one)
        out["checkpoints"][name] = dict(key=CHECKPOINTS[name][0], sha256=CHECKPOINTS[name][1], views=VIEWS[name],
                                        entries=len(flags), copy_share=s["all"], multi_clip=s["multi_clip_entries"],
                                        one_clip=s["one_clip_entries"], seconds_per_entry=float(np.mean(times)),
                                        per_entry=s["per_entry"])
        shares_by_views[VIEWS[name]] = s["per_entry"]
        # report-only validity control: the same samples against the train clips of another chosen entry (the next one
        # in the salted order); a measure that flags copies of the entry itself must read far lower here
        deranged = {e: entries[(k + 1) % len(entries)] for k, e in enumerate(entries)}
        cflags, cone = score(folder, entries, by_entry, thr, SAMPLES, refs_of=deranged)
        out["checkpoints"][name]["control_other_entry_clips"] = summarise(cflags, cone)["all"]
    if len(shares_by_views) == 3:
        read = CS.slope_read(shares_by_views)
        out["slope"] = read
        out["schedule"] = CS.schedule(read)
    cache_rows = work / "cache-w14b-nogains" / "rows.json"
    if cache_rows.exists():
        rows = json.loads(cache_rows.read_text())
        flags, one = score(work / "cache-w14b-nogains", sorted(rows["entries"]), by_entry, thr, 1)
        s = summarise(flags, one)
        out["stored_cache_report_only"] = dict(index_key=rows["index_key"], index_sha256=rows["index_sha256"],
                                               choice="best of 16 by v3d (selection-biased; r10 seconds)",
                                               entries=len(flags), copy_share=s["all"], one_clip=s["one_clip_entries"])
    Path(args.output).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: out.get(k) for k in ("thresholds_d2", "slope", "schedule")}, indent=1))
    for n, c in out["checkpoints"].items():
        print(n, json.dumps(c["copy_share"]))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "references", "cache", "measure"):
        p = sub.add_parser(name)
        p.add_argument("--manifest", help="local copy of round10's manifest (SHA-checked)")
        p.add_argument("--work", required=True)
        if name == "generate":
            p.add_argument("--checkpoint", choices=sorted(CHECKPOINTS), required=True)
            p.add_argument("--nonmanual-file")
        if name == "references":
            p.add_argument("--cache-bytes", default=str(800 * 2 ** 20))
        if name == "measure":
            p.add_argument("--output", default="reports/clean_retrain_s2_pt2.json")
    args = ap.parse_args(argv)
    return dict(generate=cmd_generate, references=cmd_references, cache=cmd_cache, measure=cmd_measure)[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
