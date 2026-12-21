"""Round 20 A4/A5: a best-of-N cache of generated word signs, and word-level recogniser reads of a prior
(docs/NEXT_PHASE_PLAN.md, "Round 20: composition v2", declared 2026-10-30 19:09 UTC). Generation and scoring only;
nothing trains.

**Entries:** every vocabulary entry that the stage-1 selection keeps for the sentences, selected exactly as
``round15_compose_eval.py`` selects them. The sentences are ``--sentences-key`` (D20 or C20; ``--clips N`` keeps its
first N, as the composition does) or else ``validation_sentences(mix, --clips)``. The vocabulary is that of
``--vocabulary-mix-key`` (default: the evaluation mix) and its corpora. A set's mismatched-words controls use the same
set's entries, so they are covered too. ``--limit`` keeps the first K entries (smoke runs).

**Samples:** entry e is generated ``--samples`` times exactly as the composition generates a word
(``compositional.generate_word``: ``generate_rvq_motion`` at the entry's typical isolated seconds, guidance and part
temperatures as the composition's, resampled to 24 fps, the generator's post-processing), sample k with seed
``rerank.rerank_seeds(round20_lib.entry_seed(e), N)[k]`` (fixed per entry, independent of any sentence; sample 0's seed
is the entry's own).

``--vocabulary-extra-file/-sha256/-top`` (post-S2 A3; D20 only): only the list's new entries the sentences select are generated,
each at its listed typical seconds, under this prefix; the composition takes them with ``--word-cache-extra-key``.

``--draw K`` (post-S2 A5; D20, or the release audit's pinned D20-free set, ``release_selector.FREE_SET_KEY``; K >= 1): a fresh word draw of the same recipe. Sample k's seed is ``rerank.rerank_seeds(round20_lib.draw_seed(e, K), N)[k]``, so no
sample repeats the stored cache's or another draw's; the settings say which draw.

``--entries-file F --entries-sha256 S`` (the stacked read, scripts/stacked_read.py ``entries``; off by default, and then nothing
changes): the entries are the file's, each at its listed typical seconds (r10's, or an admitted entry's r14b seconds), instead of a sentence
set's selection; with ``--draw K`` (199, its smoke, or 201-232) it is the stacked read's fresh draw. A single-letter entry has no label (the label
"I" is the pronoun's): its choice is the prior's PMI.

``--no-decoder-gains`` (A7): the samples decode without the tokenizer's accepted gains (same seeds and codes; head
smoothing stays), recorded in the settings and the index. Give it its own ``--prefix``.

**Scores:** recogniser ``--recognizer-run`` (v3d, the instrument) reads each whole sample; the score is the softmax
probability of the entry's label (``round20_lib.entry_label``: the entry upper-cased, multi-word entries joined); each
sample's rank of the label is kept for top-1 / top-5 reads. The choice compares the *unrounded* log-probability of the
label (``log_probabilities``; ``probabilities`` are rounded for display only), so samples whose probabilities are all
tiny are still ordered. An entry without a label falls back to the prior's own teacher-forced PMI (``rerank.word_pmi``
on the sampled codes). **Choice** for each N of ``--choose`` (each <= ``--samples``): the best of samples 0..N-1
(``rerank.choose``: on a tie, the lower sample index), so N = 4, 8, 16 come from one run.
The chosen samples are stored (``<prefix>/states/<entry hash>-s<k>.npz``) with every score.

``--alt-recognizer-run R --alt-prefix P`` (the release-clean selector's comparison, reports/release_licence_audit.md;
off by default, and then nothing changes): every sample is generated once and read by both recognisers, and a second,
complete cache is written under ``P``: the same entries, seeds and samples, each entry's choice made by ``R`` (an
entry ``R`` cannot label falls back to the prior's PMI, as always). Both shards' settings name the other cache
(``paired_cache``), so two compositions built from them differ only where the selectors chose differently.

**Circularity:** a composition built from this cache is chosen by the cache's recogniser, so its word spotting by that
recogniser is circular; ``round15_compose_eval.py`` marks it, and recogniser v2 spotting is the independent guard.

**A5 (word-level reads):** the merged index summarises, over labelled entries, the probability of the label, top-1 and
top-5 on sample 0 (one plain sample per entry), on all samples, and on each choice; ``scripts/round20_compare.py words``
pairs two priors' indexes entry by entry.

Subcommands: ``run`` (one shard of the entries: entry k belongs to shard k mod ``--shards``; writes
``<prefix>/shard-<s>-of-<S>.json``) and ``merge`` (all shards, complete and disjoint, into ``<prefix>/index.json``).
Every key is written once.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

FPS = 24.
EVAL_MIX = "acquisition/2026-10-17-v1/youtube-asl-v1/round10-mixed-v1/manifest.json"
EVAL_MIX_SHA = "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"


def entry_hash(entry: str) -> str:
    return hashlib.sha256(entry.encode()).hexdigest()[:20]


def choices(scores, ns) -> dict:
    """{N: the index of the best of the first N scores}."""
    from signtranslator.generation.rerank import choose
    return {str(n): choose(list(scores[:n])) for n in ns}


def summarise(rows, ns) -> dict:
    """Word-level reads over labelled entries (module docstring) and the unlabelled count."""
    lab = [r for r in rows if r["label"]]
    out = dict(entries=len(rows), labelled=len(lab), unlabelled=len(rows) - len(lab))
    if not lab:
        return out

    def read(pick):
        p = [pick(r)[0] for r in lab]
        rank = [pick(r)[1] for r in lab]
        return dict(p_label=round(float(np.mean(p)), 4), top1=round(float(np.mean([k == 1 for k in rank])), 4),
                    top5=round(float(np.mean([k <= 5 for k in rank])), 4))
    out["sample0"] = read(lambda r: (r["probabilities"][0], r["ranks"][0]))
    out["all_samples"] = dict(
        p_label=round(float(np.mean([p for r in lab for p in r["probabilities"]])), 4),
        top1=round(float(np.mean([k == 1 for r in lab for k in r["ranks"]])), 4),
        top5=round(float(np.mean([k <= 5 for r in lab for k in r["ranks"]])), 4))
    for n in ns:
        out[f"best_of_{n}"] = read(lambda r, n=n: (r["probabilities"][r["chosen"][str(n)]["index"]],
                                                   r["ranks"][r["chosen"][str(n)]["index"]]))
    return out

SMOKE_COVER_CLIPS = 5


def select_entries(args, store):
    """(entries in order, vocabulary, vocabulary mix, corpora, sentence info) as the composition selects them."""
    from signtranslator.data_engineering.corpus_manifest import load_manifest
    from signtranslator.generation.compositional import isolated_corpora, training_vocabulary
    from pilot_content_check import validation_sentences
    from round15_compose_eval import stage1_selection
    from round20_lib import load_sentence_set
    if getattr(args, "entries_file", None):          # the stacked read: the listed entries at their listed seconds, nothing selected
        raw = Path(args.entries_file).read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.entries_sha256:
            raise SystemExit(f"{args.entries_file} does not match --entries-sha256")
        listed = {e: float(s) for e, s in json.loads(raw)["entries"].items()}
        vmix = dict(key=args.mix_key, sha256=args.mix_sha256)
        return sorted(listed), listed, vmix, (), dict(entries_file=args.entries_sha256, count=len(listed))
    with tempfile.TemporaryDirectory() as t:
        path = Path(t) / "m.json"; path.write_bytes(store.get(args.mix_key) + b"\n")
        manifest = load_manifest(path, expected_sha256=args.mix_sha256)
    vmanifest, vmix = manifest, dict(key=args.mix_key, sha256=args.mix_sha256)
    if args.vocabulary_mix_key:
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "v.json"; path.write_bytes(store.get(args.vocabulary_mix_key) + b"\n")
            vmanifest = load_manifest(path, expected_sha256=args.vocabulary_mix_sha256)
        vmix = dict(key=args.vocabulary_mix_key, sha256=args.vocabulary_mix_sha256)
    corpora = tuple(c for c in args.corpora.split(",") if c) if args.corpora else isolated_corpora(vmanifest)
    vocab = training_vocabulary(vmanifest, corpora)
    if args.sentences_key:
        payload = store.get(args.sentences_key)
        if hashlib.sha256(payload).hexdigest() != args.sentences_sha256:
            raise SystemExit(f"{args.sentences_key} does not match --sentences-sha256")
        val = load_sentence_set(json.loads(payload), manifest, args.mix_key, args.mix_sha256)[:args.clips]
        sentences = dict(key=args.sentences_key, sha256=args.sentences_sha256, count=len(val))
    else:
        val = validation_sentences(manifest, args.clips)
        sentences = dict(validation_sentences=args.clips, count=len(val))
    details, words = stage1_selection([r["text"] for r in val], vocab)
    if getattr(args, "vocabulary_extra_file", None):      # post-S2 A3: the list's new entries, and nothing else
        from comp_a_lib import apply_token_map, arm_of, check_d20_payload, extra_vocabulary, load_token_list
        check_d20_payload(json.loads(payload))
        arm = arm_of(load_token_list(args.vocabulary_extra_file, args.vocabulary_extra_sha256), args.vocabulary_extra_top)
        _, words = apply_token_map(details, arm["token_map"])
        vocab = dict(vocab, **extra_vocabulary(arm))
        return sorted({w for ws in words for w in ws} & set(arm["entries"])), vocab, vmix, corpora, sentences
    entries = sorted({w for ws in words for w in ws})
    if getattr(args, "smoke_cover_file", None):           # post-S2 A5's smoke: on few sentences, r10 entries reached only through the arm's map (n't to not)
        from comp_a_lib import apply_token_map, arm_of, check_d20_payload, load_token_list
        check_d20_payload(json.loads(payload))
        arm = arm_of(load_token_list(args.smoke_cover_file, args.smoke_cover_sha256), args.smoke_cover_top)
        _, mapped = apply_token_map(details, arm["token_map"])
        covered = {w for ws in mapped for w in ws} - set(arm["entries"])
        if covered - set(vocab):
            raise SystemExit(f"--smoke-cover-file maps to entries outside r10's vocabulary: {sorted(covered - set(vocab))}")
        entries = sorted(set(entries) | covered)
    return entries, vocab, vmix, corpora, sentences


def sample_entry(sample, post, recogniser, index, entry, label, seconds, seeds, *, guidance, temperature, device):
    """(states, probabilities, log-probabilities, ranks, PMIs) of one entry's samples, one per seed: each generated as the
    composition generates a word, then scored by the recogniser (``label`` given: its log-probability of the label, unrounded,
    the choice's score) or by the prior's own teacher-forced PMI (no label). The one-recogniser case of
    ``sample_entry_readers``; the release candidate entry point (scripts/rc_*.py) calls it for an entry no stored cache
    holds."""
    states, (read,), pmis = sample_entry_readers(sample, post, [(recogniser, index, label)], entry, seconds, seeds,
                                                 guidance=guidance, temperature=temperature, device=device)
    return states, read["probs"], read["logps"], read["ranks"], pmis


def sample_entry_readers(sample, post, readers, entry, seconds, seeds, *, guidance, temperature, device):
    """(states, reads, PMIs) of one entry's samples, one per seed, each generated once as the composition generates a word
    and then read by every reader ``(recogniser, index, label)`` in order: ``reads[r]`` holds reader r's log-probabilities
    of its label (unrounded: the choice's score), probabilities (display only) and ranks, empty when r has no label. The
    prior's own teacher-forced PMI is computed once per sample, after the reads, only when some reader has no label.
    ``run`` calls this with one reader, or two with ``--alt-recognizer-run``."""
    import torch
    from signtranslator.generation.motion_rvq import generate_rvq_motion
    from signtranslator.generation.rerank import word_pmi
    from signtranslator.pose.resample import resample_motion
    from evaluate_text_to_motion import at_rate
    import validate_sign_recognizer as vsr
    states, pmis = [], []
    reads = [dict(probs=[], logps=[], ranks=[]) for _ in readers]
    need_pmi = not all(label for _, _, label in readers)
    for s in seeds:
        raw, codes = generate_rvq_motion(sample.prior, sample.tokenizer, [entry], fps=FPS, durations=[seconds],
                                         guidance=guidance, temperature=temperature, seed=s, return_codes=True)
        state = post(resample_motion(raw[0], FPS))
        states.append(state)
        for (recogniser, index, label), read in zip(readers, reads):
            if label:
                logits = vsr.logits_of(recogniser, [at_rate(state, FPS)], device)[0].double()
                lp = torch.log_softmax(logits, 0)
                at = lp[index[label]]
                read["logps"].append(float(at))                       # unrounded: the choice's score
                read["probs"].append(round(float(at.exp()), 6))       # display only
                read["ranks"].append(int((lp > at).sum()) + 1)
        if need_pmi:                                                  # the prior's PMI: once per sample, if needed
            pmis.append(word_pmi(sample.prior, entry, codes[0], seconds)["pmi_per_code"])
    return states, reads, pmis


def run(args) -> dict:
    from signtranslator.generation.rerank import rerank_seeds
    from evaluate_text_to_motion import load_generator
    from exposure_diagnostic import make_post
    from round20_lib import draw_seed, entry_label, entry_seed
    from train_text_to_motion import make_store
    import validate_sign_recognizer as vsr
    store = make_store(args.store)
    entries, vocab, vmix, corpora, sentences = select_entries(args, store)
    total = len(entries)
    if args.limit:
        entries = entries[:args.limit]
    mine = [e for k, e in enumerate(entries) if k % args.shards == args.shard]
    temperature = {k: float(v) for k, v in (x.split("=") for x in args.part_temperature.split(","))}
    gen_sha = args.generator_mix_sha256 or args.mix_sha256
    _, _, sample = load_generator(store, args.checkpoint_key, gen_sha, args.device, temperature=temperature,
                                  decoder_gains=not args.no_decoder_gains)
    post = make_post(sample.decoder_gains)
    alt = getattr(args, "alt_recognizer_run", None)
    readers = [(args.prefix, args.recognizer_run)] + ([(args.alt_prefix, alt)] if alt else [])
    loaded = {}
    for prefix, run_name in readers:
        recogniser, labels, best = vsr.load_model(store, run_name, args.device)
        loaded[prefix] = dict(model=recogniser, labels=labels, best=best, index={g: k for k, g in enumerate(labels)},
                              rows=[])
    ns = sorted({int(x) for x in args.choose.split(",") if x})
    start = time.time()
    for j, e in enumerate(mine):
        seconds = float(vocab[e])
        seeds = rerank_seeds(draw_seed(e, args.draw) if args.draw else entry_seed(e), args.samples)
        for r in loaded.values():
            label = entry_label(e, r["labels"])
            if (getattr(args, "vocabulary_extra_file", None) or getattr(args, "entries_file", None)) and len(e) == 1:
                label = None                                                   # the label "I" is the pronoun's, not the letter's
            r["label"] = label
        states, reads, pmis = sample_entry_readers(sample, post, [(r["model"], r["index"], r["label"])
                                                                  for r in loaded.values()], e, seconds, seeds,
                                                   guidance=args.guidance, temperature=temperature, device=args.device)
        for (prefix, r), read in zip(loaded.items(), reads):
            label = r["label"]
            scores = read["logps"] if label else pmis
            chosen = {}
            for n, k in choices(scores, ns).items():
                key = f"{prefix}/states/{entry_hash(e)}-s{k}.npz"
                with tempfile.TemporaryDirectory() as t:
                    path = Path(t) / "s.npz"
                    sha = states[k].save(path)
                    payload = path.read_bytes()
                if store.exists(key):
                    if hashlib.sha256(store.get(key)).hexdigest() != sha:
                        raise SystemExit(
                            f"{key} exists with other content: written once. A shard saves only at its end, so this is a "
                            "shard repeated after a lost pod, on a device that samples other bits. Nothing is deleted: "
                            "finish this prefix on the GPU type its stored states came from (the shard logs name it), or "
                            "build the whole cache again under a new --prefix")
                else:
                    store.put(key, payload)
                chosen[n] = dict(index=k, seed=seeds[k], score=scores[k], state_key=key, state_sha256=sha)
            r["rows"].append(dict(entry=e, label=label, scorer="recogniser" if label else "prior_pmi", seconds=seconds,
                                  seeds=seeds, scores=scores, log_probabilities=read["logps"],
                                  probabilities=read["probs"], ranks=read["ranks"], chosen=chosen))
        if (j + 1) % 25 == 0 or j + 1 == len(mine):
            print(f"{j + 1}/{len(mine)} entries ({time.time() - start:.0f} s)", flush=True)
    seconds = round(time.time() - start, 1)
    payloads = {}
    for prefix, run_name in readers:
        r = loaded[prefix]
        other = [(p, n) for p, n in readers if p != prefix]
        settings = cache_settings(args, run_name, r["best"], r["labels"], ns, vmix, corpora, sentences, total, gen_sha,
                                  temperature)
        if other:                                    # present only with --alt-recognizer-run
            settings["paired_cache"] = dict(prefix=other[0][0], recognizer_run=other[0][1],
                                            note="the same entries, seeds and samples; only the choice differs")
        payloads[prefix] = dict(kind="round20-word-cache-shard", shard=args.shard, settings=settings,
                                entries=r["rows"], seconds=seconds)
    return payloads if alt else payloads[args.prefix]


def cache_settings(args, run_name, best, labels, ns, vmix, corpora, sentences, total, gen_sha, temperature) -> dict:
    """One cache's settings (``run``): those of a single-recogniser run, with ``run_name`` as its recogniser."""
    return dict(mix_key=args.mix_key, mix_sha256=args.mix_sha256, vocabulary_mix=vmix, corpora=list(corpora),
                    sentences=sentences, entries_total=total, limit=args.limit, checkpoint_key=args.checkpoint_key,
                    generator_mix_sha256=gen_sha, samples=args.samples, choose=ns, guidance=args.guidance,
                    part_temperature=temperature, recognizer_run=run_name,
                    recognizer_checkpoint=best.get("checkpoint_key") if isinstance(best, dict) else None,
                    shards=args.shards, labels=len(labels),
                    **({"no_decoder_gains": True} if args.no_decoder_gains else {}),  # absent: the gains are on
                    **({"vocabulary_extra": dict(sha256=args.vocabulary_extra_sha256, top=args.vocabulary_extra_top)}
                       if getattr(args, "vocabulary_extra_file", None) else {}),
                    **({"draw": args.draw} if args.draw else {}),
                    **({"entries_file": args.entries_sha256} if getattr(args, "entries_file", None) else {}),
                    **({"smoke_cover": dict(sha256=args.smoke_cover_sha256, top=args.smoke_cover_top)} if getattr(args, "smoke_cover_file", None) else {}),
                    **({"provenance": __import__("comp_a_lib").provenance_row(args.comp_a_job_file)}
                       if args.draw or getattr(args, "vocabulary_extra_file", None) else {}))


def merge(args, store) -> dict:
    parts = [json.loads(store.get(f"{args.prefix}/shard-{s}-of-{args.shards}.json")) for s in range(args.shards)]
    first = parts[0]["settings"]
    for p in parts[1:]:
        if p["settings"] != first:
            raise SystemExit(f"shard {p['shard']} differs in its settings")
    rows = [r for p in parts for r in p["entries"]]
    names = [r["entry"] for r in rows]
    if len(set(names)) != len(names):
        raise SystemExit("an entry is in two shards")
    expected = first["entries_total"] if not first.get("limit") else min(first["limit"], first["entries_total"])
    if len(rows) != expected:
        raise SystemExit(f"the shards hold {len(rows)} of {expected} entries")
    rows.sort(key=lambda r: r["entry"])
    return dict(kind="round20-word-cache", settings=first, entries=rows, summary=summarise(rows, first["choose"]),
                circularity=f"compositions from this cache are chosen by {first['recognizer_run']}: its spotting of "
                            "them is circular (use sign-recognizer-v2 as the guard)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run")
    r.add_argument("--mix-key", default=EVAL_MIX)
    r.add_argument("--mix-sha256", default=EVAL_MIX_SHA)
    r.add_argument("--vocabulary-mix-key")
    r.add_argument("--vocabulary-mix-sha256")
    r.add_argument("--corpora")
    r.add_argument("--sentences-key")
    r.add_argument("--sentences-sha256")
    r.add_argument("--clips", type=int, default=1000)
    r.add_argument("--checkpoint-key", required=True)
    r.add_argument("--generator-mix-sha256", help="the manifest the prior was trained on (default: the eval mix)")
    r.add_argument("--samples", type=int, default=16)
    r.add_argument("--choose", default="4,8,16")
    r.add_argument("--recognizer-run", default="sign-recognizer-v3d")
    r.add_argument("--guidance", type=float, default=1.5)
    r.add_argument("--part-temperature", default="body=1.1,left_hand=1.1,right_hand=1.1,face=1.0")
    r.add_argument("--device", default="cuda")
    r.add_argument("--shard", type=int, default=0)
    r.add_argument("--shards", type=int, default=1)
    r.add_argument("--limit", type=int, help="the first K entries only (smoke)")
    r.add_argument("--no-decoder-gains", action="store_true", help="A7: decode without the tokenizer's accepted gains; "
                   "refused when it has none")
    r.add_argument("--vocabulary-extra-file", help="post-S2 A3: the committed token list; only its new entries are generated")
    r.add_argument("--vocabulary-extra-sha256")
    r.add_argument("--vocabulary-extra-top", type=int)
    r.add_argument("--smoke-cover-file", help=f"post-S2 A5's smoke, at most {SMOKE_COVER_CLIPS} clips: also the r10 entries this token list's map reaches on them")
    r.add_argument("--smoke-cover-sha256")
    r.add_argument("--smoke-cover-top", type=int)
    r.add_argument("--draw", type=int, help="post-S2 A5: a fresh word draw, numbered from 1; its seeds are no other run's")
    r.add_argument("--comp-a-job-file", default="runpod/fleet/comp_a.sh", help="the job's shell file, part of the code digest in the settings")
    r.add_argument("--entries-file", help="the stacked read: generate exactly these entries at their listed seconds")
    r.add_argument("--entries-sha256")
    r.add_argument("--alt-recognizer-run", help="release audit: a second recogniser reads the same samples and chooses "
                   "for a second cache under --alt-prefix")
    r.add_argument("--alt-prefix", help="the second cache's write-once prefix (with --alt-recognizer-run)")
    m = sub.add_parser("merge")
    m.add_argument("--shards", type=int, default=1)
    for q in (r, m):
        q.add_argument("--store", default="r2", help="r2, or dir:/path (tests)")
        q.add_argument("--prefix", required=True, help="the cache's write-once prefix")
    args = p.parse_args(argv)
    import warnings
    warnings.simplefilter("ignore")
    from train_text_to_motion import make_store
    store = make_store(args.store)
    if args.command == "run":
        ns = [int(x) for x in args.choose.split(",") if x]
        if not ns or min(ns) < 1 or max(ns) > args.samples:
            p.error("--choose: sample counts in 1..--samples")
        if bool(args.sentences_key) != bool(args.sentences_sha256):
            p.error("--sentences-key and --sentences-sha256 go together")
        if bool(args.vocabulary_mix_key) != bool(args.vocabulary_mix_sha256):
            p.error("--vocabulary-mix-key and --vocabulary-mix-sha256 go together")
        if not 0 <= args.shard < args.shards:
            p.error("--shard must be in 0..--shards-1")
        if bool(args.entries_file) != bool(args.entries_sha256):
            p.error("--entries-file and --entries-sha256 go together")
        if args.entries_file and (args.sentences_key or args.vocabulary_extra_file or args.smoke_cover_file or args.vocabulary_mix_key):
            p.error("--entries-file lists the entries itself: no sentence set, extra list, smoke cover or vocabulary mix")
        if args.entries_file and args.draw is not None and not (args.draw == 199 or 201 <= args.draw <= 232):
            p.error("--entries-file with --draw: the stacked read's draws are 199 (its smoke) and 201-232")
        if args.draw is not None and not args.entries_file:
            from comp_a_lib import require_d20
            from release_selector import FREE_SET_KEY, FREE_SET_SHA
            if args.draw < 1:
                p.error("--draw: numbered from 1")
            try:
                require_d20(args.sentences_key, args.sentences_sha256)
            except SystemExit as stop:          # the release audit's D20 without the rater draw is D20's subset
                if (args.sentences_key, args.sentences_sha256) != (FREE_SET_KEY, FREE_SET_SHA):
                    p.error(str(stop))
        if args.vocabulary_extra_file or args.vocabulary_extra_sha256 or args.vocabulary_extra_top:
            from comp_a_lib import TOPS, require_d20
            if not (args.vocabulary_extra_file and args.vocabulary_extra_sha256) or args.vocabulary_extra_top not in TOPS:
                p.error(f"--vocabulary-extra-file, --vocabulary-extra-sha256 and --vocabulary-extra-top in {TOPS} go together")
            if args.vocabulary_mix_key:
                p.error("--vocabulary-extra-file adds to r10's vocabulary")
            try:
                require_d20(args.sentences_key, args.sentences_sha256)
            except SystemExit as stop:
                p.error(str(stop))
        if args.smoke_cover_file or args.smoke_cover_sha256 or args.smoke_cover_top:
            from comp_a_lib import TOPS, require_d20
            if not (args.smoke_cover_file and args.smoke_cover_sha256) or args.smoke_cover_top not in TOPS:
                p.error(f"--smoke-cover-file, --smoke-cover-sha256 and --smoke-cover-top in {TOPS} go together")
            if args.clips > SMOKE_COVER_CLIPS:
                p.error(f"--smoke-cover-file is a smoke's: at most {SMOKE_COVER_CLIPS} clips; a full cache holds every entry on its own")
            if args.vocabulary_extra_file or args.vocabulary_mix_key:
                p.error("--smoke-cover-file adds r10 entries to a main cache on r10's vocabulary")
            try:
                require_d20(args.sentences_key, args.sentences_sha256)
            except SystemExit as stop:
                p.error(str(stop))
        if bool(args.alt_recognizer_run) != bool(args.alt_prefix):
            p.error("--alt-recognizer-run and --alt-prefix go together")
        if args.alt_prefix and (args.alt_prefix.rstrip("/") == args.prefix.rstrip("/")
                                or args.alt_recognizer_run == args.recognizer_run):
            p.error("--alt-prefix and --alt-recognizer-run must differ from --prefix and --recognizer-run")
        prefixes = [args.prefix] + ([args.alt_prefix] if args.alt_prefix else [])
        for prefix in prefixes:
            key = f"{prefix}/shard-{args.shard}-of-{args.shards}.json"
            if store.exists(key) or store.exists(f"{prefix}/index.json"):
                raise SystemExit(f"{key} (or the merged index) exists: refusing to overwrite")
        if args.alt_prefix:
            payloads = run(args)
            for prefix in prefixes:                  # both shards are checked before either is written
                if store.exists(f"{prefix}/shard-{args.shard}-of-{args.shards}.json"):
                    raise SystemExit(f"{prefix}: a shard appeared during the run: refusing to overwrite")
            for prefix in prefixes:
                key = f"{prefix}/shard-{args.shard}-of-{args.shards}.json"
                data = json.dumps(payloads[prefix], indent=1).encode()
                store.put(key, data)
                print(f"{key} {hashlib.sha256(data).hexdigest()}", flush=True)
            return 0
        key = f"{args.prefix}/shard-{args.shard}-of-{args.shards}.json"
        payload = run(args)
    else:
        key = f"{args.prefix}/index.json"
        if store.exists(key):
            raise SystemExit(f"{key} exists: refusing to overwrite")
        payload = merge(args, store)
        print(json.dumps(payload["summary"]), flush=True)
    data = json.dumps(payload, indent=1).encode()
    if store.exists(key):
        raise SystemExit(f"{key} appeared during the run: refusing to overwrite")
    store.put(key, data)
    print(f"{key} {hashlib.sha256(data).hexdigest()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
