"""Fingerspelling letter audit (analysis only; no GPU, no generation, nothing trains): why the declared letter check
(``vocabulary_expansion.letter_check``, R2 ``round20/vocab-gate/gate.json``) passes 6 of 26 letters, and how much letter
data each held source has. Plan: ``docs/research/fingerspelling_plan.md``.

Inputs are local copies of private R2 objects, read from ``--dir`` (a private scratch folder, never inside the repository;
the objects carry research-only terms). Fetch them once with the AWS CLI and the R2 credentials (never printed):

    set -a; source ./.env.r2.local; set +a
    E=https://<account>.r2.cloudflarestorage.com; B=s3://signingdatatranslator/acquisition
    G=$B/2026-10-17-v1/youtube-asl-v1/round20/vocab-gate
    aws s3 cp $G/gate.json                                   D/gate.json         --endpoint-url $E
    aws s3 cp $G/runs/20261221T152825Z/inputs/letters-real.json D/letters-real.json --endpoint-url $E
    aws s3 cp $G/runs/20261221T152825Z/shards/run-shard-K.json  D/shard-K.json      --endpoint-url $E   (K = 0..3)
    aws s3 cp $B/2026-10-17-v1/derived/asllrp-dai2-v1/asllvd-sign-manifest-v1/manifest.json D/asllvd.json ...
    aws s3 cp $B/2026-10-17-v1/derived/asllrp-dai2-v1/gloss-manifest-v1/manifest.json       D/asllrp-gloss.json ...
    aws s3 cp $B/2026-10-17-v1/derived/wlasl-v0.3/manifest-v1/manifest.json                 D/wlasl.json ...
    aws s3 cp $B/2026-10-17-v1/derived/asl-citizen-v1/manifest-v1/manifest.json            D/aslc.json ...
    aws s3 cp $B/2026-10-17-v1/youtube-asl-v1/round14b-mixed-v1/manifest.json              D/r14b.json ...
    aws s3 cp $B/2026-10-30-v1/2m-flores-asl/2m-flores-asl-v1/manifest.json                D/flores.json ...

    python scripts/fingerspelling_letter_audit.py --dir D --output-file reports/fingerspelling_letter_audit.json

The report holds counts, shares and distances only: no clip, no state, no gloss text and no fingerspelled word from any
source (ASLLRP, ASL Citizen and WLASL terms forbid redistribution), only per-letter tallies.

What it measures:
1. **Per-letter data** in every held source: ASLLVD citation letters (train/val/test, signers), WLASL letter glosses,
   ASL Citizen and PopSign letter glosses, the generator's training manifest (r14b) letter records per corpus, and letter
   tokens inside fingerspelled words of ASLLRP continuous signing (``fs-`` glosses, train only) and 2M-Flores-ASL
   (hyphenated glosses ``V-A-L-V-E``).
2. **The gate, decomposed**: per letter, the handshape-classifier share and the copy share (as stored), which condition
   failed, the distance between the letter's real train clips, each sample's distance to its nearest train clip, how
   many distinct train clips the samples sit on, and the samples' own spread against the real spread.
3. **The real instrument**: held-out accuracy (as stored, 9 clips of 9 letters), leave-one-clip-out accuracy on the 50
   train clips, and the nearest other letter of each letter (handshape similarity), with the declared ambiguous pairs.
4. **Threshold sensitivity**: letters passing if the copy quantile were 0.05 / 0.10 (declared) / 0.25 / 0.50, to show
   whether the result hinges on the threshold or on the data (two clips per letter).
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

LETTERS = "abcdefghijklmnopqrstuvwxyz"
FS_ASLLRP = re.compile(r"^(?:ns-)?fs-([A-Za-z\-\.']+)")
FS_HYPHEN = re.compile(r"(?<![A-Za-z\-])((?:[A-Za-z]-)+[A-Za-z])(?![A-Za-z\-])")


def one_letter(text) -> str | None:
    words = re.findall(r"[a-z]+", str(text or "").lower())
    return words[0] if len(words) == 1 and len(words[0]) == 1 else None


def load(d: Path, name: str):
    p = d / name
    return json.loads(p.read_bytes()) if p.exists() else None


# ---- 1. data per letter -------------------------------------------------------------------------------------------------------

def asllvd_counts(m) -> dict:
    out = {k: collections.Counter() for k in ("train", "val", "test")}
    signers = collections.defaultdict(set)
    fs_words = collections.Counter()
    for r in m["records"]:
        lab = str(r["gloss"].get("label") or "")
        if re.fullmatch(r"[A-Z]", lab):
            out[r["partition"]][lab.lower()] += 1
            signers[lab.lower()].add(r.get("performer_sha256"))
        if r["gloss"].get("sign_type") == "Fingerspelled Signs":
            fs_words[r["partition"]] += 1
    return dict(letters={p: {c: out[p][c] for c in LETTERS} for p in out},
                signers_per_letter={c: len(signers[c]) for c in LETTERS},
                signers_all_letters=len(set().union(*signers.values())),
                fingerspelled_word_clips=dict(fs_words))


def gloss_letter_counts(m) -> dict:
    out = collections.defaultdict(collections.Counter)
    for r in m["records"]:
        c = one_letter((r.get("gloss") or {}).get("label"))
        if c:
            out[r["partition"]][c] += 1
    return {p: dict(sorted(v.items())) for p, v in sorted(out.items())}


def r14b_counts(m) -> dict:
    out = collections.defaultdict(collections.Counter)
    for r in m["records"]:
        c = one_letter(r.get("text"))
        if c and r["partition"] == "train":
            out[r["corpus"]][c] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}


def asllrp_fs(m) -> dict:
    letters, words, spans, signers = collections.Counter(), collections.Counter(), [], set()
    for r in m["records"]:
        for g in r.get("gloss_sequence") or []:
            mm = FS_ASLLRP.match(str(g.get("gloss") or g.get("label") or ""))
            if not mm:
                continue
            w = re.sub(r"[^A-Za-z]", "", mm.group(1)).lower()
            words[(r["partition"], "multi" if len(w) > 1 else "single")] += 1
            if r["partition"] != "train":
                continue
            signers.add(r.get("performer_sha256"))
            letters.update(w)
            f = g.get("frames")
            if f and len(w) > 1:
                spans.append(len(w))
    return dict(fs_words={f"{p}/{k}": n for (p, k), n in sorted(words.items())}, train_letters={c: letters[c] for c in LETTERS},
                train_letter_tokens=sum(letters.values()), train_signers=len(signers - {None}),
                note="word-level spans only (frames of the whole fs- gloss); no per-letter boundaries")


def flores_fs(m) -> dict:
    letters, words, recs = collections.Counter(), 0, 0
    for r in m["records"]:
        ws = FS_HYPHEN.findall((r.get("source") or {}).get("gloss") or "")
        recs += bool(ws)
        for w in ws:
            words += 1
            letters.update(w.replace("-", "").lower())
    return dict(records=len(m["records"]), records_with_fs=recs, fs_words=words, letters={c: letters[c] for c in LETTERS},
                letter_tokens=sum(letters.values()), hours=round(sum((r.get("continuous") or {}).get("seconds", 0) for r in m["records"]) / 3600, 2),
                note="sentence-level gloss; fingerspelled words marked by hyphenated letters; no timing")


# ---- 2-4. the gate, decomposed -------------------------------------------------------------------------------------------------

def nearest(vs: np.ndarray, clips: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d = np.sqrt(((vs[:, None, :] - clips[None, :, :]) ** 2).sum(-1))
    return d.min(1), d.argmin(1)


def gate_decomposition(gate: dict, real: dict, shards: list) -> dict:
    from signtranslator.generation.vocabulary_expansion import (HANDSHAPE_AMBIGUOUS, LETTER_CHECK, classify_handshapes,
                                                                copy_threshold, letter_centroids, letter_check)
    train = real["features"]["train"]
    held = real["features"]["heldout"]
    samples, totals = {}, {}
    for s in shards:
        for r in s["rows"]:
            if r["part"] == "letters":
                samples[r["entry"]] = [h for h in r["handshapes"] if h is not None]
                totals[r["entry"]] = r["samples"]
    # reproduce the stored verdict first: the audit reads the same numbers the gate read
    redo = letter_check(train, held, samples, totals=totals)
    stored = gate["letters"]
    reproduced = redo["passing"] == stored["passing"] and redo["per_letter"] == stored["per_letter"] \
        and redo["copy_share"] == stored["copy_share"]
    thr = copy_threshold(train)
    clip_keys = [(k, i) for k in sorted(train) for i in range(len(train[k]))]
    clips = np.stack([np.asarray(train[k][i], float) for k, i in clip_keys])
    cents = letter_centroids(train)
    keys = sorted(cents)
    C = np.stack([cents[k] for k in keys])
    within = {k: float(np.linalg.norm(np.asarray(v[0]) - np.asarray(v[1]))) for k, v in train.items() if len(v) == 2}
    pairs = sorted(within.values())
    per = {}
    for k in LETTERS:
        vs = np.asarray(samples.get(k) or [], float)
        cls, cp = stored["per_letter"].get(k), stored["copy_share"].get(k)
        fails = [n for n, bad in (("class", cls is None or cls < LETTER_CHECK["sample_share"]),
                                  ("copy", cp is None or cp >= LETTER_CHECK["copy_share"])) if bad]
        row = dict(train_clips=len(train.get(k, [])), heldout_clips=len(held.get(k, [])), class_share=cls, copy_share=cp,
                   passes=k in stored["passing"], fails=fails,
                   within_letter_train_distance=None if k not in within else round(within[k], 4))
        dc = np.sqrt(((C - cents[k]) ** 2).sum(1))
        order = [keys[j] for j in np.argsort(dc) if keys[j] != k]
        row["nearest_other_letter"] = order[0]
        row["nearest_other_letter_distance"] = round(float(np.sort(dc)[1]), 4)
        if len(vs):
            dmin, arg = nearest(vs, clips)
            own = [clip_keys[a] for a in arg]
            row["sample_to_nearest_clip_median"] = round(float(np.median(dmin)), 4)
            row["sample_to_nearest_clip_p10_p90"] = [round(float(x), 4) for x in np.quantile(dmin, [.1, .9])]
            row["samples_nearest_own_letter_clip"] = round(float(np.mean([o[0] == k for o in own])), 4)
            row["distinct_clips_copied"] = len({clip_keys[a] for a, dd in zip(arg, dmin) if dd < thr})
            spread = [float(np.linalg.norm(a - b)) for i, a in enumerate(vs) for b in vs[i + 1:]]
            row["sample_pair_distance_median"] = round(float(np.median(spread)), 4) if spread else None
        per[k] = row
    # leave-one-clip-out on real train clips (a letter's own centroid from its other clip; letters with one clip skipped)
    loo, n = 0, 0
    for k, vs in train.items():
        if len(vs) < 2:
            continue
        for i, v in enumerate(vs):
            t2 = {kk: (vv if kk != k else [x for j, x in enumerate(vv) if j != i]) for kk, vv in train.items()}
            loo += classify_handshapes([v], letter_centroids(t2))[0] == k
            n += 1
    held_pred = {k: classify_handshapes(vs, cents) for k, vs in held.items()}
    sens = {}
    for q in (.05, .10, .25, .50):
        sens[str(q)] = letter_check(train, held, samples, totals=totals, rule=dict(copy_quantile=q))["passing"]
    no_copy = letter_check(train, held, samples, totals=totals, rule=dict(copy_share=1.01))["passing"]
    fail_reasons = collections.Counter("+".join(r["fails"]) or "pass" for r in per.values())
    passing_within = [per[k]["within_letter_train_distance"] for k in stored["passing"] if per[k]["within_letter_train_distance"]]
    failing_within = [r["within_letter_train_distance"] for k, r in per.items() if not r["passes"] and r["within_letter_train_distance"]]
    return dict(
        reproduced_stored_verdict=reproduced, copy_threshold=round(thr, 6), declared=dict(LETTER_CHECK),
        within_letter_pairs=len(pairs), within_letter_distance_quantiles={str(q): round(float(np.quantile(pairs, q)), 4) for q in (0, .1, .25, .5, .75, 1)},
        centroid_distance_quantiles_between_letters={str(q): round(float(np.quantile(
            [float(np.linalg.norm(C[i] - C[j])) for i in range(len(C)) for j in range(i + 1, len(C))], q)), 4) for q in (0, .1, .5)},
        fail_reasons=dict(fail_reasons), passing=stored["passing"], passing_if_copy_test_removed=no_copy,
        passing_by_copy_quantile=sens,
        median_within_letter_distance_passing=round(float(np.median(passing_within)), 4) if passing_within else None,
        median_within_letter_distance_failing=round(float(np.median(failing_within)), 4) if failing_within else None,
        real_instrument=dict(heldout_accuracy=stored["real_accuracy"], heldout_clips=stored["heldout_clips"],
                             heldout_letters=stored["heldout_letters"],
                             heldout_predictions={k: v for k, v in sorted(held_pred.items())},
                             train_leave_one_clip_out_accuracy=round(loo / n, 4) if n else None, train_loo_clips=n,
                             feature="right hand, 15 finger-joint rotations (6-D), mean over the core: no wrist orientation, no movement",
                             declared_ambiguous_pairs=[list(p) for p in HANDSHAPE_AMBIGUOUS]),
        per_letter=per)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dir", required=True, type=Path)
    p.add_argument("--popsign-list", type=Path, default=ROOT / "data/popsign_v1_game_signs.txt")
    p.add_argument("--output-file", type=Path)
    a = p.parse_args(argv)
    d = a.dir
    out = {"kind": "fingerspelling-letter-audit-v1"}
    data = {}
    if (m := load(d, "asllvd.json")):
        data["asllvd"] = dict(licence=m.get("license") or m.get("licence"), **asllvd_counts(m))
    for name, f in (("wlasl", "wlasl.json"), ("asl_citizen", "aslc.json")):
        if (m := load(d, f)):
            data[name] = dict(licence=m.get("license") or m.get("licence"), letter_glosses=gloss_letter_counts(m))
    if a.popsign_list.exists():
        words = [w.strip().lower() for w in a.popsign_list.read_text().splitlines() if w.strip()]
        data["popsign_game_signs"] = dict(signs=len(words), single_letters=sorted(w for w in words if len(w) == 1 and w.isalpha()))
    if (m := load(d, "r14b.json")):
        data["generator_training_r14b_train"] = r14b_counts(m)
    if (m := load(d, "asllrp-gloss.json")):
        data["asllrp_continuous"] = dict(licence=m.get("license") or m.get("licence"), **asllrp_fs(m))
    if (m := load(d, "flores.json")):
        data["2m_flores_asl"] = dict(licence=m.get("license") or m.get("licence"), **flores_fs(m))
    out["data"] = data
    gate, real = load(d, "gate.json"), load(d, "letters-real.json")
    shards = [json.loads(p.read_bytes()) for p in sorted(d.glob("shard-*.json"))]
    if gate and real and shards:
        out["gate"] = gate_decomposition(gate, real, shards)
    text = json.dumps(out, indent=1, sort_keys=True)
    if a.output_file:
        a.output_file.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
