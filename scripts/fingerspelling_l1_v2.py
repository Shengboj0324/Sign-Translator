"""Instrument L1 v2 (DRAFT until ``reports/fingerspelling_instrument_rule_v2.md`` is declared): split files, smoke,
start, train, validate and gates. Model, features and corpus are shared with v1 (``fingerspelling_l1.py``), selected by
the v2 config's data keys.

    fingerspelling_l1_v2.py fetch-split --out-dir DIR                     split files from R2, SHA-256 checked
    fingerspelling_l1_v2.py code-digest                                   SHA-256 over the declared code path
    fingerspelling_l1_v2.py smoke    --config C --split-dir DIR [--device cpu]
    fingerspelling_l1_v2.py start    --config C --run RUN --declared-sha SHA
    fingerspelling_l1_v2.py train    --config C --run RUN --declared-sha SHA --split-dir DIR [--device cuda]
    fingerspelling_l1_v2.py validate --config C --run RUN --declared-sha SHA --split-dir DIR [--device cuda]

**Separate from v1.** v2's rule file (:data:`RULE_FILE`) and run prefix (:data:`RUN_PREFIX`) are its own: v1's declared
rule can never unlock a v2 command. Every command but ``fetch-split``/``code-digest``/``smoke`` refuses unless the v2
rule is declared, its SHA-256 equals ``--declared-sha``, and the rule's ``Code digest`` line equals
:func:`code_digest` of the files that run (the code is pinned by the declaration).

**Split files** (Route A) are fetched from :data:`SPLIT_PREFIX` and checked against :data:`SPLIT_SHA256` before
anything reads them; their SHAs go into the run's manifest.

**Validate** reads, once, under the declared rule:
- the in-domain test: Route A the hashed test persons inside the competition cache; Route B FSboard's validation split;
- the controls (v1's and v2's), the slow and fast rates, the word-cut report;
- FLEURS-ASL-FS (primary cross-domain gate): every sentence, windowed when longer than the model's frames;
- G5 (secondary, disclosed);
and applies :func:`gates_v2` mechanically. The 5(e) extractor check is a stored prerequisite read from R2.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fingerspelling_l1 as L1  # noqa: E402
from signtranslator.data_engineering import fingerspelling_features as FF  # noqa: E402
from signtranslator.data_engineering import fsboard as FSB  # noqa: E402

RUN_PREFIX = "training-runs/fingerspelling-l1-v2"
RULE_FILE = ROOT / "reports" / "fingerspelling_instrument_rule_v2.md"
SPLIT_PREFIX = "acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/v2-split-v2"
#: SHA-256 of the Route A split files as written once to R2 (v2-split-v2, 2026-12-27: exclude_signers adds the G0
#: signer fsboard:0bea and participant 112; the other files equal v2-split-v1). identity.json is the R2 copy.
SPLIT_SHA256 = {
    "signer_map.json": "c1d624b8d31ccced58c4bc948c3c9166ec893f6bd56bef9c4314922956bb4fb7",
    "exclude_signers.json": "7af939f683a063a73ff93ed52b6b7ad7d60ea7c60f11b968e89dd7bdcc6e312e",
    "exclude_prompt_hashes.json": "bbc87d8e28b468747ec638536b42d3afcee9460d719f23cef81730b06ef194d1",
    "heldout_persons.json": "2c2de3a0597e1642efcc004a6b56ed065dd0271ea96dc6ea606e83baa4fe9522",
    "identity.json": "cbf99016eddb182987d015d15fab66f2f0a4a761b1dec013096813f672e7c964",
}
FLEURS_KEY = "acquisition/2026-10-17-v1/fleurs-asl-v1/derived/fingerspelling-gate-v1/sentences.npz"
FLEURS_SHA256 = "614156047dea674391a3c58b72a94b93e3c82d8814bd2c0c8ea8e172e7cd0162"
#: Exact counts of the FLEURS gate set, from its summary (reports/fingerspelling_fleurs_gate_summary.json, SHA-256
#: 0128ebcdf3822ebb4dc21820aab035915a81dd31514e4dc0b599c4cb7fe4adb5): a read that does not reconcile to them gives no verdict (G5F fails).
FLEURS_SUMMARY_SHA256 = "0128ebcdf3822ebb4dc21820aab035915a81dd31514e4dc0b599c4cb7fe4adb5"
FLEURS_COUNTS = dict(sentences=1749, negatives=476, terms_two_plus=2818)
G5_SHA256 = "85c311eb92d33ca2479bc25f5a3739a33382a864f1ed38b93f5a04ff37d677dd"
#: The declared code path: the files whose bytes the rule's ``Code digest`` pins.
CODE_FILES = ("scripts/fingerspelling_l1_v2.py", "scripts/fingerspelling_l1.py",
              "signtranslator/data_engineering/fingerspelling_features.py",
              "signtranslator/data_engineering/fsboard.py", "signtranslator/models/fingerspelling_ctc.py",
              "scripts/fingerspelling_landmarks.py", "scripts/legacy_holistic_arrays.py",
              "reports/fsboard_g0_signer_videos.json",
              "configs/fingerspelling/l1_v2_draft.json", "configs/fingerspelling/l1_v2b_draft.json")
#: Windowed reading of inputs longer than the model's frames (FLEURS sentences: mean 15 s, max beyond 25.6 s).
WINDOW, HOP = 600, 450
TERM_SEP = "\t"


def log(*parts) -> None:
    print(time.strftime("%H:%M:%S", time.gmtime()), *parts, flush=True)


# ---- declaration, code pin, split files -------------------------------------------------------------------------------

def code_digest(root: Path = ROOT, files=CODE_FILES) -> str:
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f.encode() + b"\0" + (Path(root) / f).read_bytes() + b"\0")
    return h.hexdigest()


def declared_rule(path: Path = RULE_FILE, declared_sha: str | None = None, root: Path = ROOT) -> str:
    """The v2 rule's SHA-256 if it is declared, equals ``declared_sha`` and pins this code; SystemExit otherwise."""
    path = Path(path)
    text = path.read_text()
    if "Status: DECLARED" not in text:
        raise SystemExit("ALERT the v2 rule is not declared: nothing is started, trained or read")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if declared_sha is not None and sha != declared_sha:
        raise SystemExit("ALERT the v2 rule file's SHA-256 differs from --declared-sha")
    m = re.search(r"Code digest:\s*`?([0-9a-f]{64})`?", text)
    if not m or m.group(1) != code_digest(root):
        raise SystemExit("ALERT the v2 rule does not pin this code (Code digest mismatch)")
    return sha


def check_split_dir(split_dir: Path, pins: dict | None = None) -> dict:
    """SHA-256 of every split file; SystemExit unless each equals its pin (default: :data:`SPLIT_SHA256`, read when
    called)."""
    pins = SPLIT_SHA256 if pins is None else pins
    out = {}
    for name, want in pins.items():
        p = Path(split_dir) / name
        if not p.exists():
            raise SystemExit(f"ALERT split file missing: {name}")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"ALERT split file {name}: SHA-256 {got} differs from the pin {want}")
        out[name] = got
    return out


def cmd_fetch_split(args) -> int:
    store = L1.r2_store()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in SPLIT_SHA256:
        (out / name).write_bytes(store.get(f"{SPLIT_PREFIX}/{name}"))
    shas = check_split_dir(out)
    log("split files fetched and checked:", json.dumps({k: v[:12] for k, v in shas.items()}))
    return 0


def localise(cfg: dict, split_dir: Path | None) -> dict:
    """The data config with the split files pointing into ``split_dir`` (Route A)."""
    d = dict(cfg["data"])
    if d.get("route") in ("A", "B"):
        if split_dir is None:
            raise SystemExit("ALERT v2 needs --split-dir (fetch-split first)")
        check_split_dir(split_dir)
        keys = ("signer_map", "exclude_signers", "exclude_prompt_hashes", "heldout_persons") if d["route"] == "A" \
            else ("heldout_persons",)     # Route B: the FSboard validation/test persons, never the retired test index
        for k in keys:
            d[k] = str(Path(split_dir) / f"{k}.json")
    return d


def cmd_code_digest(args) -> int:
    print(code_digest())
    return 0


# ---- smoke, start, train ------------------------------------------------------------------------------------------------

def smoke_keys(store, d: dict, n: int = 2) -> list[str]:
    study = d["studies"][0]
    keys = [k for k in store.list(L1.cache_prefix(study, "train", d.get("cache_root"))) if k.endswith(".npz")]
    return sorted(keys)[:n]


def cmd_smoke(args) -> int:
    cfg = L1.load_config(args.config)
    d = localise(cfg, Path(args.split_dir) if args.split_dir else None)
    cfg = dict(cfg, data=d)
    tmp = Path(args.out_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "smoke_config.json").write_text(json.dumps(cfg))
    keys = smoke_keys(L1.r2_store(), d)
    if not keys:
        raise SystemExit("ALERT no training cache keys")
    return L1.main(["smoke", "--config", str(tmp / "smoke_config.json"), "--cache-keys", *keys, "--device", args.device])


def cmd_start(args) -> int:
    sha = declared_rule(declared_sha=args.declared_sha)
    store = L1.r2_store()
    payload = json.dumps(dict(run=args.run, git=L1.git_commit(), config=str(args.config), rule_sha256=sha,
                              code_digest=code_digest(),
                              config_sha256=hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                              started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), smoke="ok",
                              data_attribution=FSB.ATTRIBUTION), indent=1, sort_keys=True).encode()
    if L1.put_or_fail(store, f"{RUN_PREFIX}/started/{args.run}.json", payload) != "written":
        raise SystemExit(f"ALERT the start marker of {args.run} already exists")
    log(f"start marker written for {args.run}")
    return 0


def cmd_train(args) -> int:
    sha = declared_rule(declared_sha=args.declared_sha)
    cfg = L1.load_config(args.config)
    split_dir = Path(args.split_dir) if args.split_dir else None
    d = localise(cfg, split_dir)
    shas = check_split_dir(split_dir)                    # both routes read the pinned split files
    tmp = Path(args.out_dir)
    tmp.mkdir(parents=True, exist_ok=True)
    (tmp / "config_localised.json").write_text(json.dumps(dict(cfg, data=d)))
    ns = argparse.Namespace(config=str(tmp / "config_localised.json"), run=args.run, device=args.device,
                            out_dir=str(tmp), allow_partial=False, local_cache=None, prefix=RUN_PREFIX,
                            extra_manifest=dict(rule_sha256=sha, code_digest=code_digest(), split_sha256=shas,
                                                route=d.get("route"), source_config=str(args.config)))
    return L1.cmd_train(ns)


# ---- windowed reading -------------------------------------------------------------------------------------------------

def frame_log_probs(model, x: np.ndarray, device: str = "cpu") -> np.ndarray:
    import torch
    t = torch.from_numpy(np.ascontiguousarray(x))[None].to(device)
    with torch.no_grad():
        return model(t, torch.tensor([t.shape[1]], device=device))[0].float().cpu().numpy()


def windowed_log_probs(model, x: np.ndarray, window: int = WINDOW, hop: int = HOP, device: str = "cpu") -> np.ndarray:
    """(T, V) log-probabilities of an input of any length: windows of ``window`` frames every ``hop``; in each overlap
    the frames are taken from the window whose centre is nearer (the overlap is cut at its middle). One window when
    T <= window."""
    t = len(x)
    if t <= window:
        return frame_log_probs(model, x, device)
    starts = list(range(0, t - window, hop)) + [t - window]
    outs = [(s, frame_log_probs(model, x[s:s + window], device)) for s in starts]
    out = np.empty((t, outs[0][1].shape[1]), dtype=np.float32)
    centres = np.array([s + window / 2 for s, _ in outs])
    for f in range(t):
        k = int(np.argmin(np.abs(centres - f)))
        s, lp = outs[k]
        if not (s <= f < s + window):                     # the nearest centre always covers f; guard regardless
            k = next(i for i, (s2, _) in enumerate(outs) if s2 <= f < s2 + window)
            s, lp = outs[k]
        out[f] = lp[f - s]
    return out


def greedy_from_log_probs(lp: np.ndarray) -> str:
    from signtranslator.models import fingerspelling_ctc as M
    best = lp.argmax(-1)
    seq, prev = [], M.BLANK
    for k in best:
        if k != prev and k != M.BLANK:
            seq.append(int(k))
        prev = k
    return M.decode(seq)


# ---- FLEURS-ASL-FS scoring ----------------------------------------------------------------------------------------------

def letters_only(text: str) -> str:
    """a-z only: digits, spaces and punctuation are dropped from references and readings alike (FLEURS terms carry
    a few digits; L1 is graded on letters)."""
    return "".join(c for c in str(text).lower() if "a" <= c <= "z")


def ordered_alignment(terms, reading: str) -> list[int]:
    """Per-term edit errors of an **ordered, non-overlapping** alignment of the terms (in their order) to the reading:
    one DP over the terms in sequence, each term consuming its own span of the reading, spans in order and disjoint,
    free gaps between spans and free start and end. A reading can therefore credit a term only once, and a term later
    in the sentence only after an earlier one (so "anna" against [anna, anna] scores 0 + 4)."""
    r = reading
    m = len(r)
    if not terms:
        return []
    mats, starts, pointers = [], [], []
    prev_end = None
    for k, t in enumerate(terms):
        n = len(t)
        if prev_end is None:
            start = np.zeros(m + 1, dtype=np.int64)                  # free start
            ptr = np.arange(m + 1)
        else:                                                         # free gap: best end of the previous term <= j
            start = np.minimum.accumulate(prev_end)
            ptr = np.zeros(m + 1, dtype=np.int64)
            best = 0
            for j in range(m + 1):
                if prev_end[j] < prev_end[best]:
                    best = j
                ptr[j] = best
        M = np.empty((n + 1, m + 1), dtype=np.int64)
        M[0] = start
        for i in range(1, n + 1):
            M[i, 0] = M[i - 1, 0] + 1
            ti = t[i - 1]
            for j in range(1, m + 1):
                M[i, j] = min(M[i - 1, j - 1] + (ti != r[j - 1]), M[i - 1, j] + 1, M[i, j - 1] + 1)
        mats.append(M)
        starts.append(start)
        pointers.append(ptr)
        prev_end = M[n]
    errs = [0] * len(terms)
    j = int(np.argmin(prev_end))                                      # free end
    for k in range(len(terms) - 1, -1, -1):
        M, n = mats[k], len(terms[k])
        i, jj = n, j
        while i > 0:
            if jj > 0 and M[i, jj] == M[i - 1, jj - 1] + (terms[k][i - 1] != r[jj - 1]):
                i, jj = i - 1, jj - 1
            elif M[i, jj] == M[i - 1, jj] + 1:
                i -= 1
            else:
                jj -= 1
        errs[k] = int(M[n, j] - M[0, jj])
        j = int(pointers[k][jj])
    return errs


def term_errors(terms, reading: str) -> tuple[int, int]:
    """(errors, letters) of a sentence's terms of 2+ letters (letters only, in order) against its letters-only reading,
    by :func:`ordered_alignment`."""
    ts = [letters_only(t) for t in terms]
    ts = [t for t in ts if len(t) >= 2]
    errs = ordered_alignment(ts, letters_only(reading))
    return int(sum(errs)), int(sum(len(t) for t in ts))


def chance_pairs(sentences: list[dict]) -> list[int]:
    """For each sentence, another sentence of the **same interpreter** from a **different document** (deterministic:
    the next one in (interpreter, document, id) order whose document differs). -1 when none exists."""
    order = sorted(range(len(sentences)), key=lambda k: (sentences[k]["signer"], sentences[k]["document"],
                                                         sentences[k]["id"]))
    by_signer = {}
    for k in order:
        by_signer.setdefault(sentences[k]["signer"], []).append(k)
    out = [-1] * len(sentences)
    for ks in by_signer.values():
        for i, k in enumerate(ks):
            for step in range(1, len(ks)):
                j = ks[(i + step) % len(ks)]
                if sentences[j]["document"] != sentences[k]["document"]:
                    out[k] = j
                    break
    return out


def fleurs_scores(sentences: list[dict], readings: list[str], reps: int = 2000, seed: int = 0) -> dict:
    """Term CER (bootstrap over sentences), chance (cross-document pairs), false alarms on sentences without
    fingerspelling, per interpreter. ``sentences``: dicts with terms, seconds, signer, document, id."""
    fs = [k for k, s in enumerate(sentences) if s["terms"]]
    nofs = [k for k, s in enumerate(sentences) if not s["terms"]]
    pair = chance_pairs(sentences)
    rows = []
    for k in fs:
        e, n = term_errors(sentences[k]["terms"], readings[k])
        j = pair[k]
        ce, cn = term_errors(sentences[k]["terms"], readings[j]) if j >= 0 else (n, n)
        if n:
            rows.append((k, e, n, ce, cn))
    errs = np.array([r[1] for r in rows], dtype=float)
    lens = np.array([r[2] for r in rows], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(rows), size=(reps, len(rows))) if rows else np.zeros((reps, 0), dtype=int)
    boot = errs[draws].sum(1) / np.maximum(lens[draws].sum(1), 1) if rows else np.zeros(reps)
    seq_e = seq_n = 0
    from signtranslator.models.fingerspelling_ctc import edit_distance
    for k in fs:
        ref = letters_only("".join(sentences[k]["terms"]))
        seq_e += edit_distance(ref, letters_only(readings[k]))
        seq_n += len(ref)
    emitted = [len(letters_only(readings[k])) for k in nofs]
    seconds = sum(sentences[k]["seconds"] for k in nofs)
    per = {}
    for sig in sorted({sentences[k]["signer"] for k in fs}):
        rs = [r for r in rows if sentences[r[0]]["signer"] == sig]
        per[sig] = dict(term_cer=sum(r[1] for r in rs) / max(1, sum(r[2] for r in rs)),
                        chance=sum(r[3] for r in rs) / max(1, sum(r[4] for r in rs)), letters=sum(r[2] for r in rs))
    return dict(term_cer=float(errs.sum() / max(1, lens.sum())), hi=float(np.percentile(boot, 97.5)) if rows else None,
                lo=float(np.percentile(boot, 2.5)) if rows else None,
                chance=float(sum(r[3] for r in rows) / max(1, sum(r[4] for r in rows))),
                sequence_cer=seq_e / max(1, seq_n), sentences_with_fs=len(fs), letters=int(lens.sum()),
                terms_scored=int(sum(1 for k in fs for t in sentences[k]["terms"] if len(letters_only(t)) >= 2)),
                false_alarm_letters_per_s=float(sum(emitted) / max(seconds, 1e-9)),
                false_alarm_sentence_share=float(np.mean([n > 0 for n in emitted])) if emitted else None,
                sentences_without_fs=len(nofs), per_interpreter=per)


def fleurs_reconcile(sentences: list[dict], readings: list, counts: dict = FLEURS_COUNTS) -> dict:
    """Exact reconciliation of a FLEURS read: every sentence read once, the negatives and the multi-letter terms all
    present. Any shortfall or excess -> ``ok`` False (G5F then fails; no partial verdict)."""
    got = dict(sentences=len(sentences), negatives=sum(1 for s in sentences if not s["terms"]),
               terms_two_plus=sum(1 for s in sentences for t in s["terms"] if len(letters_only(t)) >= 2),
               readings=sum(1 for r in readings if r is not None))
    problems = {k: dict(expected=v, got=got[k]) for k, v in counts.items() if got[k] != v}
    if sentences and all("document" in s_ for s_ in sentences):
        pair = chance_pairs(sentences)
        unpaired = sum(1 for k, s_ in enumerate(sentences) if s_["terms"] and pair[k] < 0)
        got["unpaired_for_chance"] = unpaired
        if unpaired:
            problems["unpaired_for_chance"] = dict(expected=0, got=unpaired)
    if got["readings"] != counts["sentences"]:
        problems["readings"] = dict(expected=counts["sentences"], got=got["readings"])
    return dict(ok=not problems, counts=got, problems=problems)


def document_of(example_id: str) -> str:
    """FLEURS-ASL example id -> its document id: "devtest_document_114_sentence_391_signer_1" -> "devtest_document_114"
    (the dataset's own format; anything else is refused)."""
    m = re.fullmatch(r"((?:dev|devtest)_document_\d+)_sentence_\d+_signer_\d+", str(example_id))
    if not m:
        raise ValueError(f"not a FLEURS-ASL example id: {example_id!r}")
    return m.group(1)


def fleurs_sentences(corpus: L1.Corpus) -> list[dict]:
    out = []
    for e in corpus.entries:
        rec = corpus.shards[e.shard].index["clips"][e.clip]
        ex = rec["video_name"]                         # example_id: <split>_document_<n>_sentence_<m>_signer_<s>
        doc = document_of(ex)
        terms = [t for t in rec["prompt"].split(TERM_SEP) if t]
        out.append(dict(terms=terms, seconds=rec["frames"] / rec["fps"], signer=rec["signer_id"], document=doc, id=ex))
    return out


# ---- gates ----------------------------------------------------------------------------------------------------------------

#: G0, the downstream extractor-transfer gate (rule section 2): clip-level, on the parity person (fsboard:0ba8).
G0_SAME_CLIP_SHARE = 0.5         # a source copy shorter than half our clip is another cut or take: not the same clip
G0_MIN_CLIPS = 50

#: Route B's restricted letters (rule section 1.1), derived from the joints the code reads (0-6).
ROUTE_B_LETTERS = tuple("aghklpqz")
ROUTE_B_CONDITIONAL = ("d",)
GATES_V2 = dict(
    g1_letters_hi=0.25, g2_min_count=50, g2_min_recall=0.80, g2_min_precision=0.80, g2_min_graded_a=20,
    g2_min_graded_b=6,
    g3a_max_letters=0.5, g3a_min_cer=0.95, g3a_constant_max_letters=0.2, g3b_min_cer=0.85, g3c_min_cer=0.80,
    g3c_chance_margin=0.10, g3e_max_rise=0.05, g3f_rest_max_letters=0.5, g3g_frozen_max_letters_share=0.25,
    g4_max_rise=0.10, g4_min_clips=100, g4b_max_rise=0.10,
    g5f_margin_over_g1=0.20, g5f_below_chance=0.40, g5f_interpreter_below_chance=0.30,
    g5f_false_alarm_letters_per_s=0.10, g5f_false_alarm_sentence_share=0.25, g5f_min_letters=5000,
    g5_margin=0.15, g5_min_letters=300, g0_max_gap=0.05, g0_abs_margin=0.05, g0_min_clips=G0_MIN_CLIPS)


def graded_letters(per_letter: dict, g: dict, route: str) -> list[str]:
    allowed = set("abcdefghijklmnopqrstuvwxyz") if route == "A" else set(ROUTE_B_LETTERS + ROUTE_B_CONDITIONAL)
    return sorted(c for c, v in per_letter.items() if c in allowed and v["count"] >= g["g2_min_count"]
                  and (v["recall"] or 0.) >= g["g2_min_recall"] and (v["precision"] or 0.) >= g["g2_min_precision"])


def gates_v2(result: dict, route: str, g: dict = GATES_V2) -> dict:
    """Pass/fail of every v2 gate from a validation result (rule section 2); a missing input fails its gate."""
    c = result.get("controls", {})
    f = result.get("fleurs") or {}
    g5 = result.get("g5") or {}
    lo = dict(result["letters_only"])
    lo["hi"] = (lo.get("person_t") or {}).get("hi")       # G1's bound: Student-t over per-person CERs (rule section 2)
    if lo["hi"] is None:
        lo["hi"] = float("inf")
    graded = graded_letters(result["per_letter"], g, route)
    need = g["g2_min_graded_a"] if route == "A" else g["g2_min_graded_b"]
    base = result["in_domain"]["cer"]

    def ctl(name, key):
        return (c.get(name) or {}).get(key)
    passed = dict(
        G1=lo["hi"] <= g["g1_letters_hi"],
        G2=len([x for x in graded if x not in ROUTE_B_CONDITIONAL or route == "A"]) >= need,
        G3a=(ctl("no_hand", "letters_per_clip") is not None and ctl("no_hand", "letters_per_clip") <= g["g3a_max_letters"]
             and ctl("no_hand", "cer") >= g["g3a_min_cer"]),
        G3a_constant=(ctl("constant", "letters_per_clip") is not None
                      and ctl("constant", "letters_per_clip") <= g["g3a_constant_max_letters"]),
        G3b=ctl("still", "cer") is not None and ctl("still", "cer") >= g["g3b_min_cer"],
        G3c=(ctl("shuffled", "cer") is not None and ctl("shuffled", "cer") >= g["g3c_min_cer"]
             and ctl("shuffled", "cer") >= result["chance_cer"] - g["g3c_chance_margin"]),
        G3e=all(ctl(n, "cer") is not None and ctl(n, "cer") <= base + g["g3e_max_rise"]
                for n in ("distractor", "distractor_raised")),
        G3f=ctl("rest_hand", "letters_per_clip") is not None and ctl("rest_hand", "letters_per_clip") <= g["g3f_rest_max_letters"],
        G3g=(ctl("frozen_shape", "letters_share") is not None
             and ctl("frozen_shape", "letters_share") <= g["g3g_frozen_max_letters_share"]),
        G4=(result["slow_rate"]["clips"] >= g["g4_min_clips"]
            and result["slow_rate"]["cer"] <= result["slow_rate"]["cer_unstretched_same_clips"] + g["g4_max_rise"]),
        G4b=result.get("fast_rate", {}).get("cer") is not None
        and result["fast_rate"]["cer"] <= base + g["g4b_max_rise"],
        G5F=bool(f) and (f.get("reconciliation") or {}).get("ok") is True
        and f.get("letters", 0) >= g["g5f_min_letters"] and f.get("hi") is not None
        and f["hi"] <= lo["hi"] + g["g5f_margin_over_g1"] and f["hi"] <= f["chance"] - g["g5f_below_chance"]
        and f["false_alarm_letters_per_s"] <= g["g5f_false_alarm_letters_per_s"]
        and f["false_alarm_sentence_share"] is not None
        and f["false_alarm_sentence_share"] <= g["g5f_false_alarm_sentence_share"]
        and all(v["term_cer"] <= v["chance"] - g["g5f_interpreter_below_chance"] for v in f["per_interpreter"].values()),
        G5=bool(g5) and g5.get("characters", 0) >= g["g5_min_letters"] and g5["hi"] <= lo["hi"] + g["g5_margin"],
        G0=(result.get("g0") or {}).get("clips_in_bounds", 0) >= g["g0_min_clips"]
        and result["g0"]["gap_hi"] <= g["g0_max_gap"]
        and result["g0"]["cer_ours_hi"] <= g["g1_letters_hi"] + g["g0_abs_margin"])
    return dict(passed=passed, all_passed=all(passed.values()), graded_letters=graded, route=route)


# ---- validate -------------------------------------------------------------------------------------------------------------

READ_FRAMES_PER_BATCH = 32768


def batched_short_reads(model, xs: dict, device: str = "cpu", frames_per_batch: int = READ_FRAMES_PER_BATCH) -> dict:
    """Greedy readings of inputs of at most WINDOW frames, several per forward pass (padding is masked throughout the
    model, so each reading equals its one-at-a-time reading; tested)."""
    import torch
    keys = sorted(xs, key=lambda k: len(xs[k]))
    out, batch, longest = {}, [], 0

    def flush(b):
        if not b:
            return
        t = max(len(xs[k]) for k in b)
        arr = np.zeros((len(b), t, xs[b[0]].shape[1]), dtype=np.float32)
        for i, k in enumerate(b):
            arr[i, :len(xs[k])] = xs[k]
        lengths = torch.tensor([len(xs[k]) for k in b], device=device)
        with torch.no_grad():
            lp = model(torch.from_numpy(arr).to(device), lengths).float().cpu().numpy()
        for i, k in enumerate(b):
            out[k] = greedy_from_log_probs(lp[i, :len(xs[k])])
    for k in keys:
        n = len(xs[k])
        if batch and max(longest, n) * (len(batch) + 1) > frames_per_batch:
            flush(batch)
            batch, longest = [], 0
        batch.append(k)
        longest = max(longest, n)
    flush(batch)
    return out


def read_all(model, corpus, entries, device, control=None, stretch=1.0, seed=0, batched: bool = True) -> list[str]:
    """Readings of entries of any length, never truncated: inputs up to WINDOW frames are read in batches, longer ones
    windowed one at a time."""
    out = [""] * len(entries)
    short = {}
    for k, e in enumerate(entries):
        s_k = stretch[k] if isinstance(stretch, (list, tuple, np.ndarray)) else stretch
        x = corpus.features(e, control=control, stretch=s_k, truncate=False,
                            rng=np.random.default_rng((seed, k)) if control else None)
        if not len(x):
            continue
        if batched and len(x) <= WINDOW:
            short[k] = x
        else:
            out[k] = greedy_from_log_probs(windowed_log_probs(model, x, device=device))
    for k, r in batched_short_reads(model, short, device).items():
        out[k] = r
    return out


def ctc_peaks(lp: np.ndarray) -> list[int]:
    from signtranslator.models import fingerspelling_ctc as M
    best = lp.argmax(-1)
    out, prev = [], M.BLANK
    for i, k in enumerate(best):
        if k != prev and k != M.BLANK:
            out.append(i)
        prev = k
    return out


def word_cut_report(model, corpus, entries, refs, hyps, device, limit=1500) -> dict:
    """G4c (report only): single words cut at the model's own CTC peaks + 3 frames, on clips it read exactly."""
    from signtranslator.models import fingerspelling_ctc as M
    wr, wh = [], []
    for e, r, h in zip(entries, refs, hyps):
        if r != h or len(wr) >= limit:
            continue
        x = corpus.features(e)
        peaks = ctc_peaks(windowed_log_probs(model, x, device=device))
        if len(peaks) != len(r):
            continue
        for m in L1.TOKEN.finditer(r):
            if m.end() - m.start() >= 2:
                a, b = peaks[m.start()], peaks[m.end() - 1]
                wr.append(m.group())
                wh.append(letters_only(greedy_from_log_probs(windowed_log_probs(model, x[max(0, a - 3):b + 4], device=device))))
    return dict(words=len(wr), cer=M.cer(wr, wh) if wr else None,
                word_accuracy=float(np.mean([a == b for a, b in zip(wr, wh)])) if wr else None)


#: G4 (rule section 2): clips whose rate over the WHOLE clip duration exceeds 2.4 letters/s are slowed to 2.4, but by
#: no more than G4_MAX_STRETCH (near the trained 0.45-1.3); only clips needing at least 1.25 are scored. Hand-present
#: time is not used (it is inflated by detection gaps).
G4_TARGET_RATE, G4_MIN_STRETCH, G4_MAX_STRETCH = 2.4, 1.25, 2.0


def slow_plan_v2(entries) -> list[tuple[int, float]]:
    out = []
    for k, e in enumerate(entries):
        seconds = e.frames / FF.TARGET_FPS
        if seconds <= 0:
            continue
        need = L1.signed_characters(e.prompt) / seconds / G4_TARGET_RATE
        if need >= G4_MIN_STRETCH:
            out.append((k, float(min(need, G4_MAX_STRETCH))))
    return out


def t_upper(values, conf: float = 0.975) -> dict:
    """Student-t upper bound (two-sided 95%: the 97.5% quantile, df = n - 1) of the mean of per-person values (the
    rule's person-level bound for G1; the percentile bootstrap under-covers with 6-9 persons and is kept as report)."""
    from scipy.stats import t as student
    v = np.asarray(values, dtype=float)
    n = len(v)
    if n < 2:
        return dict(n=n, mean=float(v.mean()) if n else None, hi=None)
    m, sd = float(v.mean()), float(v.std(ddof=1))
    return dict(n=n, mean=m, sd=sd, hi=float(m + student.ppf(conf, n - 1) * sd / np.sqrt(n)))


def per_person_cer(entries, refs, hyps) -> dict:
    from signtranslator.models.fingerspelling_ctc import edit_distance
    acc = {}
    for e, r, h in zip(entries, refs, hyps):
        a = acc.setdefault(e.signer, [0, 0])
        a[0] += edit_distance(r, h)
        a[1] += len(r)
    return {p: v[0] / v[1] for p, v in acc.items() if v[1]}


def check_run_matches_declaration(manifest: dict, rule_sha: str, split_dir) -> None:
    """validate refuses unless the trained run's manifest carries this declaration's rule SHA, this code's digest and
    the pinned split SHAs."""
    problems = []
    if manifest.get("rule_sha256") != rule_sha:
        problems.append("rule_sha256")
    if manifest.get("code_digest") != code_digest():
        problems.append("code_digest")
    if split_dir is not None and manifest.get("split_sha256") != check_split_dir(split_dir):
        problems.append("split_sha256")
    if problems:
        raise SystemExit(f"ALERT the run does not match the declaration: {problems}")


def fleurs_index_sentences(payload: bytes) -> list[dict]:
    """The FLEURS gate set's sentences from its JSON index only (no landmark): terms, signer, document, id, seconds."""
    out = []
    for rec in FSB.read_index(payload)["clips"]:
        out.append(dict(terms=[t for t in rec["prompt"].split(TERM_SEP) if t], signer=rec["signer_id"],
                        document=document_of(rec["video_name"]), id=rec["video_name"],
                        seconds=rec["frames"] / rec["fps"] if rec["fps"] else 0.))
    return out


def preflight(store, d: dict, run_prefix: str, route: str) -> dict:
    """Every metadata- and SHA-only check of the declared read, run BEFORE the once-only start marker (so none of them
    can fail after it): the trained checkpoint, the FLEURS and G5 pins, the FLEURS ids and chance pairing and counts
    (from the index), the G0 extraction manifest, and (Route B) the validation cache's completeness. Returns the
    verified gate-set payloads."""
    best_key = f"{run_prefix}/best.json"
    if not store.exists(best_key):
        raise SystemExit("ALERT preflight: no best.json")
    best = json.loads(store.get(best_key))
    if not store.exists(f"{run_prefix}/checkpoints/epoch-{best['best_epoch']:03d}.pt"):
        raise SystemExit("ALERT preflight: the best checkpoint is missing")
    fb, gb = store.get(FLEURS_KEY), store.get(L1.G5_KEY)
    if hashlib.sha256(fb).hexdigest() != FLEURS_SHA256 or hashlib.sha256(gb).hexdigest() != G5_SHA256:
        raise SystemExit("ALERT preflight: a gate set differs from its pin")
    try:
        sentences = fleurs_index_sentences(fb)
    except ValueError as error:
        raise SystemExit(f"ALERT preflight: {error}")
    rec = fleurs_reconcile(sentences, [""] * len(sentences))
    if not rec["ok"]:
        raise SystemExit(f"ALERT preflight: FLEURS does not reconcile: {rec['problems']}")
    check_g0_manifest(store)
    if route == "B":
        names = [k.rsplit("/", 1)[-1][:-len(".npz")] for k in store.list(L1.cache_prefix("daun_v3", "validation"))
                 if k.endswith(".npz")]
        sets = L1.complete_sets(names) if names else {}
        if not sets.get("daun_v3-validation", {}).get("complete"):
            raise SystemExit("ALERT preflight: the FSboard validation cache is incomplete")
    return dict(fleurs=fb, g5=gb, best=best)


def cmd_preflight(args) -> int:
    declared_rule(declared_sha=args.declared_sha)
    cfg = L1.load_config(args.config)
    d = localise(cfg, Path(args.split_dir) if args.split_dir else None)
    run_prefix = f"{RUN_PREFIX}/runs/{args.run}"
    preflight(L1.r2_store(), d, run_prefix, d.get("route", "B"))
    log("preflight ok")
    return 0


def cmd_validate(args) -> int:
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    sha = declared_rule(declared_sha=args.declared_sha)
    cfg = L1.load_config(args.config)
    d = localise(cfg, Path(args.split_dir) if args.split_dir else None)
    route = d.get("route", "B")
    store = L1.r2_store()
    run_prefix = f"{RUN_PREFIX}/runs/{args.run}"
    if store.exists(f"{run_prefix}/validation/validation.json") or store.exists(f"{run_prefix}/validation/started.json"):
        raise SystemExit("ALERT this run was already validated (or a validation started): the read happens once")
    check_run_matches_declaration(json.loads(store.get(f"{run_prefix}/manifest.json")), sha,
                                  Path(args.split_dir) if args.split_dir else None)
    pre = preflight(store, d, run_prefix, route)                 # every metadata/SHA check BEFORE the marker
    marker = json.dumps(dict(run=args.run, rule_sha256=sha, code_digest=code_digest(),
                             started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))).encode()
    if L1.put_or_fail(store, f"{run_prefix}/validation/started.json", marker) != "written":
        raise SystemExit("ALERT the validation start marker exists: the read happens once")
    best = pre["best"]
    ck = torch.load(io.BytesIO(store.get(f"{run_prefix}/checkpoints/epoch-{best['best_epoch']:03d}.pt")),
                    map_location=args.device, weights_only=False)
    model = M.FingerspellingCTC(M.CTCConfig(**ck["config"])).to(args.device).eval()
    model.load_state_dict(ck["model"])
    seen_tokens = set(json.loads(store.get(f"{run_prefix}/train_tokens.json")))
    train_prompts = set(json.loads(store.get(f"{run_prefix}/train_prompt_hashes.json")))
    if route == "A":                     # the hashed test persons live inside the competition training cache
        payloads, _ = L1.load_cache(store, d["studies"], ("train",), root=d.get("cache_root"))
        corpus = L1.Corpus(payloads, {"test"}, d)
    else:                                # Route B: FSboard's validation split (its first read)
        payloads, _ = L1.load_cache(store, ["daun_v3"], ("validation",))
        corpus = L1.Corpus(payloads, {"validation"}, d)
    del payloads
    test = corpus.entries
    refs = [e.prompt for e in test]
    hyps = read_all(model, corpus, test, args.device)
    lo = [(L1.letters_only(r), L1.letters_only(h)) for r, h in zip(refs, hyps)]
    keep = [k for k, (r, _) in enumerate(lo) if r]
    unseen = [k for k in keep if FSB.phrase_key(test[k].prompt) not in train_prompts]
    people = per_person_cer([test[k] for k in keep], [lo[k][0] for k in keep], [lo[k][1] for k in keep])
    result = dict(run=args.run, route=route, rule_sha256=sha, code_digest=code_digest(), epoch=best["best_epoch"],
                  dropped=corpus.dropped, in_domain=L1.signer_bootstrap(test, refs, hyps),
                  chance_cer=L1.chance_cer(refs, hyps),
                  letters_only=dict(L1.signer_bootstrap([test[k] for k in keep], [lo[k][0] for k in keep],
                                                        [lo[k][1] for k in keep]), person_t=t_upper(list(people.values())),
                                    per_person=people),
                  letters_only_phrase_unseen=L1.signer_bootstrap([test[k] for k in unseen], [lo[k][0] for k in unseen],
                                                                 [lo[k][1] for k in unseen]) if unseen else None,
                  per_letter=M.per_char(refs, hyps), seen_unseen=L1.seen_unseen(refs, hyps, seen_tokens),
                  data_attribution=FSB.ATTRIBUTION)
    result["near_miss"] = L1.near_miss_report(result["per_letter"])
    result["controls"] = {}
    for c in L1.CONTROLS + L1.CONTROLS_V2:
        h = read_all(model, corpus, test, args.device, control=c)
        letters = [len(L1.letters_only(x)) for x in h]
        result["controls"][c] = dict(cer=M.cer(refs, h), letters_per_clip=float(np.mean(letters)),
                                     letters_share=float(sum(letters) / max(1, sum(len(r) for r, _ in lo))))
    plan = slow_plan_v2(test)
    sel = [k for k, _ in plan]
    hs = read_all(model, corpus, [test[k] for k in sel], args.device, stretch=[s for _, s in plan]) if sel else []
    result["slow_rate"] = dict(clips=len(sel), max_stretch=G4_MAX_STRETCH, capped=sum(s >= G4_MAX_STRETCH for _, s in plan),
                               median_stretch=float(np.median([s for _, s in plan])) if plan else None,
                               cer=M.cer([refs[k] for k in sel], hs) if sel else float("inf"),
                               cer_unstretched_same_clips=M.cer([refs[k] for k in sel], [hyps[k] for k in sel]) if sel else 0.)
    hf = read_all(model, corpus, test, args.device, stretch=0.5)
    short = sum(int(round(e.frames * 0.5)) < L1.ctc_min(e.ids) for e in test)
    result["fast_rate"] = dict(stretch=0.5, cer=M.cer(refs, hf), clips_too_short_for_ctc_at_2x=short)
    result["word_cuts_report"] = word_cut_report(model, corpus, test, refs, hyps, args.device)
    # FLEURS-ASL-FS: every sentence, windowed; evaluation only
    fb = pre["fleurs"]
    fl = L1.Corpus([fb], {"gate"}, d, fixed_split="gate", keep_all=True)
    sentences = fleurs_sentences(fl)
    readings = read_all(model, fl, fl.entries, args.device)
    result["fleurs"] = dict(fleurs_scores(sentences, readings), reconciliation=fleurs_reconcile(sentences, readings))
    gb = pre["g5"]
    g5 = L1.Corpus([gb], {"g5"}, d, fixed_split="g5", keep_all=True)
    g5r = [L1.letters_only(e.prompt) for e in g5.entries]
    g5h = [L1.letters_only(x) for x in read_all(model, g5, g5.entries, args.device)]
    result["g5"] = L1.cluster_bootstrap([f"{e.shard}:{e.clip}" for e in g5.entries], g5r, g5h)
    result["g0"] = g0_read(model, store, d, args.device, train_prompts)   # downstream extractor transfer (with 5(e))
    result["gates"] = gates_v2(result, route)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    L1.put_or_fail(store, f"{run_prefix}/validation/validation.json", (out / "validation.json").read_bytes())
    log(f"validate done: {len(test)} in-domain clips, {len(fl.entries)} FLEURS sentences; validation.json stored")
    return 0


# ---- G0 parity and the 5(e) extractor check (the parity person fsboard:0ba8) -------------------------------------------------

DEV_VIDEO_HOLISTIC = "acquisition/2026-10-17-v1/derived/fsboard-v1-devvideo-holistic-v1/"
#: The declared G0 signer (the coordinator's rule, fixed 2026-12-27): of the two FSboard train-split signers with
#: public videos other than the diagnostic 0ba8, the one with the most same-clip competition copies (from FSboard's
#: metadata and the competition index only, no landmark or video opened): 0bea (participant 112): 760 of 768 videos,
#: against 03ad (participant 223): 473 of 677. Its videos are fetched and extracted only by ``g0-prepare``, after
#: declaration, for the declared G0 read.
G0_SIGNER, G0_PARTICIPANT = "0bea", "112"
DIAG_SIGNER, DIAG_PARTICIPANT = "0ba8", "241"
#: The G0 signer's public videos (name, bytes), from the Kaggle listing, pinned: g0-prepare extracts exactly these and
#: writes its manifest only when all are extracted; validate's preflight requires the manifest to cover all of them.
G0_VIDEO_LIST = ROOT / "reports" / "fsboard_g0_signer_videos.json"
G0_VIDEO_LIST_SHA256 = "434c60536486ec39ce6ad7c4196501d049f84daa0296a5070dddaeab8e79eb93"
G0_VIDEO_PREFIX = "acquisition/2026-10-17-v1/fsboard-v1-g0video/daun_v3-train/"
G0_VIDEO_HOLISTIC = "acquisition/2026-10-17-v1/derived/fsboard-v1-g0video-holistic-v1/"
FSBOARD_METADATA = "acquisition/2026-10-17-v1/fsboard-v1/daun_v3/metadata/daun_v3-train.json"
PARITY_PARTICIPANT = DIAG_PARTICIPANT


def g0_stats(refs, ours, source, unseen=None, reps: int = 2000, seed: int = 0) -> dict:
    """The downstream extractor-transfer gate G0 on clip-level readings of the same recordings: letters-only CER of our
    extraction and of the training source's copy.
    - Both bounds use only clips whose phrase is **unseen in training** (``unseen``: one bool per clip) when at least
      G0_MIN_CLIPS such clips exist, else all clips (``bounds_on`` says which): a paired bootstrap over those clips,
      95% upper bounds of CER(ours) - CER(source) and of CER(ours). The gap over all clips is reported only (seen
      phrases read from memory would pull it toward 0).
    """
    from signtranslator.models.fingerspelling_ctc import edit_distance
    r = [letters_only(x) for x in refs]
    eo = np.array([edit_distance(a, letters_only(b)) for a, b in zip(r, ours)], dtype=float)
    es = np.array([edit_distance(a, letters_only(b)) for a, b in zip(r, source)], dtype=float)
    n = np.array([len(a) for a in r], dtype=float)
    u = np.array(unseen if unseen is not None else [False] * len(r), dtype=bool)
    keep = n > 0
    eo, es, n, u = eo[keep], es[keep], n[keep], u[keep]
    if not len(n):
        return dict(clips=0)
    rng = np.random.default_rng(seed)
    on = "phrase_unseen" if u.sum() >= G0_MIN_CLIPS else "all"
    sel = u if on == "phrase_unseen" else np.ones(len(n), dtype=bool)
    eo_s, es_s, n_s = eo[sel], es[sel], n[sel]
    draws = rng.integers(0, len(n_s), size=(reps, len(n_s)))       # ONE paired draw: the same clips on both sides
    co = eo_s[draws].sum(1) / n_s[draws].sum(1)
    cs = es_s[draws].sum(1) / n_s[draws].sum(1)
    return dict(clips=int(len(n)), letters=int(n.sum()), clips_phrase_unseen=int(u.sum()), bounds_on=on,
                clips_in_bounds=int(sel.sum()), cer_ours=float(eo_s.sum() / n_s.sum()),
                cer_source=float(es_s.sum() / n_s.sum()), gap=float((eo_s.sum() - es_s.sum()) / n_s.sum()),
                gap_hi=float(np.percentile(co - cs, 97.5)), cer_ours_hi=float(np.percentile(co, 97.5)),
                gap_all_clips_report=float((eo.sum() - es.sum()) / n.sum()))


def g0_read(model, store, d: dict, device: str, train_prompts: set = frozenset()) -> dict:
    """Read the parity person's clips both ways (ours vs the training source's copy), clip level; counts reported."""
    refs, ours, source, candidates, short = [], [], [], 0, 0
    joints = int(d.get("joints", 21))
    try:
        manifest = check_g0_manifest(store)
    except SystemExit as error:                           # validate's preflight refuses first; this keeps G0 failing
        return dict(clips=0, clips_in_bounds=0, problem=str(error))
    for phrase, o, s in parity_pairs(store, d, signer=G0_SIGNER, participant=G0_PARTICIPANT,
                                     holistic_prefix=G0_VIDEO_HOLISTIC, manifest=manifest):
        candidates += 1
        if len(s[2]) < G0_SAME_CLIP_SHARE * len(o[2]):
            short += 1
            continue
        xs = []
        for pose, left, right, times, w, h in (o, s):
            fps = float(1 / np.median(np.diff(times))) if times is not None and len(times) > 1 else 30.
            x, _ = FF.features_v2(pose, left, right, w, h, fps, times=times, joints=joints,
                                  lowpass_hz=d.get("lowpass_hz"))
            xs.append(greedy_from_log_probs(windowed_log_probs(model, x, device=device)) if len(x) else "")
        refs.append(phrase.lower())
        ours.append(xs[0])
        source.append(xs[1])
    unseen = [FSB.phrase_key(r) not in train_prompts for r in refs]
    out = g0_stats(refs, ours, source, unseen)
    out.update(candidate_pairs=candidates, not_same_clip=short, same_clip_rule=f"source >= {G0_SAME_CLIP_SHARE} x ours")
    return out


def norm(p: str) -> str:
    return " ".join(str(p).lower().split())


def g0_video_list() -> list[dict]:
    blob = G0_VIDEO_LIST.read_bytes()
    if hashlib.sha256(blob).hexdigest() != G0_VIDEO_LIST_SHA256:
        raise SystemExit("ALERT the G0 video list differs from its pin")
    return json.loads(blob)["videos"]


def check_g0_manifest(store) -> dict:
    """The G0 extraction manifest must exist, be complete, name every pinned video's extraction, and match the stored
    extraction objects one to one (preflight; SystemExit otherwise). Returns the name -> SHA-256 map."""
    key = G0_VIDEO_HOLISTIC + "MANIFEST.json"
    if not store.exists(key):
        raise SystemExit("ALERT no G0 extraction manifest: run g0-prepare to completion first")
    man = json.loads(store.get(key))
    want = {v["name"][:-4] + ".npz" for v in g0_video_list()}
    files = man.get("files") or {}
    stored = {k.rsplit("/", 1)[1] for k in store.list(G0_VIDEO_HOLISTIC) if k.endswith(".npz")}
    if man.get("complete") is not True or set(files) != want or stored != want:
        raise SystemExit("ALERT the G0 extraction manifest is not complete or does not match the stored extractions")
    return files


def verified_blob(store, key: str, name: str, manifest: dict | None) -> bytes:
    """The object's bytes, refused unless its SHA-256 is the manifest's for ``name`` (when a manifest is given)."""
    blob = store.get(key)
    if manifest is not None and manifest.get(name) != hashlib.sha256(blob).hexdigest():
        raise SystemExit(f"ALERT {name}: not the extraction recorded in the G0 manifest")
    return blob


def pair_once(used: set, source_id) -> bool:
    """True the first time a training-source copy is paired; False after (one copy pairs once)."""
    if source_id in used:
        return False
    used.add(source_id)
    return True


def parity_pairs(store, d: dict, limit: int | None = None, signer: str = DIAG_SIGNER,
                 participant: str = DIAG_PARTICIPANT, holistic_prefix: str = DEV_VIDEO_HOLISTIC,
                 manifest: dict | None = None):
    """(prompt, ours (pose, left, right, times, w, h), source (pose, left, right, times, w, h)) for the parity person's
    videos whose phrase occurs exactly once among participant 241's competition sequences (Route A) or in the FSboard
    release (Route B, recovered). Ours = our extraction cut to the annotation window."""
    meta = {e["clipFilename"]: e for e in json.loads(store.get(FSBOARD_METADATA))}
    names = sorted(k.rsplit("/", 1)[1] for k in store.list(holistic_prefix) if k.endswith(".npz")
                   and k.rsplit("/", 1)[1].startswith(signer + "_"))
    source = {}
    fsb_source = {}
    if d.get("route") != "A":            # Route B: the parity person's clips in FSboard's release, recovered to 7 joints
        for k in sorted(store.list(L1.cache_prefix("daun_v3", "train"))):
            if not k.endswith(".npz"):
                continue
            idx = FSB.read_index(store.get(k))["clips"]
            if not any(r["signer_id"] == signer for r in idx):
                continue
            shard = FSB.CachedShard.from_bytes(store.get(k))
            for i, r in enumerate(idx):
                if r["signer_id"] == signer:
                    parts = r["video_name"][:-4].split("_")
                    fsb_source[("_".join(parts[:4]), round(float(parts[4]) * 1000))] = (shard, i)
    if d.get("route") == "A":
        for k in sorted(store.list(L1.cache_prefix(d["studies"][0], "train", d.get("cache_root")))):
            if not k.endswith(".npz"):
                continue
            idx = FSB.read_index(store.get(k))["clips"]
            if not any(r["signer_id"] == participant for r in idx):
                continue
            shard = FSB.CachedShard.from_bytes(store.get(k))
            for i, r in enumerate(idx):
                if r["signer_id"] == participant:
                    source.setdefault(norm(r["prompt"]), []).append((shard, i))
    out = 0
    used = set()                                         # one source copy pairs once (the first clip, sorted by name)
    for n in names:
        e = meta.get(n[:-4] + ".mp4")
        if e is None:
            continue
        if d.get("route") == "A":
            hits = source.get(norm(e["phrase"]), [])
        else:
            parts = n[:-4].split("_")
            hit = fsb_source.get(("_".join(parts[:4]), int(parts[4])))
            hits = [hit] if hit else []
        if len(hits) != 1:
            continue
        z = np.load(io.BytesIO(verified_blob(store, holistic_prefix + n, n, manifest)))
        t = e["clipStartTimeS"] + np.asarray(z["times"], dtype=np.float64) - e["annotationStartTimeS"]
        keep = (t >= 0) & (t <= e["annotationEndTimeS"] - e["annotationStartTimeS"] + 1 / 60)
        p2, l2, r2 = FF.from_holistic_array(z["holistic"][keep])
        w, h = (int(v) for v in z["size"])
        shard, i = hits[0]
        if not pair_once(used, (id(shard), i)):
            continue
        rec, sp, sl, sr = shard.clip(i)
        if d.get("route") != "A":
            sp, sl, sr = L1.release_policy(sp, sl, sr, "recover")
        src = (sp, sl, sr, shard.times(i), rec["width"], rec["height"])
        yield e["phrase"], (p2, l2, r2, t[keep], w, h), src
        out += 1
        if limit and out >= limit:
            return


PARITY_MIN_OVERLAP = 30          # frames with the hand in both tracks
PARITY_MIN_LENGTH_SHARE = 0.5    # a source sequence shorter than half our clip is another cut or take: not paired


def aligned_joint_error(ours, src, joints: int = 21, max_shift: int = 60):
    """Median per-joint 2D error (hand units: our wrist -> index MCP) between the two right-hand tracks at the frame
    offset (|k| <= max_shift; the competition re-cut its sequences, offsets up to ~30 frames were seen) that minimises
    the wrist error; None when the overlap with both hands present is under PARITY_MIN_OVERLAP frames or the source is
    under PARITY_MIN_LENGTH_SHARE of our clip."""
    if len(src[2]) < PARITY_MIN_LENGTH_SHARE * len(ours[2]):
        return None
    a = np.asarray(ours[2], dtype=np.float32)[:, :joints, :2] * np.array([ours[4], ours[5]])
    b = np.asarray(src[2], dtype=np.float32)[:, :joints, :2] * np.array([ours[4], ours[5]])
    best = None
    for k in range(-max_shift, max_shift + 1):
        aa, bb = (a[k:], b[:len(b) - k]) if k >= 0 else (a[:k], b[-k:])
        n = min(len(aa), len(bb))
        aa, bb = aa[:n], bb[:n]
        ok = np.isfinite(aa).all(axis=(1, 2)) & np.isfinite(bb).all(axis=(1, 2))
        if ok.sum() < PARITY_MIN_OVERLAP:
            continue
        wrist = float(np.median(np.linalg.norm(aa[ok, 0] - bb[ok, 0], axis=-1)))
        if best is None or wrist < best[0]:
            size = float(np.median(np.linalg.norm(aa[ok, 5] - aa[ok, 0], axis=-1)))
            la, lb = aa[ok] - aa[ok, :1], bb[ok] - bb[ok, :1]
            err = np.median(np.linalg.norm(la - lb, axis=-1), axis=0) / max(size, 1e-6)
            best = (wrist, k, err)
    return None if best is None else dict(shift=best[1], joint_error=[float(v) for v in best[2]])


def cmd_landmark_report(args) -> int:
    """REPORT ONLY (the coordinator's decision, 2026-12-27): per-joint landmark differences between the training
    source's copies and our extraction of the parity person's clips. Not a gate; G0 is downstream (:func:`g0_stats`)."""
    cfg = L1.load_config(args.config)
    d = dict(cfg["data"])
    store = L1.r2_store()
    pairs = list(parity_pairs(store, d, args.limit))
    rows = [aligned_joint_error(o, s, d.get("joints", 21)) for _, o, s in pairs]
    unpaired = sum(r is None for r in rows)
    rows = [r for r in rows if r]
    errs = np.array([r["joint_error"] for r in rows]) if rows else np.zeros((0, 21))
    med = np.median(errs[:, 1:], axis=0) if len(errs) else None
    report = dict(route=d.get("route"), clips=len(rows), candidate_pairs=len(pairs), not_paired_short_or_misaligned=unpaired, per_joint_median=None if med is None else [float(v) for v in med],
                  median=None if med is None else float(np.median(med)),
                  p90=None if not len(errs) else float(np.percentile(errs[:, 1:], 90)),
                  shift_median=float(np.median([r["shift"] for r in rows])) if rows else None,
                  status="report only (G0 is the downstream extractor-transfer gate)")
    text = json.dumps(report, indent=1, sort_keys=True)
    Path(args.out).write_text(text + "\n")
    print(text)
    return 0


def cmd_g0_prepare(args) -> int:
    """After declaration only, on the Mac (Kaggle access): fetch the declared G0 signer's videos, write them once to
    R2, extract them (legacy Holistic, display rotation applied) and write the extractions once to
    :data:`G0_VIDEO_HOLISTIC`. Nothing else ever opens them."""
    import subprocess
    sys.path.insert(0, str(ROOT / "scripts"))
    from fingerspelling_landmarks import extract
    declared_rule(declared_sha=args.declared_sha)
    store = L1.r2_store()
    if store.exists(G0_VIDEO_HOLISTIC + "MANIFEST.json"):
        raise SystemExit("ALERT the G0 extraction manifest already exists: g0-prepare ran to completion")
    videos = {v["name"]: v["bytes"] for v in g0_video_list()}
    names = sorted(videos)
    work = Path(args.work_dir)
    (work / "videos").mkdir(parents=True, exist_ok=True)
    kaggle = Path.home() / ".venvs" / "sign-translator" / "bin" / "kaggle"
    files = {}
    for n in names:
        out = work / "holistic" / (n[:-4] + ".npz")
        if store.exists(G0_VIDEO_HOLISTIC + out.name):
            files[out.name] = hashlib.sha256(store.get(G0_VIDEO_HOLISTIC + out.name)).hexdigest()
            continue
        got = work / "dl" / "daun_v3" / "video_clips" / "daun_v3-train" / n
        subprocess.run([str(kaggle), "datasets", "download", "googleai/fsboard", "-f",
                        f"daun_v3/video_clips/daun_v3-train/{n}", "-p", str(work / "dl"), "--force"],
                       capture_output=True, text=True, timeout=1800)
        if not got.exists() or got.stat().st_size != videos[n]:
            log(f"ALERT {n}: not downloaded (or wrong size); rerun g0-prepare to resume")
            continue
        L1.put_or_fail(store, G0_VIDEO_PREFIX + n, got.read_bytes())
        extract([got], work / "holistic", workers=1, rotation="auto")
        L1.put_or_fail(store, G0_VIDEO_HOLISTIC + out.name, out.read_bytes())
        files[out.name] = hashlib.sha256(out.read_bytes()).hexdigest()
        got.unlink()
    if set(files) != {n[:-4] + ".npz" for n in names}:
        # resumable: extractions already stored are kept (write-once) and re-hashed on the next run; NO manifest is
        # written until every pinned video is extracted, so validate's preflight refuses a partial set
        log(f"g0-prepare incomplete: {len(files)} of {len(names)}; no manifest written; rerun to resume")
        return 1
    manifest = dict(signer=G0_SIGNER, participant=G0_PARTICIPANT, rule_sha256=args.declared_sha, code_digest=code_digest(),
                    video_list_sha256=G0_VIDEO_LIST_SHA256, complete=True, files=files,
                    written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    L1.put_or_fail(store, G0_VIDEO_HOLISTIC + "MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True).encode())
    log(f"g0-prepare done: all {len(files)} videos of the G0 signer extracted and recorded")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("fetch-split")
    c.add_argument("--out-dir", required=True)
    c.set_defaults(func=cmd_fetch_split)
    c = sub.add_parser("code-digest")
    c.set_defaults(func=cmd_code_digest)
    c = sub.add_parser("smoke")
    c.add_argument("--config", required=True)
    c.add_argument("--split-dir")
    c.add_argument("--device", default="cpu")
    c.add_argument("--out-dir", default="/root/fingerspelling-l1-v2/smoke")
    c.set_defaults(func=cmd_smoke)
    c = sub.add_parser("start")
    c.add_argument("--config", required=True)
    c.add_argument("--run", required=True)
    c.add_argument("--declared-sha", required=True)
    c.set_defaults(func=cmd_start)
    c = sub.add_parser("preflight")
    c.add_argument("--config", required=True)
    c.add_argument("--run", required=True)
    c.add_argument("--declared-sha", required=True)
    c.add_argument("--split-dir")
    c.set_defaults(func=cmd_preflight)
    c = sub.add_parser("g0-prepare")
    c.add_argument("--declared-sha", required=True)
    c.add_argument("--work-dir", required=True)
    c.set_defaults(func=cmd_g0_prepare)
    c = sub.add_parser("landmark-report")
    c.add_argument("--config", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--limit", type=int)
    c.set_defaults(func=cmd_landmark_report)
    for name, fn in (("train", cmd_train), ("validate", cmd_validate)):
        c = sub.add_parser(name)
        c.add_argument("--config", required=True)
        c.add_argument("--run", required=True)
        c.add_argument("--declared-sha", required=True)
        c.add_argument("--split-dir")
        c.add_argument("--device", default="cuda")
        c.add_argument("--out-dir", default=f"/root/fingerspelling-l1-v2/{name}")
        c.set_defaults(func=fn)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
