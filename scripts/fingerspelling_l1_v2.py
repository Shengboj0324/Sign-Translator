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
SPLIT_PREFIX = "acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/v2-split-v1"
#: SHA-256 of the Route A split files as written once to R2 (2026-12-27). identity.json is the R2 copy.
SPLIT_SHA256 = {
    "signer_map.json": "c1d624b8d31ccced58c4bc948c3c9166ec893f6bd56bef9c4314922956bb4fb7",
    "exclude_signers.json": "b943a6d7d448ecb7937a33d02f3dca3b446707398c2bca8fae2e83157b227602",
    "exclude_prompt_hashes.json": "bbc87d8e28b468747ec638536b42d3afcee9460d719f23cef81730b06ef194d1",
    "heldout_persons.json": "2c2de3a0597e1642efcc004a6b56ed065dd0271ea96dc6ea606e83baa4fe9522",
    "identity.json": "cbf99016eddb182987d015d15fab66f2f0a4a761b1dec013096813f672e7c964",
}
FLEURS_KEY = "acquisition/2026-10-17-v1/fleurs-asl-v1/derived/fingerspelling-gate-v1/sentences.npz"
FLEURS_SHA256 = "614156047dea674391a3c58b72a94b93e3c82d8814bd2c0c8ea8e172e7cd0162"
G5_SHA256 = "85c311eb92d33ca2479bc25f5a3739a33382a864f1ed38b93f5a04ff37d677dd"
#: The declared code path: the files whose bytes the rule's ``Code digest`` pins.
CODE_FILES = ("scripts/fingerspelling_l1_v2.py", "scripts/fingerspelling_l1.py",
              "signtranslator/data_engineering/fingerspelling_features.py",
              "signtranslator/data_engineering/fsboard.py", "signtranslator/models/fingerspelling_ctc.py",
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


def check_split_dir(split_dir: Path, pins: dict = SPLIT_SHA256) -> dict:
    """SHA-256 of every split file; SystemExit unless each equals its pin."""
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
    if d.get("route") == "A":
        if split_dir is None:
            raise SystemExit("ALERT route A needs --split-dir (fetch-split first)")
        check_split_dir(split_dir)
        for k in ("signer_map", "exclude_signers", "exclude_prompt_hashes", "heldout_persons"):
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
    shas = check_split_dir(split_dir) if d.get("route") == "A" else {}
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


def substring_distance(term: str, reading: str) -> int:
    """Minimum edit distance between ``term`` and any substring of ``reading`` (free start and end in the reading)."""
    n, m = len(term), len(reading)
    prev = np.zeros(m + 1, dtype=np.int64)              # row 0: empty term matches anywhere at cost 0
    for i in range(1, n + 1):
        cur = np.empty(m + 1, dtype=np.int64)
        cur[0] = i
        for j in range(1, m + 1):
            cur[j] = min(prev[j - 1] + (term[i - 1] != reading[j - 1]), prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    return int(prev.min())


def term_errors(terms, reading: str) -> tuple[int, int]:
    """(errors, letters) of a sentence's terms of 2+ letters against its reading."""
    r = letters_only(reading)
    errs = n = 0
    for t in terms:
        t = letters_only(t)
        if len(t) >= 2:
            errs += substring_distance(t, r)
            n += len(t)
    return errs, n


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
                false_alarm_letters_per_s=float(sum(emitted) / max(seconds, 1e-9)),
                false_alarm_sentence_share=float(np.mean([n > 0 for n in emitted])) if emitted else None,
                sentences_without_fs=len(nofs), per_interpreter=per)


def fleurs_sentences(corpus: L1.Corpus) -> list[dict]:
    out = []
    for e in corpus.entries:
        rec = corpus.shards[e.shard].index["clips"][e.clip]
        ex = rec["video_name"]                         # example_id: <split>_document_<n>_sentence_<m>_signer_<s>
        doc = ex.split("_sentence_")[0]
        terms = [t for t in rec["prompt"].split(TERM_SEP) if t]
        out.append(dict(terms=terms, seconds=rec["frames"] / rec["fps"], signer=rec["signer_id"], document=doc, id=ex))
    return out


# ---- gates ----------------------------------------------------------------------------------------------------------------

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
    g5_margin=0.15, g5_min_letters=300, extractor_gap=0.05)


def graded_letters(per_letter: dict, g: dict, route: str) -> list[str]:
    allowed = set("abcdefghijklmnopqrstuvwxyz") if route == "A" else set(ROUTE_B_LETTERS + ROUTE_B_CONDITIONAL)
    return sorted(c for c, v in per_letter.items() if c in allowed and v["count"] >= g["g2_min_count"]
                  and (v["recall"] or 0.) >= g["g2_min_recall"] and (v["precision"] or 0.) >= g["g2_min_precision"])


def gates_v2(result: dict, route: str, g: dict = GATES_V2) -> dict:
    """Pass/fail of every v2 gate from a validation result (rule section 2); a missing input fails its gate."""
    c = result.get("controls", {})
    f = result.get("fleurs") or {}
    g5 = result.get("g5") or {}
    lo = result["letters_only"]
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
        G5F=bool(f) and f.get("letters", 0) >= g["g5f_min_letters"] and f.get("hi") is not None
        and f["hi"] <= lo["hi"] + g["g5f_margin_over_g1"] and f["hi"] <= f["chance"] - g["g5f_below_chance"]
        and f["false_alarm_letters_per_s"] <= g["g5f_false_alarm_letters_per_s"]
        and f["false_alarm_sentence_share"] is not None
        and f["false_alarm_sentence_share"] <= g["g5f_false_alarm_sentence_share"]
        and all(v["term_cer"] <= v["chance"] - g["g5f_interpreter_below_chance"] for v in f["per_interpreter"].values()),
        G5=bool(g5) and g5.get("characters", 0) >= g["g5_min_letters"] and g5["hi"] <= lo["hi"] + g["g5_margin"],
        extractor_check=(result.get("extractor_check") or {}).get("gap") is not None
        and abs(result["extractor_check"]["gap"]) <= g["extractor_gap"])
    return dict(passed=passed, all_passed=all(passed.values()), graded_letters=graded, route=route)


# ---- validate -------------------------------------------------------------------------------------------------------------

def read_all(model, corpus, entries, device, control=None, stretch=1.0, seed=0) -> list[str]:
    """Readings of entries of any length (windowed beyond the model's frames)."""
    out = []
    for k, e in enumerate(entries):
        x = corpus.features(e, control=control, stretch=stretch, rng=np.random.default_rng((seed, k)) if control else None)
        out.append(greedy_from_log_probs(windowed_log_probs(model, x, device=device)) if len(x) else "")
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


def cmd_validate(args) -> int:
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    sha = declared_rule(declared_sha=args.declared_sha)
    cfg = L1.load_config(args.config)
    d = localise(cfg, Path(args.split_dir) if args.split_dir else None)
    route = d.get("route", "B")
    store = L1.r2_store()
    run_prefix = f"{RUN_PREFIX}/runs/{args.run}"
    best = json.loads(store.get(f"{run_prefix}/best.json"))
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
    unseen = [k for k in keep if FSB.prompt_hash(test[k].prompt) not in train_prompts]
    result = dict(run=args.run, route=route, rule_sha256=sha, code_digest=code_digest(), epoch=best["best_epoch"],
                  dropped=corpus.dropped, in_domain=L1.signer_bootstrap(test, refs, hyps),
                  chance_cer=L1.chance_cer(refs, hyps),
                  letters_only=L1.signer_bootstrap([test[k] for k in keep], [lo[k][0] for k in keep], [lo[k][1] for k in keep]),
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
    plan = L1.slow_plan(test, [corpus.present_frames(e) for e in test], max_frames=10 ** 9)
    sel = [k for k, _ in plan]
    hs = [read_all(model, corpus, [test[k]], args.device, stretch=s)[0] for k, s in plan]
    result["slow_rate"] = dict(clips=len(sel), cer=M.cer([refs[k] for k in sel], hs) if sel else float("inf"),
                               cer_unstretched_same_clips=M.cer([refs[k] for k in sel], [hyps[k] for k in sel]) if sel else 0.)
    hf = read_all(model, corpus, test, args.device, stretch=0.5)
    result["fast_rate"] = dict(stretch=0.5, cer=M.cer(refs, hf))
    result["word_cuts_report"] = word_cut_report(model, corpus, test, refs, hyps, args.device)
    # FLEURS-ASL-FS: every sentence, windowed; evaluation only
    fb = store.get(FLEURS_KEY)
    if hashlib.sha256(fb).hexdigest() != FLEURS_SHA256:
        raise SystemExit("ALERT the FLEURS gate set differs from its pin")
    fl = L1.Corpus([fb], {"gate"}, d, fixed_split="gate", keep_all=True)
    sentences = fleurs_sentences(fl)
    result["fleurs"] = fleurs_scores(sentences, read_all(model, fl, fl.entries, args.device))
    gb = store.get(L1.G5_KEY)
    if hashlib.sha256(gb).hexdigest() != G5_SHA256:
        raise SystemExit("ALERT the G5 set differs from its pin")
    g5 = L1.Corpus([gb], {"g5"}, d, fixed_split="g5", keep_all=True)
    g5r = [L1.letters_only(e.prompt) for e in g5.entries]
    g5h = [L1.letters_only(x) for x in read_all(model, g5, g5.entries, args.device)]
    result["g5"] = L1.cluster_bootstrap([f"{e.shard}:{e.clip}" for e in g5.entries], g5r, g5h)
    key = f"{run_prefix}/prerequisites/extractor-check.json"
    result["extractor_check"] = json.loads(store.get(key)) if store.exists(key) else None
    result["gates"] = gates_v2(result, route)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation.json").write_text(json.dumps(result, indent=1, sort_keys=True, default=str))
    L1.put_or_fail(store, f"{run_prefix}/validation/validation.json", (out / "validation.json").read_bytes())
    log(f"validate done: {len(test)} in-domain clips, {len(fl.entries)} FLEURS sentences; validation.json stored")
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
