"""Clean retrain stage 1b: checkpoint selection, the stop/go read and the verdict of the stabilised clean tokenizer T-c'
(rule: ``reports/clean_retrain_stage1b_rule.md``; report: ``reports/clean_retrain_stage1b.md``).

Stage 1's T-c (STOP, verdict ``968eaec8``) came from a stage B whose commitment-loss explosions poisoned its left-hand
codebooks, so batch padding blew it up (``reports/clean_retrain_stage1_diagnosis.md``). Stage 1b reruns stage B (d2c')
from stage 1's healthy stage-A checkpoint s8c on the same clean data with the stability guards (deferred codebook
updates, ``--skip-grad-spikes 8``, ``--skip-commitment-spikes 20``, ``--codebook-write-cap 10``), selects the checkpoint
with the best validation loss among the *healthy* ones (``clean_tok_health``), and judges it against d2 by stage 1's
conditions (unchanged limits), with every channel guard at batch 1 and batch 16, a padding-health condition, canaries
for the word/channel path and a confirming guard on ASLLRP plans val (412 clips of one signer no training set holds).

``select`` (pod): health of every validated checkpoint of the run; writes ``selection.json`` once.
``read`` (pod): the read of the selected checkpoint; writes ``read.json`` once.
``verdict`` (anywhere): ``decide`` on the read (or STOP when no checkpoint is healthy); writes ``verdict.json`` once, and
only with the code that made the read and the selection.
``--smoke`` / ``--smoke-train N``: toy selection (falls back to the best validation loss when nothing is healthy) and a
read of training clips; never a verdict.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import clean_tok_check as K  # noqa: E402  (stage 1's statistics, canary, pins helpers and limits)
import clean_tok_health as H  # noqa: E402

JOB_FILE = "runpod/fleet/clean_tok_s1b.sh"
RULE_FILE = "reports/clean_retrain_stage1b_rule.md"
PREFIX = "acquisition/2026-10-17-v1/derived/clean-retrain-s1b"
RUN = "tokens-rvq-clean-s1b-d2c"
S8C = ("training-runs/tokens-rvq-clean-s1-s8c/checkpoints/step-00022000.pt",
       "86bb44d3c692e0d998121294eeb8c5a322fa86e1f7d95ae3ad20f351d329b091")
S8C_RUN = "tokens-rvq-clean-s1-s8c"
D2_MIX = ("acquisition/2026-10-17-v1/youtube-asl-v1/round3c-mixed-v1/manifest.json",
          "004bf6596a2330ee5f840bfeef0d233174f63d0602f72465b6c28a21078d00fd")
STAGE1_READ = ("acquisition/2026-10-17-v1/derived/clean-retrain-s1/check/read.json",
               "cd492595e8b9d42cc04b63a7902431e05710198f958b14890bd533015b9af89f")
# d2c' records exactly d2's stage-B arguments (stage 1's D2C_ARGS) plus the four guards and s8c as its init
D2C1B_ARGS = dict(K.D2C_ARGS, skip_grad_spikes=8., defer_codebook_updates=True, skip_commitment_spikes=20.,
                  codebook_write_cap=10., init_key=S8C[0], init_sha256=S8C[1])
PLAN_CORPUS = "asllrp-dai2-plan-v2"
PLANS_VAL = 412
SETS = ("d20", "asllvd-text-v1", "rit-text-r6", PLAN_CORPUS)      # channel-error sets (RIT is report only)
GUARDED = {"d20": "G3", "asllvd-text-v1": "G4", PLAN_CORPUS: "G4p"}
PADDING_SETS = ("d20", "asllvd-text-v1", PLAN_CORPUS)              # condition H
PINS = ("cand_config_is_d2s", "cand_parent_config_is_s8s", "cand_release_clean", "cand_manifest",
        "cand_args_as_declared", "cand_init_is_s8c", "cand_is_selected", "cand_healthy_recheck", "recognizer_pinned",
        "stage_b_same_code", "plans_val_signer_unseen")
# ---- the declared rule (reports/clean_retrain_stage1b_rule.md): stage 1's limits, unchanged -----------------------
MARGIN_NATS, BLEU_MARGIN, WORD_MARGIN, CHANNEL_RATIO = K.MARGIN_NATS, K.BLEU_MARGIN, K.WORD_MARGIN, K.CHANNEL_RATIO
PADDING_LIMIT, BATCH_LIMIT = H.PADDING_RATIO_LIMIT, H.BATCH_RATIO_LIMIT
D2_CANARY_RELATIVE = 1e-3     # d2's batch-16 channel errors against stage 1's read, every channel, D20-free and ASLLVD
D2_CANARY_TOP5 = .98          # d2's per-word top-5 outcomes identical to stage 1's read on at least this share


# ---- selection (pure part) -----------------------------------------------------------------------------------------------

def select_from(rows: list[dict]) -> dict | None:
    """The declared selection: among checkpoints with a finite validation loss, in ascending (validation loss, step),
    the first healthy one; None when none is healthy."""
    ok = [r for r in rows if isinstance(r.get("val_loss"), (int, float)) and math.isfinite(r["val_loss"])]
    for r in sorted(ok, key=lambda r: (r["val_loss"], r["step"])):
        if r["health"]["healthy"]:
            return r
    return None


# ---- the rule (pure) ------------------------------------------------------------------------------------------------------

def _verdict(outcome, void, **kw) -> dict:
    return dict(kind="clean-tok-s1b-verdict", outcome=outcome, void=void, **kw)


def decide(read: dict | None, selection: dict, *, smoke: bool = False) -> dict:
    """The declared rule (rule section 5). Pure: the same inputs give the same verdict. STOP when the selection measured
    at least one checkpoint and none is healthy (health recomputed here from the stored measures); VOID when it measured
    none (an infrastructure failure, not a result), on a malformed read or any void condition; GO only when every
    condition passes."""
    if not smoke and (not selection.get("declared") or (read is not None and not read.get("declared_read"))):
        raise SystemExit("a smoke selection or read is never a verdict (use --smoke to exercise the rule)")
    base = dict(selection_sha256=selection.get("_sha256"))
    try:
        rows = list(selection["rows"])
        problems = [f"checkpoint {r.get('key')}: stored health differs from its measures" for r in rows
                    if H.healthy(r["measures"])["healthy"] != bool(r["health"]["healthy"])]
        chosen = select_from([dict(r, health=H.healthy(r["measures"])) for r in rows])
    except (KeyError, TypeError, ValueError) as error:
        return _verdict("VOID", [f"malformed selection: {type(error).__name__}: {error}"], conditions=None,
                        declared_read=False, **base)
    stored = selection.get("selected")
    if problems or (chosen is None) != (stored is None) or (chosen is not None and (
            chosen["key"] != stored.get("key") or chosen["sha256"] != stored.get("sha256"))):
        return _verdict("VOID", problems + ["the stored selection is not the declared selection rule"], conditions=None,
                        declared_read=False, **base)
    if not rows:
        return _verdict("VOID", ["no checkpoint with a validation loss was measured (stage B wrote none)"],
                        conditions=None, declared_read=False, **base)
    if chosen is None:
        return _verdict("STOP", [], reason="no healthy checkpoint (rule 3)", conditions=None, declared_read=False,
                        checkpoints=len(rows), **base)
    if read is None:
        return _verdict("VOID", ["a checkpoint was selected but there is no read"], conditions=None,
                        declared_read=False, **base)
    try:
        return _decide(read, selection)
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError) as error:
        return _verdict("VOID", [f"malformed read: {type(error).__name__}: {error}"], conditions=None,
                        declared_read=bool(read.get("declared_read")), read_sha256=read.get("_sha256"), **base)


def candidate_ratios(errors: dict) -> tuple[dict, list]:
    """({channel: error(rt_clean) / error(rt_d2)}, problems). A channel missing from either arm, or a d2 error that is
    not finite and positive, is a problem (void); a candidate error that is not finite is a ratio of inf (it fails)."""
    d2, clean = errors.get("rt_d2") or {}, errors.get("rt_clean") or {}
    problems = [f"channel {k} missing for one arm" for k in sorted(set(d2) ^ set(clean))]
    ratios = {}
    for k in sorted(set(d2) & set(clean)):
        a, b = float(clean[k]), float(d2[k])
        if not (math.isfinite(b) and b > 0):
            problems.append(f"channel {k}: d2 error {b}")
        else:
            ratios[k] = a / b if math.isfinite(a) else float("inf")
    if not ratios:
        problems.append("no channel errors")
    return ratios, problems


def _ratios_both(channels: dict, name: str) -> tuple[dict, list]:
    """({"b16": ratios, "b1": ratios}, problems) of one set."""
    out, problems = {}, []
    for batching in ("b16", "b1"):
        ratios, p = candidate_ratios(channels[name][batching])
        out[batching] = ratios
        problems += [f"{name} {batching} {x}" for x in p]
    return out, problems


def _decide(read: dict, selection: dict) -> dict:
    void = []
    declared = bool(read.get("declared_read"))
    sentences, words = read["sentences"], read["words"]
    n = len(sentences["signs"])
    if declared and n != K.D20_FREE_CLIPS:
        void.append(f"{n} sentences, not D20-free's {K.D20_FREE_CLIPS}")
    canary = read.get("canary") or {}
    for form, c in canary.items():
        if not c.get("reproduced"):
            void.append(f"canary {form} not reproduced ({c})")
    if declared and set(canary) != {"real", "blank", "rt_d2"}:
        void.append("canary incomplete")
    d2c = read.get("canary_d2") or {}
    if declared and not (d2c.get("channels_reproduced") is True and d2c.get("top5_reproduced") is True):
        void.append(f"d2 canary on the word/channel path not reproduced ({d2c})")
    counts = collections.Counter(words["corpora"])
    if declared and dict(counts) != K.WORD_COUNTS:
        void.append(f"word clips per corpus {dict(counts)}, not the declared {K.WORD_COUNTS}")
    if declared and read.get("plans_clips") != PLANS_VAL:
        void.append(f"{read.get('plans_clips')} plans val clips, not {PLANS_VAL}")
    lengths = {len(words["labels"]), len(words["corpora"])} | {len(words[k][f]) for k in ("top1", "top5") for f in K.WORD_FORMS}
    if len(lengths) != 1 or len({n, len(sentences["references"]), len(sentences["groups"])}
                               | {len(sentences["hypotheses"][f]) for f in K.FORMS}) != 1:
        return _verdict("VOID", void + ["fields of different lengths"], conditions=None, declared_read=declared,
                        read_sha256=read.get("_sha256"), selection_sha256=selection.get("_sha256"))
    pins = read.get("pins") or {}
    void += [f"pin {name} failed" for name in PINS if pins.get(name) is not True]
    if read.get("selection_sha256") != selection.get("_sha256"):
        void.append("the read names another selection")
    if selection["selected"].get("key") != (read.get("candidate") or {}).get("key") or \
            selection["selected"].get("sha256") != (read.get("candidate") or {}).get("sha256"):
        void.append("the read's checkpoint is not the declared selection")
    nll = {f: np.asarray(sentences["nll"][f], np.float64) for f in K.FORMS}
    if any(len(nll[f]) != n or not np.all(np.isfinite(nll[f])) for f in K.FORMS):
        return _verdict("VOID", void + ["non-finite or missing NLL"], conditions=None, declared_read=declared,
                        read_sha256=read.get("_sha256"), selection_sha256=selection.get("_sha256"))
    real_over_blank = K.mean_bounds(nll["blank"] - nll["real"])
    if declared and not real_over_blank["bootstrap"][0] > 0:
        void.append("the instrument does not read real above blank")
    primary = K.mean_bounds(nll["rt_d2"] - nll["rt_clean"])
    bleu = K.bleu_difference(sentences["hypotheses"]["rt_clean"], sentences["hypotheses"]["rt_d2"], sentences["references"])
    top5 = {f: np.asarray(words["top5"][f], bool) for f in K.WORD_FORMS}
    asllvd = np.asarray(words["corpora"]) == "asllvd-text-v1"
    word_all = K.mean_bounds(top5["rt_clean"].astype(float) - top5["rt_d2"].astype(float))
    word_asllvd = K.mean_bounds(top5["rt_clean"][asllvd].astype(float) - top5["rt_d2"][asllvd].astype(float))
    conditions = dict(
        primary_likelihood=dict(value=primary, margin=MARGIN_NATS, passed=K.primary_passed(primary)),
        bleu=dict(value=bleu, margin=BLEU_MARGIN, passed=bool(bleu["difference"] >= BLEU_MARGIN)),
        words_top5=dict(value=dict(all=word_all, asllvd=word_asllvd, top5={f: float(top5[f].mean()) for f in K.WORD_FORMS}),
                        margin=WORD_MARGIN, passed=bool(word_all["mean"] >= WORD_MARGIN and word_asllvd["mean"] >= WORD_MARGIN)))
    channels = read["channels"]
    for name, code in GUARDED.items():
        ratios, problems = _ratios_both(channels, name)
        void += problems
        passed = all(bool(r) and all(v <= CHANNEL_RATIO for v in r.values()) for r in ratios.values())
        conditions[f"channels_{code}"] = dict(value={b: {k: round(v, 4) for k, v in r.items()} for b, r in ratios.items()},
                                             limit=CHANNEL_RATIO, passed=bool(passed))
    padding = read["padding"]
    for s_ in PADDING_SETS:                  # H is calibrated only if d2 itself passes it on every judge set
        d2h = padding[s_]["rt_d2"]
        if not all(isinstance(d2h[k], (int, float)) and math.isfinite(d2h[k]) and d2h[k] <= lim
                   for k, lim in (("padding_ratio", PADDING_LIMIT), ("batch_ratio", BATCH_LIMIT))):
            void.append(f"d2 itself fails the padding-health limits on {s_} ({d2h['padding_ratio']}, {d2h['batch_ratio']}): "
                        "condition H is miscalibrated")
    health = {s: dict(padding_ratio=float(padding[s]["rt_clean"]["padding_ratio"]),
                      batch_ratio=float(padding[s]["rt_clean"]["batch_ratio"])) for s in PADDING_SETS}
    finite = all(math.isfinite(v) for h in health.values() for v in h.values())
    conditions["padding_health"] = dict(value=health, limits=dict(padding_ratio=PADDING_LIMIT, batch_ratio=BATCH_LIMIT),
                                        passed=bool(finite and all(h["padding_ratio"] <= PADDING_LIMIT
                                                                   and h["batch_ratio"] <= BATCH_LIMIT for h in health.values())))
    passed = all(c["passed"] for c in conditions.values())
    outcome = "VOID" if void else ("GO" if passed else "STOP")
    d = nll["rt_d2"] - nll["rt_clean"]
    groups = collections.defaultdict(list)
    for i, g in enumerate(sentences.get("groups") or []):
        groups[g].append(i)
        groups["v1-trained (c01+c05)" if g in K.V1_TRAINED_GROUPS else "v1-not-trained"].append(i)
    rit_ratios, _ = _ratios_both(channels, "rit-text-r6") if "rit-text-r6" in channels else ({}, [])
    return _verdict(outcome, void, conditions=conditions, declared_read=declared, read_sha256=read.get("_sha256"),
                    selection_sha256=selection.get("_sha256"), candidate=read.get("candidate"),
                    margins_over_blank={f: float(np.mean(nll["blank"] - nll[f])) for f in K.FORMS},
                    real_over_blank=real_over_blank,
                    report_only=dict(per_group={g: dict(n=len(ix), mean=float(d[ix].mean())) for g, ix in sorted(groups.items())},
                                     words_top1={f: float(np.mean(words["top1"][f])) for f in K.WORD_FORMS},
                                     words_by_corpus={c: {f: float(top5[f][np.asarray(words["corpora"]) == c].mean())
                                                          for f in K.WORD_FORMS} for c in sorted(set(words["corpora"]))},
                                     rit_channel_ratios={b: {k: round(v, 4) for k, v in r.items()} for b, r in rit_ratios.items()},
                                     padding_d2={s: {k: padding[s]["rt_d2"][k] for k in ("padding_ratio", "batch_ratio")}
                                                 for s in padding}),
                    rule=dict(margin_nats=MARGIN_NATS, bleu_margin=BLEU_MARGIN, word_margin=WORD_MARGIN,
                              channel_ratio=CHANNEL_RATIO, padding_limit=PADDING_LIMIT, batch_limit=BATCH_LIMIT,
                              d2_canary_relative=D2_CANARY_RELATIVE, d2_canary_top5=D2_CANARY_TOP5))


def d2_canary(channels_now: dict, top5_now: list, signs_now: list, corpora_now: list, stage1: dict) -> dict:
    """d2's batch-16 errors on D20-free and ASLLVD's words and its per-word top-5 against stage 1's read (same clips)."""
    worst = 0.
    for now, then in ((channels_now["d20"]["b16"]["rt_d2"], stage1["channels"]["rt_d2"]),
                      (channels_now["asllvd-text-v1"]["b16"]["rt_d2"], stage1["channels_words"]["asllvd-text-v1"]["rt_d2"])):
        if set(now) != set(then):
            return dict(channels_reproduced=False, top5_reproduced=False, problem="channel sets differ")
        worst = max([worst] + [abs(now[k] - then[k]) / abs(then[k]) for k in then if then[k]])
    same_order = stage1["words"]["signs"] == signs_now and stage1["words"]["corpora"] == corpora_now
    identical = float(np.mean([a == b for a, b in zip(top5_now, stage1["words"]["top5"]["rt_d2"])])) if same_order else 0.
    return dict(channels_reproduced=bool(worst <= D2_CANARY_RELATIVE), channels_max_relative_difference=worst,
                top5_reproduced=bool(same_order and identical >= D2_CANARY_TOP5), top5_identical=identical,
                same_word_order=same_order)


# ---- pod commands ---------------------------------------------------------------------------------------------------------

def _digest() -> str:
    from signtranslator.eval import provenance
    return provenance.code_digest(extra_files=(JOB_FILE, RULE_FILE))


def _load_checkpoint(blob: bytes):
    import torch
    from signtranslator.generation.motion_rvq import MotionRVQ, MotionRVQConfig
    saved = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
    if saved.get("kind") != "motion_rvq_tokenizer":
        raise SystemExit("not an rvq tokenizer checkpoint")
    model = MotionRVQ(MotionRVQConfig.from_dict(saved["config"]))
    model.load_state_dict(saved.get("ema") or saved["model"])
    return model.eval(), saved


def run_select(args) -> int:
    import torch
    import s2_lib as L
    from train_text_to_motion import make_store
    torch.set_num_threads(args.threads)
    H.full_float32()
    store = make_store(args.store)
    if store.exists(args.output_key):
        raise SystemExit(f"{args.output_key} exists (write-once)")
    manifest = L.load_manifest_at(store, *H.CLEAN_MIX)
    _, states = H.load_health_states(store, manifest, args.cache)
    device = torch.device(args.device)
    rows = []
    for key in sorted(k for k in store.list(f"training-runs/{args.run}/checkpoints/") if k.endswith(".pt")):
        blob = store.get(key)
        model, saved = _load_checkpoint(blob)
        validation = saved.get("validation") or {}
        row = dict(key=key, sha256=hashlib.sha256(blob).hexdigest(), step=int(saved["step"]),
                   val_loss=validation.get("val/loss"))
        if row["val_loss"] is None:
            continue                                   # no validation at this checkpoint: not a selection candidate
        measures = _measure_on(model, states, device)
        row.update(health=H.healthy(measures), measures=measures)
        rows.append(row)
        print(json.dumps(dict(step=row["step"], val_loss=row["val_loss"], health=row["health"])), flush=True)
    chosen = select_from(rows)
    fallback = False
    if chosen is None and args.smoke and rows:        # a smoke still exercises the read
        chosen, fallback = min(rows, key=lambda r: (r["val_loss"], r["step"])), True
    payload = dict(kind="clean-tok-s1b-selection", declared=not args.smoke, run=args.run, code_digest=_digest(),
                   rows=rows, selected=None if chosen is None else dict(key=chosen["key"], sha256=chosen["sha256"],
                                                                         step=chosen["step"], val_loss=chosen["val_loss"]),
                   smoke_fallback=fallback, limits=H.healthy(rows[0]["measures"])["limits"] if rows else None,
                   health_clips=len(states))
    store.put(args.output_key, json.dumps(payload, sort_keys=True).encode())
    print(json.dumps(dict(selected=payload["selected"], checkpoints=len(rows))), flush=True)
    return 0


def _measure_on(model, states, device, **kw):
    """``clean_tok_health.measure`` with the model on ``device`` (moved back to the CPU afterwards)."""
    try:
        return H.measure(model.to(device), states, **kw)
    finally:
        model.cpu()


def stage_b_code(store, selection_key: str) -> str | None:
    """The code digest the stage-B marker beside the selection recorded (the training ran on this code)."""
    key = selection_key.rsplit("/", 1)[0] + "/stage-B.json"
    return json.loads(store.get(key)).get("code_digest") if store.exists(key) else None


def plans_signer_unseen(store, eval_manifest) -> bool:
    """Plans val is one performer whose hash is on no training record, and none of whose states is a training state,
    of the clean mix, d2's mix (round3c) or the evaluation mix."""
    import s2_lib as L
    val = [r for r in eval_manifest["records"] if r.get("corpus") == PLAN_CORPUS and r.get("partition") == "val"]
    performers = {r.get("performer_sha256") for r in val}
    if len(val) != PLANS_VAL or len(performers) != 1 or None in performers:
        return False
    states = {(r.get("continuous") or {}).get("state_sha256") for r in val} - {None}
    if len(states) != PLANS_VAL:
        return False
    for manifest in (L.load_manifest_at(store, *K.CLEAN_MIX), L.load_manifest_at(store, *D2_MIX), eval_manifest):
        for r in manifest["records"]:
            if r.get("partition") == "train" and (r.get("performer_sha256") in performers
                                                  or (r.get("continuous") or {}).get("state_sha256") in states):
                return False
    return True


def cand_pins(store, selection: dict, candidate_key: str, candidate_sha: str, *, smoke: bool) -> dict:
    blob = store.get(candidate_key)
    run_name = candidate_key.split("/")[1]
    run = json.loads(store.get(f"training-runs/{run_name}/run.json"))
    parent = json.loads(store.get(f"training-runs/{S8C_RUN}/run.json"))
    parent_best = json.loads(store.get(f"training-runs/{S8C_RUN}/best.json"))
    args, parent_args = dict(run.get("args") or {}), dict(parent.get("args") or {})
    args["manifest_sha256"], parent_args["manifest_sha256"] = run.get("manifest_sha256"), parent.get("manifest_sha256")
    differ = [f"d2c':{k}" for k in K.args_as_declared(args, D2C1B_ARGS, smoke=smoke)] + \
             [f"s8c:{k}" for k in K.args_as_declared(parent_args, K.S8C_ARGS, smoke=False)]
    init = (run.get("release") or {}).get("init") or {}
    return dict(run=run_name, args_differ=differ,
                cand_sha_matches=hashlib.sha256(blob).hexdigest() == candidate_sha,
                cand_config_is_d2s=run.get("config_sha256") == K.D2_CONFIG_SHA,
                cand_parent_config_is_s8s=parent.get("config_sha256") == K.S8_CONFIG_SHA,
                cand_release_clean=bool((run.get("release") or {}).get("release_clean"))
                and bool((parent.get("release") or {}).get("release_clean")),
                cand_manifest=run.get("manifest_sha256") == K.CLEAN_MIX[1] and parent.get("manifest_sha256") == K.CLEAN_MIX[1],
                cand_args_as_declared=not differ and (smoke or run_name == RUN),
                cand_init_is_s8c=bool(args.get("init_key") == S8C[0] and args.get("init_sha256") == S8C[1]
                                      and parent_best.get("checkpoint_key") == S8C[0] and init.get("run") == S8C_RUN
                                      and hashlib.sha256(store.get(S8C[0])).hexdigest() == S8C[1]),
                cand_is_selected=bool(selection.get("selected") and selection["selected"]["key"] == candidate_key
                                      and selection["selected"]["sha256"] == candidate_sha
                                      and hashlib.sha256(blob).hexdigest() == candidate_sha))


def run_read(args) -> int:
    import torch
    import s2_lib as L
    import tok_probes as P
    import tok_v1 as T1
    from evaluate_text_to_motion import at_rate, blanked
    from signtranslator.data.layout_adapter import conform
    from signtranslator.data_engineering.corpus_manifest import ContentCache, load_sample
    from signtranslator.eval import provenance
    from tokenizer_recognisability_check import round_trip
    from train_text_to_motion import make_store
    from validate_sign_recognizer import load_model, logits_of
    torch.set_num_threads(args.threads)
    H.full_float32()
    out = Path(args.out_dir)
    if (out / "read.json").exists():
        raise SystemExit(f"{out / 'read.json'} exists (write-once)")
    store = make_store(args.store)
    if args.upload_key and store.exists(args.upload_key):
        raise SystemExit(f"{args.upload_key} exists (write-once)")
    digest = _digest()
    started = time.time()
    raw_selection = store.get(args.selection_key)
    selection = json.loads(raw_selection)
    if selection.get("code_digest") != digest:
        raise SystemExit("the selection was made by other code: refused")
    if not selection.get("selected"):
        raise SystemExit("no checkpoint was selected: nothing to read (the verdict is STOP)")
    smoke = bool(args.smoke_train)
    key, sha = selection["selected"]["key"], selection["selected"]["sha256"]
    pins = cand_pins(store, selection, key, sha, smoke=smoke)
    d2 = L.load_tokenizer(store)
    clean, _ = _load_checkpoint(store.get(key))
    if clean.config.sha256() != d2.config.sha256():
        pins["cand_config_is_d2s"] = False
    device = torch.device(args.device)
    # health re-check of the selected checkpoint on the health clips (the selection's measure, repeated here)
    cmix = L.load_manifest_at(store, *H.CLEAN_MIX)
    _, hstates = H.load_health_states(store, cmix, args.cache)
    recheck = H.healthy(_measure_on(clean, hstates, device))
    pins["cand_healthy_recheck"] = bool(recheck["healthy"])
    # sentences: stage 1's D20-free read (instrument v1) on real, blank and both round trips, with stage 1's canary
    manifest, records, declared = K.sentence_records(store, args.smoke_train)
    refs = L.load_states(store, records)
    texts, signs = [r["text"] for r in records], [r["sign"] for r in records]
    d2, clean = d2.cpu().eval(), clean.cpu().eval()
    filled = [T1.nearest_input(s, d2) for s in refs]
    forms = dict(real=refs, blank=[blanked([s])[0] for s in refs],
                 rt_d2=[P.decoded_form("round_trip", f, d2, None) for f in filled],
                 rt_clean=[P.decoded_form("round_trip", f, clean, None) for f in filled])
    reader = P.load_reader(store, args)
    candidates = np.zeros((len(texts), 1), np.int64) + np.arange(len(texts))[:, None]
    hyps, nll = {}, {}
    for name in K.FORMS:
        raw = reader.read(forms[name], texts, candidates, group=args.nll_group)
        hyps[name], nll[name] = list(raw["hypotheses"]), [round(float(x), 6) for x in np.asarray(raw["nll"])[:, 0]]
    stored_check = {}
    if declared:
        for name, (skey, ssha) in K.STORED.items():
            payload = store.get(skey)
            K.check_sha(payload, ssha, skey)
            stored = json.loads(payload)
            at = {s: i for i, s in enumerate(stored["signs"])}
            ix = [at[s] for s in signs]
            stored_check[name] = K.canary(nll[name], hyps[name], [stored["nll"][i][0] for i in ix],
                                          [stored["hypotheses"][i] for i in ix])
    instrument = reader.info
    del reader
    # words: recogniser v2 top-5 on real and both round trips (stage 1's path)
    best_v2 = json.loads(store.get(f"training-runs/{K.RECOGNIZER}/best.json"))
    pins["recognizer_pinned"] = bool(best_v2.get("checkpoint_key") == K.RECOGNIZER_CHECKPOINT[0] and hashlib.sha256(
        store.get(K.RECOGNIZER_CHECKPOINT[0])).hexdigest() == K.RECOGNIZER_CHECKPOINT[1])
    recogniser, labels, _ = load_model(store, K.RECOGNIZER, args.device)
    wrecords, wclasses = K.word_records(store, manifest, labels, args.smoke_train)
    cache = ContentCache(Path(tempfile.gettempdir()) / "sign-translator-cache", 8 * 2 ** 30)
    template = load_sample(next(r for r in manifest["records"] if r.get("corpus") == L.H2S and r.get("partition") == "train"),
                           "continuous", cache=cache, fetch=store.get)
    wreal = [at_rate(conform(load_sample(r, "continuous", cache=cache, fetch=store.get), template), K.FPS) for r in wrecords]
    wforms = dict(real=wreal, rt_d2=[round_trip(d2, d2.config.motion, s, K.FPS) for s in wreal],
                  rt_clean=[round_trip(clean, clean.config.motion, s, K.FPS) for s in wreal])
    index = {g: i for i, g in enumerate(labels)}
    y = torch.tensor([index[c] for c in wclasses])
    top1, top5 = {}, {}
    for name in K.WORD_FORMS:
        top = logits_of(recogniser, wforms[name], args.device).topk(5, 1).indices.cpu()
        top1[name] = [bool(x) for x in (top[:, 0] == y)]
        top5[name] = [bool(x) for x in (top == y[:, None]).any(1)]
    del recogniser
    # ASLLRP plans val (G4'): every clip of the held-out performer, in sign order (train clips in a smoke)
    partition = "train" if smoke else "val"
    prows = sorted((r for r in manifest["records"] if r.get("corpus") == PLAN_CORPUS and r.get("partition") == partition),
                   key=lambda r: r["sign"])
    if smoke:
        prows = prows[:args.smoke_train]
    if any(r.get("partition") in ("test", "heldout_official") for r in prows):
        raise SystemExit("a test clip reached the plans read")
    preal = [at_rate(conform(load_sample(r, "continuous", cache=cache, fetch=store.get), template), K.FPS) for r in prows]
    # channels at batch 16 (the read's order) and batch 1, the padding probe: both arms, every set
    sets = {"d20": refs, PLAN_CORPUS: preal}
    for c in K.WORD_CORPORA:
        sets[c] = [s for s, r in zip(wreal, wrecords) if r["corpus"] == c]
    channels, padding = {}, {}
    for name, states in sets.items():
        channels[name] = {"b16": {}, "b1": {}}
        padding[name] = {}
        for arm, tok in (("rt_d2", d2), ("rt_clean", clean)):
            m = _measure_on(tok, states, device)
            channels[name]["b16"][arm], channels[name]["b1"][arm] = m["batch"]["b16"], m["batch"]["b1"]
            padding[name][arm] = dict(padding_ratio=m["padding"]["padding_ratio"], batch_ratio=m["batch"]["batch_ratio"],
                                      errors=m["padding"]["errors"], zero=m["zero"], codebook=m["codebook"])
    raw1 = store.get(STAGE1_READ[0])
    K.check_sha(raw1, STAGE1_READ[1], STAGE1_READ[0])
    stage1 = json.loads(raw1)
    canary_d2, smoke_canary = {}, None
    if declared:
        canary_d2 = d2_canary(channels, top5["rt_d2"], [r["sign"] for r in wrecords], [r["corpus"] for r in wrecords],
                              stage1)
    else:                                     # a smoke still exercises the canary's channel path (d2 only)
        now = {name: {"b16": {"rt_d2": _measure_on(d2, H.judge_states(store, which, args.cache)[1], device,
                                                   pads=())["batch"]["b16"]}}
               for name, which in (("d20", "d20"), ("asllvd-text-v1", "asllvd-words"))}
        smoke_canary = d2_canary(now, stage1["words"]["top5"]["rt_d2"], stage1["words"]["signs"],
                                 stage1["words"]["corpora"], stage1)
        if not smoke_canary["channels_reproduced"]:
            raise SystemExit(f"smoke: d2's channel canary is not reproduced on this device ({smoke_canary})")
    pins["plans_val_signer_unseen"] = plans_signer_unseen(store, manifest)      # manifests only: the smoke runs it too
    pins["stage_b_same_code"] = stage_b_code(store, args.selection_key) == digest
    report = dict(
        kind="clean-tok-s1b-read", declared_read=declared and not smoke, code_digest=digest,
        environment=provenance.environment(), pins=pins, health_recheck=recheck,
        selection_key=args.selection_key, selection_sha256=hashlib.sha256(raw_selection).hexdigest(),
        candidate=dict(key=key, sha256=sha, step=selection["selected"]["step"], config_sha256=clean.config.sha256()),
        d2=dict(key=L.TOKENIZER, sha256=L.TOKENIZER_SHA), instrument=instrument, recognizer=K.RECOGNIZER,
        sentences=dict(set=list(K.D20_FREE) if declared else f"smoke:c02-train:{args.smoke_train}", signs=signs,
                       groups=[r.get("signer_component") for r in records], references=texts, hypotheses=hyps, nll=nll),
        canary=stored_check, canary_d2=canary_d2, smoke_canary_d2_channels=smoke_canary,
        words=dict(signs=[r["sign"] for r in wrecords], corpora=[r["corpus"] for r in wrecords], labels=wclasses,
                   top1=top1, top5=top5),
        plans_clips=len(prows), plans_signs=[r["sign"] for r in prows],
        channels=channels, padding=padding,
        report_only=dict(codes={n: K.code_statistics(t, filled) for n, t in (("d2", d2), ("clean", clean))}),
        seconds=round(time.time() - started, 1))
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, sort_keys=True).encode()
    (out / "read.json").write_bytes(payload)
    print(json.dumps(dict(pins=pins, canary=stored_check, canary_d2=canary_d2, seconds=report["seconds"])), flush=True)
    if args.upload_key:
        store.put(args.upload_key, payload)
    return 0


def run_verdict(args) -> int:
    from train_text_to_motion import make_store
    store = make_store(args.store)
    if args.output_key and store.exists(args.output_key):
        raise SystemExit(f"{args.output_key} exists (write-once)")
    digest = _digest()
    raw_s = store.get(args.selection_key)
    selection = json.loads(raw_s)
    selection["_sha256"] = hashlib.sha256(raw_s).hexdigest()
    if selection.get("code_digest") != digest:
        raise SystemExit("the selection was made by other code: refused")
    read = None
    if args.read_key:
        raw = store.get(args.read_key)
        read = json.loads(raw)
        read["_sha256"] = hashlib.sha256(raw).hexdigest()
        if read.get("code_digest") != digest:
            raise SystemExit(f"the read was made by code {read.get('code_digest')}, this verdict's code is {digest}: refused")
    verdict = decide(read, selection, smoke=args.smoke)
    verdict.update(read_key=args.read_key, selection_key=args.selection_key, code_digest=digest,
                   rule_file_sha256=hashlib.sha256((ROOT / RULE_FILE).read_bytes()).hexdigest()
                   if (ROOT / RULE_FILE).exists() else None)
    text = json.dumps(verdict, indent=1, sort_keys=True)
    print(text)
    if args.output_key:
        store.put(args.output_key, text.encode())
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select")
    s.add_argument("--store", default="r2")
    s.add_argument("--run", required=True)
    s.add_argument("--output-key", required=True)
    s.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "s1b-health-cache"))
    s.add_argument("--device", default="cpu")
    s.add_argument("--threads", type=int, default=8)
    s.add_argument("--smoke", action="store_true")
    r = sub.add_parser("read")
    r.add_argument("--store", default="r2")
    r.add_argument("--selection-key", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--upload-key")
    r.add_argument("--smoke-train", type=int, default=0)
    r.add_argument("--device", default="cpu")
    r.add_argument("--threads", type=int, default=8)
    r.add_argument("--nll-group", type=int, default=2)
    r.add_argument("--instrument-cache")
    r.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "s1b-health-cache"))
    v = sub.add_parser("verdict")
    v.add_argument("--store", default="r2")
    v.add_argument("--selection-key", required=True)
    v.add_argument("--read-key")
    v.add_argument("--output-key")
    v.add_argument("--smoke", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return dict(select=run_select, read=run_read, verdict=run_verdict)[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
