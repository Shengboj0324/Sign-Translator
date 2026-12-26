"""Does RC0 candidate v3 (``rc_translate.py --config rc0-candidate-v3``, ``rc0``) compose the timing floor and cap read's B+F+Vt* form?

    rc0_candidate_v3_check.py --output reports/rc0_candidate_v3_reproduction.json [--work-dir DIR]

Read-only on R2; nothing is uploaded. On the read's own train smoke sentences (``timing_floor_cap_read.smoke_texts``: the first
five How2Sign c02 train records where T* changes the frames, then the first where the cap binds and the first single-sign one;
no evaluation sentence), and on two sentences of the RC0 demo (``EXTRA``: "tree", a single sign floored at its whole core, and
"Here's another one.", the over-expansion I053 the cap was made for), it compares, per sentence:

1. **The read's stored record** (smoke sentences only). The read's smoke entries list (pinned below, written by the read's
   pod) holds each smoke sentence's words, cores and frames per form. The read's code, run here on the read's own resources
   (``timing_floor_cap_read.resources`` and ``stacked_read.bundle``, through the read's restricted store), must give the same
   (``timing_record``) and pass ``check_timing``; the rendered plan's cores the pod recorded for B+F+Vt* (its smoke
   ``run-draw201.json``, pinned) must be the ones candidate v3 records.
2. **Candidate v3's words and frames.** ``rc_translate.plan_text``, ``timed_form`` and ``star_form`` on candidate v3's bundle
   must give B+F+Vt's and B+F+Vt*'s words and frames.
3. **The composed state, bit for bit.** ``rc_translate.main(["translate", ..., "--config", "rc0-candidate-v3",
   "--require-switch", "--no-render"])`` (both switches read from R2) must save the same state, by SHA-256, as the read's
   ``compose_forms`` (its finger filter and core margin from the read's stored plan) gives for B+F+Vt* from the same word clips,
   with the read's sample id; and ``--config rc0-candidate-v2`` the same as the read's B+F+Vt.

The word clips are candidate v3's (its bundle's stored best-of-16 words, which are candidate v2's; any word no cache holds is
generated on this Mac's CPU and cached, as ``rc_translate`` does): both paths get the same clips, so the check is of the
construction, not of the draw.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

KIND = "rc0-candidate-v3-reproduction"
#: the read's smoke entries list and draw shard as its last smoke pod wrote them (every pod's smoke list is byte-identical)
SMOKE = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/timing-floor-cap-read/smoke/20261225T110830Zp2"
SMOKE_ENTRIES = (f"{SMOKE}/entries.json", "cec0bf75bb876cbf50ab1f97742d0d25c52490cec1682b92f219c9e2fd4067ec")
SMOKE_DRAW = (f"{SMOKE}/draw201/run-draw201.json", "4aeb53de52b28752959918f1b2589ec9a9fdfd175b220cedafaa9a595837cf00")
#: RC0 demo sentences checked against the read's code only (no stored record holds them)
EXTRA = (("demo-tree", "tree"), ("demo-another", "Here's another one."))


def pinned(store, key: str, sha: str) -> bytes:
    raw = store.get(key)
    if hashlib.sha256(raw).hexdigest() != sha:
        raise SystemExit(f"{key} does not match its pinned SHA-256")
    return raw


def state_sha(state) -> str:
    with tempfile.TemporaryDirectory() as t:
        return state.save(Path(t) / "s.npz")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=Path(os.path.expanduser("~/.cache/sign-translator/rc")))
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists (write-once)")
    import scripts.rc_translate as rc
    import stacked_read as S
    import timing_floor_cap_read as TFC
    from signtranslator.pose.multichannel import MultichannelMotion

    # the read's side: its restricted store, its resources and bundle, its smoke sentences and stored records
    tstore = TFC.open_store("r2")
    res = TFC.resources(tstore)
    b = S.bundle(tstore, res)
    TFC.check_bundle(b)
    stored = json.loads(pinned(tstore, *SMOKE_ENTRIES))
    shard_raw = pinned(tstore, *SMOKE_DRAW)
    shard = json.loads(shard_raw)
    read_plan = json.loads(pinned(tstore, rc.TSTAR_PLAN_KEY, rc.TSTAR_PLAN_SHA256))
    if shard.get("entries_sha256") != SMOKE_ENTRIES[1]:
        raise SystemExit("the smoke draw was not read from the pinned smoke entries list")
    smoke = TFC.smoke_texts(res, b)
    if not [s["id"] for s in smoke] == [r["id"] for r in stored["sentences"]] == [r["id"] for r in shard["rows"]]:
        raise SystemExit("the read's smoke sentences here are not the stored smoke list's")

    # candidate v3's side: its configuration (switched on from R2), its bundle
    config, config_sha, switch, fallback = rc.load_switched("rc0-candidate-v3", allow_candidate=False,
                                                            store_factory=lambda: rc.open_store("r2", args.work_dir),
                                                            require_switch=True)
    rstore = rc.open_store("r2", args.work_dir)
    bundle, _ = rc.ensure_bundle(argparse.Namespace(bundle=None, work_dir=args.work_dir, store="r2"), config, config_sha, rstore)
    rb, rres = rc.read_views(bundle)
    views = dict(r10=rres["r10"] == res["r10"], vocab=rres["vocab"] == res["vocab"],
                 options_A=rres["options"]["A"] == res["options"]["A"], plan_model=rb["plan_model"] == json.loads(json.dumps(b["plan_model"])),
                 model_sha256=rb["model"]["sha256"] == b["model"]["sha256"], duration=rb["duration"] == b["duration"],
                 fractions_entries={k: list(v) for k, v in rb["fractions"]["entries"].items()}
                 == {k: list(v) for k, v in b["fractions"]["entries"].items()},
                 fractions_all=list(rb["fractions"]["all"]) == list(b["fractions"]["all"]))

    sentences = [dict(s, source="read smoke", stored=w, pod=r) for s, w, r in zip(smoke, stored["sentences"], shard["rows"])]
    sentences += [dict(id=i, text=t, source="RC0 demo", stored=None, pod=None) for i, t in EXTRA]
    rows = []
    for k, s in enumerate(sentences):
        text = s["text"]
        rec = TFC.timing_record(text, res, b)
        plan = rc.plan_text(bundle, text)
        timed = rc.timed_form(bundle, text, plan)
        star = rc.star_form(bundle, text, plan, timed)
        sid = f"round15-eval-{S.VARIANT}@predicted:0"
        words = sorted(set(rec["official"]["words"]) | set(rec["words"]))
        states, sources = rc.resolve_words(words, bundle, config, rstore, args.work_dir, missing="generate", device="cpu",
                                           log=lambda m: print(m, file=sys.stderr, flush=True))
        forms, frecs = TFC.compose_forms(b, res, states, [dict(rec, text=text, stratum="changed")], read_plan, template=None)
        out = {}
        for name, form in (("rc0-candidate-v3", TFC.ARM), ("rc0-candidate-v2", TFC.BASE)):
            path = args.work_dir / "v3-check" / f"{k}-{name}.state.npz"
            for q in (path, path.with_suffix(".json"), path.with_suffix(".meaning_trace.json")):
                q.unlink(missing_ok=True)
            rc.main(["translate", text, "--config", name, "--no-render", "--state-out", str(path), "--sample-id", sid,
                     "--work-dir", str(args.work_dir), "--store", "r2", "--missing", "generate", "--require-switch"])
            r = json.loads(path.with_suffix(".json").read_text())
            mine = MultichannelMotion.load(path, expected_sha256=r["state"]["sha256"])
            theirs = forms[form][0]
            out[form] = dict(config=name, form_line=r["form"], state_sha256=r["state"]["sha256"],
                             read_state_sha256=state_sha(theirs), frames=len(mine.timestamps), read_frames=len(theirs.timestamps),
                             plan_cores=r["plan"]["cores"], read_plan_cores=frecs[form][0]["cores"], words=r["selection"]["entries"],
                             tstar=r.get("timing_floor_cap"), finger_filter=r.get("finger_filter") is not None)
            out[form]["identical"] = out[form]["state_sha256"] == out[form]["read_state_sha256"]
            for q in (path, path.with_suffix(".json"), path.with_suffix(".meaning_trace.json")):
                q.unlink(missing_ok=True)
        here = dict(words=rec["words"], cores=rec["cores"], frames=rec["frames"], official_frames=rec["official"]["frames"])
        row = dict(id=s["id"], text=text if s["source"] == "RC0 demo" else None, source=s["source"],
                   words=len(rec["words"]), frames_official=rec["official"]["frames"], frames=rec["frames"],
                   cap_binds=TFC.cap_binds(rec), single_sign=len(rec["words"]) == 1, star_changes=TFC.star_changes(rec),
                   read_check_timing=TFC.check_timing(rec),
                   rc_star_equals_read=dict(words=star["words"], frames=star["frames"], vt=star["vt_frames"])
                   == dict(words=rec["words"], frames=rec["frames"][TFC.ARM], vt=rec["frames"][TFC.BASE]),
                   rc_plan_official_equals_read=rc.plan_text(dict(bundle, expansion=None), text)["entries"] == rec["official"]["words"],
                   generated_here=sorted(w for w, x in sources.items() if x["source"] == "generated_here"), compose=out)
        if s["stored"] is not None:
            w = s["stored"]
            row["read_code_equals_stored_record"] = here == dict(words=w["words"], cores=w["cores"], frames=w["frames"],
                                                                 official_frames=w["official"]["frames"])
            row["plan_cores_equal_pod"] = out[TFC.ARM]["plan_cores"] == s["pod"]["forms"][TFC.ARM]["cores"] \
                and out[TFC.BASE]["plan_cores"] == s["pod"]["forms"][TFC.BASE]["cores"]
        rows.append(row)
        print(json.dumps(dict(id=s["id"], v3=out[TFC.ARM]["identical"], v2=out[TFC.BASE]["identical"],
                              frames=[rec["official"]["frames"], rec["frames"][TFC.BASE], rec["frames"][TFC.ARM]])), flush=True)

    def ok(r):
        return (not r["read_check_timing"] and r["rc_star_equals_read"] and r["rc_plan_official_equals_read"]
                and r.get("read_code_equals_stored_record", True) and r.get("plan_cores_equal_pod", True)
                and all(x["identical"] and x["frames"] == x["read_frames"] and x["plan_cores"] == x["read_plan_cores"]
                        for x in r["compose"].values())
                and r["compose"][TFC.ARM]["form_line"] == "rc0-candidate-v3" and r["compose"][TFC.BASE]["form_line"] == "rc0-candidate-v2")
    covered = dict(cap_binds=any(r["cap_binds"] for r in rows), single_sign=any(r["single_sign"] and r["star_changes"] for r in rows),
                   tree_25=any(r["id"] == "demo-tree" and r["frames"][TFC.ARM] == 25 for r in rows))
    report = dict(kind=KIND, passed=bool(rows and all(views.values()) and all(map(ok, rows)) and all(covered.values())),
                  covered=covered, switch=switch, config=dict(name=config["name"], sha256=rc.canonical_sha256(config)),
                  smoke_entries=dict(key=SMOKE_ENTRIES[0], sha256=SMOKE_ENTRIES[1]),
                  smoke_draw=dict(key=SMOKE_DRAW[0], sha256=SMOKE_DRAW[1]),
                  read_plan=dict(key=rc.TSTAR_PLAN_KEY, sha256=rc.TSTAR_PLAN_SHA256), views_equal=views, sentences=rows,
                  code_digest=__import__("signtranslator.eval.provenance", fromlist=["code_digest"]).code_digest())
    from tok_probes import write_report_once
    write_report_once(args.output, report)
    print(json.dumps(dict(output=str(args.output), passed=report["passed"], sentences=len(rows), covered=covered)), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
