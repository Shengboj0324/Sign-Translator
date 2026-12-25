"""Does RC0 candidate v2 (``rc_translate.py --config rc0-candidate-v2``) compose the timed vocabulary read's B+F+Vt form?

    rc0_candidate_v2_check.py --output reports/rc0_candidate_v2_reproduction.json [--count 5] [--work-dir DIR]

Read-only on R2; nothing is uploaded. On the read's own train smoke sentences (``timed_vocab_read.smoke_texts``: the first
How2Sign c02 train records where V adds a sign; no evaluation sentence), it compares, per sentence:

1. **The read's stored record.** The read's smoke entries list (pinned below, written by the read's pod) holds each smoke
   sentence's words and frames per form. The read's code, run here on the read's own resources
   (``timed_vocab_read.resources`` and ``stacked_read.bundle``, read through the read's restricted store), must give the
   same B and B+F+Vt words and frames (``timing_record``), and pass ``check_timing``.
2. **Candidate v2's words and frames.** ``rc_translate.plan_text`` and ``rc_translate.timed_form`` on candidate v2's
   bundle must give B+F+Vt's words and frames.
3. **The composed state, bit for bit.** ``rc_translate.main(["translate", ..., "--config", "rc0-candidate-v2",
   "--require-switch", "--no-render"])`` (the switch read from R2) must save the same state, by SHA-256, as the read's
   ``compose_forms`` (its finger filter from the read's stored plan) gives for B+F+Vt from the same word clips, with the
   read's sample id. The same for the official form: ``--config rc0-official`` against the read's B.

The word clips are candidate v2's (its bundle's stored best-of-16 words; any word no cache holds is generated on this
Mac's CPU and cached, as ``rc_translate`` does): both paths get the same clips, so the check is of the construction, not
of the draw.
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

KIND = "rc0-candidate-v2-reproduction"
#: the read's smoke entries list as its last smoke pod wrote it (every pod's smoke list holds the same five sentences)
SMOKE_ENTRIES = ("acquisition/2026-10-17-v1/youtube-asl-v1/round20/timed-vocab-read/smoke/20261224T014229Zp2/entries.json",
                 "ab77f15306ceee4dcf99180abf05476d1f90ea591a67f61b131ee0467c7260c1")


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
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--work-dir", type=Path, default=Path(os.path.expanduser("~/.cache/sign-translator/rc")))
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists (write-once)")
    import scripts.rc_translate as rc
    import stacked_read as S
    import timed_vocab_read as TV
    from signtranslator.pose.multichannel import MultichannelMotion

    # the read's side: its restricted store, its resources and bundle, its smoke sentences and stored record
    tstore = TV.open_store("r2")
    res = TV.resources(tstore)
    b = S.bundle(tstore, res)
    stored = json.loads(pinned(tstore, *SMOKE_ENTRIES))
    read_plan = json.loads(pinned(tstore, rc.TIMED_PLAN_KEY, rc.TIMED_PLAN_SHA256))
    smoke = TV.smoke_texts(res, b)
    if [s["id"] for s in smoke] != [r["id"] for r in stored["sentences"]]:
        raise SystemExit("the read's smoke sentences here are not the stored smoke list's")

    # candidate v2's side: its configuration (switched on from R2), its bundle
    config, config_sha, switch, fallback = rc.load_switched("rc0-candidate-v2", allow_candidate=False,
                                                            store_factory=lambda: rc.open_store("r2", args.work_dir),
                                                            require_switch=True)
    rstore = rc.open_store("r2", args.work_dir)
    bundle, _ = rc.ensure_bundle(argparse.Namespace(bundle=None, work_dir=args.work_dir, store="r2"), config, config_sha, rstore)
    rb, rres = rc.read_views(bundle)
    views = dict(r10=rres["r10"] == res["r10"], vocab=rres["vocab"] == res["vocab"],
                 options_A=rres["options"]["A"] == res["options"]["A"], plan_model=rb["plan_model"] == json.loads(json.dumps(b["plan_model"])),
                 model_sha256=rb["model"]["sha256"] == b["model"]["sha256"], duration=rb["duration"] == b["duration"],
                 fractions_entries={k: list(v) for k, v in rb["fractions"]["entries"].items()}
                 == {k: list(v) for k, v in b["fractions"]["entries"].items()})

    rows = []
    for k, (s, want) in enumerate(zip(smoke[:args.count], stored["sentences"][:args.count])):
        text = s["text"]
        rec = TV.timing_record(text, res, b)
        plan = rc.plan_text(bundle, text)
        timed = rc.timed_form(bundle, text, plan)
        sid = f"round15-eval-{S.VARIANT}@predicted:0"
        words = sorted(set(rec["forms"]["B"]["words"]) | set(rec["forms"]["B+F+Vt"]["words"]))
        states, sources = rc.resolve_words(words, bundle, config, rstore, args.work_dir, missing="generate", device="cpu",
                                           log=lambda m: print(m, file=sys.stderr, flush=True))
        forms, _ = TV.compose_forms(b, res, states, [dict(rec, text=text, stratum="changed")], read_plan, template=None)
        out = {}
        for name, form in (("rc0-candidate-v2", "B+F+Vt"), ("rc0-official", "B")):
            path = args.work_dir / "v2-check" / f"{k}-{name}.state.npz"
            for q in (path, path.with_suffix(".json")):
                q.unlink(missing_ok=True)
            rc.main(["translate", text, "--config", name, "--no-render", "--state-out", str(path), "--sample-id", sid,
                     "--work-dir", str(args.work_dir), "--store", "r2", "--missing", "generate",
                     *(["--require-switch"] if name != "rc0-official" else [])])
            r = json.loads(path.with_suffix(".json").read_text())
            mine = MultichannelMotion.load(path, expected_sha256=r["state"]["sha256"])
            theirs = forms[form][0]
            out[form] = dict(config=name, state_sha256=r["state"]["sha256"], read_state_sha256=state_sha(theirs),
                             frames=len(mine.timestamps), read_frames=len(theirs.timestamps),
                             words=r["selection"]["entries"], timed=r.get("timed_vocabulary"),
                             finger_filter=r.get("finger_filter") is not None)
            out[form]["identical"] = out[form]["state_sha256"] == out[form]["read_state_sha256"]
            for q in (path, path.with_suffix(".json"), path.with_suffix(".meaning_trace.json")):
                q.unlink(missing_ok=True)
        stored_forms = {f: dict(words=want["forms"][f]["words"], frames=want["forms"][f]["frames"]) for f in ("B", "B+F+Vt")}
        here = {f: dict(words=rec["forms"][f]["words"], frames=rec["forms"][f]["frames"]) for f in ("B", "B+F+Vt")}
        rows.append(dict(id=s["id"], words_official=len(rec["forms"]["B"]["words"]), words_v=len(timed["words"]),
                         frames_official=rec["official"]["frames"], frames_timed=timed["frames"],
                         read_code_equals_stored_record=here == stored_forms, read_check_timing=TV.check_timing(rec),
                         rc_timed_equals_read=dict(words=timed["words"], frames=timed["frames"]) == here["B+F+Vt"],
                         rc_plan_official_equals_read=rc.plan_text(dict(bundle, expansion=None), text)["entries"] == here["B"]["words"],
                         generated_here=sorted(w for w, x in sources.items() if x["source"] == "generated_here"),
                         compose=out))
        print(json.dumps(dict(id=s["id"], v2=out["B+F+Vt"]["identical"], official=out["B"]["identical"],
                              frames=[rec["official"]["frames"], timed["frames"]])), flush=True)
    ok = all(views.values()) and all(r["read_code_equals_stored_record"] and not r["read_check_timing"] and r["rc_timed_equals_read"]
                                     and r["rc_plan_official_equals_read"] and all(x["identical"] for x in r["compose"].values())
                                     for r in rows)
    report = dict(kind=KIND, passed=bool(ok and rows), switch=switch, config=dict(name=config["name"], sha256=rc.canonical_sha256(config)),
                  smoke_entries=dict(key=SMOKE_ENTRIES[0], sha256=SMOKE_ENTRIES[1]),
                  read_plan=dict(key=rc.TIMED_PLAN_KEY, sha256=rc.TIMED_PLAN_SHA256), views_equal=views, sentences=rows,
                  code_digest=__import__("signtranslator.eval.provenance", fromlist=["code_digest"]).code_digest())
    from tok_probes import write_report_once
    write_report_once(args.output, report)
    print(json.dumps(dict(output=str(args.output), passed=report["passed"], sentences=len(rows))), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
