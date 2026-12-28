"""Does RC0 candidate v4 (``rc_translate.py --config rc0-candidate-v4``, ``rc0``) plan and compose the meaning pack read's R+P form?

    rc0_candidate_v4_check.py --output reports/rc0_candidate_v4_reproduction.json [--work-dir DIR]
    rc0_candidate_v4_check.py golden --output reports/rc0_candidate_v4_golden.json
    rc0_candidate_v4_check.py golden-verify --output reports/rc0_candidate_v4_golden_verify.json [--work-dir DIR]

``golden`` writes, from the read's pinned stored entries list alone (no code of this entry point runs), one row per stored
sentence: its id and the SHA-256 of what the read measured for R+P (words, groups, frames, V_t frames, official frames;
``golden_hash``). No text. ``recompute_golden`` gives the same rows through candidate v4's own plan path (``plan_text``,
``mpack_form``). ``golden-verify`` recomputes them (R2 needed: the texts and the bundle) and writes, with no text, how many
match and the SHA-256 of every file of ``rc_translate.MP_CODE_PINS`` as it ran. The test suite runs without R2 credentials
(tests/conftest.py removes them), so tests/test_rc0_candidate_v4.py checks the committed verification instead: it must
match the golden on every sentence and have run on exactly the code pinned now. An edit to the mapping switches candidate
v4 off at run time (``mpack_switch``), and re-pinning the code without a new verification fails that test.

Read-only on R2; nothing is uploaded. Three comparisons:

1. **Every stored sentence, text only.** The read's stored entries list (``inputs/entries.json``, pinned below: each of its 1,803
   sentences' words, groups and frames per form, at the read's base timing T*) against candidate v4's own plan and timing
   (``rc_translate.plan_text`` and ``mpack_form`` on candidate v4's bundle): R+P's words, groups, frames, V_t frames and official
   frames, and the base R's words and frames (candidate v3's form), sentence by sentence. The sentences are the read's four
   pinned OpenASL strata (``meaning_pack_read.load_records``); no instrument reads them here, nothing is composed or rendered for
   them, and the report holds their ids and counts only, never a text.
2. **The read's smoke sentences, composed bit for bit.** The read's own smoke list (``meaning_pack_read.smoke_texts``: How2Sign
   c02 train records, the first five P changes, then the first S and C changes; no evaluation sentence), pinned as its last smoke
   pod stored it, with the pod's draw-201 shard (the rendered plan's cores per form). The read's code, run here on the read's own
   resources (``meaning_pack_read.resources`` and ``stacked_read.bundle``, through the read's restricted store), must give the
   stored records (``timing_record`` at T*, ``check_timing``). ``rc_translate.main(["translate", ..., "--config",
   "rc0-candidate-v4", "--require-switch", "--no-render"])`` (the three switches read from R2) must save the same state, by
   SHA-256, as the read's ``compose_at`` with the finger filter (``compose_forms``' path for one form, the core margin and filter
   from the read's stored plan) gives for R+P from the same word clips, with the read's sample id; ``--config rc0-candidate-v3``
   the same as the read's base R. The plan's cores must be the ones the pod recorded.
3. **The RC0 demo sentences, text only.** The ten RC0 demo sentences (``rc0_demo.V1_PAIRS``) and the eight of
   ``configs/rc0/demo_set.json``: candidate v4's words and frames against the read's code, and the meaning guard's trace (v1, the
   configuration's; v2 beside it) of candidate v3's plan (before) and candidate v4's (after).

The word clips are candidate v4's (its bundle's stored best-of-16 words, which are candidate v2's and v3's; any word no cache holds is
generated on this Mac's CPU and cached, as ``rc_translate`` does): both paths get the same clips, so the check is of the construction,
not of the draw.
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

KIND = "rc0-candidate-v4-reproduction"
PREFIX = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/meaning-pack-read"
#: the read's stored entries list: every sentence of its four strata, each form's words, groups and frames at T*
ENTRIES = (f"{PREFIX}/inputs/entries.json", "58430544c4a418116ec8380450b0b14f8904330629ffe469db45bf55c2e65f53")
#: the read's smoke entries list and draw shard as its last smoke pod wrote them (every pod's smoke list is byte-identical)
SMOKE = f"{PREFIX}/smoke/20261225T230335Zp4"
SMOKE_ENTRIES = (f"{SMOKE}/entries.json", "1a8b057a829eabf290fe8528799ca69f93b5435d5619248c406abd5c4cd65d18")
SMOKE_DRAW = (f"{SMOKE}/draw201/run-draw201.json", "84349d4dd00871e1bd2dbaa607f6c244cdba7ef3427e25f1df59ff1e4f36bb72")


GOLDEN_KIND = "rc0-candidate-v4-golden"


def golden_hash(words, groups, frames, vt_frames, official_frames) -> str:
    """One sentence's R+P plan as a hash: words, groups, frames, V_t frames, official frames (canonical JSON)."""
    body = dict(words=list(words), groups=list(groups), frames=int(frames), vt_frames=int(vt_frames),
                official_frames=int(official_frames))
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def golden_payload(entries: dict) -> dict:
    """The golden of the read's stored entries list (``ENTRIES``): ``[id, golden_hash]`` per sentence, in its order."""
    import meaning_pack_read as MPR
    if entries.get("timing") != "tstar":
        raise SystemExit("the stored entries list is not timed at T*")
    rows = []
    for s in entries["sentences"]:
        x = s["forms"][MPR.ARM]
        rows.append([s["id"], golden_hash(x["words"], x["groups"], x["frames"], x["vt_frames"], s["official"]["frames"])])
    return dict(kind=GOLDEN_KIND, form=MPR.ARM, timing="tstar", entries=dict(key=ENTRIES[0], sha256=ENTRIES[1]),
                sentences=len(rows), rows_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest(), rows=rows,
                note="ids and hashes only: the read's measured R+P words, groups and frames per stored sentence (golden_hash)")


def recompute_golden(work_dir: Path, *, limit: int | None = None) -> list[list]:
    """``[id, golden_hash]`` per stored sentence through candidate v4's own plan path (``plan_text``, ``mpack_form`` on its
    bundle), the sentences' texts from the read's pinned sets (``meaning_pack_read.load_records``). Needs R2."""
    import scripts.rc_translate as rc
    import meaning_pack_read as MPR
    records = MPR.load_records(MPR.open_store("r2"))[:limit]
    config, config_sha = rc.load_config(rc.CANDIDATE_V4, allow_candidate=True)
    rstore = rc.open_store("r2", work_dir)
    bundle, _ = rc.ensure_bundle(argparse.Namespace(bundle=None, work_dir=work_dir, store="r2"), config, config_sha, rstore)
    out = []
    for r in records:
        mp = rc.mpack_form(bundle, config, r["text"], rc.plan_text(bundle, r["text"]))
        out.append([r["id"], golden_hash(mp["words"], [None] * len(mp["words"]), mp["frames"], mp["vt_frames"],
                                         mp["official_frames"])])
    return out


def run_golden(argv) -> int:
    p = argparse.ArgumentParser(prog="rc0_candidate_v4_check.py golden")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists (write-once)")
    import meaning_pack_read as MPR
    payload = golden_payload(json.loads(pinned(MPR.open_store("r2"), *ENTRIES)))
    from tok_probes import write_report_once
    write_report_once(args.output, payload)
    print(json.dumps(dict(output=str(args.output), sentences=payload["sentences"], rows_sha256=payload["rows_sha256"])), flush=True)
    return 0


def run_golden_verify(argv) -> int:
    p = argparse.ArgumentParser(prog="rc0_candidate_v4_check.py golden-verify")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--golden", type=Path, default=ROOT / "reports" / "rc0_candidate_v4_golden.json")
    p.add_argument("--work-dir", type=Path, default=Path(os.path.expanduser("~/.cache/sign-translator/rc")))
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists (write-once)")
    import scripts.rc_translate as rc
    pins = rc.mpack_code_pins()
    code = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in pins}
    raw = args.golden.read_bytes()
    golden = json.loads(raw)
    got = recompute_golden(args.work_dir)
    if code != {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in pins}:
        raise SystemExit("the code changed while the golden was recomputed")
    differ = [a[0] for a, b in zip(got, golden["rows"]) if a != b]
    same_ids = [i for i, _ in got] == [i for i, _ in golden["rows"]]
    report = dict(kind=f"{GOLDEN_KIND}-verify", passed=bool(same_ids and not differ), golden_sha256=hashlib.sha256(raw).hexdigest(),
                  golden_rows_sha256=golden["rows_sha256"], recomputed_rows_sha256=hashlib.sha256(json.dumps(got).encode()).hexdigest(),
                  sentences=len(got), identical=sum(a == b for a, b in zip(got, golden["rows"])), differ=differ, same_ids=same_ids,
                  code_sha256=code, code_pinned=code == pins, code_pins_sha256=rc.MP_CODE_PINS_SHA256, path="rc_translate.plan_text + rc_translate.mpack_form "
                  "on candidate v4's bundle, the texts from meaning_pack_read.load_records")
    from tok_probes import write_report_once
    write_report_once(args.output, report)
    print(json.dumps({k: report[k] for k in ("passed", "sentences", "identical", "code_pinned")}), flush=True)
    return 0 if report["passed"] and report["code_pinned"] else 1


def pinned(store, key: str, sha: str) -> bytes:
    raw = store.get(key)
    if hashlib.sha256(raw).hexdigest() != sha:
        raise SystemExit(f"{key} does not match its pinned SHA-256")
    return raw


def state_sha(state) -> str:
    with tempfile.TemporaryDirectory() as t:
        return state.save(Path(t) / "s.npz")


def form_view(x: dict) -> dict:
    return dict(words=list(x["words"]), groups=list(x["groups"]), frames=x["frames"], vt_frames=x["vt_frames"])


def trace(text: str, plan: dict, selector: str, version: str) -> dict:
    from signtranslator.planning import meaning_trace as mt
    tr = mt.meaning_trace(text, plan["selection"], selector=selector, version=version)
    crit = [it for it in tr["items"] if it.get("critical")]
    return dict(status=tr["guard"]["status"], summary=mt.describe(tr), critical_missing=tr["guard"]["critical_missing"],
                critical_uncertain=tr["guard"]["critical_uncertain"], conflicts=len(tr["conflicts"]),
                modality=[dict(modal=it.get("modal"), concept=it.get("concept"), state=it["state"]) for it in crit
                          if it["type"] == "modality"])


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["golden"]:
        return run_golden(argv[1:])
    if argv[:1] == ["golden-verify"]:
        return run_golden_verify(argv[1:])
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=Path(os.path.expanduser("~/.cache/sign-translator/rc")))
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists (write-once)")
    import scripts.rc_translate as rc
    import meaning_pack_read as MPR
    import rc0_demo
    import stacked_read as S
    import timing_floor_cap_read as TFC
    from signtranslator.generation.composition_v2 import finger_filter_state
    from signtranslator.pose.multichannel import MultichannelMotion

    # the read's side: its restricted store, its resources and bundle, its base timing, its stored lists and plan
    mstore = MPR.open_store("r2")
    res = MPR.resources(mstore)
    b = S.bundle(mstore, res)
    TFC.check_bundle(b)
    base = MPR.base_timing(mstore)
    read_plan = json.loads(pinned(mstore, rc.MP_PLAN_KEY, rc.MP_PLAN_SHA256))
    if base["timing"] != "tstar" or read_plan["base_timing"]["timing"] != "tstar":
        raise SystemExit("the read's base timing is not T*")
    stored_all = json.loads(pinned(mstore, *ENTRIES))
    stored = json.loads(pinned(mstore, *SMOKE_ENTRIES))
    shard = json.loads(pinned(mstore, *SMOKE_DRAW))
    if shard.get("entries_sha256") != SMOKE_ENTRIES[1]:
        raise SystemExit("the smoke draw was not read from the pinned smoke entries list")
    if stored.get("timing") != "tstar" or stored_all.get("timing") != "tstar":
        raise SystemExit("a stored entries list is not timed at T*")
    smoke = MPR.smoke_texts(res, b)
    if not [s["id"] for s in smoke] == [r["id"] for r in stored["sentences"]] == [r["id"] for r in shard["rows"]]:
        raise SystemExit("the read's smoke sentences here are not the stored smoke list's")
    records = MPR.load_records(mstore)
    if [(r["id"], r["stratum"]) for r in records] != [(s["id"], s["stratum"]) for s in stored_all["sentences"]]:
        raise SystemExit("the read's sentences here are not the stored entries list's")

    # candidate v4's side: its configuration (switched on from R2), its bundle
    config, config_sha, switch, fallback = rc.load_switched("rc0-candidate-v4", allow_candidate=False,
                                                            store_factory=lambda: rc.open_store("r2", args.work_dir),
                                                            require_switch=True)
    rstore = rc.open_store("r2", args.work_dir)
    bundle, _ = rc.ensure_bundle(argparse.Namespace(bundle=None, work_dir=args.work_dir, store="r2"), config, config_sha, rstore)
    rb, rres = rc.read_views(bundle)
    views = dict(r10=rres["r10"] == res["r10"], vocab=rres["vocab"] == res["vocab"],
                 options_A=rres["options"]["A"] == res["options"]["A"],
                 pack_options=rres["pack_options"] == res["pack_options"],
                 union=bundle["meaning_pack"]["fix_targets"] == sorted(res["union"]["fix_targets"])
                 and bundle["meaning_pack"]["fix_targets_sha256"] == res["union"]["fix_targets_sha256"] == rc.MP_UNION_SHA256,
                 plan_model=rb["plan_model"] == json.loads(json.dumps(b["plan_model"])),
                 model_sha256=rb["model"]["sha256"] == b["model"]["sha256"], duration=rb["duration"] == b["duration"],
                 fractions_entries={k: list(v) for k, v in rb["fractions"]["entries"].items()}
                 == {k: list(v) for k, v in b["fractions"]["entries"].items()},
                 fractions_all=list(rb["fractions"]["all"]) == list(b["fractions"]["all"]))

    # 1. every stored sentence, text only (ids and counts only in the report)
    differ, refused, changed, per_stratum = [], [], 0, {}
    for r, s in zip(records, stored_all["sentences"]):
        try:
            plan = rc.plan_text(bundle, r["text"])
            mp = rc.mpack_form(bundle, config, r["text"], plan)
        except SystemExit as e:
            refused.append(dict(id=r["id"], reason=str(e)[:200]))
            continue
        arm, base_form = s["forms"][MPR.ARM], s["forms"][MPR.BASE]
        same = (mp["words"] == arm["words"] and all(g is None for g in arm["groups"]) and mp["frames"] == arm["frames"]
                and mp["vt_frames"] == arm["vt_frames"] and mp["official_frames"] == s["official"]["frames"]
                and mp["base_words"] == base_form["words"] and mp["base_frames"] == base_form["frames"]
                and mp["changed"] == (arm["words"] != base_form["words"]) and plan["entries"] == arm["words"])
        if not same:
            differ.append(r["id"])
        changed += mp["changed"]
        k = per_stratum.setdefault(r["stratum"], dict(sentences=0, identical=0, p_changed=0))
        k["sentences"] += 1
        k["identical"] += same
        k["p_changed"] += mp["changed"]
    stored_check = dict(entries=dict(key=ENTRIES[0], sha256=ENTRIES[1]), sentences=len(records), identical=len(records) - len(differ) - len(refused),
                        differ=differ, refused=refused, p_changed=changed, per_stratum=per_stratum)
    print(json.dumps(dict(stored=dict(sentences=len(records), differ=len(differ), refused=len(refused), p_changed=changed))), flush=True)

    # 2. the read's smoke sentences, composed both ways
    margin = float(read_plan["base_options"][read_plan["base_options"].index("--core-margin") + 1])
    hz, order = read_plan["finger"]
    rows = []
    for k, (s, w, pod) in enumerate(zip(smoke, stored["sentences"], shard["rows"])):
        text = s["text"]
        rec = MPR.timing_record(text, res, b, "tstar")
        here = {f: form_view(rec["forms"][f]) for f in MPR.FORMS}
        want = {f: form_view(w["forms"][f]) for f in MPR.FORMS}
        plan = rc.plan_text(bundle, text)
        mp = rc.mpack_form(bundle, config, text, plan)
        sid = f"round15-eval-{S.VARIANT}@predicted:0"
        words = sorted(set(rec["forms"][MPR.ARM]["words"]) | set(rec["forms"][MPR.BASE]["words"]))
        states, sources = rc.resolve_words(words, bundle, config, rstore, args.work_dir, missing="generate", device="cpu",
                                           log=lambda m: print(m, file=sys.stderr, flush=True))
        out = {}
        for name, form in (("rc0-candidate-v4", MPR.ARM), ("rc0-candidate-v3", MPR.BASE)):
            x = rec["forms"][form]
            theirs, fp = MPR.compose_at(b, res, states, x["words"], x["groups"], x["frames"], margin=margin, sample_id=sid)
            theirs = finger_filter_state(theirs, hz, order=order)
            path = args.work_dir / "v4-check" / f"{k}-{name}.state.npz"
            for q in (path, path.with_suffix(".json"), path.with_suffix(".meaning_trace.json")):
                q.unlink(missing_ok=True)
            rc.main(["translate", text, "--config", name, "--no-render", "--state-out", str(path), "--sample-id", sid,
                     "--work-dir", str(args.work_dir), "--store", "r2", "--missing", "generate", "--require-switch"])
            r = json.loads(path.with_suffix(".json").read_text())
            mine = MultichannelMotion.load(path, expected_sha256=r["state"]["sha256"])
            out[form] = dict(config=name, form_line=r["form"], state_sha256=r["state"]["sha256"], read_state_sha256=state_sha(theirs),
                             frames=len(mine.timestamps), read_frames=len(theirs.timestamps), plan_cores=r["plan"]["cores"],
                             read_plan_cores=fp["cores"], pod_cores=pod["forms"][form]["cores"], words=r["selection"]["entries"],
                             meaning_guard=r["meaning_guard"]["summary"])
            out[form]["identical"] = out[form]["state_sha256"] == out[form]["read_state_sha256"]
            for q in (path, path.with_suffix(".json"), path.with_suffix(".meaning_trace.json")):
                q.unlink(missing_ok=True)
        row = dict(id=s["id"], source="read smoke (How2Sign c02 train)", read_check_timing=MPR.check_timing(rec),
                   read_code_equals_stored_record=here == want and rec["official"]["frames"] == w["official"]["frames"],
                   rc_equals_read=dict(words=mp["words"], frames=mp["frames"], vt=mp["vt_frames"], base_words=mp["base_words"],
                                       base_frames=mp["base_frames"])
                   == dict(words=here[MPR.ARM]["words"], frames=here[MPR.ARM]["frames"], vt=here[MPR.ARM]["vt_frames"],
                           base_words=here[MPR.BASE]["words"], base_frames=here[MPR.BASE]["frames"]),
                   p_changes=mp["changed"], frames=dict(official=mp["official_frames"], R=mp["base_frames"], RP=mp["frames"]),
                   mapped=[r["entry"] for r in mp["mapped_rows"]],
                   generated_here=sorted(x for x, y in sources.items() if y["source"] == "generated_here"), compose=out)
        rows.append(row)
        print(json.dumps(dict(id=s["id"], v4=out[MPR.ARM]["identical"], v3=out[MPR.BASE]["identical"], p_changes=mp["changed"],
                              frames=[mp["official_frames"], mp["base_frames"], mp["frames"]])), flush=True)

    def ok(r):
        return (not r["read_check_timing"] and r["read_code_equals_stored_record"] and r["rc_equals_read"]
                and all(x["identical"] and x["frames"] == x["read_frames"] and x["plan_cores"] == x["read_plan_cores"] == x["pod_cores"]
                        for x in r["compose"].values())
                and r["compose"][MPR.ARM]["form_line"] == "rc0-candidate-v4" and r["compose"][MPR.BASE]["form_line"] == "rc0-candidate-v3")

    # 3. the demo sentences: text only, words and frames against the read's code, the guard before (v3) and after (v4)
    v3, v3_sha = rc.load_config(rc.CANDIDATE_V3, allow_candidate=True)
    bundle3, _ = rc.ensure_bundle(argparse.Namespace(bundle=None, work_dir=args.work_dir, store="r2"), v3, v3_sha, rstore)
    demo_set = json.loads((ROOT / "configs" / "rc0" / "demo_set.json").read_text())
    demo = [dict(id=i, text=t, source="RC0 demo (rc0_demo.V1_PAIRS)") for i, t in rc0_demo.V1_PAIRS]
    demo += [dict(id=s["id"], text=s["text"], source=f"configs/rc0/demo_set.json ({s['source']})") for s in demo_set["sentences"]]
    demo_rows = []
    for d in demo:
        text = d["text"]
        rec = MPR.timing_record(text, res, b, "tstar")
        plan, plan3 = rc.plan_text(bundle, text), rc.plan_text(bundle3, text)
        mp = rc.mpack_form(bundle, config, text, plan)
        timed3 = rc.timed_form(bundle3, text, plan3)
        star3 = rc.star_form(bundle3, text, plan3, timed3)
        demo_rows.append(dict(id=d["id"], text=text, source=d["source"],
                              read_check_timing=MPR.check_timing(rec),
                              rc_equals_read=(mp["words"] == rec["forms"][MPR.ARM]["words"] and mp["frames"] == rec["forms"][MPR.ARM]["frames"]
                                              and plan3["entries"] == rec["forms"][MPR.BASE]["words"] == star3["words"]
                                              and star3["frames"] == rec["forms"][MPR.BASE]["frames"]),
                              v3=dict(words=plan3["entries"], frames=star3["frames"]),
                              v4=dict(words=plan["entries"], frames=mp["frames"], mapped=mp["mapped_rows"]),
                              official_frames=mp["official_frames"], p_changes=mp["changed"],
                              guard_v1=dict(before=trace(text, plan3, rc.selector_name(bundle3), "v1"),
                                            after=trace(text, plan, rc.selector_name(bundle), "v1")),
                              guard_v2=dict(before=trace(text, plan3, rc.selector_name(bundle3), "v2"),
                                            after=trace(text, plan, rc.selector_name(bundle), "v2"))))
        g = demo_rows[-1]["guard_v1"]
        print(json.dumps(dict(id=d["id"], v3=plan3["entries"], v4=plan["entries"], before=g["before"]["summary"],
                              after=g["after"]["summary"])), flush=True)
    covered = dict(stored_p_changed=changed > 0, smoke_p_changes=any(r["p_changes"] for r in rows),
                   demo_cannot=any("cannot" in r["v4"]["words"] and "cannot" not in r["v3"]["words"] for r in demo_rows))
    demo_ok = all(not r["read_check_timing"] and r["rc_equals_read"] for r in demo_rows)
    no_modal_lost = all(sum(m["state"] == "missing" for m in r["guard_v1"]["after"]["modality"])
                        <= sum(m["state"] == "missing" for m in r["guard_v1"]["before"]["modality"]) for r in demo_rows)
    passed = bool(rows and all(views.values()) and all(map(ok, rows)) and not differ and not refused and demo_ok and no_modal_lost
                  and all(covered.values()))
    from signtranslator.eval.provenance import code_digest
    report = dict(kind=KIND, passed=passed, covered=covered, demo_no_modal_lost=no_modal_lost, switch=switch,
                  config=dict(name=config["name"], sha256=rc.canonical_sha256(config)), base_timing=base["timing"],
                  read_plan=dict(key=rc.MP_PLAN_KEY, sha256=rc.MP_PLAN_SHA256),
                  smoke_entries=dict(key=SMOKE_ENTRIES[0], sha256=SMOKE_ENTRIES[1]),
                  smoke_draw=dict(key=SMOKE_DRAW[0], sha256=SMOKE_DRAW[1]), views_equal=views, stored_sentences=stored_check,
                  smoke_sentences=rows, demo_sentences=demo_rows, code_digest=code_digest())
    from tok_probes import write_report_once
    write_report_once(args.output, report)
    print(json.dumps(dict(output=str(args.output), passed=passed, stored=len(records), smoke=len(rows), demo=len(demo_rows),
                          covered=covered)), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
