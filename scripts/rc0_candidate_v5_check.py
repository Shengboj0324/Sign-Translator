"""RC0 candidate v5 (``rc_translate.py --config rc0-candidate-v5``): its code pins, its golden and its demo golden.

    rc0_candidate_v5_check.py pins --output configs/rc0/candidate_v5_code_pins.json [--work-dir DIR]
    rc0_candidate_v5_check.py golden --output reports/rc0_candidate_v5_golden.json
    rc0_candidate_v5_check.py golden-verify --output reports/rc0_candidate_v5_golden_verify.json [--work-dir DIR]
    rc0_candidate_v5_check.py demo --output reports/rc0_candidate_v5_demo_golden.json [--work-dir DIR]
    rc0_candidate_v5_check.py ledger [--output reports/wrist_drift_ledger_v5.json]       (only once LC_VERDICT_SHA256 is pinned)
    rc0_candidate_v5_check.py switch [--output reports/rc0_candidate_v5_switch.json]     (reads the switch from R2, as translate does)

``pins`` computes candidate v5's plan path's import closure (``rc_translate.lmiss_code_closure``, a fresh process planning
``LC_CLOSURE_TEXTS`` on candidate v5's bundle), adds lever L's frozen files (``rc_translate.LC_FROZEN``: the concept map v2.1 is
data, not imported), and pins every file's SHA-256 **as it is at the L-confirm read's declaring commit c5bf8d6** (``git show``), whose
code digest is the one the read's started markers record (``LC_CODE_DIGEST``); a file whose bytes here differ from that commit's is
refused. Then ``LC_CODE_PINS_SHA256`` in rc_translate.py is set by hand to the file's SHA-256.

``golden`` writes, from the L-confirm read's pinned stored entries list alone (no code of this entry point runs), one row per stored
sentence: its id and the SHA-256 of what the read measured for R+P+L (``rc0_candidate_v4_check.golden_hash``: words, groups,
frames, V_t frames, official frames). No text. ``golden-verify`` recomputes the rows through candidate v5's own plan path
(``plan_text`` and ``lmiss_form`` on its bundle; the texts from the read's pinned set; R2 needed) and writes, with no text, how many
match and the SHA-256 of every pinned file as it ran.

``demo`` (text only) writes, for the RC0 demo sentences (``rc0_demo.V1_PAIRS`` and ``configs/rc0/demo_set.json``, the usual 18;
L changes none of them) and six sentences written for this check (``L_DEMO``, from no data set),
candidate v4's and candidate v5's words and frames, the rows L mapped, the content words each signs, and the meaning guard's trace
(v1, the configuration's) before (v4) and after (v5). Nothing is composed or rendered, no instrument reads anything.

``ledger`` writes the wrist-drift ledger with L's row (``ledger_with_l``): the committed ledger's levers and L's change, computed as
every row is (the verdict's primary wrist means, arm − base). It runs only once the verdict is pinned, and writes a new file:
reports/wrist_drift_ledger.json is in the L-confirm read's code digest and stays as it is until that read's verdict is stored.

Read-only on R2; nothing is uploaded. Everything here except ``switch`` loads candidate v5 with ``allow_candidate``, never through
its switch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

PREFIX = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/lexical-miss-confirm"
#: the L-confirm read's stored entries list (every one of its 2,216 sentences: each form's words, groups and frames at T*)
ENTRIES = (f"{PREFIX}/inputs/entries.json", "7bc9a6cccfb2332abb5bbc7e48f0efee4d70fab33ac3f2da12682ac01a5cf65f")
GOLDEN_KIND = "rc0-candidate-v5-golden"
DEMO_KIND = "rc0-candidate-v5-demo-golden"
DEFAULT_WORK = Path(os.path.expanduser("~/.cache/sign-translator/rc"))
#: the usual 18 demo sentences hold no word L maps (every content word is already signed or a name); these six, written for this
#: check and taken from no data set, show what L does: irregular past tenses and concept-mapped nouns
L_DEMO = ("He said they made dinner.", "She told me about the conference.", "I thought the information was useful.",
          "The community shares everything.", "We bought new shoes yesterday.", "They felt tired after the meeting.")


def bundle_v5(work_dir: Path):
    import scripts.rc_translate as rc
    config, config_sha = rc.load_config(rc.CANDIDATE_V5, allow_candidate=True)
    rstore = rc.open_store("r2", work_dir)
    bundle, path = rc.ensure_bundle(argparse.Namespace(bundle=None, work_dir=work_dir, store="r2"), config, config_sha, rstore)
    return config, bundle, path, rstore


def committed_sha(rel: str, commit: str) -> str | None:
    out = subprocess.run(["git", "-C", str(ROOT), "show", f"{commit}:{rel}"], capture_output=True)
    return hashlib.sha256(out.stdout).hexdigest() if out.returncode == 0 else None


def run_pins(argv) -> int:
    p = argparse.ArgumentParser(prog="rc0_candidate_v5_check.py pins")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists (write-once)")
    import scripts.rc_translate as rc
    _, _, path, _ = bundle_v5(args.work_dir)
    closure = rc.lmiss_code_closure(path)
    files = sorted(set(closure) | set(rc.LC_FROZEN))
    here = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in files}
    there = {rel: committed_sha(rel, rc.LC_CODE_COMMIT) for rel in files}
    differ = sorted(rel for rel in files if here[rel] != there[rel])
    if differ:
        raise SystemExit(f"these files differ from {rc.LC_CODE_COMMIT} (the L-confirm read's code): {differ}")
    frozen = sorted(rel for rel, sha in rc.LC_FROZEN.items() if here[rel] != sha)
    if frozen:
        raise SystemExit(f"these files are not lever L as frozen: {frozen}")
    body = dict(commit=rc.LC_CODE_COMMIT, code_digest=rc.LC_CODE_DIGEST, closure_texts=list(rc.LC_CLOSURE_TEXTS),
                closure=len(closure), frozen=sorted(rc.LC_FROZEN), files=there,
                note="candidate v5's plan path's import closure (rc_translate.lmiss_code_closure) plus lever L's frozen files, each "
                     "file's SHA-256 at the L-confirm read's declaring commit (equal to this tree's when written)")
    raw = (json.dumps(body, indent=1, sort_keys=True) + "\n").encode()
    with open(args.output, "xb") as f:
        f.write(raw)
    print(json.dumps(dict(output=str(args.output), files=len(files), closure=len(closure), sha256=hashlib.sha256(raw).hexdigest())),
          flush=True)
    return 0


def lc_records(store=None) -> list[dict]:
    """The L-confirm read's sentences (its pinned natural set), through its own rebinding."""
    import lexical_miss_confirm_read as LMC
    import lexical_miss_read as X
    import meaning_pack_read as MPR
    LMC.check_frozen()
    with LMC.bound(), X.bound():
        return MPR.load_records(store or MPR.open_store("r2"))


def golden_payload(entries: dict, entries_pin) -> dict:
    import lexical_miss_read as X
    from rc0_candidate_v4_check import golden_hash
    if entries.get("timing") != "tstar":
        raise SystemExit("the stored entries list is not timed at T*")
    rows = []
    for s in entries["sentences"]:
        x = s["forms"][X.ARM]
        rows.append([s["id"], golden_hash(x["words"], x["groups"], x["frames"], x["vt_frames"], s["official"]["frames"])])
    return dict(kind=GOLDEN_KIND, form=X.ARM, timing="tstar", entries=dict(key=entries_pin[0], sha256=entries_pin[1]),
                sentences=len(rows), rows_sha256=hashlib.sha256(json.dumps(rows).encode()).hexdigest(), rows=rows,
                changed=sum(s["forms"][X.ARM]["words"] != s["forms"][X.BASE]["words"] for s in entries["sentences"]),
                note="ids and hashes only: the L-confirm read's measured R+P+L words, groups and frames per stored sentence")


def run_golden(argv) -> int:
    p = argparse.ArgumentParser(prog="rc0_candidate_v5_check.py golden")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists (write-once)")
    import lexical_miss_confirm_read as LMC
    import lexical_miss_read as X
    import meaning_pack_read as MPR
    with LMC.bound(), X.bound():                    # the L-confirm read's restricted store
        raw = MPR.open_store("r2").get(ENTRIES[0])
    if hashlib.sha256(raw).hexdigest() != ENTRIES[1]:
        raise SystemExit("the stored entries list is not the pinned one (ENTRIES)")
    payload = golden_payload(json.loads(raw), ENTRIES)
    from tok_probes import write_report_once
    write_report_once(args.output, payload)
    print(json.dumps(dict(output=str(args.output), sentences=payload["sentences"], changed=payload["changed"],
                          rows_sha256=payload["rows_sha256"])), flush=True)
    return 0


def recompute_golden(work_dir: Path, *, limit: int | None = None) -> tuple[list[list], int]:
    import scripts.rc_translate as rc
    from rc0_candidate_v4_check import golden_hash
    records = lc_records()[:limit]
    config, bundle, _, _ = bundle_v5(work_dir)
    out, changed = [], 0
    for r in records:
        lm = rc.lmiss_form(bundle, config, r["text"], rc.plan_text(bundle, r["text"]))
        changed += lm["changed"]
        out.append([r["id"], golden_hash(lm["words"], [None] * len(lm["words"]), lm["frames"], lm["vt_frames"], lm["official_frames"])])
    return out, changed


def run_golden_verify(argv) -> int:
    p = argparse.ArgumentParser(prog="rc0_candidate_v5_check.py golden-verify")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--golden", type=Path, default=ROOT / "reports" / "rc0_candidate_v5_golden.json")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists (write-once)")
    import scripts.rc_translate as rc
    pins = rc.lmiss_code_pins()
    code = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in pins}
    raw = args.golden.read_bytes()
    golden = json.loads(raw)
    got, changed = recompute_golden(args.work_dir)
    if code != {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in pins}:
        raise SystemExit("the code changed while the golden was recomputed")
    differ = [a[0] for a, b in zip(got, golden["rows"]) if a != b]
    same_ids = [i for i, _ in got] == [i for i, _ in golden["rows"]]
    report = dict(kind=f"{GOLDEN_KIND}-verify", passed=bool(same_ids and not differ and len(got) == len(golden["rows"])),
                  golden_sha256=hashlib.sha256(raw).hexdigest(), golden_rows_sha256=golden["rows_sha256"],
                  recomputed_rows_sha256=hashlib.sha256(json.dumps(got).encode()).hexdigest(), sentences=len(got),
                  identical=sum(a == b for a, b in zip(got, golden["rows"])), differ=differ, same_ids=same_ids, l_changed=changed,
                  code_sha256=code, code_pinned=code == pins, code_pins_sha256=rc.LC_CODE_PINS_SHA256,
                  path="rc_translate.plan_text + rc_translate.lmiss_form on candidate v5's bundle, the texts from the L-confirm "
                       "read's pinned set (lexical_miss_confirm_read bound)")
    from tok_probes import write_report_once
    write_report_once(args.output, report)
    print(json.dumps({k: report[k] for k in ("passed", "sentences", "identical", "l_changed", "code_pinned")}), flush=True)
    return 0 if report["passed"] and report["code_pinned"] else 1


def not_more_missing(before, after) -> bool:
    """Every critical item missing after (v5) was missing before (v4) too: a multiset inclusion of the items (canonical JSON)."""
    from collections import Counter
    key = lambda x: json.dumps(x, sort_keys=True)            # noqa: E731
    return not (Counter(map(key, after)) - Counter(map(key, before)))


def run_demo(argv) -> int:
    p = argparse.ArgumentParser(prog="rc0_candidate_v5_check.py demo")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists (write-once)")
    import scripts.rc_translate as rc
    import rc0_demo
    from rc0_candidate_v4_check import trace
    config, bundle, _, rstore = bundle_v5(args.work_dir)
    config4, sha4 = rc.load_config(rc.CANDIDATE_V4, allow_candidate=True)        # candidate v4 on its own bundle, not v5's
    v4, _ = rc.ensure_bundle(argparse.Namespace(bundle=None, work_dir=args.work_dir, store="r2"), config4, sha4, rstore)
    demo_set = json.loads((ROOT / "configs" / "rc0" / "demo_set.json").read_text())
    demo = [dict(id=i, text=t, source="RC0 demo (rc0_demo.V1_PAIRS)") for i, t in rc0_demo.V1_PAIRS]
    demo += [dict(id=s["id"], text=s["text"], source=f"configs/rc0/demo_set.json ({s['source']})") for s in demo_set["sentences"]]
    demo += [dict(id=f"l-{k + 1}", text=t, source="written for this check (no data set): sentences with words L maps")
             for k, t in enumerate(L_DEMO)]
    rows = []
    for d in demo:
        text = d["text"]
        plan4, plan5 = rc.plan_text(v4, text), rc.plan_text(bundle, text)
        mp = rc.mpack_form(v4, config4, text, plan4)
        lm = rc.lmiss_form(bundle, config, text, plan5)
        rows.append(dict(id=d["id"], text=text, source=d["source"],
                         v4=dict(words=plan4["entries"], frames=mp["frames"]),
                         v5=dict(words=plan5["entries"], frames=lm["frames"], mapped=lm["mapped_rows"]),
                         base_is_v4=lm["base_words"] == mp["words"] and lm["base_frames"] == mp["frames"],
                         official_frames=lm["official_frames"], l_changes=lm["changed"], content_words=lm["content_words"],
                         guard_v1=dict(before=trace(text, plan4, rc.selector_name(v4), "v1"),
                                       after=trace(text, plan5, rc.selector_name(bundle), "v1"))))
        print(json.dumps(dict(id=d["id"], v4=plan4["entries"], v5=plan5["entries"])), flush=True)
    pins = rc.lmiss_code_pins()
    code = {rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in pins}
    report = dict(kind=DEMO_KIND, sentences=len(rows), l_changed=sum(r["l_changes"] for r in rows),
                  all_bases_v4=all(r["base_is_v4"] for r in rows),
                  no_critical_lost=all(not_more_missing(r["guard_v1"]["before"]["critical_missing"],
                                                        r["guard_v1"]["after"]["critical_missing"]) for r in rows),
                  config=dict(name=config["name"], sha256=rc.canonical_sha256(config)), switched=False,
                  note="text only: words and frames of candidate v4 (its own configuration and bundle) and v5 (loaded with "
                       "allow_candidate, not through its switch); nothing composed or rendered; no instrument read", code_pinned=code == pins, rows=rows)
    from tok_probes import write_report_once
    write_report_once(args.output, report)
    print(json.dumps({k: report[k] for k in ("sentences", "l_changed", "all_bases_v4", "no_critical_lost", "code_pinned")}), flush=True)
    return 0 if report["all_bases_v4"] and report["code_pinned"] else 1


def run_switch(argv) -> int:
    """Read candidate v5's switch from R2 exactly as ``rc_translate`` does (``lmiss_switch`` on the committed candidate v5, the
    pinned verdicts and code) and write what it found: on or off, the reason, and each verdict's key and SHA-256 (no score)."""
    p = argparse.ArgumentParser(prog="rc0_candidate_v5_check.py switch")
    p.add_argument("--output", type=Path, default=ROOT / "reports" / "rc0_candidate_v5_switch.json")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists (write-once)")
    import scripts.rc_translate as rc
    config, _ = rc.load_config(rc.CANDIDATE_V5, allow_candidate=True)
    s = rc.lmiss_switch(rc.open_store("r2", args.work_dir), config, "r2")
    report = dict(kind="rc0-candidate-v5-switch", on=s["on"], reason=s["reason"], config_sha256=rc.canonical_sha256(config),
                  rc0=str(rc.CONFIG_ALIASES[rc.RC0_ALIAS].relative_to(ROOT)), lc_verdict_sha256_pinned=rc.LC_VERDICT_SHA256,
                  code_pins_sha256=rc.LC_CODE_PINS_SHA256, code_misses=rc.lmiss_code_misses(),
                  chain=[dict(key=x["key"], sha256=x["sha256"], on=x["on"]) for x in rc.switch_chain(s)],
                  plan_sha256=s["plan_sha256"])
    from tok_probes import write_report_once
    write_report_once(args.output, report)
    print(json.dumps(dict(on=report["on"], rc0=report["rc0"], chain=[(x["key"].split("/")[-2], x["on"]) for x in report["chain"]])),
          flush=True)
    return 0 if report["on"] else 1


L_LEVER = "L (lexical misses: irregular table, concept map v2.1)"


def ledger_with_l(verdicts: dict, lc_raw: bytes) -> dict:
    """The wrist-drift ledger (``wrist_guard_history.ledger``) with L's row after the adopted levers: its change per raw reading is
    the L-confirm verdict's primary wrist means, arm − base, on that read's own 2,216 captions, as every other row is computed;
    the row also records whether the side-dependent guard passed. ``verdicts``: the adopted levers' stored verdicts by key;
    ``lc_raw``: the stored L-confirm verdict, which must be ``LC_VERDICT_SHA256`` (so this runs only once it is pinned)."""
    import scripts.rc_translate as rc
    import wrist_guard_history as H
    if not rc.LC_VERDICT_SHA256 or hashlib.sha256(lc_raw).hexdigest() != rc.LC_VERDICT_SHA256:
        raise SystemExit("the L-confirm verdict is not pinned (LC_VERDICT_SHA256) or these are not its bytes")
    saved = H.ADOPTED
    try:
        H.ADOPTED = saved + ((L_LEVER, rc.LC_VERDICT_KEY, rc.LC_VERDICT_SHA256, rc.LC_DECISION),)
        out = H.ledger(dict(verdicts, **{rc.LC_VERDICT_KEY: lc_raw}))
    finally:
        H.ADOPTED = saved
    guard = (json.loads(lc_raw).get("primary") or {}).get("wrist_guard") or {}
    out["rows"][-1].update(guard_passed=guard.get("passes"), note="the side-dependent wrist non-inferiority guard decides (rule section "
                                                                  "5); W5's floor (floor_passed) is report only")
    return out


def run_ledger(argv) -> int:
    p = argparse.ArgumentParser(prog="rc0_candidate_v5_check.py ledger")
    p.add_argument("--output", type=Path, default=ROOT / "reports" / "wrist_drift_ledger_v5.json")
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists (write-once)")
    import scripts.rc_translate as rc
    import wrist_guard_history as H
    import asllrp_gloss_corpus as agc
    store = agc._store("r2")
    verdicts = {key: store.get(key) for _, key, _, _ in H.ADOPTED}
    out = ledger_with_l(verdicts, store.get(rc.LC_VERDICT_KEY))
    args.output.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(dict(cumulative=out["cumulative"], outside=out["outside_span"], l_row=out["rows"][-1]["change"])), flush=True)
    return 0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    fn = dict(pins=run_pins, golden=run_golden, **{"golden-verify": run_golden_verify}, demo=run_demo, ledger=run_ledger, switch=run_switch)
    if not argv or argv[0] not in fn:
        raise SystemExit(f"usage: rc0_candidate_v5_check.py {{{','.join(fn)}}} ...")
    return fn[argv[0]](argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
