"""Source mutants of the DailyMoth train filter (reports/dm70_train_filter_review.md). Not collected by pytest (no ``test_`` prefix).

Each mutant replaces one exact snippet in ``scripts/build_dm70_train_filtered.py``, ``signtranslator/data/dailymoth.py`` or
``scripts/dm70_train_caption_drops.py``, runs ``tests/test_dm70_train_filter_review.py`` and ``tests/test_dailymoth_training_use.py``
without tests still marked xfail (none after the fix), and restores the file. A mutant is killed when that run fails. M01-M28 are the
review's (snippets moved to the fixed code); M29-M65 cover the fix. Run from the repository root:

    python tests/mutants_dm70_train_filter.py            # prints one line per mutant and the survivors
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD, DM = "scripts/build_dm70_train_filtered.py", "signtranslator/data/dailymoth.py"
PLAN = "scripts/dm70_train_caption_drops.py"

MUTANTS = [
    ("M01 write every clip (allowed-name filter removed)", BUILD, "                if name not in allowed:\n                    continue",
     "                pass"),
    ("M02 per-clip assert_training_safe removed", BUILD, "                D.assert_training_safe([name])\n                objects.append",
     "                objects.append"),
    ("M03 allowed = every train clip", BUILD, "allowed = {c.name for c in kept}", "allowed = {c.name for c in split['train']}"),
    ("M04 M03 + both clip asserts removed", BUILD, None, None),
    ("M05 raw refusal ignored", BUILD, "                if bad or not ok:", "                if False:"),
    ("M06 M05 + raw assert removed", BUILD, None, None),
    ("M07 frozen eval-set comparison removed", BUILD, "    if eval_eps != D.eval_set():", "    if False:"),
    ("M08 missing-clip check removed", BUILD, "    if stored_clips != allowed:", "    if False:"),
    ("M09 raw count check removed", BUILD, "    if expected_raw is not None and len(raw_objects) != expected_raw:", "    if False:"),
    ("M10 train_allowed rows unfiltered", BUILD, "if line.strip() and line.split(\"\\t\")[0] in allowed]",
     "if line.strip()]"),
    ("M11 srt rows unfiltered", BUILD, "if line.strip() and line.split(\"\\t\")[0] in kept_eps]", "if line.strip()]"),
    ("M12 write_once overwrites", BUILD, "        if hashlib.sha256(store.get(key)).hexdigest() != digest:", "        if False:"),
    ("M13 safe() allows '..'", BUILD, "    if name.startswith(\"/\") or p.is_absolute() or \"..\" in p.parts:", "    if False:"),
    ("M14 symlinks followed", BUILD,
     "                if not m.isreg():\n                    continue\n                name = safe(m.name)\n                if name in seen:",
     "                if not (m.isreg() or m.issym()):\n                    continue\n                name = safe(m.name)\n                if name in seen:"),
    ("M15 raw objects missing from MANIFEST", BUILD, "objects=sorted(objects + raw_objects,", "objects=sorted(objects,"),
    ("M16 MANIFEST written with no count check (expected ignored)", BUILD,
     "    elif any(summary[k] != v for k, v in expected.items()):", "    elif False:"),
    ("M17 day- and week-level block removed (_blocked)", DM,
     "    return episode in episodes or day_key(episode) in days or week_key(episode) in weeks", "    return episode in episodes"),
    ("M18 day- and week-level block removed (training_clips)", DM,
     "kept = [c for c in train if c.episode not in eps and day_key(c.episode) not in days and week_key(c.episode) not in weeks]",
     "kept = [c for c in train if c.episode not in eps]"),
    ("M19 M17 + M18", DM, None, None),
    ("M20 clip parser keeps the file suffix", DM, "        if ep.endswith(suffix):\n            ep = ep[: -len(suffix)]\n    if not DAY.match(ep):",
     "        pass\n    if not DAY.match(ep):"),
    ("M21 eval_set SHA check removed", DM, "    if digest != EVAL_EPISODES_SHA256 or len(set(eps)) != EXPECTED[\"eval_episodes\"]:",
     "    if False:"),
    ("M22 guard_key mirror check removed", DM,
     "    if any(low.startswith(p.lower()) for p in MIRROR_PREFIXES) or any(n in low or n in raw_low for n in MIRROR_NAMES):",
     "    if False:"),
    ("M23 caption check: reverse direction removed", DM, "                why = F.NearIndex([q[i]]).match(e)", "                why = None"),
    ("M24 caption check: forward direction removed", DM, "            why = index.match(t) if t else None", "            why = None"),
    ("M25 caption pin check removed", DM, "        if raw is None or hashlib.sha256(raw).hexdigest() != digest:", "        if raw is None:"),
    ("M26 raw parser accepts anything", DM, "    if not DAY.fullmatch(stem.split(\"_\", 1)[0]):", "    if False:"),
    ("M27 srt blocked-episode post-check removed", BUILD, "    if any(D.blocked_episode(line.split(\"\\t\")[0]) for line in srt_rows):",
     "    if False:"),
    ("M28 LICENCE not written", BUILD, "    lic = write_once(store, f\"{OUT}/LICENCE.txt\", LICENCE.encode())",
     "    lic = dict(key=f\"{OUT}/LICENCE.txt\")"),
    # ---- the fix (branch dm70-train-filter-fix) ----
    ("M29 caption check: protected copies ignored", DM, "        sources[\"protected\"] = [tuple(t) for t in texts]", "        pass"),
    ("M30 drop-list SHA-256 not checked", BUILD, "    if sha256 == \"PENDING\" or hashlib.sha256(raw).hexdigest() != sha256:",
     "    if False:"),
    ("M31 drop list not bound to this build's inputs", BUILD, "    if bad:\n        raise SystemExit(f\"ALERT the caption drop list",
     "    if False:\n        raise SystemExit(f\"ALERT the caption drop list"),
    ("M32 dropped clips still written", BUILD, "    allowed = rows[\"allowed\"] - drop[\"clips\"]\n    train_rows",
     "    allowed = rows[\"allowed\"]\n    train_rows"),
    ("M33 dropped train.tsv rows kept", BUILD,
     "    train_rows = [r for r in rows[\"train_rows\"] if r.split(\"\\t\")[0] not in drop[\"clips\"]]",
     "    train_rows = list(rows[\"train_rows\"])"),
    ("M34 dropped SRT rows kept", BUILD, "    srt_rows = [r for r in rows[\"srt_rows\"] if srt_id(r) not in drop[\"srt\"]]\n    written",
     "    srt_rows = list(rows[\"srt_rows\"])\n    written"),
    ("M35 expected drop count ignored", BUILD,
     "    if got_drops != (EXPECTED_CAPTION_DROPS if expected_drops is None else expected_drops):", "    if False:"),
    ("M36 expected written count ignored", BUILD, "    if written != want_written:", "    if False:"),
    ("M37 N4 runtime post-check of the rows removed", BUILD, "    D.assert_names_training_safe(train_names)", "    pass"),
    ("M38 rows == allowed check removed", BUILD, "    if sorted(train_names) != sorted(allowed):", "    if False:"),
    ("M39 clips archive SHA-256 not checked", BUILD, "        check_stream(\"unblurred_clips.tar.gz\", h, archives)", "        pass"),
    ("M40 raw archive SHA-256 not checked", BUILD, "        check_stream(\"raw_videos.tar.gz\", h, archives)", "        pass"),
    ("M41 manifests archive SHA-256 not checked", BUILD, "    if sha != archives[\"manifests.tar.gz\"][\"sha256\"]:", "    if False:"),
    ("M42 mirror MANIFEST pin not checked", BUILD, "    if hashlib.sha256(raw).hexdigest() != pin[1]:", "    if False:"),
    ("M43 duplicate clip members allowed", BUILD, "                if name in seen:", "                if False:"),
    ("M44 duplicate raw episodes allowed", BUILD, "                    if ep in seen_eps:", "                    if False:"),
    ("M45 declared week exclusion not checked", BUILD,
     "    if tuple(summary[\"week_excluded_episodes\"]) != tuple(D.WEEK_EXCLUDED_EPISODES):", "    if False:"),
    ("M46 kept-day invariant not checked", BUILD, "    if late:", "    if False:"),
    ("M47 kept raw episodes vs SRT episodes not checked", BUILD, "    if kept_eps != rows[\"srt_episodes\"]:", "    if False:"),
    ("M48 week-level block removed (_blocked: day check stays)", DM,
     "    return episode in episodes or day_key(episode) in days or week_key(episode) in weeks",
     "    return episode in episodes or day_key(episode) in days"),
    ("M49 week-level block removed (training_clips: day check stays)", DM,
     "kept = [c for c in train if c.episode not in eps and day_key(c.episode) not in days and week_key(c.episode) not in weeks]",
     "kept = [c for c in train if c.episode not in eps and day_key(c.episode) not in days]"),
    ("M50 day compared as a string again (_blocked; week check stays)", DM,
     "    return episode in episodes or day_key(episode) in days or week_key(episode) in weeks",
     "    return episode in episodes or day_of(episode) in {day_of(e) for e in episodes} or week_key(episode) in weeks"),
    ("M51 guard: '..' refusal removed", DM, "    if \"..\" in k.split(\"/\"):", "    if False:"),
    ("M52 guard: mirror names anywhere not refused", DM,
     "    if any(low.startswith(p.lower()) for p in MIRROR_PREFIXES) or any(n in low or n in raw_low for n in MIRROR_NAMES):",
     "    if any(low.startswith(p.lower()) for p in MIRROR_PREFIXES):"),
    ("M53 guard: key not normalised", DM, "    k = posixpath.normpath(\"/\" + k).lstrip(\"/\")", "    pass"),
    ("M54 guard: filtered MANIFEST.json not checked", DM,
     "        if k.lower().startswith(FILTERED_PREFIX.lower()) and not getattr(self, \"filtered_checked\", False):", "        if False:"),
    ("M55 filtered MANIFEST: caption_check not required", DM,
     "    if (not isinstance(cc, dict) or cc.get(\"status\") != \"applied\" or CAPTION_DROPS_SHA256 == \"PENDING\"\n"
     "            or cc.get(\"drop_list_sha256\") != CAPTION_DROPS_SHA256):", "    if False:"),
    ("M56 filtered MANIFEST: schema not required", DM, "    if doc.get(\"schema\") != FILTERED_SCHEMA:", "    if False:"),
    ("M57 filtered MANIFEST: week exclusion not required", DM,
     "    if not isinstance(doc.get(\"week_exclusion\"), dict) or doc[\"week_exclusion\"].get(\"episodes\") != list(WEEK_EXCLUDED_EPISODES):",
     "    if False:"),
    ("M58 is_dailymoth ignores dm70", DM, "(\"dailymoth\", \"daily-moth\", \"dm70\")", "(\"dailymoth\", \"daily-moth\")"),
    ("M59 caption_check missing from MANIFEST", BUILD, "written=written, caption_check=caption_check, week_exclusion=week,",
     "written=written, week_exclusion=week,"),
    ("M60 dropped SRT ids not validated", BUILD, "    if len(set(srt)) != len(srt) or any(present.get(i) != 1 for i in srt):",
     "    if False:"),
    ("M61 dropped clips not validated", BUILD, "    if len(set(clips)) != len(clips) or not set(clips) <= rows[\"allowed\"]:",
     "    if False:"),
    ("M62 caption step skips SRT captions", PLAN, "    captions = [r[2] for r in train] + [r[3] for r in srt]",
     "    captions = [r[2] for r in train]"),
    ("M63 caption step skips the protected copies", PLAN,
     "    hits = D.caption_hits(captions, sets, protected=(protected_texts(fstore, secret), secret))",
     "    hits = D.caption_hits(captions, sets)"),
    ("M64 duplicate manifests members allowed", BUILD, "                if safe(m.name) in out:", "                if False:"),
    ("M65 impossible dates accepted", DM, "    datetime.date(y, mo, d)                                     # ValueError", "    (y, mo, d)  # "),
    ("M68 caption check: reverse direction removed", DM, "                why = F.NearIndex([q[i]]).match(e)", "                why = None"),
    ("M69 caption check: forward containment removed (Jaccard and edits stay)", DM,
     "            why = index.match(t) if t else None", "            why = index.match(t) if t else None\n            why = None if why == 'containment' else why"),
    ("M70 drop list may be written inside the repository", "scripts/dm70_train_caption_drops.py",
     "    if ROOT.resolve() == path or ROOT.resolve() in path.parents:", "    if False:"),
    ("M76 download: SHA-256 of the copy not checked", BUILD, "    if part.stat().st_size != size or got != want[\"sha256\"]:",
     "    if False:"),
    ("M77 download: resume restarts from byte 0", BUILD, "            body = opener(store, key, have)", "            body = opener(store, key, 0)"),
    ("M78 download: a short body is not noticed", BUILD, "            if part.stat().st_size < size:", "            if False:"),
    ("M79 download: an unverified local copy is reused", BUILD,
     "        if final.stat().st_size == size and sha256_file(final) == want[\"sha256\"]:", "        if True:"),
    ("M80 download: no retry limit", BUILD, "            if failures >= attempts:", "            if False:"),
    ("M81 download: free-disk check removed", BUILD, "    if shutil.disk_usage(workdir).free < size - have + FREE_MARGIN:", "    if False:"),
    ("M82 download: overlong body not refused", BUILD, "                        if have + len(chunk) > size:", "                        if False:"),
    ("M83 M76 + M39 + M40 (no SHA-256 check of the archives at all)", BUILD, None, None),
    ("M66 M09 + M47 (both raw-video completeness checks removed)", BUILD, None, None),
    ("M67 M37 + M38 + M10 (train rows unfiltered, both row checks removed)", BUILD, None, None),
]
COMBOS = {"M04": ["M02", "M03"], "M06": ["M05"], "M19": ["M17", "M18"], "M66": ["M09", "M47"], "M83": ["M76", "M39", "M40"], "M67": ["M37", "M38", "M10"]}
EXTRA = {"M04": [(BUILD, "    D.assert_training_safe(sorted(allowed))\n", "")],
         "M06": [(BUILD, "                D.assert_training_safe([name])\n                raw_objects.append", "                raw_objects.append")]}


def edits(mid: str) -> list[tuple[str, str, str]]:
    by = {m[0][:3]: m for m in MUTANTS}
    if mid in COMBOS:
        out = [(by[c][1], by[c][2], by[c][3]) for c in COMBOS[mid]]
        return out + EXTRA.get(mid, [])
    _, f, old, new = by[mid]
    return [(f, old, new)]


def run_one(mid: str) -> str:
    originals = {}
    try:
        for f, old, new in edits(mid):
            p = ROOT / f
            text = originals.setdefault(f, p.read_text()) if f not in originals else p.read_text()
            if text.count(old) != 1:
                return f"INVALID ({f}: snippet found {text.count(old)} times)"
            p.write_text(text.replace(old, new))
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "-W", "error", "-m", "not xfail",
                            "tests/test_dm70_train_filter_review.py", "tests/test_dailymoth_training_use.py"],
                           cwd=ROOT, capture_output=True, text=True, timeout=900)
        if r.returncode == 0:
            return "SURVIVED"
        first = next((ln for ln in r.stdout.splitlines() if ln.startswith("FAILED")), "failed")
        return "killed by " + first.replace("FAILED ", "").split(" - ")[0]
    finally:
        for f, text in originals.items():
            (ROOT / f).write_text(text)


def main() -> int:
    survivors = []
    for m in MUTANTS:
        mid = m[0][:3]
        res = run_one(mid)
        print(f"{m[0]}: {res}", flush=True)
        if not res.startswith("killed"):
            survivors.append(m[0])
    print(f"{len(MUTANTS) - len(survivors)} of {len(MUTANTS)} killed; survivors: {survivors}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
