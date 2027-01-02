# RC0 forearm v7 declared no-harm read: record

Branch `rc0-forearm-v7-read`. Rule `reports/rc0_forearm_v7_rule.md`, declared 2027-01-01 23:54 UTC at commit
`c89f65b76f81a16380455a244fba8f4adaee3fdd`. Rule SHA-256 `69f54dbb6ba528ffb54f1b7aebf17c9fb64ae9c3d06ba88aa54551561df96b68`.
Code digest `a977cda5…`, draw `9eb4d11b…`, allocation `d1f2d9c3…`. RC0 v6, its pins and the avatar digest `5ea19db3…` are
unchanged on this branch (tested).

## Timeline (UTC, 2027-01-01/02)

| Time | Step |
|---|---|
| 20:51 | Allocation committed (0b6920b) from the list's metadata only: 15 persons for this read, 15 reserved unread for avatar v3 |
| 20:54–21:10 | Harness smoke; finding: harness renders of identical bundles differ on 93/98 frames |
| 21:05–21:15 | Cause isolated: Blender renders are pixel-identical (78/78 frames, 3 renders, one hold or separate holds); the selfie path's H.264 encode (libx264, default threads, VBV) is not (73/78 decoded frames differ between two encodes of the same frames); one encoder thread: byte-identical |
| 21:23–23:25 | Quiet development read, rt-v2 gate clips 1–40 (16 development persons) |
| 21:26 | Scratch draw with 20 clips per person (landmark presence only), to size the read |
| 23:37 | Power simulation; 10 clips per person; draw committed (bb8c072) |
| 23:38–23:46 | Independent adversarial review: GO WITH FIXES (7 must-fix, 11 other); fixes in 45173bc |
| 23:52 | Re-review: GO WITH FIXES (2 small); fixed |
| 23:54 | Declared (c89f65b); run started from a separate checkout of that commit |
| 23:54:40 | Once-only marker `started.json` written (commit c89f65b, no other Blender running) |
| 00:13:37–00:20:11 | **Mac guard pause** (disk 24 GB free, caused by other projects' caches and a Docker install): the run (PID 96499) and its Blender (PID 11293) were stopped with SIGSTOP and continued by the coordinator (SIGCONT); nothing was killed. The render in flight (v6 arm of clip `08db_846_20220930_164252_635567_641656`, 447 s of Blender including the pause) is pixel-identical on all 200 frames, and identical in video, to its unpaused v7 partner (the fix changes no frame of that clip), so the pause changed nothing |

## Determinism (answers the coordinator's 22:5x question)

- **Blender is deterministic here; the encoder was not.** Same bundle rendered 3 times: 78 of 78 frames pixel-identical, both
  back to back in one lock hold and in separate holds with another agent rendering in between. The same 78 frames encoded 3
  times by `stream_render._encode_constant_rate` (libx264 under a VBV rate, default frame threads): 3 different files; 73 of 78
  decoded frames differ between two encodes (up to 26–45 levels). With `threads=1`: 3 byte-identical files, same fidelity
  (mean absolute error against the rendered frames 0.706 vs 0.707 levels).
- This explains the earlier "non-reproducible serial renders": 93 of 98 video frames differing, the 0.815 vs 0.827 reads,
  and the other agent's 6 of 508 crops flipping. All of them went through the default-thread encoder.
- Blender's PNG files carry a `Date` text chunk, so file-byte hashes always differ; the checks hash decoded pixels.
- **Quiet development read with a one-thread encode:** A/A 10 of 10 renders identical in pixels, bundle, video and extraction;
  5,799 unchanged frames pixel-identical across arms; 16 of 16 clips that the fix leaves alone gave identical video and
  extraction in both arms; 2 of 508 crops read differently (earlier default-encoder runs: 8 and 9).

## Development numbers (not an adoption read)

`reports/rc0_forearm_v7_dev_summary.json`; R2 `renders/rc0-forearm-v7-dev-2027-01-01/` (722 files, 248 MB, INDEX.json).
v6 0.817, v7 0.821, v7 − v6 +0.004 [0.000, +0.011]; full-clip v2 CER 0.0473 → 0.0464. Power (`reports/rc0_forearm_v7_power.json`):
14 × 10 adopts 100% at the development effect, 0% at a true −0.03; the rule §4 has every scenario.

| 01:40, 04:09, 04:35 | Another process ran Blender outside the lock during 3 of 280 renders (PIDs listed in the log); each was discarded, the harness waited for 60 s of quiet and rendered again (2 attempts each); none stayed contended |
| 04:42 | 140 of 140 clips rendered; A/A re-renders |
| 04:5x | Letters read; `result.json` and `verdict.json` written once to R2 |

## Result: **ADOPT** (no void condition)

R2 `training-runs/rc0-forearm-v7-read/`: `started.json` SHA-256 `165b8057…`, `result.json` `f31c3659005de6fa2ec44311ee9336765676d3b616ac942197e792a83d53ab28`,
**`verdict.json` `0001973a85fd3114ef342f7e32f6f70b1fa5a11895111b29df9027099b8728f9`**. Local copies: `reports/rc0_forearm_v7_result.json`,
`reports/rc0_forearm_v7_verdict.json` (these carry a trailing newline, so their file hashes differ from the stored objects'; the
pinned SHA is the stored object's). Renders: R2 `renders/rc0-forearm-v7-read-2027-01-02/` (INDEX.json).

**Population read:** 14 persons (8 validation, 6 test of the forearm half; 2b19 dropped at the draw), 140 clips, 22,945
frames per arm; 138 clips aligned (2 misread), 1,824 letter crops (skipped: 104 source-window presence, 4 no hand).

**Checks before reading (all passed):** motion invariants 140/140; pair invariants 140/140 (87 clips have changed frames,
1,724 of 22,945 frames changed; every unchanged frame pixel-identical across arms; the 53 clips the fix leaves alone gave
identical video and extraction in both arms); A/A 10/10 identical in pixels, bundle, video and extraction; no render failed
or stayed contended.

| Condition | Value | Limit | Pass |
|---|---|---|---|
| **N1** per-person letter accuracy, v7 − v6 (frozen L1 v3) | mean −0.0001, one-sided 97.5% t bounds [−0.0027, +0.0025] | lower ≥ −0.02 | yes |
| **N2** per-letter Holm harm (22 letters with ≥ 20 crops) | no letter declared harmed; per-letter means −0.014 (M) to +0.015 (G) | no confident harm below −0.05 | yes |
| **V2** per-person full-clip CER change (frozen v2, 138 clips) | mean −0.0006, bounds [−0.0056, +0.0044]; CER 0.1039 → 0.1032 | upper ≤ +0.02 | yes |
| persons with crops | 14 | ≥ 12 | yes |

- Accuracy: source 0.968; v6 0.8306 [0.792, 0.868]; v7 0.8306 [0.791, 0.868] (person bootstrap). 15 of 1,824 crops read
  differently (5 right only under v7, 5 right only under v6, 5 wrong under both); on frozen v2's isolated-crop readings, 168 differ (that reader
  cannot read isolated letters).
- Report-only, touched crops (window holds a frame the fix changes): 233 crops, 13 persons; v6 0.854, v7 0.850; mean
  −0.0017, bounds [−0.0056, +0.0021].
- Versions: Blender 5.3.0 (02f0899d78e3), PyAV 18.0.0, MediaPipe 1.1.1 (all in `result.json`).

**What the ADOPT means (rule §0):** RC0's alias `rc0` may name candidate v7 (RC0 v6's state, rendered by
`scripts/render_avatar_roll.py`, avatar digest `6e0caebd…`). RC0 v6, its pins and digest `5ea19db3…` stay unchanged.
Per instructions the switch was **not** made on main: the switch commit on this branch pins `V7_RULE_SHA256` and
`V7_VERDICT_SHA256` in `scripts/rc_translate.py`, for the coordinator to merge.
