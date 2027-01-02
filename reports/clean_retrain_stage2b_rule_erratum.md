# Clean retrain stage 2b: erratum and run notes (no limit changed)

Written 2027-01-02 after the independent review of the declared rule and its frozen bundle
(`reports/clean_retrain_stage2b_rule.md`, declared 15:00 UTC at 0f5332a, SHA-256 `57019055…`; bundle
`code-clean-s2b-0f5332a.tgz`, SHA-256 `52bccf62…`). **The declared rule file and the bundle are unchanged. No limit,
margin, draw range, threshold, metric or gain changes.**

**Review verdict: GO** (no blockers). It checked that the code computes what the text says at K = 32, that the pod
scripts run end to end with the declared-rule gate, the declaration hygiene (time at or before the commit, no "draft"
in the first 4,000 bytes, ledger `rule_last_commit` 0f5332a, bundle byte-identical to the commit for every file the pods
run), and found no path that still assumes 24 draws.

## Clarifications (how the declared text is applied)

1. **Section 12, the first review's S1 line** ("K = 24 fixed at declaration") is history from before the coordinator's
   choice. Sections 2 and 8b govern: **K = 32**.
2. **Parallel processes per pod (section 10).** `runpod/fleet/clean_prior_s2b_read.sh` writes one log path and installs
   `transformers` on each call. Where draws or word shards share a pod, the job checks the declared rule's SHA-256
   and the declaration line once (as the pod script does), installs `transformers==4.57.6` once, then runs
   `scripts/clean_prior_s2b_read.py` directly per draw or shard with the pod script's arguments, each with its own log
   (uploaded under `round20/clean-prior-s2b/logs/`) and a timeout set from the measured per-draw time, started a few
   minutes apart. The read's outputs are write-once, so a crashed process is rerun,
   never merged.
3. **Rerunning after a failure in leg 2:** as stage 2's erratum item 2, leg 2 is retried directly
   (`LEG=f12 INIT_KEY=… INIT_SHA=… runpod/fleet/clean_prior_s2b.sh`), at most once, recorded here.
4. **Budget:** any spend past the planned $130 is recorded here with its reason (the rule's section 10), never a stop.

## Run log

- **15:01–15:22 UTC, C0 smoke** (stamp `20270102T1501`, pod `zd9vml373xn5sv`, bundle `52bccf62…`): the chain at 300
  steps per leg (checks reported, not stopping), every read phase on 3 items, draw 999. Verdict STOP (expected for a
  300-step C), canary true, leg rule true, every pin true (including `g2_map_recomputed`, `g2_next_complete`),
  `SMOKE-DONE 0`. Pod deleted after its log was verified in R2.
- **15:25 UTC, launch:** chain pod `081g630exeboou` (leg 1 → C1/C2 → health → leg 2); W-read pods `e5ry3yq18g8u18`
  (entries, references W, words W shards 0–3) and `v4n94lbdl7k69v` (words W shards 4–7), parallel processes.
- **Launch incident (15:33–15:45 UTC), no effect on any output:** the local `run_job_pod.sh` processes of the W pods
  died after deploying (cause not found), and a relaunch left a duplicate w1 pod (`gocsk9nlpdimmr`, deleted by ID
  while still in setup, nothing written) and a second copy of w2's job on `v4n94lbdl7k69v` (its process tree killed by
  PID; one copy of each shard remains). Outputs are write-once, so a duplicate could only have failed, never
  overwritten. The W pods are monitored by `s2b_monitor.sh` (the polling, upload and delete half of `run_job_pod.sh`).
