# Clean retrain, stage 1: a release-clean motion tokenizer and its stop/go check

Branch `clean-retrain-s1` (from main c8b3caa). Started 2027-01-01 10:04 UTC. All times UTC. This report is kept current as the stage runs; the rule is `reports/clean_retrain_stage1_rule.md`.

**Scope.** Train the plan's tokenizer T-c (reports/research/clean_retrain_plan.md, stage C1) on release-clean data only, with d2's recipe, and judge it against d2 with a rule declared before it exists. Release of any weights waits for the lawyer review; nothing here releases anything.

## 1. The clean training mix `clean-tok-core-v1`

- **R2:** `acquisition/2026-10-17-v1/derived/clean-retrain-s1/clean-tok-core-v1/manifest.json`, SHA-256 `22a79baacd04eb5a5805c75990c2a23f66982c0c54be9275b8396500261f79bd` (write-once, 10:27 UTC), with `provenance.json` beside it (copy: `reports/clean_retrain_stage1_provenance.json`).
- **Builder:** `scripts/build_clean_tok_mix.py`; source table `signtranslator/data_engineering/clean_sources.py`; tests `tests/test_clean_tok_s1.py`.

| Corpus | Source | Licence / permission | Partition here | Records | Hours | Signers |
|---|---|---|---|---:|---:|---|
| How2Sign two-view | d2's own records (round3c-mixed-v1), group c02 | CC BY-NC 4.0 | train | 17,945 | 33.369 | 2 (signers 5, 8) |
| How2Sign two-view | group c04 | CC BY-NC 4.0 | val (checkpoint selection only) | 344 | 0.545 | 1 (signer 4) |
| ASLLVD citation signs (ASLLRP / DAI 2) | d2's own records, train | BU DAI terms + Neidle's written NC-weights permission (10-23; clean build confirmed 12-29) | train | 5,156 | 3.291 | 4 performers |
| RIT citation signs (ASLLRP / DAI 2) | round10-mixed-v1, train | as ASLLVD | train | 5,295 | 2.744 | 10 performers |
| ASLLRP continuous utterances + RIT sentences | d2's own records, train | as ASLLVD | train | 1,652 | 1.909 | 4 performers |
| **Total train** | | | | **30,048** | **41.313** | 2 How2Sign + 18 distinct ASLLRP performers |

Against d2's mix (round3c-mixed-v1, 124,421 train records, 190.3 h): YouTube-ASL's 99,918 records (151.2 h) are gone; RIT is added; How2Sign c04 moves from train to selection; c01/c03/c05 are not read at all (d2 selected on them).

**Leak checks (all passed; each refuses on failure, each killed by a mutant test):**
1. corpus allowlist, and within the trainer's `RELEASABLE_CORPORA`;
2. signer hygiene (How2Sign train c02 only, val c04 only; ASLLRP corpora train only);
3. state keys under each corpus's own prefix;
4. **content hashes:** no state SHA-256 or key of any record of a non-clean corpus in any manifest our builds trained on: 301,974 non-clean states from round3c, round10, round14b, round19, ASL Citizen manifest-v1, Sem-Lex semlex-text-v2 and WLASL manifest-v1 (YouTube-ASL 475,738 record entries, Sem-Lex 107,466, ASL Citizen 83,399, WLASL 6,381 + 4,710). The loader verifies every state's SHA-256 when it reads it, so a recorded hash is the content. What this cannot catch: the same motion re-extracted into different bytes, which would need the same video in a clean and a non-clean corpus; the clean corpora come from their own publishers (How2Sign, BU);
5. no state of any evaluation partition (10,770 val/test/held-out states of the source mixes), no D20-free clip, no duplicate state;
6. every kept record byte-identical to its source record (c04's partition aside).

**Also verified on the Mac before any pod:** the trainer's configuration built from this mix has exactly s8's config SHA-256 (`504361cc…`) under s8's arguments and d2's (`26315a1b…`) under d2's, so the architecture and losses are d2's; only the data change.

**Clean-licence sources left out of stage 1, with reasons** (licences read from each acquisition's LICENCE.txt / SOURCE.json in R2 on 01-01):
- **PopSign v1 / v2.1** (CC BY 4.0): raw phone-selfie video, no states in our convention; the plan keeps selfie data out of the tokenizer unless a T+ gate passes; it never trains a reader.
- **asl-signs 2023** (CC BY 4.0, no raw redistribution): legacy Holistic landmarks; needs the adapter and its gate A0.
- **3D-LEX** (CC BY 4.0): one take per sign; the plan uses it as reference material, not training data.
- **GigaHands** (CC BY-NC 4.0, MANO not included): object manipulation, not signing; 3D keypoints need a converter; a hand-prior option for stage 2.
- **MySign** (CC BY-NC-SA 4.0): Malaysian Sign Language; FBX on SMPL-X; share-alike would bind the weights to CC BY-NC-SA with no BY-NC fallback.
- **DailyMoth train-filtered** (CC BY-NC, owner-approved for the 35.6 h outside eval episodes): the release bar's evaluation domain; no states yet.
- **Studio Galt** (CC0): unreviewed (plan O4).
- **Not clean, excluded everywhere:** YouTube-ASL, WLASL, MS-ASL, ASL Citizen, ASL STEM Wiki, Sem-Lex, SignAvatars, OpenASL, 2M-Flores, FLEURS-ASL, NVIDIA.

**Licence notes for the lawyer review.** How2Sign's states were extracted with Sapiens-1B (CC BY-NC) and MediaPipe Tasks (licence untraced). Their gaze channels are calibrated on MPIIFaceGaze (CC BY-NC-SA); T-c trains those channels as d2 does, so T-c is clean under the intended CC BY-NC-SA weights licence but would need a gaze-free retrain under CC BY-NC.

## 2. Code (commits on this branch)

| File | What |
|---|---|
| `signtranslator/data_engineering/clean_sources.py` | the clean-source table, the later-eligible list with reasons, the non-clean corpus ids |
| `scripts/build_clean_tok_mix.py` | the mix builder and its leak checks |
| `scripts/train_motion_tokens.py` | `--release-clean` (opt-in): refuses any non-clean record, How2Sign outside c02 train / c04 val, non-How2Sign records outside train, and an init checkpoint that is not a release-clean run on the same manifest; writes a `release` block to run.json. Without the flag nothing changes. |
| `scripts/clean_tok_check.py` | the stop/go read (pod) and `decide`, the rule in code |
| `scripts/clean_tok_power.py` | the power simulation (`reports/clean_retrain_stage1_power.json`) |
| `runpod/fleet/clean_tok_s1.sh` | the pod job: s8c, d2c, read, verdict; write-once stage markers |
| `tests/test_clean_tok_s1.py` | 38 test cases; 55 mutants of the decision, leak-check and guard code, all killed |

RC0 pins are untouched: no pinned file changed (`corpus_manifest.py`, the only nearby pinned file, is unmodified).

## 3. The stop/go rule

See `reports/clean_retrain_stage1_rule.md`. In short: on D20-free (240 How2Sign val clips), T-c's and d2's round trips of the same nearest-filled real clips are read by instrument v1. The primary condition is non-inferiority of the likelihood margin (both 95% lower bounds of the paired mean difference > −0.024 nats). Guards: BLEU (point ≥ −0.50); recogniser v2 top-5 on ASLLVD and on all 552 held-out-signer words (points ≥ −0.05); per-channel reconstruction error T-c / d2 ≤ 1.4 on How2Sign (D20-free) and on ASLLVD's words. The read is void if the d2 arm does not reproduce the stored reads, a pin fails, or the instrument does not separate real from blank.

**Timeline.**
- 10:30 rule written; power simulated (P(primary passes) 0.93–1.00 at no true difference for a paired SD ≤ 0.105, 0.53 at SD 0.18; false GO at the margin 1.7–3.5%).
- 10:40 independent review of 6bf51ce: **GO WITH FIXES**, 5 blocking findings (a missing helper that would have crashed the read; a rerun that could move T-c; G3 mis-justified and the plan's gate T(b) dropped; v1's contamination of 133 of the 240 undisclosed; RIT gains able to hide an ASLLVD loss) and 9 non-blocking. All applied (rule section 9).
- 10:28–10:49 first smoke (commit f6689ac, pod 4y24xzproox658): prefetch 577 s, s8c-smoke and d2c-smoke trained (200 steps each, about 0.26 s per step), read failed as expected (the rule file did not exist at that commit). Cost about $0.40.
- 11:12 fixes committed (5d21df4). Second review: GO WITH FIXES, 3 blocking (the GO line omitted G4; G4 pooled RIT, which T-c trained on and d2 did not; the 1.25 channel limit had no evidence) and 6 non-blocking (marker and timeout robustness, malformed reads). All applied at 0c6d6ae (11:24): G4 on ASLLVD only; the channel limit calibrated on stored sibling tokenizers and set to 1.4 (equivalent recipes 0.87–1.11, accepted peer d3/d2 up to 1.25, degraded c1024/s8 1.59–2.25; near-limit pairs s6/s8 face 1.40, d2/s8 blink 1.36); malformed reads void. 55 mutants of the decision, leak-check and guard code, all killed.
- Third review of 0c6d6ae: **GO to declare**, nothing blocking; its two text notes applied.
- **11:26 UTC: rule declared** at commit `0bac86dd53cd48cf267aa63e372fd53564c9a6a0`; frozen bundle `code-clean-s1-0bac86d.tgz` (SHA-256 `981ac7ee…8465`). The rule file's SHA-256 at declaration is recorded by every verdict (`rule_file_sha256`).
- 11:29–12:02 **second smoke on the declaring bundle passed end to end** (pod 2cl4lzqhd69ifv, JOB-DONE 0): prefetch 247 s; s8c-smoke and d2c-smoke 200 steps each (s8c-smoke's checkpoint SHA `1bd1c086…` equals the first smoke's: training is deterministic at seed 0); every pin true (config hashes equal d2's and s8's, arguments as declared, d2c's init is s8c's best, release-clean runs, v2 pinned); read 70 s; verdict written with the code digest check. The verdict on the 200-step tokenizer was STOP on every condition (smoke-train margins: real +1.562, d2 round trip +1.463, 200-step T-c +0.170; v2 top-5 0.84 / 0.84 / 0.06; face error ratio 6.0), so the rule rejects an untrained tokenizer as it should. Keys: `acquisition/2026-10-17-v1/derived/clean-retrain-s1/check-smoke-20270101T114424Z/`.
- 11:56 **real job launched** from the same bundle (pod 6hd5ajponq34lo, L40S secure $1.09/h). Total spend at launch $1.72/h + $1.09/h (the smoke pod was being deleted; another agent's pod $0.56/h).

## 4. Pod costs

| Job | Pod | Time | Cost |
|---|---|---|---|
| smoke 1 (f6689ac) | 4y24xzproox658, L40S secure | 10:28–10:49 | ≈ $0.40 |
| smoke 2 (0bac86d, declaring) | 2cl4lzqhd69ifv, L40S secure | 11:29–≈12:02 | ≈ $0.60 |
| real job (0bac86d) | 6hd5ajponq34lo, L40S secure | 11:56– | running |

## 5. Results

Pending.
