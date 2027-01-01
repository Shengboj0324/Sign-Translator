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
| **Total train** | | | | **30,048** | **41.313** | 2 How2Sign + 16 distinct ASLLRP performers (erratum: the builder's 18 double-counts RIT-P02 and RIT-P03, whose performer hashes are salted per corpus; audit finding 4) |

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
- 11:56 **real job launched** from the same bundle (pod 6hd5ajponq34lo, L40S secure $1.09/h). Account spend just before launch was $1.72/h (the smoke pod, $1.09, then being deleted, and another agent's pod, $0.56); this job added $1.09/h, so this stage never exceeded $2.18/h.
- 12:03–13:42 s8c; 13:42–14:44 d2c; 14:44–14:53 read and verdict; 14:59 pod deleted after its log was verified in R2.

## 4. Pod costs

| Job | Pod | Time | Cost |
|---|---|---|---|
| smoke 1 (f6689ac) | 4y24xzproox658, L40S secure | 10:28–10:49 | ≈ $0.40 |
| smoke 2 (0bac86d, declaring) | 2cl4lzqhd69ifv, L40S secure | 11:29–≈12:02 | ≈ $0.60 |
| real job (0bac86d) | 6hd5ajponq34lo, L40S secure | 11:56–14:59 (3.05 h) | ≈ $3.33 |
| **Stage 1 total** | | ≈ 3.95 pod-hours | **≈ $4.31** (bound declared: ≈ $6.5 expected, $14 maximum) |

## 5. Results

### 5.1 Training (recipe as declared; curves from the stage logs in `training-runs/<run>/stage-tokenizer.log`)

| Stage | Run | Steps run | Best step (val loss on c04) | Notes | Best checkpoint SHA-256 |
|---|---|---:|---|---|---|
| A, s8c | `tokens-rvq-clean-s1-s8c` | 27,000 (early stop, patience 5) | 22,000 (0.1586) | one spike (0.31 at 25k), recovered | `86bb44d3c692e0d998121294eeb8c5a322fa86e1f7d95ae3ad20f351d329b091` |
| B, d2c | `tokens-rvq-clean-s1-d2c` | 16,000 (early stop, patience 10) | 6,000 (0.2257) | spike to 5.77 at 3k, recovered; diverged from 11k (val 1.7e9) | `1f67e6ea6dc8cae9ab51da792b5ae6133f83cf7ef787d57d3f6118e56269502f` |

d2's own run behaved the same way (best 5,000, divergence at 8–9k), so T-c, d2c's pre-divergence best checkpoint, is the recipe's output, as for d2. Stage markers: `…/check/stage-A.json`, `…/check/stage-B.json`.

### 5.2 The declared read: **STOP** (not void)

Keys (write-once): `acquisition/2026-10-17-v1/derived/clean-retrain-s1/check/read.json` (SHA-256 `cd492595e8b9d42cc04b63a7902431e05710198f958b14890bd533015b9af89f`), `…/check/verdict.json` (`968eaec8a159a12a306af4d087183d0f5a479ae26c93058f10ded9090dbfedb2`). Code digest `ef4009e7…` in both; rule file SHA-256 `da87ae32…`.

**Validity:** canary reproduced on all three forms (identical hypotheses 1.0, mean |ΔNLL| 3e-6); all 8 pins true, no argument differs; real over blank +0.304 (lower bound 0.243); 240 sentences; words 411 ASLLVD + 141 RIT.

| Condition | Value | Limit | Result |
|---|---|---|---|
| P: likelihood margin, T-c − d2 (nats) | −0.0018; bootstrap [−0.0128, +0.0090], t [−0.0128, +0.0092]; SD 0.086 | both lower bounds > −0.024 | pass |
| G1: BLEU T-c − d2 | 4.231 − 4.334 = −0.104 [−0.689, +0.482] | ≥ −0.50 | pass |
| G2: v2 top-5 T-c − d2 | ASLLVD −0.0024 [−0.020, +0.015]; all −0.0091 [−0.024, +0.005] (real 0.746, d2 0.761, T-c 0.752) | both ≥ −0.05 | pass |
| G3: channel error ratio T-c / d2, How2Sign D20-free | max 1.207 (head translation); body 0.74, hands 0.71–0.80, face 1.15, blink 1.06 | all ≤ 1.4 | pass |
| **G4: channel error ratio T-c / d2, ASLLVD words** | **blink 2.52, face 2.35**; head rotation 0.91, body 0.67, hands 0.81–0.83 | all ≤ 1.4 | **FAIL** |

`direction_only` is false (G4 fails). Margins over blank: real +0.304, d2 round trip +0.193, T-c round trip +0.192.

**Report only.**
- RIT words (not in the guard): channel ratios blink 2.14, face 2.04, hands 0.81–0.87, body 0.67; top-5 T-c 0.518 against d2 0.546 (−0.028: the pro-T-c bias expected from T-c having trained on RIT did not appear).
- Each tokenizer's own ASLLVD / How2Sign error ratio: T-c blink 1.89, face 1.37, right hand 1.64; d2 blink 0.80, face 0.67, right hand 1.40. T-c's blink and face gap matches October's How2Sign-only tokenizer (blink 1.91×), the failure the plan's gate T(b) was written for.
- Codebooks on D20-free (stage 1): T-c uses more codes at higher perplexity in the hands (left 429 codes, perplexity 264, against d2's 278 / 74; right 446 / 310 against 382 / 120) and slightly fewer in the face (460 / 186 against 471 / 214).
- Wrist speed on tracked frames (median, v1's view): T-c 0.856, d2 0.824.
- Per signer group, T-c − d2 margin: c01 −0.002 (105), c03 −0.005 (107), c05 +0.012 (28).

### 5.3 What the result means

- **Manual signing: no loss found.** T-c reconstructs body and hands better than d2 on How2Sign (0.71–0.80 of d2's error) and on ASLLRP words (0.67–0.83), and v2 reads T-c's round-tripped ASLLVD words as well as d2's (−0.002). v1's sentence read is non-inferior within −0.024 nats, **but** (audit finding 1) v1 separates real from blank only on the 133 clips it trained on: on the 107 c03 clips it never saw, real over blank is +0.089 (t lower bound −0.004), and T-c − d2 there is −0.005 [−0.024, +0.014]. So the v1 evidence rests mostly on remembered sentences; the channel errors and v2 are the stronger evidence for the manual channels.
- **Non-manual face and blink on the ASLLRP (monocular) domain: a large loss.** T-c's errors are 2.4–2.5× d2's on ASLLVD and about 2× on RIT, far outside anything seen between accepted sibling tokenizers (at most 1.36 on a non-head channel; `reports/clean_retrain_stage1_channel_calibration.json`). No instrument reads these channels, and the avatar's non-manual layer (brows, head) depends on them.
- **Likely cause (not yet isolated):** YouTube-ASL's 151 h of monocular MediaPipe faces, which share the ASLLRP data's extraction signature, are what let d2 encode those faces; T-c's face encoder learned mostly from How2Sign's two-view faces (75% of its draws). T-c had more ASLLRP data than d2 (11% + 11% of draws) and still fails, on RIT as well. Not yet excluded: d2c's loss spike at step 3,000, and differences in how untracked face frames enter the error.
- **Per the rule, the clean prior is not trained on T-c.** The 1.4 limit is not relaxed, T-c is not re-read, and no other checkpoint (s8c, another d2c step) is substituted (rule 7.4).

## 6. Harsh audit of the stage (independent; 2027-01-01, after the verdict): SOUND WITH CORRECTIONS

The auditor re-ran `decide` on the stored read and recomputed every number independently (BLEU with its own code, the bootstrap with another seed), re-ran the leak check over all seven manifests (no clean state matches any of 475,738 YouTube entries, Sem-Lex, WLASL, ASL Citizen or 38,182 evaluation entries), confirmed the code that ran equals the declared code (`git diff 0bac86d` empty for code; digest `ef4009e7…` local and in the outputs), and confirmed the word signers (ASLLVD's and RIT's val signers) are in no training corpus. Findings and what was done:

1. v1 separates real from blank only on clips it trained on; the primary pass rests on those (section 5.3, now stated). The verdict does not change.
2. G4 is real (paired, same clips, same code; not a units or layout artefact), but its cause is not isolated: report-only CPU diagnostics are the next step (section 7).
3. The 1.4 calibration is now recorded with its R2 keys and SHA-256s in `reports/clean_retrain_stage1_channel_calibration.json` (values unchanged from the declared rule). T-c would also fail the plan's T(b) (1.89 > 1.25) and round 3's 1.5 rule, so the verdict does not hinge on 1.4.
4. **Erratum:** 16 distinct ASLLRP performers, not 18 (section 1; the declared rule's section 1 and the stored provenance say 18 and stay as written, because the rule file is inside the declared code digest).
5. RIT's expected pro-T-c bias did not appear (section 5.2).
6. The word and channel path has no canary against stored reads (both arms share it); stage 1b should add one for d2's ASLLVD errors and top-5.
7. Report gaps filled: results, costs, training curves, pod deletion, the spend line. The "MediaPipe Tasks licence untraced" note applies to the ASLLRP states as well as How2Sign's (`clean_sources.py` names only How2Sign; left unchanged because it is inside the digest; noted here for the lawyer review).
8. Wording: the rule's void condition 4 says "every trained channel"; the code checks the channels with valid frames (6 of 10 on ASLLVD). c04 is now T-c's selection set, so any later gate that reads c04 on a T-c-based model carries that bias.
9. "Only the data changes" holds at the argument level (config hashes and all recorded arguments), and d2c's pre-divergence best is a fair T-c.

## 7. Recommendation for stage 2

1. **Do not train the clean prior on T-c** (declared STOP). Do not relax 1.4, re-read T-c or substitute another checkpoint.
2. **First, report-only CPU diagnostics (no GPU, about a day of Mac work, declared before running):** s8c's best against s8 on the same 411 / 141 word clips (does the gap exist before d2c's spike?); per-clip signal scale and face-validity fractions; errors with untracked face frames filled by the nearest value; errors on ASLLVD / RIT train-signer clips. They decide between "missing monocular face data" and "d2c instability".
3. **If data is the cause: a declared stage 1b, T-c+,** under the same G1–G4 limits and the same judges (ASLLVD's and RIT's val signers stay unread by design work):
   - the best clean source is **PopSign** (CC BY 4.0, 47 signers): a signer-balanced subset extracted with our own MediaPipe Tasks path, so the face blendshapes match ASLLRP's; the loss masked to face, blink and head so hands and body are untouched. This needs the owner's O3-style approval for extraction at that scale (the download is already held);
   - not asl-signs (legacy landmarks, no blendshapes, colour-swap bug), and not a higher ASLLRP weight (T-c already oversampled ASLLRP, and RIT failed despite training on it);
   - a face-only fine-tune still moves the shared decoder, so G3 and G4 must be re-checked on every channel;
   - cost about the same as stage 1 (about $4–8) plus extraction on CPU pods.
4. **Or the owner's tier-B licence decision** (CC BY-NC-SA admitting Sem-Lex, whose webcam faces are also monocular MediaPipe).
5. Release still waits on the lawyer review whatever stage 1b shows.
