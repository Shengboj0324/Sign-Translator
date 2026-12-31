# DailyMoth news word bank: build of S1, S2b/S2c and S3 (engineering and Mac prototypes)

**Status (2026-12-31): ready for independent review.** No pod was launched, no read was declared and no bank exists yet. The design is
`reports/research/dm_news_word_bank.md` (branch popsign-vocab-workstream, merged into this branch with the S0 filter branch
`dm70-train-filter`). Everything below reads DailyMoth only through the training-safe filtered prefix
`acquisition/2026-12-29-v1/dailymoth-train-filtered/` (S0, finished 2026-12-31 08:52 UTC: 20,390 clips, 35.44 h, 217 episodes, caption
check applied). No DailyMoth val/test, fresh-set text, FLEURS text, C20, rater draw or How2Sign c00/test was opened. No instrument was
imported or run.

## 1. What was built

| Stage | Code | What it does |
|---|---|---|
| Guarded source | `signtranslator/data/dm_bank_source.py` | `GuardedFetch` only (refuses the mirrors; refuses the filtered prefix unless `MANIFEST.json` records the caption check); the two manifests checked by the SHA-256 `MANIFEST.json` lists; every clip paired with its SRT row (per episode, row by row, captions equal, fail closed); the raw-video window; the bank-dev split; the private write-once prefix `acquisition/2026-12-29-v1/dm-news-bank-v1/` (`BankStore`: reads the filtered prefix and its own prefix only, writes its own prefix only). |
| S1 extraction | `scripts/dm_bank_extract.py`, `runpod/fleet/dm_bank_s1_launch.sh` | `extract_clip(roi=True)` then `canonical_from_landmarks(upright_chest=True, upright_root=True)` (the generator convention, raw landmarks stored), per episode (raw video fetched once, SHA-checked). Cut: SRT span +- 0.5 s from the 720p raw video at its native 29.97 fps, widened symmetrically when the stored clip is more than 1 s longer (410 rows); the stored 224x224 clip is the fallback only for a reversed or empty SRT span (395) or one over 20 s (397): **792 fallbacks** (review N1; the first rule sent 2,481 rows there, 1,279 of them only because the clip was ~1.1 s shorter). Plan: 20,390 items, 19,598 raw cuts (34.29 h) + 792 clips (1.42 h), about 3.85 M frames; plan SHA-256 `4461ad00...` (deterministic from S0's manifest). Per item: landmarks, state, report (hand, both-hands, forearm, elbow-in-image, face fractions, dominant side, other person), write-once. Resume: an item with a report is done; one with landmarks but no report is re-solved from the stored landmarks, never re-extracted (N4). A `ValueError` is refused by `extraction`; any other exception from one item is refused by `error:<type>` and the shard goes on; write-once conflicts and SHA mismatches still stop the job (N4). Smoke first on the pod: 4 episodes x 8 items must pass `smoke_verdict` (>= 90% converted, mean better-hand tracking and better-forearm >= 0.85, >= 8 frames/s per worker) (N5). The launcher needs a 40-hex commit, always rebuilds the bundle (N3), and the pod job exits non-zero after the last failed attempt (N2; `dm70_extract_launch.sh` fixed the same way). |
| S2b Tier B | `signtranslator/generation/dm_bank.py` (pure), `scripts/dm_bank_spot.py`, `runpod/fleet/dm_bank_s2_launch.sh` | As designed: features = both wrists from the shoulder in the chest frame, the dominant hand's 15 finger rotations, the mouth blendshapes (`jawOpen`, `mouth*`); each group z-scored per episode and weighted equally. Windows 0.2/0.35/0.5/0.7/1.0 s, hop 2 frames (24 fps). Window score = median best subsequence-DTW distance to the other positives minus the same over 40 length-matched negatives. Prototype = medoid of the better half of the candidates; re-matched and re-chosen twice. Positives: up to 40 clips from at least 3 episodes. One pass of a slope-constrained subsequence DTW serves every window length (vectorised over starts). Joint disjoint assignment with Tier A: one span per word, no order constraint, exact over word subsets up to 12 words, objective (words placed, Tier A words placed, value). Tier A arrives as plain JSONL (v3d is the selector there and only there). |
| Bank-dev | `dm_bank_source.bank_dev_weeks` | Whole ISO weeks in keyed-hash order until they hold 20% of the episodes: 44 episodes (4,206 clips, 7.59 h) bank-dev, 173 (16,184 clips) bank-train. Fixed before any threshold; the week set's SHA-256 is pinned (`BANK_DEV_WEEKS_SHA256`, the weeks themselves are dates and stay out of the repository). Thresholds read bank-dev only; the bank is built from bank-train only. |
| S2c | `scripts/dm_bank_validate.py` | Tier B unchanged on ASLLRP gloss-timed sentences (glosses as captions, collections as episodes; train and val signers only, Ben never read); precision at IoU 0.5 and centre containment of accepted instances, of every positive's best match, and the chance level (same spans placed at random). |
| S3 gate and build | `scripts/dm_bank_build.py` | `fit-thresholds` (bank-dev: consistency bound = 5% quantile of 200 null pseudo-lemmas' consistency; refuses any non-bank-dev episode); `gate` (bank-train: support >= 5 instances from >= 3 episodes, consistency, AUC >= 0.8 from distances, physical checks: hands tracked >= 90% of core frames, dominant forearm, elbows in image, core 0.15-1.2 s, not fingerspelling (fast handshape change at a static wrist), not a point (index-only handshape)); `leak-check` (Mac only, secret by path: every instance caption through `dailymoth.caption_hits` against the three pinned evaluation sets and the protected copies; any hit blocks the word; the hit list is private, counts by kind only); `build` (exemplar = span + 0.1 s each side at 24 fps, prototype's instance first then by distance, at most 16; `index.json` in the word-cache state format, with the fill table and every pin, last). |
| Candidate v7 | `configs/rc0/candidate_v7_dm.json`, `scripts/rc_dm_bank.py`, hooks in `scripts/rc_translate.py` | v6 plus `dm_bank` only (checked field by field). Alias `rc0-candidate-v7-dm`, never `rc0`. Plan: v6's R+P+L rows, then `popsign_vocab.fill_popsign(..., via="dm-bank", prefix="dm:")`; frames by T*'s rule on the filled words (checked to reproduce v6's frames on v6's words); `compose_at` then FL0.1 by the wrist freeze engine (base checked bit for bit); a sentence the fill does not change is v6's state. Switch: off until `DM_INDEX_SHA256`, `DM_RULE_SHA256` and `DM_VERDICT_SHA256` are pinned (all None); the alias then falls back to v6 (then v6's chain), visibly. `--allow-candidate --dm-bank-sha256` runs it unswitched. |

Branch `dm-news-bank`; commits listed in the final report. RC0 pins verified unchanged after every change: candidate v4 pins (177 files),
v5 (185), v6 (8), `mpack/lmiss/wfreeze_code_misses() == []`, avatar code digest `5ea19db3...`; `rc0` still names candidate v6.

## 2. S1 smoke (Mac, 20 clips from 4 episodes, counts only; `reports/dm_bank_s1_smoke.json`)

| Source | hand (any) | left | right | both | forearm L | forearm R | elbow in image L / R | face |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| raw cut (720p, SRT +- 0.5 s) | 0.960 | 0.892 | 0.944 | 0.859 | 0.987 | 0.929 | 1.000 / 1.000 | 0.992 |
| small clip (224x224) | 0.981 | 0.908 | 0.951 | 0.865 | 0.942 | 0.830 | 1.000 / 1.000 | 0.997 |

- 20 of 20 converted from each source; 3,732 vs 3,790 frames (the cuts line up with the clips: the clips are SRT span +- 0.5 s too).
- The raw cut solves the forearms more often (right +9.9, left +4.5 points); hand tracking is 1-2 points lower. Raw stays the primary
  source (the arms carry the body-rotation states), the small clip the fallback.
- Elbows are inside the image in both sources on every pose frame of the sample.
- **Dominant side is not stable per clip**: by image-plane wrist path, raw 9 left / 11 right, small clip 6 / 14. The 3D
  wrist-from-shoulder speed was abandoned for this (a resting arm's depth jitters: equal 3D speeds where image paths differed 2x). S2b
  therefore uses one dominant side for the whole corpus (the longer total image path over all S1 items), not per clip or per episode.

## 3. S2c validation on ASLLRP (Mac; `reports/dm_bank_validation_asllrp.json`)

30 most frequent glosses (40 positives and 40 negatives each), 1,788 train/val utterances, 6 workers, 11 s per gloss.

| | instances | precision IoU 0.5 | centre containment |
|---|---:|---:|---:|
| accepted instances | 213 | **0.103** | **0.249** |
| every positive's best match | 1,200 | 0.069 | 0.151 |
| chance (accepted spans placed at random) | 213 | 0.019 | 0.042 |
| accepted, 11 content glosses (HOME, BUY, PARTY, FRIEND, CAR, ...) | 118 | 0.153 | 0.322 |
| accepted, 19 function/pointing glosses (IX, POSS, NOT, WHY, ...) | 95 | 0.042 | 0.158 |

- AUC median 0.62; 1 of 30 glosses reaches 0.8 (BUY), so the S3 gate would admit almost nothing on ASLLRP. Best per gloss: HOME 7/14 at
  IoU 0.5, PARTY 4/13, BUY 3/14.
- Spans settle at the shortest window (median 0.208 s; ASLLRP's annotated core median is 0.234 s).
- The first run had a collapse bug (re-used matches shrank the prototype each refinement: median core 2 frames, precision 0.022); fixed by
  widening every match to the shortest core (`dm_bank.widen`) and tested.
- For scale: word bank v1's v3d spotting reached 0.47 at IoU 0.5 on ASLLRP. Tier B is 5x chance but well below that. ASLLRP is
  multi-signer with few repetitions per signer; DailyMoth is one host with many repetitions and mouthing, which the design expects to
  be easier. That has not been measured: the bank-dev null distribution (S3 `fit-thresholds`) and the per-word AUC will show it.

## 4. Tests

`tests/test_dm_bank.py` (42 tests): the guarded source (filtered prefix without the caption check refused; mirror, evaluation-set and
other runs' keys refused; evaluation-episode clips, segments and items refused; write-once under the bank prefix only), clip-SRT pairing
and its fail-closed cases, the bank-dev split and its pin, DTW (planted segment found, multi-length pass equals single, slope constraint),
the spotter (planted recurrence found with AUC >= 0.9; noise stays below 0.8), positives across >= 3 episodes, length-matched negatives,
z-scoring, the joint assignment (disjoint, one per word, Tier A first, greedy fallback), physical checks (fingerspelling, point, tracking,
elbows, core length), the gate, **thresholds refused when any episode is an evaluation or bank-train episode**, **a leak-check hit blocks
the entry** (against a pinned synthetic set; no set name leaves the check), the entry format (the stored core fraction reproduces the span
exactly), the fill through the PopSign pass, the lemma rule equal to the coverage study's, candidate v7 (loads, equals v6 plus B, `rc0`
untouched, the alias falls back to v6 visibly, edited files refused, switch off until pinned), no instrument in any bank stage's static
imports or import closure, and the S2b -> S3 plumbing end to end on synthetic states (spot, assign, gate, leak check, build, index loaded
by candidate v7). Full suite under `-W error` (2026-12-31): 11,040 passed, 6 skipped, 3 xfailed, 1 failed (the static DailyMoth guard: the
v7 hook in `rc_translate.py` named the corpus in a comment; fixed in d122877, the affected files rerun green: 229 passed, 2 skipped).

## 5. Open risks

1. **Tier B precision.** On ASLLRP it is 0.10 at IoU 0.5 (0.15 on content glosses). If DailyMoth bank-dev shows the same, the gate
   (AUC >= 0.8, consistency under the null's 5% quantile) will keep few words, and the expected +10 points of coverage will not appear.
   Levers left for review, none applied: Tier A for every word v3d can label; longer minimum cores; mouthing-weighted features; a second
   prototype per word.
2. **Dominant hand.** Per clip it flips; the corpus-level choice assumes one host. Guests and two-handed signs are read through one hand's
   fingers only.
3. **Fallback clips** (12% of rows) come from 224x224 crops with fewer solved forearms; the physical checks will refuse many of their
   instances.
4. **Thresholds from a null.** The consistency bound comes from random positive sets on bank-dev, not from labels. It controls false
   entries, not yield; the fluent-signer audit of the top 100 words stays a precondition of any adoption read.
5. **Physical rules** (fingerspelling, point) are geometric constants fixed in code, not fitted; they are untested on real spans.
6. **Single host**, licence (CC BY-NC 4.0, non-commercial), flattery through any DailyMoth-trained reader or host-similarity metric: as in
   the design, section 5. Candidate v7 stays opt-in and off.
7. `scripts/dm_bank_coverage.py` (from the design branch) still checks the pre-S0 count (20,491 clips) via `dailymoth.EXPECTED`, which the
   S0 merge changed; it would refuse the new train file. Report-only script, not used by the bank.

## 6. Pod plan and cost (not launched; Runpod cpu5c 32 vCPU / 64 GB at $0.035 per vCPU-hour = $1.12/h; $6/h cap, CPU pods <= $2/h)

| Step | Where | Command | Time | Cost |
|---|---|---|---|---|
| S1 plan | Mac | `dm_bank_extract.py plan --store r2 --upload` (SHA-256 `4461ad00ab2d6582161122dbecdd72b63fedb1b3f949c6ad561b50025accca4d`) | 1 min | 0 |
| S1 extraction | 2 x cpu5c-32 (28 workers each), $2.24/h together | `COMMIT=<40-hex> PLAN_SHA=<sha> SHARD=k SHARDS=2 bash runpod/fleet/dm_bank_s1_launch.sh` for k = 0, 1 (smoke first: 4 episodes x 8 items, thresholds above) | 3.85 M frames at 12-15 frames/s per worker: 1.3-1.7 h each (the Mac ran the real path at 30 frames/s per process) | $3.0-4.5 |
| S1 merge | Mac | `dm_bank_extract.py merge --plan-sha256 <sha> --shards 2` (`DONE.json`, counts) | 10 min | 0 |
| Lemma plan | Mac | `dm_bank_spot.py lemmas --upload` (816 bank-dev lemmas, 2,184 bank-train) | 1 min | 0 |
| S2b | 1 x cpu5c-32, $1.12/h | `COMMIT=<frozen> PLAN_SHA=<sha> LEMMAS_SHA=<sha> bash runpod/fleet/dm_bank_s2_launch.sh`: features (smoke: first episode), bank-dev spot with 200 nulls (smoke: 8 lemmas first), bank-train spot | features ~15 min; 3,200 spots x ~25 s / 28 workers ~50 min | $1.2-1.5 |
| S2a Tier A (optional, word bank v1 with its audited fixes; not built here) | 1 x L40S | word bank v1's job on DailyMoth bank-train | 1-1.5 h | $1-2 |
| Assign, thresholds, gate | Mac | `dm_bank_spot.py assign [--tier-a]`, `dm_bank_build.py fit-thresholds`, `gate` | < 30 min | 0 |
| Leak check | Mac only | `dm_bank_build.py leak-check --secret-file <path>` | minutes | 0 |
| Build | Mac | `dm_bank_build.py build` | < 30 min | 0 |

Total before any read: about **$4-6** for S1 and S2b ($5-8 with Tier A), peak $2.24/h. Every stage is write-once and resumable. Nothing
here declares a read; pinning `DM_INDEX_SHA256`, a rule and a verdict is what would switch candidate v7 on.
