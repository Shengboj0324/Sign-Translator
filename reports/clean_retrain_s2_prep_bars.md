# Clean retrain stage 2, Mac preparation: pre-test bars (written before any pre-test is computed)

Written 2027-01-01 21:31 UTC on branch `clean-retrain-s2-prep` (from main 1180cd9), before any of PT1–PT8 was computed.
The plan is `docs/research/clean_retrain_stage2_plan.md` (sections 3.2, 4.3, 4.4, 5.2 and 5.4). This file fixes, for
each pre-test, what is measured and the bar it must meet. A bar is never changed after its numbers are seen; a failed
bar is reported as failed. This is **not** the stage-2 rule (that is declared later, after review); nothing here trains,
launches a pod or reads an evaluation set with an instrument.

**Every pre-test with a bar is a hard stop** (coordinator's brief; plan section 5.4): if it fails, no pod runs and the
plan returns to options B–D with the numbers. PT2 has no bar (a measurement). Owner decisions D1–D6 are pending; where a
default is needed the plan's default is used and marked "pending owner confirmation".

Pinned objects: T-c′ = `training-runs/tokens-rvq-clean-s1b-d2c/checkpoints/step-00002000.pt` (SHA-256 `1e0b9e6b…`);
d2 = `training-runs/tokens-rvq-d0b-r3d-d2/checkpoints/step-00005000.pt` (`021ee00a…`); d2's gains `1437b965…`;
round10 = `round10-mixed-v1` (`ccfd10b8…`); clean-tok-core-v1 (`22a79baa…`); W14b step 30000 (`0a689471…`); L11c step
20000 (`0dc0b212…`); F12 step 60000 (`99b235d3…`); stage-2 model `42389ca4…`; `EMPTY_DENSITY` 1.2824.

Mac only: nice, one BLAS thread per process, at most 3 heavy processes at once, scratch under 5 GB (deleted at the end).

---

## PT1: are T-c′'s codes as learnable as d2's? (C0; hard stop)

- **Clips:** every ASLLVD (`asllvd-text-v1`) and RIT (`rit-text-r6`) train record of round10 with usable continuous
  channels (the clean prior's word clips: 5,155 + 5,295), served as the prior serves them (`TextMotionDataset`, 24 fps,
  conformed to How2Sign's layout), each encoded by T-c′ and by d2 (EMA weights, `eval`), one clip at a time (batch 1).
- **Report only:** per part (body, left_hand, right_hand, face), over all valid token steps of all clips: the stage-1
  code perplexity exp(H) of the unigram distribution and the bigram conditional entropy H(c_t | c_t−1) within clips
  (plug-in, nats).
- **Primary measure:** leave-one-out nearest-neighbour entry accuracy. A clip's sequence per part is its stage-1 codes
  at its valid token steps. Distance between two clips = the mean over the three manual parts (body, left_hand,
  right_hand) of the Levenshtein distance divided by the longer sequence's length. Queries: every clip whose entry
  (`compositional.normalise` of the text, words joined by one space) has at least 2 clips; candidates: every other clip
  (both corpora, single-clip entries included as distractors). A query scores the fraction of its nearest candidates
  (all tied at the minimum distance) that share its entry. Accuracy = the mean over queries. Secondary (report): the
  same over all four parts.
- **Validity (instrument check, before the bar):** with entry labels permuted across clips (seed 0), d2's accuracy must
  fall by at least 0.10. If it does not, the measure cannot tell entries apart and PT1 is **void = fail**.
- **Bar:** accuracy(T-c′) ≥ accuracy(d2) − 0.05.

## PT2: does copying grow with exposure? (no bar; a measurement that sets the schedule and W2's baseline)

- **Entries:** the 100 r-clean entries (PT5's vocabulary) with the smallest SHA-256(`clean-s2-pt2|` + entry).
- **Samples:** 16 per entry from each of L11c step 20000 (≈ 94.9 views per ASLLVD clip), F12 step 60000 (≈ 169.5) and
  W14b step 30000 (≈ 197.2), generated as the composition generates a word (`generate_rvq_motion`, guidance 1.5, part
  temperatures body/hands 1.1, face 1.0) at the entry's r-clean typical seconds, **without decoder gains** (pre-gain
  decoded states), resampled to 24 fps. Seeds `rerank.rerank_seeds(round20_lib.draw_seed(e, 900), 16)`: draw 900 is no
  declared or planned range (1–32, 199, 201–232, 301–332).
- **Copy (W2's definition, plan 4.4, fixed once):** features per frame = the normalised 2D keypoints
  (`keypoints2d.from_state` then `keypoints2d.normalise`, shoulder units) of the arms (shoulders, elbows, wrists) and both
  hands' points; distance = `s0_metrics.dtw_distances`. Threshold of an arm, per corpus (ASLLVD, RIT apart): the 5th
  percentile, over the train clips of entries with at least 2 clips in that corpus, of the distance from the clip's own
  round trip through *that arm's tokenizer* (pre-gain) to the nearest *other* train clip of the same entry in that
  corpus. A sample is a copy if it is nearer than the threshold of the clip's corpus to any of its entry's train clips
  (each clip against its own corpus's threshold). All three checkpoints here decode with d2, so one d2 threshold.
- **Reported:** per checkpoint, the copy share (mean over entries of each entry's share of its 16 samples), with an
  entry bootstrap interval (10,000 resamples, seed 0); one-clip entries apart; and the same on the stored no-gains W14b
  cache (`cache-w14b-nogains-r10`) for its entries that are clean entries (report only).
- **Schedule decision (plan 3.2, fixed here):** OLS slope of per-entry copy share on views (the three checkpoints).
  **Recipe-matched** (F12 leg 60,000 steps) **only if** (a) the 97.5th percentile of the entry-bootstrap slope is at most
  +0.02 copy share per 100 views **and** (b) the fit is stable: each of the three leave-one-checkpoint-out slopes (point
  estimates) is also at most +0.02 per 100 views. Otherwise **epoch-matched** (F12 leg 21,000 steps), the default.

## PT3: the decoder gains for T-c′, and the wrist (G4 risk; hard stop)

- **Refit:** `fit_tokenizer_gains.py` as d2's were fitted (300 How2Sign training clips, `random.Random(0)`, gains capped
  to [1, 1.5]) for T-c′ on clean-tok-core-v1's How2Sign c02 train records. Written locally and under a new prep key,
  **never** to T-c′'s accepted-gains key (`decoder-gains-step-00002000.json`), which `load_generator` would apply.
- **Control (validity):** the same code refits d2 on round3c-mixed-v1; its gains are reported beside `1437b965…`'s.
- **Measure:** on 300 other c02 train clips (the 300 with the smallest SHA-256(`clean-s2-pt3|` + sign) that are not in
  the fitting sample), the pooled raw wrist speed (`sentence_exposure_diagnostic.keypoint_statistics` `wrist_speed`, both
  wrists, steps valid in both frames, pooled over clips) of: the real clips; d2's round trips with d2's gains
  (`1437b965…`); T-c′'s round trips with the refitted gains.
- **Bar:** pooled wrist speed(T-c′, refitted gains) ≤ 1.05 × pooled wrist speed(d2, its gains). Above: hard stop (the
  plan's "flag above +5%").

## PT4: the stage-2 timing model refit and `EMPTY_DENSITY` (pins; hard stop)

- **Control A:** `round15_stage2_fit.fit_model` on round10 with its defaults must reproduce `42389ca48d48…` exactly.
- **Clean refit:** the same fit on the clean prior mix's ASLLVD and RIT records (corpora `asllvd-text-v1`,
  `rit-text-r6`), with the ASL Citizen gloss map and ASL-LEX 2.0 removed (no key of either is read; the model's recorded
  inputs must name neither). Its tables are compared with `42389ca4`'s (report).
- **Control B:** the `EMPTY_DENSITY` derivation (median of n0 × 24 / F0 over How2Sign c02/c04 train sentences with a
  non-empty official selection, text only) recomputed with r10 and `42389ca4` must give 1.2824 (4 decimals). Then the
  same with r-clean and the clean model gives the clean constant (report; a new config name, RC0 untouched).
- **Bar:** controls A and B reproduce, and the clean model is computed with no ASL Citizen or ASL-LEX input.

## PT5: r-clean, L re-pointed, and the S set's coverage (hard stop)

- **r-clean:** `compositional.training_vocabulary` of the clean prior mix over ASLLVD and RIT train records, seconds
  recomputed from those records only. **Bar 1:** 2,100 ± 21 entries (the plan's count).
- **L re-pointed:** concept map v2.1 targets restricted to r-clean. Report L-closed tokens surviving against the plan's
  493 of 529 (report).
- **S (D5 pending owner confirmation; default 1,600 fresh OpenASL captions):** drawn by SHA-256(`clean-prior-s2|` +
  clip id), at most 2 per video, the first 1,600, from the unread eligible OpenASL captions (every caption any earlier
  read used excluded), excluding any caption whose normalised text equals a clean-mix record's text. Text only.
  **Bar 2:** 1,600 captions can be drawn under these rules.
- **Measured (text only):** content-word coverage and meaning-guard counts on S under R+P+L with r-clean; the number of
  distinct r-clean entries S's selections use (the cache size), and the stage-2 cost recomputed from it at PT6's size.
  **Bar 3:** the recomputed stage-2 cost is within the $130 bound.

## PT6: variance components and P(at least GO-ADEQUATE | C = W) (sets N and K; C0; hard stop)

- **Components:** the draw component from W5's 24-draw per-sentence rows (D20), the caption component from the
  R16/W14b one-draw rows (`a8-r16-r10` against `a0-w14b-r10`, D20), both video-clustered (How2Sign video ids); W's
  one-sample margin over blank from the stored a0 rows (D20; weak evidence, plan 5.2), or from a stored OpenASL one-sample
  W14b read if one exists. Every source's key and SHA-256 are recorded; a missing source is reported, never replaced by
  an invented value.
- **Simulation:** the stage-2 read's P and A conditions as the plan states them (video-clustered two-way bootstrap
  bound and t interval over draw means, both required), under C = W, with ≤ 2 captions per video.
- **P(at least GO-ADEQUATE | C = W)** = P(A, G1, G2, G3 own, G4, W1, W2 and N all pass | C = W), guards entered as
  independent factors: each guard's pass probability under C = W is computed from stored rows where they hold its
  components (W2 from PT2's baseline, N from PT8); a guard that cannot be computed enters at the value the plan states,
  flagged as assumed.
- **Sizes:** in order of cost, 1,600 × 16, 1,600 × 24, 2,400 × 24, 1,600 × 32, 2,400 × 32, 3,200 × 32 (captions × draws).
  The declared size is the first reaching the bar.
- **Bar:** P(at least GO-ADEQUATE | C = W) ≥ 0.80 at a size whose recomputed stage-2 cost is within $130. None: hard
  stop.

## PT7: the clean prior mix and the trainer's refusals (C0; hard stop)

- **Bar:** a dry run of `build_clean_prior_mix.py` on the real sources passes every leak check with zero failures and
  gives exactly the plan's train counts (How2Sign c02 17,945; ASLLVD 5,155; RIT 5,295; ASLLRP plans 1,652; total
  30,047) and no val record in its default form; and every `--release-clean` refusal test for the prior stage and
  `--schedule-steps` test passes under `-W error`, with the RC0 and stage-1 suites still passing.

## PT8: guard N's limit and power (C0; hard stop)

- **Measures:** per state, face-channel velocity RMS (the `face` channel, frame differences × 24, RMS over valid frames
  and dimensions) and blink events per second (upward crossings of 0.5 by the `blink` channel on valid frames, per
  second of clip). Ratio C/W = the ratio of the pooled means over entries; 95% interval by entry bootstrap (10,000, seed
  0).
- **Sibling pairs (stored or round-trip, no new generator):** (i) R16 step 10000 against W14b step 30000, the
  best-of-16 chosen sample of the same D20 entries in the stored no-gains caches (`cache-r16-nogains-r10`,
  `cache-w14b-nogains-r10`); (ii) T-c′ against d2 pre-gain round trips of the same ASLLVD and RIT train clips (PT1's).
- **Limit:** L0 = min(1.4, the largest outer bound max(hi, 1/lo) over both pairs and both measures).
- **Power:** P(N passes | C = W) at 600 entries × 16 samples, simulated from the per-entry variance of PT2's 16 W14b
  samples per entry, with limit L0. If below 0.90, L is raised to the smallest value giving 0.90, capped at 1.4.
- **Bar:** a limit L ≤ 1.4 with P(N passes | C = W) ≥ 0.90 exists. None: hard stop.
