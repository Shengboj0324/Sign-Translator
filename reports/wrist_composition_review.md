# Independent review: wrist composition research (branch `wrist-composition-research`, commit `d156217`)

Written 2026-12-29 19:21 UTC. Adversarial review **before** any GPU read is declared. Scope: the code
(`signtranslator/generation/wrist_composition.py`, `scripts/wrist_comp/`, `tests/test_wrist_composition.py`), the decomposition
claims (`reports/wrist_composition_research.md` §§1–4), the DRAFT two-stage read (§5), its compatibility with the held fresh-baseline
rule (`fresh-baseline-read` @ `4d926c1`, `reports/fresh_baseline_rule.md`), and RC0's pins.

What the reviewer did (Mac, `nice`, one BLAS thread, no pod, no GPU): read every changed file line by line; reran the tests with
`-W error`; recomputed the headline numbers from the stored per-sentence rows (`dec_*.json`, `r2_*.json`, `r3_*.json`, `spot_*.json`,
D20 only); fuzzed the window nesting; ran 24 source mutants; wrote 17 adversarial tests. **No fresh DM70 dev or test text, state or
report was opened; nothing on C20, the reserve, rater draws, How2Sign test or c00 was read.**

## Verdict

- **Code (D1 travel trim, D3 final lengthening): correct for what it does.** No bug found in the trim or the lengthening; the "same
  length" claim holds by construction (the sign-fitted plan depends only on the words' weights, `compositional_grammar.fitted_plan`,
  and every D20 trim variant has the base's frames). The weak-hand hold (D2, not in the read) has one defect (N5).
- **The test suite was weak: 15 of 24 mutants survived it**, including every semantic property of the trim (distance to the sign pose
  vs step size, every wrist vs any wrist, the inclusive threshold, untracked frames). With the review's tests, 24 of 24 are killed.
- **Headline numbers reproduce exactly** (table below).
- **RC0 untouched; the new code is opt-in.**
- **The DRAFT read plan is not ready to declare: five blocking findings (B1–B5).** Two would make the read wrong or impossible as
  written (B1 the fresh-baseline embedding does not fit; B2 the engine would serve B's state as A1's); one makes its power claim wrong
  (B3); two make the pre-registered text misdescribe what will be judged or what was done (B4, B5).

## Reproduced (D20, 498 sentences with words, one draw)

| Claim (report) | Recomputed | |
|---|---|---|
| RC0 v5 raw pooled / left / right 1.660 / 1.706 / 1.615; real 0.878 / 0.720 / 1.040 | 1.6604 / 1.7056 / 1.6151; 0.8778 / 0.7203 / 1.0400 | equal |
| Length 1.39× real | 1.386 (frame sums) | equal; the mean of per-sentence ratios is 1.56 |
| Left path shares: joins 41.1%, lead 10.7% (7.0% of steps, 2.61 sw/s), sign 41.7%, trail 6.6% | 41.1 / 10.7 (7.0, 2.61) / 41.7 / 6.6; right 31.0 / 12.2 (2.81) / 49.1 / 7.7 | equal; region sums equal the whole-clip sums on every sentence |
| Margins 25% of native core frames (47.7 of 193), 30% of native path (lead 18%, trail 12%) | 24.7%, 47.7 of 193.0; 17.7% / 11.6% | equal |
| One-handed 42% of uses; their native left wrist 0.72 sw/s | 42.2%; 0.723 | equal |
| Trim τ 0.2: pooled −6.5%, left −5.4%, right −7.6%, same length | ×0.9353 / 0.9456 / 0.9245; frames equal on every sentence; 7.5 margin frames cut per sentence | equal |
| τ 0.2: margin +0.006 [−0.001, +0.013], specific +0.013 [+0.004, +0.022], spotting −0.009 [−0.017, −0.001] | +0.0061 [−0.0012, +0.0135], +0.0128 [+0.0036, +0.0224], −0.0092 [−0.0174, −0.0009] | equal (own bootstrap) |
| τ 0.2 + D3: specific −0.010 [−0.022, +0.003] | −0.0096 [−0.0218, +0.0029] | equal |
| Projection 1.518 / 1.605 / 1.432 (ledger × D20 ratio) | 1.623013 × 0.9353 etc.; ledger and span constants equal `wrist_drift_ledger_v5.json` and `W5.SPAN` | arithmetic right; meaning disputed (B4) |
| Exactness: 60 sentences bit for bit against `compose_at` | 60 `check_equal: true`, 0 false | equal |

Also checked: the stored a10 shard's texts equal the D20 plan rows' texts on 500 of 500 (not asserted in code: N3); its derangement
has no fixed point and no same-text pair; rounds 2 and 3 reproduce the same base likelihoods (max difference 1e-5, rounding).

## Blocking

### B1. The stage-B read cannot embed the held fresh-baseline arms as written

`reports/fresh_baseline_rule.md` (held, 4d926c1) says the next declared adoption read on `dm70-fresh-v1-test` embeds R+P+L (v5), R+P
(v4) and official on **the same sentences and draws**, with **16 draws, 201–216**, whose stacked and timed caches are pinned
(`MPR.TIMED_CACHES`) plus a 290-entry extra cache per draw, and a one-time real/blank reference on a freed pod. The wrist plan §5.4
instead specifies **32 fresh draws in a new seed range** and only B, the chosen arm and margin 0. These conflict:

- Draw identity: the baseline's v5/v4 words come from the pinned caches of draws 201–216; "32 fresh draws" have no such caches. One
  read cannot use both.
- Budget: the baseline alone is 4.6–5.9 L40S-h per draw (5,949 reads/draw at 1.8–2.6 s, plus 1.6 h cache). Adding A1 and margin 0
  (about 2,000 reads each, none copies) makes it about 6.6–8.8 h per draw. At 16 draws: about 106–141 L40S-hours (≈ $115–155) plus
  the reference and smokes, and pod 0 holding 4 draws runs 26–35 h, at or beyond the 30 h per-pod budget. At 32 draws it is about
  210–280 L40S-hours and 46–62 h on the busiest pod (7 draws): outside the budget under the $6/h cap (five L40S).
- §5.6's own estimates (110–150 L40S-h for 32 draws of 2 forms + blank; 20–30 L40S-h for stage A) are below the baseline read's
  measured rates: stage B alone (B, A1, margin 0, blank) is about 180–240 L40S-h at 32 draws, stage A about 35–45 L40S-h (8 draws × 927 × 4 forms
  + two blank lengths, plus each draw's cache).
- The baseline machinery's store guard **refuses `dm70-fresh-v1-dev`** (its §1, tested). Stage A needs a separate, tested guard mode
  that opens dev and still refuses test until stage A's verdict is stored.

**Fix:** pick one draw design for stage B and rewrite §5.4–§5.6 to it. Recommended: the baseline's 16 draws 201–216 (its power
analysis shows the margin's SE is held by the 230 episodes, not the draws), the arm and B composed by the same engine, margin 0
**dropped** from stage B (it is W5's calibration lever, already declared, and costs ~2,000 reads per draw), the reference read once as
the held rule says. Stage A's seed range must then be disjoint from 201–216. Recompute cost and wall time from the baseline's
measured rates, and add the dev-only guard mode with a test.

### B2. The read engine would serve B's state as A1's

`meaning_pack_read.state_key` is `(words, groups, frames)`, and both `compose_forms` (its `done` cache) and `copy_source` reuse a state
for forms with equal keys. A1 is, by design, B's words and B's frames (§5.2: "B's plan and frames exactly"). Plugged into this engine
unchanged, **A1 would be composed once as B and copied**: every A1 − B difference is exactly 0, the primary "passes" vacuously and the
wrist aim fails (or, if the wrist is read on a separately composed state, the two halves of the verdict read different states).

**Fix:** the composition variant (trim τ, lengthening factor) must be part of the state key and of `copy_source`; a test that A1's
state differs from B's on the sentences whose windows change and that no read of A1 is a copy of B; a mutant that drops the variant
from the key must be killed. The same applies to the entry point: `rc_translate`'s compose checks compare against `compose_at` bit for
bit, so a candidate v6 needs a trim-aware engine (N9).

### B3. The power claim ignores episode clustering; the spotting guard is the likely failure

§5.5 computes SEs as per-sentence SD / √2,000 plus a draw term (margin 0.0025, spotting 0.003) and claims the spotting guard passes
with about 0.94. But the bootstrap it pre-registers resamples **videos** (230 episodes on DM70 test, ~8.7 captions each), and the
baseline read's own power analysis models a cluster share of 0.2–0.5. With the report's own inputs (per-sentence SDs 0.084 / 0.106 /
0.093, W5's per-draw SDs 0.009 / 0.013, 32 draws) and a normal approximation:

| Cluster share | Margin SE | Specific SE | Spotting SE | P(spotting guard passes) if D20's −0.009 transfers |
|---|---|---|---|---|
| 0 (the report's) | 0.0025 | 0.0029 | 0.0031 | 0.94 |
| 0.2 | 0.0034 | 0.0041 | 0.0040 | **0.76** |
| 0.5 | 0.0044 | 0.0055 | 0.0051 | **0.56** |

(two-sided 95% bound; if the guard is one-sided 95%: 0.97 / 0.85 / 0.68). The primary and the specific guard stay near 1. DM70
captions are short (3.8 signs for v5, vs about 9 on D20), so per-sentence recall differences are coarser and the true spotting SD is
likely larger than D20's. Stage A compounds it: the eligibility rule needs a dev **point** estimate ≥ −0.012; with 927 sentences and 8
draws, P(point ≥ −0.012 | true −0.009) ≈ **0.63–0.69**, so about a third of the time A1 is ruled ineligible by dev noise alone.
Jointly, if D20's effects transfer exactly, A1 is adopted with probability of only about 0.4–0.5.

**Fix:** rerun the power with the baseline read's simulation (`reports/fresh_baseline_power.json` machinery: DM70 test's episode
structure, cluster share 0.2 and 0.5) for A1's primary, specific and spotting differences, and for stage A's eligibility; state the
resulting probabilities of each stage-A outcome and of adoption in §5.5 before declaring. If the owner wants a higher chance, the
levers are the eligibility thresholds (e.g. spotting point ≥ −0.015 or an interval rule), not the guard bar.

### B4. The release-bar framing does not match how the ledger will judge it, and the plan's own rule predicts A1 is not chosen

- `wrist_guard_history.ledger` sets `latest_level` to **the adopted arm's level on its own read's set**. If A1 is adopted from a
  DM70-test read, the release bar is judged on A1's DM70 levels, **not** on "v5 ledger (OpenASL) × D20 ratio". §0 and §4.1's "projected
  1.518 / 1.605 / 1.432, all inside the span" therefore say nothing about the bar; DM70's base level is unknown (the fresh baseline
  that would measure it has not run).
- Even taking the projection at face value, the left reading 1.605 is inside the span by 0.010, **less than delta (0.01763)**. §5.3
  rule 2 chooses A1 only if all three dev means are inside by at least delta, so the projection predicts rule 2 **fails** for A1.
  Rule 3 needs A2 eligible, but A2's D20 specific point (−0.010) is below the −0.005 eligibility threshold. The projected path is
  rule 4: A1 read at stage B labelled "does not reach the span". §5.5's "which is why stage A prefers A1" misdescribes the rule.
- The 0.010 headroom is also smaller than the transfer uncertainty (D20 → OpenASL → DM70, short captions, a seen host).

**Fix:** state in §0, §4.1 and §5 that the projection is not the ledger's level; give the expected stage-A outcomes under the
projection (rule 4 is the modal one); state that no D20 figure supports "release bar met". Keep rule 2's use of dev's own levels (it
is consistent with the ledger's mechanism), and say so.

### B5. The selection history in the pre-registration text is wrong

§6 says τ "was not tuned on the instruments beyond the four values shown (0.05, 0.1, 0.15, 0.2), all motion-only before any read".
In fact τ 0.1 and 0.2 were read by v1 and recogniser v2 in rounds 1–2, and **τ 0.15 and the asymmetric trims were added in round 3
after those reads** (`read_round3.py`'s docstring). About 16 arms were read on **one D20 word draw**, and τ 0.2 was chosen because it
is "the only trim with spotting clear of −0.02", the same bar as the stage-B guard. The bracketed D20 intervals are sentence-only:
with W5's per-draw SDs (0.009 nats, 0.013 spotting) a one-draw estimate's uncertainty is roughly 2–3× wider (τ 0.2 spotting about
−0.009 ± 0.027), so the τ 0.2 vs 0.15 choice is not resolved on D20. The selection bias on the chosen arm is probably small (the τ
family is paired on one draw and monotone in τ), but the pre-registration must say what was done.

**Fix:** correct §6 (which values were read, when τ 0.15 was added, how τ 0.2 was chosen, the number of arms read on the one draw);
label the D20 intervals "sentence resamples only, one draw; draw variance not included" in §0, §4.2 and §4.4; keep τ fixed at 0.2
for both stages (as the plan does) so no further selection happens on dev.

## Non-blocking

- **N1. Window nesting can fail.** `travel_trim_window` raises unless lo ≤ lo0 ≤ hi0 ≤ hi. When `sign_core` widens a short window to
  a `min_seconds` floor (post-S2 A3 pronouns), the margin-0 and margin-0.1 windows are widened from different starts and need not
  nest: a fuzz of `round15_stage2.sign_core` found 464 violations in about 10,000 floored cases, 0 in 20,000 unfloored ones. RC0 v5's
  fractions carry no `min_seconds` and no `activity` entries (checked), so the read as planned cannot hit it, but a future bundle
  would crash the pod. Fix: clamp lo0, hi0 into [lo, hi] (or fall back to the untrimmed window) in a library helper, with a test.
- **N2. Two spotting definitions are mixed.** Round 1 (`spot.py`: margin 0, τ 0.1, hold, final lengthening) scored own-word recall
  only; rounds 2–3 scored own − next-sentence recall (the guard's). Own-only drops are about 1.5× the guard's (τ 0.2: −0.0135 vs
  −0.0092; τ 0.15: −0.032 vs −0.020). §4.4's τ curve and the calibration "−4.6 local vs −4.7 declared" (W5's guard reading) mix the
  two. Fix: rescore round 1 as own − next (cheap, CPU) or label the column; restate the calibration.
- **N3. Text alignment is not asserted.** `read_v1.py`, `read_round2.py` and `read_round3.py` index the a10 shard's texts by the plan
  row's position. They do align (500 of 500, checked here), but nothing checks it. The pod job must assert text equality per sentence.
- **N4. Trim semantics worth stating.** (a) "Every valid wrist" couples the hands: a generated weak hand that drifts (the report's WE)
  cuts the dominant hand's approach too. (b) Untracked frames count as near, so the walk continues through them. (c) The walk stops
  at the first far frame even if earlier frames come back near. (d) The distance is to the sign's first/last pose, not step size.
  All four are now pinned by tests; (a) is a design choice to note in §4.
- **N5. Weak-hand hold: untracked source frame.** If the perseveration (or anticipation) source frame has an untracked left arm, its
  zero payload is copied onto tracked frames and the state fails validation (zero 6D rotation, `ValueError`). Recorded as a strict
  xfail. Fix: take the source from the nearest tracked frame, or skip the run. D2 is not in the read.
- **N6. Cosmetic.** `final_lengthening` keeps the plan's `body_planned` and `scale` from before the lengthening; `FPS` in the module is
  unused.
- **N7. Spotting-guard sidedness.** "95% lower bound" (inherited from the L-confirm rule) does not say one- or two-sided; the pass
  probability moves 0.56 → 0.68 between them (B3). State the sidedness as the code computes it.
- **N8. The project-wide wrist guard is not binding for this lever.** For a lowering lever, `side_rule` fails only if a reading starts
  inside the span and falls more than delta below its bottom (right: below about 0.78). The binding wrist criterion is the wrist aim
  (upper bounds of pooled and left differences below −delta), which A1 meets with large room (D20: −0.107 / −0.093 sw/s against
  −0.017). Say so in §5.4 so readers do not read the guard as a constraint.
- **N9. One implementation of the trim.** The trim loop is duplicated in five scripts (`decompose.py`, `read_v1.py`, `spot.py`,
  `read_round2.py`, `read_round3.py`). Move it into the library (e.g. `wrist_composition.trim_pieces(material, states, cores0, tau,
  tau_trail=None)`, applying N1's clamp), test it, and have the pod job and any candidate v6 entry point call it. T* floors must stay
  computed on the margin-0.1 windows (so A1 keeps B's plan), and that must be asserted.
- **N10. Choice rule 2 reads dev's raw means at 8 draws.** Those levels carry sampling error near the span's edge; acceptable, but
  §5.3 should say rule 2 compares point estimates.

## Hygiene of the DRAFT plan (§5), what is right

- Dev before test, disjoint by ISO week (`reports/dm70_fresh_set_rule.md`), so selection on dev does not bias the test estimate.
- One arm at test: no multiplicity at stage B. τ is fixed at 0.2 before either stage; stage A only chooses A1/A2/no-go mechanically.
- Thresholds, guards and bars are written down before any fresh read. Required: declare both stages in **one** commit, and have
  stage B's job read the stored stage-A verdict's choice field and refuse if it is absent; no edit between stages.
- Test, dev, C20, the reserve, rater draws, How2Sign test and c00 were not opened by the research or by this review.

## RC0 pins and opt-in

- `git diff main...d156217` adds files only; nothing under `configs/` changed. `rc_translate.lmiss_code_misses()` and
  `mpack_code_misses()` are empty; `rc_translate.avatar_code_digest()` is `5ea19db3…` (= candidate v5's `code_digest`).
- `wrist_composition` is imported only by `scripts/wrist_comp/` and the tests.
- `tests/test_rc0_candidate_v4.py`, `test_rc0_candidate_v5.py`, `test_avatar_v2.py`, `test_rc_translate.py`: pass with `-W error`.
- The whole suite (`tests/`, 489 files, with this review's file) passes with `-W error` (exit 0; one strict xfail, N5).

## Mutation run

`scripts/wrist_comp/review_mutants.py` (loads each mutant in place of the module through a temporary pytest plugin; the repository is
never edited). 24 mutants.

| Suite | Killed |
|---|---|
| `tests/test_wrist_composition.py` (the branch's) | **9 of 24** |
| + `tests/test_wrist_composition_review.py` (this review) | **24 of 24** |

Survivors of the branch's suite: trim `<=` → `<`; trim lead and trail measured as step size instead of distance to the sign pose;
every wrist → any wrist; no valid pair → cut; reference validity ignored; `final_lengthening` on the last core instead of the last
non-empty one; floor instead of round; `core_spans` ignoring the lead; `clip_wrists` mean instead of median midpoint; hold
anticipation from the following sign's last frame; medoid → argmax; joins not re-bridged; re-bridge weights including the endpoints;
validity ignored after the hold. (The branch's trim test gives both wrists the same path and has no step that is small but far, which
is why the step-size and any-wrist mutants survive.)

## Files

- `tests/test_wrist_composition_review.py`: 17 tests (16 pass, 1 strict xfail for N5), `-W error`.
- `scripts/wrist_comp/review_mutants.py`: the mutation run.
- Recomputation scripts and the nesting fuzz (local, not committed; D20 rows): scratchpad `review/recompute.py`,
  `review/recompute_v1.py`, `review/fuzz_nest.py`.
