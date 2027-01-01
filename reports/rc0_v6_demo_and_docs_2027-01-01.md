# RC0 v6 demo set and docs gaps (I067), 2027-01-01

Branch `v6-demo-docs` from main `c8b3caa`. Mac only, no GPU, no pod, no spend.

## 1. RC0 demo v6

- **Rendered** 2027-01-01 10:06–10:15 UTC from a clean tree at `c8b3caa` (main), one Blender process at a time under
  `nice`, the ten RC0 demo sentences (v1-01 to v1-10, `scripts/rc0_demo.py` `V1_PAIRS`), with
  `rc_translate.py translate --config rc0 --require-switch --keep-frames`, as RC0 demo v4 was made
  (`renders/rc0-demo-v4/tools/render.sh`). `check-texts`: no match for all ten. Preflight: `form: rc0-candidate-v6`.
- **Reproduction on main:** for each sentence a second `--config rc0` state-only run has the same state SHA-256 and
  selection as the rendered run (10 of 10). Candidate v5's state was made beside it for the motion comparison.
- **Objective checks (10 of 10 pass):** form rc0-candidate-v6 with the switch on (stage-B verdict `788e7403…`); frame
  count equal across record, state, PNG frames and decoded video; renderer acceptance, mirror and deterministic re-render
  true; avatar code digest `5ea19db3…` (unchanged); clean tree; stderr informational only; words and frames equal to
  RC0 demo v4's stored INDEX (`f462f78b…`) and to candidate v5's state; guard v1 verdicts equal to v4's.
- **Motion against candidate v5:** only `body` (8–41 sentence frames, largest difference 0.24–1.90) and `left_hand`
  (every frame: the fingers are held in the margins, largest difference 0.23–1.80, and the finger filter, which runs after
  the freeze, spreads smaller changes to the other frames) differ; every other channel is identical. FL0.1's `frozen_frames`: 4, 1, 15, 10, 6, 2, 4,
  12, 2, 8.
- **Framing (report only; the camera is part of the pinned avatar):** no vertex above the top edge; the most-moving 2% of
  mesh vertices below the bottom edge in 0–58 frames per sentence (v4: 0–58; fewer in v6 on v1-02, -07, -08, -09); a
  vertex past the side edge in v1-03 13 (v4 12), v1-04 2 (2), v1-07 3 (2). In v1-03 it is the left hand at the right edge,
  in v4 as in v6 (frames inspected). A first strict in-frame gate, written before looking, failed 8 of 10 and was found,
  against v4's renders and the frames, to measure the fixed framing rather than anything v6 changed; it was made report
  only and the v4 baseline added. Frames inspected by eye: v1-01 (0, 10, 24, 40, 62), v1-03 (0, 5, 30, 50, 79), v1-08
  contact sheets v4 against v6.
- **R2:** `renders/rc0-demo-v6-2027-01-01/`, `INDEX.json` sha `2e4f7b32d6b5af14665dd264f5ca5b9d8483de9697e358be4811b5f7ede954ef`,
  1,007 objects, 679,325,586 bytes (INDEX `bytes` field 679,122,019), every object re-read against its index. Local
  copies deleted after the verified upload.
- **README GIFs not replaced.** They are generated-against-real clips on D20 How2Sign sentences, captioned as the best
  composition form of November (report only, not adopted). The v6 demo sentences have no real-signer counterpart, so a v6
  clip could not keep that caption accurate.
- Docs: `docs/RC0_DEMO.md` (demo v6 section; v4 section marked kept as rendered), pointers in `docs/MODEL_CARD.md` and
  `docs/RC0_README_DRAFT.md`.

## 2. Docs gaps (I067)

| Item | Old | New | Source |
|---|---|---|---|
| Commits | About 960 | About 1,400 (1,399 at `c8b3caa`) | `git rev-list --count c8b3caa` |
| Python | 1,021 files, about 210,000 lines (70,267 / 77,360 / 56,683) | 1,329 files, about 340,000 lines (package 83,647, tests 126,524, scripts 124,051) | `git ls-files '*.py'`, line counts at `c8b3caa` |
| Tests | About 5,800 | About 10,900 (10,919 collected at `c8b3caa`) | `pytest --collect-only -q tests/`: 10,981 on this branch (its 60 ledger tests and 2 model-card tests added; reviewer's re-collection), no collection error |
| Plan | 6,200+ lines | 7,200+ lines | `wc -l docs/NEXT_PHASE_PLAN.md`: 7,260 |
| Compute | $1,224 … since Oct 20 | same figure, marked as of 2026-11-01, not updated | not re-verified (no repository or R2 source for a current total) |
| Raters | "raters not started / not recruited", "not yet run on real data" | pilot (240 clips) rendered 2026-12-03, one pilot rater (R01) has it, no answers, no rater result; 7 pilot raters, 9 main raters and a Deaf checker still to find | plan, "Road to May 2027" (line 6732); `reviewer_package/recruitment/README.md` |
| MODEL_CARD, ASLLRP row | "Whether it covers this generator has not been asked" | 2026-12-29 reply ("looks basically OK"; read as also covering the clean retrain) and approved wording | plan, "ASLLRP permission confirmed for the clean build (2026-12-29)" |
| MODEL_CARD, attribution | citation only | `ASLLRP_ATTRIBUTION` from `scripts/build_model_card.py`, verbatim, in section 9 | tested (`tests/test_model_card_attribution.py`) |
| MODEL_CARD, clean retrain | 90–130 L40S h ($80–140) | audit's figure (training + one selector read) and the plan's: ≈346 h, ≈$380 ($330–420); minimum ≈125–155 h ($135–170); first stop/go ≈$8 | `reports/release_licence_audit.md`; `reports/research/clean_retrain_plan.md` §6 |

Note: the clean-retrain plan states the minimum path as "≈ $130–170" in its summary (line 48) and "≈ $135–170" in its
cost table (line 319); the model card uses the table.

### Declared-read ledger

`reports/declared_reads.json`, built by `scripts/build_declared_reads.py build --store r2` (verdicts read from R2), checked
offline by `scripts/build_declared_reads.py check` and `tests/test_declared_reads.py` (60 tests: every rule SHA-256
matches the file on disk, the declared time is the rule's own line in its first 4,000 bytes, the adopted reads' rule and
verdict SHA-256 and keys equal RC0's pins in `scripts/rc_translate.py`, tampered, dropped or reordered rows are caught,
and the outcome rules are tested). 18 reads with standalone rule files, 2026-12-20 to 2026-12-30: 6 adopted (W2(b), timed
vocabulary, timing floor and cap, meaning pack, lexical-miss confirmation, wrist freeze stage B), 7 failed (W5, stacked,
L1 v1, v2, v3, lexical-miss read, hand transfer), 2 passed (vocabulary gate v2, wrist freeze stage A), 1 decided (W3),
1 unresolved (tokenizer round trip), 1 stopped without a verdict (modality read), 0 void. Every verdict that records its
rule's SHA-256 records the file on disk. Cost is recorded only for W3 (about $1.3, plan); the others are not recorded in
the repository. One declared set rule (dm70 fresh sets). Not listed, with reasons in the file: reads whose rule is a plan
section (October–early December and the lever 2/3 read), the slot-substitution read (rule on a branch, not on main), and
undeclared drafts.

Independent review (doc diff, every number checked against the repo and R2): 1 blocking finding (the `left_hand`
difference was called small; fixed above), 4 non-blocking (test count 10,981 on the branch; "confirmed" softened to
the reply's words; two rule-like files added to the ledger's not-listed reasons; README's open item on attribution
wording updated). The README's "Status on 2026-11-01" banner is stale and was left for a separate pass.

Tests under `-W error`: the ledger, attribution, RC0 candidate (v1–v6), rc_translate, meaning trace v2, recruitment kit
and avatar v2 suites, 472 passed. RC0 pins (`configs/`) unchanged; avatar digest `5ea19db3…`.
