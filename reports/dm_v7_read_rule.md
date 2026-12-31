# Candidate v7 read (v6 + the DailyMoth news word bank): rule (two stages)

**Declared: PENDING.** This is a draft for independent review. Nothing has been read, and no read code exists yet (section 10). The
rule is declared with both stages together, after review and its fixes. From then on every job is given this file's SHA-256 as
`DM_DECLARED` and runs from a bundle frozen at the declaring commit (`make_bundle_at.sh`, launched with `BUNDLE=`, never `POD=`, with
`GPU_STRICT=1`).

This is an evaluation only; nothing trains. It follows the left-margin freeze read's two-stage pattern (`reports/wrist_freeze_rule.md`,
declared 2026-12-30 00:40 UTC, `8eb6f61f…`). The design is `reports/research/dm_news_word_bank.md`; what was built and checked is in
`reports/dm_news_bank_build.md`.

## 1. Question

On the DailyMoth news captions, is RC0 candidate v6 with the news bank fill (candidate v7) **non-inferior** to candidate v6 on
instrument v1's likelihood margin over each form's own blank, with every guard kept, while signing more of the captions' content
words?

If so, the bank joins RC0 as candidate v7 (`configs/rc0/candidate_v7_dm.json`; RC0 v6's pinned files stay untouched). It is switched
on only by the stage-B verdict, whose SHA-256 is then pinned in code (`DM_VERDICT_SHA256`, next to `DM_INDEX_SHA256` and
`DM_RULE_SHA256`). It is licensed non-commercial only (DailyMoth-70h, CC BY-NC 4.0).

**What the read can and cannot show (stated before any read).**
- The bank's benefit is *meaning*: content words that v6 leaves unsigned now get a sign. The deciding reader cannot show most of it.
  - Instrument v1 is a How2Sign-text reader. It can write only **56.6%** of the words the bank adds on the development text (112 of
    198; `reports/dm_bank_dev_coverage.json`).
  - At the failure taxonomy's read-back rate (11.2% of signed words), those words are worth about **+0.30 content-recall points**.
    That is arithmetic, not a measurement.
- So the decision is **no harm plus a coverage gain**:
  - non-inferiority on the primary margin, with the usual guards;
  - the gain itself is a text-level precondition (section 5): v7 signs more content words and unsigns none.
- Content recall and the changed-subset readings are reported, and the changed-subset margins are also guards.
- **A news-capable reader would be needed to show the benefit.** No reader in this read is one, and a failure to show superiority
  here says nothing about whether the added signs carry meaning. The fluent-signer audit (section 9) is the only human check of the
  signs themselves.

## 2. The lever and the forms

**B, the bank fill** (`dm_bank.bank_fill`, applied by `scripts/rc_dm_bank.py`):
- It runs after candidate v6's R+P+L selection, as `popsign_vocab.fill_popsign(rows, text, table, via="dm-bank", prefix="dm:")`.
- It touches only single tokens that v6 leaves unmatched, under L's guards: names, modal spans, L's fixed phrases, passive spans and
  ambiguous forms.
- A token inside one of the bank's own fixed phrases (`dm_bank.FILL_PHRASES`, section 3) is left unfilled.
- A filled token gets a spotted exemplar of the channel host's own signing (word-cache state format) and is composed like an admitted
  entry at T*'s frames. Candidate v6 then applies FL0.1 and the finger filter.
- Bank index: `s3/index.json` `8e8a7c0f6dbe5abbfba0028ceeee7febf903a08d49b7c2b79f2dcd8d3bf72a63` (533 words, 5,830 exemplars; gate
  `d6b0d240…`, leak check `af785489…`: 7,021 captions checked, 0 blocked).
- **Draw k** composes each bank entry's exemplar of rank `k mod n` (`dm_bank.draw_instance`). Every v6 word keeps v6's own draw-k
  state.
- **A sentence the fill does not change is candidate v6's, bit for bit.** The control checks the state digests, and that sentence's
  v7 − v6 difference is exactly 0.

| Form | Stage A (dev) | Stage B (test) | Source of the reading |
|---|---|---|---|
| v6 (R+P+L+FL0.1), the base | stored | stored | FL0.1's stored readings (A: draws 221–228; B: draws 201–215), re-verified by the reproduction check |
| v7 (v6 + B) | read, changed sentences only | read, changed sentences only | this read; on unchanged sentences, v6's reading copied (difference 0) |
| v5 (R+P+L), v4 (R+P), official | no | stored, reported beside | FL0.1 stage B and the held fresh baseline |
| real, blank at the real length | no | stored, reported beside | the fresh baseline's one-time reference |

- **Reproduction check (both stages, each pod, before any v7 reading).** The pod re-composes and re-reads v6 on the first 32 changed
  sentences of each of its draws.
  - Each must match the stored v6 state digest exactly.
  - Each must match the stored own, partner and blank likelihoods within 1e-3 nats.
  - Otherwise the read is **void**: written, no figure, not retried under this rule.
  - This is what licenses reusing the stored readings.
- **The blank at v7's own length** is read for each changed sentence. v7's frames differ from v6's there, and each form's margin is
  over its own blank.
- **Texts.** Every reader's reference and deranged partner are the plan's, sentence by sentence (the engine's order checks).

## 3. Fixed before stage A (text-level; already committed)

- **`dm_bank.FILL_PHRASES`**: "at least / most / last / all / large / best / worst / first", "at stake", "of course", "kind of",
  "sort of", "a lot", "lots of", "as well", "so far", "by far", "no longer", "as long as", "right now / away", "all right",
  "by means of", "by no means", "means of", "a / the means", "I mean", "you know", "pronounced dead", "be / been / being / was / were
  tried", "tried as", "in charge", "on behalf", "in terms of", "in order to", "in place", "take / takes / took / taking part",
  "look forward".
  - On the development text it removes 12 of the bare fill's 210 uses: *least* 10, *pronounce* 1, *try* 1.
  - **Disclosure:** the list was written after looking at the development text's fills, so stage A's coverage is not independent of
    it. Stage B decides.
- **`dm_bank.FILL_HOMOGRAPHS`** (filled, flagged for the signer audit, deciding nothing here): bank, bond, check, content, degree,
  guard, lie, march, mean, rule, sentence, state, toll, try.
- The code pins: `dm_bank.py` and `rc_dm_bank.py` digests, and the config's canonical SHA-256 (`CANDIDATE_V7_DM_CONFIG_SHA256`).

## 4. Sets, draws and the store guard

| Stage | Set | Captions | Clusters | Changed by B (text only) | Draws | Pods |
|---|---|---:|---:|---:|---|---|
| A | `dm70-fresh-v1-dev` `40af85a6…` | 927 | 48 episodes | 180 (19.4%, measured) | 221–228 (8) | 2 |
| B | `dm70-fresh-v1-test` `e637ff87…` (+ FLEURS `95f3e82b…`, report only) | 2,000 (+450) | 230 episodes | about 390 (estimated from dev; counted by the plan when stage B starts) | 201–215 (15) | 3 |

- **Stage A's store** opens the dev set, the FL0.1 stage-A prefix (read-only) and the bank's `s3/` keys. It never opens the test set
  or FLEURS (`stage_guard` mode A).
- **Stage B's store opens no key of the fresh-set prefix until stage A's stored verdict says go**, as in the FL0.1 read. Stage B's job
  first runs `stage-a-go` under `DM_DECLARED` and stops (status 4) otherwise.
- **The bank's exemplars come only from training-safe episodes.** Their episodes and broadcast days lie outside the 278 frozen
  evaluation episodes (`dailymoth.guard_training_records`), and their captions passed the guarded leak check.
  - The pod refuses any exemplar key outside the bank's prefix (`rc_dm_bank.exemplar_states`).
  - It also refuses any DailyMoth mirror key (`dailymoth.guard_key`).
- **Second use of the test set.** The test set's captions were read once before, for FL0.1's decision. That read's v6 numbers are
  public; v7 has never been read. Nothing from that read informed the bank: the gate, thresholds and spotting used training-safe
  episodes only, and the bank-dev split is a split of training-safe episodes.

## 5. Preconditions (text only; refused before any reading if one fails, both stages)

- **Coverage:**
  - v7 signs a larger share of the reference's content words than v6 on the stage's set;
  - no content word v6 signs is unsigned by v7, in any sentence;
  - no planned v6 sign is changed (`rc_dm_bank.dm_form` refuses otherwise).
  - Dev, measured: 54.5% → 59.2% (+4.7 [4.1, 5.3]).
- **Meaning guard v2:** v7's critical-item completeness is not lower than v6's, and no sentence loses a critical item v6 carries or
  gains a conflict.
- **Pins:**
  - the bank index `8e8a7c0f…`, the gate `d6b0d240…` and the leak check `af785489…`;
  - the `FILL_PHRASES` digest;
  - no exemplar from an evaluation episode or broadcast day.

## 6. Instruments and measures

- **Instrument v1** (`back-translator-kp2d-uwb-ft-v1`: pretrained on YouTube-ASL keypoints, fine-tuned on How2Sign text):
  - per-token likelihood of the own caption, of the deranged partner and of the blank at each form's own length;
  - beam-4 hypotheses for BLEU and content-word recall.
- **Recogniser v2** (ASL Citizen plus ASLLVD): own-word recall and next-caption recall.
- **The six wrist readings** (`keypoint_statistics.wrist_speed`, raw and 3 Hz).
- **Differences** are v7 − v6, paired per draw and caption: the mean over draws of the mean over captions. Unchanged captions
  contribute exactly 0.
- **Intervals** come from the two-way percentile bootstrap over draws and episodes (`modality_read.resamples`, `twoway`), with 10,000
  resamples.
- **The changed subset** is the captions whose v7 words are not v6's: text only, fixed by the plan before any reading.

**Single-host caveat (binding on how results are read).**
- DailyMoth is a single host, the bank's exemplars are that host's own signing, and the readers saw that host in YouTube-ASL.
- **No DailyMoth-trained reader decides anything here**: no reader trained or fine-tuned on DailyMoth-70h is used at all.
- The v1 / recogniser v2 differences on these captions may still favour host-matched motion over meaning.
- **Real-reference similarity is report only.** It is the keypoint DTW of v7's and v6's changed sentences to the stored 224-px real
  clips, and it is inflated by construction: the exemplars come from the same signer as the real clips.
- The verdict carries the estimand label "seen host, single signer, host's own exemplars".

## 7. Stage A: go or no-go (`--stage A verdict`)

The thresholds below apply to point estimates of v7 − v6 on the 927 dev captions. Intervals are reported beside them.
- margin ≥ −0.015 nats; sentence-specific margin ≥ −0.015;
- changed subset: margin ≥ −0.04, sentence-specific margin ≥ −0.04;
- spotting (own − next) ≥ −0.02; BLEU ≥ −0.50;
- each raw wrist difference (pooled, left, right) ≤ +delta (0.01716 / 0.01763 / 0.02031).

**Go** if all of them hold, the preconditions hold and the reproduction check holds.
- **No-go** otherwise: stage B does not run, and the bank is closed under this rule.
- Nothing is adopted at stage A, and no stage-A caption enters stage B.
- **Void** (a control that did not hold, a failed reproduction check, a smoke, another plan, words or lengths differing between
  draws): the verdict is written with no figure and counts as no-go.

## 8. Stage B: the decision (`--stage B verdict`)

On the 2,000 natural captions, v7 − v6:
- **Primary:** likelihood margin over each form's own blank. Its one-sided 97.5% lower bound (`lower_adjusted` at 0.025) must be above
  **−0.015** nats (non-inferiority). A bound above 0 is reported as superiority and decides nothing more.
- **Guards:**
  - sentence-specific margin: lower bound above −0.015;
  - **changed subset, margin: lower bound above −0.04**;
  - **changed subset, sentence-specific margin: lower bound above −0.04**;
  - BLEU (paired corpus BLEU): lower bound above −0.50;
  - spotting (own − next recall): `ci95[0]` above −0.02;
  - **the project-wide wrist guard** (`wrist_guard_history.side_rule`, delta = 2.5% of the span's width, raw readings decide, 3 Hz
    reported).
- **Adopted** if the preconditions, the reproduction check, the primary and every guard hold. The verdict carries `adopted`,
  `superior`, `decision` `[R+P+L+FL0.1+B, R+P+L+FL0.1]`, the checks, the ledger row (v7's raw levels and whether each is inside the
  span), the bank index SHA-256 and `FILL_PHRASES`' digest.
- **Refused, nothing written:** another rule or code in a draw's control, a draw missing, a set not at its size, or stage A not go.
- **Void, written, no figure, not retried:** the engine's `void_reasons` or a failed reproduction check.

**Why −0.04 on the changed subset (and not L's −0.03).** The changed subset here is about 390 captions, against L-confirm's 944. Its
standard error is about 1.56 times L's, so the margin is scaled to keep the guard's power at truth 0 near L's (section 11). The
whole-set primary keeps the project's −0.015.

**Report only:**
- content-word recall of v1's output, on all captions and on the bank-signed words, split into words v1 can and cannot write (the
  How2Sign train-caption vocabulary);
- each measure on the changed subset;
- the readings of official, v4 and v5 beside;
- real − v7 and real − v6;
- real-reference similarity (section 6);
- FLEURS;
- per-word figures for the flagged homographs and the names the fill signs.

## 9. Before stage B: the fluent-signer audit (precondition for adoption, not for the read)

- Each of the top 100 bank words by dev use gets a side-by-side clip: the medoid exemplar on the RC0 avatar, and the source clip span.
  The audit form asks one question per word: is this the sign for the English word in its caption sense? (yes / no / unsure, plus a
  comment.)
- **Words judged "no" by the audit are removed from the index before stage B.** The removal is a new index with its own SHA-256,
  pinned by an addendum to this rule that changes nothing else. A word removed this way is never filled.
- If the audit is not complete, stage B does not start.
- Stage A may run before the audit; its go decides nothing about adoption.

## 10. Code to be built (after review of this design; none exists yet)

- **`scripts/dm_v7_read.py`**, both stages: plan, reproduction check, draws, verdict. It is built on `scripts/wrist_freeze_read.py`'s
  engine and stage guard, with v7 as the arm and the stored v6 readings as the base.
- **`runpod/fleet/dm_v7_read.sh`**: smoke first; phases `draws`, `verdict`, `stage-a-go`.
- **`tests/test_dm_v7_read.py`**: both stages end to end on a local store, through each verdict, plus mutants.
  - A copied v6 state counted as v7 is refused.
  - A failed reproduction check gives void.
  - Stage B refuses before stage A's go.
  - An exemplar key outside the bank's prefix is refused.
  - An unpinned index is refused.
  - Thresholds and guards are constants in code, never read from a stored file.
- **A power simulation** on the dev structure (`reports/dm_v7_power.json`), committed before declaration.

## 11. Power (planning estimates; the simulation in section 10 replaces them before declaration)

The per-changed-sentence spread comes from L-confirm's published changed-subset intervals (L also adds signs to unmatched tokens).
- **Margin:** +0.112, lower bound +0.097 on 944 sentences, so a standard error of 0.0077 and a per-sentence sigma of about 0.24.
- **Sentence-specific margin:** a standard error of 0.0087, sigma about 0.27.
- At about 390 changed of 2,000 captions:

| Check (truth 0 on changed captions) | SE | Pass probability |
|---|---:|---:|
| Primary, whole set, −0.015 | 0.0023 | ≈ 1.00 |
| Changed subset, margin, −0.04 | 0.012 | 0.91 (0.71 at −0.03) |
| Changed subset, sentence-specific, −0.04 | 0.0136 | 0.84 (0.60 at −0.03) |
| Joint, the two changed guards (Bonferroni bound) | | ≥ 0.75 |

- At L's effect size (+0.11 on changed captions) every check passes with probability ≈ 1.
- At a true harm of −0.02 on changed captions, the changed margin guard passes with probability about 0.39.
- Clustering differs from L-confirm's: about 1.7 changed captions per episode here, against 1.6 per video there. The simulation
  accounts for this.

## 12. Compute and cost (L40S at $1.09/h; the fresh baseline's measured 1.8–2.6 s per caption-form read)

| Stage | Reads | GPU hours | Pods | Cost |
|---|---|---:|---|---:|
| A | 180 changed × 8 draws = 1,440 v7 reads, plus 256 reproduction reads | 0.9–1.3, plus setup about 1.0 | 2 L40S (4 draws each), about 1.2 h wall | about $2.5–3.5 |
| A verdict | CPU | — | 1 CPU pod, 8 vCPU | < $0.1 |
| B | about 390 changed × 15 = 5,850 v7 reads (4,500–7,500 at 15–25% changed), plus 480 reproduction reads, plus FLEURS report-only (about 70 × 15 ≈ 1,050) | 3.7–6.4, plus setup about 1.5 | 3 L40S (5 draws each), about 2.5–3 h wall, $3.27/h | about $6–9 |
| B verdict | CPU | — | 1 CPU pod | < $0.2 |
| **Total** | | | | **about $9–13** |

- Peak spend is $3.27/h, under the $6/h cap; no pod is over $2/h. No pod waits on another.
- **Not chosen: re-reading every form.** Reading official, v4, v5, v6 and v7 afresh, as FL0.1 did, would cost about $130–170
  (FL0.1's A $18–21 and B $102–134, plus a fifth form) and adds nothing the reproduction check does not secure.

## 13. Launch (after the declaration only)

```
bash make_bundle_at.sh <c> code-dm7-<c>.tgz
for p in 0 1; do BUNDLE=code-dm7-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=100 DCS="SECURE:" bash run_job_pod.sh dm7a-p$p "DM_STAGE=A DM_PHASE=draws DM_POD=$p DM_DECLARED=<sha256> bash runpod/fleet/dm_v7_read.sh" & done; wait
BUNDLE=code-dm7-<c>.tgz CPU=8 DISK=50 bash run_job_pod.sh dm7a-verdict "DM_STAGE=A DM_PHASE=verdict DM_DECLARED=<sha256> bash runpod/fleet/dm_v7_read.sh"
# the signer audit (section 9), then the addendum pinning the audited index, then stage B (the job checks stage A's go again)
for p in 0 1 2; do BUNDLE=code-dm7-<c>.tgz GPU_STRICT=1 GPU="NVIDIA L40S" DISK=100 DCS="SECURE:" bash run_job_pod.sh dm7b-p$p "DM_STAGE=B DM_PHASE=draws DM_POD=$p DM_DECLARED=<sha256> bash runpod/fleet/dm_v7_read.sh" & done; wait
BUNDLE=code-dm7-<c>.tgz CPU=8 DISK=50 bash run_job_pod.sh dm7b-verdict "DM_STAGE=B DM_PHASE=verdict DM_DECLARED=<sha256> bash runpod/fleet/dm_v7_read.sh"
```

**Keys:** `acquisition/2026-10-17-v1/youtube-asl-v1/round20/dm-v7-read/stage-a/` and `/stage-b/` (`inputs/`, `draws/`, `repro/`,
`smoke/`, `void/`, `logs/`, `verdict.json`).

## 14. Selection history and limits (stated before any read)

- **What was seen of the development set:** text only. That is the v6/v7 coverage (`reports/dm_bank_dev_coverage.json`) and the
  fills that led to `FILL_PHRASES`. No instrument has read v7 anywhere.
- **What chose the bank's words:** training-safe captions and motion only. Tier B's rule was declared 2026-12-31 13:00 UTC
  (`1231d0f2…`), with its bank-dev verdict, the gate and the leak check. Its ASLLRP precision is low (0.18 at IoU 0.5; section 3 of
  the build report), and the gate's specificity test is the bank's own. Whether each sign is right is the audit's question, not this
  read's.
- **The test set is read for a second decision** (section 4).
- **One host.** On unseen signers (FLEURS, report only), the bank's words are this host's forms.
- **Automatic readers only.** Neither reader says whether a word's sign is the right one. A news-capable reader would be needed to
  measure the meaning the bank adds.
