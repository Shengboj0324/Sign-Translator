# Vocabulary expansion: a news word bank from DailyMoth training episodes (design), with the PopSign inventory

**Status: design only (2026-12-30).** Mac only, no GPU, no pod, nothing declared. Text and plan counts only: no instrument was run,
and no fresh DailyMoth set (dev or test), C20, rater draw, D20 or How2Sign c00/test text was opened. The only DailyMoth text read is
the train split's captions, filtered at load to the 20,491 training-safe clips (`signtranslator/data/dailymoth.py`); the unfiltered
file was deleted after filtering. Every read plan below is a **DRAFT**.

Artefacts on branch `popsign-vocab-workstream`:

| File | What |
|---|---|
| `scripts/dm_bank_coverage.py`, `reports/dm_bank_coverage.{md,json}` | News bank: bankable vocabulary and the expected coverage on development text |
| `scripts/popsign_vocab_inventory.py`, `reports/popsign_vocab_inventory.{md,json}` | PopSign: 562 glosses against RC0 v6's vocabulary, and the coverage it would add |
| `signtranslator/generation/popsign_vocab.py`, `popsign_curation_v1.json` | The fill pass (lever L's guards, reused) and the per-gloss PopSign curation; the same pass serves the news bank |
| `reports/popsign_framing_prototype.json` | Local extraction of 17 PopSign takes (SHARE, FOOD) |
| `tests/test_popsign_vocab.py` | Guards, curation, the training-safe check |

## 0. Summary

- **RC0 v6's words are v5's** (R+P+L; v6 adds the FL0.1 wrist freeze only). On spent news development captions (the meaning pack
  read's natural and changed strata, OpenASL), v6 signs **61.6% / 63.9%** of reference content words.
- **News bank (DailyMoth train, training-safe only).** 2,561 lemmas occur in at least 5 training-safe captions; 1,530 are not signed by
  v6 today. If every such word got a usable exemplar, coverage on the news development text would rise by **+15.0 / +14.7 points**
  (k = 5), +11.9 / +11.6 (k = 10), +8.1 / +7.9 (k = 20). Under a central yield scenario (40% of 5-caption words to 90% of 50-caption
  words get a usable exemplar) the gain is **+10.4 / +10.1 points**; pessimistic +6.8 / +6.6. On How2Sign train (general domain):
  +11.3 upper bound, +7.3 central. For scale: lever L added +8.5 here and was adopted (+0.048 margin).
- The failure taxonomy on the dm70 development set (`reports/research/failure_taxonomy_dev.md`, branch `failure-taxonomy-dev`) agrees:
  66.6% of its vocabulary-miss events are words with at least 5 training-safe captions.
- **PopSign is not a news lever.** +0.63 / +0.56 points on the same news text, +0.98 on How2Sign train, using 12 / 7 / 67 signs.
  PopSign's value is elsewhere: 26-39% of the content words v6 already signs are PopSign words (multi-signer support for clean
  retraining). The local prototype also shows its selfie framing: one hand per take, forearms rarely solved (appendix A).
- **Cost of the bank pipeline up to the development read:** about **$30-45** (CPU extraction and spotting, 1-2 L40S-hours).
  The confirmation read is about $100-140, 20-28 h on 5 L40S. Total about **$130-190**, inside the $6/h cap with no other pods.
- **Main risks:**
  - **One signer.** The bank is the host's own signing, and the evaluation sets show the same host (section 5).
  - **Spotting yield.** Word bank v1's v3d spotting reached precision 0.47 at IoU 0.5. Most news words have no v3d label, so they need
    the new recurrence spotter (section 3).
  - **Reader coverage.** Reader v1 never writes 36% of the vocabulary-miss words, so part of the gain cannot show on it.

## 1. Inputs

| Source | Content | Licence | Use here |
|---|---|---|---|
| DailyMoth-70h train, training-safe (`dailymoth.training_clips`) | 20,491 caption clips, 35.59 h, 218 episodes outside the 278 evaluation episodes and their broadcast days; mean clip 6.25 s, 7.7 words | CC BY-NC 4.0 | Bank material (this design) |
| DailyMoth raw videos of the same 218 episodes | full-frame episode videos (the clips are small crops) | CC BY-NC 4.0 | Extraction source |
| PopSign v1.0 + v2.1 (R2) | 562 isolated signs, about 48 Deaf signers each | CC BY 4.0; continuous recognition and sign-to-English translation listed as unsuitable uses | Appendix A only |

The filtered training prefix `acquisition/2026-12-29-v1/dailymoth-train-filtered/` is **empty today**. Its builder exists
(`scripts/build_dm70_train_filtered.py`, the only reader of the full mirror) and has not run. It is stage S0 below.

## 2. Expected coverage (text and plans only; `reports/dm_bank_coverage.md`)

A lemma is **bankable at k** when at least k training-safe captions contain it. Function, stop, modal and negation words, numbers and
single letters are never bankable. The fill is the same pure pass as PopSign's, with the same guards: it acts only on tokens v6 leaves
unmatched, after L, and never on names, modal spans, fixed phrases or ambiguous forms. It never unsigns a token; this is checked on
every sentence.

| Text | v6 | k=5 | k=10 | k=20 | central yield | sentences changed (k=5) |
|---|---:|---:|---:|---:|---:|---:|
| natural (800, news, spent) | 61.57% | +14.99 | +11.94 | +8.07 | +10.39 | 62.0% |
| changed (831, news, spent) | 63.94% | +14.68 | +11.55 | +7.85 | +10.12 | 64.7% |
| How2Sign c02/c04 train (17,938) | 68.44% | +11.32 | +8.10 | +4.77 | +7.26 | 52.1% |

**Coverage of non-name content words** on natural rises from 68.0% to 85.9% at k = 5.

**What the bank fills.** The words it fills were these miss categories under v6 (natural): generator-ungated 275, gate-rejected 231,
unavailable 224, lexical-source-only 195. Top words: share, video, interpreter, different, issue, case, call, access, involve, post,
mean, coronavirus, own, event, however, officer, website.

**Leak check against these sets.** No natural or changed caption equals a training-safe caption, and one How2Sign train caption does.
Some natural captions come from older Daily Moth videos in OpenASL, so the development text shares register with the bank. That is
intended, but it makes these numbers optimistic for other domains.

**Bankable vocabulary**

| k | lemmas | already signed by v6 | new to v6 |
|---|---:|---:|---:|
| 5 | 2,561 | 1,031 | 1,530 |
| 10 | 1,510 | 737 | 773 |
| 20 | 817 | 485 | 332 |

The lemma counts include lower-cased names. The fill never signs a name.

**Caution: some filled words may have no lexical sign.** Several filled words are discourse adverbs (however, basically, probably,
pretty, way) that ASL often renders without a lexical sign. The spotter will find no consistent sign for many of them, and the gate
will refuse them. The yield scenarios account for part of this, and the real yield is measured in S2.

## 3. Pipeline (CPU/GPU pods, smoke first, write-once, guarded)

Every stage reads DailyMoth only through `dailymoth-train-filtered/` (`GuardedFetch`). Every record names its episode, and
`guard_training_records` and `assert_training_safe` refuse evaluation episodes and broadcast days. No instrument (v1, parent, mirror,
recogniser v2, the fingerspelling grader) is imported by any stage that builds the bank.

**S0. Training-safe copy.**
- `build_dm70_train_filtered.py` on one CPU pod streams the 29 GB mirror and writes the 20,491 clips, the 218 raw videos and
  `train_allowed.tsv` / `srt_allowed.tsv`, with `MANIFEST.json` last.
- Independent review first: it is the only reader of the mirror.
- About 1-1.5 h, about $1.5.

**S1. Extraction.**
- Same extractor as Sem-Lex and the dm70 sets (`video_landmarks.extract_clip(roi=True)` → `canonical_from_landmarks` under the
  generator convention), raw landmarks stored, write-once.
- Run on the raw videos, cut at each kept caption's SRT span plus 0.5 s on each side. The small clips stay a fallback, compared
  in the smoke: hand tracking rate and elbow-in-image rate on 20 clips.
- 35.6 h ≈ 3.85 M frames. The Mac measured about 23-29 frames/s per core on 1440x1920 to 1944x2592 video (prototype below), so a 32-vCPU pod
  with 28 workers needs about 2-4 pod-hours. Run 2 pods, about $3-5.
- Report per clip: tracked fractions, forearm fractions, elbow-in-image, dominant side.

**S2a. Tier A spotting: words with a v3d label.**
- Word bank v1's caption-constrained spotting (branch `worktree-agent-af9a597675c329e85`, b92b260): v3d windows, score, margin,
  loc-margin gate, exact disjoint assignment, no order constraint. v3d is the pipeline selector, never an instrument, and is not
  trained on DailyMoth.
- Fix its v2 defects from the audit first: the RIT truth table, the window grid at 3-frame signs, repeats, `core_seconds`.
- About 1-1.5 L40S-hours, about $1-2.

**S2b. Tier B spotting: words v3d cannot label (most news words). Recurrence spotting, new code.**
- For a lemma w: positives P are up to 40 training-safe clips whose caption holds w, spread over at least 3 episodes. Negatives N
  are 40 clips without w, matched on length.
- Features per frame, recogniser-free:
  - both wrists from the shoulder in the chest frame (`composition_space.wrist_from_shoulder`);
  - dominant-hand finger rotations;
  - mouth blendshapes. News signers mouth English words, and mouthing is a known spotting cue.
- Each feature group is z-scored per episode.
- Candidate windows in each positive: cores of 0.2-1.0 s, hop 2 frames.
- Score of a window: the median over other positives of its best subsequence-DTW distance, minus the same median over negatives.
- Then refine: take the prototype as the medoid of the best windows, re-match it, iterate twice (multiple-instance learning in the
  style of Buehler et al. 2009 and Pfister et al. 2013).
- Spans of one clip are assigned jointly with Tier A spans and kept disjoint.
- Cost: about 2,561 lemmas × (40 × 80) window searches; a few CPU-hours, so 2-4 pod-hours, about $2-5.

**S2c. Validation.**
- **ASLLRP:** run Tier B on ASLLRP gloss-timed sentences, with glosses as captions. This gives precision at IoU 0.5 and centre
  containment, as word bank v1 measured; it is multi-signer, so a harder case.
- **Agreement:** Tier B and Tier A on the words both can label.
- **Bank-dev episodes:** 20% of the 218 training-safe episodes, by hashed ISO week, are held out for setting thresholds.
- Nothing is set on an evaluation set.

**S3. Quality gate per word.** Recogniser-free, thresholds fixed on bank-dev. A word enters the bank only when all of these hold:
- **Support:** at least 5 accepted instances from at least 3 episodes.
- **Consistency:** the medoid's median DTW distance to its instances is in the bank-dev accepted range.
- **Specificity:** the positive-against-negative AUC of the distances is at least 0.8, computed from distances, not learned.
- **Physical checks:**
  - hands tracked on at least 90% of core frames, forearms solved, elbows in image;
  - core length 0.15-1.2 s (the ASLLRP core median is 0.234 s);
  - not a fingerspelling span: high handshape change rate at a static hand location sends the span to the names track;
  - not a point (IX).
- **Caption leak check:** every instance's caption passes `dailymoth.caption_leak_check` against the three pinned evaluation text sets
  (dm70 dev, dm70 test, FLEURS devtest). This runs in the guarded job, which is the only place those sets are opened.
- **Audit:** a fluent-signer audit of the top 100 words by use before any adoption read, as the audit amendment's item 3 requires.

**S4. Entering generation, with no W14b retraining.**
- **E1, cached exemplars (proposed).**
  - Each accepted word becomes an entry `dm:<lemma>`. Its state is the medoid instance's span plus 0.1 s, in the word-cache state
    format (canonical, 24 fps).
  - Typical seconds: the median spotted core length, which is a duration learned in context.
  - The plan fills it with the same pass PS uses (`popsign_vocab.fill_popsign(..., via="dm-bank", prefix="dm:")`).
  - The composition takes it like an admitted entry (`cached_material`, core window = span). F and FL0.1 apply after composition,
    unchanged.
  - Draw k uses the k-th ranked instance (medoid first), so the multi-draw reads keep real variation.
  - Evidence that a real one-camera donor works in a generated sentence: in the one-slot substitution test, donors from the same
    signer, another signer and isolated recordings all carried the word about as well as the carrier.
- **E2, W14b fine-tune with bank spans as training items.** Not now: W14b stays frozen this cycle.
- **E3, continuous-form exemplars of words v6 already signs.** The taxonomy's class (c): signed, not read back, 24.4% of missed
  content. Report only first: as a reranking reference, then possibly as substitutions behind their own read.

**Names (taxonomy class f: 20.6% of content words on dm70 dev).**
- (i) Names with at least 5 training-safe captions are candidate **name signs**. Tier B treats them as words: on natural, 331 of 730
  unsigned name tokens (America, Texas, Facebook, Covid, Biden, Congress). They enter only through a separate component N with its
  own read, because RC0's guards refuse names on purpose.
- (ii) Other names go to fingerspelling: the existing S component (`meaning_pack.spell_names`, alphabet v3; off in RC0).
  - DailyMoth train gives **fingerspelling timing**. Fingerspelling spans are found geometrically and matched to capitalised caption
    tokens by letter count and duration. They give letters per second, holds and transition shape for S's timing.
  - Never the L1 grader: it is an instrument.
  - v1 cannot write 53% of these names, so the benefit needs a news-capable neutral reader before it can be measured.

## 4. Cost and time ($6/h cap; Runpod 32-vCPU CPU pod about $1.12/h, L40S $0.79-1.09/h)

| Stage | Hardware | Time | Cost |
|---|---|---|---|
| S0 training-safe copy | 1 CPU pod | 1-1.5 h | ~$1.5 |
| S1 extraction (smoke 20 clips first) | 2 CPU pods | ~2 h wall | $3-5 |
| S2a Tier A spotting | 1 L40S | 1-1.5 h | $1-2 |
| S2b Tier B spotting + S2c validation | 1-2 CPU pods | 2-4 h | $3-6 |
| S3 gate and bank build | Mac or CPU pod | < 1 h | < $1 |
| Stage A development read (section 6) | 3-4 L40S | 6-8 h | $20-30 |
| Stage B confirmation read | 5 L40S ($5.45/h) | 20-28 h | $100-140 |
| **Total** | | | **~$130-190** (~$30-45 before stage B) |

Engineering before S0: review of the filter builder, the Tier B spotter and gate (new), a bank-entry component in `rc_translate`
(candidate v7, opt-in, falling back to v6), and tests. All of it is Mac work.

## 5. The single-host caveat

DailyMoth train is essentially one signer, the channel's host. dm70 dev and test show the same host, and the host is already seen:
182 Daily Moth videos are in the generator's YouTube data, and reader v1's pretraining included the channel.

- **Flattery through the reader.** No reader fine-tuned on DailyMoth may grade a bank arm. A DailyMoth-trained news reader is wanted
  for class (f), but it can only report on bank arms, never decide.
- **Flattery through similarity.** Any metric that compares the output with the host's real signing (DTW, a real-reference ceiling)
  is report-only for bank arms.
- **Generalisation guard.** Stage A also reads a non-host stratum: the 600 spent OpenASL captions from the L-confirm development read
  (several channels). The bank must not lose there, by non-inferiority at -0.015. FLEURS (unseen signers) stays a report-only stratum.
- **Release.**
  - The bank reproduces one identifiable signer's lexical forms and idiolect (regional variants, name signs). The model card must
    say so.
  - Before any public release, contacting The Daily Moth as a courtesy is advised (handled after the model, per the owner's rule).
  - Licence: CC BY-NC 4.0, so the bank and every configuration that uses it are non-commercial only. Attribution: Rust et al., ACL
    2024 (SSVP-SLT), DailyMoth-70h.
- **Caption reuse.** The same news story runs across weeks. Same-day reuse is already excluded by broadcast day. Caption-level reuse
  is refused by the leak check. Word-level reuse is the point of the bank and is allowed.

## 6. DRAFT read plan (not declared; for review)

- **Arms.**
  - Base: RC0 v6.
  - Decision arm: v6 + B, where B is the bank fill on the S3-gated bank, with k and thresholds frozen on bank-dev before any read.
  - Report-only arms: B restricted to words with at least 20 captions; B with the second-ranked instance (exemplar sensitivity);
    B on words v1 can write.
- **Stage A, development.**
  - dm70-fresh-v1-dev: 927 captions, 48 episodes; already the designated development set, read by FL0.1 stage A and the taxonomy.
  - 8 fresh draws, numbers to be allocated outside every used range.
  - Plus the non-host OpenASL stratum (600 spent L-confirm development captions).
  - Go only if:
    - v1's duration-matched margin over its own blank is non-inferior, lower bound > -0.015, and its point estimate is > 0;
    - content-word recall of bank-signed words rises;
    - the guards pass: BLEU ≥ -0.50, recogniser v2 spotting ≥ -0.02, sentence-specific ≥ -0.015, wrist guard (span + 2.5%), and the
      non-host stratum margin ≥ -0.015.
  - Stage A selects nothing beyond go or no-go.
- **Stage B, confirmation.** Needs fresh text: dm70-fresh-v1-test was spent by FL0.1 stage B and the baseline. Owner decision between:
  1. a new keyed-hash draw of about 2,000 dm70 val/test captions outside dev and test (fresh captions, seen videos; recommended);
  2. a second read of dm70 test, with a multiplicity correction.
  Then: 15-24 draws; non-inferiority, then superiority on the margin; the same guards; FLEURS unseen-signer stratum report-only.
- **Effect prior.** L changed 41% of sentences for +0.048 margin. The bank changes about 62% of news sentences (upper bound, about
  1.9 signs each), but v1 never writes 36% of the words it adds. Prior: +0.02 to +0.06. The L-confirm read (2,216 × 32 draws)
  measured +0.048 with lower bound +0.041, so an effect of that size is detectable at that scale. Compute power from the stage A
  variance before declaring stage B.
- **Hygiene, also in the rule.**
  - The bank, its gate thresholds and the exemplar choice are frozen and SHA-pinned before stage A.
  - Every instance passes the caption leak check and the episode/day guard.
  - Instruments never select.
  - No How2Sign c00/test, C20 or rater draw is read.

## Appendix A. PopSign (brief)

**Inventory (`reports/popsign_vocab_inventory.md`).**
- Of 562 glosses: 480 lexical, 59 function, 14 modal or negation (NEED, MUST, HAVE-TO), 8 with no English word, 1 name sign.
- Of the lexical glosses: 364 are already signed by v6 (337 official, 27 through L).
- 102 are new with a primary form (39 from v1.0, 63 from v2.1): gate-rejected 37, generator-ungated 41, lexical-source-only 18,
  absent 15. A further 37 homographs are borderline (pretty, train, party, present, call).

**Coverage it would add**

| Text | v6 | + PopSign | + PopSign with borderline forms |
|---|---:|---:|---:|
| natural | 61.57% | +0.63 (12 signs; SHARE 22 of 39 tokens) | +0.97 |
| changed | 63.94% | +0.56 (7 signs; SHARE 29) | +0.87 |
| How2Sign train | 68.44% | +0.98 (67 signs) | +1.61 |

- NEED alone would add 19 / 26 / 361 tokens, but it belongs to the modality mapping, never this fill.
- On dm70 dev the taxonomy finds 0.7% (v1.0) and 1.8% (v2.1) of vocabulary-miss events: about +0.02 to +0.05 points of content recall.

**Realistic value.** General-domain children's vocabulary (How2Sign about +1 point), not news.
- Its strength is signers per sign: 26% of signed news content tokens and 39% of How2Sign ones are PopSign words, with about 48 Deaf
  signers each.
- That is clean (CC BY) multi-signer material for a clean retrain, or for handshape priors. It is not reach.

**Prototype (`reports/popsign_framing_prototype.json`, local CPU).**
- 10 takes of SHARE (v2.1 mp4s) and 7 of FOOD (v1.0, ranged reads of single tar members, headers checked) were extracted with the
  project extractor.
- No take shows both hands, and SHARE is two-handed.
- The tracked hand appears on a median 31% (SHARE) and 51% (FOOD) of frames. A forearm solves on a median 20% and 0% of frames.
- So PopSign exemplars would be armless one-handed fragments. The exemplar route is **not viable** for our body-rotation states.

**If PopSign is used later:**
- Extract only hand-dominant takes for a handshape prior. All 354k clips is not needed; sample 96 per sign, about 54k clips and about 270 GB read. At the Mac-measured 2.5-14 s per take
  on one core, that is about 2-4 hours on a 28-worker CPU pod, $3-5.
- The licence notes go in the model card: CC BY 4.0 with attribution (Starner, Sridhar, So, Deshpande et al., Georgia Tech, NeurIPS
  2023 Datasets and Benchmarks), and its unsuitable uses (continuous recognition, sign-to-English translation). PopSign therefore
  never trains or calibrates a reader, recogniser or back-translator, and no gate that selects PopSign material uses one.
- Kaggle asl-signs (Google ISLR) is drawn from PopSign, so any recogniser trained on asl-signs has seen PopSign signers and must not
  grade PopSign material.
