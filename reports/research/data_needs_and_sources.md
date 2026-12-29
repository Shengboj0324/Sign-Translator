# Data needs and clean sources for a releasable model

Written 2026-12-29 (UTC). Research and preparation only. Everything was done on the Mac: no GPU, no pod, no dataset download, no training.

- **What was read.**
  - R2: listings and small JSON/TSV reads only (pinned manifests, gloss lists, DailyMoth split TSVs).
  - The web: licence pages, dataset cards, Hugging Face tree/API metadata, `robots.txt` files and `HEAD` requests.
- **What was not done.** Nothing was signed into, no terms or forms were accepted, and no bot check was met.
- **Target.** The weights licence is **CC BY-NC-SA 4.0** (the owner's rule). CC0, CC BY, CC BY-NC and CC BY-NC-SA sources are compatible. CC BY-SA is compatible by the owner's rule, but has a share-alike caveat (section 2.4). ND, research-only-no-models and unclear terms are unusable.

**New files (branch `data-needs-sources`, from `main`, with `clean-retrain-plan` merged in because this builds on it)**

| File | What it is |
|---|---|
| `scripts/data_needs_curve.py` | Report-only coverage curves, targets and gate statistics. Reuses `clean_retrain_vocab.py` and `vocab_miss_inventory.py`'s pinned inputs |
| `reports/data_needs_curve.json` | Its output, with every input's SHA-256 |
| `scripts/acquire_open_sources.py` | Write-once streaming mirror for six sources, modelled on `acquire_popsign.py` |
| `runpod/fleet/acquire_open_source.sh` | Its launcher. Not launched |
| `data/acquisition_listings/*.jsonl` | Frozen listings with publisher checksums: DailyMoth full, GigaHands hand poses, MySign, Studio Galt |
| `data/acquisition_listings/popsign_v2_1_new_signs.txt` | PopSign v2.1's 312 signs not in v1.0 |
| `data/lexical_lists/popsign_v2_1_glosses.txt` | PopSign v2.1's 562 signs |
| `tests/test_acquire_open_sources.py` (18 tests), `tests/test_data_needs_curve.py` (7 tests) | Tests for the two scripts |

## Update 2026-12-29 (UTC): the owner's decisions

The owner approved A1–A8; the coordinator relayed the approval.

- **A1 DailyMoth.** Approved, with option (a): train only on the 20,491 train clips (**35.59 h**) whose episode, and broadcast day, is outside the 278 val/test episodes.
  - The rule is in `docs/SOURCE_ACQUISITION_AND_ACCEPTANCE_GUIDE.md`.
  - The code is `signtranslator/data/dailymoth.py`. It was checked against the stored manifests: 278 / 20,491 / 35.59.
  - The clean continuous total is therefore about 52 + 35.6 ≈ **88 h**.
- **A2 ASL Signbank and A3 PopSign v2.1.** The listings are being built on the Mac, politely and sequentially. `robots.txt` was respected: 404, so there are no rules.
  - **PopSign v2.1 files are publicly served on the official open host.** Its lighttpd directory pages declare 5,514 bytes more than they send: every row arrives, the footer does not. The lister accepts a page only if it ends at a complete row.
  - Neither lister makes per-file requests. File sizes are taken from the Content-Length when each file is streamed (`size_at_fetch`). For PopSign, that size must match the index's rounded size within 15%.
- **A4–A6.** Launched by the coordinator from `d33cad5`.
- **A7.** `reports/research/commissioned_recordings_plan.md` and `commissioned_sign_list.csv`.
- **A8.** `reports/research/lawyer_questions_addendum.md`.

---

## 0. Summary

### Coverage

Content-word coverage here means the share of non-name content tokens. Names (16.7% of content tokens on the natural set) go to fingerspelling and are counted apart. Signs are ranked by English-label frequency in How2Sign c02/c04 train captions, and the curves are read on the meaning pack's natural set. They are *upper bounds on reach*: an inventory "has" a sign when an English label matches.

**Signs needed for a coverage level** (ideal curve, one sign per lemma):

| Coverage | Natural set | How2Sign c02/c04 train captions |
|---|---:|---:|
| 70% | **889** | 607 |
| 80% | **1,145** | 1,098 |
| 90% | **1,478** | 2,313 |

**Coverage ceilings by inventory** (natural set, non-name content tokens):

| Inventory | Ceiling |
|---|---:|
| Official vocabulary today | 60.5% |
| Clean held | 62.6% |
| + PopSign v2.1 | 63.0% |
| + ASL Signbank videos | 73.0% |
| + Sem-Lex | 84.0% |
| + Studio Galt | 85.0% |
| + WLASL and ASL Citizen (not releasable; for reference) | 85.4% |

So **under a CC BY-NC-SA target, Sem-Lex and ASL Signbank give almost the entire lexical reach that the unreleasable sets give.**

### Reach is not the constraint; signers per sign are

On vocabulary gate v1's 1,175 measured entries, the share passing G1 (v3d R5 ≥ 0.5) climbs steeply with the number of distinct signers per sign:

| Entries | Signers per sign → share passing G1 |
|---|---|
| Studio-framed (ASLLVD/RIT) | 4–7 → **0.77**; 8–15 → **0.93**; 16–31 → **0.95** |
| Webcam Sem-Lex-only | 1–7 → **≤ 0.013**; 8–15 → 0.17; 16–31 → 0.75 (8 entries) |

This is an across-entry association, not an experiment. It is confounded by corpus and frequency, and v3d is ASL Citizen-trained.

The two fits imply:
- **≥ 8 Deaf signers per sign** in full upper-body framing (expected pass ≈ 0.87; 16 signers ≈ 0.95);
- **≥ 32** signers in webcam or selfie framing (≈ 0.75).

The literature agrees on the order of magnitude. In ASL Citizen, top-1 rises from 16% at about 4 videos per sign to 63% at about 15. In MS-ASL, classes with more than 40 samples average about 80%.

### What that means for the targets

Of the 889 signs needed for 70% of the natural set, today's clean data (ASLLVD + RIT train) has:

| Signers per sign in clean data | Signs |
|---|---:|
| None | **409** |
| 1–3 | 152 |
| 4–7 | 268 |
| ≥ 8 | **60** |

- The projected number passing the gate is **≈ 332 of 889**.
- Reaching 8 signers on all 889 needs **≈ 4,800 new signer-takes** of studio quality; reaching 16 needs ≈ 11,900.
- For 80%: 1,145 signs, ≈ 6,500 (to 8) / 15,700 (to 16) takes. For 90%: 1,478 signs, ≈ 8,900 / 20,700.

Adding Sem-Lex barely moves the projection (332 → 344 expected passes at 70%), because it has 3–7 webcam signers per sign. ASL Signbank (one take per sign) adds reach and gate references, not passes.

**No open, releasable dataset offers 8+ studio-quality signers per sign beyond ASLLVD/RIT's few hundred signs.** The realistic route to 70–80% is a commissioned collection from Deaf signers with release-compatible consent, on the scale of about 5–15k takes (section 1.6).

### Continuous signing

| Clean continuous data | Hours |
|---|---:|
| Held clean: How2Sign c02/c04 two-view train | 33.9 |
| Held clean: How2Sign mono, unverified | ≈ 16.6 |
| Held clean: ASLLRP plans | 1.9 |
| **Held clean total** | **≈ 52** |
| **New: DailyMoth-70h train** (CC BY-NC, one native Deaf signer), of which only 35.6 h come from videos not in our fresh evaluation set | **65.8** |

- The DailyMoth train split shares **all 278** videos with its val/test, which are our planned fresh evaluation set.
- The clean total is therefore 88–118 h, about How2Sign scale. Today's official models used 203 h, 151 h of it YouTube-ASL.
- Literature: production systems trained on 10–80 h reach back-translation BLEU-4 of about 11–15 and human ratings of about 5–6/10 (real signing 8.7). Translation-side curves keep rising into hundreds of hours: Uni-Sign gives 3.5 → 21.1 → 25.6 BLEU at 0 → ~500 → 1,985 h.
- Expect a clean build to sit at How2Sign-scale quality. The gate-T ablation in the clean plan (C1, about $8) is still the decisive cheap test.

### New sources found

| Source | Licence | Verdict |
|---|---|---|
| **DailyMoth-70h train** | CC BY-NC | Usable, with an eval-leak caveat |
| **ASL Signbank videos** | BY-NC-SA, explicit re-use invitation | Usable |
| **PopSign v2.1** (+312 signs) | CC BY | Plausibly usable: release status ambiguous |
| **GigaHands** (hand prior) | CC BY-NC | Usable |
| **MySign** (BIM finger mocap, 5 Deaf signers) | BY-NC-SA | Usable |
| **Studio Galt** | CC0 | Already known; review only |
| STS-Mocap (Swedish) | BY-NC-SA plus an addendum | Not recommended: the addendum binds outputs and bars biometric identification, which conflicts with gate M |
| Wikimedia Commons White House ASL | Public domain claim, 122 h | Not recommended: interpreted, inset, PD status of contractor work uncertain |

Everything else checked is ND, proprietary, research-only or unclear (section 2).

**Per-source asks:** section 4.

---

## 1. Quantification

### 1.1 Method (`scripts/data_needs_curve.py`)

**Tokens.** These are the content tokens of the three text sets of `clean_retrain_vocab.py`:
- the meaning pack's natural stratum (800 captions; 5,177 non-name tokens, 1,801 lemmas);
- the changed stratum (831; 6,067);
- the distinct How2Sign c02/c04 train captions (17,938; 138,138 tokens, 9,126 lemmas).

Each token is keyed by its lemma. It is *reachable* by an inventory when one of its lemma forms (`vocab_miss_inventory.lemma_forms`) is an English form of the inventory.

**Curves.**
- **Ideal:** the N most frequent lemmas. The ranking comes from How2Sign train, so the natural and changed sets are read on a ranking they did not set; the in-sample curve is in the JSON.
- **One per cumulative inventory tier:** coverage from the tier's N most frequent reachable lemmas, and the tier's ceiling.

**Bias.** Label matching over-counts: homonyms, and one English word against several signs. One sign per lemma ignores synonyms, which under-counts. Numbers, adverbs and discourse words ("probably", "however", digits) are kept as lemmas, although ASL often renders them otherwise.

**Gate statistics.**
- Gate v1 (`round20/vocab-gate/gate.json`, pinned `cbbde609…`):
  - the v3d R5 of 706 candidate entries, each measured on 16 fresh W14b samples;
  - the stored R5 of 469 official entries (438 over 128 stored samples, 31 measured by the gate).
- These are joined with each entry's training support in the r14b mix that W14b was trained on: train clips and distinct `performer_sha256` per isolated corpus.

### 1.2 Coverage against number of signs (non-name content tokens, %)

| Signs (N) | 100 | 200 | 300 | 500 | 750 | 1,000 | 1,500 | 2,000 | 3,000 | 5,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ideal, natural | 21.2 | 30.1 | 35.5 | 50.7 | 64.2 | 74.2 | 91.7 | | | |
| Ideal, changed | 25.9 | 35.2 | 41.7 | 56.4 | 68.5 | 77.8 | 93.9 | | | |
| Ideal, How2Sign train | 40.0 | 50.8 | 57.6 | 66.6 | 73.7 | 78.5 | 84.7 | 88.3 | 92.6 | 96.6 |

**Inventory ceilings** (all reachable lemmas used). "Forms" counts English forms in the inventory; "lemmas used" counts the lemmas it reaches on that set.

| Inventory tier (cumulative from "clean held") | Forms | Natural ceiling | Lemmas used | Changed ceiling | How2Sign ceiling |
|---|---:|---:|---:|---:|---:|
| Official today (r10 + 17 admitted) | 2,395 | 60.5 | 754 | 61.5 | 66.6 |
| Clean entries (r10 with ASLLVD/RIT clips) | 2,100 | 54.5 | 650 | 56.0 | 61.9 |
| Clean held (+ ASLLVD/RIT alternates, ASLLRP continuous ≥ 2, Sign Bank lexicon, asl-signs/PopSign v1, 3D-LEX) | 2,734 | 62.6 | 772 | 64.2 | 69.0 |
| + PopSign v2.1 (CC BY) | 2,862 | 63.0 | 782 | 64.5 | 70.4 |
| + ASL Signbank videos (BY-NC-SA) | 4,881 | 73.0 | 963 | 74.6 | 76.9 |
| + Sem-Lex (BY-NC-SA) | 10,607 | 84.0 | 1,256 | 84.4 | 86.5 |
| + Studio Galt (CC0, unaudited) | 11,990 | 85.0 | 1,289 | 85.6 | 87.4 |
| Reference: + WLASL, ASL Citizen (not releasable) | 12,352 | 85.4 | 1,304 | 86.2 | 87.8 |

**Marginal reach of each source on top of "clean held"** (natural set):

| Source | Points added | Top new words |
|---|---:|---|
| Sem-Lex | +20.0 | information, need, video, interpreter, provide, issue, access, online |
| ASL Signbank | +10.4 | information, need, video, interpreter, provide, access, issue, post |
| WLASL | +8.9 | — |
| ASL Citizen | +5.5 | — |
| Studio Galt | +3.5 | conference, attend, consider, decision, begin |
| PopSign v2.1 | +0.4 | much, present, tonight |

- **"need"**, the single most valuable missing lemma (736 How2Sign tokens), is in no clean held source. Signbank, Sem-Lex, WLASL and ASL Citizen all have it.
- These ceilings use a non-name denominator, so they differ from `clean_retrain_plan.md`'s numbers (62.3% clean ceiling with names). The ordering is unchanged.

### 1.3 Targets: signs needed, and how many each tier lacks (natural set; How2Sign in brackets)

A sign counts as held when most of its tokens are reachable.

| Target | Signs needed | Missing: clean held | Missing: + PopSign v2.1 | Missing: + Signbank | Missing: + Sem-Lex | Missing: reference (+ WLASL, ASL Citizen) |
|---|---:|---:|---:|---:|---:|---:|
| 70% | 889 (607) | 331 (187) | 323 (178) | 231 (126) | 105 (55) | 88 (46) |
| 80% | 1,145 (1,098) | 486 (427) | 477 (411) | 367 (303) | 191 (154) | 161 (134) |
| 90% | 1,478 (2,313) | 750 (1,220) | 741 (1,185) | 596 (965) | 356 (565) | 308 (499) |

**First missing signs, by frequency:**
- **Clean held:** need, hand, much, piece, step, part, set, let, able, add, draw, bottom, position, clip, forward.
- **After Sem-Lex:** mostly adverbs, discourse words and digits: probably, case, begin, image, obviously, simply, especially, section, certain.

### 1.4 Examples and signers per sign: gate v1 (G1 = v3d R5 ≥ 0.5)

**By entry group:**

| Group (support in r14b) | Entries | G1 pass | 95% Wilson | Median clips | Median signers |
|---|---:|---:|---|---:|---:|
| Official, has ASLLVD/RIT | 421 | **0.898** | 0.865–0.923 | 17 | 12 |
| Official, Sem-Lex + WLASL | 41 | 0.561 | 0.41–0.70 | 8 | 7 |
| Official, WLASL only | 7 | 0.429 | 0.16–0.75 | 1 | 1 |
| Candidate, Sem-Lex only | 706 | **0.038** | 0.026–0.055 | 3 | 3 |

Of the 706 candidates, 17 were admitted by the full gate (G1–G4).

**By distinct signers per sign, within group:**

| Signers | Studio (ASLLVD/RIT): pass (n) | Sem-Lex only: pass (n) |
|---|---|---|
| 1 | — | 0.011 (177) |
| 2–3 | 0.63 (8) | 0.013 (234) |
| 4–7 | 0.77 (81) | 0.005 (197) |
| 8–15 | **0.93** (198) | 0.17 (90) |
| 16–31 | **0.95** (133) | **0.75** (8) |

**By clips per sign** (studio): 4–7 → 0.73; 8–15 → 0.91; 16–31 → 0.96. (Sem-Lex only): 16–31 → 0.14; 32–63 → 0.58.

**Logistic fits** of G1 pass on log₂ signers, within group (`logistic_g1.within_group`):

| Group | Slope per doubling | 95% CI | Predicted pass at 1 / 2 / 4 / 8 / 16 / 32 signers |
|---|---:|---|---|
| Studio | 1.07 | 0.67–1.48 | 0.21 / 0.44 / 0.70 / **0.87** / **0.95** / 0.98 |
| Sem-Lex | 1.65 | 1.12–2.18 | 0.001 / 0.004 / 0.02 / 0.10 / 0.36 / **0.75** |

The joint fit with a studio indicator gives a studio coefficient of +3.58 (3.13–4.04): framing and capture quality is worth about three doublings of signers.

**Reading and caveats.**
- These are across-entry associations, not dose-response: well-supported entries are also frequent, have better recogniser labels and come from cleaner corpora.
- v3d was trained on ASL Citizen and Sem-Lex, so a sign with many Sem-Lex clips also had more recogniser training clips. That biases the Sem-Lex slope upwards.
- Sem-Lex's hand tracking is about 0.57× real, so "webcam" here also means "poorly tracked".
- Still, the direction matches the recognition literature (section 1.5), and the size of the jump is large.
- **Working target:**
  - ≥ 8 distinct Deaf signers and ≥ 10 clips per sign in full upper-body studio framing (two views where possible);
  - ≥ 16 signers for a gate pass of about 0.95;
  - or ≥ 32 signers in selfie or webcam framing.
- Signs with one take (ASL Signbank, 3D-LEX, Studio Galt) serve as gate references and exemplars, not as training data that will pass.

### 1.5 Projection: gate-passing signs at each target (`projection` in the JSON)

Each of the ideal curve's top-N lemmas takes its best source and the matching within-group fit.

| Natural set | Signs | Signers per sign (0 / 1 / 2–3 / 4–7 / 8+) | Expected G1 passes | New signer-takes to reach 8 / 16 per sign |
|---|---:|---|---:|---|
| 70%, clean ASLLVD/RIT | 889 | 409 / 18 / 134 / 268 / 60 | **332 (37%)** | **4,835 / 11,937** |
| 70%, + Sem-Lex | 889 | 180 / 84 / 189 / 329 / 107 | 344 (39%) | 3,935 / 10,846 |
| 80%, clean | 1,145 | 587 / 22 / 155 / 319 / 62 | 384 (34%) | 6,546 / 15,695 |
| 90%, clean | 1,478 | 859 / 24 / 173 / 349 / 73 | 427 (29%) | 8,916 / 20,729 |

How2Sign train captions: 70% needs 607 signs (expected 263 passes, 3,058 / 7,906 takes); 80% needs 1,098 (389; 6,159 / 14,931).

**Recording a collection to close it.** The arithmetic: about 900–1,150 signs × 8–16 Deaf signers ≈ 5–15k takes, studio framed, with consent that covers releasing a CC BY-NC-SA model.
- At about 6–10 s per take including resets, that is roughly 10–40 recording hours, spread over 8–16 signers.
- This is a project decision, not a data source. It is the only route found to 70–80% *gate-passing* coverage that a release can rest on.
- ASL Citizen and PopSign show the crowdsourced design works: 52 and 47 Deaf signers.

### 1.6 Continuous signing: what we hold clean, and the evidence on hours

| Clean continuous source (English-aligned) | Hours | Signers | Status |
|---|---:|---:|---|
| How2Sign c02/c04 two-view train | 33.9 | 3 | held (audit §3) |
| How2Sign c02/c04 mono-state clips (failed two-view gate) | ≈ 16.6 | 3 | held, UNVERIFIED (data-ceiling draft) |
| ASLLRP continuous (plans) | 1.9 | ≈ 4 | held; needs O1 scope |
| Cokely parallel corpus (EKU, BY-NC-SA) | < 1 | 3 translators | held (`cokely-afs-parallel-corpus`) |
| **DailyMoth-70h train** | **65.8** (35.6 outside the val/test videos) | 1 native Deaf | **new, CC BY-NC** |
| 2M-Flores-ASL, FLEURS-ASL | — | 1 / 5 | held; BY-SA; evaluation only |
| FSboard | 266 (fingerspelling only) | 147 Deaf | held; letters only |

**Clean continuous total: ≈ 52 h held, 88–118 h with DailyMoth.** That compares with How2Sign's ≈ 80 h overall and W14b's 202.7 h (151.2 h YouTube-ASL).

**DailyMoth leak (computed from the stored manifests):**
- The 278 val/test source videos (2022-02-01 to 2023-04-27) are **all** also train videos, holding 30.2 h of train. Train has 496 videos from 2021-01-04 on.
- So, if DailyMoth train enters training, either:
  - (a) exclude every val/test video (35.6 h usable), and record that the fresh set becomes a seen-signer, unseen-episode set; or
  - (b) choose another fresh set.
- The fresh-set rule's 5-gram exclusions must then also run against the DailyMoth train captions.

**Literature on hours against quality.**
- Only ASL Citizen's table and Uni-Sign's Table 8 were checked against the papers here. The other rows come from a research pass over the primary papers' text or abstracts.
- Rows marked "SLT proxy" are sign-to-text translation results, used as a proxy for production.

| Paper | Data | Result relevant to scale |
|---|---|---|
| Uthus et al., YouTube-ASL (NeurIPS 2023 D&B), arXiv 2306.15162 — SLT proxy | 984 h, > 2,519 signers | How2Sign BLEU: H2S only 1.22; YouTube-ASL zero-shot 3.95; YouTube-ASL then H2S 12.39 |
| Rust et al., SSVP-SLT (ACL 2024), arXiv 2402.09611 — SLT proxy | YouTube-ASL; DailyMoth-70h | Pretraining on YouTube-ASL against H2S only: 11.7 vs 7.0 BLEU |
| Zhang, Tanzer, Firat, Scaling SLT, arXiv 2407.11855 — SLT proxy | 2,800 → 6,600 h | "Scaling SLT data generally improves quality significantly"; How2Sign 21.06 BLEU |
| Li et al., Uni-Sign (ICLR 2025), arXiv 2501.15187, Table 8 (checked) — SLT proxy | CSL-News 1,985 h | CSL-Daily test BLEU-4 at 0 / 25 / 50 / 75 / 100% of CSL-News: 3.51 / 21.13 / 22.58 / 24.95 / 25.61. Most of the gain comes in the first ≈ 500 h |
| Gueuwou et al., SignMusketeers (Findings ACL 2025) — SLT proxy | BOBSL, JWSign etc. | Weakly aligned broadcast hours alone give only about 2–7 BLEU |
| Yin et al., T2S-GPT (ACL 2024), arXiv 2406.07119 — production | Phoenix14T 11 h, + PHOENIX-News 486 h | Back-translation BLEU-4 11.87 (ground truth 14.34); improves with added data (figure only) |
| Baltatzis et al., Neural Sign Actors (CVPR 2024), arXiv 2312.02702 — production | How2Sign 3D | Back-translation BLEU-4 13.12. 15 ASL-fluent raters: 5.8/10 against 8.7 for real |
| Zuo et al., SOKE (ICCV 2025), arXiv 2411.17799 — production | H2S + CSL-Daily + Phoenix, plus dictionary retrieval | H2S back-translation BLEU-4 14.48. Professional ASL raters 5.32/10. Multilingual and dictionary data help |
| Fang et al., SignLLM (ICCVW 2025), arXiv 2405.10718 — production | ≈ 200 h, 8 languages | ASL BLEU-4 14.1 → 15.0 from 40M to 1B parameters (size matters little) |
| Zuo et al., Spoken2Sign (ECCV 2024), arXiv 2401.04730; Walsh et al., Sign Stitching (BMVC 2024), arXiv 2405.07663 — dictionary production | One isolated instance per gloss | Stitching from a dictionary is competitive and preferred by users |
| Desai et al., ASL Citizen (NeurIPS 2023 D&B), arXiv 2304.05934, Table 5 (checked) — recognition | 2,731 signs, 52 signers | I3D top-1 at 25 / 50 / 75 / 100% of train (≈ 4 / 7 / 11 / 15 videos per sign): 0.162 / 0.481 / 0.592 / 0.631 |
| Vahdani Joze & Koller, MS-ASL (BMVC 2019) — recognition | 1,000 signs, 222 signers | Classes with more than 40 samples average about 80%; accuracy "correlates directly" with samples under 40 |

**Synthesis.**
- **(a)** Production systems at 10–80 h cluster at back-translation BLEU-4 of about 11–15 and human ratings of about 5–6/10. Translation curves show the big gains between tens and a few hundred hours. Nobody has published a production-side quality-against-hours curve with numbers, and no rater study varies the training data.
- **(b)** Recognisable lexical signs need roughly 10–40 examples per sign from different signers (recognition literature). That agrees with our gate's ≥ 8–16 studio signers.
- **(c)** For us the binding constraint is per-sign signer depth, not continuous hours. Composition generates word by word; continuous hours feed the tokenizer and coarticulation, which gate T measures.

---

## 2. New sources (not held)

How these were checked:
- Licences were read on the primary page linked in each row, on 2026-12-29.
- `robots.txt` was fetched for every host that a script would touch.
- "Deaf" means the publisher says so.

### 2.1 Usable or plausibly usable

**DailyMoth-70h, train split and raw videos**
- **Licence:** "DailyMoth-70h is released under a CC-BY-NC 4.0 license." ([ssvp_slt README](https://github.com/facebookresearch/ssvp_slt)). The paper says it was licensed from the show's host.
- **Size:** train 41,412 clips, 65.8 h. `raw_videos.tar.gz` is 23.8 GB (496 videos, 76.9 h). `unblurred_clips.tar.gz` is 5.2 GB.
- **Signers:** one native Deaf signer.
- **Access:** open direct links with README MD5s. However, `dl.fbaipublicfiles.com/robots.txt` is `Disallow: /`; this needs the owner's flag.
- **Adds:** 35.6–65.8 h of continuous ASL with English, in the news domain.
- **Quality:** clips are 224×224 crops, so extract poses from the raw videos. Captions are SRT cues, so about 15% are complete sentences.
- **Verdict:** **Usable (CC BY-NC).** Exclude the eval videos.

**ASL Signbank videos (aslsignbank.com)**
- **Licence:** "You are welcome to re-use and share the images and videos on this website", under "CC BY-NC-SA 4.0" ([conditions](https://aslsignbank.com/about/conditions/)). Cite (ASL Signbank, 2026).
- **Size:** about 3,513 public entries of 4,528, about 180 KB each (about 0.7 GB).
- **Signers:** about 31 actors. The LREC 2018 paper says "Native/early signers are hired"; the project is Deaf-led at Gallaudet.
- **Access:** no sign-in. `robots.txt` is 404 (no rules). The ECV file is published. Video paths come from each entry's page.
- **Adds:** +10.4 points of reach (natural): information, need, video, interpreter, provide …
- **Quality:** one citation take per sign, compressed web video, minimal face.
- **Verdict:** **Usable under BY-NC-SA.** Use for reference and exemplars; higher-quality originals only by asking.

**PopSign v2.1 (312 new signs)**
- **Licence:** "Popsign v2.1 is licensed under CC BY 4.0." ([card](https://signdata.cc.gatech.edu/view/datasets/popsign_v2_1/index.html)). But the v2.0 page says "has not yet been released".
- **Size:** 562 signs (+312). The card's counts are copied from v1.0. A thesis cites 49 native signers for the new signs.
- **Signers:** Deaf (v1.0, via DPAN).
- **Access:** open Apache indexes of individual mp4s. `robots.txt` is 404. The host returned 503 to a listing crawl.
- **Adds:** +0.4 points: much, present, tonight …
- **Quality:** phone selfie (forearms often out of frame).
- **Verdict:** **Plausibly usable.** Ask the publisher first.

**GigaHands, `hand_poses/` only**
- **Licence:** `license: cc-by-nc-4.0`; "MANO hand model is not included" ([card](https://huggingface.co/datasets/freddie007/GigaHands)).
- **Size:** 236 archives, 15.3 GB (34 h; 56 subjects).
- **Signers:** not signing.
- **Access:** Hugging Face, not gated. `robots.txt` is `Allow: /`. LFS SHA-256 published.
- **Adds:** a bimanual finger-articulation prior.
- **Quality:** 51-camera triangulation; `keypoints_3d` is jittery, `_mano_align` is smoother.
- **Verdict:** **Usable** (prior only; no MANO model in the release).

**MySign (Malaysian Sign Language, BIM)**
- **Licence:** "released under … (CC BY-NC-SA 4.0)" ([card](https://huggingface.co/datasets/mysigner/MySign)).
- **Size:** 5,000 FBX files (1,000 glosses × 5 signers), 149.8 GB.
- **Signers:** 5 Deaf native signers.
- **Access:** Hugging Face, not gated; SHA-256 published.
- **Adds:** real signing motion with glove-captured fingers (OptiTrack at 200 Hz plus MANUS gloves).
- **Quality:** retargeted to an SMPL-X skeleton (use joint rotations only); not ASL.
- **Verdict:** **Usable** as a finger and motion prior. Never for ASL entries.

**Studio Galt SLMA (already known; owner action O4)**
- **Licence:** "Everything is CC0" ([card](https://huggingface.co/datasets/StudioGaltMocap/sign-language-mocap-archive)).
- **Size:** 2,112 signs, 2,643 motions. The JSON and glTF packs are 0.54 GB.
- **Signers:** the maker states he is hearing; the catalog marks every motion `audited: no`.
- **Access:** Hugging Face, not gated.
- **Adds:** +3.5 points: conference, attend, decision …
- **Quality:** Xsens suit plus StretchSense gloves.
- **Verdict:** **Review first** (Deaf reviewer).

### 2.2 Checked and not recommended

| Source | Licence and terms | Why not |
|---|---|---|
| STS-Mocap-v1 (Swedish, KTH; HF `AnnaKlez/STS-Mocap-v1`) | CC BY-NC-SA 4.0 plus an addendum: "By accessing or using the dataset, you agree"; §2.1: model outputs "must be licensed under terms no less restrictive than CC BY-NC-SA 4.0 and this Addendum"; §1.2 bars any system "for biometric identification" | Downloading accepts the addendum. It binds generated motion. Gate M's signer-identification probe would breach §1.2. Not ASL; 4.1 h, one actor |
| Wikimedia Commons, "Videos in American Sign Language" | `{{PD-USGov-POTUS}}` tags; 122 h of White House briefings | Simultaneous interpreters in an inset about 1/3 of the frame; English only as speech; the PD status of contract interpreters' work is uncertain |
| Kaggle ISLR rerun set (`sohier/461054610546105`) | CC0 per the Kaggle API | Needs a Kaggle sign-in (owner). Same 250 signs; probably the same signer population as asl-signs |
| DynASL-24 (Zenodo 21462002) | CC BY 4.0 | 24 signs, 25-frame landmarks, no Deaf statement: negligible |
| Talking With Hands 16.2M (Meta) | CC BY-NC 4.0 | Conversational gesture mocap; a possible later finger prior; format unverified |
| BEAT / BEAT2 | Apache-2.0 on HF, CC BY-NC on GitHub (conflicting) | Gesture, not signing; treat as BY-NC; low value |
| InterHand2.6M / Re:InterHand | CC BY-NC 4.0 | Hand prior. Annotations on Google Drive, access unverified; GigaHands is easier |
| MOTIF (SNU) | Site: models and outputs may be published; arXiv says CC BY-NC (conflict) | Needs a request form (owner) |
| MC-TRISLAN (Czech) | CC BY-NC 4.0 per ELG | Download URL 404; would need an author contact (owner) |
| HOT3D | Hands BY-NC-SA, images BY-SA | Hand data is bundled with 300 GB of images |
| Cokely parallel corpus | CC BY-NC-SA 4.0 | Already held. The page doesn't say Sign Media agreed to the video licence |

### 2.3 Unusable

| Source | Reason (terms) |
|---|---|
| Spreadthesign | "It is not allowed to download or use our videos or data without permission" |
| Handspeak | Does not consent to use or download by third parties |
| Lifeprint / ASL University | No app or online-tool use |
| SigningSavvy | Bans scraping and bulk download |
| SignASL.org | Aggregated, no licence: unclear |
| Gallaudet, RIT and ASL-CDI dictionaries | No terms or paid: unclear |
| ASL-LEX videos | "© ASL-LEX.org" (the OSF tag says CC BY: conflict, so unclear) |
| Global Signbank ASL | 0 public glosses |
| NVIDIA ASL 1000 / Signs | No distribution, no open-source |
| HF `simplyyousef/American-Sign-Language-Dataset` (+ about 10 forks) | Scraped; an MIT label cannot relicense |
| `umamas09/PrimaryMath-Classroom-ASL-118` | Built from WLASL, MS-ASL and ASL Citizen |
| JW.org ASL | Personal use only |
| Church of Jesus Christ ASL library | Personal use only |
| Deaf Missions / Deaf Bible Society | No terms: unclear |
| RIT/NTID galleries | BY-NC-ND |
| Pinto ASL 101/102 | BY-NC-ND |
| TalkBank | "the data themselves cannot be included in models" |
| YouTube Creative Commons videos (incl. CDC, FEMA, IRS ASL) | YouTube terms forbid downloading |
| Prompt2Sign | Repackaged How2Sign and others |
| SignaVox | No licence |
| SignAvatars | Research-only form; already held for instruments only |
| Neural Sign Actors data | No licence |
| Motion-X | Form; includes Max Planck sub-licences |
| FreiHAND, HO-3D, ARCTIC, GRAB | Research-only or no redistribution |
| OakInk2 | BY-SA without NC, no project licence |

### 2.4 Licence notes for the owner and lawyer (adds to O2)

- **CC BY-SA sources** (2M-Flores, FLEURS-ASL, OakInk2). By the owner's rule these are compatible. But CC's BY-SA 4.0 compatibility list does not include BY-NC-SA. If trained weights are "Adapted Material", BY-SA data would force BY-SA, which cannot carry NC. Keep them for evaluation unless a lawyer clears it.
- **The weights target BY-NC-SA** (owner) differs from the clean plan's CC BY-NC default (its O5). Under BY-NC-SA, Sem-Lex (provenance O6 still open) and ASL Signbank become admissible. That is the +20-point and +10-point reach in section 1.2.
- **Body models.** MANO and SMPL-X models are research-only. Keep them out of the release and use joints, BVH or FBX rotations (MySign, GigaHands).

---

## 3. Prepared acquisitions (`scripts/acquire_open_sources.py`)

The script follows `acquire_popsign.py`'s design:
- It streams each file straight into private R2 (boto3 multipart, no local copy) and hashes SHA-256, MD5 and the git blob SHA-1 in-stream.
- It checks every publisher checksum: Hugging Face LFS SHA-256, git SHA-1 for small Hugging Face files, DailyMoth README MD5s. A mismatch stops that file, and the bad object is removed before any record exists.
- Byte counts are checked against the frozen listing and the stored size.
- It is write-once. An unrecorded stored object is accepted only if the bytes are identical.
- It resumes from records. Smoke files run first. `LICENCE.txt` and `SOURCE.json` follow, and `MANIFEST.json` comes last. `verify` re-checks sizes and SHA-256.

**Politeness.**
- `robots.txt` is checked for every URL before the run. A disallow refuses the run (exit 3).
- Listing builders are sequential, with intervals of 1.5 s (Signbank) and 3 s (PopSign), and back off on 429/503, honouring Retry-After.
- No sign-in, cookie, form or click-through is used anywhere.
- Two sources refuse without `--owner-approved-direct-links`:
  - DailyMoth, because of `robots.txt` `Disallow: /` on the publisher's documented download host;
  - PopSign v2.1, because its release status is ambiguous and the host returned 503.

**Tests:** `tests/test_acquire_open_sources.py`, 18 tests, no network. They cover:
- the byte-exact run and verify;
- resume;
- write-once;
- each publisher checksum (sha256, md5, git) mismatch;
- the size-change stop without retry;
- exact multipart reads under short reads;
- path-specific robots refusal;
- the owner flag;
- listing write-once and bad paths;
- the Hugging Face tree parser;
- the Signbank page parser;
- 503 backoff;
- unreadable robots denying.

**Frozen listings** (metadata only, 2026-12-29):

| Slug | Files | Size | Checksums | Prefix (`acquisition/2026-12-29-v1/…`) |
|---|---:|---:|---|---|
| `dm70-full` | 3 | 29.01 GB | README MD5 | `dailymoth-70h-full` |
| `gigahands-hand-poses` | 236 | 15.30 GB | LFS SHA-256, revision `0908ac4b` | `gigahands-hand-poses` |
| `mysign` | 5,006 | 149.83 GB | LFS SHA-256 and git SHA-1, revision `976b74b0` | `mysign` |
| `studio-galt` | 6 | 0.54 GB | LFS SHA-256 and git SHA-1, revision `381a631d` | `studio-galt-slma` |
| `aslsignbank-videos` | (listing built at run time: ECV → pages → HEAD, about 3 h at 1.5 s per request) | ≈ 0.7 GB | none published; the stream's SHA-256 is recorded | `aslsignbank-videos` |
| `popsign-v2.1-new` | (built at run time, 312 signs × 3 splits) | ≈ 0.6–0.8 TB (estimate) | none published | `popsign-v2.1-new` |

**Costs.**
- **Pods:** one 8-vCPU CPU pod at ≈ $0.32–0.37/h (the 12-29 Runpod CPU3/CPU5 general-purpose list price).
- **Storage:** R2 at ≈ $0.015/GB-month (Cloudflare list price), no egress fees.
- **Not launched:** no listing was built that needs page crawling, and no data file was fetched.

---

## 4. One-line asks for the owner (each needs an explicit go)

| # | Source | Size | Licence | Cost | Ask |
|---|---|---|---|---|---|
| **A1** | DailyMoth-70h full (raw videos + unblurred clips + manifests) | 29.0 GB | CC BY-NC 4.0 | pod < $0.50; R2 ≈ $0.44/month | Approve fetching the README's three direct links despite the host's `robots.txt` `Disallow: /` (same host as the approved val/test job), **and** choose (a) training excludes the 278 eval videos (35.6 h) or (b) a new fresh-eval source |
| **A2** | ASL Signbank public videos | ≈ 0.7 GB, about 3,500 signs | CC BY-NC-SA 4.0 (re-use invited) | pod about 3–4 h ≈ $1.3, or the Mac; R2 ≈ $0.01/month | Approve a polite sequential crawl (1.5 s per request) of public entry pages and videos. Optionally, write to the project lead for higher-quality originals (needs your OK to send) |
| **A3** | PopSign v2.1, 312 new signs | ≈ 0.6–0.8 TB | CC BY 4.0 (card), but the v2.0 page says unreleased | pod ≈ $3–6; R2 ≈ $10–12/month | Ask the publisher (popsigngame@gmail.com or thad@gatech.edu) whether v2.1 is released and whether an archive exists. Mirror only after a yes |
| **A4** | GigaHands `hand_poses/` | 15.3 GB | CC BY-NC 4.0 | pod < $0.30; R2 ≈ $0.23/month | Approve as a hand-articulation prior (no MANO in any release) |
| **A5** | MySign FBX | 149.8 GB | CC BY-NC-SA 4.0 | pod ≈ $1; R2 ≈ $2.25/month | Approve as a finger and signing-motion prior (BIM; never ASL entries) |
| **A6** | Studio Galt JSON + glTF packs | 0.54 GB | CC0 | < $0.10 | This is O4: approve fetching for a Deaf reviewer's sample check |
| **A7** | A commissioned collection: about 900–1,150 signs × 8–16 Deaf signers, studio framing, consent covering a CC BY-NC-SA model | 5–15k takes, about 10–40 recording hours | own consent form | outside compute | Decide whether to pursue. It is the only route found to 70–80% gate-passing clean coverage |
| **A8** | Lawyer (adds to O2) | — | — | — | BY-SA data in BY-NC-SA weights; STS-type addenda; PD status of contract interpreters (Commons White House) |

Not asked: STS-Mocap (its addendum conflicts with gate M) and the Kaggle rerun set (sign-in; low value).

---

## 5. What I could not verify

- **PopSign v2.1:** formal release, signer count and total size. The listing crawl stopped at 503s.
- **ASL Signbank:** clip resolution and framing (no clip was downloaded), and the exact public count (about 3,513 per the research pass). The listing will measure both.
- **DailyMoth:** the content of `raw_videos.tar.gz` (sizes and MD5 come from the README and HEAD only), and whether all 496 videos are full episodes.
- **MySign:** whether its FBX files embed an SMPL-X mesh.
- **GigaHands:** the frame rate inside `keypoints_3d`.
- **MOTIF:** hours and which licence governs.
- **Literature:** rows other than ASL Citizen Table 5 and Uni-Sign Table 8 were not re-read here (section 1.6).
- **ASL Signbank's "5 to 10 percent" sentence:** the conditions page allows use "as long as the material is properly cited" and "does not constitute more than 5 to 10 percent of the work". The research pass read this as applying only to commercial publications, but the wording is ambiguous. Ask the project lead (A2) before Signbank clips form a large share of any training set.
- **Gate projection:** it is an extrapolation from across-entry fits. Only a gate on a newly recorded set can confirm the ≥ 8-signer target.

## 6. Reproduction

```
# inputs: clean_retrain_vocab.py's --data-dir and --cache-dir (its section 9), plus in --data-dir:
#   popsign_v2_1_glosses.txt  = data/lexical_lists/popsign_v2_1_glosses.txt
#   studio_galt_catalog.csv   = huggingface.co/datasets/StudioGaltMocap/sign-language-mocap-archive/resolve/381a631d.../catalog/catalog.csv
#                               (sha256 557ebf8c8d5b925e316e4d06a2a12b12a226c43eb9222a1c8369bffdfdc860f3)
OPENBLAS_NUM_THREADS=1 nice python scripts/data_needs_curve.py --cache-dir C --data-dir D --output-file reports/data_needs_curve.json
python -m pytest -q tests/test_data_needs_curve.py tests/test_acquire_open_sources.py
python scripts/acquire_open_sources.py sources
```

The run takes about 30 s on the Mac.
