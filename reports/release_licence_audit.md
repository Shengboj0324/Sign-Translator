# Release licence audit: what a How2Sign + ASLLRP public build can ship

Written 2026-12-20 (UTC). Read-only on R2 except one write-once object: `round20/release-audit/d20-free.json` (section 4). No pod and no instrument read were used. C20, the reserve, How2Sign c00 and every test partition were not read. The rater draw was read only for its 260 sign ids, to exclude them.

**Sources.** Every claim below cites one of these. The SHA-256 of each was checked against the pin given.
- `run.json` / `best.json` of each training run under `training-runs/<run>/`.
- The three generator mixes (`round3c-mixed-v1`, `round10-mixed-v1`, `round14b-mixed-v1`), downloaded whole and scanned one record at a time. Only the `train` partitions were counted; other partitions are given as totals only.
- The pod scripts and code paths named in each row.
- The 2026-10-24 licensing review (`Model weights licensing review.md`, the owner's checkout, not tracked in git) and later notes in `docs/NEXT_PHASE_PLAN.md`.

"Releasable" means How2Sign (CC BY-NC 4.0) or ASLLRP / DAI 2 / ASLLVD / RIT / Sign Bank. The second group is releasable under Carol Neidle's written "YES" of 2026-10-23, on her conditions. Everything else is not releasable in the first public build: ASL Citizen, ASL STEM Wiki, YouTube-ASL, Sem-Lex, WLASL, the NVIDIA set, and any data the review did not cover.

## 1. Conclusion

**The official path cannot ship in a How2Sign + ASLLRP build. Three trained models block it, and two smaller items need a refit or a permission.**

1. **The motion tokenizer `d2` (step 5000) is not releasable.**
   - It was fine-tuned from `s8` step 34000.
   - Both were trained on `round3c-mixed-v1`, which holds **99,918 YouTube-ASL clips: 151.2 of its 190.3 training hours (79%)**.
   - Every generated frame is decoded by it, and so are the copies v3d trained on.
2. **The generator prior W14b (step 30000) is not releasable, and neither is its warm-start chain (F12 ← L11c).**
   - W14b trained on `round14b-mixed-v1`: YouTube-ASL 99,918 clips (151.2 of 202.7 h), Sem-Lex 26,698 and WLASL 1,045, besides How2Sign, ASLLVD, RIT and ASLLRP plan lines.
   - F12 and L11c trained on `round10-mixed-v1`, which also holds YouTube-ASL and WLASL.
   - The text encoder is part of the prior: a byte-level encoder (`text_model: null`), trained from scratch on those mixes' English, YouTube captions included.
3. **The best-of-16 selector, recogniser v3d (step 12000), is not releasable.**
   - Of its 65,483 training clips, only 6,371 (9.7%) are releasable: ASLLVD 2,447 and RIT 3,924. The rest are ASL Citizen 39,253, Sem-Lex 17,562 and WLASL 2,297.
   - Its label space is ASL Citizen's 2,731 glosses, mapped through `asl-citizen-gloss-map.json`.
   - Half its training views are `d2`-decoded copies.
   - A replacement is built (section 4), and a draft rule compares it with v3d.
4. **The word vocabulary `r10` needs a cut and a permission.**
   - 278 of its 2,378 entries come from WLASL alone, and WLASL clips feed the typical duration of 457 of the other 2,100.
   - Cutting WLASL lowers coverage. On D20 without the rater draw (240 sentences), the kept-token share falls from 47.6% to 43.3%, signed words fall by 8.9% (1,880 to 1,712), and sentences with no word rise from 6 to 9.
   - The vocabulary itself is ASLLRP-derived lexicon data: English entries derived from Sign Bank gloss labels, plus their durations. The review says no ASLLRP lexicon or annotations are released without Neidle's written scope, and a build cannot run without this list.
5. **The stage-2 timing model `42389ca4…` must be refitted.**
   - It is refitted at every run from ASLLRP train utterances, ASLLVD annotated spans and r10's typical seconds, which carry WLASL.
   - Its inputs also include `asl-citizen-gloss-map.json` and ASL-LEX 2.0. ASL-LEX is CC BY-NC 4.0 per `docs/RESEARCH_CONTRACTS.md` and was not in the 10-24 review.
   - The parts the official arm reads (the gap ratio and the isolated sign seconds) do not reach ASL Citizen. The model and its pinned hash still contain a lexicon built with the ASL Citizen map.
   - A clean refit takes CPU minutes. Its hash will differ, so every pin of `42389ca4` must change.

**Also outside the review, so lawyer questions, not retrains:**
- **Gaze.** The How2Sign states' gaze channels, which the tokenizer and prior learned, are calibrated on MPIIFaceGaze. That dataset is CC BY-NC-SA 4.0 per `docs/CONTINUOUS_TRAINING.md`, and share-alike may bind the weights. The review recommended CC BY-NC, not SA.
- **The MediaPipe Tasks model files** behind the monocular channels: their licence was not checked here.

**Already clean, or clean after a cheap refit:**
- the sentence-length predictor (How2Sign train only);
- the selection rules and composition code;
- the decoder gains, which were fitted on How2Sign train but must be refitted for a new tokenizer;
- the locus planner's constants (two-view How2Sign);
- the avatar and every asset it loads (MakeHuman CC0, pinned commit and pack hash);
- the render filter and collision code (ours).

**What a release build costs** (section 3):

| Item | Hours |
|---|---|
| Clean tokenizer | about 6–8 |
| Clean prior, from scratch | about 10–16 |
| Word cache and composition reads | about 10–20 |
| Release-clean selector, retrained on the new tokenizer's copies | about 3–5 |
| Declared comparison read | about 60–80 |

- **Total:** about **90–130 L40S hours**, roughly **\$80–140** at \$0.86–1.11/h, or 1–2 days of wall clock on 4 pods under the \$5/h cap.
- **Quality risk:** large and unmeasured. The clean mix has 41.0 h of motion against 202.7 h, and 30,391 training records against 158,052. YouTube-ASL's effect on composed words has never been ablated. The one measured data effect (adding Sem-Lex) was +0.19 BLEU [−0.07, +0.48].

## 2. The inference path, item by item

The official arm, as pinned in `runpod/fleet/round20_phase_b.sh` and the plan (lines 6586, 6611, 6798):
- text, then stage-1 word selection on r10;
- each word generated by W14b at its typical seconds, then the best of 16 samples by v3d;
- composition: `core_crossfade` at sign-fitted timing, core margin 0.1, gains on;
- the predicted sentence length;
- the avatar render.

| # | Item, its role | File / R2 key (pin) | Built or trained on (evidence) | Licence of that data | Ships in How2Sign + ASLLRP? |
|---|---|---|---|---|---|
| 1 | **Text normalisation, stop words, inflection fallback** (stage-1 selection) | `signtranslator/generation/compositional.py` (`normalise`, `STOP_WORDS`, `inflection_candidates`, `selection_details`) | Hand-written rules; no data | n/a | **Yes** |
| 2 | **Word vocabulary r10**: the entries and their typical isolated seconds (word generation length; sign-fitted weights) | `compositional.training_vocabulary(round10-mixed-v1, isolated_corpora)`; mix `acquisition/2026-10-17-v1/youtube-asl-v1/round10-mixed-v1/manifest.json` (ccfd10b8…); corpora `asllvd-text-v1`, `rit-text-r6`, `wlasl-text-r6` (`compositional.ROUND15_CORPORA`; no Sem-Lex in round10) | 2,378 entries. By training corpus: ASLLVD+RIT 1,072; ASLLVD 433; ASLLVD+RIT+WLASL 396; **WLASL only 278**; ASLLVD+WLASL 144; RIT 47; RIT+WLASL 8. Typical seconds are medians over all of an entry's train clips, WLASL's included (457 of the 2,100 non-WLASL entries change without WLASL) | ASLLVD and RIT: ASLLRP Sign Bank terms (the manifest's `license` field), permission held. WLASL: C-UDA 1.0, research-only. The entry texts are "derived from the Sign Bank gloss labels" (manifest `license` field) | **No as is.** Drop the 278 WLASL-only entries and recompute seconds without WLASL (free; coverage cost in section 1). Shipping the remaining ASLLRP-derived list needs Neidle's written scope (review §2.4, gap 4) |
| 3 | **Sentence-length predictor** (predicted timing) | `composition_v2.fit_duration_model(manifest)` with the evaluation mix (`round15_compose_eval.py`, line 1036), fitted at run time | Least squares over How2Sign train records of round10-mixed-v1: 18,289 records (the a3 ledger: "duration model … 18,289 records") | How2Sign CC BY-NC 4.0 | **Yes** (the coefficients are two numbers; credit How2Sign) |
| 4 | **Stage-2 model `42389ca4…`**: the sign-fitted plan's weights (`isolated_sign_seconds`: ASLLVD annotated spans, the trimmed/annotated ratio) and gap ratio (`gap_ratio`: ASLLRP train gaps and lexical sign lengths) | `scripts/round15_stage2_fit.fit_model`, refitted at every run and pinned by `--expect-model-sha256` (`round20_phase_b.sh`, `MODEL=42389ca4…`) | Inputs (`round15_stage2_fit.KEYS`): `derived/signbank-v1/utterances.json`, `derived/asllrp-dai2-v1/english-gloss-v1/pairs.json` (ASLLRP train; test never read), `derived/signbank-v1/lexicon.json`, **`derived/signbank-v1/asl-citizen-gloss-map.json`**, **`asl-lex-2.0/signdata.csv`** (080ecc3d…), and the r10 mix (vocabulary, ASLLVD spans) | ASLLRP: permission held. ASL Citizen gloss list: under ASL Citizen's licence. ASL-LEX 2.0: CC BY-NC 4.0 per `docs/RESEARCH_CONTRACTS.md` (not in the 10-24 review). WLASL: through r10's typical seconds | **No as pinned.** The parts the official arm reads (`fitted_plan`'s weights and gap ratio) come from ASLLRP, ASLLVD and r10 seconds. The model object also holds a lexicon and structure built with the ASL Citizen map and ASL-LEX. Refit on a clean mix without `citizen_map` and ASL-LEX (CPU minutes); the hash changes. Whether today's numbers change without the citizen map is **UNVERIFIED** (no refit run) |
| 5 | **Generator prior W14b step 30000**, with its **byte-level text encoder** and grammar/locus feature heads | `training-runs/tokens-rvq-d0b-prior-r14b-w14b/checkpoints/step-00030000.pt` (0a689471…, `round20_phase_b.sh`) | `run.json`: `manifest_key` round14b-mixed-v1 (710a3941…), 157,458 train records, `init_key` F12 step 60000 (99b235d3…), `text_model: null`, corpus weights ASLLVD 3, RIT 3, WLASL 3, Sem-Lex 2. Mix train partition: **YouTube-ASL 99,918 (151.2 h)**, Sem-Lex 26,698 (9.9 h), How2Sign 18,289 (33.9 h), RIT 5,295 (2.7 h), ASLLVD 5,155 (2.5 h), ASLLRP plans 1,652 (1.9 h), WLASL 1,045 (0.6 h) | YouTube-ASL: medium risk (DMCA §1201; review §2.3). Sem-Lex: CC BY-NC-SA 4.0, research-only here. WLASL: C-UDA, research-only | **No** |
| 5a | W14b's warm start **F12 step 60000** | `training-runs/tokens-rvq-d0b-prior-r12-f12/` | `run.json`: round10-mixed-v1 (ccfd10b8…), 130,760 train records, init L11c step 20000 (0dc0b212…). Mix train: YouTube-ASL 99,918, How2Sign 18,289, RIT 5,295, ASLLVD 5,155, ASLLRP plans 1,652, WLASL 1,045 | as above | **No** (carried into W14b's weights) |
| 5b | F12's warm start **L11c step 20000** | `training-runs/tokens-rvq-d0b-prior-r11-l11c/` | `run.json`: round10-mixed-v1, from scratch (`init_key: null`), RIT/WLASL/ASLLVD at weight 60 | as above | **No** |
| 5c | Grammar features and locus planner (inputs to the prior's encoder at inference) | `grammar_motion/text.py` (`token_features`), `grammar_motion/loci_conditioning.py` (`plan_loci`, `PLANNED_SLOTS`) | Rules. The four slot directions are measured on two-view How2Sign (module text) | How2Sign | **Yes** |
| 6 | **Motion tokenizer d2 step 5000** (codes to motion, every generated frame) | `training-runs/tokens-rvq-d0b-r3d-d2/checkpoints/step-00005000.pt` (021ee00a…) | `run.json`: round3c-mixed-v1 (004bf659…), 124,421 train records, How2Sign weight 2, init **s8 step 34000** (36f2c84e…). s8's `run.json`: round3c-mixed-v1, from scratch. Mix train: **YouTube-ASL 99,918 (151.2 h)**, How2Sign 18,289 (33.9 h), ASLLVD 5,156 (3.3 h), ASLLRP plans 1,652 (1.9 h) | YouTube-ASL: medium risk | **No** |
| 6a | **Decoder gains** (body 1.1664, hands 1.2782 / 1.2674) and head smoothing 0.1 s | `training-runs/tokens-rvq-d0b-r3d-d2/decoder-gains-step-00005000.json` (1437b965…); `exposure_diagnostic.make_post` | `fit_tokenizer_gains.py`: How2Sign train records only (lines 73–74), 300 clips, ratios of d2's round trip; `fidelity_key` `round3d/tokenizer-fidelity-d2-gained.json` | How2Sign; but the numbers are d2's | **Data yes, numbers no**: refit for any new tokenizer (CPU) |
| 7 | **Best-of-16 selector: recogniser v3d step 12000** (picks 1 of 16 samples per labelled entry) | `training-runs/sign-recognizer-v3d/checkpoints/step-00012000.pt` (0c6c10e2…; run.json 3b50a816…), `round20_word_cache.py --recognizer-run sign-recognizer-v3d` | `run.json` `data.corpora`, train clips: **ASL Citizen 39,253**, **Sem-Lex 17,562**, **WLASL 2,297**, ASLLVD 2,447, RIT 3,924. `labels_from_run: sign-recognizer-v2`: 2,731 ASL Citizen glosses. `gloss_map_key` asl-citizen-gloss-map.json. `recon_prefix` `derived/recognizer-v3/recon-f12-d2-v1` (`recon_p` 0.5): d2-decoded copies | ASL Citizen: high risk, release needs Microsoft's written permission (review §2.2). Sem-Lex, WLASL: research-only. d2: as row 6 | **No.** Replacement in section 4 |
| 7a | Fallback scorer for entries without a v3d label (267 of 705 D20 entries): the prior's own PMI | `rerank.word_pmi` with W14b | W14b (row 5) | as row 5 | Follows the prior |
| 8 | **Composition**: core cut (`core_window`, margin 0.1), crossfade and linear bridges, sign-fitted plan, predicted-length fill | `compositional.py` (`core_window`, `render`), `compositional_grammar.fitted_plan`, `round15_stage2.render_form`, `round20_lib.cached_material` | Rules. The activity thresholds are `build_trimmed_word_manifest.py`'s declared defaults (`TRIM`); the weights and gap come from rows 2 and 4 | n/a beyond rows 2 and 4 | **Yes** (code) |
| 9 | **Avatar**: retarget, motion filter `FILTER_V1`, collision correction, face units, Blender render | `scripts/render_avatar.py`; `signtranslator/avatar_render/*`; assets under `Sign Translator Stage Documentation/evidence/w1-w2-2026-09-26/source-intake/` | Body, eyes and face pose units from MakeHuman commit a8bc2d54… (`intake.json`); teeth, tongue, top, hair, brows and lashes from the system asset pack (sha b542127a…, `makehuman-system-assets/intake.json`). The filter and collision code are ours; bone lengths are MakeHuman's default body | Assets CC0 1.0 (`LICENSE.ASSETS.md`; the pack's `intake.json` licence field). MakeHuman's *code* is AGPL, but no MakeHuman code is loaded: the loaders are ours. Blender is a tool, not shipped | **Yes.** Keep the intake files and CC0 notices with any shipped assets |
| 10 | **Data baked into every training state** (the generator learned these channels) | How2Sign two-view states `derived/full-v1/how2sign-two-view-v1/`; monocular corpora's states | Sapiens-1B 2D keypoints (CC BY-NC 4.0, `docs/CONTINUOUS_TRAINING.md:92`); MediaPipe Tasks models (hashes in the Sem-Lex provenance block; **licence UNTRACED here**); **gaze calibrated on MPIIFaceGaze** (`scripts/fit_gaze_model.py`; `triangulate_how2sign_sessions.py:253` passes the gaze model) | Sapiens: CC BY-NC (credit, review §2.6). MPIIFaceGaze: **CC BY-NC-SA 4.0** per `docs/CONTINUOUS_TRAINING.md:176`, **not in the review** | Sapiens yes. Gaze: lawyer question (share-alike). Options: license the weights BY-NC-SA, or drop or refit the gaze channels in the retrain. MediaPipe: check before release |
| 11 | Instruments, *not* on the inference path: back-translator v1, recogniser v2 (spotting guard), parent, mirror | `training-runs/back-translator-kp2d-uwb-ft-v1`, `sign-recognizer-v2` | v1: UWB YouTube-ASL keypoints plus How2Sign text. v2: ASL Citizen plus ASLLVD (`run.json`) | n/a for shipping | **Not shipped**; the review keeps text-producing instruments out |

**Metadata gap found.** The `license` field of all three generator mixes lists ASLLRP, ASLLVD, RIT, YouTube-ASL, WLASL and (14b) Sem-Lex, but **not How2Sign**, although How2Sign is in each mix's training data. `build_model_card.py` has to take How2Sign's notice from elsewhere; the mix field should be fixed when the clean mix is built.

**The R2 prefix is not evidence.** Every mix lives under `acquisition/2026-10-17-v1/youtube-asl-v1/…`, a naming accident of round 3. The contents are what count, and they are counted above per corpus.

## 2a. Draft lever L: the concept map (added 2026-12-27; not on the inference path until a declared read adopts it)

| # | Item, its role | File (pin) | Built from | Licence of that data | Ships in How2Sign + ASLLRP? |
|---|---|---|---|---|---|
| 12 | **Concept map v2.1** (`concept_map_v2.json`, tag v2.1: 934 words; v1, 992 words, kept for provenance; same sources): English words mapped to existing vocabulary entries (lever L, `signtranslator/generation/lexical_miss.py`); with its candidate list and curation | `signtranslator/generation/concept_map_v2.json` (v2.1, `15e91012…`) and `concept_map_v1.json` (`5a24ca16…`), `concept_map_candidates_v1.json`, `concept_map_curation_v1.json`, `concept_map_curation_v2.json`; builder `scripts/build_concept_map.py` | **ASL-LEX 2.0** `signdata.csv` (`080ecc3d…`): EntryID, LemmaID, SignBankLemmaID, the English translation fields. **ASL Signbank public ECV** (`asl.ecv`, `7f51c84d…`, snapshot 2026-10-18): glosses and their English keywords. The r10 vocabulary and gate v1 (entries only). The files hold glosses, English translation words and source IDs; no video | **ASL-LEX 2.0: CC BY-NC 4.0** (site footer; the download page body says CC BY 4.0: the stricter reading applies until resolved). Attribution: Sevcikova Sehyr et al. 2021 (JDSDE), Caselli et al. 2017 (BRM). **ASL Signbank ECV: aslsignbank.com terms** (the site's content is CC BY-NC-SA per `docs/RESEARCH_CONTRACTS.md`'s source table; the ECV snapshot's terms are not separately stated) | **Not as is for a commercial release.** A non-commercial research release can carry it with attribution (and, for the Signbank-derived entries, share-alike). For any other release: rebuild the table from ASL-LEX only after confirming its CC BY reading, or get Signbank's written permission, or re-derive the mappings by hand from a permissively licensed source. The irregular table (`IRREGULAR` in `lexical_miss.py`) is hand-written English grammar: **Yes** |

- Not shipped today: L is a draft and no configuration switches it on. A configuration that adopts it (RC0 candidate v5) must carry this row into its model card.
- The miss inventory (`reports/vocab_miss_inventory.json`) also lists glosses from Sem-Lex, WLASL, ASL Citizen and the ASLLRP Sign Bank (counts and top words only). It is a report and not on any inference path.

## 3. What each block costs to replace

Hours are L40S hours at the wall clock the stored logs show:
- s8: 16,754 s for 39k steps;
- d2: 2,819 s for 15k steps;
- L11c: 7,570 s for 20k steps;
- F12: 33,031 s for 60k steps;
- W14b: 15,912 s for 30k steps;
- word caches: 2,892 samples per hour per L40S (4 processes; `round20_phase_b.sh`).

Prices are \$0.86–1.11 per L40S hour, under the \$5/h cap. The clean mix is How2Sign 18,289 + ASLLVD 5,155 + RIT 5,295 + ASLLRP plans 1,652 = **30,391 training records, 41.0 h**, against round 14b's 158,052 and 202.7 h.

| Block | Replacement | Data | GPU | Expected quality risk (evidence) |
|---|---|---|---|---|
| Tokenizer d2 | s8-then-d2 recipe from scratch on the clean mix; fidelity, domain and recognisability checks; gains refit | clean mix | about 6–8 h (s8 4.7 h + d2 0.8 h + checks), \$6–9 | Medium. d2 already loses on its own round trip: real monocular through it reads −0.262 BLEU [−0.613, +0.077] and −0.017 nats [−0.026, −0.008] on D20 (plan, "tokenizer round trip"). A tokenizer trained on 41 h instead of 190 h may lose more. The How2Sign-only tokenizer of round 1 (`tokens-rvq-d0b-full-v1`, 19,180 records) failed the ASLLRP domain check (blink 1.91×, plan line 574); the clean mix includes ASLLRP, which that one did not. **Untested** |
| Prior W14b (and F12, L11c) | One prior from scratch on the clean mix at W14b's recipe (history dropout 0.5, part-valid loss, history stages 1, ASLLVD/RIT at weight 3); no warm start, since every existing checkpoint carries YouTube | clean mix | about 10–16 h (one 60k-step run ≈ 9 h, as F12; smoke and pilots extra) | **High and unmeasured.** (a) Sem-Lex's addition was the only measured data lever: W14b against F12 composition +0.19 BLEU [−0.07, +0.48] on the 1,000 (plan, round 15 amendment 5); the clean build loses it. (b) The clean build loses WLASL's 278 entries: −4.3 points of kept tokens on D20-free. (c) YouTube-ASL (75–79% of all hours) has never been ablated for composed words: **no evidence either way**. Its sentences mostly teach the sentence prior, which composition does not use, but they also shaped the shared encoder and the tokens. (d) A floor: real isolated clips composed (the a1 oracle, ASLLVD/RIT/WLASL clips) read 2.219 on D20 against generated best-of-16 at 2.328, so words close to their real clips are not the bottleneck. How2Sign end-to-end collapses at every data scale (literature; rounds 16–19 ≤ blank), but composition does not depend on it |
| Word caches and reads on the new prior | Best-of-16 cache for D20 (705 × 16 samples) and the composition reads (Phase A style) | — | about 4 h cache + 1–2 h per arm read; 10–20 h with the declared reads | — |
| Vocabulary | r10 minus WLASL; seconds recomputed | ASLLVD + RIT | 0 | Coverage −4.3 points (47.6% → 43.3% kept tokens on D20-free; 3 more empty sentences). Needs Neidle's written scope to ship the list |
| Stage-2 timing model | Refit without `citizen_map` and ASL-LEX, on the clean mix | ASLLRP train, ASLLVD spans | 0 (CPU minutes) | Small; to verify by refitting today's mix without the map and comparing tables (not done) |
| Selector v3d | Release-clean selector (section 4), then retrained on the clean tokenizer's copies | ASLLVD + RIT train (10,450 clips, 2,100 entry labels, median ~5 clips per label) | 3–5 h per training; the declared comparison read about 60–80 h (24 draws) | v3d's best-of-16 gain on D20 is +0.048 nats [+0.026, +0.072] and +0.385 BLEU [+0.014, +0.791] over one plain sample (a4 n16 vs a0). The clean selector has about 6× fewer clips and one or two signers per corpus, so losing part of that gain is plausible. The read (section 4) measures it. Fallbacks: the prior's PMI rerank, or no selection (a0: 1.943 on D20) |
| Gaze channels | Lawyer, or drop `left_gaze` / `right_gaze` from the clean tokenizer and prior, or refit the calibration on data the build may ship | — | 0 extra (part of the retrain) | Small on the instruments (face forms read as real on v1); the avatar then needs a gaze rule |

**Totals.** About 30–50 h to retrain (tokenizer, prior, selector, gains), plus about 60–80 h of declared reads. That is **90–130 L40S hours, \$80–140**, at most 4 L40S at once (\$4.36/h, under the cap).

## 4. The release-clean best-of-16 selector

### 4.1 Design

**Data.** The generator's own ASLLVD and RIT training records:
- `asllvd-text-v1` and `rit-text-r6` of `round10-mixed-v1`, the very clips the prior learned its words from;
- train partition for training;
- validation split into a selection half and a gate half (`recognizer_corpora.split_validation`; clip-disjoint, since each corpus validates on one signer);
- test partitions and How2Sign c00 refused (`check_loadable`).

**How2Sign's role.** How2Sign has no sign-level labels, so it serves only as the conform template: the first How2Sign train state, c01 or c02, never c00.

**Label space.** The generator's own entries, upper-cased (`entry` mapping). `round20_lib.entry_label` finds an entry's label with no change, and no ASL Citizen gloss list, gloss map or ASL-LEX code is read.
- On D20-free, 413 of the 472 selected entries get a label (87.5%), against 313 (66%) under v3d. 283 have both.
- Entries without a label fall back to the prior's PMI, as now.

**Recipe.** v3d's recipe on this data: d_model 256, 4 layers, augmentation with validity dropout 0.3, 24 fps, real plus `d2`-decoded copies at p 0.5, selection on the select halves. For the comparison with v3d, the decoded copies come from `d2`, the tokenizer the current generator decodes with.

**Release status.**
- The run records `release.release_ready: false` while its copies come from a tokenizer outside `RELEASE_CLEAN_TOKENIZERS`, and that is every tokenizer today.
- The shipped selector is the same recipe retrained on the clean tokenizer's copies, together with the generator retrain.

**Code** (all off by default; v2's and v3d's run records are unchanged):
- `signtranslator/generation/recognizer_corpora.py`:
  - the `entry` mapping;
  - `corpus=NAME` spec filters and `filter_corpus`;
  - `entry_labels`;
  - `release_check`, with `RELEASABLE_CORPORA`, `RELEASE_LABELLED_CORPORA` and `RELEASE_CLEAN_TOKENIZERS`.
- `scripts/train_sign_recognizer.py`:
  - `--release-clean` and `--primary-corpus`;
  - refuses `--labels-from-run`, any other mapping, any corpus outside ASLLVD and RIT, and a non-releasable template;
  - writes run.json's `data.release` block.
- `scripts/round20_word_cache.py`:
  - `--alt-recognizer-run` with `--alt-prefix`: every sample is generated once and read by both recognisers, and two complete caches are written that differ only in the choice;
  - `--draw` accepts the pinned D20-free set besides D20.
- `scripts/release_selector.py`:
  - `free-set`: D20 without rater draw 1, stored write-once as `round20/release-audit/d20-free.json`, sha `44bdb083…`, 240 clips (c01, c03, c05). It loads through `round20_lib.load_sentence_set` against round10.
  - `accuracy`: the held-out read below.
- `tests/test_release_selector.py`: a local smoke on a tiny mixed store. Its parts:
  - training on the ASLLVD and RIT text records only, with YouTube, Sem-Lex, the test partitions and c00 never loaded;
  - every refusal;
  - the accuracy read against a comparator with an ASL Citizen-style label space;
  - the free set;
  - a paired cache with shared samples and reversed choices.

### 4.2 Draft rule (not declared; no clock time; for independent review)

**Question.** Can the release-clean selector replace v3d as the best-of-16 scorer without a loss in what best-of-16 buys? Today it is measured with the current generator; the shipped version is retrained in the clean build.

**Order:**
1. Build the copies, train, and run the precondition.
2. Run the D20-free read.
3. Write one verdict.

Nothing is adopted before the verdict, and nothing in the official arm changes until the owner adopts it.

**Step 0: decoded copies (CPU pod).**
```
build_recon_states.py --manifest <round10>@ccfd10b8… --corpus asllvd-text-v1 --corpus rit-text-r6 \
  --prefix acquisition/2026-10-17-v1/youtube-asl-v1/round20/release-audit/recon-rc1-d2 --shards 4 …; --merge
```
The tokenizer and gains are v3d's (d2 step 5000; `recon-f12-d2-v1`'s config). The index sha is pinned before training.

**Step 1: training (one L40S).**
```
train_sign_recognizer.py --run sign-recognizer-rc1 \
  --manifest-key <round10> --manifest-sha256 ccfd10b8… --release-clean --primary-corpus asllvd-text-v1 \
  --corpus <round10>@ccfd10b8…:entry:1:corpus=rit-text-r6 \
  --conform-template <round10>@ccfd10b8…:how2sign-two-view-text-v1 \
  --recon-prefix …/release-audit/recon-rc1-d2 --recon-index-sha256 <pin> --recon-p 0.5 \
  --augment --validity-dropout 0.3 --fps 24 --steps 40000 --patience 8 --max-seconds 8 --min-hand-fraction 0.2 \
  --batch-size 128 --workers 12
```
Everything else is v3d's defaults. A 300-step smoke runs first.

**Step 2: precondition, recogniser accuracy on held-out releasable data.**
```
release_selector.py accuracy --run sign-recognizer-rc1 --baseline-run sign-recognizer-v3d
```
- **Clips:** the gate halves of ASLLVD and RIT validation, real clips only, read by both recognisers.
- **Measure:** top-1 and top-5 of each clip's entry label, with v3d reading its own label through `entry_label`.
- **Paired set:** clips both recognisers can label. Its intervals bootstrap over entries (10,000 resamples, seed 0).
- **The D20 read runs only if both hold:**
  1. the release-clean selector's top-5 on its own gate clips is at least 0.50;
  2. its paired top-5 difference with v3d has a 95% lower bound above **−0.10**.
- If either fails, the selector is reported as failed and the read does not run.
- **Caveats, declared:**
  - each corpus validates on one signer, so the halves are clip-disjoint, not signer-disjoint;
  - v3d trained on these corpora's train clips under other labels, and its checkpoint selection read some ASLLVD/RIT validation clips, which favours v3d.

**Step 3: best-of-16 selection quality on D20-free.**
- **Set:** `round20/release-audit/d20-free.json` (sha `44bdb083…`). D20 without the 260 rater-draw clips, 240 sentences; nothing else of D20, and no C20, reserve or test clip.
- **Draws:** K = **24** fresh draws, numbered **101–124** so that no seed repeats A5's (1–8) or W5's (9–32). Each draw is one `round20_word_cache.py run --draw k --samples 16 --choose 16 --recognizer-run sign-recognizer-v3d --alt-recognizer-run sign-recognizer-rc1` on D20-free, with W14b, gains on, guidance 1.5 and the part temperatures as cached today.
- **Two arms per draw**, identical except the cache. Each runs `round15_compose_eval.py` with the official arm's settings: `core_crossfade`, stage-1 selection, sign-fitted timing, core margin 0.1, `--predicted-duration`, model `42389ca4`, translator v1, `--likelihood`, recogniser v2 for spotting.
  - **V:** v3d's choice;
  - **R:** the release-clean selector's choice.
- **The arms differ only on entries where the two selectors chose different samples.** The share of such entries is reported per draw.
- **Measures, all at predicted timing:**
  - v1 likelihood margin, meaning likelihood minus `blank@predicted`, paired R − V per sentence;
  - BLEU of `core_crossfade@predicted`, paired R − V.
- **Statistics:** a two-way bootstrap over draws × sentences (10,000 resamples, seed 0), plus the t interval over the 24 draw means, using the W5 verdict's functions (`scripts/w5_variant_verdict.py`: `twoway_mean`, `twoway_bleu`, `t_interval`).
- **R is non-inferior to V if all of these hold:**
  1. **Likelihood:** the lower bound of mean(R − V) is above **−0.024 nats** on both the two-way bootstrap and the t interval. That margin is half of v3d's measured best-of-16 gain over one plain sample on D20 (+0.048).
  2. **BLEU:** the two-way lower bound of mean(R − V) is above **−0.50**, W5's margin.
  3. **Guard:** recogniser v2 spotting recall, paired, has a 95% lower bound above −0.02.
  4. **Floor:** the mean wrist speed of R is no further from the pinned real-signer span than V's.
- **Disclosures:**
  - v2 shares ASLLVD training signers with the candidate, so this guard leans toward R. It can fail R, but passing it is weak evidence.
  - v3d spotting is circular for V and is not used.
- **Outcomes:**
  - All four hold: **non-inferior on D20-free.** The clean recipe becomes the release build's selector, retrained on the clean tokenizer's copies.
  - Both point estimates ≥ 0 but a bound missed: **direction only**.
  - Anything else: **not shown**. The release build then needs another selector (prior PMI, or none), and that is reported with v3d's gain as the cost.
- **What this read is not:** no M1 claim, no change to the official arm, no rater packet, and no superiority claim.

**Power.** This is extrapolated, not measured. A5's between-draw SD of a paired likelihood difference on 500 sentences is 0.0245; scaled to 240 sentences, SE ≈ 0.035/√K.

| Draws K | SE (nats) | P(pass) if the true difference is 0 |
|---|---|---|
| 24 | 0.0071 | ≈ 0.90 |
| 16 | 0.0088 | ≈ 0.73 |
| 8 | 0.012 | ≈ 0.34 |

Each row needs the t interval's bound too (t on K − 1 degrees of freedom), which is the binding one.

BLEU at 240 sentences has a wide half-width, so its margin can fail a true 0. That is why it is a separate condition with W5's margin.

**Cost (L40S, \$0.86–1.11/h).**

| Item | Hours |
|---|---|
| Copies (CPU pod) | about 1–2 h, about \$1 |
| Training | 3–5 h |
| Precondition | < 0.5 h |
| Caches: 24 draws × 472 entries × 16 samples ÷ 2,892 per h; the second read of each sample is about 1% extra | ≈ 63 h |
| Compositions and reads: 2 arms × 24 draws × ≈ 0.35 h (A5's 0.72 h per arm-draw on 500 sentences, scaled to 240) | ≈ 17 h |

- **Total:** **≈ 84 L40S hours, about \$72–93**, about 21 h of wall clock on 4 pods.
- **With K = 16:** about \$50–64, with the weaker power in the table.
- Each pod first reproduces one stored a10 clip read exactly, as W5 requires.

## 5. Reproduction

All scratch scripts ran locally under `nice`, one BLAS thread, streaming the manifests one record at a time; the peak was under 1 GB.
- **Corpus counts:** each mix's `train` records grouped by `corpus`, with `continuous.seconds` summed. The SHAs matched the pins (ccfd10b8…, 710a3941…, 004bf659…).
- **Vocabulary support:** `training_vocabulary` on round10's three isolated corpora, with and without WLASL.
- **D20-free coverage:** `selection_details` over the 240 texts.
- **Label coverage:** `round20_lib.entry_label` against v3d's run.json labels.
- **Training chains:** each `run.json`'s `init_key`, followed to `null`.
