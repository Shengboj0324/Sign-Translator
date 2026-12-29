# Redesigning the English-to-ASL planning step toward ASL grammar (prepared 2026-12-28)

**Status: preparation, not adoption.** The owner's rule still holds: no hybrid, gloss or structural change without
evidence. This document and the opt-in prototype get the work ready to build once Deaf reviewer feedback arrives.

- Nothing in the release path imports the prototype. A test enforces this.
- No RC0 v4 pinned file changed (`configs/rc0/candidate_v4_code_pins.json`). A test checks the hashes of the pinned
  files this work reads.
- No declared read, instrument read, GPU or pod was used. Mac only.

Automatic back-translators reward English order. On all three instruments, shuffling the composition's words removes
39–51% of its lead over blank (docs/NEXT_PHASE_PLAN.md, "Word-format forms through v1"). Stage 2's ASL structure cost
the oracle about 0.9 BLEU (reports/phase3_research.md). So **no automatic reader can judge an ASL-order change, and
Deaf raters decide** (section 5).

**Files**

| What | Path |
|---|---|
| Prototype planner | `signtranslator/planning/asl_order.py` |
| Tests | `tests/test_asl_order.py` |
| Corpus statistics and the planner's corpus check | `scripts/asl_order_stats.py` → `reports/asl_order_stats.json` (aggregates only: no sentence, gloss sequence or id) |
| Examples on 12 demo sentences | `scripts/asl_order_demo.py` → `reports/asl_order_demo.md` |
| Rater-test power | `scripts/asl_order_rater_power.py` → `reports/asl_order_rater_power.json` (reuses `scripts/rater_pilot_power.py` unchanged) |

---

## 0. Answer in short

1. **ASLLRP signing is mostly English-order at the level we can measure.**
   - Of utterances with at least two aligned signs, **65% (train) and 67% (val)** keep the exact English order of
     those signs. Mean Kendall τ is 0.76 and 0.75.
   - Only 7.8% and 6.8% of aligned sign pairs are discordant.
   - Caveat: the English is a *translation of the signing*, so it inherits ASL order wherever English allows it.
     These figures are therefore an upper bound on how English-like ASL order is. They are not an estimate for English
     source text.
2. **What does differ, measured:**
   - **Wh-signs move right.**
     - 46% of aligned wh-signs come later in ASL than in English.
     - In English wh-questions, the wh-sign is final-only 40%, initial-only 13%, medial 25%, absent 21%, and doubled
       1% (train).
   - **Because becomes a rhetorical question.** "because" is signed WHY in 77% (train) and 100% (val) of its
     sentences, and under an rhq marker in 79% and 96%.
   - **Pronoun copies close the sentence.** 26% of utterances end in an index sign, and 85% of those copy an earlier
     index of the same person. The project's own research notes said no source quantifies this.
   - **Topics are frequent but rarely move.** 34% of train utterances (43% val) carry a topic/focus span. Only 27% of
     topics come earlier than their English counterpart.
3. **The textbook reorderings are *not* what these signers did.** On an oracle-lexical test (real ASLLRP signs put in
   English order, then reordered), the following rules **lower** agreement with the signed order on both train and
   val:

   | Rule | What the corpus shows |
   |---|---|
   | Time-first | 74% of time signs keep their English rank |
   | Condition-first | Where the English puts the condition second, the signer fronted it in only 12 of 55 cases |
   | Negation-final | 71% of manual negation keeps its English rank |

   The prototype keeps these rules, off by default, so raters can judge them (the corpus test is confounded by
   translation direction; section 2.6).
4. **Wh-final is the one reordering the corpus supports.**
   - Mean τ gain over English order: **+0.059 [0.040, 0.078]** (train) and **+0.052 [0.001, 0.100]** (val).
   - It changes 8–13% of utterances.
   - "Who" is contested: on val, 10 up and 13 down.
5. **The NMM span planner's English triggers agree with ASLLRP's annotated markers** at sentence level:

   | Marker | Precision | Recall |
   |---|---|---|
   | Negation | 0.77–0.82 | 0.90–0.92 |
   | Wh | 0.87–0.97 | 0.94–0.95 |
   | Yes/no | 0.89–0.97 | 0.94–0.99 |
   | Conditional | 0.90–0.92 | 0.88–0.95 |

   For comparison, GPT-4o labelling in Zhang et al. (CHI 2025) had conditional recall 0.05.
6. **Recommended design:** design A (section 3). It combines:
   - a small, corpus-gated reordering (wh-final; because → WHY under rhq);
   - an NMM span planner (wh, yes/no, negation, conditional, topic, rhq);
   - drawing for the three markers the layer lacks (topic, conditional, rhq).

   The decision belongs to a pre-registered Deaf-rater test: **80 sentences × 12 raters**, two arms, gives about 85%
   power for a 10-point comprehension difference (section 5).

---

## 1. Literature review

Sources were checked on 2026-12-28 against arXiv, the ACL Anthology, Crossref or the publisher's page. Numbers come
from the cited source. **UNVERIFIED** marks what could not be confirmed. For the classic linguistics works only the
bibliographic details were confirmed; what they argue comes from abstracts and citing work.

### 1.1 Text-to-gloss and spoken-to-signed planning, 2020–2026

**Rule-based and hybrid planners**

- **TEAM.** Zhao et al. (2000), AMTA ([2000.amta-papers.6](https://aclanthology.org/2000.amta-papers.6)). An English-to-ASL
  system based on synchronous TAG.
- **ViSiCAST/eSIGN HPSG.** Marshall & Sáfár (2002), TMI ([2002.tmi-papers.12](https://aclanthology.org/2002.tmi-papers.12)).
- **Classifier predicates.** Huenerfauth's (2006) planner ([dissertation](https://huenerfauth.ist.rit.edu/pubs/huenerfauth-2006-dissertation.pdf)).
  - It beat Signed English with 15 native signers on grammaticality, understandability, naturalness and a matching
    task.
  - Evaluation: Huenerfauth et al. 2007 ([W07-1907](https://aclanthology.org/W07-1907)); TACCESS 2008
    ([10.1145/1361203.1361206](https://doi.org/10.1145/1361203.1361206)).
- **Swiss sign languages pipeline.** Moryossef et al. (2023),
  [arXiv:2305.17714](https://arxiv.org/abs/2305.17714). Lemmatiser plus rule-based reordering and dropping, then a
  lexicon of poses. This is the closest open analogue to our pipeline. It reports no quantitative results.
- **ASLG-PC12.** Othman & Jemni (2012), LREC SL workshop ([pub 12019](https://www.sign-lang.uni-hamburg.de/lrec/pub/12019.html)).
  - It is *rule-generated from English*, not ASL.
  - The Hugging Face release has 87,710 rows under CC BY-NC 4.0 and calls itself synthetic.
  - High scores on it (e.g. 97.83% ROUGE-L, Varanasi et al. 2024, [2024.loresmt-1.5](https://aclanthology.org/2024.loresmt-1.5))
    measure imitation of those rules.

**Neural text-to-gloss**

- **Progressive Transformers.** Saunders et al. (2020), [arXiv:2004.14874](https://arxiv.org/abs/2004.14874).
  Text→gloss→pose on PHOENIX14T. Multi-channel follow-up: [arXiv:2103.06982](https://arxiv.org/abs/2103.06982).
- **Syntax-aware transformers.** Egea Gómez, McGill & Saggion (2021), BUCC ([2021.bucc-1.4](https://aclanthology.org/2021.bucc-1.4)).
- **Changing the representation.** Walsh, Saunders & Bowden (2022), [arXiv:2210.06312](https://arxiv.org/abs/2210.06312).
  Text-to-gloss BLEU-4 of 26.99 (mDGS) and 25.09 (PHOENIX14T).
- **Select and Reorder.** Walsh, Saunders & Bowden (2024), LREC-COLING ([2024.lrec-main.1266](https://aclanthology.org/2024.lrec-main.1266)).
  Splits gloss selection from a separate reordering step: **the neural analogue of design A's separation** of word
  choice (kept) from order (new).
- **Zhu, Czehmann & Avramidis (2023),** ACL ([2023.acl-long.700](https://aclanthology.org/2023.acl-long.700)):
  - Best PHOENIX test BLEU is 26.32.
  - On **NCSLGR (ASL order, human-annotated; 1,500 / 177 / 178 sentences)**, test BLEU was 10.50 for the baseline and
    12.35 for the best multilingual model.
  - So a neural planner on an ASLLRP-sized corpus reaches about 10–12 BLEU.
- **Data augmentation, gloss→text direction.** Moryossef et al. (2021), [arXiv:2105.07476](https://arxiv.org/abs/2105.07476).
  Rule-based pseudo-parallel data gave +3.14 BLEU (ASL→English).

**LLM planners**

- **Zhang et al. (2025), CHI** ([arXiv:2502.05661](https://arxiv.org/abs/2502.05661)):
  - GPT-4o, few-shot and restricted to a dictionary, produced ASLLRP-style glosses with BLEU-4 of 0.276 (0–1 scale)
    on 1,843 ASLLRP pairs. Adding grammar rules to the prompt did not consistently help.
  - Zero-shot sentence-type labels (precision / recall):

    | Label | Precision | Recall |
    |---|---|---|
    | Yes/no | 0.98 | 0.93 |
    | Wh | 0.93 | 0.98 |
    | Negation | 0.79 | 1.00 |
    | Conditional | 0.95 | **0.05** |

  - **30 DHH raters:** expressions on 3.42 against off 3.55 (0–4 scale), not significant. Raw video scored 3.89.
- **Others:**
  - İnan et al. (2024), [arXiv:2410.14026](https://arxiv.org/abs/2410.14026): LLM gloss plus retrieval.
  - SignLLM, [arXiv:2405.10718](https://arxiv.org/abs/2405.10718): whether it does English→ASL-order glossing is
    UNVERIFIED.
  - SIGNER, [arXiv:2506.07460](https://arxiv.org/abs/2506.07460): gloss plus durations conditioning diffusion,
    motivated by signs produced "in the wrong lexical order". PHOENIX and CSL only.
  - Lea et al. (2026), [arXiv:2604.07606](https://arxiv.org/abs/2604.07606): LLM pseudo-glossing of ASL STEM Wiki and
    FLEURS-ASL, with about 500 interpreter-glossed videos.

**Metrics**

- **Müller et al. (2023),** ACL short ([2023.acl-short.60](https://aclanthology.org/2023.acl-short.60);
  [arXiv:2211.15464](https://arxiv.org/abs/2211.15464)): "BLEU with standard settings and tools is inappropriate for
  gloss outputs". Tokenisation alone moved one score from 25.61 to 10.18.
- **SignBLEU,** [arXiv:2406.06648](https://arxiv.org/abs/2406.06648): scores multi-channel output.
- **Sincan et al. (2026),** [arXiv:2610.00881](https://arxiv.org/abs/2610.00881): survey listing the same metric
  weakness.

**Rule-based against neural, for us**

| Approach | Strength | Weakness |
|---|---|---|
| Rule-based | Transparent; can target one construction | Brittle coverage; none has broad ASL evaluation |
| Neural | Needs 7k–54k pairs (PHOENIX, DGS Corpus) | ASL has about 2k annotated utterances (ASLLRP, NCSLGR), where it reached 10–12 BLEU |
| LLM prompting | Gets questions and negation right | Misses conditionals; no reproducibility guarantee |

### 1.2 ASL syntax

- **Basic order: SVO, with variation.** Fischer (1975), in Li (ed.), *Word Order and Word Order Change*.
  Book-length treatment: Neidle, Kegl, MacLaughlin, Bahan & Lee (2000), *The Syntax of American Sign Language*, MIT
  Press. There NMMs realise syntactic features and spread over their c-command domain.
- **Topic–comment.**
  - Liddell (1980), *American Sign Language Syntax* ([10.1515/9783112418260](https://doi.org/10.1515/9783112418260)).
  - Aarons (1994), BU dissertation: multiple topic types (content UNVERIFIED).
  - Topics carry raised brows and a raised head.
- **Brow raise.** Wilbur & Patschke (1999), *SL&L* 2(1) ([10.1075/sll.2.1.03wil](https://doi.org/10.1075/sll.2.1.03wil)).
  Raised brows mark [−wh] operator contexts: topics, conditionals, yes/no questions. Furrowed brows mark [+wh].
- **Wh-questions: initial, final and doubled are all attested;** the dispute is analysis, not data.
  - Leftward: Petronio & Lillo-Martin (1997), *Language* 73(1) ([10.2307/416592](https://doi.org/10.2307/416592)).
  - Rightward: Neidle et al. (1997), in *Rightward Movement*, Benjamins.
  - Multiple-wh prosody: Churng (2011), *SL&L* 14(1) ([10.1075/sll.14.1.03chu](https://doi.org/10.1075/sll.14.1.03chu)).
  - Abner (2011), WCCFL 28.
- **Negation.**
  - The headshake can negate alone and aligns with constituents: Veinberg & Wilbur (1990), *Sign Language Studies*
    68 ([10.1353/sls.1990.0013](https://doi.org/10.1353/sls.1990.0013)).
  - Language-specific interaction of manual NOT and headshake: Pfau & Quer (2002), *Rivista di Grammatica Generativa*
    27.
  - The headshake starts before the manual sign and spreads over its scope: Neidle et al. (2022),
    [arXiv:2201.07899](https://arxiv.org/abs/2201.07899).
- **Conditionals.** Head thrust and brow raise on the antecedent: Liddell (1986), *Sign Language Studies* 52
  (bibliographic details only).
- **Role shift.**
  - Lillo-Martin (1995), in *Language, Gesture, and Space*.
  - Lillo-Martin (2012), in the *Sign Language* handbook, de Gruyter.
  - Quer (2005), SALT 15 ([10.3765/salt.v15i0.2923](https://doi.org/10.3765/salt.v15i0.2923)).
- **Classifiers.** Emmorey (ed., 2003), *Perspectives on Classifier Constructions*; Supalla (1986). Classifiers are
  depicting and spatial, not lexical slots.
- **Time.** Friedman (1975), *Language* 51: time is set by adverbials or the time line. A primary source for the
  "time-first" convention was not found (UNVERIFIED), and ASLLRP does not show it (section 2.3).
- **Caution.** Neidle (2023), "Challenges for Linguistically-Driven Computer-Based Sign Recognition from Continuous
  Signing for American Sign Language", [arXiv:2311.00762](https://arxiv.org/abs/2311.00762). Continuous ASL varies
  within and across signers, including sociolinguistically. Sentence-level structure is where computational
  approaches are weakest. We read this as a reason to keep rules few and corpus-gated, and to let signers judge.

The project's own deeper notes on loci, agreement, role shift, NMM timing and kinematics are in
`reports/ASL grammar and spatial reference.md` and `research_notes/ASL grammar and spatial reference/`. They are not
repeated here.

### 1.3 NMM generation for avatars

- **Paula (DePaul).** Schnepp et al. (2013), GRAPP ([10.5220/0004217004070416](https://doi.org/10.5220/0004217004070416)).
  40 Deaf viewers identified co-occurring NMMs, and question brows stayed distinct from affect brows.
- **Continuous Profile Models.** Kacorri & Huenerfauth (2016), ACL ([P16-1196](https://aclanthology.org/P16-1196)).
  - Covers five NMM types: yes/no, wh, rhetorical, topic and negative.
  - Trained on 199 BU recordings.
  - With 17 raters, the latent trace beat a single recording (p < 0.005) and a neutral face (p < 0.05).
- **DTW face metric.** Kacorri & Huenerfauth (2015), [W15-5106](https://aclanthology.org/W15-5106).
- **Released stimuli.** Huenerfauth & Kacorri (2014), [LREC pub 14010](https://www.sign-lang.uni-hamburg.de/lrec/pub/14010.html):
  topic, negation, yes/no, wh and rhetorical stimuli with comprehension questions.
- **Neural:**
  - Viegas et al. (2023), *SEM ([2023.starsem-1.1](https://aclanthology.org/2023.starsem-1.1)): glosses plus facial
    action units.
  - Lakhal & Bowden (2025), [arXiv:2508.15988](https://arxiv.org/abs/2508.15988).
  - Zhang et al. (2025), above.

### 1.4 Evaluation by Deaf raters

- **Best practices.** Huenerfauth & Kacorri (2015), *J. Technology and Persons with Disabilities* 3
  ([PDF](https://terpconnect.umd.edu/~hernisa/pub/2015-csun-huenerfauth-kacorri.pdf)):
  - screen raters on life history;
  - run the study ASL-only, so raters do not accept English-like signing;
  - use an outsider host;
  - **self-rated understandability correlates poorly with comprehension, so test comprehension**;
  - use a lower baseline lacking only the feature under test, and a human-video upper baseline.
- **Human video baseline.** Kacorri, Lu & Huenerfauth (2013), TACCESS ([10.1145/2517038](https://doi.org/10.1145/2517038)).
- **Delta testing against a human signer.** Kipp, Heloir & Nguyen (2011), IVA ([10.1007/978-3-642-23974-8_13](https://doi.org/10.1007/978-3-642-23974-8_13)).
  The Deaf user perspective: Kipp et al. (2011), ASSETS ([10.1145/2049536.2049557](https://doi.org/10.1145/2049536.2049557)).
- **Pose-metric meta-evaluation.** Jiang et al. (2025), WMT ([arXiv:2510.07453](https://arxiv.org/abs/2510.07453)).
  - 13 deaf raters and 11,471 ratings, with κ = 0.36.
  - Segment Spearman correlation: DTWpp 0.76, back-translation likelihood 0.42, BLEU-4 0.21.
- **Community guidance.**
  - Bragg et al. (2019), [arXiv:1908.08597](https://arxiv.org/abs/1908.08597): Deaf involvement throughout.
  - WFD & WASLI (2018) [statement on signing avatars](https://wfdeaf.org/wp-content/uploads/WFD-and-WASLI-Statement-on-Avatar-FINAL-14032018-Updated-14042018.pdf).
- **No verified ASL paired English-order vs ASL-order comprehension study was found.** Section 5 is built from the
  within-subject, baseline-and-comprehension designs above.

### 1.5 Which datasets give ASL-order glosses, and their licences

| Dataset | Gloss | ASL order, human-annotated | NMM spans | Size | Licence |
|---|---|---|---|---|---|
| **ASLLRP SignStream 3 / DAI 2** (ours: `english-gloss-v1/pairs.json`) | yes | **yes** | **yes**, time-aligned: topic/focus, wh, y/n, rhq, negation, cond/when, rel-cl | 2,048 utterances, 16,659 tokens, 4 signers in 2022 ([arXiv:2201.07899](https://arxiv.org/abs/2201.07899)); we hold 2,403 pairs (train 1,652 / val 412 / test 339) | Research and education only; no redistribution; no commercial use without permission ([DAI terms](http://www.bu.edu/asllrp/dai-terms.html)) |
| NCSLGR | yes | yes | yes | 1,887 utterances, 11,854 tokens | None stated; ask BU ([download info](https://www.bu.edu/asllrp/ncslgr-for-download/download-info.html)). The HF mirror's "mit" tag conflicts with BU's terms |
| How2Sign | linguists glossed it, **not released** | would be | no | 80 h, 35k sentences | CC BY-NC 4.0. Gloss release promised for 2022; still not out ([issue #5](https://github.com/how2sign/how2sign.github.io/issues/5)) |
| **2M-Flores-ASL** (Costa-jussà et al. 2025, [2025.findings-acl.569](https://aclanthology.org/2025.findings-acl.569); [arXiv:2412.08274](https://arxiv.org/abs/2412.08274)) | **yes** (`gloss` field) | interpreter-written during translation, then harmonised: ASL-order intent, not annotation of natural signing | not stated | 2,000 FLORES sentences, 2 interpreters | CC BY-SA 4.0 (HF card) |
| FLEURS-ASL ([arXiv:2408.13585](https://arxiv.org/abs/2408.13585)) | not stated | — | — | 5 CDIs | dataset licence UNVERIFIED |
| OpenASL ([arXiv:2205.12870](https://arxiv.org/abs/2205.12870)) | no | — | — | 288 h | CC BY-NC-ND 4.0 |
| YouTube-ASL ([arXiv:2306.15162](https://arxiv.org/abs/2306.15162)) | no (captions) | — | — | ~1,000 h | ID list licence UNVERIFIED |
| ASL STEM Wiki ([arXiv:2411.05783](https://arxiv.org/abs/2411.05783)) | ~500 videos glossed later (Lea et al. 2026) | partial | — | 300 h | Microsoft Research licence, research use |
| ASLG-PC12 | yes | **no**: rules from English | no | 87,710 | CC BY-NC 4.0 |
| CUNY/RIT LATLab mocap | yes, plus referent lists | yes | — | 98 passages | No licence stated; email request ([LATLab](https://latlab.ist.rit.edu/corpus/)) |

**What this means for us.**
- Only ASLLRP (which we hold) and NCSLGR give human-annotated ASL-order glosses with NMM spans.
- 2M-Flores-ASL is the one permissively licensed gloss source (CC BY-SA). Its glosses are interpreter-authored for
  translated FLORES text, so they would be a second, independent check of order rules. That check is not run here:
  the download is in progress (memory: data sources 2026-10-30).
- Rules fitted from ASLLRP aggregate statistics are an internal research use. A shipped planner whose thresholds came
  from ASLLRP falls under the same open question as ASLLRP-trained weights: whether BU's "no patents and copyrights
  based on this material" clause applies. That belongs in the owner's licensing review (memory: release licensing
  review), and nothing here pre-empts it.

---

## 2. Measurements on our data (`reports/asl_order_stats.json`)

**Data.** `english-gloss-v1/pairs.json` and `signbank-v1/utterances.json` (DAI 2), read locally.
- Train: 1,652 utterances (Cory, Rachel, RIT). Val: 412 (Jonathan).
- **Test (Ben, 339) was counted and never read.**
- Rules are fitted on train, and val is reported beside it.

**Alignment.** Round 15's alignment (`asllrp_gloss_corpus.align`) matches 63% (train) and 59% (val) of signs to an
English token. The rest are signs with no English word (indices, classifiers, gestures, fingerspelling) or words
signed another way.

**Limits.**
- (a) The English is a translation of the signing (bias toward ASL-like English; point 1 of section 0).
- (b) Many utterances are elicited sentences, and the RIT sentences read more English-like (τ 0.86 against 0.74).
- (c) "Seconds" of an NMM span here means the first covered sign's start to the last covered sign's end. The DAI
  export gives the rough-gloss underline, not the NMM's own frames.

### 2.1 Global order

| | train | val |
|---|---|---|
| Utterances with ≥ 2 aligned signs | 1,574 | 383 |
| Exact English order (aligned signs) | **64.8%** | **67.1%** |
| Mean Kendall τ [95% CI] | 0.758 [0.734, 0.781] | 0.746 [0.697, 0.793] |
| Discordant aligned pairs | 7.8% | 6.8% |

### 2.2 Where sign classes sit

The table is train, aligned signs only. A *shift* is the ASL rank minus the English rank; later means the sign comes
later in ASL.

| Class | Signs | Later in ASL | Earlier | Same rank | Mean rank shift | ASL-first | ASL-last |
|---|---|---|---|---|---|---|---|
| wh (WHO, WHERE, WHY, "WHAT" ...) | 329 | **46%** | 3% | 51% | **+0.82** | 17% | 27% |
| negation (NOT, NONE/NOTHING, #NO, NEVER ...) | 618 | 20% | 9% | 71% | +0.21 | 11% | 11% |
| time anchor (TOMORROW, PAST+NIGHT, NOW ...) | 288 | 4% | 22% | 74% | −0.40 | 20% | 18% |
| aspect (FUTURE, FINISH, NOT-YET) | 231 | 22% | 8% | 70% | +0.20 | 6% | 5% |
| conditional (#IF, IF, #WHEN, SUPPOSE) | 208 | 9% | 3% | 89% | +0.08 | 70% | 2% |
| index (IX, POSS, SELF) | 2,296 | 13% | 18% | 70% | −0.16 | 20% | 19% |

Val shows the same pattern: wh +0.65, negation +0.47 (38 signs), time −0.27, and conditional 79% first.

### 2.3 Wh-questions

There are 203 English wh-questions in train and 79 in val, found by `nmm_layer.english_scopes`.

| Wh-sign pattern | train | val |
|---|---|---|
| Final only | **40%** | 23% |
| Initial only | 13% | 13% |
| Medial | 25% | 23% |
| Doubled (initial and final) | 1% | 5% |
| No manual wh-sign | 21% | 37% |

- **By wh-word (train):**
  - *where* is final in 23 of 30 cases;
  - *who* is final in 32 of 69 and initial in 18;
  - *why* and *how* are mostly medial;
  - *what* often has no wh-sign (24 of 40), so the question is carried by the face or by a "WHAT" gesture.
- **Wh NMM span** (wh-question tier):
  - it ends at the utterance's end in **93% (train) and 96% (val)**;
  - it starts at the first sign only 48% and 32%;
  - it covers a median 75% and 60% of the utterance;
  - median 1.47 s (train) and 0.98 s (val).

### 2.4 Because, rhetorical questions and sentence-final pronouns

| | train | val |
|---|---|---|
| "because" sentences | 82 | 75 |
| ... signed with WHY | **77%** | **100%** |
| ... with an rhq marker | 79% | 96% |
| rhq span, median length | 1 token, 0.40 s | 1 token, 0.23 s |
| Utterances ending in an index sign | 26% | 23% |
| ... that copy an earlier index of the same person | **85%** | **88%** |

### 2.5 Topics, conditionals, negation: NMM spans

| Marker (tier, label) | Utterances with it (train / val) | Median length, tokens | Median s | Starts at first sign | Ends at last sign | Other |
|---|---|---|---|---|---|---|
| topic | 34% / 43% (topic/focus tier) | 2 | 0.43 | **76% / 87%** | 1% / 0% | Holds an index 40%; fronted against English only 27% / 25% |
| cond (cond/when) | 17% / 20% (tier) | 4 / 6 | 1.50 / 1.90 | **85% / 93%** | 1% / 2% | Holds #IF/IF 73% / 100% |
| when (cond/when) | | 3.5 / 5 | 1.35 / 1.55 | 83% / 86% | 1% / 0% | |
| negative | 26% / 12% | 3 | 1.03 / 0.80 | 19% / 0% | 50% / 64% | Holds a manual negation 80% / 84%; NMM-only negation 13%; starts a median 0 signs before the manual sign and continues 1 sign after |
| wh question | 11% / 20% | 4 / 3 | 1.47 / 0.98 | 48% / 32% | **93% / 96%** | Holds the wh-sign 81% / 64% |
| y/n question | 10% / 17% | 4 / 5 | 1.47 / 1.67 | 48% / 59% | 83% / 93% | Covers a median 76% / 100% |

**Conditionals against English position** (train; English statements holding *if / when / whenever*):

| English puts the condition | ASL cond span initial | ASL cond span non-initial | No cond marker |
|---|---|---|---|
| First | 208 | 15 | 5 |
| Second | **12** | 19 | 24 |

### 2.6 The planner's corpus check (oracle-lexical order test)

**Method.**
1. Take each utterance's aligned *real* ASLLRP signs.
2. Put them in English order.
3. Run the planner on the English with those signs as its units.
4. Compute Kendall τ against the signed order.

This isolates order from word choice. Each rule is tested alone, and the defaults together.

| Rule | train Δτ (mean over all utterances) [95% CI] | val Δτ [95% CI] | train when it moved: up / down | Default |
|---|---|---|---|---|
| **wh_final** | **+0.059 [0.040, 0.078]** | **+0.052 [0.001, 0.100]** | 98 / 32 | **on** |
| time_first | −0.021 [−0.029, −0.013] | −0.019 [−0.038, −0.000] | 13 / 66 | off |
| conditional_first | −0.008 [−0.014, −0.002] | −0.014 [−0.027, −0.004] | 10 / 39 | off |
| negation_final | −0.044 [−0.056, −0.032] | −0.006 [−0.016, 0.002] | 22 / 207 | off |
| because_rhq, topic_cues | 0 (no reorder; lexical / NMM only) | 0 | — | on |
| **defaults together** | +0.059; exact order 64.8% → 68.2% | +0.052; 67.1% → 71.3% | changes 8.3% / 13.1% of utterances | |

**Wh_final per word.**

| Word | train: moved, up, down | val: moved, up, down |
|---|---|---|
| where | 29 moved, 26 up, 3 down | 11 moved, 10 up, 0 down |
| when | 18, 18, 0 | 9, 9, 0 |
| why | 16, 11, 4 | 8, 6, 2 |
| who | 56, 36, 20 | 23, 10, **13** |

*Who* is the contested word: the val signer uses initial and doubled *who*.

**Why the "off" rules stay in the code.**
- The test is confounded by translation direction. Where a signer fronted the condition, the translator usually
  wrote it first too. Where the English has it second, the signer usually had it second. So the corpus cannot tell us
  what signers would do with *native* English that puts the condition second.
- The same holds for time adverbials, which translators readily move to the end.
- The rules are textbook ASL (section 1.2). The corpus does not support them as defaults, and they are exactly what
  Deaf raters can settle (section 5, exploratory block).

---

## 3. Candidate designs, ranked

All three keep the current word selection (the vocabulary match plus lexicon). They change order and the face, not
which words are signed, with because → WHY as the only lexical step. That respects "fix within current architecture"
and keeps the comparison with today's English-order output clean.

### A. Corpus-gated reordering plus an NMM span planner (recommended; prototyped)

**What it is.** Deterministic rules over the existing word plan. The defaults are the rules the ASLLRP check
supports: wh-final, because → WHY under rhq, and topic cues. A span plan follows, for wh, yes/no, negation,
conditional, topic and rhq. It runs after selection and before composition.

**How it fits the pipeline.** `AslPlan.order` uses `nmm_layer.frame_markers(order=...)`'s own convention. The
composer already composes a reordered word list (the `/shuffled` export path). So integration is:
- `--asl-order` in `rc_translate.py` and `round15_compose_eval.py` (the latter is pinned: a new copy or a new script,
  never an edit);
- drawing for topic, conditional and rhq in a *new* layer module beside `nmm_layer` (also pinned).

**Expected effect.**
- Changes 8–13% of sentences' order (all wh-questions, because-clauses) and adds face marking to about 45% of
  sentences. Counting ASLLRP utterances with any marker tier: topic 34%, negation 26%, cond 17%, wh 11%, y/n 10%,
  overlapping.
- On the oracle test, order agreement with signers rises by Δτ ≈ +0.05 overall and about +0.4 to +0.7 on the
  sentences it touches.
- **Effect on comprehension: unknown.** In Zhang et al. (2025), eyebrow NMMs alone did not raise rated quality. That
  is a reason to test order and NMM as separate factors.

**Risks.**
- **Wrong reordering harms comprehension.**
  - *Who*-questions moved when the signer would front them (val: 13 down of 23).
  - Moving a wh-word past a long clause.
  - Mitigation: wh-final can be limited to where, when and why, a per-word switch (one line) for raters to compare.
- **Lexical WHY for because** relies on WHY being read as rhetorical. Without the rhq brows drawn, it may read as a
  real question. **It ships only together with rhq drawing.**
- **NMM triggers are English-surface rules.** Negation precision is 0.77–0.82 against ASLLRP. A wrong headshake
  reverses meaning, so the meaning guard (`meaning_trace`) must see the span plan. The current layer already routes
  negation scopes to it.
- **Instruments will read lower.** Reordering cost about 0.9 BLEU before. That is not a criterion (section 0) and
  must not be reported as one.

**Effort.**
- The prototype exists: about 500 lines plus tests.
- Integration flag, records and settings hash: about 1 day.
- Topic, conditional and rhq drawing: about 2 days. Brow raise plus head tilt, with parameters measured the way
  `measure_nmm_kinematics.py` measures them on How2Sign c02/c04 train only. The conditional marker needs an English
  trigger on How2Sign, which this planner's `conditional_clauses` supplies.
- Rater clips: render time only.

### B. A small gloss-order model trained on ASLLRP

**What it is.** A pairwise or pointer reordering model over the planned units:
- features: English-token class, position, clause and sentence type, wh-word identity, unit category;
- trained on ASLLRP train alignments (1,652 utterances, about 7,900 aligned signs; τ target).

This is Walsh et al.'s "select and reorder" without the selection step.

**Expected effect.**
- It could learn the context-dependent parts that rules miss: *who* initial against final, medial *why*, topic
  fronting of objects.
- The ceiling is low. 65% of utterances are already in English order, and NCSLGR text-to-gloss stayed near 10–12
  BLEU with 1,500 sentences (Zhu et al. 2023).
- It inherits the translation-direction bias wholesale: it would learn to keep English order wherever the
  translator did.

**Risks.**
- Opaque errors.
- Overfitting to 3 training signers. Val is one signer; Neidle's caution about signer variation applies directly.
- A trained artefact from ASLLRP has the licensing question of weights.

**Effort.** About 3–4 days, Mac CPU: a small gradient-boosted pairwise model is enough. Only worth it if raters
endorse A's direction and ask for more reordering than A does.

### C. A constrained LLM planner

**What it is.** A few-shot LLM writes ASLLRP-style glosses, restricted to our vocabulary, plus sentence-type labels,
validated by A's rules.

**Expected effect.**
- Broad coverage of topics, classifier hints and role shift cues that rules cannot express.
- Zhang et al. got gloss BLEU-4 of 0.28, with strong question and negation labels.

**Risks.**
- Conditional recall 0.05.
- Non-determinism and version drift, which breaks the project's reproducibility records.
- An external service in the translation path.
- Prompts built from ASLLRP examples raise the same licensing question.
- Hallucinated signs: dictionary restriction helps but does not remove them.

**Effort.** About 2 days for a prototype. Ranked last for reproducibility, not quality.

**Not proposed now:** classifiers and role shift. The research notes treat them as discourse state, and no
production system has them. Zhang et al. also excluded them. They are a later, separate design.

---

## 4. What the prototype does (`signtranslator/planning/asl_order.py`, `asl-order-v0`)

**Input.** The English plus the plan units (entry and English token span): from a selection
(`units_from_rows(rows, words)`, the same matching as `nmm_layer.plan_scopes`) or a demo pseudo-gloss
(`demo_units`).

**Output.** `AslPlan`:
- `order`: the unit at each new position, `nmm_layer.frame_markers`' convention; units never cross sentences;
- `spans`: NMM spans over new positions;
- `fired` and `skipped`: every rule decision, with the reason;
- `substitutions`: because → why;
- `dropped`: topic-cue words.

`gloss_line` prints a gloss with bracketed NMM tiers.

**Rules** (`Rules`; defaults from section 2.6):

| Rule | Default |
|---|---|
| `wh_final` (`wh_mode` final or double) | on |
| `because_rhq` | on |
| `topic_cues` | on |
| `conditional_first` | off |
| `time_first` | off |
| `negation_final` | off |

`Rules.all_on()`, `Rules.only(name)` and `Rules.none()` (identity) exist for the rater arms and the check.

**Examples.** `reports/asl_order_demo.md` covers 12 sentences written for the demo, not drawn from any corpus,
rater-draw or demo set. A test checks that no committed file holds them. Each sentence is shown in English order,
the default plan, and all rules. Excerpt:

| English | Default (v0) | All rules (incl. unsupported) |
|---|---|---|
| Where do you live? | [wh: IX-2 LIVE WHERE] | same |
| How many brothers do you have? | [wh: BROTHERS IX-2 HOW MANY] | same |
| Do you know where the library is? | [yes_no: IX-2 KNOW WHERE LIBRARY] (embedded wh: no move) | same |
| We stayed inside because it was raining. | IX-1PL STAYED INSIDE [rhq: WHY] IX-3 RAINING | same |
| I will call you if the bus is late. | IX-1 CALL IX-2 [conditional: IF BUS LATE] | [conditional: IF BUS LATE] IX-1 CALL IX-2 |
| My friend moved to Chicago last year. | (unchanged) | LAST YEAR POSS-1 FRIEND MOVED CHICAGO |
| As for my sister, she works at a hospital. | [topic: POSS-1 SISTER] IX-3 WORKS AT HOSPITAL | same |

**Known gaps in v0.**
- No sentence-final pronoun copy. It is frequent in ASLLRP (26% of utterances), but it inserts signs: candidate rule
  `pronoun_copy`, rater arm only.
- No object topicalisation.
- The wh span covers the whole question, while ASLLRP's often starts later.
- Topic, conditional and rhq spans are planned but not drawn.
- `demo_units` is a pseudo-gloss. Real runs must use `units_from_rows` on the composer's selection.

---

## 5. Deaf-rater test design (pre-registered before any clip is rendered)

Automatic readers are biased toward English order, so this test is the decision. It follows
docs/HUMAN_EVALUATION_PROTOCOL.md (forced choice, free translation, grammar items, naturalness; `human_study`'s
declared reading) and Huenerfauth & Kacorri's best practices.

**Question.** Does ASL-order v0, with its NMM spans, change how well fluent Deaf signers understand the composed
signing, compared with the same words in English order?

**Arms.** A 2 × 2 factorial, order × NMM, same words, same word clips, same avatar and renderer, same predicted
length:
- E0: English order, no grammar face. This is today's output, and the lower baseline.
- E1: English order plus the NMM spans that exist in English order.
- A0: ASL order v0, no face.
- A1: ASL order v0 plus NMM spans. This is design A.
- An upper reference of real signing is shown where the protocol already has one. It is reported, not compared.

This separates the two levers, as the literature advises: Zhang et al. found NMMs alone had no rated effect.

**Sentences.**
- **Only sentences where v0 changes something.** Stratified:
  - wh-questions (with *who* a fixed share, since it is contested);
  - because-clauses;
  - negation;
  - conditionals;
  - yes/no questions;
  - explicit topics.
- A sentence v0 leaves unchanged contributes no contrast.
- Drawn from How2Sign train-side text, never from D20, C20, the reserve or the rater draw, with a fixed seed. The
  list is hashed and committed before rendering.
- **Exploratory block, report only:** 20 sentences where condition-first or time-first would apply, arms E0 against
  "all rules". The corpus could not judge these rules (section 2.6).

**Measures.**
- **Primary: comprehension.**
  - Four-way forced choice, plus one **feature-dependent comprehension question** per sentence:
    - Was it a question? Who did what to whom?
    - What happens if...? Was it negated?
  - The question is written so that the answer depends on the grammar under test, not on the content words alone.
    The protocol notes forced choice alone cannot settle word order.
- **Secondary:**
  - grammaticality and naturalness, 1–10 (Huenerfauth scales);
  - "did you notice a question face / headshake";
  - the free translation's content-word share.
- **Not used:** preference alone.

**Assignment.** A Latin square: each rater sees each sentence once, in one arm, balanced over arms. Clip and
question order are randomised per rater. Raters are told the study compares versions of a signing avatar. The
debrief explains word order, as in the pilot's DEBRIEF.

**Power** (`reports/asl_order_rater_power.json`; `scripts/rater_pilot_power.py`'s model unchanged: logit, sentence
SD 1, rater SD 0.5, base 60%; declared rule = method D t(R−1) interval plus sign-flip p < .05 in the same direction;
2,000 simulated studies per row). The table gives the probability the declared rule resolves a true difference:

| Sentences × raters | 15 pts (2-arm / main effect) | 10 pts (2-arm) | 5 pts (2-arm) | 10 pts (one cell vs one cell, 4-arm) | False positive at 0 (2-arm) |
|---|---|---|---|---|---|
| 40 × 8 | 0.63 | 0.29 | 0.06 | 0.12 | 0.009 |
| 60 × 8 | 0.82 | 0.43 | 0.08 | 0.21 | 0.009 |
| 60 × 12 | 0.97 | 0.71 | 0.19 | 0.40 | 0.010 |
| **80 × 12** | **0.99** | **0.85** | 0.27 | 0.52 | 0.013 |
| 120 × 12 | 1.00 | 0.95 | 0.40 | 0.70 | 0.011 |
| 120 × 16 | 1.00 | 0.99 | 0.55 | 0.86 | 0.013 |

The 2-arm column is also the factorial's *main effect* of order, pooled over the NMM levels.

**Recommendation.**
- **80 sentences × 12 raters** gives 85% power for a 10-point main effect of order (or of NMM).
- Single-cell comparisons (A1 against E0) at 10 points need 120 × 16.
- The planned 60 × 8 pilot (memory: signer pilot size) resolves only about 15-point effects (0.82). It is a
  feasibility and direction check, not the decision.
- A 5-point effect is out of reach at any affordable size. **"Unresolved" is never read as "no effect".**

**Pre-registered reading.**
- Order main effect resolved upward, and A1 not below E1 on negation items: v0 becomes the default candidate, then
  goes to integration review and the owner.
- Resolved downward: v0 is shelved, and the per-word wh results are read as exploratory.
- Unresolved: no change. Larger study only with the owner's go.

**Guards, read regardless.**
- Negation items' comprehension in A1 against E0: a fall is a stop, whatever the main effect.
- *Who*-questions read separately, report only.

---

## 6. What is needed before building (when reviewer feedback arrives)

1. **Reviewers' first-pass comments on the demo glosses** (`reports/asl_order_demo.md`), and on the "all rules"
   column. This is cheap and can redirect the rules before any rendering.
2. If they endorse the direction:
   - topic, conditional and rhq drawing (a new module; measured on How2Sign c02/c04 train only);
   - `--asl-order` in `rc_translate.py`;
   - meaning-guard coverage of the span plan;
   - the hashed sentence list;
   - the renders;
   - then the study of section 5.
3. **Licensing:** before anything fitted from ASLLRP ships, include the planner's ASLLRP-derived defaults in the
   owner's licensing review. They are aggregate thresholds, not data, but BU's terms are broad.

**Reproduce the numbers** (local ASLLRP files; never committed or uploaded):

```
python scripts/asl_order_stats.py --pairs-file PAIRS.json --utterances-file UTTERANCES.json --output-file OUT.json
python scripts/asl_order_rater_power.py --sims 2000 --output OUT_POWER.json
python scripts/asl_order_demo.py --output reports/asl_order_demo.md
```
