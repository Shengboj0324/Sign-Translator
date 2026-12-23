# Draft README section: release candidate 0

*This is a draft of a section for the README. It is not yet part of the README.*

> **RC0 (2026-12-23) is the official configuration with the meaning guard.** A stacked candidate (official + finger
> filter + vocabulary fixes) improved the likelihood, sentence-specific and BLEU readings (word spotting unchanged) but
> failed the declared wrist-speed guard, so it is not shipped. The meaning guard flags dropped negations, modals and numbers instead of hiding them.

## Try it: English to an avatar video

> **This is research, not a translator.** No Deaf reader has evaluated the output. Signs follow English word order,
> words outside a 2,378-sign vocabulary are dropped, and the training data are research-only. Don't use it to
> communicate with anyone.

### Run

```bash
# once: the project environment, Blender 5.3.0 at /Applications/Blender.app (the configuration pins the version), and read access to the project's store
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice python scripts/rc_translate.py "Where can I buy a train ticket?" --meaning-guard --out ticket.mp4   # RC0
```

`--config rc0-candidate` names the stacked candidate. Its stored verdict did not adopt it, so the command prints why and
falls back to the official form, with the meaning guard on: the same output as the command above.

After the record's path, each run prints the output and its meaning summary on one line:

```
ticket.json
ticket.mp4	meaning: COMPLETE
```

A translation that loses a negation, a modal or a number, or adds a negation, prints `INCOMPLETE` and the items
(for example `INCOMPLETE: negation 'don't' missing`), and its record says `"incomplete": true`. The video itself carries
no label: the avatar renderer has no caption card.

The command writes:
- `ticket.mp4`: the avatar video, 768 × 768, 24 fps;
- `ticket.json`: the record, with:
  - the sentence and which words were signed or dropped;
  - with the meaning guard (`--meaning-guard`): the meaning trace's verdict and the missing items, with the full trace in `ticket.meaning_trace.json`;
  - each word's source;
  - the frame plan and the predicted length;
  - the configuration and its SHA-256;
  - the model ids and hashes;
  - the code digest and commit;
  - the render's settings hash and checks;
  - the time each step took;
- `ticket.state.npz`: the composed motion, and `ticket.render/`, the render's verification and logs.

Other forms:

```bash
python scripts/rc_translate.py "..." --no-render --state-out s.npz       # motion only
python scripts/rc_translate.py --from-state s.npz --out v.mp4            # render a stored state
python scripts/rc_translate.py verify --count 260                        # rebuild the stored official states
```

### What to expect

- **Speed on an Apple-silicon Mac, no GPU:**
  - the first run builds a small bundle from the store, which takes about 12 s;
  - a 2–3 s sentence whose words are all stored takes 20–28 s, almost all of it the Blender render;
  - each word that isn't stored is generated on the CPU, which takes about 30–40 s and is kept for next time.
- **The realistic score.** At predicted timing, which is how it ships, the official form reads **2.03 BLEU** on the
  back-translator v1, averaged over 24 fresh word draws of the development set. Real one-camera signing reads **2.85** on
  the same sentences. (The often-quoted 2.400 was read at the real recording's length, on one draw.)
- **Why the stacked candidate is not shipped.** On 359 fresh FLORES-200 dev sentences × 32 word draws, the stacked
  form (official + finger filter + vocabulary fixes) raised the likelihood margin over blank by **+0.0068** (95% lower
  bound +0.0024, above 0; official +0.047 [0.022, 0.072], stacked +0.054 [0.029, 0.079]) and BLEU by +0.063 (lower
  bound −0.013); word spotting was unchanged. No superiority is claimed, because the form failed the wrist guard and was
  not adopted. But it **failed the declared wrist-speed guard**: pooled wrist speed rose from 1.533 to 1.548, past the real
  signers' upper bound of 1.546, and the left wrist from 1.621 to 1.637. The ablation points to the vocabulary fixes
  (alone, they fail only the wrist guard); the likely mechanism, added signs within the same predicted length, is not
  yet measured directly. The finger filter alone passed every check; it is not shipped
  on its own because the rule judged the stacked form. These are automatic reader scores, not comprehension.
- **The automatic readers disagree.** On the same generated output (the official form, 8 word draws), v1 reads 2.10
  against its own 2.85 for real one-camera signing. v1's parent reads 3.07 against its own 2.03 for real signing; that
  2.03 is the parent's reading of real signing, not the realistic score above. A jointly trained reader gives 3.77 against
  3.81. That last reader failed its own competence check, so these figures are interpretation only. None of them measures whether people understand the
  signing. See [`docs/MODEL_CARD.md`](MODEL_CARD.md), section 5.
- **Demos.** Eight official-form demo sentences with their contact sheets, and ten RC0 sentences with their meaning
  guard verdicts (negation, questions, numbers and failure cases, with a labelled, unevaluated face-and-head
  illustration), are in [`docs/RC0_DEMO.md`](RC0_DEMO.md).

### Limits

- **English word order, not ASL grammar.** About half of the score's margin over blank comes from English order alone.
- **Lost words.** The vocabulary covers 57.7% of content words on the development set. Pronouns and names are usually
  dropped, and there is no fingerspelling. RC0 also drops digits and the negation of *don't*, *can't* and *won't*; the
  meaning guard reports each of these as lost.
- **Negation and modality.** RC0's word plan loses the negation of every *n't* contraction, and modality (*have to*,
  *will*, *could*, *may*, *might*) is missing in about 60% of modal uses on training text. The meaning guard labels such
  outputs incomplete; it does not repair them. The unshipped contractions fix restores negation, but it has no scope:
  suggestions such as "Why don't you sit down?" would be signed with NOT.
- **What the meaning guard does not yet check:** question marking, suggestions ("Why don't you …?") and names. On the
  demos it marked three such sentences COMPLETE: a yes/no question left unmarked, a suggestion signed as WHY SIT DOWN,
  and a dropped city name.
- **Speed and joins.** Wrists move about 2× real signers' speed, and joins between words are short crossfades.
- **The avatar.** It is a preview rig: contacts aren't preserved, there are no lips, and hair doesn't move.
- **No Deaf evaluation result exists yet.** The release bar, read only by Deaf raters, hasn't been measured. Nothing
  here shows that a person understands the output.

### Configuration

The default is `configs/rc0/official.json` (also `--config rc0-official`), and RC0 runs it with `--meaning-guard`. The
stacked candidate is `configs/rc0/candidate_v1.json` (`--config rc0-candidate`): the official form, every pin unchanged,
plus the finger filter, the vocabulary fixes, the meaning guard and the NMM layer. It switches on only with the stacked
verdict pinned in the code, and that verdict did not adopt it, so it falls back to the official form. W5's slower-wrist forms, which
their declared read did not adopt, are in `configs/rc0/candidates/`. They run only with `--allow-candidate`, and the
record marks them as candidates.

### Licence status

- **Code:** Apache-2.0.
- **Model weights:** not released, and not publicly releasable as trained. The tokenizer, the generator and the
  recogniser that picks each word were trained in large part on data outside a How2Sign + ASLLRP build (YouTube-ASL,
  Sem-Lex, WLASL, ASL Citizen; `reports/release_licence_audit.md`). A clean retrain is possible but untested.
- **Training data:** How2Sign (CC BY-NC 4.0), YouTube-ASL, ASLLRP (DAI 2), WLASL and one further lexical corpus. Several
  of these are research-only or non-commercial, and the recogniser that picks each word was trained in part on ASL
  Citizen, whose consent covers recognition. The data stay in private storage and aren't redistributed.
- **Demo images:** rendered avatar motion only, with no video of a real person. Sentences from How2Sign are CC BY-NC
  4.0.

The full terms are in the model card and in section 13 of the README.
