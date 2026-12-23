# Draft README section: release candidate 0

*This is a draft of a section for the README. It is not yet part of the README.*

> **Draft for RC0 v1 (2026-12-23).** Numbers marked **TBD** come from the stacked read's stored verdict, which has not
> been read for this draft. The candidate configuration is described as RC0's form only if that verdict adopts it.

## Try it: English to an avatar video

> **This is research, not a translator.** No Deaf reader has evaluated the output. Signs follow English word order,
> words outside a 2,378-sign vocabulary are dropped, and the training data are research-only. Don't use it to
> communicate with anyone.

### Run

```bash
# once: the project environment, Blender 5.3.0 at /Applications/Blender.app (the configuration pins the version), and read access to the project's store
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice python scripts/rc_translate.py "Where can I buy a train ticket?" --out ticket.mp4                          # official
nice python scripts/rc_translate.py "Where can I buy a train ticket?" --config rc0-candidate --out ticket-c.mp4  # RC0 v1 candidate
```

`--config rc0-candidate` runs the candidate only when the stacked read's stored verdict adopts it. Otherwise it prints
why and falls back to the official form, with the meaning guard on.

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
  - with the meaning guard (always on in the candidate, `--meaning-guard` for the official form): the meaning trace's
    verdict and the missing items, with the full trace in `ticket.meaning_trace.json`;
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
- **The candidate's headline: TBD.** The stacked read (official + finger filter + vocabulary fixes) reports its
  likelihood margin over blank against the official form: **TBD** [TBD, TBD], verdict **TBD**.
- **The automatic readers disagree.** On the same generated output (the official form, 8 word draws), v1 reads 2.10
  against its own 2.85 for real one-camera signing. v1's parent reads 3.07 against its own 2.03 for real signing; that
  2.03 is the parent's reading of real signing, not the realistic score above. A jointly trained reader gives 3.77 against
  3.81. That last reader failed its own competence check, so these figures are interpretation only. None of them measures whether people understand the
  signing. See [`docs/MODEL_CARD.md`](MODEL_CARD.md), section 5.
- **Demos.** Eight official-form demo sentences with their contact sheets, and the RC0 v1 plan of ten before/after
  pairs (official against candidate, including failure cases), are in [`docs/RC0_DEMO.md`](RC0_DEMO.md).

### Limits

- **English word order, not ASL grammar.** About half of the score's margin over blank comes from English order alone.
- **Lost words.** The vocabulary covers 57.7% of content words on the development set. Pronouns and names are usually
  dropped, and there is no fingerspelling. The official form also drops digits and the negation of *don't*, *can't* and
  *won't*. The candidate signs digits and NOT, and the meaning guard reports what is still lost.
- **Negation and modality.** Measured with the full contractions fix on training text, it restores negation in every
  sentence with *n't*. But it has no scope: suggestions such as "Why don't you sit down?" and "Why not …?" are signed
  with NOT and may get a negation headshake. The guard flags the *n't* case; a fix is planned for the next candidate. Modality (*have to*, *will*, *could*,
  *may*, *might*) is still missing in about 60% of modal uses on training text.
- **Speed and joins.** Wrists move about 2× real signers' speed, and joins between words are short crossfades.
- **The avatar.** It is a preview rig: contacts aren't preserved, there are no lips, and hair doesn't move.
- **No Deaf evaluation result exists yet.** The release bar, read only by Deaf raters, hasn't been measured. The
  negation headshake and question brows of the candidate's NMM layer are judged by no automatic reader at all.

### Configuration

The default is `configs/rc0/official.json` (also `--config rc0-official`). The RC0 v1 candidate is
`configs/rc0/candidate_v1.json` (`--config rc0-candidate`): the official form, every pin unchanged, plus the finger
filter, the vocabulary fixes, the meaning guard and the NMM layer, each pinned to the stored verdict or module version it
comes from. It switches on only with a stored, non-void stacked verdict that adopts it. W5's slower-wrist forms, which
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
