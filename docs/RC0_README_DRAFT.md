# Draft README section: release candidate 0

*This is a draft of a section for the README. It is not yet part of the README.*

## Try it: English to an avatar video

> **This is research, not a translator.** No Deaf reader has evaluated the output. Signs follow English word order,
> words outside a 2,378-sign vocabulary are dropped, and the training data are research-only. Don't use it to
> communicate with anyone.

### Run

```bash
# once: the project environment, Blender 5.3.0 at /Applications/Blender.app (the configuration pins the version), and read access to the project's store
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice python scripts/rc_translate.py "Where can I buy a train ticket?" --out ticket.mp4
```

The command writes:
- `ticket.mp4`: the avatar video, 768 × 768, 24 fps;
- `ticket.json`: the record, with:
  - the sentence and which words were signed or dropped;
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
- **The output is the official composition form.** This is the form that read 2.400 BLEU on fresh sentences at true
  length, against 4.033 for real signing and 2.053 for blank motion. At the deployable predicted timing it reads lower:
  about 0.3–0.4 on the development set. See [`docs/MODEL_CARD.md`](MODEL_CARD.md).
- **Eight demo sentences** with their contact sheets are in [`docs/RC0_DEMO.md`](RC0_DEMO.md).

### Limits

- **English word order, not ASL grammar.** About half of the score's margin over blank comes from English order alone.
- **Lost words.** The vocabulary covers 57.7% of content words on the development set. Pronouns, names and numbers are
  usually dropped, and there is no fingerspelling yet.
- **Speed and joins.** Wrists move about 2× real signers' speed, and joins between words are short crossfades.
- **The avatar.** It is a preview rig: contacts aren't preserved, there are no lips, and hair doesn't move.
- **No Deaf evaluation result exists yet.** The release bar, read only by Deaf raters, hasn't been measured.

### Configuration

The default is `configs/rc0/official.json`. Variants waiting on their declared reads, such as W5's slower-wrist forms,
are in `configs/rc0/candidates/`. They run only with `--allow-candidate`, and the record marks them as candidates.

### Licence status

- **Code:** Apache-2.0.
- **Model weights:** not released.
- **Training data:** How2Sign (CC BY-NC 4.0), YouTube-ASL, ASLLRP (DAI 2), WLASL and one further lexical corpus. Several
  of these are research-only or non-commercial, and the recogniser that picks each word was trained in part on ASL
  Citizen, whose consent covers recognition. The data stay in private storage and aren't redistributed.
- **Demo images:** rendered avatar motion only, with no video of a real person. Sentences from How2Sign are CC BY-NC
  4.0.

The full terms are in the model card and in section 13 of the README.
