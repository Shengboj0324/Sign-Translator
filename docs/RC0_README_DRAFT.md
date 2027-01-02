# Draft README section: release candidate 0

*This is a draft of a section for the README. It is not yet part of the README.*

> **RC0 (2026-12-30) is the official configuration + finger filter + timed vocabulary fixes + timing floor and cap +
> modality mapping + lever L for vocabulary misses + left-margin freeze (FL0.1) + meaning guard.** The vocabulary fixes sign *n't* as NOT, digits as number signs and 17 gate-admitted words, and each
> added sign gets its own time. On 800 fresh sentences an automatic reader found the timed fixes non-inferior to the
> official form, and better, with wrists no faster. The timing floor and cap then limits that added time to 1.75 times the
> official length and keeps each sign at least about a third of its own length; on 800 more fresh sentences the same
> reader found it non-inferior, not better (it scores the slower signs slightly lower). The modality mapping then signs
> modals the plan used to drop (FUTURE, MUST, MAYBE, SHOULD, and CANNOT for *can't* meaning inability); on 800 more fresh
> sentences the reader found it non-inferior (+0.0047, lower bound +0.0021; the lower bound is also above zero, but the
> rule counts superiority as report only), and most of that gain comes from the blank reference, not from the output.
> Lever L then signs some words the vocabulary lacks with a sign it has: an irregular form by its base word (*said* as
> SAY) and a curated concept map (*conference* as MEETING); on 2,216 more fresh sentences the reader found it non-inferior
> and better (+0.0478, lower bound +0.0411), most of it in the output itself, with BLEU slightly lower (−0.0225, within
> its guard). The left-margin freeze then holds the left arm and fingers still in the short margin around each word; on
> 2,000 fresh DailyMoth news sentences the reader found it non-inferior, not better (−0.0073, 95% interval −0.0103 to
> −0.0044), and raw wrist speed fell from 1.486 to 1.420 pooled and from 1.532 to 1.400 left (right unchanged at 1.440).
> On that set RC0 v5 was already inside the real-signer span, so the freeze lowers the wrists there but is not what puts
> them inside; on the OpenASL sentences where v5 read 1.623 pooled, the same change would leave about 1.557, still above
> the span's top (1.546). No Deaf reader has evaluated any of them. The meaning guard flags what is still lost instead of hiding it.

## Try it: English to an avatar video

> **This is research, not a translator.** No Deaf reader has evaluated the output. Signs follow English word order,
> words outside a 2,378-sign vocabulary are dropped, and the training data are research-only. Don't use it to
> communicate with anyone.

### Run

```bash
# once: the project environment, Blender 5.3.0 at /Applications/Blender.app (the configuration pins the version), and read access to the project's store
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice python scripts/rc_translate.py "I don't have any money." --out money.mp4      # RC0 (--config rc0, the default)
nice python scripts/rc_translate.py "I don't have any money." --config rc0-official --meaning-guard --out official.mp4
```

RC0 runs only because the four declared reads that adopted it left stored verdicts, which the code checks (by their
pinned SHA-256) on every run. If lever L's check failed, `--config rc0` would print why and fall back to RC0 without it
(`rc0-candidate-v4`); if the modality mapping's check failed too, to RC0 without that (`rc0-candidate-v3`); if the timing floor and cap's check failed too, to the timed fixes alone
(`rc0-candidate-v2`); if the timed fixes' check failed as well, to the official form with the meaning guard.
`--require-switch` makes it exit instead. `--config rc0-official` always runs the official form.

After the record's path, each run prints the output and its meaning summary on one line:

```
money.json
money.mp4	meaning: COMPLETE	form: rc0-candidate-v5
```

The last field names the form that ran: `rc0-candidate-v5` (RC0), `rc0-official`, `rc0-candidate-v4 (FALLBACK: <reason>)`
when lever L's check failed, `rc0-candidate-v3 (FALLBACK: <reason>)` when the modality mapping's check failed too, `rc0-candidate-v2 (FALLBACK: <reason>)` when the timing floor and cap's check
failed too, or `official (FALLBACK: <reason>)` when the timed fixes' check failed as well;
the record holds the same in `form`. `--from-state` re-renders a stored state without reading
the store or the check (`form: stored state re-rendered (official avatar settings)`).

RC0 signs NOT ANY MONEY here; the official form signs ANY MONEY and prints `INCOMPLETE: negation 'don't' missing`. A
translation that loses a negation, a modal or a number, or adds a negation, prints `INCOMPLETE` and the items, and its
record says `"incomplete": true`. `--meaning-guard v2` also checks questions, suggestions and names. The video itself
carries no label: the avatar renderer has no caption card.

The command writes:
- `money.mp4`: the avatar video, 768 × 768, 24 fps;
- `money.json`: the record, with:
  - the sentence and which words were signed or dropped;
  - the meaning guard's verdict and the missing items, with the full trace in `money.meaning_trace.json`;
  - the official and the floored-and-capped frame counts, each sign's core and its floor, the modals the mapping signed
    and the words lever L mapped, beside the words and frames RC0 would have without them;
  - each word's source;
  - the frame plan and the predicted length;
  - the configuration and its SHA-256;
  - the model ids and hashes;
  - the code digest and commit;
  - the render's settings hash and checks;
  - the time each step took;
- `money.state.npz`: the composed motion, and `money.render/`, the render's verification and logs.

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
- **The realistic score.** At predicted timing, the official form reads **2.03 BLEU** on the back-translator v1,
  averaged over 24 fresh word draws of the development set. Real one-camera signing reads **2.85** on the same sentences.
  (The often-quoted 2.400 was read at the real recording's length, on one draw.) RC0's own form has been read only
  against the official form, on other sentences (next point).
- **Why RC0 adds the timed vocabulary fixes.** On 800 fresh OpenASL sentences × 32 word draws, a declared read (rule
  fixed in advance) compared RC0's form with the official form on back-translator v1: likelihood margin over blank
  **+0.0126** (95% lower bound +0.0081: non-inferior and better), BLEU +0.077 (lower bound +0.020), sentence-specific
  margin +0.0089 (lower bound +0.0040), word spotting −0.0002 (unchanged: non-inferior, not better), and the wrist-speed
  guard passed (raw pooled wrist speed 1.664 → 1.658; both forms outside the real signers' span, as the official form
  already was). Of the +0.0126, the output's own likelihood gives +0.0079 (lower bound +0.0042) and the blank reference,
  less likely at the longer length, +0.0048. The same words without the timing gained +0.0126 on their own output but
  failed the wrist-speed guard. On the 451
  sentences the fixes change, the margin rose by +0.111 (lower bound +0.093). The fixes change about one sentence in ten,
  and those sentences carry most of the gain. A modality mapping read on top (+0.0011, lower bound −0.0015) was not
  decided, so it is not included. These are automatic reader scores, not comprehension.
- **Why RC0 adds the timing floor and cap (2026-12-25).** The timed fixes could stretch a sentence whose official plan
  is one light sign far beyond any real length ("Here's another one.": 25 to 129 frames), and nothing kept a sign from
  being squeezed by the predicted length. The floor and cap caps the lengthening at 1.75 times the official length,
  then lengthens the sentence until no sign is resampled below 0.365 of its own core. Both constants come from
  training-data statistics; keeping a lone sign's whole core is a design choice, not a fitted constant. On 800 more
  fresh OpenASL sentences × 32 word draws, a declared read compared it with the timed fixes alone: likelihood margin
  over blank **−0.0034** (95% lower bound −0.0070, against a non-inferiority margin of −0.015: non-inferior; its upper
  bound is also below zero, so it is slightly lower, **not better**), BLEU −0.005, sentence-specific margin −0.0081
  (lower bound −0.0119), word spotting +0.0066 (lower bound +0.0044), raw pooled wrist speed 1.694 → 1.629. Sentences
  over twice the official length fell from 0.5% to 0.13%; where the cap binds, from 74% to none (largest ratio 7.2 →
  1.9), with the cap alone neutral (+0.0005). The cost comes from the floor: the reader scores slower signs lower (the
  floor alone −0.017 on the 459 sentences the rule changes). These are automatic reader scores, not comprehension or
  naturalness.
- **Why RC0 adds the modality mapping (2026-12-26).** RC0 dropped most modals: *have to* is all stop words, and *will*,
  *may* and *might* are not in the vocabulary, so "We will have to wait" lost both, and "She can't come" was signed SHE
  NOT COME, which reads "she does not come". The mapping signs them with vocabulary signs the recognition gates passed:
  FUTURE, MUST, MAYBE, SHOULD, and CANNOT for *can't* or *couldn't* meaning inability (never for "It can't be true",
  "can't help" or "Can't you see?"). On 800 more fresh OpenASL sentences × 32 word draws, a declared read compared it with
  RC0 without it: likelihood margin over blank **+0.0047** (95% lower bound +0.0021: non-inferior; the lower bound is also
  above zero, but the read's rule counts superiority as report only, deciding nothing), BLEU −0.0019,
  sentence-specific margin +0.0026, word spotting +0.0008, every guard passed. **Most of the gain is the blank
  reference's:** the output's own likelihood moved +0.0010 (not significant) and the blank's fell by 0.0037; on the 899
  sentences the mapping changes, the margin rose by +0.041 (lower bound +0.030) while the output's own likelihood fell
  slightly (−0.0070, not significant), because the added signs make those sentences longer. On those sentences the
  meaning guard finds 9 modals missing instead of 314 (critical items not missing: 63% → 81%), a text-only count that
  follows from the mapping. The clock-time mapping and fingerspelled names were read beside it, report only, and are not
  in RC0. These are automatic reader scores, not comprehension: **no Deaf reviewer has evaluated the mapping**, and no
  fluent signer has confirmed that the mapped signs read as intended.
- **Why the untimed fixes were not shipped (2026-12-23).** On 359 fresh FLORES-200 dev sentences × 32 word draws, the stacked
  form (official + finger filter + vocabulary fixes) raised the likelihood margin over blank by **+0.0068** (95% lower
  bound +0.0024, above 0; official +0.047 [0.022, 0.072], stacked +0.054 [0.029, 0.079]) and BLEU by +0.063 (lower
  bound −0.013); word spotting was unchanged. No superiority is claimed, because the form failed the wrist guard and was
  not adopted. But it **failed the declared wrist-speed guard**: pooled wrist speed rose from 1.533 to 1.548, past the real
  signers' upper bound of 1.546, and the left wrist from 1.621 to 1.637. The ablation points to the vocabulary fixes
  (alone, they fail only the wrist guard): added signs squeezed into the same predicted length. Giving each added sign
  its own time (above) fixed that; without the timing, the fixes failed the wrist guard again in the later read (report
  only). These are automatic reader scores, not comprehension.
- **The automatic readers disagree.** On the same generated output (the official form, 8 word draws), v1 reads 2.10
  against its own 2.85 for real one-camera signing. v1's parent reads 3.07 against its own 2.03 for real signing; that
  2.03 is the parent's reading of real signing, not the realistic score above. A jointly trained reader gives 3.77 against
  3.81. That last reader failed its own competence check, so these figures are interpretation only. None of them measures whether people understand the
  signing. See [`docs/MODEL_CARD.md`](MODEL_CARD.md), section 5.
- **Demos.** Eight official-form demo sentences with their contact sheets, ten sentences rendered with the official
  form and the meaning guard (with a labelled, unevaluated face-and-head illustration), and the same ten rendered with
  RC0, paired with the official renders, are in [`docs/RC0_DEMO.md`](RC0_DEMO.md), with a re-render of the same ten
  (plus "tree" and "Here's another one.", a How2Sign training caption used only to illustrate length) after the timing
  floor and cap, the same ten again with the modality mapping (demo v4), and the same ten with RC0 as it now ships,
  candidate v6 (demo v6, 2027-01-01: the same words, lengths and version-1 guard verdicts as demo v4; only the left arm and fingers
  move differently, held near each sign at its edges). On those ten, the meaning guard now marks 2
  of RC0's outputs incomplete and 1 uncertain (4 and 1 with its version 2), against 4 (6) before the mapping and 6 for the
  official form: "She can't come to the party tonight." is signed SHE CANNOT COME PARTY TONIGHT and is complete, and "We
  will have to wait for an hour." is signed WE FUTURE MUST WAIT FOR HOUR, uncertain because no signer has confirmed the
  mapped signs.

- **Why RC0 adds the left-margin freeze.** A declared two-stage read (development set first, then 2,000 fresh DailyMoth
  news sentences × 15 word draws, against RC0 of 2026-12-29; 450 FLEURS sentences were reported beside, deciding nothing)
  found it non-inferior, not better:
  likelihood margin over blank −0.0073 (95% interval −0.0103 to −0.0044; non-inferiority margin −0.015),
  sentence-specific margin +0.0006, word spotting −0.0035 (lower bound −0.0068), BLEU −0.0007, the wrist guard passed.
  Raw wrist speed 1.486 → 1.420 pooled, 1.532 → 1.400 left, right 1.440 unchanged: all inside the real-signer span on
  that set (DailyMoth news, a host seen in training). On that set RC0 v5 was already inside the span (1.486 / 1.532 / 1.440), so the freeze lowers the wrists there but is not what puts them inside; on the OpenASL sentences where RC0 v5 read 1.623 / 1.697 / 1.549, the same change would leave the pooled reading at about 1.557, still above the span's top (1.546). The release bar's comprehension conditions are
  unmeasured.
- **Where RC0 stands against real signing on news (same read, report only).** Likelihood margin over blank: real signing
  0.627, RC0 v5 0.254, RC0 v4 0.162, the official form 0.152; v5 minus v4 +0.092 (95% interval +0.081 to +0.104); RC0 v5
  reaches 0.405 of real signing's margin. BLEU: real 0.399, RC0 v5 0.211 on this news domain. The real reference was
  read from 224-px clips, which likely understates real signing for these readers.

### Limits

- **English word order, not ASL grammar.** About half of the score's margin over blank comes from English order alone.
- **Lost words.** The vocabulary covers 57.7% of content words on the development set. Lever L signs some missing words
  with an existing sign (an irregular form by its base word, a word by a curated concept sign such as MEETING for
  *conference*); a mapped sign can be a different variant from the one a signer would use, some mappings are broad
  (*community* as CITY), and nobody has yet checked them with a fluent signer. Pronouns and names are usually
  dropped, and **names are not fingerspelled** (the recognition gate refused spelling). Units such as *o'clock* can be
  lost, and clock times are not mapped (a clock-time mapping was read beside the modality mapping, report only); the
  meaning guard reports them.
- **Negation and modality.** RC0 signs the negation of *n't* contractions as NOT; nobody has checked that signers read
  it as intended. The fix has no scope: "Why don't you sit down?" is signed WHY NOT SIT DOWN, which the meaning guard
  labels incomplete. Modality is mapped to FUTURE, MUST, MAYBE, SHOULD and CANNOT where the vocabulary allows; *would*,
  *had better* and *could* meaning past ability stay unsigned, and *couldn't* as CANNOT loses its past sense. Nobody has
  checked that signers read the mapped signs as intended; the guard counts them as uncertain, not as signed.
- **What the meaning guard's default version does not check:** question marking and names. On the demos it marks a
  yes/no question left unmarked and a dropped city name COMPLETE; `--meaning-guard v2` (opt-in until reviewed) flags
  both. These are verdicts on ten demo sentences, not a measurement.
- **Speed, length and joins.** The official form's wrists move about 2× real signers' speed on the development set. RC0's
  left-margin freeze lowers its raw wrist readings (1.486 → 1.420 pooled, 1.532 → 1.400 left; already inside the
  real-signer span on DailyMoth news before the freeze). On the OpenASL sentences where RC0 v5 read 1.623 pooled, the same
  change would leave about 1.557, still above the span's top (1.546); RC0 v6 has not been measured on other sentence sets,
  and the held left hand's look is unevaluated. Joins between words are short crossfades.
  Added signs lengthen the sentence so that it doesn't get faster. Before the timing floor and cap this could be a lot (on
  How2Sign training text, a maximum of 8.0 times the official length, and 3.6% of the changed sentences more than
  doubled; "Here's another one." went from 25 to 129 frames). The cap now limits the lengthening to 1.75 times the
  official length ("Here's another one.": 44 frames), and only the floor goes further. The floor makes squeezed signs
  slower, and a lone sign keeps its whole length ("tree": 12 to 25 frames; that render fails the renderer's forearm
  acceptance check, as the earlier 12-frame official render also did); the automatic reader scores these slower signs
  slightly lower. Whether any of these lengths looks natural is unevaluated.
- **The avatar.** It is a preview rig: contacts aren't preserved, there are no lips, and hair doesn't move.
- **No Deaf evaluation result exists yet.** The release bar, read only by Deaf raters, hasn't been measured. Nothing
  here shows that a person understands the output.

### Configuration

The default is RC0. Since 2027-01-02 its avatar renders with the forearm-roll fix (candidate v7, `configs/rc0/candidate_v7.json`, adopted by a declared no-harm read); its motion is candidate v6, `configs/rc0/candidate_v6.json` (`--config rc0`, also `--config rc0-candidate-v6`): the official
form, every pin unchanged, plus the finger filter, the timed vocabulary fixes, the timing floor and cap, the modality
mapping with its CANNOT fallback, lever L for vocabulary misses (irregular inflections and a curated concept map), the
left-margin freeze FL0.1 and the meaning guard. It switches on only with the five verdicts pinned in the code, the timed
vocabulary read's, the timing floor and cap read's, the meaning pack read's, the lexical-miss confirmation read's and the
wrist freeze read's, read from the project's store on every run; otherwise it falls back, visibly, to
`configs/rc0/candidate_v5.json` (`--config rc0-candidate-v5`: the same without the freeze, RC0 until 2026-12-30), to
`configs/rc0/candidate_v4.json` (`--config rc0-candidate-v4`: the same
without lever L, RC0 until 2026-12-29), to `configs/rc0/candidate_v3.json` (`--config rc0-candidate-v3`: the same
without the modality mapping, RC0 until 2026-12-26), to `configs/rc0/candidate_v2.json` (`--config rc0-candidate-v2`:
also without the floor and cap, RC0 until 2026-12-25) or to the official form with the meaning guard. The official configuration is `configs/rc0/official.json`
(`--config rc0-official`). The earlier stacked candidate, `configs/rc0/candidate_v1.json` (`--config rc0-candidate`:
untimed fixes and the NMM layer), was not adopted and falls back to the official form. Slower-wrist forms, which their
declared read did not adopt, are in `configs/rc0/candidates/`. They run only with `--allow-candidate`, and the record
marks them as candidates.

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
