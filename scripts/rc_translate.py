"""Release candidate entry point: English text to an avatar video, with the official composition form and a record.

    rc_translate.py "Thank you for your help." --out video.mp4                  (RC0: --config rc0, the default)
    rc_translate.py translate "..." --out video.mp4 [--config rc0|rc0-official|FILE] [--work-dir DIR]
    rc_translate.py translate --from-state STATE.npz --out video.mp4        (render a stored generated state)
    rc_translate.py build-bundle [--config ...] --out FILE                    (reads the store once)
    rc_translate.py verify [--config ...] --count N                           (rebuilds stored official states)

**What it runs** (each step is the project's own code, the path the official read and the rater export ran):
1. **Word plan:** ``round15_compose_eval.stage1_selection`` on the r10 vocabulary (longest match to known single-word
   entries, inflection fallback, stop words dropped, English order); ``round15_stage2.plan_words`` gives each word its
   weight under the stage-2 model (sha ``42389ca4``).
2. **Words:** each entry's stored best-of-16 sample from the configured word caches (W14b, chosen by recogniser v3d,
   generated on GPU). An entry no cache holds is generated here on CPU with the same recipe
   (``round20_word_cache.sample_entry``: the same seeds, 16 samples, v3d's choice) and cached under ``--work-dir``;
   ``--missing fail`` refuses instead. A CPU sample follows the GPU's codes, but its decoded values differ by about
   1e-3, so it is not bit-identical to a stored one, and the record says which words were generated here.
3. **Composition at predicted timing:** ``round20_lib.cached_material`` cuts each clip to its sign-fitted core
   (``round15_stage2.sign_core``, ``core_margin``), and ``round15_stage2.render_form`` (sign-fitted, ``core_squeeze_cap``)
   fills the length the text-only duration model predicts (``composition_v2.predicted_seconds``). The state is the
   official export's bit for bit (``verify`` checks this on the stored rater export).
4. **Non-manual markers** (``--nmm``, off by default; reports/nmm_layer.md): ``grammar.nmm_layer.apply_nmm`` draws the
   negation headshake and lowered brows, the wh furrow and the yes/no raise and tilt from the English, on the composed
   state's face brows and head only, after composition (either branch) and before the state is saved. A sentence with a
   marker also gets ``<state>.face_baseline.json`` (the composed face's own brow medians), which the render takes as
   ``--face-baseline-file`` and the full settings check expects. Refused with ``--from-state`` (no text). Without
   ``--nmm`` every state, record field and render is what it was. An ``--nmm`` state is not the official export's.
   ``--explicit-face-baseline`` (off by default) writes the file from the state's own brow medians whenever the layer
   wrote none, so a layer-off rater arm renders with a baseline file too: it draws exactly the default, and for a
   sentence the layer marks, both arms' files are byte-identical (the layer's input face *is* the layer-off state), so
   both renders share one full settings hash. The record's ``nmm`` field still says which arm ran: give raters the
   video only.
   **Meaning guard** (``--meaning-guard``, off by default; ``signtranslator/planning/meaning_trace.py``): after the word
   plan, the English's meaning-critical items (negation, modality, questions, numbers and units, names, pronouns) are
   traced to the plan's entries (and, with ``--nmm``, to the layer's scopes) and the trace is written to
   ``<record>.meaning_trace.json``. If a negation, modal or number is missing, or a negation was added (a suggestion's
   n't signed as NOT), the record is marked ``incomplete`` and the verdict printed to stderr: the output is not presented
   as a complete translation. The guard reads the plan only: the plan, the state and the render are unchanged, and
   without ``--meaning-guard`` the record has no guard field. ``--meaning-guard v2`` runs the trace's version 2
   (opt-in until reviewed; ``--meaning-guard`` alone, or ``v1``, is version 1): questions (yes/no, wh, tag),
   suggestions ("Why don't you ...", "Let's ...", "How about ...", "Shall we ...", "Would you mind ...") and names are
   critical too, so a question signed with no question marker, a suggestion signed as WHY + verb, or a dropped name
   also marks the record incomplete. (A configuration's guard, and the fallback's, stays version 1.)
5. **Avatar:** ``scripts/render_avatar.py`` in its own process (the current avatar settings, 768 px), then the video
   is copied to ``--out``.

**The record** (``<out>.json``, or ``--record``): the text, the selection, every word's source, the plan, the predicted
length, the configuration and its SHA-256, the bundle's SHA-256, the model ids and hashes, the code digest
(``provenance.code_digest``, the commit) and environment, the render's settings hash and acceptance, and
wall-clock seconds per step. With ``--nmm``: ``nmm`` (the layer's version, its parameters' hash, the markers it drew) and
``output_recipe`` (the configuration's hash and the layer's settings) with its ``output_recipe_sha256``. A baseline file, from either
option, is ``face_baseline_file`` (path, SHA-256, medians).

**The configuration** (``configs/rc0/official.json``) is pluggable: a file of the same kind with another ``composition``
(``core_margin``, ``core_squeeze_cap``: W5's variants are in ``configs/rc0/candidates/``), other ``words.caches``, or
``draw_consensus`` (a list of word caches, one per draw: the sentence is composed from each draw and the draw nearest the
others is kept, as phase 3's lever 2 measures it). A configuration whose ``status`` is not ``official`` runs only with
``--allow-candidate``, and the record says so. ``vocabulary.extension`` (the fingerspelling branch) is refused until that
code is merged.

**The bundle** holds what the plan and the composition need from the 123 MB evaluation manifest (vocabulary, ASLLVD core
fractions, the duration fit, the stage-2 model, the caches' chosen samples), each checked against the configuration's
pins when built. It is built on first use (measured: 12 s and a 1.4 GB peak on the Mac, store access needed) and kept
under ``--work-dir``. Loading it re-checks the stage-2 model's hash and the duration fit against the configuration.

**Official means pinned.** Only a configuration whose canonical SHA-256 is ``OFFICIAL_CONFIG_SHA256`` (the committed
``configs/rc0/official.json``) is official. Any other file, one that calls itself official included, is a candidate:
refused without ``--allow-candidate``, recorded as a candidate with it, and refused by ``verify``.

**RC0 candidate v1** (``--config rc0-candidate``, ``configs/rc0/candidate_v1.json``): the official configuration, every
pin unchanged (``base_errors``), plus components, each naming its provenance: ``finger_filter`` (F: W2(b)'s adopted
filter E, 5 Hz, 4th order, on the composed state's finger channels after composition; its verdict pinned by key and
SHA-256 and re-checked when the bundle is built), ``vocabulary_gate`` (V: the free fixes, contractions and digits, on the
gate's G1 targets, and the gate's admitted entries at their seconds; no fingerspelling; the gate pinned and re-checked,
void markers included), ``meaning_guard`` and ``nmm`` (on; their versions checked against the code here). It is switched
on only by ``switch``: the stored stacked verdict (``round20/stacked-read/verdict.json``), its declared rule, not void,
including F and V and adopting ``B+F+V`` as RC0's form on the official base, planned from the very W2(b) and gate verdicts
the configuration pins (``stacked_switch``; only identity, ``void`` and lever fields are read, never a score). The verdict's
key, kind, rule and SHA-256 are code constants (``STACKED_VERDICT_*``; the pinned verdict of 2026-12-23 adopts nothing, so the
candidate does not switch on and RC0 is the official configuration with the meaning guard), the candidate file is pinned by ``CANDIDATE_CONFIG_SHA256``,
and the verdict is read from R2 only, uncached, with no void marker under its prefix. ``--require-switch`` exits non-zero
instead of falling back. Not switched on: the alias falls back to the official configuration with a message on stderr (the meaning guard stays on: it reads the
plan only; F, V and the NMM layer are off) and the record's ``config.fallback``; the file named by its path is refused
unless ``--allow-candidate``.

**RC0 candidate v2** (``--config rc0-candidate-v2``, ``configs/rc0/candidate_v2.json``; until 2026-12-25 ``--config rc0``
named the same file): the timed vocabulary read's form B+F+Vt (reports/timed_vocab_rule.md) on the official base,
every pin unchanged: ``finger_filter`` (F, as candidate v1), ``vocabulary_gate`` (V's words, as candidate v1: gate v1's free
fixes and admitted entries, no spelling; the read's report-only modality arm is not part of it), ``timed_vocabulary`` (each
added sign gets its own time: ``timed_form`` runs the read's own ``timed_vocab_read.timing_record`` and ``check_timing``,
and the composition fills ``timed_vocabulary.timed_frames``' frames; ``timed_compose_check`` refuses unless the state is
the read's ``compose_at``'s bit for bit) and the meaning guard on (v1; ``--meaning-guard v2`` opt-in). No NMM layer: the
read's form had none (``--nmm`` stays an opt-in flag). It switches on only by ``timed_switch``: the stored verdict
(``round20/timed-vocab-read/verdict.json``) read uncached from R2 only, its SHA-256 equal to ``TIMED_VERDICT_SHA256``, no
void marker, the declared rule's, not void, ``adopted`` true with decision ``["B+F+Vt", "B"]``, under the pinned read plan
(``TIMED_PLAN_*``) whose base, finger filter, gate, candidate words, timing rule and "no NMM" are this configuration's; the
file itself pinned by ``CANDIDATE_V2_CONFIG_SHA256``. The pinned verdict of 2026-12-24 adopts B+F+Vt (non-inferior and
superior), so candidate v2 is switched on; if the switch is off, ``rc0-candidate-v2`` falls back to the official
configuration with the meaning guard (a message on stderr, ``config.fallback`` in the record), ``--require-switch`` exits
non-zero instead, and the path is refused unless ``--allow-candidate``. The official configuration stays reachable as
``--config rc0-official``; ``build-bundle`` and ``verify`` default to it. Candidate v1 is unchanged.
``scripts/rc0_candidate_v2_check.py`` re-composes the read's train smoke sentences both ways and compares them.

**RC0 candidate v3** (``--config rc0-candidate-v3``, ``configs/rc0/candidate_v3.json``; from 2026-12-25 until candidate
v4, ``--config rc0`` named the same file): candidate v2, every field unchanged (``tstar_base_errors``), with T*, the
timing floor and cap read's form B+F+Vt* (reports/timing_floor_cap_rule.md), in place of V_t's timing:
``timing_floor_cap`` caps V_t's frames at max(F0, ceil(1.75 x F0)) and then lengthens the sentence until every sign keeps
ceil(0.365 x its sign-fitted core) core frames, or its whole core when a single sign is selected (the floor overrides the
cap). ``star_form`` runs the read's own ``timing_floor_cap_read.timing_record``, ``check_timing`` and ``check_bundle``, the
composition fills T*'s frames, and ``star_compose_check`` refuses unless the state is the read's ``compose_at``'s bit for
bit and the plan's cores are the read's, each at least its floor. The record keeps V_t's form (``timed_vocabulary``, marked
replaced) beside ``timing_floor_cap`` (T*'s frames, the cap's and floor's, the cores and floors). It switches on only by
``tstar_switch``: BOTH candidate v2's timed switch (the pinned candidate v2 file, the timed verdict 09c0d858) and the T*
verdict (``round20/timing-floor-cap-read/verdict.json``) read uncached from R2 only, its SHA-256 ``TSTAR_VERDICT_SHA256``,
no void marker, the declared rule's, not void, ``adopted`` true with decision ``["B+F+Vt*", "B+F+Vt"]``, under the pinned
plan (``TSTAR_PLAN_*``) whose base, finger filter, gate, RC0 (candidate v2 and its switch), candidate words, T*'s rule and
constants and "no NMM" are this configuration's; the file pinned by ``CANDIDATE_V3_CONFIG_SHA256``. Both pinned verdicts
adopt their form, so ``rc0`` runs candidate v3. **Fallback chain**, each step printed (stderr), on the output line
(``form: rc0-candidate-v2 (FALLBACK: <reason>)`` or ``form: official (FALLBACK: <reason>)``) and in the record
(``form``, ``config.fallback.to``): the T* switch off but the timed one on -> candidate v2; the timed one off -> the
official configuration with the meaning guard. ``--require-switch`` exits non-zero instead; the path is refused unless
``--allow-candidate``. ``scripts/rc0_candidate_v3_check.py`` re-composes the T* read's train smoke sentences both ways.

**RC0 candidate v4** (``--config rc0-candidate-v4``, ``configs/rc0/candidate_v4.json``; ``--config rc0``, translate's
default, named the same file from 2026-12-26 until candidate v5): candidate v3, every field unchanged (``mpack_base_errors``), with P, the
meaning pack's modality mapping with its inability (CANNOT) fallback (reports/meaning_pack_rule.md), in the word plan. The
plan is the meaning pack read's own decision arm R+P: ``plan_text`` calls ``meaning_pack_read.selection(text, res, "R+P")``,
i.e. ``meaning_pack.pack_selection`` on the r10 vocabulary with the free fixes' options on the union of gate v1's and gate
v2's fix targets (``mpack_union``: gate v2 pinned, the union pinned by the read plan's SHA-256), ``modality=True``, the clock
mapping C and fingerspelled names S off. ``mpack_form`` times it with the read's own ``timing_record`` at the read's base
timing (T*) and ``check_timing``; the composition fills its frames, and ``mpack_compose_check`` refuses unless the state is
the read's ``compose_at``'s bit for bit and the plan's cores are the read's, each at least its floor. The record's
``meaning_pack`` holds P's words and frames beside the base form R's (candidate v3's words and frames, checked against the
timing floor and cap read's ``timing_record``) and the rows P mapped. The meaning guard stays v1; it reads P's rows, so a
modal P signs is traced as signed (or, for a mapped modal, uncertain), not missing. It switches on only by
``mpack_switch``: candidate v3's ``tstar_switch`` (both earlier verdicts) AND the meaning pack verdict
(``round20/meaning-pack-read/verdict.json``) read uncached from R2 only, its SHA-256 ``MP_VERDICT_SHA256``, no void marker,
the declared rule's, not void, ``adopted`` true, decision ``["R+P", "R"]``, components ``["modality"]``, an outcome that
lets R+P join, base timing T* under the pinned T* verdict, under the pinned plan (``MP_PLAN_*``) whose base, finger filter,
gates, RC0, words, selection, timing constants and "no NMM" are this configuration's; only identity, void, adopted, outcome,
component and plan fields are read, never a score. The mapping and timing code must be byte for byte the code the read ran
(``MP_CODE_PINS``: the plan path's computed import closure, 177 files, at the declaring commit 9db0ac7, whose code
digest is the verdict's), checked before anything of it is imported, or the switch is off.
The file is pinned by ``CANDIDATE_V4_CONFIG_SHA256``. **Fallback
chain**, each step printed and named on the output line and in the record: the meaning pack switch off but T*'s on ->
candidate v3; T*'s off too but the timed one on -> candidate v2; all off -> the official configuration with the meaning
guard. ``scripts/rc0_candidate_v4_check.py`` re-plans the read's stored sentences and re-composes its smoke sentences both
ways; ``reports/rc0_candidate_v4_golden.json`` (``rc0_candidate_v4_check.py golden``) holds, per stored sentence, a hash of
the words and frames the read measured for R+P (ids and hashes only), which a test recomputes through this entry point's
plan path when R2 is reachable.

**RC0 candidate v5** (``--config rc0-candidate-v5``, ``configs/rc0/candidate_v5.json``; ``--config rc0``, translate's
default, names the same file since 2026-12-29):
candidate v4, every field unchanged (``lmiss_base_errors``), with L, lever L for vocabulary misses (reports/lexical_miss_confirm_rule.md),
in the word plan: ``plan_text`` calls ``lexical_miss_read.selection(text, res, "R+P+L")``, i.e. candidate v4's R+P rows followed by
``lexical_miss.map_misses`` (the irregular-inflection table and the curated concept map v2.1, to any official entry), frozen as the
lexical-miss read declared it (7558cbb) and as the L-confirm read ran it (c5bf8d6). ``lmiss_form`` times it with the lexical-miss
read's own ``timing_record`` (bound to the meaning pack read's engine, as the read ran it) at T* and ``check_timing``; its base
R+P must be candidate v4's form (``mpack_form``); ``lmiss_compose_check`` refuses unless the state is the read's ``compose_at``'s
bit for bit. The record's ``lexical_miss`` holds L's words and frames beside R+P's, the rows L mapped and the content words each
form signs. It switches on only by ``lmiss_switch``: candidate v4's ``mpack_switch`` (its three verdicts) AND the L-confirm verdict
(``round20/lexical-miss-confirm/verdict.json``) read uncached from R2 only, its SHA-256 ``LC_VERDICT_SHA256``, no void marker,
the declared rule's, read by the pinned code digest, not void, ``adopted`` true AND superior (``primary.superior`` and
``headline.superiority_claimed``), decision ``["R+P+L", "R+P"]``, an outcome that lets L join, base candidate v4 at T*, under the
pinned plan (``LC_PLAN_*``) whose form is this configuration's; the first lexical-miss read's verdict (not adopted) must be stored
with its pinned bytes. The plan path's code must be byte for byte the code the read ran (``LC_CODE_PINS``, its import closure plus
the concept map, at c5bf8d6). The L-confirm verdict was stored 2026-12-29 10:35 UTC (adopted, superior on the duration-matched
margin) and is pinned (``70e997e4…``), so ``rc0`` names candidate v5, which falls back to candidate v4 (then v3, v2, official)
when its switch is off, visibly. Were ``LC_VERDICT_SHA256`` None, candidate v5 would be refused (``--config rc0-candidate-v5``
stops unless ``--allow-candidate``) and ``rc0`` would name candidate v4.
``scripts/rc0_candidate_v5_check.py`` writes the code pins, the golden of the L-confirm read's stored sentences and the demo
golden.

**Every request prints** the record's path, then the output (the video, else the state) and the meaning trace's summary
beside it (``output_line``: ``COMPLETE``, ``UNCERTAIN`` or ``INCOMPLETE`` and the items missing; ``not traced`` when the
guard is off). An incomplete translation is ``incomplete: true`` in the record; the renderer has no caption card
(docs/AVATAR_RENDER.md), so the video carries no label and ``video.meaning_label`` says the label is record-only.

Research only: no Deaf reader has evaluated this output; see docs/MODEL_CARD.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

FPS = 24.
CONFIG_KIND = "sign-translator-rc-config"
BUNDLE_KIND = "sign-translator-rc-bundle"
RECORD_KIND = "sign-translator-rc-record"
DEFAULT_CONFIG = ROOT / "configs" / "rc0" / "official.json"
DEFAULT_WORK_DIR = Path(os.path.expanduser("~/.cache/sign-translator/rc"))
DEFAULT_BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
STATUSES = ("official", "candidate")
SUBCOMMANDS = ("translate", "build-bundle", "verify")
EXPORT_INDEX = ("acquisition/2026-10-17-v1/youtube-asl-v1/round20/rater-read-1/w14b-n16-predicted/index.json",
                "1fec2287838e34392b9c11ff821b1ccc76ac55f70c9b7e86fa75a4f97af34d06")
EXPORT_FORM = "core_crossfade@predicted"
NOTICE = ("Research output. No Deaf reader has evaluated it; it is not a translation and must not be used to communicate. "
          "Words follow English order, unknown words are dropped, and the training data are research-only.")
#: the canonical SHA-256 (``canonical_sha256``) of configs/rc0/official.json: the one configuration that is official
OFFICIAL_CONFIG_SHA256 = "96aecc9e8179b40bbb9361da9d70571053f2ebea8c50f15b7db9d3e927ce8f42"
#: names ``--config`` takes besides a path; ``rc0-candidate`` runs only when the stacked verdict switches it on
#: (``stacked_switch``), else falls back to the official configuration with a message
CANDIDATE_V1 = ROOT / "configs" / "rc0" / "candidate_v1.json"
#: RC0 candidate v2 (official + F + V_t + the meaning guard): runs only when the timed vocabulary read's verdict switches
#: it on (``timed_switch``), else falls back to the official configuration with the meaning guard
CANDIDATE_V2 = ROOT / "configs" / "rc0" / "candidate_v2.json"
#: RC0 candidate v3 (candidate v2 with T*, the timing floor and cap, in place of V_t's timing): runs only when both the
#: timed vocabulary read's verdict and the timing floor and cap read's verdict switch it on (``tstar_switch``), else falls
#: back to candidate v2 (timed verdict only) or to the official configuration with the meaning guard
CANDIDATE_V3 = ROOT / "configs" / "rc0" / "candidate_v3.json"
#: RC0 candidate v4 (candidate v3 with P, the meaning pack's modality mapping and its CANNOT fallback, in the word plan): runs
#: only when the meaning pack read's verdict and candidate v3's two verdicts switch it on (``mpack_switch``), else falls back
#: to candidate v3, candidate v2 or the official configuration with the meaning guard
CANDIDATE_V4 = ROOT / "configs" / "rc0" / "candidate_v4.json"
#: RC0 candidate v5 (candidate v4 with L, lever L for vocabulary misses, in the word plan): runs only when the L-confirm read's
#: verdict, pinned by ``LC_VERDICT_SHA256``, and candidate v4's three verdicts switch it on (``lmiss_switch``), else falls back
#: to candidate v4, v3, v2 or the official configuration with the meaning guard. Refused while ``LC_VERDICT_SHA256`` is unpinned.
CANDIDATE_V5 = ROOT / "configs" / "rc0" / "candidate_v5.json"
#: the L-confirm read's verdict (round20/lexical-miss-confirm/verdict.json), its SHA-256: stored 2026-12-29 10:35 UTC, adopted,
#: superior (primary.superior and headline.superiority_claimed true), read and checked against every condition of ``lmiss_switch``
#: before it was pinned here. Were it None, candidate v5 would be refused (``lmiss_switch``: off; ``--config rc0-candidate-v5``
#: without ``--allow-candidate`` stops) and ``rc0`` would name candidate v4
LC_VERDICT_SHA256: str | None = "70e997e42cda66151604de4ebf27a499003f69f3d2bec88ef96a1475227081a9"
#: ``rc0`` (translate's default): RC0 as it ships, i.e. candidate v5 when its four switches are on, else its fallback (candidate
#: v4 first); with ``LC_VERDICT_SHA256`` None it would be candidate v4 (when its three switches are on, else its fallback)
RC0_ALIAS = "rc0"
#: RC0 candidate v6 (candidate v5 with FL0.1, the left-margin freeze, in the composition; reports/wrist_freeze_rule.md): runs only when
#: the wrist freeze read's stage-B verdict, pinned by ``WF_VERDICT_SHA256``, and candidate v5's four verdicts switch it on
#: (``wfreeze_switch``); its alias falls back to candidate v5 first (then v5's own chain), visibly. Since the stage-B verdict was pinned
#: (2026-12-30), ``rc0`` names candidate v6.
CANDIDATE_V6 = ROOT / "configs" / "rc0" / "candidate_v6.json"
#: the declared rule's SHA-256 (reports/wrist_freeze_rule.md as redeclared 2026-12-30 00:40 UTC) and the stored stage-B verdict's (stored
#: 2026-12-30 22:17 UTC, R2 LastModified 22:17:30: adopted, non-inferior, not superior), read and checked against every condition of ``wfreeze_switch`` before they
#: were pinned here. Were either None, candidate v6 would be off and its alias (and ``rc0``) would run candidate v5
WF_RULE_SHA256: str | None = "8eb6f61f1a295e7aa9492e1578047fd2b56787428c73c51ef7b73a10a94ab43c"
WF_VERDICT_SHA256: str | None = "788e74034ef8d37578b848442bfede0953bb4f51641a3251735adc25a32814a2"
RC0_TARGET = (CANDIDATE_V6 if WF_VERDICT_SHA256 and WF_RULE_SHA256 else CANDIDATE_V5) if LC_VERDICT_SHA256 else CANDIDATE_V4
#: RC0 candidate v7b (candidate v6 with N1, the negation headshake alone, drawn after composition; reports/grammar_read_rule.md): runs
#: only when the grammar read's verdict, pinned by ``GR_VERDICT_SHA256``, adopts N1 and candidate v6's five verdicts switch it on
#: (``negnmm_switch``); its alias falls back to candidate v6 first (then v6's own chain), visibly. Opt-in: ``rc0`` stays candidate v6
#: (the coordinator merges and decides any switch of ``rc0``).
CANDIDATE_V7B = ROOT / "configs" / "rc0" / "candidate_v7b.json"
#: the grammar read's declared rule and stored verdict, pinned once the verdict is stored and checked; None: candidate v7b is off
GR_RULE_SHA256: str | None = None
GR_VERDICT_SHA256: str | None = None
CONFIG_ALIASES = {"rc0-official": DEFAULT_CONFIG, "rc0-candidate": CANDIDATE_V1, "rc0-candidate-v2": CANDIDATE_V2,
                  "rc0-candidate-v3": CANDIDATE_V3, "rc0-candidate-v4": CANDIDATE_V4, "rc0-candidate-v5": CANDIDATE_V5,
                  "rc0-candidate-v6": CANDIDATE_V6, "rc0-candidate-v7b": CANDIDATE_V7B, RC0_ALIAS: RC0_TARGET}
#: the configuration's optional components (absent from official.json, so its canonical hash is unchanged)
COMPONENTS = ("finger_filter", "vocabulary_gate", "meaning_guard", "nmm", "switch")
#: candidate v2's further component (V_t's timing)
TIMED_COMPONENTS = ("timed_vocabulary",)
#: candidate v3's further component (T*: V_t capped, then floored)
TSTAR_COMPONENTS = ("timing_floor_cap",)
#: candidate v4's further component (P: the meaning pack's modality mapping); with the above, every optional key a
#: configuration may hold
MPACK_COMPONENTS = ("meaning_pack",)
#: candidate v5's further component (L: lever L for vocabulary misses)
LMISS_COMPONENTS = ("lexical_miss",)
#: candidate v6's further component (FL0.1: the left-margin freeze in the composition)
WFREEZE_COMPONENTS = ("wrist_freeze",)
#: candidate v7b's further component (N1: the negation headshake alone, after composition)
NEGNMM_COMPONENTS = ("negation_nmm",)
ALL_COMPONENTS = (COMPONENTS + TIMED_COMPONENTS + TSTAR_COMPONENTS + MPACK_COMPONENTS + LMISS_COMPONENTS + WFREEZE_COMPONENTS
                  + NEGNMM_COMPONENTS)
#: W2(b)'s filters (``w2b_finger_read.FILTERS``; a test holds them equal): name -> (cutoff Hz, Butterworth order)
FINGER_FILTERS = {"E": (5.0, 4), "W": (1.9, 1)}
LEVER_COMPONENT = {"F": "finger_filter", "V": "vocabulary_gate"}   # the stacked read's composed levers -> component
CANDIDATE_LEVERS = ("F", "C", "V")                                 # stacked_read.LEVERS, in its order
#: the canonical SHA-256 of configs/rc0/candidate_v1.json: an edited candidate file is never switched on
CANDIDATE_CONFIG_SHA256 = "6a1dcc804e8a9166a6edeca289ff5e4d14861833a23947b829be796fe48a0554"
#: the stacked read's verdict, pinned in code (stacked_read.PREFIX, stacked_read.PROBE, reports/stacked_read_rule.md)
STACKED_VERDICT_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/stacked-read/verdict.json"
STACKED_VERDICT_KIND = "stacked-read-verdict"
STACKED_RULE_SHA256 = "0477f8878332c9a8463f628f47ed772c08321bab871a859131604295161ae351"
#: the stored verdict's SHA-256: the switch trusts only this exact object. It is the stacked read's verdict of 2026-12-23
#: (void false, levers F and V on the official base, adopted null, rc0_form "official": the stacked form failed the
#: declared wrist-speed floor), so the candidate never switches on: ``--config rc0-candidate`` falls back to the official
#: configuration with the meaning guard. A new verdict needs a new declared read and a new pin here.
STACKED_VERDICT_SHA256 = "875f615f89f34b7da3cc478f073f3a4f44b0a38a8152fc77d1508e06fede1080"
#: the canonical SHA-256 of configs/rc0/candidate_v2.json: an edited v2 file is never switched on
CANDIDATE_V2_CONFIG_SHA256 = "b142e5a446517d6e0359f2c2374f421d9546fa55536e18137cfe7c1c3b5d3772"
#: the timed vocabulary read's verdict, pinned in code (timed_vocab_read.PREFIX, reports/timed_vocab_rule.md)
TIMED_VERDICT_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/timed-vocab-read/verdict.json"
TIMED_VERDICT_KIND = "timed-vocab-read-verdict"
TIMED_RULE_SHA256 = "404022ca9a13fba58bbb5d20feda4a64ca557af7bad91ec4d248e99b1d1679fc"
#: the stored verdict's SHA-256 (2026-12-24: void false, adopted true, decision ["B+F+Vt", "B"], non-inferior and
#: superior), so candidate v2 switches on. A new verdict needs a new declared read and a new pin here.
TIMED_VERDICT_SHA256 = "09c0d858f26a6bd4b19ae29f4818468ad966333d3baf93d88f8f672ee790f1d8"
TIMED_DECISION = ("B+F+Vt", "B")
#: the read's plan (the verdict's ``plan_sha256``): its base, finger filter, gate v1, timing rule and "no NMM" are what
#: candidate v2 must equal
TIMED_PLAN_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/timed-vocab-read/inputs/plan.json"
TIMED_PLAN_SHA256 = "8073cf22f8749eeb5363ad11de4efa3efc13b220ad49c4e85752767c31c64668"
TIMED_RULE_NAME = "timed_vocabulary.timed_frames"
TIMED_MODULE = "signtranslator/generation/timed_vocabulary.py"
#: candidate v2's name: the base candidate v3 names (with its canonical SHA-256) and the form it falls back to
CANDIDATE_V2_NAME = "rc0-candidate-v2"
#: the canonical SHA-256 of configs/rc0/candidate_v3.json: an edited v3 file is never switched on
CANDIDATE_V3_CONFIG_SHA256 = "63d65aed95212cd40a7a31328cd4f51d518fe2236a3056fb2c2afc9c9ed3caf8"
#: the timing floor and cap read's verdict, pinned in code (timing_floor_cap_read.PREFIX, reports/timing_floor_cap_rule.md)
TSTAR_VERDICT_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/timing-floor-cap-read/verdict.json"
TSTAR_VERDICT_KIND = "timing-floor-cap-read-verdict"
TSTAR_RULE_SHA256 = "fcf1b18b2676d41db23f03d919ed7fe78fdc03d189b0c3d2130924cbd19b7b6a"
#: the stored verdict's SHA-256 (2026-12-25: void false, adopted true, decision ["B+F+Vt*", "B+F+Vt"], non-inferior, not
#: superior), so candidate v3 switches on (with the timed verdict). A new verdict needs a new declared read and a new pin here.
TSTAR_VERDICT_SHA256 = "2a86ab5669fe62e800573e7e5f936937a478f7bc496bfe5403c338b05a80ecfe"
TSTAR_DECISION = ("B+F+Vt*", "B+F+Vt")
#: the read's plan (the verdict's ``plan_sha256``): RC0 candidate v2 under the timed verdict, F, gate v1, T*'s constants, no NMM
TSTAR_PLAN_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/timing-floor-cap-read/inputs/plan.json"
TSTAR_PLAN_SHA256 = "e7ee4358a3b02f134b9515808280158c327e82b11008614b85ad26f13edf71eb"
TSTAR_RULE_NAME = "timing_floor_cap.star_frames"
TSTAR_MODULE = "signtranslator/generation/timing_floor_cap.py"
TSTAR_CONSTANTS = ("cap_ratio", "floor_fraction", "single_fraction", "core_margin")
#: candidate v3's name: the base candidate v4 names (with its canonical SHA-256) and the form it falls back to first
CANDIDATE_V3_NAME = "rc0-candidate-v3"
#: the canonical SHA-256 of configs/rc0/candidate_v4.json: an edited v4 file is never switched on
CANDIDATE_V4_CONFIG_SHA256 = "26539f4c7313dd884a51cdfa1827fa1a6d3466a38b7894e5cc3f20df31346b6b"
#: the meaning pack read's verdict, pinned in code (meaning_pack_read.PREFIX, reports/meaning_pack_rule.md)
MP_VERDICT_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/meaning-pack-read/verdict.json"
MP_VERDICT_KIND = "meaning-pack-read-verdict"
MP_RULE_SHA256 = "2d75c63009ca7e2050cb8cffe70e0e8dee8d4af023face6f51b2b380dc759c0e"
#: the stored verdict's SHA-256 (2026-12-26 17:31 UTC: void false, adopted true, decision ["R+P", "R"], components
#: ["modality"], base timing T*), so candidate v4 switches on (with candidate v3's two verdicts). A new verdict needs a new
#: declared read and a new pin here.
MP_VERDICT_SHA256 = "47a4347e0e225da94cdea6094e7b0da397f82574b9f4034ca6d532b0b8b6c1bf"
MP_DECISION = ("R+P", "R")
#: P's components (meaning_pack_read.P_COMPONENTS): the modality mapping only; the clock mapping and names stay off
MP_ON = ("modality",)
MP_OFF = ("clock", "names")
#: the outcome the verdict's ``outcome`` field must open with for P to join (the read's adoption sentence)
MP_OUTCOME = "R+P passes"
#: the read's plan (the verdict's ``plan_sha256``): RC0 candidate v2 at T*, F, gates v1 and v2, R+P = union targets + modality
MP_PLAN_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/meaning-pack-read/inputs/plan.json"
MP_PLAN_SHA256 = "e02173b3371efe02779804516ebb5f4d1530cf568bfc7f289993b9bbef8bf6ee"
MP_RULE_NAME = "meaning_pack.pack_selection"
MP_MODULE = "signtranslator/generation/meaning_pack.py"
MP_FORM = "R+P"
MP_BASE_TIMING = "tstar"
#: gate v2 (vocab_gate_v2.GATE_KEY): extends gate v1 with the fix target MUST; the union of both gates' targets is P's
MP_GATE_V2_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/vocab-gate-v2/gate.json"
MP_GATE_V2_SHA256 = "d607ff8d572000b40988e6ac3bd65d4ebd25b771a66e6ec9201f7718d4d3f35b"
MP_GATE_V2_KIND = "vocab-gate-v2"
#: the union's canonical SHA-256, as the read's plan records it (gates.union_fix_targets_sha256)
MP_UNION_SHA256 = "1c28a9ea66f86b2bee47581884462bf0ceadd65555bee6ca0119ae182dbe26aa"
#: the code R+P's words and frames come from, as the meaning pack read ran it: every repo file a fresh process loads while
#: candidate v4's plan path runs (``mpack_code_closure``: the mapping, the read's selection and timing, the T* read's timing,
#: the meaning trace, the NMM layer's openers, the proper-noun detector, the package's own imports), each file's SHA-256
#: at the read's declaring commit 9db0ac7, whose code digest is the verdict's (e3d44a64...). The list is
#: ``MP_CODE_PINS`` (177 files), itself pinned by SHA-256. Any difference switches candidate v4 off, visibly
#: (``mpack_switch``): an edited file could make plans the read never measured. A change needs a new declared read.
MP_CODE_PINS = ROOT / "configs" / "rc0" / "candidate_v4_code_pins.json"
MP_CODE_PINS_SHA256 = "5f0b763a1dae0a563f408a1c40990e578813c90b78134395cf7640d95dc78149"
MP_CODE_COMMIT = "9db0ac7"
#: where ``mpack_switch`` reads the pinned files (the repository)
MP_CODE_ROOT = ROOT
# ---- RC0 candidate v5: L, lever L for vocabulary misses (reports/lexical_miss_confirm_rule.md) ----------------------------------
#: the canonical SHA-256 of configs/rc0/candidate_v5.json
CANDIDATE_V5_CONFIG_SHA256 = "36b4009632ec1388dbc82d9d774515cdfb0f56caf0af589a21d5322e254578de"
CANDIDATE_V4_NAME = "rc0-candidate-v4"
#: the L-confirm read's stored verdict: key, kind, declared rule (reports/lexical_miss_confirm_rule.md, declared 2026-12-28 04:40
#: UTC); its SHA-256 is ``LC_VERDICT_SHA256`` above
LC_VERDICT_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/lexical-miss-confirm/verdict.json"
LC_VERDICT_KIND = "lexical-miss-confirm-verdict"
LC_RULE_SHA256 = "02ea51edd0a466cc857e69e76bd3ffe4b44f446478e8fcac23b8eaae7b019d4c"
LC_DECISION = ("R+P+L", "R+P")
#: the outcome a passing L-confirm verdict opens with (lexical_miss_confirm_read.verdict)
LC_OUTCOME = "R+P+L passes the confirmation"
#: the L-confirm read's plan (stored before any draw; 2,216 fresh OpenASL captions, base RC0 candidate v4 at T*)
LC_PLAN_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/lexical-miss-confirm/inputs/plan.json"
LC_PLAN_SHA256 = "8ef5c296982fbc7c428780181ee76c7e9d957595a506c4dac86dd41ec8632c98"
#: the first lexical-miss read's verdict (not adopted: W5's wrist floor), cited: it must be stored with these bytes
LC_FIRST_VERDICT_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/lexical-miss-read/verdict.json"
LC_FIRST_VERDICT_SHA256 = "ae79cc64573e9df9ad6f349d8d61b9eccfd0f1739c5077851795061dcae8f4ce"
LC_FIRST_VERDICT_KIND = "lexical-miss-read-verdict"
LC_FIRST_RULE_SHA256 = "e8e5545a1a98b7b1a471ddde86af56c1a26b637dbb96de0deebd399a9fcb0527"
LC_RULE_NAME = "lexical_miss.map_misses"
LC_MODULE = "signtranslator/generation/lexical_miss.py"
LC_FORM = "R+P+L"
LC_TARGETS = "any"                    # L maps to any official entry (lexical_miss_read.SELECTION["R+P+L"])
LC_BASE_TIMING = "tstar"
LC_CONCEPT_FILE = "signtranslator/generation/concept_map_v2.json"
LC_CONCEPT_SHA256 = "15e91012809eb3cb283424a09c89d414a66170a49ea1c1fccf858a5bf3bc823d"
LC_CONCEPT_TAG = "v2.1"
#: ``lexical_miss.IRREGULAR``'s canonical SHA-256, as the L-confirm plan's rule constants record it
LC_IRREGULAR_SHA256 = "e2b4ebb873d4238a51f84e00d31983c09b7d8b8915c9c14f068383aefb3c90a8"
#: lever L as frozen at 7558cbb (``lexical_miss_confirm_read.FROZEN``; the read's plan records it in its rule constants): each
#: file's SHA-256. ``LC_CODE_PINS`` pins the same bytes (a test holds them equal)
LC_FROZEN = {"signtranslator/generation/lexical_miss.py": "5c05d8ec2f16d7076575e997f608b35c824e28cb775b7a769273a699bdad360c",
             "signtranslator/generation/concept_map_v2.json": "15e91012809eb3cb283424a09c89d414a66170a49ea1c1fccf858a5bf3bc823d",
             "signtranslator/generation/compositional.py": "d72bf32423810ceec41893a9de19c2662ce330b70e5aa5be4489b7043613ea7b",
             "signtranslator/generation/vocabulary_expansion.py": "80151c32b32cb3a67c739e70d9bcde599959870765fc64f269fae8dd0203684d",
             "signtranslator/planning/meaning_trace.py": "6ac1a7e187b743740754fde02e02ece1101775932e4cfd36a571e070f54437bd",
             "signtranslator/planning/proper_nouns.py": "7b78b57fbe7b629352d0aea0c4a316811a9ce061daf1dc8d88de1414ac342a57",
             "signtranslator/generation/meaning_pack.py": "7a2e0db4b7d0182a2bca4b782b07d0ed33d778f897d8079dfdd007ef3cad1162"}
#: the L-confirm read's code digest (its started markers), the code of its declaring commit c5bf8d6
LC_CODE_DIGEST = "3182cf73da7dd00cb070120654955b57c67dafef10b370b691103c57bdade77e"
#: the code R+P+L's words and frames come from, as the L-confirm read ran it: every repo file a fresh process loads while
#: candidate v5's plan path runs (``lmiss_code_closure``), each file's SHA-256 at the read's declaring commit c5bf8d6 (code digest
#: ``LC_CODE_DIGEST``); the list itself pinned by SHA-256. Any difference switches candidate v5 off, visibly (``lmiss_switch``).
LC_CODE_PINS = ROOT / "configs" / "rc0" / "candidate_v5_code_pins.json"
LC_CODE_PINS_SHA256 = "00158c53f0bca781b3372497887b39f030e25d9050dbad63e0ea1aaee2f112e8"
LC_CODE_COMMIT = "c5bf8d6"
LC_CODE_ROOT = ROOT
#: ---- candidate v6 (FL0.1) pins: the wrist freeze read's stage-B verdict, its declared rule and the freeze's code ------------------
CANDIDATE_V5_NAME = "rc0-candidate-v5"
CANDIDATE_V6_NAME = "rc0-candidate-v6"
#: the canonical SHA-256 of configs/rc0/candidate_v6.json (an edited candidate v6 is refused by its alias)
CANDIDATE_V6_CONFIG_SHA256 = "bd657e748da84f332b4fe8f76517fd1703ab6a17fcfb60dbbda36f716a79840d"
WF_VERDICT_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/wrist-freeze-read/stage-b/verdict.json"
WF_VERDICT_KIND = "wrist-freeze-read-stage-b-verdict"
WF_RULE_NAME = "reports/wrist_freeze_rule.md"
WF_DECISION = ("R+P+L+FL0.1", "R+P+L")
WF_OUTCOME = "FL0.1 passes"
WF_VARIANT = {"freeze": {"left": 0.1}}
WF_MODULE = "signtranslator.generation.wrist_composition"
WF_ENGINE = "scripts/wrist_comp/engine.py"
#: the code FL0.1's composition runs (the freeze, the engine and what they call beyond candidate v5's pins), each file's SHA-256; the list
#: itself pinned by SHA-256. Any difference switches candidate v6 off (``wfreeze_switch``).
WF_CODE_PINS = ROOT / "configs" / "rc0" / "candidate_v6_code_pins.json"
WF_CODE_PINS_SHA256 = "b2746830984b3820fc2012b1352ec6c0bd56328fd41830aeda6e73ccc440256d"   # rewritten only if a pinned file changes
WF_CODE_ROOT = ROOT
#: ---- candidate v7b (N1) pins: the grammar read's verdict, its declared rule and N1's code -----------------------------------------
CANDIDATE_V7B_NAME = "rc0-candidate-v7b"
#: the canonical SHA-256 of configs/rc0/candidate_v7b.json (an edited candidate v7b is refused by its alias)
CANDIDATE_V7B_CONFIG_SHA256 = "d0d13ff0ca55b359a4392b1fe146708fbe602c51b1c1a15e84b00139e427c4b0"
GR_VERDICT_KEY = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/grammar-read/verdict.json"
GR_VERDICT_KIND = "grammar-read-verdict"
GR_RULE_NAME = "reports/grammar_read_rule.md"
GR_LEVER = "n1"
NEGNMM_MODULE = "signtranslator.grammar.negation_nmm"
NEGNMM_VERSION = "negation-nmm-n1-v1"
#: N1's code (the lever and the pinned NMM layer it calls), each file's SHA-256; the list itself pinned by SHA-256. Any difference
#: switches candidate v7b off (``negnmm_switch``).
GR_CODE_PINS = ROOT / "configs" / "rc0" / "candidate_v7b_code_pins.json"
GR_CODE_PINS_SHA256 = "d7eef9f94279a32778bdf216f382a0cbedcb69ac778d53484560a277c196a7ff"
GR_CODE_ROOT = ROOT
#: the stores the switch may read the verdict from (``--store``): R2 only, never a local directory or a cached copy
SWITCH_STORES = ("r2",)
CONSENSUS_BODY = (0, 1, 2, 3, 4, 5, 6, 27)                     # scripts/phase3/lever23.py: arm chain, each hand's wrist point
CONSENSUS_HANDS = tuple(range(7, 27)) + tuple(range(28, 48))   # its 40 hand-local points


# ---- configuration -------------------------------------------------------------------------------------------------

def canonical_sha256(payload) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _sha(text) -> bool:
    return isinstance(text, str) and len(text) == 64 and all(c in "0123456789abcdef" for c in text)


def _cache_list(name, caches) -> list[str]:
    errors = []
    if not isinstance(caches, list) or not caches:
        return [f"{name}: a non-empty list of {{key, sha256}}"]
    for k, c in enumerate(caches):
        if not isinstance(c, dict) or set(c) != {"key", "sha256"} or not isinstance(c["key"], str) or not _sha(c["sha256"]):
            errors.append(f"{name}[{k}]: needs exactly key and a 64-hex sha256")
    return errors


def _pin(name, d, fields) -> list[str]:
    """``d`` must hold exactly ``fields`` (name -> "key", "sha" (64 hex), "sha1" (a 40-hex commit), "text", "bool"; any
    other kind is checked by the caller), and nothing else."""
    if not isinstance(d, dict) or set(d) != set(fields):
        return [f"{name}: exactly {sorted(fields)}"]
    want = dict(sha="64 hex", sha1="a 40-hex commit", bool="a boolean", key="a non-empty string", text="a non-empty string")
    bad = [k for k, kind in fields.items()
           if (kind == "sha" and not _sha(d[k]))
           or (kind == "sha1" and not (isinstance(d[k], str) and len(d[k]) == 40 and all(x in "0123456789abcdef" for x in d[k])))
           or (kind in ("key", "text") and not (isinstance(d[k], str) and d[k]))
           or (kind == "bool" and not isinstance(d[k], bool))]
    return [f"{name}.{k}: {want[fields[k]]}" for k in bad]


def component_errors(c: dict) -> list[str]:
    """Problems with the optional components (``ALL_COMPONENTS``): each names its provenance (a stored verdict's key and
    SHA-256, or a module version); the official configuration has none of them."""
    errors = []
    present = [k for k in ALL_COMPONENTS if k in c]
    if present and c.get("status") != "candidate":
        errors.append(f"{present}: components run only in a configuration whose status is candidate")
    if "finger_filter" in c:
        f = c["finger_filter"]
        if not isinstance(f, dict) or set(f) != {"hz", "order", "verdict"}:
            errors.append("finger_filter: exactly hz, order and verdict")
        else:
            v = f["verdict"]
            errors += _pin("finger_filter.verdict", v, dict(key="key", sha256="sha", kind="text", declared_rule_sha256="sha",
                                                            adopted="text", base_arm="text"))
            if isinstance(v, dict) and FINGER_FILTERS.get(v.get("adopted")) != (f["hz"], f["order"]):
                errors.append(f"finger_filter: hz and order must be the adopted filter's {FINGER_FILTERS}")
    if "vocabulary_gate" in c:
        g = c["vocabulary_gate"]
        errors += _pin("vocabulary_gate", g, dict(key="key", sha256="sha", kind="text", admitted_sha256="sha", options="opts"))
        o = g.get("options") if isinstance(g, dict) else None
        if o != dict(contractions=True, digits=True, gated_words=True, spelling=False):
            errors.append("vocabulary_gate.options: V's parts go together (reports/stacked_read_rule.md section 2): "
                          "contractions, digits and gated_words true; spelling false (this entry point does not "
                          "fingerspell, and the gate refused spelling)")
    if "meaning_guard" in c:
        errors += _pin("meaning_guard", c["meaning_guard"], dict(on="bool", version="text", module="text", merged="sha1"))
    if "nmm" in c:
        errors += _pin("nmm", c["nmm"], dict(on="bool", version="text", parameters_sha256="sha", module="text", report="text"))
    if "timing_floor_cap" in c:
        if is_timed(c):
            errors += tstar_component_errors(c)
        else:
            errors.append("timing_floor_cap replaces V_t's timing: it needs the timed vocabulary read's form and switch "
                          f"(switch.kind {TIMED_VERDICT_KIND})")
    if "wrist_freeze" in c:
        errors += wfreeze_component_errors(c) if "lexical_miss" in c else ["wrist_freeze is built on candidate v5: it needs lexical_miss"]
    if "negation_nmm" in c:
        errors += negnmm_component_errors(c) if "wrist_freeze" in c else ["negation_nmm is built on candidate v6: it needs wrist_freeze"]
        if "nmm" in c:
            errors.append("negation_nmm and nmm both draw the negation headshake: one at most")
    if "meaning_pack" in c:
        if is_tstar(c):
            errors += mpack_component_errors(c)
        else:
            errors.append("meaning_pack joins candidate v3's form: it needs the timing floor and cap (timing_floor_cap) and "
                          f"the timed vocabulary read's switch (switch.kind {TIMED_VERDICT_KIND})")
    if "lexical_miss" in c:
        if is_mpack(c):
            errors += lmiss_component_errors(c)
        else:
            errors.append("lexical_miss joins candidate v4's form: it needs the meaning pack (meaning_pack) on candidate v3's form")
    if is_timed(c):
        return errors + timed_component_errors(c)
    if "timed_vocabulary" in c:
        errors.append("timed_vocabulary is the timed vocabulary read's lever: it needs that read's switch "
                      f"(switch.kind {TIMED_VERDICT_KIND})")
    if "switch" in c:
        s = c["switch"]
        errors += _pin("switch", s, dict(verdict_key="key", kind="text", declared_rule_sha256="sha", base="text",
                                         requires_levers="levers"))
        levers = s.get("requires_levers") if isinstance(s, dict) else None
        if not (isinstance(levers, list) and levers and set(levers) <= set(LEVER_COMPONENT)
                and levers == [x for x in CANDIDATE_LEVERS if x in levers]):
            errors.append(f"switch.requires_levers: a non-empty list of {sorted(LEVER_COMPONENT)} in the stacked read's order")
        else:
            missing = [LEVER_COMPONENT[x] for x in levers if LEVER_COMPONENT[x] not in c]
            extra = [LEVER_COMPONENT[x] for x in LEVER_COMPONENT if x not in levers and LEVER_COMPONENT[x] in c]
            if missing or extra:
                errors.append(f"switch.requires_levers must name exactly the configuration's lever components "
                              f"(missing {missing}, unswitched {extra})")
        if c.get("draw_consensus") is not None:
            errors.append("switch: draw consensus (C) is not a lever this switch can name")
        if isinstance(s, dict) and s.get("base") != "official":
            errors.append("switch.base: official (W5 adopted no variant: the stacked read's base is the official form)")
        f = c.get("finger_filter")
        if isinstance(f, dict) and isinstance(f.get("verdict"), dict) and f["verdict"].get("base_arm") != (s.get("base") if isinstance(s, dict) else None):
            errors.append("finger_filter.verdict.base_arm must be the switch's base")
    elif "finger_filter" in c or "vocabulary_gate" in c:
        errors.append("finger_filter and vocabulary_gate are levers of the stacked read: they need a switch")
    return errors


def is_timed(c) -> bool:
    """A configuration switched by the timed vocabulary read (candidate v2), not by the stacked read (candidate v1)."""
    return isinstance(c, dict) and isinstance(c.get("switch"), dict) and c["switch"].get("kind") == TIMED_VERDICT_KIND


def timed_component_errors(c: dict) -> list[str]:
    """Candidate v2's components: the timed read's form B+F+Vt on the official base, i.e. exactly F (``finger_filter``),
    V's words (``vocabulary_gate``) and their timing (``timed_vocabulary``), with the meaning guard allowed (it reads the
    plan only) and no NMM layer or draw consensus (the read's plan has neither). Its switch names the read's verdict and
    its decision."""
    errors = []
    s = c["switch"]
    errors += _pin("switch", s, dict(verdict_key="key", kind="text", declared_rule_sha256="sha", base="text",
                                     decision="decision"))
    if s.get("decision") != list(TIMED_DECISION):
        errors.append(f"switch.decision: {list(TIMED_DECISION)} (the timed read's decision arm against the official form)")
    if s.get("base") != "official":
        errors.append("switch.base: official (the timed read's base is the official form)")
    missing = [k for k in ("finger_filter", "vocabulary_gate", "timed_vocabulary") if k not in c]
    if missing:
        errors.append(f"the timed read's form B+F+Vt is F, V's words and their timing together (missing {missing})")
    if "nmm" in c:
        errors.append("nmm: the timed read's form has no NMM layer (its plan: nmm false); --nmm stays an opt-in flag")
    if c.get("draw_consensus") is not None:
        errors.append("switch: draw consensus is not part of the timed read's form")
    t = c.get("timed_vocabulary")
    if t is not None:
        if not isinstance(t, dict) or set(t) != {"rule", "module", "empty_density", "read_plan"}:
            errors.append("timed_vocabulary: exactly rule, module, empty_density and read_plan")
        else:
            if t["rule"] != TIMED_RULE_NAME or t["module"] != TIMED_MODULE:
                errors.append(f"timed_vocabulary: rule {TIMED_RULE_NAME} in {TIMED_MODULE}")
            d = t["empty_density"]
            if not isinstance(d, (int, float)) or isinstance(d, bool) or not math.isfinite(d) or d <= 0:
                errors.append("timed_vocabulary.empty_density: a positive finite number (entries per second)")
            errors += _pin("timed_vocabulary.read_plan", t["read_plan"], dict(key="key", sha256="sha"))
    f = c.get("finger_filter")
    if isinstance(f, dict) and isinstance(f.get("verdict"), dict) and f["verdict"].get("base_arm") != s.get("base"):
        errors.append("finger_filter.verdict.base_arm must be the switch's base")
    return errors


def is_tstar(c) -> bool:
    """Candidate v3: candidate v2's timed form with T* (``timing_floor_cap``), switched by both verdicts."""
    return is_timed(c) and "timing_floor_cap" in c


def tstar_component_errors(c: dict) -> list[str]:
    """Candidate v3's T* component: the rule and module, its constants, the candidate it is built on (candidate v2, by
    name and canonical SHA-256), the timing floor and cap read's plan and its verdict (key, SHA-256, kind, declared rule,
    decision ``TSTAR_DECISION``)."""
    t = c["timing_floor_cap"]
    keys = {"rule", "module", "constants", "base_candidate", "read_plan", "verdict"}
    if not isinstance(t, dict) or set(t) != keys:
        return [f"timing_floor_cap: exactly {sorted(keys)}"]
    errors = []
    if t["rule"] != TSTAR_RULE_NAME or t["module"] != TSTAR_MODULE:
        errors.append(f"timing_floor_cap: rule {TSTAR_RULE_NAME} in {TSTAR_MODULE}")
    k = t["constants"]
    if not isinstance(k, dict) or set(k) != set(TSTAR_CONSTANTS) or not all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0 for x in k.values()):
        errors.append(f"timing_floor_cap.constants: exactly {list(TSTAR_CONSTANTS)}, positive finite numbers")
    errors += _pin("timing_floor_cap.base_candidate", t["base_candidate"], dict(name="text", sha256="sha"))
    errors += _pin("timing_floor_cap.read_plan", t["read_plan"], dict(key="key", sha256="sha"))
    errors += _pin("timing_floor_cap.verdict", t["verdict"], dict(key="key", sha256="sha", kind="text",
                                                                  declared_rule_sha256="sha", decision="decision"))
    if isinstance(t["verdict"], dict) and t["verdict"].get("decision") != list(TSTAR_DECISION):
        errors.append(f"timing_floor_cap.verdict.decision: {list(TSTAR_DECISION)} (T* against RC0 candidate v2's V_t)")
    return errors


def tstar_code_errors(c: dict) -> list[str]:
    """Candidate v3's T* pins against the code here: the constants are ``timing_floor_cap``'s (and its core margin the
    composition's), the verdict and plan are the ones pinned in code (``TSTAR_*``), and the base candidate is candidate v2
    as pinned (``CANDIDATE_V2_CONFIG_SHA256``)."""
    from signtranslator.generation import timing_floor_cap as TFL
    t, errors = c["timing_floor_cap"], []
    here = dict(cap_ratio=TFL.CAP_RATIO, floor_fraction=TFL.FLOOR_FRACTION, single_fraction=TFL.SINGLE_FRACTION,
                core_margin=TFL.CORE_MARGIN)
    if t["constants"] != here:
        errors.append(f"timing_floor_cap.constants {t['constants']}: the code here is {here}")
    if float(c["composition"]["core_margin"]) != TFL.CORE_MARGIN:
        errors.append("timing_floor_cap: T*'s core margin is not the composition's")
    v = t["verdict"]
    want = dict(key=TSTAR_VERDICT_KEY, sha256=TSTAR_VERDICT_SHA256, kind=TSTAR_VERDICT_KIND,
                declared_rule_sha256=TSTAR_RULE_SHA256, decision=list(TSTAR_DECISION))
    wrong = sorted(k for k, x in want.items() if v.get(k) != x)
    if wrong:
        errors.append(f"timing_floor_cap.verdict: {wrong} differ from the timing floor and cap verdict pinned in code (TSTAR_*)")
    if t["read_plan"] != dict(key=TSTAR_PLAN_KEY, sha256=TSTAR_PLAN_SHA256):
        errors.append("timing_floor_cap.read_plan: not the timing floor and cap read's plan pinned in code (TSTAR_PLAN_*)")
    if t["base_candidate"] != dict(name=CANDIDATE_V2_NAME, sha256=CANDIDATE_V2_CONFIG_SHA256):
        errors.append("timing_floor_cap.base_candidate: not candidate v2 as pinned in code (CANDIDATE_V2_CONFIG_SHA256)")
    return errors


#: the fields a candidate v3 may differ from candidate v2 in
TSTAR_OWN_FIELDS = ("name", "description", "sources", "timing_floor_cap")


def tstar_base_errors(c: dict) -> list[str]:
    """Candidate v3 is candidate v2 plus T*: every other field must equal the pinned candidate v2's (``CANDIDATE_V2``,
    itself checked against ``CANDIDATE_V2_CONFIG_SHA256``). Candidate v4 is checked against candidate v3 instead
    (``mpack_base_errors``), which is itself checked here when it loads."""
    if "timing_floor_cap" not in c or "meaning_pack" in c:
        return []
    v2 = json.loads(Path(CANDIDATE_V2).read_text())
    if canonical_sha256(v2) != CANDIDATE_V2_CONFIG_SHA256 or v2.get("name") != CANDIDATE_V2_NAME:
        return [f"{CANDIDATE_V2} is not the pinned candidate v2 (CANDIDATE_V2_CONFIG_SHA256): candidate v3 has no base"]
    differ = sorted(k for k in set(c) | set(v2) if k not in TSTAR_OWN_FIELDS and c.get(k) != v2.get(k))
    return [f"candidate v3 must be candidate v2 plus T* only: {differ} differ from {CANDIDATE_V2}"] if differ else []


# ---- candidate v4: P, the meaning pack's modality mapping, on candidate v3 -----------------------------------------------

def is_mpack(c) -> bool:
    """Candidate v4: candidate v3's form (``is_tstar``) with P (``meaning_pack``), switched by three verdicts."""
    return is_tstar(c) and "meaning_pack" in c


MPACK_KEYS = {"rule", "module", "form", "components", "off", "base_timing", "fix_targets", "base_candidate", "read_plan",
              "verdict"}


def mpack_component_errors(c: dict) -> list[str]:
    """Candidate v4's P component: the function and module, the read's form, the components on (``MP_ON``) and off
    (``MP_OFF``), the base timing, gate v2 and the union of both gates' fix targets, the candidate it is built on (candidate
    v3, by name and canonical SHA-256), the meaning pack read's plan and its verdict (key, SHA-256, kind, declared rule,
    decision ``MP_DECISION``)."""
    m = c["meaning_pack"]
    if not isinstance(m, dict) or set(m) != MPACK_KEYS:
        return [f"meaning_pack: exactly {sorted(MPACK_KEYS)}"]
    errors = []
    if m["rule"] != MP_RULE_NAME or m["module"] != MP_MODULE:
        errors.append(f"meaning_pack: rule {MP_RULE_NAME} in {MP_MODULE}")
    if m["form"] != MP_FORM:
        errors.append(f"meaning_pack.form: {MP_FORM} (the read's decision arm)")
    if m["components"] != list(MP_ON) or m["off"] != list(MP_OFF):
        errors.append(f"meaning_pack: components {list(MP_ON)} on, {list(MP_OFF)} off (C and S were report only)")
    if m["base_timing"] != MP_BASE_TIMING:
        errors.append(f"meaning_pack.base_timing: {MP_BASE_TIMING} (the read's base timing, candidate v3's T*)")
    f = m["fix_targets"]
    if not isinstance(f, dict) or set(f) != {"gate_v2", "union_sha256"}:
        errors.append("meaning_pack.fix_targets: exactly gate_v2 and union_sha256")
    else:
        errors += _pin("meaning_pack.fix_targets.gate_v2", f["gate_v2"], dict(key="key", sha256="sha", kind="text"))
        if not _sha(f["union_sha256"]):
            errors.append("meaning_pack.fix_targets.union_sha256: 64 hex")
    errors += _pin("meaning_pack.base_candidate", m["base_candidate"], dict(name="text", sha256="sha"))
    errors += _pin("meaning_pack.read_plan", m["read_plan"], dict(key="key", sha256="sha"))
    errors += _pin("meaning_pack.verdict", m["verdict"], dict(key="key", sha256="sha", kind="text",
                                                              declared_rule_sha256="sha", decision="decision"))
    if isinstance(m["verdict"], dict) and m["verdict"].get("decision") != list(MP_DECISION):
        errors.append(f"meaning_pack.verdict.decision: {list(MP_DECISION)} (R+P against the base R)")
    return errors


def mpack_code_errors(c: dict) -> list[str]:
    """Candidate v4's P pins against the code here: the verdict, the plan and gate v2 are the ones pinned in code
    (``MP_*``), and the base candidate is candidate v3 as pinned (``CANDIDATE_V3_CONFIG_SHA256``). Nothing of the meaning
    pack is imported here: its code is checked as bytes (``mpack_code_misses``) when the switch is read, so a broken file
    switches candidate v4 off instead of stopping the run (tests hold ``MP_ON`` and ``MP_OFF`` to the module's components)."""
    m, errors = c["meaning_pack"], []
    v = m["verdict"]
    want = dict(key=MP_VERDICT_KEY, sha256=MP_VERDICT_SHA256, kind=MP_VERDICT_KIND, declared_rule_sha256=MP_RULE_SHA256,
                decision=list(MP_DECISION))
    wrong = sorted(k for k, x in want.items() if v.get(k) != x)
    if wrong:
        errors.append(f"meaning_pack.verdict: {wrong} differ from the meaning pack verdict pinned in code (MP_VERDICT_*)")
    if m["read_plan"] != dict(key=MP_PLAN_KEY, sha256=MP_PLAN_SHA256):
        errors.append("meaning_pack.read_plan: not the meaning pack read's plan pinned in code (MP_PLAN_*)")
    if m["fix_targets"] != dict(gate_v2=dict(key=MP_GATE_V2_KEY, sha256=MP_GATE_V2_SHA256, kind=MP_GATE_V2_KIND),
                                union_sha256=MP_UNION_SHA256):
        errors.append("meaning_pack.fix_targets: not gate v2 and the union pinned in code (MP_GATE_V2_*, MP_UNION_SHA256)")
    if m["base_candidate"] != dict(name=CANDIDATE_V3_NAME, sha256=CANDIDATE_V3_CONFIG_SHA256):
        errors.append("meaning_pack.base_candidate: not candidate v3 as pinned in code (CANDIDATE_V3_CONFIG_SHA256)")
    return errors


#: the fields a candidate v4 may differ from candidate v3 in
MPACK_OWN_FIELDS = ("name", "description", "sources", "meaning_pack")


def mpack_base_errors(c: dict) -> list[str]:
    """Candidate v4 is candidate v3 plus P: every other field must equal the pinned candidate v3's (``CANDIDATE_V3``, itself
    checked against ``CANDIDATE_V3_CONFIG_SHA256``, and v3 against candidate v2 by ``tstar_base_errors``)."""
    if "meaning_pack" not in c or "lexical_miss" in c:      # candidate v5 is checked against candidate v4 (lmiss_base_errors)
        return []
    v3 = json.loads(Path(CANDIDATE_V3).read_text())
    if canonical_sha256(v3) != CANDIDATE_V3_CONFIG_SHA256 or v3.get("name") != CANDIDATE_V3_NAME:
        return [f"{CANDIDATE_V3} is not the pinned candidate v3 (CANDIDATE_V3_CONFIG_SHA256): candidate v4 has no base"]
    differ = sorted(k for k in set(c) | set(v3) if k not in MPACK_OWN_FIELDS and c.get(k) != v3.get(k))
    return [f"candidate v4 must be candidate v3 plus P only: {differ} differ from {CANDIDATE_V3}"] if differ else []


# ---- candidate v5: L, lever L for vocabulary misses, on candidate v4 --------------------------------------------------------

def is_lmiss(c) -> bool:
    """Candidate v5: candidate v4's form (``is_mpack``) with L (``lexical_miss``), switched by four verdicts."""
    return is_mpack(c) and "lexical_miss" in c


LMISS_KEYS = {"rule", "module", "form", "targets", "base_timing", "concept_map", "irregular_sha256", "base_candidate", "read_plan",
              "verdict", "first_read"}


def lmiss_component_errors(c: dict) -> list[str]:
    """Candidate v5's L component: the function and module, the read's form and L's targets, the base timing, the concept map
    (file, SHA-256, tag) and the irregular table's hash, the candidate it is built on (candidate v4, by name and canonical
    SHA-256), the L-confirm read's plan, its verdict (key, kind, declared rule, decision ``LC_DECISION``; its SHA-256 is pinned
    in code only, ``LC_VERDICT_SHA256``) and the first lexical-miss read's verdict it cites."""
    m = c["lexical_miss"]
    if not isinstance(m, dict) or set(m) != LMISS_KEYS:
        return [f"lexical_miss: exactly {sorted(LMISS_KEYS)}"]
    errors = []
    if m["rule"] != LC_RULE_NAME or m["module"] != LC_MODULE:
        errors.append(f"lexical_miss: rule {LC_RULE_NAME} in {LC_MODULE}")
    if m["form"] != LC_FORM or m["targets"] != LC_TARGETS:
        errors.append(f"lexical_miss: form {LC_FORM} with targets {LC_TARGETS!r} (the read's decision arm: any official entry)")
    if m["base_timing"] != LC_BASE_TIMING:
        errors.append(f"lexical_miss.base_timing: {LC_BASE_TIMING} (candidate v4's T*)")
    errors += _pin("lexical_miss.concept_map", m["concept_map"], dict(file="key", sha256="sha", tag="text"))
    if not _sha(m["irregular_sha256"]):
        errors.append("lexical_miss.irregular_sha256: 64 hex")
    errors += _pin("lexical_miss.base_candidate", m["base_candidate"], dict(name="text", sha256="sha"))
    errors += _pin("lexical_miss.read_plan", m["read_plan"], dict(key="key", sha256="sha"))
    errors += _pin("lexical_miss.verdict", m["verdict"], dict(key="key", kind="text", declared_rule_sha256="sha",
                                                              decision="decision"))
    if isinstance(m["verdict"], dict) and m["verdict"].get("decision") != list(LC_DECISION):
        errors.append(f"lexical_miss.verdict.decision: {list(LC_DECISION)} (R+P+L against candidate v4's R+P)")
    errors += _pin("lexical_miss.first_read", m["first_read"], dict(key="key", sha256="sha", kind="text",
                                                                    declared_rule_sha256="sha"))
    return errors


def lmiss_code_errors(c: dict) -> list[str]:
    """Candidate v5's L pins against the code here: the verdict, the first read's verdict and the plan are the ones pinned in
    code (``LC_*``), the concept map and irregular table are the frozen ones, and the base candidate is candidate v4 as pinned
    (``CANDIDATE_V4_CONFIG_SHA256``). Nothing of L is imported here: its code is checked as bytes (``lmiss_code_misses``) when
    the switch is read."""
    m, errors = c["lexical_miss"], []
    want = dict(key=LC_VERDICT_KEY, kind=LC_VERDICT_KIND, declared_rule_sha256=LC_RULE_SHA256, decision=list(LC_DECISION))
    wrong = sorted(k for k, x in want.items() if m["verdict"].get(k) != x)
    if wrong:
        errors.append(f"lexical_miss.verdict: {wrong} differ from the L-confirm verdict pinned in code (LC_VERDICT_*)")
    if m["first_read"] != dict(key=LC_FIRST_VERDICT_KEY, sha256=LC_FIRST_VERDICT_SHA256, kind=LC_FIRST_VERDICT_KIND,
                               declared_rule_sha256=LC_FIRST_RULE_SHA256):
        errors.append("lexical_miss.first_read: not the lexical-miss read's verdict pinned in code (LC_FIRST_*)")
    if m["read_plan"] != dict(key=LC_PLAN_KEY, sha256=LC_PLAN_SHA256):
        errors.append("lexical_miss.read_plan: not the L-confirm read's plan pinned in code (LC_PLAN_*)")
    if m["concept_map"] != dict(file=LC_CONCEPT_FILE, sha256=LC_CONCEPT_SHA256, tag=LC_CONCEPT_TAG) \
            or m["irregular_sha256"] != LC_IRREGULAR_SHA256:
        errors.append("lexical_miss: the concept map or irregular table is not lever L as frozen (LC_CONCEPT_*, LC_IRREGULAR_SHA256)")
    if m["base_candidate"] != dict(name=CANDIDATE_V4_NAME, sha256=CANDIDATE_V4_CONFIG_SHA256):
        errors.append("lexical_miss.base_candidate: not candidate v4 as pinned in code (CANDIDATE_V4_CONFIG_SHA256)")
    return errors


#: the fields a candidate v5 may differ from candidate v4 in
LMISS_OWN_FIELDS = ("name", "description", "sources", "lexical_miss")


def lmiss_base_errors(c: dict) -> list[str]:
    """Candidate v5 is candidate v4 plus L: every other field must equal the pinned candidate v4's (``CANDIDATE_V4``, itself
    checked against ``CANDIDATE_V4_CONFIG_SHA256``, and v4 against v3 by ``mpack_base_errors``)."""
    if "lexical_miss" not in c or "wrist_freeze" in c:     # candidate v6 is checked against candidate v5 (wfreeze_base_errors)
        return []
    v4 = json.loads(Path(CANDIDATE_V4).read_text())
    if canonical_sha256(v4) != CANDIDATE_V4_CONFIG_SHA256 or v4.get("name") != CANDIDATE_V4_NAME:
        return [f"{CANDIDATE_V4} is not the pinned candidate v4 (CANDIDATE_V4_CONFIG_SHA256): candidate v5 has no base"]
    differ = sorted(k for k in set(c) | set(v4) if k not in LMISS_OWN_FIELDS and c.get(k) != v4.get(k))
    return [f"candidate v5 must be candidate v4 plus L only: {differ} differ from {CANDIDATE_V4}"] if differ else []


# ---- candidate v6: FL0.1, the left-margin freeze, on candidate v5 ------------------------------------------------------------------

def is_wfreeze(c) -> bool:
    """Candidate v6: candidate v5 (``is_lmiss``) with FL0.1 (``wrist_freeze``), switched by five verdicts."""
    return is_lmiss(c) and "wrist_freeze" in c


WFREEZE_KEYS = {"rule", "module", "engine", "variant", "base_candidate", "verdict"}


def wfreeze_component_errors(c: dict) -> list[str]:
    """Candidate v6's FL0.1 component: the rule, the module and the engine, the variant, the candidate it is built on (candidate v5, by
    name and canonical SHA-256) and the stage-B verdict (key, kind, decision; its SHA-256 and the declared rule's are pinned in code
    only, ``WF_VERDICT_SHA256`` and ``WF_RULE_SHA256``)."""
    m = c["wrist_freeze"]
    if not isinstance(m, dict) or set(m) != WFREEZE_KEYS:
        return [f"wrist_freeze: exactly {sorted(WFREEZE_KEYS)}"]
    errors = []
    if m["rule"] != WF_RULE_NAME or m["module"] != WF_MODULE or m["engine"] != WF_ENGINE:
        errors.append(f"wrist_freeze: rule {WF_RULE_NAME}, module {WF_MODULE}, engine {WF_ENGINE}")
    if m["variant"] != WF_VARIANT:
        errors.append(f"wrist_freeze.variant: {WF_VARIANT} (FL0.1)")
    errors += _pin("wrist_freeze.base_candidate", m["base_candidate"], dict(name="text", sha256="sha"))
    errors += _pin("wrist_freeze.verdict", m["verdict"], dict(key="key", kind="text", decision="decision"))
    if isinstance(m["verdict"], dict) and m["verdict"].get("decision") != list(WF_DECISION):
        errors.append(f"wrist_freeze.verdict.decision: {list(WF_DECISION)}")
    return errors


def wfreeze_code_errors(c: dict) -> list[str]:
    """Candidate v6's pins against the code here: the verdict named is the one pinned in code (``WF_VERDICT_*``) and the base candidate
    is candidate v5 as pinned (``CANDIDATE_V5_CONFIG_SHA256``)."""
    m, errors = c["wrist_freeze"], []
    if (m["verdict"].get("key"), m["verdict"].get("kind")) != (WF_VERDICT_KEY, WF_VERDICT_KIND):
        errors.append("wrist_freeze.verdict: not the stage-B verdict pinned in code (WF_VERDICT_KEY, WF_VERDICT_KIND)")
    if m["base_candidate"] != dict(name=CANDIDATE_V5_NAME, sha256=CANDIDATE_V5_CONFIG_SHA256):
        errors.append("wrist_freeze.base_candidate: not candidate v5 as pinned in code (CANDIDATE_V5_CONFIG_SHA256)")
    return errors


#: the fields a candidate v6 may differ from candidate v5 in
WFREEZE_OWN_FIELDS = ("name", "description", "sources", "wrist_freeze")


def wfreeze_base_errors(c: dict) -> list[str]:
    """Candidate v6 is candidate v5 plus FL0.1: every other field must equal the pinned candidate v5's (``CANDIDATE_V5``, itself checked
    against ``CANDIDATE_V5_CONFIG_SHA256``, and v5 against v4 by ``lmiss_base_errors``)."""
    if "wrist_freeze" not in c or "negation_nmm" in c:     # candidate v7b is checked against candidate v6 (negnmm_base_errors)
        return []
    v5 = json.loads(Path(CANDIDATE_V5).read_text())
    if canonical_sha256(v5) != CANDIDATE_V5_CONFIG_SHA256 or v5.get("name") != CANDIDATE_V5_NAME:
        return [f"{CANDIDATE_V5} is not the pinned candidate v5 (CANDIDATE_V5_CONFIG_SHA256): candidate v6 has no base"]
    differ = sorted(k for k in set(c) | set(v5) if k not in WFREEZE_OWN_FIELDS and c.get(k) != v5.get(k))
    return [f"candidate v6 must be candidate v5 plus FL0.1 only: {differ} differ from {CANDIDATE_V5}"] if differ else []


# ---- candidate v7b: N1, the negation headshake alone, on candidate v6 -----------------------------------------------------------------

def is_negnmm(c) -> bool:
    """Candidate v7b: candidate v6 (``is_wfreeze``) with N1 (``negation_nmm``), switched by six verdicts."""
    return is_wfreeze(c) and "negation_nmm" in c


NEGNMM_KEYS = {"rule", "module", "version", "layer", "parameters_sha256", "base_candidate", "verdict"}


def negnmm_component_errors(c: dict) -> list[str]:
    """Candidate v7b's N1 component: the rule, the module, N1's version, the NMM layer's version and parameters' hash, the candidate it is
    built on (candidate v6, by name and canonical SHA-256) and the grammar read's verdict (key, kind, lever; its SHA-256 and the declared
    rule's are pinned in code only, ``GR_VERDICT_SHA256`` and ``GR_RULE_SHA256``)."""
    m = c["negation_nmm"]
    if not isinstance(m, dict) or set(m) != NEGNMM_KEYS:
        return [f"negation_nmm: exactly {sorted(NEGNMM_KEYS)}"]
    errors = []
    if m["rule"] != GR_RULE_NAME or m["module"] != NEGNMM_MODULE or m["version"] != NEGNMM_VERSION:
        errors.append(f"negation_nmm: rule {GR_RULE_NAME}, module {NEGNMM_MODULE}, version {NEGNMM_VERSION}")
    errors += _pin("negation_nmm", dict(layer=m["layer"], parameters_sha256=m["parameters_sha256"]),
                   dict(layer="text", parameters_sha256="sha"))
    errors += _pin("negation_nmm.base_candidate", m["base_candidate"], dict(name="text", sha256="sha"))
    errors += _pin("negation_nmm.verdict", m["verdict"], dict(key="key", kind="text", lever="text"))
    if isinstance(m["verdict"], dict) and m["verdict"].get("lever") != GR_LEVER:
        errors.append(f"negation_nmm.verdict.lever: {GR_LEVER}")
    return errors


def negnmm_code_errors(c: dict) -> list[str]:
    """Candidate v7b's pins against the code here: the verdict named is the one pinned in code (``GR_VERDICT_*``), the base candidate is
    candidate v6 as pinned, and the NMM layer's version and parameters are the code's (``nmm_settings``)."""
    m, errors = c["negation_nmm"], []
    if (m["verdict"].get("key"), m["verdict"].get("kind")) != (GR_VERDICT_KEY, GR_VERDICT_KIND):
        errors.append("negation_nmm.verdict: not the grammar read's verdict pinned in code (GR_VERDICT_KEY, GR_VERDICT_KIND)")
    if m["base_candidate"] != dict(name=CANDIDATE_V6_NAME, sha256=CANDIDATE_V6_CONFIG_SHA256):
        errors.append("negation_nmm.base_candidate: not candidate v6 as pinned in code (CANDIDATE_V6_CONFIG_SHA256)")
    here = nmm_settings()
    if (m["layer"], m["parameters_sha256"]) != (here["version"], here["parameters_sha256"]):
        errors.append(f"negation_nmm: the NMM layer here is {here}, not the configured layer and parameters")
    return errors


#: the fields a candidate v7b may differ from candidate v6 in
NEGNMM_OWN_FIELDS = ("name", "description", "sources", "negation_nmm")


def negnmm_base_errors(c: dict) -> list[str]:
    """Candidate v7b is candidate v6 plus N1: every other field must equal the pinned candidate v6's (``CANDIDATE_V6``, itself checked
    against ``CANDIDATE_V6_CONFIG_SHA256``, and v6 against v5 by ``wfreeze_base_errors``)."""
    if "negation_nmm" not in c:
        return []
    v6 = json.loads(Path(CANDIDATE_V6).read_text())
    if canonical_sha256(v6) != CANDIDATE_V6_CONFIG_SHA256 or v6.get("name") != CANDIDATE_V6_NAME:
        return [f"{CANDIDATE_V6} is not the pinned candidate v6 (CANDIDATE_V6_CONFIG_SHA256): candidate v7b has no base"]
    differ = sorted(k for k in set(c) | set(v6) if k not in NEGNMM_OWN_FIELDS and c.get(k) != v6.get(k))
    return [f"candidate v7b must be candidate v6 plus N1 only: {differ} differ from {CANDIDATE_V6}"] if differ else []


def component_code_errors(c: dict) -> list[str]:
    """The components' versions against the code here: a changed meaning trace or NMM layer refuses the configuration;
    a switch must name the stacked verdict pinned in code (``STACKED_VERDICT_KEY``, kind, rule SHA-256), or for candidate
    v2 the timed vocabulary read's (``TIMED_VERDICT_*``), whose timing must be the code's (``timed_vocabulary``) and whose
    read plan the pinned one (``TIMED_PLAN_*``)."""
    errors = []
    if is_timed(c):
        s = c["switch"]
        want = dict(verdict_key=TIMED_VERDICT_KEY, kind=TIMED_VERDICT_KIND, declared_rule_sha256=TIMED_RULE_SHA256)
        wrong = sorted(k for k, x in want.items() if s[k] != x)
        if wrong:
            errors.append(f"switch: {wrong} differ from the timed vocabulary read's verdict pinned in code (TIMED_VERDICT_*)")
        from signtranslator.generation.timed_vocabulary import EMPTY_DENSITY
        t = c["timed_vocabulary"]
        if t["empty_density"] != EMPTY_DENSITY:
            errors.append(f"timed_vocabulary.empty_density {t['empty_density']}: the code here is {EMPTY_DENSITY}")
        if t["read_plan"] != dict(key=TIMED_PLAN_KEY, sha256=TIMED_PLAN_SHA256):
            errors.append("timed_vocabulary.read_plan: not the timed read's plan pinned in code (TIMED_PLAN_*)")
        if is_tstar(c):
            errors += tstar_code_errors(c)
        if is_mpack(c):
            errors += mpack_code_errors(c)
        if is_lmiss(c):
            errors += lmiss_code_errors(c)
        if is_wfreeze(c):
            errors += wfreeze_code_errors(c)
        if is_negnmm(c):
            errors += negnmm_code_errors(c)
    elif "switch" in c:
        s = c["switch"]
        want = dict(verdict_key=STACKED_VERDICT_KEY, kind=STACKED_VERDICT_KIND, declared_rule_sha256=STACKED_RULE_SHA256)
        wrong = sorted(k for k, x in want.items() if s[k] != x)
        if wrong:
            errors.append(f"switch: {wrong} differ from the stacked verdict pinned in code (STACKED_VERDICT_*)")
    if "meaning_guard" in c:
        from signtranslator.planning.meaning_trace import VERSION
        if c["meaning_guard"]["version"] != VERSION:
            errors.append(f"meaning_guard.version {c['meaning_guard']['version']!r}: the code here is {VERSION!r}")
    if "nmm" in c:
        here = nmm_settings()
        if {k: c["nmm"][k] for k in here} != here:
            errors.append(f"nmm: the layer here is {here}, not the configured version and parameters")
    return errors


def config_errors(c) -> list[str]:
    """Every problem with a configuration (empty: usable)."""
    if not isinstance(c, dict) or c.get("kind") != CONFIG_KIND:
        return [f"not a {CONFIG_KIND}"]
    errors = []
    top = {"kind", "schema_version", "name", "status", "description", "sources", "vocabulary", "stage2_model_sha256",
           "duration_model", "words", "composition", "draw_consensus", "avatar"}
    if not top <= set(c) or not set(c) <= top | set(ALL_COMPONENTS):
        errors.append(f"keys: missing {sorted(top - set(c))}, unknown {sorted(set(c) - top - set(ALL_COMPONENTS))}")
        return errors
    errors += component_errors(c)
    if c["schema_version"] != 1:
        errors.append("schema_version must be 1")
    if c["status"] not in STATUSES:
        errors.append(f"status must be one of {STATUSES}")
    if not isinstance(c["name"], str) or not c["name"]:
        errors.append("name: a non-empty string")
    v = c["vocabulary"]
    if not isinstance(v, dict) or set(v) != {"mix_key", "mix_sha256", "corpora", "extension"} or not _sha(v.get("mix_sha256")) \
            or not v.get("corpora"):
        errors.append("vocabulary: mix_key, a 64-hex mix_sha256, corpora and extension")
    elif v["extension"] is not None:
        errors.append("vocabulary.extension: the vocabulary extension with fingerspelling is on a separate branch, not merged; "
                      "this release candidate cannot run it")
    if not _sha(c["stage2_model_sha256"]):
        errors.append("stage2_model_sha256: 64 hex")
    d = c["duration_model"]
    if not isinstance(d, dict) or set(d) != {"intercept", "slope", "records"}:
        errors.append("duration_model: intercept, slope, records")
    w = c["words"]
    need = {"generator_checkpoint_key", "generator_checkpoint_sha256", "generator_mix_sha256", "guidance", "part_temperature",
            "decoder_gains", "decoder_gains_key", "decoder_gains_sha256", "samples", "best_of", "scorer", "scorer_run_sha256",
            "scorer_labels_sha256", "scorer_checkpoint_key", "scorer_checkpoint_sha256", "caches"}
    if not isinstance(w, dict) or set(w) != need:
        errors.append(f"words: exactly {sorted(need)}")
    else:
        errors += _cache_list("words.caches", w["caches"])
        if not (isinstance(w["samples"], int) and isinstance(w["best_of"], int) and 1 <= w["best_of"] <= w["samples"]):
            errors.append("words: 1 <= best_of <= samples, integers")
        for k in ("generator_checkpoint_sha256", "generator_mix_sha256", "scorer_checkpoint_sha256", "decoder_gains_sha256",
                  "scorer_run_sha256", "scorer_labels_sha256"):
            if not _sha(w[k]):
                errors.append(f"words.{k}: 64 hex")
    comp = c["composition"]
    if not isinstance(comp, dict) or set(comp) != {"variant", "timing", "length", "core_margin", "core_squeeze_cap"}:
        errors.append("composition: variant, timing, length, core_margin, core_squeeze_cap")
    else:
        if (comp["variant"], comp["timing"], comp["length"]) != ("core_crossfade", "sign-fitted", "predicted"):
            errors.append("composition: this release runs core_crossfade, sign-fitted cores, predicted length only")
        m = comp["core_margin"]
        if not isinstance(m, (int, float)) or isinstance(m, bool) or not math.isfinite(m) or m < 0:
            errors.append("composition.core_margin: a finite number >= 0 (seconds)")
        if comp["core_squeeze_cap"] is not None:
            from signtranslator.generation.compositional_grammar import check_squeeze_cap
            try:
                check_squeeze_cap(comp["core_squeeze_cap"])
            except (TypeError, ValueError) as e:
                errors.append(f"composition.core_squeeze_cap: {e}")
    dc = c["draw_consensus"]
    if dc is not None:
        if not isinstance(dc, dict) or set(dc) - {"draws", "scale"} or "draws" not in dc:
            errors.append("draw_consensus: draws (one cache list per draw) and optional scale {body, hands}")
        else:
            if not isinstance(dc["draws"], list) or len(dc["draws"]) < 3:
                errors.append("draw_consensus.draws: at least 3 draws (a medoid of two is a tie)")
            else:
                for k, caches in enumerate(dc["draws"]):
                    errors += _cache_list(f"draw_consensus.draws[{k}]", caches)
            s = dc.get("scale")
            if s is not None and not (isinstance(s, dict) and set(s) == {"body", "hands"}
                                      and all(isinstance(x, (int, float)) and x > 0 for x in s.values())):
                errors.append("draw_consensus.scale: {body, hands}, both positive")
    a = c["avatar"]
    if not isinstance(a, dict) or set(a) != {"resolution", "render_settings_sha256", "blender_version", "code_digest"} \
            or not isinstance(a["resolution"], int) or a["resolution"] < 16 or a["resolution"] % 2 \
            or not _sha(a["render_settings_sha256"]) or not isinstance(a["blender_version"], str) or not _sha(a["code_digest"]):
        errors.append("avatar: resolution (an even integer >= 16), render_settings_sha256 (64 hex), blender_version and "
                      "code_digest (64 hex)")
    return errors


def is_official(config: dict) -> bool:
    """Official only if it is the pinned configuration, whatever its ``status`` says."""
    return config.get("status") == "official" and canonical_sha256(config) == OFFICIAL_CONFIG_SHA256


def effective_status(config: dict) -> str:
    return "official" if is_official(config) else "candidate"


def load_config(path, *, allow_candidate: bool = False) -> tuple[dict, str]:
    """(configuration, the file's SHA-256), after every check; anything but the pinned official configuration needs
    ``allow_candidate``."""
    raw = Path(path).read_bytes()
    try:
        c = json.loads(raw)
    except json.JSONDecodeError as e:
        raise SystemExit(f"{path}: not JSON ({e})")
    errors = config_errors(c)
    if not errors:
        errors = (component_code_errors(c) + base_errors(c) + tstar_base_errors(c) + mpack_base_errors(c) + lmiss_base_errors(c)
                  + wfreeze_base_errors(c) + negnmm_base_errors(c))
    if errors:
        raise SystemExit(f"{path}: " + "; ".join(errors))
    if not is_official(c) and not allow_candidate:
        claim = (" it says official, but it is not the pinned official configuration (OFFICIAL_CONFIG_SHA256);"
                 if c["status"] == "official" else "")
        raise SystemExit(f"{path} is a candidate configuration ({c['name']}), not adopted by a declared read;{claim} "
                         "give --allow-candidate to run it anyway (the record says so)")
    return c, hashlib.sha256(raw).hexdigest()


def config_path(spec) -> Path:
    """A ``--config`` value: a name of ``CONFIG_ALIASES`` or a path."""
    return Path(CONFIG_ALIASES.get(str(spec), spec))


BASE_FIELDS = ("kind", "schema_version", "vocabulary", "stage2_model_sha256", "duration_model", "words", "composition",
               "draw_consensus", "avatar")


def base_errors(c: dict) -> list[str]:
    """A switched configuration (``switch``) is its base plus its components: every base field must equal the pinned
    official configuration's (``DEFAULT_CONFIG``, itself checked against ``OFFICIAL_CONFIG_SHA256``)."""
    if "switch" not in c:
        return []
    base = json.loads(Path(DEFAULT_CONFIG).read_text())
    if not is_official(base):
        return [f"{DEFAULT_CONFIG} is not the pinned official configuration: a switched candidate has no base"]
    differ = [k for k in BASE_FIELDS if c[k] != base[k]]
    return [f"a switched candidate must keep every official pin: {differ} differ from {DEFAULT_CONFIG}"] if differ else []


def stacked_switch(store, config: dict, store_spec: str = "r2") -> dict:
    """Whether the stored stacked verdict switches this configuration on (reports/stacked_read_rule.md section 4).

    Reads the verdict object only for its identity (``kind``, ``declared_rule_sha256``), ``void`` and the lever fields
    (``base``, ``levers``, ``adopted``, ``rc0_form``, and ``sources``' SHA-256 of the lever verdicts it planned from); no
    score is read, returned or printed. On only if: the object exists; it is the declared stacked read's verdict; ``void``
    is false; its base is the switch's; its included levers and its adopted form (also RC0's form) are exactly the
    switch's ``requires_levers`` on that base; and the lever verdicts it planned from are the ones this configuration
    pins (W2(b)'s verdict for F, the gate for V).

    The configuration must be the pinned candidate (``CANDIDATE_CONFIG_SHA256``) naming the verdict pinned in code. The
    verdict is read from R2 only (``SWITCH_STORES``), straight from the inner store (never a local cached copy), with no
    void marker under its prefix's ``void/``, and with the SHA-256 pinned in ``STACKED_VERDICT_SHA256``.
    Returns ``{on, reason, key, sha256, store, requires_levers}``."""
    s = config["switch"]
    key = s["verdict_key"]
    out = dict(on=False, key=key, sha256=None, store=str(store_spec), requires_levers=list(s["requires_levers"]))
    if canonical_sha256(config) != CANDIDATE_CONFIG_SHA256:
        return dict(out, reason="the configuration is not the pinned candidate (CANDIDATE_CONFIG_SHA256)")
    if (key, s["kind"], s["declared_rule_sha256"]) != (STACKED_VERDICT_KEY, STACKED_VERDICT_KIND, STACKED_RULE_SHA256):
        return dict(out, reason="the switch does not name the stacked verdict pinned in code")
    if str(store_spec) not in SWITCH_STORES:
        return dict(out, reason=f"the switch reads the verdict only from {list(SWITCH_STORES)}, not --store {store_spec}")
    store = getattr(store, "inner", store)          # never a cached copy: the stored object itself
    prefix = key.rsplit("/", 1)[0]
    if store.list(f"{prefix}/void/"):
        return dict(out, reason=f"a void marker stands under {prefix}/void/: the stacked read is void")
    if not store.exists(key):
        return dict(out, reason="no stacked verdict is stored yet")
    raw = store.get(key)
    out["sha256"] = hashlib.sha256(raw).hexdigest()
    if out["sha256"] != STACKED_VERDICT_SHA256:
        return dict(out, reason="the stored stacked verdict is not the one pinned in code (STACKED_VERDICT_SHA256)")
    try:
        v = json.loads(raw)
    except json.JSONDecodeError:
        return dict(out, reason="the stored stacked verdict is not JSON")
    if not isinstance(v, dict) or v.get("kind") != s["kind"] or v.get("declared_rule_sha256") != s["declared_rule_sha256"]:
        return dict(out, reason="the stored object is not the declared stacked read's verdict")
    if v.get("void") is not False:
        return dict(out, reason="the stacked verdict is void: nothing is adopted, RC0 stays on the base")
    if v.get("base") != s["base"]:
        return dict(out, reason=f"the stacked verdict's base is not {s['base']!r}")
    want = form_of(s["requires_levers"])
    levers = v.get("levers")
    if not isinstance(levers, list) or not set(s["requires_levers"]) <= set(levers):
        return dict(out, reason=f"the stacked read did not include {'+'.join(s['requires_levers'])}")
    if v.get("adopted") != want or v.get("rc0_form") != want:
        return dict(out, reason=f"the stacked verdict did not adopt {want} as RC0's form")
    sources = v.get("sources") if isinstance(v.get("sources"), dict) else {}
    pins = dict(w2b=(config.get("finger_filter") or {}).get("verdict", {}).get("sha256"),
                gate=(config.get("vocabulary_gate") or {}).get("sha256"))
    for name, lever in (("w2b", "F"), ("gate", "V")):
        if lever in s["requires_levers"] and (sources.get(name) or {}).get("sha256") != pins[name]:
            return dict(out, reason=f"the stacked read planned {lever} from another stored verdict than this "
                                    "configuration pins")
    return dict(out, on=True, reason=f"the stacked verdict adopted {want}")


def form_of(levers) -> str:
    """The stacked read's form name (``stacked_read.form_name``): "B" and the levers in its order."""
    return "+".join(["B"] + [x for x in CANDIDATE_LEVERS if x in set(levers)])


def timed_switch(store, config: dict, store_spec: str = "r2") -> dict:
    """Whether the stored timed vocabulary read's verdict switches candidate v2 on (reports/timed_vocab_rule.md).

    Reads the verdict only for its identity (``kind``, ``declared_rule_sha256``), ``void``, ``adopted``, ``decision`` and
    ``plan_sha256``, and the read's plan (pinned: ``TIMED_PLAN_*``) only for what the form is (base, decision, finger
    filter, gate v1, the candidate whose words it read, the timing rule, no NMM, not a smoke); no score is read, returned
    or printed. On only if: the configuration is the pinned candidate v2 (``CANDIDATE_V2_CONFIG_SHA256``) naming the
    verdict pinned in code; the store is R2 (``SWITCH_STORES``), read straight (never a cached copy); no void marker
    stands under the read's ``void/``; the verdict's SHA-256 is ``TIMED_VERDICT_SHA256``; it is the declared read's, not
    void, adopted, with decision ``TIMED_DECISION``; and the plan it names is the pinned plan, whose form is this
    configuration's. Returns ``{on, reason, key, sha256, store, decision, plan_sha256}``."""
    s = config["switch"]
    key = s["verdict_key"]
    out = dict(on=False, key=key, sha256=None, store=str(store_spec), decision=list(s["decision"]), plan_sha256=None)
    if canonical_sha256(config) != CANDIDATE_V2_CONFIG_SHA256:
        return dict(out, reason="the configuration is not the pinned candidate v2 (CANDIDATE_V2_CONFIG_SHA256)")
    if (key, s["kind"], s["declared_rule_sha256"]) != (TIMED_VERDICT_KEY, TIMED_VERDICT_KIND, TIMED_RULE_SHA256):
        return dict(out, reason="the switch does not name the timed vocabulary read's verdict pinned in code")
    if str(store_spec) not in SWITCH_STORES:
        return dict(out, reason=f"the switch reads the verdict only from {list(SWITCH_STORES)}, not --store {store_spec}")
    store = getattr(store, "inner", store)          # never a cached copy: the stored object itself
    prefix = key.rsplit("/", 1)[0]
    if store.list(f"{prefix}/void/"):
        return dict(out, reason=f"a void marker stands under {prefix}/void/: the timed vocabulary read is void")
    if not store.exists(key):
        return dict(out, reason="no timed vocabulary verdict is stored")
    raw = store.get(key)
    out["sha256"] = hashlib.sha256(raw).hexdigest()
    if out["sha256"] != TIMED_VERDICT_SHA256:
        return dict(out, reason="the stored timed vocabulary verdict is not the one pinned in code (TIMED_VERDICT_SHA256)")
    try:
        v = json.loads(raw)
    except json.JSONDecodeError:
        return dict(out, reason="the stored timed vocabulary verdict is not JSON")
    if not isinstance(v, dict) or v.get("kind") != s["kind"] or v.get("declared_rule_sha256") != s["declared_rule_sha256"]:
        return dict(out, reason="the stored object is not the declared timed vocabulary read's verdict")
    if v.get("void") is not False:
        return dict(out, reason="the timed vocabulary verdict is void: nothing is adopted, RC0 stays on the official form")
    if v.get("adopted") is not True:
        return dict(out, reason="the timed vocabulary verdict did not adopt B+F+Vt: RC0 stays on the official form")
    if v.get("decision") != list(TIMED_DECISION) or s["decision"] != list(TIMED_DECISION):
        return dict(out, reason=f"the timed vocabulary verdict's decision is not {list(TIMED_DECISION)}")
    out["plan_sha256"] = v.get("plan_sha256")
    pin = config["timed_vocabulary"]["read_plan"]
    if v.get("plan_sha256") != pin["sha256"] or pin != dict(key=TIMED_PLAN_KEY, sha256=TIMED_PLAN_SHA256):
        return dict(out, reason="the verdict was read under another plan than the one pinned in code (TIMED_PLAN_SHA256)")
    if not store.exists(pin["key"]):
        return dict(out, reason="the timed vocabulary read's plan is not stored")
    raw = store.get(pin["key"])
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        return dict(out, reason="the stored plan is not the one pinned in code (TIMED_PLAN_SHA256)")
    p = json.loads(raw)
    f, g = config["finger_filter"], config["vocabulary_gate"]
    want = dict(kind="timed-vocab-read-plan", smoke=False, base=s["base"], decision=list(TIMED_DECISION),
                finger=[float(f["hz"]), int(f["order"])], candidate_sha256=CANDIDATE_CONFIG_SHA256, nmm=False,
                gate=dict(key=g["key"], sha256=g["sha256"]),
                timing=dict(rule=TIMED_RULE_NAME, empty_density=config["timed_vocabulary"]["empty_density"]))
    got = dict({k: p.get(k) for k in ("kind", "smoke", "base", "decision", "finger", "candidate_sha256", "nmm")},
               gate=(p.get("gates") or {}).get("v1"),
               timing={k: (p.get("timing") or {}).get(k) for k in ("rule", "empty_density")})
    differ = sorted(k for k in want if got[k] != want[k])
    if differ:
        return dict(out, reason=f"the timed read's form is not this configuration's: {differ} differ")
    return dict(out, on=True, reason="the timed vocabulary verdict adopted B+F+Vt (non-inferior) against the official form")


def tstar_switch(store, config: dict, store_spec: str = "r2") -> dict:
    """Whether candidate v3 is switched on: BOTH the timed vocabulary read's verdict (``timed_switch`` on the pinned
    candidate v2, the form T* is built on) and the timing floor and cap read's verdict (reports/timing_floor_cap_rule.md).

    Reads the T* verdict only for its identity (``kind``, ``declared_rule_sha256``), ``void``, ``adopted``, ``decision`` and
    ``plan_sha256``, and the read's plan (pinned: ``TSTAR_PLAN_*``) only for what the form is (base, decision, the RC0 it
    read against and that RC0's switch, finger filter, gate v1, the candidate whose words it read, T*'s rule and constants,
    no NMM, not a smoke); no score is read, returned or printed. On only if: the configuration is the pinned candidate v3
    (``CANDIDATE_V3_CONFIG_SHA256``) naming the verdict pinned in code; the store is R2 (``SWITCH_STORES``), read straight
    (never a cached copy); candidate v2 (``CANDIDATE_V2``) loads and its timed switch is on; no void marker stands under the
    T* read's ``void/``; the verdict's SHA-256 is ``TSTAR_VERDICT_SHA256``; it is the declared read's, not void, adopted,
    with decision ``TSTAR_DECISION``; and the plan it names is the pinned plan, whose form is this configuration's.
    Returns ``{on, reason, key, sha256, store, decision, plan_sha256, timed}`` (``timed``: candidate v2's switch, or None
    when it was not reached)."""
    t = config["timing_floor_cap"]
    v = t["verdict"]
    key = v["key"]
    out = dict(on=False, key=key, sha256=None, store=str(store_spec), decision=list(v["decision"]), plan_sha256=None, timed=None)
    if canonical_sha256(config) != CANDIDATE_V3_CONFIG_SHA256:
        return dict(out, reason="the configuration is not the pinned candidate v3 (CANDIDATE_V3_CONFIG_SHA256)")
    if (key, v["kind"], v["declared_rule_sha256"], v["sha256"]) != (TSTAR_VERDICT_KEY, TSTAR_VERDICT_KIND, TSTAR_RULE_SHA256,
                                                                    TSTAR_VERDICT_SHA256):
        return dict(out, reason="the configuration does not name the timing floor and cap verdict pinned in code")
    if str(store_spec) not in SWITCH_STORES:
        return dict(out, reason=f"the switch reads the verdicts only from {list(SWITCH_STORES)}, not --store {store_spec}")
    try:
        v2, _ = load_config(CANDIDATE_V2, allow_candidate=True)
    except SystemExit as e:
        return dict(out, reason=f"candidate v2, the form T* is built on, does not load: {e}")
    timed = timed_switch(store, v2, store_spec)
    out["timed"] = timed
    if not timed["on"]:
        return dict(out, reason=f"the timed vocabulary switch (candidate v2's) is off: {timed['reason']}")
    store = getattr(store, "inner", store)          # never a cached copy: the stored object itself
    prefix = key.rsplit("/", 1)[0]
    if store.list(f"{prefix}/void/"):
        return dict(out, reason=f"a void marker stands under {prefix}/void/: the timing floor and cap read is void")
    if not store.exists(key):
        return dict(out, reason="no timing floor and cap verdict is stored")
    raw = store.get(key)
    out["sha256"] = hashlib.sha256(raw).hexdigest()
    if out["sha256"] != TSTAR_VERDICT_SHA256:
        return dict(out, reason="the stored timing floor and cap verdict is not the one pinned in code (TSTAR_VERDICT_SHA256)")
    try:
        verdict = json.loads(raw)
    except json.JSONDecodeError:
        return dict(out, reason="the stored timing floor and cap verdict is not JSON")
    if not isinstance(verdict, dict) or verdict.get("kind") != v["kind"] or verdict.get("declared_rule_sha256") != v["declared_rule_sha256"]:
        return dict(out, reason="the stored object is not the declared timing floor and cap read's verdict")
    if verdict.get("void") is not False:
        return dict(out, reason="the timing floor and cap verdict is void: nothing is adopted, RC0 keeps V_t")
    if verdict.get("adopted") is not True:
        return dict(out, reason="the timing floor and cap verdict did not adopt B+F+Vt*: RC0 keeps V_t")
    if verdict.get("decision") != list(TSTAR_DECISION) or v["decision"] != list(TSTAR_DECISION):
        return dict(out, reason=f"the timing floor and cap verdict's decision is not {list(TSTAR_DECISION)}")
    out["plan_sha256"] = verdict.get("plan_sha256")
    pin = t["read_plan"]
    if verdict.get("plan_sha256") != pin["sha256"] or pin != dict(key=TSTAR_PLAN_KEY, sha256=TSTAR_PLAN_SHA256):
        return dict(out, reason="the verdict was read under another plan than the one pinned in code (TSTAR_PLAN_SHA256)")
    if not store.exists(pin["key"]):
        return dict(out, reason="the timing floor and cap read's plan is not stored")
    raw = store.get(pin["key"])
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        return dict(out, reason="the stored plan is not the one pinned in code (TSTAR_PLAN_SHA256)")
    p = json.loads(raw)
    f, g, k = config["finger_filter"], config["vocabulary_gate"], t["constants"]
    margin = float(config["composition"]["core_margin"])
    want = dict(kind="timing-floor-cap-read-plan", smoke=False, base=config["switch"]["base"], decision=list(TSTAR_DECISION),
                finger=[float(f["hz"]), int(f["order"])], rc0_sha256=CANDIDATE_V2_CONFIG_SHA256,
                rc0_switch=[TIMED_VERDICT_KEY, TIMED_VERDICT_SHA256], candidate_sha256=CANDIDATE_CONFIG_SHA256, nmm=False,
                core_margin=margin, gate=dict(key=g["key"], sha256=g["sha256"]),
                timing=dict(rule=TSTAR_RULE_NAME, rc0_rule=TIMED_RULE_NAME,
                            empty_density=config["timed_vocabulary"]["empty_density"], **k))
    options = p.get("base_options") if isinstance(p.get("base_options"), list) else []
    got = dict({x: p.get(x) for x in ("kind", "smoke", "base", "decision", "finger", "rc0_sha256", "rc0_switch",
                                      "candidate_sha256", "nmm")},
               core_margin=(float(options[options.index("--core-margin") + 1])
                            if "--core-margin" in options[:-1] else None),
               gate=(p.get("gates") or {}).get("v1"),
               timing={x: (p.get("timing") or {}).get(x) for x in want["timing"]})
    differ = sorted(x for x in want if got[x] != want[x])
    if differ:
        return dict(out, reason=f"the timing floor and cap read's form is not this configuration's: {differ} differ")
    return dict(out, on=True, reason="the timed vocabulary verdict adopted B+F+Vt and the timing floor and cap verdict "
                                     "adopted B+F+Vt* (non-inferior) against it")


def mpack_switch(store, config: dict, store_spec: str = "r2") -> dict:
    """Whether candidate v4 is switched on: candidate v3's switch (``tstar_switch`` on the pinned candidate v3: the timed
    vocabulary and the timing floor and cap verdicts) AND the meaning pack read's verdict (reports/meaning_pack_rule.md).

    Reads the meaning pack verdict only for its identity (``kind``, ``declared_rule_sha256``), ``void``, ``adopted``,
    ``decision``, ``components``, ``outcome``, ``base_timing`` and ``plan_sha256``, and the read's plan (pinned: ``MP_PLAN_*``)
    only for what the form is (base, decision, finger filter, RC0 and its switch, the candidate whose words it read, both
    gates and their union, the base timing, R+P's selection and the timing constants, no NMM, not a smoke); no score is read,
    returned or printed. On only if: the configuration is the pinned candidate v4 (``CANDIDATE_V4_CONFIG_SHA256``) naming
    the verdict pinned in code; the store is R2 (``SWITCH_STORES``), read straight (never a cached copy); candidate v3
    (``CANDIDATE_V3``) loads and its switch is on; the plan path's code is byte for byte the code the read ran
    (``MP_CODE_PINS``, read as bytes before any of it is imported); no void marker stands under the meaning pack read's ``void/``; the
    verdict's SHA-256 is ``MP_VERDICT_SHA256``; it is the declared read's, not void, adopted, with decision ``MP_DECISION``,
    components ``MP_ON``, an outcome opening with ``MP_OUTCOME``, base timing T* under the pinned T* verdict; and the plan it
    names is the pinned plan, whose form is this configuration's. Returns ``{on, reason, key, sha256, store, decision,
    plan_sha256, tstar}`` (``tstar``: candidate v3's switch, or None when it was not reached)."""
    m = config["meaning_pack"]
    v = m["verdict"]
    key = v["key"]
    out = dict(on=False, key=key, sha256=None, store=str(store_spec), decision=list(v["decision"]), plan_sha256=None, tstar=None)
    if canonical_sha256(config) != CANDIDATE_V4_CONFIG_SHA256:
        return dict(out, reason="the configuration is not the pinned candidate v4 (CANDIDATE_V4_CONFIG_SHA256)")
    if (key, v["kind"], v["declared_rule_sha256"], v["sha256"]) != (MP_VERDICT_KEY, MP_VERDICT_KIND, MP_RULE_SHA256,
                                                                    MP_VERDICT_SHA256):
        return dict(out, reason="the configuration does not name the meaning pack verdict pinned in code")
    if str(store_spec) not in SWITCH_STORES:
        return dict(out, reason=f"the switch reads the verdicts only from {list(SWITCH_STORES)}, not --store {store_spec}")
    changed = mpack_code_misses()                   # bytes only, before anything of P's code is imported
    try:
        v3, _ = load_config(CANDIDATE_V3, allow_candidate=True)
    except SystemExit as e:
        return dict(out, reason=f"candidate v3, the form P is built on, does not load: {e}")
    tstar = tstar_switch(store, v3, store_spec)
    out["tstar"] = tstar
    if changed:
        return dict(out, reason=f"the mapping code is not the code the meaning pack read ran (MP_CODE_PINS, {MP_CODE_COMMIT}): "
                                f"{changed[:5]}{' and more' if len(changed) > 5 else ''} differ")
    if not tstar["on"]:
        return dict(out, reason=f"candidate v3's switch is off: {tstar['reason']}")
    store = getattr(store, "inner", store)          # never a cached copy: the stored object itself
    prefix = key.rsplit("/", 1)[0]
    if store.list(f"{prefix}/void/"):
        return dict(out, reason=f"a void marker stands under {prefix}/void/: the meaning pack read is void")
    if not store.exists(key):
        return dict(out, reason="no meaning pack verdict is stored")
    raw = store.get(key)
    out["sha256"] = hashlib.sha256(raw).hexdigest()
    if out["sha256"] != MP_VERDICT_SHA256:
        return dict(out, reason="the stored meaning pack verdict is not the one pinned in code (MP_VERDICT_SHA256)")
    try:
        verdict = json.loads(raw)
    except json.JSONDecodeError:
        return dict(out, reason="the stored meaning pack verdict is not JSON")
    if not isinstance(verdict, dict) or verdict.get("kind") != v["kind"] or verdict.get("declared_rule_sha256") != v["declared_rule_sha256"]:
        return dict(out, reason="the stored object is not the declared meaning pack read's verdict")
    if verdict.get("void") is not False:
        return dict(out, reason="the meaning pack verdict is void: nothing is adopted, RC0 keeps its words")
    if verdict.get("adopted") is not True:
        return dict(out, reason="the meaning pack verdict did not adopt R+P: RC0 keeps its words")
    if verdict.get("decision") != list(MP_DECISION) or v["decision"] != list(MP_DECISION):
        return dict(out, reason=f"the meaning pack verdict's decision is not {list(MP_DECISION)}")
    if verdict.get("components") != list(MP_ON) or m["components"] != list(MP_ON):
        return dict(out, reason=f"the meaning pack verdict's components are not {list(MP_ON)}")
    outcome = verdict.get("outcome")
    if not (isinstance(outcome, str) and outcome.startswith(MP_OUTCOME)):
        return dict(out, reason=f"the meaning pack verdict's outcome does not open with {MP_OUTCOME!r}: P may not join")
    base = verdict.get("base_timing") if isinstance(verdict.get("base_timing"), dict) else {}
    if (base.get("timing"), base.get("adopted"), base.get("void"), base.get("verdict_key"), base.get("verdict_sha256"),
            base.get("declared_rule_sha256")) != (m["base_timing"], True, False, TSTAR_VERDICT_KEY, TSTAR_VERDICT_SHA256,
                                                  TSTAR_RULE_SHA256):
        return dict(out, reason="the meaning pack verdict was not read at T* under the pinned timing floor and cap verdict")
    out["plan_sha256"] = verdict.get("plan_sha256")
    pin = m["read_plan"]
    if verdict.get("plan_sha256") != pin["sha256"] or pin != dict(key=MP_PLAN_KEY, sha256=MP_PLAN_SHA256):
        return dict(out, reason="the verdict was read under another plan than the one pinned in code (MP_PLAN_SHA256)")
    if not store.exists(pin["key"]):
        return dict(out, reason="the meaning pack read's plan is not stored")
    raw = store.get(pin["key"])
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        return dict(out, reason="the stored plan is not the one pinned in code (MP_PLAN_SHA256)")
    p = json.loads(raw)
    f, g, t, k = config["finger_filter"], config["vocabulary_gate"], m["fix_targets"], config["timing_floor_cap"]["constants"]
    want = dict(kind="meaning-pack-read-plan", smoke=False, base=config["switch"]["base"], decision=list(MP_DECISION),
                finger=[float(f["hz"]), int(f["order"])], rc0_sha256=CANDIDATE_V2_CONFIG_SHA256,
                rc0_switch=[TIMED_VERDICT_KEY, TIMED_VERDICT_SHA256], candidate_sha256=CANDIDATE_CONFIG_SHA256, nmm=False,
                core_margin=float(config["composition"]["core_margin"]),
                gates=dict(v1=dict(key=g["key"], sha256=g["sha256"]),
                           v2=dict(key=t["gate_v2"]["key"], sha256=t["gate_v2"]["sha256"]),
                           union_fix_targets_sha256=t["union_sha256"]),
                base_timing=base,
                rule=dict(components=list(m["components"]), arm=["union", list(m["components"])],
                          empty_density=config["timed_vocabulary"]["empty_density"], **k))
    options = p.get("base_options") if isinstance(p.get("base_options"), list) else []
    rule = p.get("rule_constants") if isinstance(p.get("rule_constants"), dict) else {}
    got = dict({x: p.get(x) for x in ("kind", "smoke", "base", "decision", "finger", "rc0_sha256", "rc0_switch",
                                      "candidate_sha256", "nmm", "gates", "base_timing")},
               core_margin=(float(options[options.index("--core-margin") + 1])
                            if "--core-margin" in options[:-1] else None),
               rule=dict({x: rule.get(x) for x in want["rule"] if x != "arm"},
                         arm=(rule.get("selection") or {}).get(m["form"])))
    differ = sorted(x for x in want if got[x] != want[x])
    if differ:
        return dict(out, reason=f"the meaning pack read's form is not this configuration's: {differ} differ")
    return dict(out, on=True, reason="the timed vocabulary, timing floor and cap and meaning pack verdicts adopted "
                                     "B+F+Vt, B+F+Vt* and R+P (the modality mapping with its CANNOT fallback)")


#: the sentences ``mpack_code_closure`` plans: each reaches a branch of the plan path (the CANNOT fallback, a mapped
#: modal, "So may I ..." (the NMM layer's openers), a clock time, a name, a title, a digit, a contraction, a question, an
#: idiom, a currency amount, an empty plan)
MP_CLOSURE_TEXTS = ("She can't come to the party tonight.", "We will have to wait for an hour.", "So may I come in?",
                    "The bus leaves at 7 o'clock.", "My brother lives in Chicago.", "Mr. Brown couldn't help laughing.",
                    "I need 3 apples.", "Why don't you sit down?", "It costs $5 at 5:30pm.", "Can't you see?", "Hmm.")
_CLOSURE_SCRIPT = """
import json, sys
from pathlib import Path
root, bundle, config, texts = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
sys.path[:0] = [root, root + "/scripts"]
import rc_translate as rc
b, c = json.loads(Path(bundle).read_text()), json.loads(Path(config).read_text())
for t in texts:
    try:
        rc.mpack_form(b, c, t, rc.plan_text(b, t))
    except SystemExit:
        pass
base = Path(root).resolve()
files = set()
for m in list(sys.modules.values()):
    f = getattr(m, "__file__", None)
    if f:
        f = Path(f).resolve()
        if f.suffix == ".py" and (base / "scripts" in f.parents or base / "signtranslator" in f.parents):
            files.add(str(f.relative_to(base)))
print(json.dumps(sorted(files)))
"""


def mpack_code_closure(bundle_path, config_path=CANDIDATE_V4, root: Path = ROOT) -> tuple[str, ...]:
    """Every repo file (scripts/ and signtranslator/, package ``__init__`` files included) a fresh Python process loads
    while candidate v4's plan path makes R+P's words and frames (``plan_text`` and ``mpack_form``: the read's
    ``selection``, ``timing_record`` and ``check_timing``, and ``timing_floor_cap_read``'s ``check_bundle`` and
    ``timing_record``) for ``MP_CLOSURE_TEXTS`` on the bundle at ``bundle_path``; without this entry point itself, which
    the configuration and its tests pin. Sorted paths relative to ``root``: what ``MP_CODE_PINS`` must pin."""
    out = subprocess.run([sys.executable, "-c", _CLOSURE_SCRIPT, str(Path(root).resolve()), str(bundle_path), str(config_path),
                          json.dumps(list(MP_CLOSURE_TEXTS))], capture_output=True, text=True, check=True,
                         env=dict(os.environ, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"))
    files = json.loads(out.stdout.strip().splitlines()[-1])
    return tuple(f for f in files if f != "scripts/rc_translate.py")


def mpack_code_pins() -> dict:
    """``{path: SHA-256}`` of ``MP_CODE_PINS``, refused (ValueError) unless the file is the one pinned in code."""
    raw = Path(MP_CODE_PINS).read_bytes()
    if hashlib.sha256(raw).hexdigest() != MP_CODE_PINS_SHA256:
        raise ValueError("not the code pins pinned in code (MP_CODE_PINS_SHA256)")
    body = json.loads(raw)
    if body.get("commit") != MP_CODE_COMMIT or not isinstance(body.get("files"), dict) or not body["files"]:
        raise ValueError(f"not the code pins of commit {MP_CODE_COMMIT}")
    return dict(body["files"])


def mpack_code_misses(root: Path | None = None) -> list[str]:
    """The files of ``MP_CODE_PINS`` whose bytes here are not the ones the meaning pack read ran (missing or edited).
    ``root``: default ``MP_CODE_ROOT``. Reads bytes only: nothing is imported, so a broken file is a miss, not a crash."""
    root = MP_CODE_ROOT if root is None else root
    try:
        pins = mpack_code_pins()
    except (OSError, ValueError) as e:
        return [f"{MP_CODE_PINS.name} ({e})"]
    out = []
    for rel, sha in pins.items():
        try:
            if hashlib.sha256((Path(root) / rel).read_bytes()).hexdigest() != sha:
                out.append(rel)
        except OSError:
            out.append(rel)
    return out


# ---- candidate v5's switch: candidate v4's three verdicts AND the L-confirm verdict -------------------------------------------

def lmiss_switch(store, config: dict, store_spec: str = "r2") -> dict:
    """Whether candidate v5 is switched on: candidate v4's switch (``mpack_switch`` on the pinned candidate v4: the timed
    vocabulary, timing floor and cap and meaning pack verdicts) AND the L-confirm read's verdict (reports/lexical_miss_confirm_rule.md).

    Reads the L-confirm verdict only for its identity (``kind``, ``declared_rule_sha256``, ``code_digest``), ``void``,
    ``adopted``, ``decision``, ``outcome``, ``primary.superior``, ``headline.superiority_claimed``, ``base_timing`` and
    ``plan_sha256``, and the read's plan (pinned: ``LC_PLAN_*``) only for what the form is; no score is read, returned or
    printed. On only if: ``LC_VERDICT_SHA256`` is pinned (None until the verdict is stored: off); the configuration is the pinned
    candidate v5 (``CANDIDATE_V5_CONFIG_SHA256``) naming the verdict pinned in code; the store is R2, read straight; candidate
    v4 loads and its switch is on; the plan path's code is byte for byte the code the read ran (``LC_CODE_PINS``, read as bytes
    before any of it is imported); no void marker stands under the L-confirm read's ``void/``; the first lexical-miss read's
    verdict, which this configuration cites, is stored with its pinned bytes; the verdict's SHA-256 is ``LC_VERDICT_SHA256``; it
    is the declared read's, at code ``LC_CODE_DIGEST``, not void, adopted AND superior (``primary.superior`` and
    ``headline.superiority_claimed`` both true), decision ``LC_DECISION``, outcome opening with ``LC_OUTCOME``, base RC0
    candidate v4 at T* under the pinned T* and meaning pack verdicts; the plan it names is the pinned plan, whose form is this
    configuration's. Returns ``{on, reason, key, sha256, store, decision, plan_sha256, mpack}`` (``mpack``: candidate v4's
    switch, or None when it was not reached)."""
    m = config["lexical_miss"]
    v = m["verdict"]
    key = v["key"]
    out = dict(on=False, key=key, sha256=None, store=str(store_spec), decision=list(v["decision"]), plan_sha256=None, mpack=None)
    if canonical_sha256(config) != CANDIDATE_V5_CONFIG_SHA256:
        return dict(out, reason="the configuration is not the pinned candidate v5 (CANDIDATE_V5_CONFIG_SHA256)")
    if (key, v["kind"], v["declared_rule_sha256"]) != (LC_VERDICT_KEY, LC_VERDICT_KIND, LC_RULE_SHA256):
        return dict(out, reason="the configuration does not name the L-confirm verdict pinned in code")
    if str(store_spec) not in SWITCH_STORES:
        return dict(out, reason=f"the switch reads the verdicts only from {list(SWITCH_STORES)}, not --store {store_spec}")
    changed = lmiss_code_misses()                   # bytes only, before anything of L's code is imported
    try:
        v4, _ = load_config(CANDIDATE_V4, allow_candidate=True)
    except SystemExit as e:
        return dict(out, reason=f"candidate v4, the form L is built on, does not load: {e}")
    mpack = mpack_switch(store, v4, store_spec)
    out["mpack"] = mpack
    if not LC_VERDICT_SHA256:
        return dict(out, reason="the L-confirm verdict is not pinned in code yet (LC_VERDICT_SHA256): candidate v5 waits for it")
    if changed:
        return dict(out, reason=f"the lever's code is not the code the L-confirm read ran (LC_CODE_PINS, {LC_CODE_COMMIT}): "
                                f"{changed[:5]}{' and more' if len(changed) > 5 else ''} differ")
    if not mpack["on"]:
        return dict(out, reason=f"candidate v4's switch is off: {mpack['reason']}")
    store = getattr(store, "inner", store)          # never a cached copy: the stored object itself
    prefix = key.rsplit("/", 1)[0]
    if store.list(f"{prefix}/void/"):
        return dict(out, reason=f"a void marker stands under {prefix}/void/: the L-confirm read is void")
    first = m["first_read"]
    if not store.exists(first["key"]) or hashlib.sha256(store.get(first["key"])).hexdigest() != first["sha256"]:
        return dict(out, reason="the lexical-miss read's verdict, which candidate v5 cites, is not stored with its pinned bytes")
    if not store.exists(key):
        return dict(out, reason="no L-confirm verdict is stored")
    raw = store.get(key)
    out["sha256"] = hashlib.sha256(raw).hexdigest()
    if out["sha256"] != LC_VERDICT_SHA256:
        return dict(out, reason="the stored L-confirm verdict is not the one pinned in code (LC_VERDICT_SHA256)")
    try:
        verdict = json.loads(raw)
    except json.JSONDecodeError:
        return dict(out, reason="the stored L-confirm verdict is not JSON")
    if not isinstance(verdict, dict) or verdict.get("kind") != LC_VERDICT_KIND or verdict.get("declared_rule_sha256") != LC_RULE_SHA256:
        return dict(out, reason="the stored object is not the declared L-confirm read's verdict")
    if verdict.get("code_digest") != LC_CODE_DIGEST:
        return dict(out, reason="the L-confirm verdict was not read by the code pinned here (LC_CODE_DIGEST)")
    if verdict.get("void") is not False:
        return dict(out, reason="the L-confirm verdict is void: nothing is adopted, RC0 keeps candidate v4")
    if verdict.get("adopted") is not True:
        return dict(out, reason="the L-confirm verdict did not adopt R+P+L: RC0 keeps candidate v4")
    primary = verdict.get("primary") if isinstance(verdict.get("primary"), dict) else {}
    headline = verdict.get("headline") if isinstance(verdict.get("headline"), dict) else {}
    if primary.get("superior") is not True or headline.get("superiority_claimed") is not True:
        return dict(out, reason="the L-confirm verdict is not superior (non-inferior only): RC0 keeps candidate v4")
    if verdict.get("decision") != list(LC_DECISION) or v["decision"] != list(LC_DECISION):
        return dict(out, reason=f"the L-confirm verdict's decision is not {list(LC_DECISION)}")
    outcome = verdict.get("outcome")
    if not (isinstance(outcome, str) and outcome.startswith(LC_OUTCOME)):
        return dict(out, reason=f"the L-confirm verdict's outcome does not open with {LC_OUTCOME!r}: L may not join")
    want_base = dict(timing=m["base_timing"], rc0=CANDIDATE_V4_NAME, candidate_v4_sha256=CANDIDATE_V4_CONFIG_SHA256,
                     tstar_verdict=dict(key=TSTAR_VERDICT_KEY, sha256=TSTAR_VERDICT_SHA256),
                     meaning_pack_verdict=dict(key=MP_VERDICT_KEY, sha256=MP_VERDICT_SHA256))
    if verdict.get("base_timing") != want_base:
        return dict(out, reason="the L-confirm verdict was not read on RC0 candidate v4 at T* under the pinned verdicts")
    out["plan_sha256"] = verdict.get("plan_sha256")
    pin = m["read_plan"]
    if verdict.get("plan_sha256") != pin["sha256"] or pin != dict(key=LC_PLAN_KEY, sha256=LC_PLAN_SHA256):
        return dict(out, reason="the verdict was read under another plan than the one pinned in code (LC_PLAN_SHA256)")
    if not store.exists(pin["key"]):
        return dict(out, reason="the L-confirm read's plan is not stored")
    raw = store.get(pin["key"])
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        return dict(out, reason="the stored plan is not the one pinned in code (LC_PLAN_SHA256)")
    differ = lmiss_plan_differ(json.loads(raw), config, want_base)
    if differ:
        return dict(out, reason=f"the L-confirm read's form is not this configuration's: {differ} differ")
    return dict(out, on=True, reason="the timed vocabulary, timing floor and cap, meaning pack and L-confirm verdicts adopted "
                                     "B+F+Vt, B+F+Vt*, R+P and R+P+L (lever L: irregular table and concept map v2.1, superior)")


def lmiss_plan_differ(p: dict, config: dict, base: dict) -> list[str]:
    """The fields of the L-confirm read's stored plan ``p`` that are not this configuration's form (empty: the same form): kind,
    not a smoke, base and decision, finger filter, RC0 and its switch, the candidate, no NMM, the core margin, gates v1 and v2
    and their union, the base (candidate v4 at T*), R+P+L's selection, the frozen lever (concept map, irregular table, files)
    and the timing constants."""
    f, g, t = config["finger_filter"], config["vocabulary_gate"], config["meaning_pack"]["fix_targets"]
    k, m = config["timing_floor_cap"]["constants"], config["lexical_miss"]
    want = dict(kind="lexical-miss-confirm-plan", smoke=False, base=config["switch"]["base"], decision=list(LC_DECISION),
                finger=[float(f["hz"]), int(f["order"])], rc0_sha256=CANDIDATE_V2_CONFIG_SHA256,
                rc0_switch=[TIMED_VERDICT_KEY, TIMED_VERDICT_SHA256], candidate_sha256=CANDIDATE_CONFIG_SHA256, nmm=False,
                core_margin=float(config["composition"]["core_margin"]),
                gates=dict(v1=dict(key=g["key"], sha256=g["sha256"]), v2=dict(key=t["gate_v2"]["key"], sha256=t["gate_v2"]["sha256"]),
                           union_fix_targets_sha256=t["union_sha256"]),
                base_timing=base,
                rule=dict(arm=["union", list(config["meaning_pack"]["components"]), m["targets"]],
                          concept_map_sha256=m["concept_map"]["sha256"], irregular_sha256=m["irregular_sha256"],
                          candidate_v4_sha256=CANDIDATE_V4_CONFIG_SHA256, frozen=dict(LC_FROZEN),
                          empty_density=config["timed_vocabulary"]["empty_density"], **k))
    options = p.get("base_options") if isinstance(p.get("base_options"), list) else []
    rule = p.get("rule_constants") if isinstance(p.get("rule_constants"), dict) else {}
    got = dict({x: p.get(x) for x in ("kind", "smoke", "base", "decision", "finger", "rc0_sha256", "rc0_switch", "candidate_sha256",
                                      "nmm", "gates", "base_timing")},
               core_margin=(float(options[options.index("--core-margin") + 1]) if "--core-margin" in options[:-1] else None),
               rule=dict({x: rule.get(x) for x in want["rule"] if x != "arm"}, arm=(rule.get("selection") or {}).get(LC_FORM)))
    return sorted(x for x in want if got[x] != want[x])


#: the sentences ``lmiss_code_closure`` plans besides ``MP_CLOSURE_TEXTS``: an irregular inflection, a concept mapping, a passive
#: "done" (refused), a sentence-initial name, a fixed phrase, an ambiguous word
LC_CLOSURE_TEXTS = MP_CLOSURE_TEXTS + ("He said they made it.", "The community shares information at the conference.",
                                       "The work was done.", "Sue told me.", "Thank you so much.", "She left early.")


#: ``_CLOSURE_SCRIPT`` as candidate v5's closure runs it: an audit hook records every file the process opens (so data files the
#: plan path reads, such as the concept map and the content-word lexicon, are found, not only imported modules), the plan path is
#: ``lmiss_form``, and the opened files under scripts/ and signtranslator/ (outside ``__pycache__``) join the module files
_LC_CLOSURE_EDITS = (
    ("import json, sys\n", "import json, sys\n_OPENED = set()\nsys.addaudithook(lambda ev, a: _OPENED.add(a[0]) "
                           "if ev == 'open' and isinstance(a[0], str) else None)\n"),
    ("rc.mpack_form(b, c, t, rc.plan_text(b, t))", "rc.lmiss_form(b, c, t, rc.plan_text(b, t))"),
    ("print(json.dumps(sorted(files)))",
     "for f in list(_OPENED):\n"
     "    f = Path(f).resolve()\n"
     "    if f.is_file() and '__pycache__' not in f.parts and (base / 'scripts' in f.parents or base / 'signtranslator' in f.parents):\n"
     "        files.add(str(f.relative_to(base)))\n"
     "print(json.dumps(sorted(files)))"),
)


def lmiss_code_closure(bundle_path, config_path=CANDIDATE_V5, root: Path = ROOT) -> tuple[str, ...]:
    """Every repo file (scripts/ and signtranslator/) a fresh Python process loads or opens while candidate v5's plan path makes
    R+P+L's words and frames (``plan_text`` and ``lmiss_form``: the lexical-miss read's ``selection`` and, bound, ``timing_record``
    and ``check_timing``; candidate v4's ``mpack_form`` for the base) for ``LC_CLOSURE_TEXTS`` on the bundle at ``bundle_path``:
    imported modules and opened data files (``_LC_CLOSURE_EDITS``); without this entry point itself. Sorted paths relative to
    ``root``: what ``LC_CODE_PINS`` must pin."""
    script = _CLOSURE_SCRIPT
    for old, new in _LC_CLOSURE_EDITS:
        if script.count(old) != 1:
            raise RuntimeError(f"the closure script no longer holds {old!r} as lmiss_code_closure expects")
        script = script.replace(old, new)
    out = subprocess.run([sys.executable, "-c", script, str(Path(root).resolve()), str(bundle_path), str(config_path),
                          json.dumps(list(LC_CLOSURE_TEXTS))], capture_output=True, text=True, check=True,
                         env=dict(os.environ, OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1"))
    files = json.loads(out.stdout.strip().splitlines()[-1])
    return tuple(f for f in files if f != "scripts/rc_translate.py")


def lmiss_code_pins() -> dict:
    """``{path: SHA-256}`` of ``LC_CODE_PINS``, refused (ValueError) unless the file is the one pinned in code."""
    raw = Path(LC_CODE_PINS).read_bytes()
    if hashlib.sha256(raw).hexdigest() != LC_CODE_PINS_SHA256:
        raise ValueError("not the code pins pinned in code (LC_CODE_PINS_SHA256)")
    body = json.loads(raw)
    if body.get("commit") != LC_CODE_COMMIT or body.get("code_digest") != LC_CODE_DIGEST or not isinstance(body.get("files"), dict) \
            or not body["files"]:
        raise ValueError(f"not the code pins of commit {LC_CODE_COMMIT} (code digest {LC_CODE_DIGEST[:8]})")
    return dict(body["files"])


def lmiss_code_misses(root: Path | None = None) -> list[str]:
    """The files of ``LC_CODE_PINS`` whose bytes here are not the ones the L-confirm read ran (missing or edited). ``root``:
    default ``LC_CODE_ROOT``. Reads bytes only: nothing is imported, so a broken file is a miss, not a crash."""
    root = LC_CODE_ROOT if root is None else root
    try:
        pins = lmiss_code_pins()
    except (OSError, ValueError) as e:
        return [f"{LC_CODE_PINS.name} ({e})"]
    out = []
    for rel, sha in pins.items():
        try:
            if hashlib.sha256((Path(root) / rel).read_bytes()).hexdigest() != sha:
                out.append(rel)
        except OSError:
            out.append(rel)
    return out


def wfreeze_code_pins() -> dict:
    """``{path: SHA-256}`` of ``WF_CODE_PINS``, refused (ValueError) unless the file is the one pinned in code (``WF_CODE_PINS_SHA256``),
    of its kind, with exactly the files and nothing else (no commit field: a commit cannot carry its own hash, review N6)."""
    raw = Path(WF_CODE_PINS).read_bytes()
    if hashlib.sha256(raw).hexdigest() != WF_CODE_PINS_SHA256:
        raise ValueError("not the code pins pinned in code (WF_CODE_PINS_SHA256)")
    body = json.loads(raw)
    if set(body) != {"kind", "files"} or body.get("kind") != "rc0-candidate-v6-code-pins" or not isinstance(body["files"], dict) \
            or not body["files"]:
        raise ValueError("not candidate v6's code pins (kind and files only)")
    return dict(body["files"])


def wfreeze_code_misses(root: Path | None = None) -> list[str]:
    """The files of ``WF_CODE_PINS`` whose bytes here are not the pinned ones (missing or edited); bytes only, nothing imported."""
    root = WF_CODE_ROOT if root is None else root
    try:
        pins = wfreeze_code_pins()
    except (OSError, ValueError) as e:
        return [f"{Path(WF_CODE_PINS).name} ({e})"]
    out = []
    for rel, sha in pins.items():
        try:
            if hashlib.sha256((Path(root) / rel).read_bytes()).hexdigest() != sha:
                out.append(rel)
        except OSError:
            out.append(rel)
    return out


def wfreeze_switch(store, config: dict, store_spec: str = "r2") -> dict:
    """Whether candidate v6 is switched on: candidate v5's switch (``lmiss_switch`` on the pinned candidate v5: its four verdicts) AND the
    wrist freeze read's stage-B verdict (reports/wrist_freeze_rule.md).

    Reads the stage-B verdict only for its identity (``kind``, ``stage``, ``declared_rule_sha256``), ``void``, ``adopted``, ``decision``
    and ``outcome``; no score is read, returned or printed. On only if: ``WF_RULE_SHA256`` and ``WF_VERDICT_SHA256`` are pinned (None
    until the rule is declared and the verdict stored: off); the configuration is the pinned candidate v6 (``CANDIDATE_V6_CONFIG_SHA256``)
    naming the verdict pinned in code; the store is R2, read straight; candidate v5 loads and its switch is on; the freeze's code is byte
    for byte the pinned code (``WF_CODE_PINS``); no void marker stands under the stage-B prefix's ``void/``; the stored verdict's SHA-256 is
    ``WF_VERDICT_SHA256``; it is the declared read's stage B, not void, adopted, decision ``WF_DECISION``, outcome opening with
    ``WF_OUTCOME``. Returns ``{on, reason, key, sha256, store, decision, lmiss}`` (``lmiss``: candidate v5's switch, or None)."""
    m = config["wrist_freeze"]
    v = m["verdict"]
    key = v["key"]
    out = dict(on=False, key=key, sha256=None, store=str(store_spec), decision=list(v["decision"]), lmiss=None)
    if canonical_sha256(config) != CANDIDATE_V6_CONFIG_SHA256:
        return dict(out, reason="the configuration is not the pinned candidate v6 (CANDIDATE_V6_CONFIG_SHA256)")
    if (key, v["kind"]) != (WF_VERDICT_KEY, WF_VERDICT_KIND):
        return dict(out, reason="the configuration does not name the stage-B verdict pinned in code")
    if str(store_spec) not in SWITCH_STORES:
        return dict(out, reason=f"the switch reads the verdicts only from {list(SWITCH_STORES)}, not --store {store_spec}")
    changed = wfreeze_code_misses()                 # bytes only, before anything of the freeze is imported
    try:
        v5, _ = load_config(CANDIDATE_V5, allow_candidate=True)
    except SystemExit as e:
        return dict(out, reason=f"candidate v5, the form FL0.1 is built on, does not load: {e}")
    lmiss = lmiss_switch(store, v5, store_spec)
    out["lmiss"] = lmiss
    if not WF_RULE_SHA256 or not WF_VERDICT_SHA256:
        return dict(out, reason="the wrist freeze read's stage-B verdict is not pinned in code yet (WF_RULE_SHA256, WF_VERDICT_SHA256): "
                                "candidate v6 waits for it")
    if changed:
        return dict(out, reason=f"the freeze's code is not the pinned code (WF_CODE_PINS): {changed[:5]}{' and more' if len(changed) > 5 else ''} differ")
    if not lmiss["on"]:
        return dict(out, reason=f"candidate v5's switch is off: {lmiss['reason']}")
    store = getattr(store, "inner", store)          # never a cached copy: the stored object itself
    prefix = key.rsplit("/", 1)[0]
    if store.list(f"{prefix}/void/"):
        return dict(out, reason=f"a void marker stands under {prefix}/void/: the read is void")
    if not store.exists(key):
        return dict(out, reason="no stage-B verdict is stored")
    raw = store.get(key)
    out["sha256"] = hashlib.sha256(raw).hexdigest()
    if out["sha256"] != WF_VERDICT_SHA256:
        return dict(out, reason="the stored stage-B verdict is not the one pinned in code (WF_VERDICT_SHA256)")
    try:
        verdict = json.loads(raw)
    except json.JSONDecodeError:
        return dict(out, reason="the stored stage-B verdict is not JSON")
    if not isinstance(verdict, dict) or verdict.get("kind") != WF_VERDICT_KIND or verdict.get("stage") != "B" \
            or verdict.get("declared_rule_sha256") != WF_RULE_SHA256:
        return dict(out, reason="the stored object is not the declared wrist freeze read's stage-B verdict")
    if verdict.get("void") is not False:
        return dict(out, reason="the stage-B verdict is void: nothing is adopted, RC0 keeps candidate v5")
    if verdict.get("adopted") is not True:
        return dict(out, reason="the stage-B verdict did not adopt FL0.1: RC0 keeps candidate v5")
    if verdict.get("decision") != list(WF_DECISION) or v["decision"] != list(WF_DECISION):
        return dict(out, reason=f"the stage-B verdict's decision is not {list(WF_DECISION)}")
    outcome = verdict.get("outcome")
    if not (isinstance(outcome, str) and outcome.startswith(WF_OUTCOME)):
        return dict(out, reason=f"the stage-B verdict's outcome does not open with {WF_OUTCOME!r}")
    return dict(out, on=True, reason="the wrist freeze read's stage B adopted FL0.1 (the left-margin freeze), and candidate v5's four "
                                     "verdicts stand")


def negnmm_code_pins() -> dict:
    """``{path: SHA-256}`` of ``GR_CODE_PINS``, refused (ValueError) unless the file is the one pinned in code (``GR_CODE_PINS_SHA256``),
    of its kind, with exactly the files and nothing else."""
    raw = Path(GR_CODE_PINS).read_bytes()
    if hashlib.sha256(raw).hexdigest() != GR_CODE_PINS_SHA256:
        raise ValueError("not the code pins pinned in code (GR_CODE_PINS_SHA256)")
    body = json.loads(raw)
    if set(body) != {"kind", "files"} or body.get("kind") != "rc0-candidate-v7b-code-pins" or not isinstance(body["files"], dict) \
            or not body["files"]:
        raise ValueError("not candidate v7b's code pins (kind and files only)")
    return dict(body["files"])


def negnmm_code_misses(root: Path | None = None) -> list[str]:
    """The files of ``GR_CODE_PINS`` whose bytes here are not the pinned ones (missing or edited); bytes only, nothing imported."""
    root = GR_CODE_ROOT if root is None else root
    try:
        pins = negnmm_code_pins()
    except (OSError, ValueError) as e:
        return [f"{Path(GR_CODE_PINS).name} ({e})"]
    out = []
    for rel, sha in pins.items():
        try:
            if hashlib.sha256((Path(root) / rel).read_bytes()).hexdigest() != sha:
                out.append(rel)
        except OSError:
            out.append(rel)
    return out


def negnmm_switch(store, config: dict, store_spec: str = "r2") -> dict:
    """Whether candidate v7b is switched on: candidate v6's switch (``wfreeze_switch`` on the pinned candidate v6: its five verdicts) AND
    the grammar read's verdict (reports/grammar_read_rule.md).

    Reads the verdict only for its identity (``kind``, ``phase``, ``rule_sha256``) and ``n1.adopted``; no score is read, returned or
    printed. On only if: ``GR_RULE_SHA256`` and ``GR_VERDICT_SHA256`` are pinned (None until the verdict is stored and checked: off); the
    configuration is the pinned candidate v7b (``CANDIDATE_V7B_CONFIG_SHA256``) naming the verdict pinned in code; the store is R2, read
    straight; candidate v6 loads and its switch is on; N1's code is byte for byte the pinned code (``GR_CODE_PINS``); the stored verdict's
    SHA-256 is ``GR_VERDICT_SHA256``; it is the declared grammar read's verdict and adopts N1. Returns ``{on, reason, key, sha256, store,
    lever, wfreeze}`` (``wfreeze``: candidate v6's switch, or None)."""
    m = config["negation_nmm"]
    v = m["verdict"]
    key = v["key"]
    out = dict(on=False, key=key, sha256=None, store=str(store_spec), lever=v.get("lever"), wfreeze=None)
    if canonical_sha256(config) != CANDIDATE_V7B_CONFIG_SHA256:
        return dict(out, reason="the configuration is not the pinned candidate v7b (CANDIDATE_V7B_CONFIG_SHA256)")
    if (key, v["kind"]) != (GR_VERDICT_KEY, GR_VERDICT_KIND):
        return dict(out, reason="the configuration does not name the grammar read's verdict pinned in code")
    if str(store_spec) not in SWITCH_STORES:
        return dict(out, reason=f"the switch reads the verdicts only from {list(SWITCH_STORES)}, not --store {store_spec}")
    changed = negnmm_code_misses()                  # bytes only, before anything of N1 is imported
    try:
        v6, _ = load_config(CANDIDATE_V6, allow_candidate=True)
    except SystemExit as e:
        return dict(out, reason=f"candidate v6, the form N1 is built on, does not load: {e}")
    wf = wfreeze_switch(store, v6, store_spec)
    out["wfreeze"] = wf
    if not GR_RULE_SHA256 or not GR_VERDICT_SHA256:
        return dict(out, reason="the grammar read's verdict is not pinned in code yet (GR_RULE_SHA256, GR_VERDICT_SHA256): "
                                "candidate v7b waits for it")
    if changed:
        return dict(out, reason=f"N1's code is not the pinned code (GR_CODE_PINS): {changed} differ")
    if not wf["on"]:
        return dict(out, reason=f"candidate v6's switch is off: {wf['reason']}")
    store = getattr(store, "inner", store)          # never a cached copy: the stored object itself
    if not store.exists(key):
        return dict(out, reason="no grammar read verdict is stored")
    raw = store.get(key)
    out["sha256"] = hashlib.sha256(raw).hexdigest()
    if out["sha256"] != GR_VERDICT_SHA256:
        return dict(out, reason="the stored grammar read verdict is not the one pinned in code (GR_VERDICT_SHA256)")
    try:
        verdict = json.loads(raw)
    except json.JSONDecodeError:
        return dict(out, reason="the stored grammar read verdict is not JSON")
    if not isinstance(verdict, dict) or verdict.get("kind") != GR_VERDICT_KIND or verdict.get("phase") != "decide" \
            or verdict.get("rule_sha256") != GR_RULE_SHA256:
        return dict(out, reason="the stored object is not the declared grammar read's verdict")
    if not isinstance(verdict.get("n1"), dict) or verdict["n1"].get("adopted") is not True:
        return dict(out, reason="the grammar read did not adopt N1: RC0 keeps candidate v6")
    return dict(out, on=True, reason="the grammar read adopted N1 (the negation headshake), and candidate v6's five verdicts stand")


def config_switch(store, config: dict, store_spec: str = "r2") -> dict:
    """The switch of a switched configuration: five reads' for candidate v6, four for candidate v5, three for candidate v4, two for
    candidate v3, the timed read's for candidate v2, the stacked read's otherwise; six for candidate v7b."""
    if is_negnmm(config):
        return negnmm_switch(store, config, store_spec)
    if is_wfreeze(config):
        return wfreeze_switch(store, config, store_spec)
    if is_lmiss(config):
        return lmiss_switch(store, config, store_spec)
    if is_mpack(config):
        return mpack_switch(store, config, store_spec)
    if is_tstar(config):
        return tstar_switch(store, config, store_spec)
    return timed_switch(store, config, store_spec) if is_timed(config) else stacked_switch(store, config, store_spec)


def pinned_candidate_sha256(config: dict) -> str:
    """The canonical SHA-256 a switched configuration named by an alias must have."""
    if is_negnmm(config):
        return CANDIDATE_V7B_CONFIG_SHA256
    if is_wfreeze(config):
        return CANDIDATE_V6_CONFIG_SHA256
    if is_lmiss(config):
        return CANDIDATE_V5_CONFIG_SHA256
    if is_mpack(config):
        return CANDIDATE_V4_CONFIG_SHA256
    if is_tstar(config):
        return CANDIDATE_V3_CONFIG_SHA256
    return CANDIDATE_V2_CONFIG_SHA256 if is_timed(config) else CANDIDATE_CONFIG_SHA256


def pin_name(config: dict) -> str:
    return ("CANDIDATE_V7B_CONFIG_SHA256" if is_negnmm(config) else "CANDIDATE_V6_CONFIG_SHA256" if is_wfreeze(config) else "CANDIDATE_V5_CONFIG_SHA256" if is_lmiss(config) else "CANDIDATE_V4_CONFIG_SHA256" if is_mpack(config) else "CANDIDATE_V3_CONFIG_SHA256" if is_tstar(config)
            else "CANDIDATE_V2_CONFIG_SHA256" if is_timed(config) else "CANDIDATE_CONFIG_SHA256")


def switch_source(config: dict) -> str:
    """The verdict(s) a switched configuration is switched on by, as the messages name them."""
    if is_negnmm(config):
        return ("grammar read, wrist freeze read stage B, L-confirm read, meaning pack read, timing floor and cap read and timed vocabulary "
                "read verdicts")
    if is_wfreeze(config):
        return "wrist freeze read stage B, L-confirm read, meaning pack read, timing floor and cap read and timed vocabulary read verdicts"
    if is_lmiss(config):
        return "L-confirm read, meaning pack read, timing floor and cap read and timed vocabulary read verdicts"
    if is_mpack(config):
        return "meaning pack read, timing floor and cap read and timed vocabulary read verdicts"
    if is_tstar(config):
        return "timing floor and cap read and timed vocabulary read verdicts"
    return "timed vocabulary read verdict" if is_timed(config) else "stacked verdict"


def switch_chain(switch: dict) -> list[dict]:
    """The verdicts a switch read, outermost first: the switch's own (candidate v6's stage-B verdict, or candidate v5's
    L-confirm verdict), then candidate v5's (``lmiss``, under candidate v6), candidate v4's (``mpack``), candidate v3's (``tstar``),
    then candidate v2's (``timed``)."""
    out, s = [switch], switch
    for k in ("wfreeze", "lmiss", "mpack", "tstar", "timed"):
        if s.get(k):
            out.append(s[k])
            s = s[k]
    return out


def load_switched(spec, *, allow_candidate: bool, store_factory, store_spec: str = "r2",
                  require_switch: bool = False) -> tuple[dict, str, dict | None, dict | None]:
    """(configuration, file SHA-256, switch, fallback) for ``translate``.

    A configuration without ``switch`` loads as ``load_config`` does. One with a switch runs as RC0's candidate only
    when its switch says on (``config_switch``: ``stacked_switch`` for candidate v1, ``timed_switch`` for candidate v2,
    ``tstar_switch`` for candidate v3, i.e. both the timed and the T* verdicts, ``mpack_switch`` for candidate v4, i.e. those
    two and the meaning pack verdict, ``lmiss_switch`` for candidate v5, i.e. those three and the L-confirm verdict,
    ``wfreeze_switch`` for candidate v6, i.e. candidate v5's switch and the wrist freeze read's stage-B verdict; no
    ``--allow-candidate`` needed). Candidate v5 is refused outright while ``LC_VERDICT_SHA256`` is None (unless
    ``--allow-candidate``). Otherwise, named by its alias (``--config rc0-candidate``, ``rc0-candidate-v2``,
    ``rc0-candidate-v3``, ``rc0-candidate-v4``, ``rc0-candidate-v5``, ``rc0-candidate-v6`` or ``rc0``, which names candidate v6) it
    falls back, with a message on stderr and ``fallback`` in the record: candidate v6 to candidate v5 through candidate v5's alias,
    so candidate v5's own chain runs if its switch is off too (``fallback.to`` the configuration that ran, ``fallback.path`` its
    file, ``fallback.then`` candidate v5's own fallback); candidate v5 to candidate v4 when candidate v4's switch is on (``fallback.to``
    ``rc0-candidate-v4``), else on as candidate v4 would (if candidate v4 does not even load, to the official configuration);
    candidate v4 (or v5) to candidate v3 when candidate v3's switch is on (``fallback.to`` ``rc0-candidate-v3``); candidate v4 or v3 to candidate v2 when the timed verdict still switches v2 on
    (``fallback.to`` ``rc0-candidate-v2``); else, like every other candidate, to the official configuration (``fallback.to``
    ``official``; the meaning guard stays on). Named by its path it is refused, unless ``--allow-candidate`` runs it as an
    unswitched candidate. A file whose canonical hash is not its pin (``CANDIDATE_CONFIG_SHA256``,
    ``CANDIDATE_V2_CONFIG_SHA256``, ``CANDIDATE_V3_CONFIG_SHA256``, ``CANDIDATE_V4_CONFIG_SHA256``,
    ``CANDIDATE_V5_CONFIG_SHA256``: an edited candidate) is refused by its alias.
    ``require_switch`` (``--require-switch``): stop with a non-zero exit instead of falling back or running unswitched."""
    path = config_path(spec)
    c, sha = load_config(path, allow_candidate=True)
    if "switch" not in c:
        if require_switch:
            raise SystemExit(f"--require-switch: {path} ({c['name']}) has no switch")
        if not allow_candidate:
            c, sha = load_config(path)
        return c, sha, None, None
    if str(spec) in CONFIG_ALIASES and canonical_sha256(c) != pinned_candidate_sha256(c):
        raise SystemExit(f"{path} is not the pinned candidate configuration ({pin_name(c)}): an edited "
                         "candidate file is refused")
    if is_lmiss(c) and not LC_VERDICT_SHA256 and not allow_candidate:
        raise SystemExit(f"{path} ({c['name']}) is refused: candidate v5 runs only after the L-confirm read's verdict is stored "
                         "and its SHA-256 pinned in code (LC_VERDICT_SHA256 is not set); --config rc0 runs candidate v4, or give "
                         "--allow-candidate to run candidate v5 as an unswitched candidate (the record says so)")
    switch = config_switch(store_factory(), c, store_spec)
    if require_switch and not switch["on"]:
        raise SystemExit(f"--require-switch: {path} ({c['name']}) is not switched on: {switch['reason']}")
    if switch["on"] or allow_candidate:
        return c, sha, switch, None
    if str(spec) in CONFIG_ALIASES and is_negnmm(c):    # candidate v7b without the grammar verdict: candidate v6 first, then v6's chain
        message = (f"{spec} ({c['name']}) is not switched on: {switch['reason']} ({switch['key']}). Falling back to RC0 candidate v6 "
                   f"({CANDIDATE_V6}): N1, the negation headshake, is off; everything of candidate v6 stays as its own switch allows.")
        print(message, file=sys.stderr, flush=True)
        c6, sha6, switch6, fb6 = load_switched("rc0-candidate-v6", allow_candidate=False, store_factory=store_factory,
                                               store_spec=store_spec)
        return c6, sha6, switch6, dict(requested=str(spec), requested_name=c["name"], requested_path=str(path), requested_file_sha256=sha,
                                       switch=switch, message=message, to=c6["name"], path=fb6["path"] if fb6 else str(CANDIDATE_V6),
                                       then=fb6)
    if str(spec) in CONFIG_ALIASES and is_wfreeze(c):   # candidate v6 without the stage-B verdict: candidate v5 first, then v5's chain
        message = (f"{spec} ({c['name']}) is not switched on: {switch['reason']} ({switch['key']}). Falling back to RC0 candidate v5 "
                   f"({CANDIDATE_V5}): FL0.1, the left-margin freeze, is off; everything of candidate v5 stays as its own switch allows.")
        print(message, file=sys.stderr, flush=True)
        c5, sha5, switch5, fb5 = load_switched("rc0-candidate-v5", allow_candidate=False, store_factory=store_factory,
                                               store_spec=store_spec)
        return c5, sha5, switch5, dict(requested=str(spec), requested_name=c["name"], requested_path=str(path), requested_file_sha256=sha,
                                       switch=switch, message=message, to=c5["name"], path=fb5["path"] if fb5 else str(CANDIDATE_V5),
                                       then=fb5)
    if str(spec) in CONFIG_ALIASES:
        inner, why = switch, f"{switch['reason']} ({switch['key']})"
        if is_lmiss(c):                        # candidate v5 without the L-confirm verdict: candidate v4, on by its own
            inner = switch.get("mpack")
            if inner is None:
                try:
                    v4c = load_config(CANDIDATE_V4, allow_candidate=True)[0]
                except SystemExit as e:        # candidate v4 does not load: nothing of its chain can run
                    v4c, inner = None, dict(on=False, key=str(CANDIDATE_V4), reason=f"candidate v4 does not load: {e}")
                if v4c is not None:
                    inner = mpack_switch(store_factory(), v4c, store_spec)
            if inner["on"]:
                message = (f"{spec} ({c['name']}) is not switched on: {why}. Falling back to RC0 candidate v4 "
                           f"({CANDIDATE_V4}): lever L (the irregular table and concept map v2.1) is off; the finger filter, the "
                           "timed vocabulary fixes, the timing floor and cap, the meaning pack P and the meaning guard stay on "
                           "(candidate v4 is switched on by the meaning pack read's, the timing floor and cap read's and the timed "
                           "vocabulary read's verdicts).")
                print(message, file=sys.stderr, flush=True)
                v4, v4_sha = load_config(CANDIDATE_V4, allow_candidate=True)
                return v4, v4_sha, inner, dict(requested=str(spec), requested_name=c["name"], requested_path=str(path),
                                               requested_file_sha256=sha, switch=switch, message=message,
                                               to=v4["name"], path=str(CANDIDATE_V4))
            why += f"; candidate v4's switch is off too: {inner['reason']} ({inner['key']})"
        tstar = inner.get("tstar") if is_mpack(c) else None
        if tstar and tstar["on"]:              # candidate v4 without the meaning pack verdict: candidate v3, on by its own
            message = (f"{spec} ({c['name']}) is not switched on: {why}. Falling back to RC0 "
                       f"candidate v3 ({CANDIDATE_V3}): the meaning pack P (the modality mapping with its CANNOT fallback) "
                       "is off; the finger filter, the timed vocabulary fixes, the timing floor and cap and the meaning guard "
                       "stay on (candidate v3 is switched on by the timing floor and cap read's and the timed vocabulary "
                       "read's verdicts).")
            print(message, file=sys.stderr, flush=True)
            v3, v3_sha = load_config(CANDIDATE_V3, allow_candidate=True)
            return v3, v3_sha, tstar, dict(requested=str(spec), requested_name=c["name"], requested_path=str(path),
                                           requested_file_sha256=sha, switch=switch, message=message,
                                           to=v3["name"], path=str(CANDIDATE_V3))
        timed = (tstar or {}).get("timed") if is_mpack(c) else switch.get("timed") if is_tstar(c) else None
        if timed and timed["on"]:              # candidate v3 (or v4, v5) without T*'s verdict: candidate v2, on by its own
            if is_mpack(c):
                note = (("lever L, " if is_lmiss(c) else "") + "the meaning pack and the timing floor and cap are off: V_t's "
                        "timing on candidate v2's words")
            else:
                note = "V_t's timing without the floor and cap"
            message = (f"{spec} ({c['name']}) is not switched on: {why}. Falling back to RC0 "
                       f"candidate v2 ({CANDIDATE_V2}): {note}; the finger filter, the timed vocabulary fixes and the "
                       "meaning guard stay on (candidate v2 is switched on by the timed vocabulary read's verdict).")
            print(message, file=sys.stderr, flush=True)
            v2, v2_sha = load_config(CANDIDATE_V2, allow_candidate=True)
            return v2, v2_sha, timed, dict(requested=str(spec), requested_name=c["name"], requested_path=str(path),
                                           requested_file_sha256=sha, switch=switch, message=message,
                                           to=v2["name"], path=str(CANDIDATE_V2))
        off = ("the finger filter, the timed vocabulary fixes, the timing floor and cap, the meaning pack and lever L are off"
               if is_lmiss(c) else
               "the finger filter, the timed vocabulary fixes, the timing floor and cap and the meaning pack are off"
               if is_mpack(c) else
               "the finger filter, the timed vocabulary fixes and the timing floor and cap are off" if is_tstar(c) else
               "the finger filter and the timed vocabulary fixes are off" if is_timed(c) else
               "the finger filter, the vocabulary fixes and the NMM layer are off")
        message = (f"{spec} ({c['name']}) is not switched on: {why}. Falling back to the "
                   f"official configuration ({DEFAULT_CONFIG}); the meaning guard stays on (it reads the plan only), and "
                   f"{off}.")
        print(message, file=sys.stderr, flush=True)
        official, official_sha = load_config(DEFAULT_CONFIG)
        return official, official_sha, None, dict(requested=str(spec), requested_name=c["name"], requested_path=str(path),
                                                  requested_file_sha256=sha, switch=switch, message=message,
                                                  to="official", path=str(DEFAULT_CONFIG))
    if is_negnmm(c):
        raise SystemExit(f"{path} ({c['name']}) is a candidate switched on only by the grammar read's verdict together with candidate v6's "
                         f"five, which do not switch it on: {switch['reason']}; --config rc0-candidate-v7b falls back to candidate v6 (then "
                         "its chain), or give --allow-candidate to run it as an unswitched candidate (the record says so)")
    if is_wfreeze(c):
        raise SystemExit(f"{path} ({c['name']}) is a candidate switched on only by the wrist freeze read's stage-B verdict together with "
                         f"candidate v5's four, which do not switch it on: {switch['reason']}; --config rc0-candidate-v6 falls back to "
                         "candidate v5 (then its chain), or give --allow-candidate to run it as an unswitched candidate (the record says so)")
    if is_lmiss(c):
        raise SystemExit(f"{path} ({c['name']}) is a candidate switched on only by the L-confirm read's verdict together with "
                         f"candidate v4's three, which do not switch it on: {switch['reason']}; --config rc0-candidate-v5 falls "
                         "back to candidate v4, v3, v2 or the official configuration, or give --allow-candidate to run it as an "
                         "unswitched candidate (the record says so)")
    if is_mpack(c):
        raise SystemExit(f"{path} ({c['name']}) is a candidate switched on only by the meaning pack read's, the timing floor "
                         f"and cap read's and the timed vocabulary read's verdicts together, which do not switch it on: "
                         f"{switch['reason']}; --config rc0 (or rc0-candidate-v4) falls back to candidate v3, candidate v2 "
                         "or the official configuration, or give --allow-candidate to run it as an unswitched candidate "
                         "(the record says so)")
    if is_tstar(c):
        raise SystemExit(f"{path} ({c['name']}) is a candidate switched on only by both the timed vocabulary read's and the "
                         f"timing floor and cap read's verdicts, which do not switch it on: {switch['reason']}; --config "
                         "rc0-candidate-v3 falls back to candidate v2 or the official configuration, or give "
                         "--allow-candidate to run it as an unswitched candidate (the record says so)")
    if is_timed(c):
        raise SystemExit(f"{path} ({c['name']}) is a candidate switched on only by the timed vocabulary read's verdict, "
                         f"which does not switch it on: {switch['reason']}; --config rc0-candidate-v2 falls back to the "
                         "official configuration, or give --allow-candidate to run it as an unswitched candidate "
                         "(the record says so)")
    raise SystemExit(f"{path} ({c['name']}) is a candidate switched on only by the stacked verdict, which does not switch "
                     f"it on: {switch['reason']}; --config rc0-candidate falls back to the official configuration, or "
                     "give --allow-candidate to run it as an unswitched candidate (the record says so)")


# ---- stores --------------------------------------------------------------------------------------------------------

class CachingStore:
    """Read-only view of a store whose objects are kept on local disk by key (callers check every pinned hash).
    ``put`` is refused: this entry point writes to the store only through ``upload_demo``'s explicit prefix."""

    def __init__(self, inner, directory: Path):
        self.inner, self.directory = inner, Path(directory)

    def _path(self, key) -> Path:
        return self.directory / hashlib.sha256(key.encode()).hexdigest()

    def get(self, key):
        p = self._path(key)
        if p.exists():
            return p.read_bytes()
        data = self.inner.get(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, p)
        return data

    def exists(self, key):
        return self._path(key).exists() or self.inner.exists(key)

    def list(self, prefix):
        """The inner store's keys under ``prefix`` (never cached: a void marker written later must be seen)."""
        return self.inner.list(prefix)

    def put(self, *a, **k):
        raise RuntimeError("read-only: rc_translate.py writes nothing to the store here")


def open_store(spec: str, work_dir: Path):
    from train_text_to_motion import make_store
    return CachingStore(make_store(spec), work_dir / "objects")


def pinned_json(store, key: str, sha: str):
    payload = store.get(key)
    if hashlib.sha256(payload).hexdigest() != sha:
        raise SystemExit(f"{key} does not match its pinned SHA-256")
    return json.loads(payload)


# ---- bundle --------------------------------------------------------------------------------------------------------

def check_cache_settings(settings: dict, config: dict) -> None:
    """Stop unless a word cache was built with the configuration's recipe and vocabulary."""
    w, v = config["words"], config["vocabulary"]
    want = dict(checkpoint_key=w["generator_checkpoint_key"], generator_mix_sha256=w["generator_mix_sha256"],
                guidance=w["guidance"], part_temperature=w["part_temperature"], recognizer_run=w["scorer"],
                recognizer_checkpoint=w["scorer_checkpoint_key"], samples=w["samples"],
                vocabulary_mix=dict(key=v["mix_key"], sha256=v["mix_sha256"]), corpora=list(v["corpora"]))
    wrong = [k for k, x in want.items() if settings.get(k) != x]
    if bool(settings.get("no_decoder_gains")) == bool(w["decoder_gains"]):
        wrong.append("decoder_gains")
    if w["best_of"] not in [int(n) for n in settings.get("choose", ())]:
        wrong.append("choose")
    if settings.get("vocabulary_extra"):
        wrong.append("vocabulary_extra")
    if wrong:
        raise SystemExit(f"a word cache differs from the configuration in {wrong}")


def cache_words(store, caches: list, config: dict) -> dict:
    """{entry: the chosen sample (key, sha, seed, index, score, scorer, label, cache)} of the caches, in order; an entry
    held by two caches must have the same chosen sample in both."""
    n = str(config["words"]["best_of"])
    out = {}
    for c in caches:
        index = pinned_json(store, c["key"], c["sha256"])
        check_cache_settings(index["settings"], config)
        for row in index["entries"]:
            pick = row["chosen"][n]
            word = dict(state_key=pick["state_key"], state_sha256=pick["state_sha256"], seed=pick["seed"], index=pick["index"],
                        score=pick["score"], scorer=row["scorer"], label=row["label"], seconds=row["seconds"], cache=c["key"])
            old = out.get(row["entry"])
            if old is not None and old["state_sha256"] != word["state_sha256"]:
                raise SystemExit(f"{row['entry']}: the caches hold different chosen samples ({old['cache']}, {c['key']})")
            out.setdefault(row["entry"], word)
    return out


def check_object(store, key: str, sha: str) -> bytes:
    data = store.get(key)
    if hashlib.sha256(data).hexdigest() != sha:
        raise SystemExit(f"{key} does not match the configured SHA-256")
    return data


def bundle_body_sha256(bundle: dict) -> str:
    return canonical_sha256({k: v for k, v in bundle.items() if k != "sha256"})


def build_bundle(store, config: dict, config_sha: str, *, fit_store=None) -> dict:
    """Everything the plan and the composition read from the evaluation manifest and the stage-2 fit, each checked
    against the configuration (module docstring). ``fit_store``: the store ``round15_stage2_fit.fit_model`` reads."""
    import gc
    import round15_stage2_fit as fit
    from signtranslator.generation.compositional import training_vocabulary
    from signtranslator.generation.composition_v2 import fit_duration_model
    from s2_lib import load_manifest_at
    v = config["vocabulary"]
    corpora = tuple(v["corpora"])
    model, prep = fit.fit_model(fit_store or store, v["mix_key"], v["mix_sha256"], corpora)
    if model["sha256"] != config["stage2_model_sha256"]:
        raise SystemExit(f"the stage-2 model is {model['sha256']}, not the configured {config['stage2_model_sha256']}")
    vocab = prep["vocab"]
    del prep
    gc.collect()
    manifest = load_manifest_at(store, v["mix_key"], v["mix_sha256"])
    if training_vocabulary(manifest, corpora) != vocab:
        raise SystemExit("the vocabulary differs between the stage-2 fit and the manifest")
    fractions = fit.sign_fractions(manifest, vocab)
    duration = fit_duration_model(manifest)
    del manifest
    gc.collect()
    pin = config["duration_model"]
    if (duration["partition"], duration["intercept"], duration["slope"], duration["records"]) != \
            ("train", pin["intercept"], pin["slope"], pin["records"]):
        raise SystemExit(f"the duration model is {duration}, not the configured {pin}")
    check_object(store, config["words"]["decoder_gains_key"], config["words"]["decoder_gains_sha256"])
    check_object(store, f"training-runs/{config['words']['scorer']}/best.json", config["words"]["scorer_run_sha256"])
    words = cache_words(store, config["words"]["caches"], config)
    outside = sorted(set(words) - set(vocab))
    if outside:
        raise SystemExit(f"the word caches hold entries outside the vocabulary: {outside[:5]}")
    draws = None
    if config["draw_consensus"]:
        draws = [cache_words(store, caches, config) for caches in config["draw_consensus"]["draws"]]
    if "finger_filter" in config:
        check_finger_verdict(store, config["finger_filter"])
    expansion = gate_expansion(store, config["vocabulary_gate"], vocab) if "vocabulary_gate" in config else None
    entries = fractions["entries"]
    if expansion:                       # the admitted entries' cores take the pooled fraction (stacked_read.bundle)
        entries = {k: v for k, v in entries.items() if k not in expansion["extra_vocab"]}
    bundle = dict(kind=BUNDLE_KIND, schema_version=1, config_name=config["name"], config_sha256=canonical_sha256(config),
                  config_file_sha256=config_sha, vocabulary=vocab, stage2_model=model,
                  fractions=dict(entries=entries, all=list(fractions["all"]), clips=fractions["clips"]),
                  duration_model=duration, words=words, draws=draws)
    if expansion:                       # only a V configuration's bundle has the key: the official bundle is unchanged
        bundle["expansion"] = expansion
    if "meaning_pack" in config:        # only candidate v4's bundle has the key: P's fix targets (both gates' union)
        bundle["meaning_pack"] = mpack_union(store, config, expansion)
    if "lexical_miss" in config:        # only candidate v5's bundle has the key: L's form and the frozen lever's identity
        bundle["lexical_miss"] = lmiss_bundle(config)
    bundle["sha256"] = bundle_body_sha256(bundle)
    return bundle


def check_finger_verdict(store, f: dict) -> dict:
    """W2(b)'s stored verdict, pinned by SHA-256: its declared read, not void, adopting the configured filter on the
    configured base. Reads only those fields."""
    v = f["verdict"]
    verdict = pinned_json(store, v["key"], v["sha256"])
    got = {k: verdict.get(k) for k in ("kind", "declared_rule_sha256", "adopted")}
    if got != {k: v[k] for k in got} or verdict.get("void") is not False or verdict.get("base_arm") != v["base_arm"]:
        raise SystemExit(f"{v['key']} does not adopt filter {v['adopted']} on {v['base_arm']} under the declared rule")
    return verdict


def gate_expansion(store, g: dict, vocab: dict) -> dict:
    """V's selection options from the stored gate (``vocab_gate.expansion_options`` without spelling), pinned by
    SHA-256: the free fixes (contractions, digits) on the gate's G1 targets and the admitted entries at the gate's
    seconds. Refused: another object, a void gate or one with a void marker, a smoke, spelling allowed (this entry point
    does not fingerspell), an admitted list that is not its own hash or overlaps the vocabulary."""
    gate = pinned_json(store, g["key"], g["sha256"])
    if gate.get("kind") != g["kind"] or gate.get("smoke") is not False or gate.get("void") is not False:
        raise SystemExit(f"{g['key']} is not a stored, non-void gate measurement")
    prefix = g["key"].rsplit("/", 1)[0]
    if store.list(f"{prefix}/void/"):
        raise SystemExit(f"{g['key']}: a void marker stands under {prefix}/void/: the gate is void")
    if gate.get("spelling_allowed") is not False:
        raise SystemExit(f"{g['key']} allows spelling: this entry point does not fingerspell")
    admitted = gate["admitted"]
    if canonical_sha256(admitted) != gate.get("admitted_sha256") or gate["admitted_sha256"] != g["admitted_sha256"]:
        raise SystemExit(f"{g['key']}: the admitted entries are not the pinned list")
    if set(admitted) & set(vocab):
        raise SystemExit(f"{g['key']}: admitted entries already in the vocabulary: {sorted(set(admitted) & set(vocab))[:5]}")
    return dict(gate_key=g["key"], gate_sha256=g["sha256"], contractions=True, digits=True,
                fix_targets=sorted(gate["fix_targets"]), extra_vocab={k: float(s) for k, s in sorted(admitted.items())})


def mpack_union(store, config: dict, expansion: dict) -> dict:
    """P's fix targets: gate v1's (``expansion``, from the pinned gate) united with gate v2's, as
    ``vocab_gate_v2.union_gates`` unites them for the meaning pack read (``modality_read.gates``). Gate v2 is pinned by
    SHA-256 and refused if void (or a void marker stands under its prefix), a smoke, of another kind, extending another gate
    than the configuration's gate v1, admitting an entry, deciding spelling, or holding fix targets that are not their own
    hash. The union must have the read plan's SHA-256 (``meaning_pack.fix_targets.union_sha256``)."""
    m = config["meaning_pack"]
    g2, g1 = m["fix_targets"]["gate_v2"], config["vocabulary_gate"]
    gate = pinned_json(store, g2["key"], g2["sha256"])
    if gate.get("kind") != g2["kind"] or gate.get("smoke") is not False or gate.get("void") is not False:
        raise SystemExit(f"{g2['key']} is not a stored, non-void gate v2")
    prefix = g2["key"].rsplit("/", 1)[0]
    if store.list(f"{prefix}/void/"):
        raise SystemExit(f"{g2['key']}: a void marker stands under {prefix}/void/: gate v2 is void")
    if gate.get("extends") != dict(key=g1["key"], sha256=g1["sha256"]):
        raise SystemExit(f"{g2['key']} extends another gate than this configuration's gate v1")
    if gate.get("admitted") or gate.get("spelling_allowed") is not False:
        raise SystemExit(f"{g2['key']}: gate v2 admits no entry and decides no spelling")
    if not isinstance(gate.get("fix_targets"), list) or canonical_sha256(gate["fix_targets"]) != gate.get("fix_targets_sha256"):
        raise SystemExit(f"{g2['key']}: its fix targets are not their own hash")
    union = sorted(set(expansion["fix_targets"]) | set(gate["fix_targets"]))
    if canonical_sha256(union) != m["fix_targets"]["union_sha256"]:
        raise SystemExit("the union of gate v1's and gate v2's fix targets is not the meaning pack read's (union_sha256)")
    return dict(components=list(m["components"]), form=m["form"], gate_v2_key=g2["key"], gate_v2_sha256=g2["sha256"],
                gate_v2_fix_targets=sorted(gate["fix_targets"]), fix_targets=union, fix_targets_sha256=canonical_sha256(union))


def lmiss_bundle(config: dict) -> dict:
    """L's part of candidate v5's bundle: the form and targets, the concept map's and irregular table's identity, checked against
    the files here (``lexical_miss.CONCEPT_FILE`` and ``lexical_miss.IRREGULAR``); refused if they are not the frozen lever."""
    from signtranslator.generation import lexical_miss as L
    m = config["lexical_miss"]
    concept = hashlib.sha256(Path(L.CONCEPT_FILE).read_bytes()).hexdigest()
    if Path(L.CONCEPT_FILE).resolve() != (ROOT / m["concept_map"]["file"]).resolve() or concept != m["concept_map"]["sha256"]:
        raise SystemExit(f"the concept map here ({concept[:12]}) is not lever L's frozen concept map v2.1")
    if canonical_sha256(L.IRREGULAR) != m["irregular_sha256"]:
        raise SystemExit("the irregular table here is not lever L's frozen table")
    return dict(form=m["form"], targets=m["targets"], concept_map_sha256=concept, irregular_sha256=m["irregular_sha256"])


def without_lmiss(bundle: dict) -> dict:
    """Candidate v5's bundle seen as candidate v4's (no ``lexical_miss``): candidate v4's plan path on the same resources."""
    return {k: v for k, v in bundle.items() if k != "lexical_miss"}


def expansion_options(bundle: dict) -> dict | None:
    """``round15_compose_eval.stage1_selection``'s ``expansion`` (``vocabulary_expansion.expanded_selection``'s options)
    of a V bundle; None (the official selection) otherwise."""
    e = bundle.get("expansion")
    if not e:
        return None
    return dict(contractions=e["contractions"], digits=e["digits"], fix_targets=frozenset(e["fix_targets"]),
                extra_vocab=dict(e["extra_vocab"]) or None)


def vocabulary_of(bundle: dict) -> dict:
    """Every entry's typical seconds: the vocabulary, and a V bundle's admitted entries (``stacked_read.resources``)."""
    e = bundle.get("expansion")
    return dict(bundle["vocabulary"], **e["extra_vocab"]) if e else bundle["vocabulary"]


def plan_model(bundle: dict) -> dict:
    """The stage-2 model the word plan reads: the model itself, or for a V bundle the model without annotated timing for
    the admitted entries (a new entry's timing is its own: ``stacked_read.bundle``)."""
    e = bundle.get("expansion")
    m = bundle["stage2_model"]
    if not e:
        return m
    return dict(m, timing=dict(m["timing"], annotated={k: v for k, v in m["timing"]["annotated"].items()
                                                       if k not in e["extra_vocab"]}))


def load_bundle(path: Path, config: dict) -> dict:
    bundle = json.loads(Path(path).read_text())
    if bundle.get("kind") != BUNDLE_KIND or bundle.get("sha256") != bundle_body_sha256(bundle):
        raise SystemExit(f"{path}: not an intact bundle")
    if bundle["config_sha256"] != canonical_sha256(config):
        raise SystemExit(f"{path} was built for another configuration ({bundle['config_name']})")
    import round15_stage2_fit as fit
    fit.check_model(bundle["stage2_model"])
    if bundle["stage2_model"]["sha256"] != config["stage2_model_sha256"]:
        raise SystemExit(f"{path}: its stage-2 model is not the configured {config['stage2_model_sha256'][:12]}")
    d, pin = bundle["duration_model"], config["duration_model"]
    if (d.get("partition"), d.get("intercept"), d.get("slope"), d.get("records")) != \
            ("train", pin["intercept"], pin["slope"], pin["records"]):
        raise SystemExit(f"{path}: its duration fit is not the configured {pin}")
    return bundle


def bundle_path(work_dir: Path, config: dict) -> Path:
    return work_dir / "bundles" / f"{config['name']}-{canonical_sha256(config)[:16]}.json"


def ensure_bundle(args, config, config_sha, store) -> tuple[dict, Path]:
    path = Path(args.bundle) if args.bundle else bundle_path(args.work_dir, config)
    if not path.exists():
        if args.bundle:
            raise SystemExit(f"{path} does not exist")
        print(f"building the bundle for {config['name']} (once; reads the store) ...", file=sys.stderr, flush=True)
        import asllrp_gloss_corpus as agc
        fit_store = CachingStore(agc._store(args.store), args.work_dir / "objects") if args.store == "r2" else store
        bundle = build_bundle(store, config, config_sha, fit_store=fit_store)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(bundle, sort_keys=True))
        os.replace(tmp, path)
    return load_bundle(path, config), path


# ---- plan, words, composition ----------------------------------------------------------------------------------------

def plan_text(bundle: dict, text: str) -> dict:
    """The stage-1 selection of one sentence (the composition's own code path) and its coverage. With P (candidate v4's
    bundle holds ``meaning_pack``): the meaning pack read's own selection of its decision arm,
    ``meaning_pack_read.selection(text, res, "R+P")`` (``meaning_pack.pack_selection`` with the union's fix targets and
    ``modality=True``; C and S off), on the read's views of this bundle (``read_views``); a spelled word is refused. With L
    (candidate v5's bundle holds ``lexical_miss``): the lexical-miss read's own selection of its decision arm,
    ``lexical_miss_read.selection(text, res, "R+P+L")`` (R+P's rows, then ``lexical_miss.map_misses`` to any official entry)."""
    from round15_compose_eval import stage1_selection
    from signtranslator.generation.compositional import KEPT, normalise
    if bundle.get("lexical_miss"):
        import lexical_miss_read as LMR
        rows, entries, groups = LMR.selection(text, selection_views(bundle), LMR.ARM)
        if any(g is not None for g in groups):
            raise SystemExit("L spelled a word: fingerspelling is off in candidate v5")
        details, words = [rows], [list(entries)]
    elif bundle.get("meaning_pack"):
        import meaning_pack_read as MPR
        rows, entries, groups = MPR.selection(text, selection_views(bundle), MPR.ARM)
        if any(g is not None for g in groups):
            raise SystemExit("P spelled a word: fingerspelling (S) is off in candidate v4")
        details, words = [rows], [list(entries)]
    else:
        details, words = stage1_selection([text], bundle["vocabulary"], expansion_options(bundle))
    rows = details[0]
    kinds = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    content = sum(1 for r in rows if r["kind"] != "stop")
    kept = sum(len(r.get("tokens") or ()) for r in rows if r["kind"] in KEPT)
    return dict(tokens=normalise(text), selection=rows, entries=list(words[0]), kinds=kinds,
                content_tokens_covered=kept, content_tokens=sum(len(r.get("tokens") or ()) for r in rows if r["kind"] != "stop"),
                content_rows=content)


def word_seconds(bundle, entry) -> float:
    return float(vocabulary_of(bundle)[entry])


def load_word_state(store, key: str, sha: str):
    """A stored word clip, by key, checked against its hash (the caching store keeps it on disk)."""
    from evaluate_text_to_motion import load_state
    return load_state(store, key, sha)


def generation_recipe(config: dict, device: str, code_digest: str | None = None) -> dict:
    """Everything a locally generated word depends on; its hash names the local word cache's folder, so a change to
    any of it (the samples, the gains, a pin, the code) makes a new folder instead of reusing old words."""
    import torch
    if code_digest is None:
        from signtranslator.eval.provenance import code_digest as digest
        code_digest = digest()
    w = config["words"]
    recipe = dict({k: w[k] for k in sorted(w) if k != "caches"}, vocabulary=config["vocabulary"],
                  seeds="rerank_seeds(round20_lib.entry_seed(entry), samples)", device=device, torch=torch.__version__,
                  code_digest=code_digest)
    if "vocabulary_gate" in config:     # an admitted entry's seconds come from the gate (official recipes: unchanged)
        recipe["vocabulary_gate_sha256"] = config["vocabulary_gate"]["sha256"]
    return recipe


def generation_key(recipe: dict) -> str:
    return canonical_sha256(recipe)[:16]


def generate_entries(entries, bundle, config, store, work_dir: Path, device: str = "cpu", log=print) -> dict:
    """{entry: (state, word row)} for entries no cache holds: generated with the configuration's recipe and chosen by its
    scorer (``round20_word_cache.sample_entry``), each kept under ``work_dir/generated/<recipe>/`` so it is made once."""
    from evaluate_text_to_motion import load_state
    from round20_lib import entry_label, entry_seed
    from round20_word_cache import choices, entry_hash, sample_entry
    from signtranslator.generation.rerank import rerank_seeds
    from signtranslator.data.text_motion_dataset import DirectoryStore
    recipe = generation_recipe(config, device)
    folder = work_dir / "generated" / generation_key(recipe)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "recipe.json").write_text(json.dumps(recipe, indent=1, sort_keys=True))
    local = DirectoryStore(folder)
    out, todo = {}, []
    for e in entries:
        meta = folder / f"{entry_hash(e)}.json"
        if meta.exists():
            row = json.loads(meta.read_text())
            out[e] = (load_state(local, row["state_key"], row["state_sha256"]), row)
        else:
            todo.append(e)
    if not todo:
        return out
    import torch
    from evaluate_text_to_motion import load_generator
    from exposure_diagnostic import make_post
    import validate_sign_recognizer as vsr
    w = config["words"]
    for key, sha in ((w["generator_checkpoint_key"], w["generator_checkpoint_sha256"]),
                     (w["scorer_checkpoint_key"], w["scorer_checkpoint_sha256"]),
                     (f"training-runs/{w['scorer']}/best.json", w["scorer_run_sha256"])):
        check_object(store, key, sha)
    pinned_gains = json.loads(check_object(store, w["decoder_gains_key"], w["decoder_gains_sha256"]))["gains"]
    torch.manual_seed(0)
    _, _, sample = load_generator(store, w["generator_checkpoint_key"], w["generator_mix_sha256"], device,
                                  temperature=dict(w["part_temperature"]), decoder_gains=w["decoder_gains"])
    if w["decoder_gains"] and dict(sample.decoder_gains or {}) != dict(pinned_gains):
        raise SystemExit(f"the generator applied gains {sample.decoder_gains}, not the pinned {w['decoder_gains_key']}")
    post = make_post(sample.decoder_gains)
    recogniser, labels, best = vsr.load_model(store, w["scorer"], device)
    if best.get("checkpoint_key") != w["scorer_checkpoint_key"]:
        raise SystemExit(f"{w['scorer']}'s best checkpoint is {best.get('checkpoint_key')}, not the configured one")
    if canonical_sha256(list(labels)) != w["scorer_labels_sha256"]:
        raise SystemExit(f"{w['scorer']}'s labels are not the configured ones")
    index = {g: k for k, g in enumerate(labels)}
    for e in todo:
        start = time.time()
        label = entry_label(e, labels)
        seconds = word_seconds(bundle, e)
        seeds = rerank_seeds(entry_seed(e), w["samples"])
        states, probs, logps, ranks, pmis = sample_entry(sample, post, recogniser, index, e, label, seconds, seeds,
                                                         guidance=w["guidance"], temperature=dict(w["part_temperature"]),
                                                         device=device)
        scores = logps if label else pmis
        k = choices(scores, [w["best_of"]])[str(w["best_of"])]
        name = f"{entry_hash(e)}-s{k}.npz"
        with tempfile.TemporaryDirectory() as t:
            sha = states[k].save(Path(t) / "s.npz")
            (folder / name).write_bytes((Path(t) / "s.npz").read_bytes())
        row = dict(state_key=name, state_sha256=sha, seed=seeds[k], index=k, score=scores[k],
                   scorer="recogniser" if label else "prior_pmi", label=label, seconds=seconds,
                   cache=f"generated here ({device})", generation_seconds=round(time.time() - start, 2))
        (folder / f"{entry_hash(e)}.json").write_text(json.dumps(row, indent=1))
        out[e] = (states[k], row)
        log(f"generated '{e}' on {device}: {w['samples']} samples in {row['generation_seconds']} s, kept sample {k}")
    del sample, recogniser
    return out


def resolve_words(entries, bundle, config, store, work_dir: Path, *, missing: str, device: str, words=None, log=print):
    """({entry: state}, {entry: its source row}) for a sentence's entries: from ``words`` (default: the bundle's caches),
    else generated here (``missing == "generate"``) or refused (``"fail"``)."""
    words = bundle["words"] if words is None else words
    states, rows = {}, {}
    need = sorted(set(entries))
    absent = [e for e in need if e not in words]
    if absent and missing == "fail":
        raise SystemExit(f"{len(absent)} words have no stored generation: {absent} (--missing generate makes them on {device})")
    for e in need:
        if e in words:
            row = words[e]
            states[e] = load_word_state(store, row["state_key"], row["state_sha256"])
            rows[e] = dict(row, source="stored")
    if absent:
        for e, (state, row) in generate_entries(absent, bundle, config, store, work_dir, device, log=log).items():
            states[e], rows[e] = state, dict(row, source="generated_here")
    return states, rows


def compose(bundle: dict, config: dict, plan: dict, states: dict, text: str, *, sample_id: str, frames: int | None = None):
    """(state, frame plan, material rows) of the configured composition of a planned sentence: the path
    ``round15_compose_eval.run`` takes for ``core_crossfade@predicted`` with a word cache. ``frames`` (candidate v2's
    timed length, ``timed_form``): the sign-fitted plan fills exactly that many frames (reference length frames / 24, as
    ``timed_vocab_read.compose_at`` gives it) instead of the predicted length; None (every other configuration): the
    predicted length, unchanged."""
    from functools import partial
    import round15_stage2 as r2
    from round20_lib import cached_material
    from signtranslator.generation.compositional import CORE_RULE
    from signtranslator.generation.composition_v2 import predicted_seconds
    words = plan["entries"]
    if not words:
        raise ValueError("no word of this sentence is in the vocabulary: nothing to sign")
    model, vocab = bundle["stage2_model"], vocabulary_of(bundle)
    comp = config["composition"]
    margin = float(comp["core_margin"])
    planned = r2.plan_words(words, plan_model(bundle), vocab, rows=plan["selection"])
    job = dict(mode="core_crossfade", words=list(words), generate=planned["generate"], targets=planned["targets"],
               weights=planned["weights"], block="matched")
    fractions = dict(entries={k: tuple(v) for k, v in bundle["fractions"]["entries"].items()},
                     all=tuple(bundle["fractions"]["all"]), clips=bundle["fractions"]["clips"])
    cores = partial(r2.sign_core, fractions=fractions, margin=margin, tighten=False)
    material = cached_material(job, states, cores=cores, rule=dict(CORE_RULE, margin=margin))
    seconds = predicted_seconds(bundle["duration_model"], text)
    reference = seconds if frames is None else frames / FPS
    state, frame_plan = r2.render_form(material, job, reference, model, timing="sign-fitted", total_fit="pad",
                                       sample_id=sample_id, squeeze_cap=comp["core_squeeze_cap"])
    if frames is not None and (frame_plan["frames"] != frames or len(state.timestamps) != frames):
        raise SystemExit(f"composed {frame_plan['frames']} frames, not the timed {frames}")
    return state, dict(frame_plan, predicted_seconds=seconds, weights=planned["weights"],
                       weight_sources=planned["weight_sources"],
                       **({} if frames is None else {"reference_seconds": reference})), material["segments"]


# ---- candidate v2: the timed vocabulary read's form (imported from the read, not copied) ------------------------------

def read_views(bundle: dict) -> tuple[dict, dict]:
    """(b, res): the bundle as ``timed_vocab_read``'s timing and composition read it (``stacked_read.bundle`` and
    ``modality_read.resources``' fields): the stage-2 model, the plan model without the admitted entries' annotated
    timing, the duration fit, the core fractions (the admitted entries' own excluded); the r10 vocabulary, the vocabulary
    with the admitted entries, and the selections' options (O: official; A: candidate v1's, i.e. gate v1's fixes and
    admitted entries, no spelling; A+M, the read's report-only modality arm, is not part of B+F+Vt: given the official
    options, it is computed on the official words and never used). With P (candidate v4's bundle): ``pack_options`` as
    ``meaning_pack_read.resources`` gives them (v1: candidate v1's options; union: the same on the union of both gates'
    fix targets)."""
    f = bundle["fractions"]
    b = dict(model=bundle["stage2_model"], plan_model=plan_model(bundle), duration=bundle["duration_model"],
             fractions=dict(entries={k: tuple(v) for k, v in f["entries"].items()}, all=tuple(f["all"]), clips=f["clips"]))
    return b, selection_views(bundle)


def selection_views(bundle: dict) -> dict:
    """``read_views``' ``res``: what the reads' selections read (the vocabularies and the options), nothing else."""
    res = dict(r10=bundle["vocabulary"], vocab=vocabulary_of(bundle),
               options={"O": None, "A": expansion_options(bundle), "A+M": None})
    mp = bundle.get("meaning_pack")
    if mp:                              # candidate v4: the meaning pack read's selections (meaning_pack_read.resources)
        a = expansion_options(bundle)
        res["pack_options"] = {"v1": dict(a), "union": dict(a, fix_targets=frozenset(mp["fix_targets"]))}
    return res


def timed_form(bundle: dict, text: str, plan: dict) -> dict:
    """Candidate v2's words and frames for one sentence: ``timed_vocab_read.timing_record``'s ``B+F+Vt`` form (V's words,
    each added sign given its own time by ``timed_vocabulary.timed_frames``), checked by the read's own
    ``check_timing``, and equal to this entry point's plan (``plan_text``). Text only: the same in every draw."""
    import timed_vocab_read as TV
    if not bundle.get("expansion"):
        raise SystemExit("the timed form needs V's bundle (vocabulary_gate)")
    b, res = read_views(bundle)
    rec = TV.timing_record(text, res, b)
    misses = TV.check_timing(rec)
    if misses:
        raise SystemExit(f"the timed read's timing check fails on this sentence: {misses[0]}")
    off, form = rec["official"], rec["forms"]["B+F+Vt"]
    if list(form["words"]) != list(plan["entries"]):
        raise SystemExit(f"the timed read's words {form['words']} are not the plan's {plan['entries']}")
    return dict(rule=TIMED_RULE_NAME, words=list(form["words"]), frames=form["frames"], n=form["n"], w=form["w"],
                official=dict(words=list(rec["forms"]["B"]["words"]), frames=off["frames"], n=off["n"], w=off["w"]),
                same_words=list(form["words"]) == list(rec["forms"]["B"]["words"]),
                added_frames=form["frames"] - off["frames"])


def timed_compose_check(bundle: dict, config: dict, states: dict, timed: dict, state, *, sample_id: str) -> None:
    """The composed state must be ``timed_vocab_read.compose_at``'s (the read's composition of B+F+Vt, before the finger
    filter) bit for bit: timestamps and every channel's values and validity. Refuses otherwise."""
    import numpy as np
    import timed_vocab_read as TV
    b, res = read_views(bundle)
    theirs, _ = TV.compose_at(b, res, states, timed["words"], timed["frames"], margin=float(config["composition"]["core_margin"]),
                              sample_id=sample_id)
    same = (np.array_equal(np.asarray(state.timestamps), np.asarray(theirs.timestamps)) and set(state.channels) == set(theirs.channels)
            and all(np.array_equal(state.channels[k].values, c.values) and np.array_equal(state.channels[k].valid, c.valid)
                    for k, c in theirs.channels.items()))
    if not same:
        raise SystemExit("the timed composition differs from the timed read's (timed_vocab_read.compose_at): refused")


# ---- candidate v3: T*, the timing floor and cap read's form (imported from the read, not copied) --------------------------

def star_form(bundle: dict, text: str, plan: dict, timed: dict) -> dict:
    """Candidate v3's frames for one sentence: ``timing_floor_cap_read.timing_record``'s ``B+F+Vt*`` (V_t's frames capped
    at max(F0, ceil(1.75 x F0)), then floored so every sign keeps ceil(0.365 x its core) core frames, or its whole core in a
    single-sign form), checked by the read's own ``check_timing`` and ``check_bundle``; its words and V_t frames must be
    ``timed_form``'s, its words the plan's. Text only: the same in every draw."""
    import timing_floor_cap_read as TFC
    from signtranslator.generation import timing_floor_cap as TFL
    if timed is None:
        raise SystemExit("T* needs the timed form (timed_vocabulary): it caps and floors V_t's frames")
    TFC.check_bundle(dict(fractions=bundle["fractions"]))
    b, res = read_views(bundle)
    rec = TFC.timing_record(text, res, b)
    misses = TFC.check_timing(rec)
    if misses:
        raise SystemExit(f"the timing floor and cap read's timing check fails on this sentence: {misses[0]}")
    fr = rec["frames"]
    if list(rec["words"]) != list(plan["entries"]) or list(rec["words"]) != list(timed["words"]):
        raise SystemExit(f"the T* read's words {rec['words']} are not the plan's {plan['entries']}")
    if fr[TFC.BASE] != timed["frames"] or rec["official"]["frames"] != timed["official"]["frames"]:
        raise SystemExit(f"the T* read's V_t frames {fr[TFC.BASE]} are not the timed form's {timed['frames']}")
    frames = fr[TFC.ARM]
    need = TFL.floor_needs(rec["cores"]) if rec["words"] else []
    return dict(rule=TSTAR_RULE_NAME, words=list(rec["words"]), frames=frames, vt_frames=fr[TFC.BASE],
                official_frames=rec["official"]["frames"], cap_frames=fr[TFC.CAP_ONLY], floor_only_frames=fr[TFC.FLOOR_ONLY],
                changed=TFC.star_changes(rec), cap_binds=TFC.cap_binds(rec), floor_binds=frames > fr[TFC.CAP_ONLY],
                single_sign=len(rec["words"]) == 1, sign_cores=list(rec["cores"]), floor_needs=need,
                plan_cores=TFL.plan_cores(rec["weights"], rec["gap_ratio"], frames) if rec["words"] else [],
                constants=TFC.rule_constants())


def star_compose_check(bundle: dict, config: dict, states: dict, star: dict, state, frame_plan: dict, *, sample_id: str) -> None:
    """The composed state must be ``timing_floor_cap_read.compose_at``'s (the T* read's composition of B+F+Vt* at T*'s
    frames, before the finger filter) bit for bit, timestamps and every channel's values and validity, and the rendered
    plan's cores the read's and every one at least its floor. Refuses otherwise."""
    import numpy as np
    import timing_floor_cap_read as TFC
    b, res = read_views(bundle)
    theirs, fp = TFC.compose_at(b, res, states, star["words"], star["frames"], margin=float(config["composition"]["core_margin"]),
                                sample_id=sample_id)
    same = (np.array_equal(np.asarray(state.timestamps), np.asarray(theirs.timestamps)) and set(state.channels) == set(theirs.channels)
            and all(np.array_equal(state.channels[k].values, c.values) and np.array_equal(state.channels[k].valid, c.valid)
                    for k, c in theirs.channels.items()))
    if not same:
        raise SystemExit("the T* composition differs from the timing floor and cap read's (timing_floor_cap_read.compose_at): refused")
    cores = [int(x) for x in frame_plan["cores"]]
    if cores != fp["cores"] or cores != star["plan_cores"] or any(c < n for c, n in zip(cores, star["floor_needs"])):
        raise SystemExit("the T* composition's cores are not the read's, or one is below its floor: refused")


# ---- candidate v4: P, the meaning pack read's decision arm R+P (imported from the read, not copied) ------------------------

def mpack_form(bundle: dict, config: dict, text: str, plan: dict) -> dict:
    """Candidate v4's words and frames for one sentence: ``meaning_pack_read.timing_record``'s ``R+P`` at the read's base
    timing (T*: ``form_frames``, V_t capped and floored), checked by the read's own ``check_timing`` (its R and R+P checks;
    the report-only forms' are ignored) and
    ``timing_floor_cap_read.check_bundle``; its words must be the plan's (``plan_text``: the read's ``selection``), with no
    spelled word. The base form R (candidate v3's words and frames) must be the timing floor and cap read's ``B+F+Vt*``
    (``timing_floor_cap_read.timing_record``). Text only: the same in every draw."""
    import meaning_pack_read as MPR
    import timing_floor_cap_read as TFC
    m = config["meaning_pack"]
    if not bundle.get("meaning_pack"):
        raise SystemExit("P needs candidate v4's bundle (meaning_pack: both gates' fix targets)")
    TFC.check_bundle(dict(fractions=bundle["fractions"]))
    b, res = read_views(bundle)
    rec = MPR.timing_record(text, res, b, m["base_timing"])
    # R and R+P only: the read's report-only forms (R+P+C, R+P+S) are computed by its timing_record but never refuse R+P
    report_only = tuple(f"{f}: " for f in MPR.FORMS if f not in (MPR.BASE, MPR.ARM))
    misses = [x for x in MPR.check_timing(rec) if not x.startswith(report_only)]
    if misses:
        raise SystemExit(f"the meaning pack read's timing check fails on this sentence: {misses[0]}")
    arm, base = rec["forms"][MPR.ARM], rec["forms"][MPR.BASE]
    if list(arm["words"]) != list(plan["entries"]) or any(g is not None for g in arm["groups"]):
        raise SystemExit(f"the meaning pack read's R+P words {arm['words']} are not the plan's {plan['entries']}")
    star = TFC.timing_record(text, res, b)
    if list(star["words"]) != list(base["words"]) or star["frames"][TFC.ARM] != base["frames"] \
            or star["official"]["frames"] != rec["official"]["frames"]:
        raise SystemExit(f"the meaning pack read's base R ({base['words']}, {base['frames']} frames) is not candidate v3's "
                         f"form ({star['words']}, {star['frames'][TFC.ARM]} frames)")
    rows = plan["selection"]
    return dict(rule=MP_RULE_NAME, form=MPR.ARM, components=list(m["components"]), base_timing=rec["timing"],
                words=list(arm["words"]), frames=arm["frames"], vt_frames=arm["vt_frames"], n=arm["n"], w=arm["w"],
                official_frames=rec["official"]["frames"], base_words=list(base["words"]), base_frames=base["frames"],
                changed=list(arm["words"]) != list(base["words"]), added_frames=arm["frames"] - base["frames"],
                sign_cores=list(arm["cores"]), floor_needs=MPR.floor_list(arm["cores"], arm["groups"]),
                plan_cores=MPR.plan_cores(arm["weights"], arm["groups"], rec["gap_ratio"], arm["frames"]) if arm["words"] else [],
                mapped_rows=[{k: r[k] for k in ("tokens", "entry", "via", "rule", "mapped", "modal", "concept", "fallback")
                              if k in r} for r in rows if r.get("via") == "modality"],
                read_meaning_v2=dict(R=base["meaning"], **{MPR.ARM: arm["meaning"]}))


def mpack_compose_check(bundle: dict, config: dict, states: dict, mp: dict, state, frame_plan: dict, *, sample_id: str) -> None:
    """The composed state must be ``meaning_pack_read.compose_at``'s (the read's composition of R+P at its frames, before
    the finger filter) bit for bit, timestamps and every channel's values and validity, and the rendered plan's cores the
    read's and every one at least its floor. Refuses otherwise."""
    import numpy as np
    import meaning_pack_read as MPR
    b, res = read_views(bundle)
    theirs, fp = MPR.compose_at(b, res, states, mp["words"], [None] * len(mp["words"]), mp["frames"],
                                margin=float(config["composition"]["core_margin"]), sample_id=sample_id)
    same = (np.array_equal(np.asarray(state.timestamps), np.asarray(theirs.timestamps)) and set(state.channels) == set(theirs.channels)
            and all(np.array_equal(state.channels[k].values, c.values) and np.array_equal(state.channels[k].valid, c.valid)
                    for k, c in theirs.channels.items()))
    if not same:
        raise SystemExit("the R+P composition differs from the meaning pack read's (meaning_pack_read.compose_at): refused")
    cores = [int(x) for x in frame_plan["cores"]]
    if cores != fp["cores"] or cores != mp["plan_cores"] or any(c < n for c, n in zip(cores, mp["floor_needs"])):
        raise SystemExit("the R+P composition's cores are not the read's, or one is below its floor: refused")


# ---- candidate v5: L, the lexical-miss read's decision arm R+P+L (imported from the read, not copied) -------------------------

def lmiss_form(bundle: dict, config: dict, text: str, plan: dict) -> dict:
    """Candidate v5's words and frames for one sentence: the lexical-miss read's ``timing_record`` (bound: its forms R+P, R+P+L,
    R+P+Lf through the meaning pack read's engine, exactly as the L-confirm read ran it) at the base timing T*, checked by the read's
    own ``check_timing`` (R+P's and R+P+L's checks; the report-only R+P+Lf's are ignored) and
    ``timing_floor_cap_read.check_bundle``; its words must be the plan's (``plan_text``: the read's ``selection``), with no spelled
    word. The base form R+P must be candidate v4's (``mpack_form`` on this bundle seen as candidate v4's): the same words and
    frames. Text only: the same in every draw."""
    import lexical_miss_read as LMR
    import meaning_pack_read as MPR
    import timing_floor_cap_read as TFC
    from signtranslator.generation import lexical_miss as L
    m = config["lexical_miss"]
    if not bundle.get("lexical_miss") or not bundle.get("meaning_pack"):
        raise SystemExit("L needs candidate v5's bundle (lexical_miss and meaning_pack)")
    TFC.check_bundle(dict(fractions=bundle["fractions"]))
    v4 = without_lmiss(bundle)
    mp = mpack_form(v4, config, text, plan_text(v4, text))          # candidate v4's form, checked against its reads
    b, res = read_views(bundle)
    with LMR.bound():                                                # the meaning pack read's engine with L's forms, restored on exit
        rec = LMR.timing_record(text, res, b, m["base_timing"])
        report_only = tuple(f"{f}: " for f in LMR.FORMS if f not in (LMR.BASE, LMR.ARM))
        misses = [x for x in LMR.check_timing(rec) if not x.startswith(report_only)]
        arm, base = rec["forms"][LMR.ARM], rec["forms"][LMR.BASE]
        floor_needs = MPR.floor_list(arm["cores"], arm["groups"])
        plan_cores = MPR.plan_cores(arm["weights"], arm["groups"], rec["gap_ratio"], arm["frames"]) if arm["words"] else []
    if misses:
        raise SystemExit(f"the lexical-miss read's timing check fails on this sentence: {misses[0]}")
    if list(arm["words"]) != list(plan["entries"]) or any(g is not None for g in arm["groups"]):
        raise SystemExit(f"the lexical-miss read's R+P+L words {arm['words']} are not the plan's {plan['entries']}")
    if list(base["words"]) != mp["words"] or base["frames"] != mp["frames"] or rec["official"]["frames"] != mp["official_frames"]:
        raise SystemExit(f"the lexical-miss read's base R+P ({base['words']}, {base['frames']} frames) is not candidate v4's form "
                         f"({mp['words']}, {mp['frames']} frames)")
    rows = plan["selection"]
    cov = rec["coverage"]
    return dict(rule=LC_RULE_NAME, form=LMR.ARM, targets=m["targets"], base_timing=rec["timing"], words=list(arm["words"]),
                frames=arm["frames"], vt_frames=arm["vt_frames"], n=arm["n"], w=arm["w"], official_frames=rec["official"]["frames"],
                base_words=list(base["words"]), base_frames=base["frames"], changed=list(arm["words"]) != list(base["words"]),
                added_frames=arm["frames"] - base["frames"], sign_cores=list(arm["cores"]), floor_needs=floor_needs,
                plan_cores=plan_cores,
                mapped_rows=[{k: r[k] for k in ("tokens", "entry", "kind", "via", "source", "form") if k in r}
                             for r in rows if r.get("via") in L.VIAS],
                modality_rows=[{k: r[k] for k in ("tokens", "entry", "via", "rule", "mapped", "modal", "concept", "fallback") if k in r}
                               for r in rows if r.get("via") == "modality"],
                content_words={f: dict(content=cov[f]["content"], signed=cov[f]["signed"]) for f in (LMR.BASE, LMR.ARM)},
                read_meaning_v2={LMR.BASE: base["meaning"], LMR.ARM: arm["meaning"]})


def lmiss_compose_check(bundle: dict, config: dict, states: dict, lm: dict, state, frame_plan: dict, *, sample_id: str) -> None:
    """The composed state must be ``meaning_pack_read.compose_at``'s (the engine the L-confirm read composed R+P+L with, before the
    finger filter) bit for bit, timestamps and every channel's values and validity, and the rendered plan's cores the read's and
    every one at least its floor. Refuses otherwise."""
    import numpy as np
    import meaning_pack_read as MPR
    b, res = read_views(bundle)
    theirs, fp = MPR.compose_at(b, res, states, lm["words"], [None] * len(lm["words"]), lm["frames"],
                                margin=float(config["composition"]["core_margin"]), sample_id=sample_id)
    same = (np.array_equal(np.asarray(state.timestamps), np.asarray(theirs.timestamps)) and set(state.channels) == set(theirs.channels)
            and all(np.array_equal(state.channels[k].values, c.values) and np.array_equal(state.channels[k].valid, c.valid)
                    for k, c in theirs.channels.items()))
    if not same:
        raise SystemExit("the R+P+L composition differs from the lexical-miss read's (meaning_pack_read.compose_at): refused")
    cores = [int(x) for x in frame_plan["cores"]]
    if cores != fp["cores"] or cores != lm["plan_cores"] or any(c < n for c, n in zip(cores, lm["floor_needs"])):
        raise SystemExit("the R+P+L composition's cores are not the read's, or one is below its floor: refused")


def wfreeze_compose(bundle: dict, config: dict, states: dict, lm: dict, state, frame_plan: dict, *, sample_id: str):
    """(state, record) of candidate v6: FL0.1 composed by the wrist freeze read's engine (``engine.compose_variant`` with the configured
    variant) on exactly R+P+L's words and frames. Refused unless the engine's base (no variant) is R+P+L's checked state bit for bit,
    the variant is FL0.1's, and its plan, cores and frames are R+P+L's: the variant-aware compose check."""
    sys.path.insert(0, str(ROOT / "scripts" / "wrist_comp"))
    import engine as ENG
    from signtranslator.generation import wrist_composition as WC
    variant = config["wrist_freeze"]["variant"]
    if variant != WF_VARIANT:
        raise SystemExit(f"wrist_freeze.variant {variant}: FL0.1 is {WF_VARIANT}")
    b, res = read_views(bundle)
    margin = float(config["composition"]["core_margin"])
    words = lm["words"]
    base, _ = ENG.compose_variant(b, res, states, words, [None] * len(words), lm["frames"], None, margin=margin, sample_id=sample_id)
    if WC.state_digest(base) != WC.state_digest(state):
        raise SystemExit("the wrist freeze engine's base is not R+P+L's checked composition: refused")
    frozen, rec = ENG.compose_variant(b, res, states, words, [None] * len(words), lm["frames"], variant, margin=margin, sample_id=sample_id)
    if rec["frames"] != frame_plan["frames"] or rec["cores"] != [int(x) for x in frame_plan["cores"]] or len(frozen.timestamps) != len(state.timestamps):
        raise SystemExit("FL0.1's plan is not R+P+L's: refused")
    if (WC.state_digest(frozen) == WC.state_digest(state)) != (int(rec.get("frozen_frames") or 0) == 0):
        raise SystemExit("FL0.1's state and its frozen frames disagree (a copy where the freeze held a frame, or a change where it held none)")
    return frozen, dict(variant=variant, frozen_frames=int(rec.get("frozen_frames") or 0), base_state_sha256=WC.state_digest(state),
                        state_sha256=WC.state_digest(frozen), checked_against="engine.compose_variant (the wrist freeze read's engine)")


def negnmm_apply(state, frame_plan: dict, text: str, plan: dict):
    """(state, record) of N1 on a composed candidate v7b state: ``negation_nmm.apply_negation`` on the plan's English-order words (RC0
    signs in English order), then the identity check: every channel but face and head rotation must be the input's (refused otherwise)."""
    from signtranslator.grammar import negation_nmm as N1
    out, rec = N1.apply_negation(state, frame_plan, text, plan["selection"], plan["entries"])
    diff = N1.manual_identity(state, out)
    if diff:
        raise SystemExit(f"N1 changed channels it must not touch: {diff}")
    return out, rec


def consensus_choice(states, scale=None) -> dict:
    """The draw whose composed motion is nearest the others (phase 3's lever 2): v1-view points, normalised; per pair the
    frame-aligned mean distance of the body points and of the hand-local points, each divided by ``scale`` (default:
    this sentence's own median over pairs), averaged; each draw's mean over the others; the smallest wins (ties: the first)."""
    import numpy as np
    from signtranslator.data.keypoints2d import from_state, normalise
    if len({len(s.timestamps) for s in states}) != 1:
        raise ValueError("draws of one sentence must share the frame plan")
    pts = []
    for s in states:
        p, valid = from_state(s)
        pts.append((normalise(p, valid, y_down=False), valid))

    def pair(a, b, idx):
        ok = a[1][:, idx] & b[1][:, idx]
        if not ok.any():
            return np.nan
        return float(np.linalg.norm(a[0][:, idx] - b[0][:, idx], axis=-1)[ok].mean())
    D = len(states)
    body, hands = np.full((D, D), np.nan), np.full((D, D), np.nan)
    for a in range(D):
        for b in range(a + 1, D):
            body[a, b] = body[b, a] = pair(pts[a], pts[b], list(CONSENSUS_BODY))
            hands[a, b] = hands[b, a] = pair(pts[a], pts[b], list(CONSENSUS_HANDS))
    iu = np.triu_indices(D, 1)
    sb = (scale or {}).get("body") or float(np.nanmedian(body[iu])) or 1.
    sh = (scale or {}).get("hands") or float(np.nanmedian(hands[iu])) or 1.
    with np.errstate(invalid="ignore"):
        M = np.nanmean(np.stack([body / sb, hands / sh]), 0)
        mean = np.nanmean(M, 1)
    pick = int(np.nanargmin(mean))
    return dict(pick=pick, distances=[round(float(x), 6) for x in mean], scale=dict(body=sb, hands=sh))


# ---- render -------------------------------------------------------------------------------------------------------

def render_settings_core_sha256(resolution: int, blender: Path) -> str:
    """``render_avatar.settings_payload`` without its code digest and library versions: the render table, filter,
    collision correction, encoder, options, resolution and assets. The configuration pins this and the Blender version;
    the full settings hash, code included, is in each render's record."""
    import render_avatar as ra
    payload = ra.settings_payload(resolution, blender=blender)
    return ra.payload_sha256({k: v for k, v in payload.items() if k not in ("code_digest", "libraries")})


#: The renderer's own code: render_avatar.py, every module of the avatar package, and the transitive closure of the repo
#: modules they import (``avatar_import_closure``), frozen here. ``tests/test_rc_translate.py`` recomputes the closure and
#: fails when it differs, so an import added to the renderer has to be added here (and the pin bumped) on purpose.
AVATAR_SEEDS = ("scripts/render_avatar.py", "signtranslator/avatar_render")
AVATAR_EXCLUDED = ("scripts/train_text_to_motion.py",)      # the store's path (make_store), not the render's
AVATAR_IMPORTS = (                                           # avatar_import_closure(), frozen (39 files)
    "scripts/render_avatar.py",
    "signtranslator/avatar_render/collision.py",
    "signtranslator/avatar_render/dqs.py",
    "signtranslator/avatar_render/evaluation.py",
    "signtranslator/avatar_render/gaussian.py",
    "signtranslator/avatar_render/lod.py",
    "signtranslator/avatar_render/makehuman.py",
    "signtranslator/avatar_render/makehuman_attachment.py",
    "signtranslator/avatar_render/makehuman_eyes.py",
    "signtranslator/avatar_render/makehuman_face.py",
    "signtranslator/avatar_render/makehuman_mouth.py",
    "signtranslator/avatar_render/makehuman_wardrobe.py",
    "signtranslator/avatar_render/motion_filter.py",
    "signtranslator/avatar_render/motion_quality.py",
    "signtranslator/avatar_render/nerf.py",
    "signtranslator/avatar_render/pacing.py",
    "signtranslator/avatar_render/retarget.py",
    "signtranslator/avatar_render/retarget_check.py",
    "signtranslator/avatar_render/rigged.py",
    "signtranslator/avatar_render/stream.py",
    "signtranslator/data_engineering/landmark_kinematics.py",
    "signtranslator/data_engineering/video_landmarks.py",
    "signtranslator/diffusion_gen/constraints.py",
    "signtranslator/eval/provenance.py",
    "signtranslator/generation/canonical_skeleton.py",
    "signtranslator/generation/motion_metrics.py",
    "signtranslator/generation/state_rig.py",
    "signtranslator/generation/stream_render.py",
    "signtranslator/hand_graph/hetero_graph.py",
    "signtranslator/hand_graph/metrics.py",
    "signtranslator/motion_transformer/streaming.py",
    "signtranslator/pose/camera.py",
    "signtranslator/pose/fitting.py",
    "signtranslator/pose/metrics.py",
    "signtranslator/pose/mirror.py",
    "signtranslator/pose/multichannel.py",
    "signtranslator/pose/rotations.py",
    "signtranslator/speech/features.py",
    "signtranslator/speech/streaming.py",
)


def _module_path(root: Path, dotted: str, level: int = 0, here: Path | None = None) -> Path | None:
    """The repo file of a module name: ``signtranslator.x.y`` under the package, a bare name under ``scripts/``, a
    relative name from ``here``. A package resolves to its directory; None outside scripts/ and signtranslator/."""
    if level:
        base = here.parent
        for _ in range(level - 1):
            base = base.parent
        cand = base.joinpath(*dotted.split(".")) if dotted else base
    else:
        parts = dotted.split(".")
        cand = root.joinpath(*parts) if parts[0] == "signtranslator" else root / "scripts" / Path(*parts)
    if cand.with_suffix(".py").is_file():
        return cand.with_suffix(".py")
    if (cand / "__init__.py").is_file():
        return cand
    return None


def _defining_module(root: Path, package: Path, name: str, seen=None) -> list[Path]:
    """Where ``from package import name`` takes ``name`` from: a submodule of that name, or the module the package's
    ``__init__`` imports it from (followed through further re-exports). Never the ``__init__``'s other imports."""
    import ast
    if (package / f"{name}.py").is_file():
        return [package / f"{name}.py"]
    if (package / name / "__init__.py").is_file():
        return []
    seen = set() if seen is None else seen
    if package in seen:
        return []
    seen.add(package)
    init = package / "__init__.py"
    for node in ast.walk(ast.parse(init.read_text())):
        if isinstance(node, ast.ImportFrom) and any((a.asname or a.name) == name for a in node.names):
            target = _module_path(root, node.module or "", node.level, init)
            original = next(a.name for a in node.names if (a.asname or a.name) == name)
            if target is None:
                return []
            return _defining_module(root, target, original, seen) if target.is_dir() else [target]
    return []                                       # defined in the __init__ itself: no module to follow


def _imports_of(root: Path, path: Path) -> list[Path]:
    """Every repo module ``path`` imports anywhere (top level or inside functions), each ``from X import name`` followed
    to the module that defines ``name``."""
    import ast
    out = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            for a in node.names:
                target = _module_path(root, a.name)
                if target is not None and not target.is_dir():
                    out.append(target)
        elif isinstance(node, ast.ImportFrom):
            target = _module_path(root, node.module or "", node.level, path)
            if target is None:
                continue
            if target.is_dir():
                for a in node.names:
                    out += _defining_module(root, target, a.name)
            else:
                out.append(target)
    return out


def avatar_import_closure(root: Path = ROOT) -> tuple[str, ...]:
    """The renderer's transitive repo-import closure (seeds included), as sorted paths relative to ``root``: within
    scripts/ and signtranslator/, no package ``__init__``, ``AVATAR_EXCLUDED`` neither included nor followed."""
    root = Path(root).resolve()
    seeds = [root / AVATAR_SEEDS[0], *sorted((root / AVATAR_SEEDS[1]).rglob("*.py"))]
    excluded = {(root / e).resolve() for e in AVATAR_EXCLUDED}
    seen, todo = set(), [f.resolve() for f in seeds if f.name != "__init__.py"]
    while todo:
        f = todo.pop()
        if f in seen or f in excluded:
            continue
        seen.add(f)
        todo += [g.resolve() for g in _imports_of(root, f) if g.name != "__init__.py"]
    return tuple(sorted(str(f.relative_to(root)) for f in seen))


def avatar_code_files(root: Path = ROOT) -> list[Path]:
    """The frozen closure, plus any file now in the avatar package (a new renderer file moves the digest)."""
    root = Path(root)
    files = {root / f for f in AVATAR_IMPORTS} | {f for f in (root / AVATAR_SEEDS[1]).rglob("*.py") if "__pycache__" not in f.parts}
    return sorted(files)


def avatar_code_digest(root: Path = ROOT) -> str:
    """SHA-256 over the renderer's own code (``avatar_code_files``), as ``provenance.code_digest`` hashes: each relative
    path and its file's SHA-256, in path order. A missing file raises."""
    root = Path(root).resolve()
    digest = hashlib.sha256()
    for path in sorted({f.resolve() for f in avatar_code_files(root)}, key=lambda q: str(q.relative_to(root))):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def full_render_settings_sha256(resolution: int, blender: Path, face_baseline_sha256: str | None = None) -> str:
    """``render_avatar.settings_sha256`` as the render will compute it, with the options its ``main`` builds
    (``render_options_for``): the defaults, plus the baseline file's hash when ``--face-baseline-file`` is given."""
    import render_avatar as ra
    return ra.settings_sha256(resolution, blender=blender, options=ra.render_options_for(face_baseline_file_sha256=face_baseline_sha256))


def check_avatar(config: dict, blender: Path) -> dict:
    """Stop unless the renderer here is the configured one: its code digest, the settings core and the Blender version.
    Also returns the full settings hash (code and libraries included), which the render's own record must then equal."""
    import render_avatar as ra
    a = config["avatar"]
    code = avatar_code_digest()
    if code != a["code_digest"]:
        raise SystemExit(f"the avatar renderer's code here hashes to {code}, not the configured {a['code_digest']}")
    version = ra.blender_version(blender)
    if version != a["blender_version"]:
        raise SystemExit(f"Blender here is {version!r}, not the configured {a['blender_version']!r}")
    core = render_settings_core_sha256(a["resolution"], blender)
    if core != a["render_settings_sha256"]:
        raise SystemExit(f"the avatar render settings here hash to {core}, not the configured {a['render_settings_sha256']}")
    return dict(avatar_code_digest=code, render_settings_core_sha256=core, blender_version=version,
                render_settings_sha256=full_render_settings_sha256(a["resolution"], blender))


def render(state_path: Path, sha: str, out_dir: Path, *, resolution: int, blender: Path, nice: int = 10,
           face_baseline_file: Path | None = None) -> dict:
    """``render_avatar.py`` in its own process (one BLAS thread, ``nice``); returns its verification record.
    ``face_baseline_file``: the NMM layer's brow baseline (``--face-baseline-file``); None, the default, passes nothing."""
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    cmd = [sys.executable, str(ROOT / "scripts" / "render_avatar.py"), "--state", str(state_path), "--sha256", sha,
           "--out-dir", str(out_dir), "--resolution", str(resolution), "--allow-inferred", "--blender", str(blender)]
    if face_baseline_file is not None:
        cmd += ["--face-baseline-file", str(face_baseline_file)]
    if nice > 0 and shutil.which("nice"):
        cmd = ["nice", "-n", str(nice), *cmd]
    done = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if done.returncode != 0:
        raise SystemExit(f"the avatar render failed ({done.returncode}):\n{done.stderr[-3000:]}")
    return json.loads((out_dir / "verification.json").read_text())


def render_summary(v: dict) -> dict:
    return dict(renderer=v["renderer"], resolution=v["resolution"], frames=v["frames"], video_sha256=v["video_sha256"],
                render_settings_sha256=v["render_settings_sha256"], code=v["code"], acceptance=v["acceptance"]["passed"],
                acceptance_groups={g: x["passed"] for g, x in v["acceptance"]["groups"].items()},
                mirror=v["acceptance"]["mirror"], deterministic_rerender=v["deterministic_rerender"],
                max_clock_error_seconds=v["verification"]["max_clock_error_seconds"], collision=_collision_flags(v),
                blender_seconds=round(float(v["blender_seconds"]), 1), limitations=v["limitations"])


def _collision_flags(v: dict) -> dict:
    c = v.get("collision") or {}
    return {k: c[k] for k in ("over_cap", "covered_after", "flags", "frames_over_cap") if k in c}


# ---- the record ---------------------------------------------------------------------------------------------------

def model_ids(config: dict, bundle: dict | None) -> dict:
    w = config["words"]
    return dict(prior=dict(name="W14b step 30000", checkpoint_key=w["generator_checkpoint_key"],
                           sha256=w["generator_checkpoint_sha256"], trained_on_mix_sha256=w["generator_mix_sha256"],
                           tokenizer="d2 (its weights travel in the prior's checkpoint)"),
                scorer=dict(name=w["scorer"], checkpoint_key=w["scorer_checkpoint_key"], sha256=w["scorer_checkpoint_sha256"],
                            note="chooses each word's best of 16; trained in part on ASL Citizen (consent review pending, "
                                 "owner 2026-10-31)"),
                stage2_model_sha256=config["stage2_model_sha256"],
                duration_model=(bundle or {}).get("duration_model") or config["duration_model"],
                word_caches=w["caches"])


def provenance() -> dict:
    """The code that ran: ``provenance.code_digest`` (every top-level script and the package; the configuration is named by
    its own hash beside this), the commit and whether the code differs from it, and the environment."""
    from signtranslator.eval.provenance import code_digest, environment
    from render_avatar import code_commit
    commit = code_commit()
    return dict(code_digest=code_digest(), commit=commit["commit"], dirty=commit["dirty"], environment=environment())


def sample_id_for(config: dict, text: str) -> str:
    return f"rc:{config['name']}:{hashlib.sha256(text.encode()).hexdigest()[:16]}"


def nmm_settings() -> dict:
    """The NMM layer's settings as the record and the output recipe name them: its version and its parameters' hash."""
    from signtranslator.grammar.nmm_layer import BROW_RAMP_SECONDS, KINEMATICS
    params = dict(KINEMATICS, brow_ramp_seconds=BROW_RAMP_SECONDS)
    return dict(version=KINEMATICS["version"], parameters_sha256=canonical_sha256(params))


def output_recipe(config: dict, nmm: bool) -> dict:
    """What the output state depends on beyond its words: the configuration (by hash) and the NMM layer when on."""
    return dict(config_sha256=canonical_sha256(config), nmm=nmm_settings() if nmm else None)


def baseline_path(out_state: Path) -> Path:
    return out_state.with_suffix(".face_baseline.json")


def write_face_baseline(rec: dict, medians: dict, out_state: Path, config: dict, args) -> None:
    """Write the brow baseline file (once), record it as ``face_baseline_file`` and, when a video follows, set the full
    settings hash the render must report to the one with that file."""
    payload = (json.dumps(medians, indent=1, sort_keys=True) + "\n").encode()
    out_state.parent.mkdir(parents=True, exist_ok=True)
    with open(baseline_path(out_state), "xb") as f:
        f.write(payload)
    rec["face_baseline_file"] = dict(path=str(baseline_path(out_state)), sha256=hashlib.sha256(payload).hexdigest(),
                                     medians=medians)
    if args.out:
        rec["avatar_check"]["render_settings_sha256"] = full_render_settings_sha256(
            config["avatar"]["resolution"], Path(args.blender), rec["face_baseline_file"]["sha256"])


def trace_path(args) -> Path:
    """Where ``--meaning-guard`` writes the trace: next to the record."""
    return record_path(args).with_suffix(".meaning_trace.json")


def selector_name(bundle: dict) -> str:
    """The word plan's selector as the meaning trace names it: ``official``, V's expanded selection, or with P the
    modality mapping too."""
    if bundle.get("lexical_miss"):
        return "official+contractions+digits+gated+modality+lexical"
    if bundle.get("meaning_pack"):
        return "official+contractions+digits+gated+modality"
    return "official+contractions+digits+gated" if bundle.get("expansion") else "official"


def meaning_guard(text: str, plan: dict, *, nmm: bool, path: Path, selector: str = "official",
                  version: str = "v1") -> dict:
    """Trace the plan's meaning (``meaning_trace.meaning_trace``, ``version`` v1 or v2; with the NMM layer's scopes
    when ``nmm``), write the trace to ``path`` (never overwriting) and return the record's ``meaning_guard`` field."""
    from signtranslator.planning import meaning_trace as mt
    scopes = mt.nmm_scopes(text, plan["selection"], plan["entries"]) if nmm and plan["entries"] else None
    trace = mt.meaning_trace(text, plan["selection"], scopes=scopes, selector=selector, version=version)
    payload = (json.dumps(trace, indent=1, sort_keys=True) + "\n").encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "xb") as f:
        f.write(payload)
    g = trace["guard"]
    return dict(version=trace["version"], status=g["status"], complete=g["status"] == "complete", summary=mt.describe(trace),
                critical_missing=g["critical_missing"], critical_uncertain=g["critical_uncertain"],
                conflicts=trace["conflicts"], nmm_scopes=scopes is not None,
                trace_file=dict(path=str(path), sha256=hashlib.sha256(payload).hexdigest()))


def record_path(args) -> Path:
    if args.record:
        return Path(args.record)
    base = Path(args.out) if args.out else Path(args.state_out)
    return base.with_suffix(".json")


def rerender_config(spec) -> tuple[dict, str, dict | None]:
    """(configuration, file SHA-256, re-render note) for ``--from-state``: a plain re-render of a stored state reads no
    store and no switch. A switched configuration (``rc0``, the candidates) renders with the official configuration,
    whose avatar settings every candidate shares (``base_errors``); any other configuration loads as ``load_config``
    does (a candidate still needs ``--allow-candidate``, checked by the caller)."""
    path = config_path(spec)
    c, sha = load_config(path, allow_candidate=True)
    if "switch" not in c:
        return c, sha, None
    official, official_sha = load_config(DEFAULT_CONFIG)
    return official, official_sha, dict(
        requested=str(spec), requested_name=c["name"], requested_path=str(path),
        why="--from-state re-renders a stored state: no text, no composition, so no store and no switch is read; the "
            "avatar settings are the official configuration's, which every switched candidate keeps")


def form_label(rec: dict) -> str:
    """The form that ran, as the printed line and the record's ``form`` give it: the configuration's name, the configuration
    fallen back to (``official``, ``rc0-candidate-v2`` for candidate v3 without the T* verdict, ``rc0-candidate-v3`` for
    candidate v4 without the meaning pack verdict) with the fallback's reason, or a re-render of a stored state."""
    if rec.get("mode") == "from_state" or rec["config"].get("rerender"):
        return "stored state re-rendered (official avatar settings)"
    fb = rec["config"].get("fallback")
    if fb:
        return f"{fb.get('to', 'official')} (FALLBACK: {fb['switch']['reason']})"
    return rec["config"]["name"]


def translate(args) -> dict:
    clock = {"start": time.time()}
    rerender = None
    if args.from_state:                              # a plain re-render: no store, no switch
        config, config_sha, rerender = rerender_config(args.config)
        switch = fallback = None
        if rerender is None and not is_official(config) and not args.allow_candidate:
            config, config_sha = load_config(config_path(args.config))     # refuses, as before
    else:
        config, config_sha, switch, fallback = load_switched(args.config, allow_candidate=args.allow_candidate,
                                                             store_factory=lambda: open_store(args.store, Path(args.work_dir)),
                                                             store_spec=args.store,
                                                             require_switch=getattr(args, "require_switch", False))
    rec = dict(kind=RECORD_KIND, schema_version=1, notice=NOTICE, created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               text=args.text, config=dict(path=str(fallback["path"] if fallback else DEFAULT_CONFIG if rerender
                                                    else config_path(args.config)),
                                            name=config["name"], status=effective_status(config),
                                            declared_status=config["status"],
                                            file_sha256=config_sha, sha256=canonical_sha256(config), settings=config),
               models=model_ids(config, None), provenance=provenance())
    if str(args.config) in CONFIG_ALIASES:
        rec["config"]["requested"] = str(args.config)
    if switch is not None:
        rec["config"]["switch"] = switch
    if rerender is not None:
        rec["config"]["rerender"] = rerender
    if fallback is not None:
        rec["config"]["fallback"] = fallback
        rec["warnings"] = [f"fallback: {fallback['message']}"]
    if not is_official(config):                   # after a fallback's warning (candidate v3 to v2), not in its place
        rec.setdefault("warnings", []).append(
            f"candidate configuration {config['name']}: switched on by the {switch_source(config)} ("
            + "; ".join(f"{s['key']}, sha256 {s['sha256']}" for s in switch_chain(switch)) + ")"
            if switch and switch["on"] else
            f"candidate configuration {config['name']}: not adopted by a declared read"
            + (" (it says official, but is not the pinned official configuration)" if config["status"] == "official" else "")
            + (f"; the {switch_source(config)} do{'' if is_tstar(config) else 'es'} not switch it on ({switch['reason']})"
               if switch else ""))
    work_dir = Path(args.work_dir)
    out_state = Path(args.state_out) if args.state_out else Path(args.out).with_suffix(".state.npz")
    texted = not args.from_state                     # components that read the English need the text
    nmm = bool(getattr(args, "nmm", False)) or (texted and bool((config.get("nmm") or {}).get("on")))
    negnmm = texted and "negation_nmm" in config
    if negnmm and nmm:
        raise SystemExit(f"{config['name']} draws the negation headshake (N1): --nmm would draw it twice; run it without --nmm")
    if negnmm:
        rec["negation_nmm"] = dict(version=NEGNMM_VERSION, layer=config["negation_nmm"]["layer"],
                                   parameters_sha256=config["negation_nmm"]["parameters_sha256"], on=True)
    if nmm:
        rec["nmm"] = dict(nmm_settings(), on=True)
        recipe = output_recipe(config, True)
        rec.update(output_recipe=recipe, output_recipe_sha256=canonical_sha256(recipe))
        rec.setdefault("warnings", []).append("--nmm: non-manual markers drawn after composition; this state is not the "
                                              "official export's (reports/nmm_layer.md)")
    guard = bool(getattr(args, "meaning_guard", False)) or (texted and (bool((config.get("meaning_guard") or {}).get("on"))
                                                                         or fallback is not None))
    for path in (out_state, record_path(args), *((Path(args.out),) if args.out else ()),
                 *((baseline_path(out_state),) if nmm or negnmm or getattr(args, "explicit_face_baseline", False) else ()),
                 *((trace_path(args),) if guard else ())):
        # before anything is written
        if path.exists():
            raise SystemExit(f"{path} exists: refusing to overwrite")
    if args.out:
        rec["avatar_check"] = check_avatar(config, Path(args.blender))
    seconds = {}
    if args.from_state:
        from evaluate_text_to_motion import at_rate
        from signtranslator.pose.multichannel import MultichannelMotion
        raw = Path(args.from_state).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if args.sha256 and sha != args.sha256:
            raise SystemExit(f"{args.from_state} does not match --sha256")
        state = at_rate(MultichannelMotion.load(Path(args.from_state), expected_sha256=sha), FPS)
        rec.update(mode="from_state", source_state=dict(path=str(args.from_state), sha256=sha))
    else:
        store = open_store(args.store, work_dir)
        t = time.time()
        bundle, bpath = ensure_bundle(args, config, config_sha, store)
        seconds["bundle"] = round(time.time() - t, 2)
        rec["models"] = model_ids(config, bundle)
        rec.update(mode="translate", bundle=dict(path=str(bpath), sha256=bundle["sha256"],
                                                 vocabulary_entries=len(bundle["vocabulary"]),
                                                 cached_words=len(bundle["words"])))
        t = time.time()
        plan = plan_text(bundle, args.text)
        rec["selection"] = dict(tokens=plan["tokens"], rows=plan["selection"], entries=plan["entries"],
                                kinds=plan["kinds"], content_tokens=plan["content_tokens"],
                                content_tokens_covered=plan["content_tokens_covered"],
                                unmatched=[" ".join(r["tokens"]) or r.get("part", "") for r in plan["selection"]
                                           if r["kind"] == "unmatched"])
        seconds["plan"] = round(time.time() - t, 3)
        if guard:                                     # reads the plan only: nothing downstream changes
            version = getattr(args, "meaning_guard_version", "v1")
            rec["meaning_guard"] = meaning_guard(args.text, plan, nmm=nmm, path=trace_path(args),
                                                 selector=selector_name(bundle), version=version)
            if not rec["meaning_guard"]["complete"]:
                print(f"meaning guard: {rec['meaning_guard']['summary']}", file=sys.stderr, flush=True)
            if rec["meaning_guard"]["status"] == "incomplete":
                rec["incomplete"] = True
                rec.setdefault("warnings", []).append(
                    "meaning guard: INCOMPLETE: a negation, modal or number of the English is missing from the output, "
                    "or a negation was added; this is not a complete translation" if version == "v1" else
                    "meaning guard: INCOMPLETE: a negation, modal, number, question, suggestion or name of the English is "
                    "missing from the output, or a negation was added; this is not a complete translation")
        if not plan["entries"]:
            rec.update(empty=True, timing_seconds=seconds)
            rec["form"] = form_label(rec)
            _write_record(rec, record_path(args))
            print(output_line(rec), flush=True)
            raise SystemExit("no word of this sentence is in the vocabulary: nothing to sign (record written)")
        t = time.time()
        sid = args.sample_id or sample_id_for(config, args.text)
        if config["draw_consensus"]:
            candidates = []
            for k, draw_words in enumerate(bundle["draws"]):
                st, rows = resolve_words(plan["entries"], bundle, config, store, work_dir, missing="fail",
                                         device=args.device, words=draw_words)
                candidates.append((st, rows))
            composed = [compose(bundle, config, plan, st, args.text, sample_id=sid) for st, _ in candidates]
            choice = consensus_choice([c[0] for c in composed], config["draw_consensus"].get("scale"))
            state, frame_plan, segments = composed[choice["pick"]]
            word_rows = candidates[choice["pick"]][1]
            rec["draw_consensus"] = choice
            seconds["words"] = round(time.time() - t, 2)
        else:
            lm = lmiss_form(bundle, config, args.text, plan) if "lexical_miss" in config else None
            mp = mpack_form(bundle, config, args.text, plan) if "meaning_pack" in config and not lm else None
            timed = timed_form(bundle, args.text, plan) if "timed_vocabulary" in config and not (mp or lm) else None
            star = star_form(bundle, args.text, plan, timed) if "timing_floor_cap" in config and not (mp or lm) else None
            states, word_rows = resolve_words(plan["entries"], bundle, config, store, work_dir, missing=args.missing,
                                              device=args.device, log=lambda m: print(m, file=sys.stderr, flush=True))
            seconds["words"] = round(time.time() - t, 2)
            t = time.time()
            frames = lm["frames"] if lm else mp["frames"] if mp else star["frames"] if star else timed["frames"] if timed else None
            state, frame_plan, segments = compose(bundle, config, plan, states, args.text, sample_id=sid, frames=frames)
            if lm:                                    # L: the lexical-miss read's own composition of R+P+L, bit for bit
                lmiss_compose_check(bundle, config, states, lm, state, frame_plan, sample_id=sid)
                rec["lexical_miss"] = dict(lm, checked_against="meaning_pack_read.compose_at (the lexical-miss read's engine)")
                if "wrist_freeze" in config:          # FL0.1: the wrist freeze read's engine on R+P+L's words, plan and frames
                    state, wf = wfreeze_compose(bundle, config, states, lm, state, frame_plan, sample_id=sid)
                    rec["wrist_freeze"] = wf
            elif mp:                                    # P: the meaning pack read's own composition of R+P, bit for bit
                mpack_compose_check(bundle, config, states, mp, state, frame_plan, sample_id=sid)
                rec["meaning_pack"] = dict(mp, checked_against="meaning_pack_read.compose_at")
            elif star:                                # T*: the T* read's own composition, bit for bit, or refused
                star_compose_check(bundle, config, states, star, state, frame_plan, sample_id=sid)
                rec["timed_vocabulary"] = dict(timed, empty_density=config["timed_vocabulary"]["empty_density"],
                                               replaced_by="timing_floor_cap (the state has T*'s frames, not these)")
                rec["timing_floor_cap"] = dict(star, checked_against="timing_floor_cap_read.compose_at")
            elif timed:                               # V_t: the read's own composition, bit for bit, or refused
                timed_compose_check(bundle, config, states, timed, state, sample_id=sid)
                rec["timed_vocabulary"] = dict(timed, empty_density=config["timed_vocabulary"]["empty_density"],
                                               checked_against="timed_vocab_read.compose_at")
        seconds["compose"] = round(time.time() - t, 3)
        rec["words"] = [dict(entry=s["word"], core=[s["lo"], s["hi"]], core_reason=s["reason"], clip_frames=s["frames"],
                             **{k: word_rows[s["word"]].get(k) for k in ("source", "cache", "state_key", "state_sha256", "seed",
                                                                        "index", "score", "scorer", "label")})
                        for s in segments]
        rec["plan"] = dict(predicted_seconds=round(frame_plan["predicted_seconds"], 4), frames=frame_plan["frames"],
                           **({"reference_seconds": round(frame_plan["reference_seconds"], 4)}
                              if "reference_seconds" in frame_plan else {}),
                           seconds=round(frame_plan["frames"] / FPS, 4), cores=list(frame_plan["cores"]),
                           gaps=list(frame_plan["gaps"]), fit=frame_plan["fit"], weights=frame_plan["weights"],
                           weight_sources=frame_plan["weight_sources"],
                           **({"squeeze_cap": frame_plan["squeeze_cap"]} if "squeeze_cap" in frame_plan else {}))
        rec["sample_id"] = sid
        if "finger_filter" in config:                 # F: the composed state's finger channels (stacked_read.compose_forms)
            from signtranslator.generation.composition_v2 import finger_filter_state
            f = config["finger_filter"]
            t = time.time()
            state = finger_filter_state(state, f["hz"], order=f["order"])
            seconds["finger_filter"] = round(time.time() - t, 3)
            rec["finger_filter"] = dict(hz=f["hz"], order=f["order"], adopted=f["verdict"]["adopted"],
                                        verdict=dict(key=f["verdict"]["key"], sha256=f["verdict"]["sha256"]))
        if negnmm:                                    # N1 (candidate v7b): after compose and the finger filter, before saving
            state, n1 = negnmm_apply(state, frame_plan, args.text, plan)
            rec["negation_nmm"].update(markers=n1["markers"], unplaced=n1["unplaced"],
                                       **{k: n1[k] for k in ("peak_yaw_deg", "brow_coefficients") if k in n1})
            if n1["markers"] and n1.get("brow_baseline"):
                write_face_baseline(rec, n1["brow_baseline"], out_state, config, args)
        if nmm:                                       # after compose (either branch), before the state is saved
            from signtranslator.grammar.nmm_layer import apply_nmm
            t = time.time()
            state, layer = apply_nmm(state, frame_plan, args.text, plan["selection"], plan["entries"])
            seconds["nmm"] = round(time.time() - t, 3)
            rec["nmm"].update(markers=layer["markers"], unplaced=layer["unplaced"],
                              **{k: layer[k] for k in ("peak_yaw_deg", "peak_pitch_deg", "brow_coefficients") if k in layer})
            if layer["markers"] and layer.get("brow_baseline"):
                write_face_baseline(rec, layer["brow_baseline"], out_state, config, args)
    if getattr(args, "explicit_face_baseline", False) and "face_baseline_file" not in rec:
        # the rater-arm form: the state's own brow medians, which draw exactly the default; for a sentence the layer
        # marked, its layer-off state has the same medians, so both arms render with the same file and settings hash
        from signtranslator.grammar.nmm_layer import brow_baseline
        write_face_baseline(rec, brow_baseline(state), out_state, config, args)
    out_state.parent.mkdir(parents=True, exist_ok=True)
    with open(out_state, "xb") as f:
        with tempfile.TemporaryDirectory() as tmp:
            sha = state.save(Path(tmp) / "s.npz")
            f.write((Path(tmp) / "s.npz").read_bytes())
    rec["state"] = dict(path=str(out_state), sha256=sha, frames=len(state.timestamps), fps=FPS)
    if args.out:
        t = time.time()
        render_dir = Path(args.render_dir) if args.render_dir else Path(args.out).with_suffix(".render")
        baseline = rec.get("face_baseline_file")
        verification = render(out_state, sha, render_dir, resolution=config["avatar"]["resolution"],
                              blender=Path(args.blender), nice=args.nice,
                              face_baseline_file=Path(baseline["path"]) if baseline else None)
        if verification["render_settings_sha256"] != rec["avatar_check"]["render_settings_sha256"]:
            raise SystemExit(f"the render ran with settings {verification['render_settings_sha256']}, not the "
                             f"{rec['avatar_check']['render_settings_sha256']} checked before it: the renderer changed (no video copied)")
        shutil.copyfile(render_dir / "avatar.mp4", args.out)
        seconds["render"] = round(time.time() - t, 2)
        rec["video"] = dict(path=str(args.out), sha256=hashlib.sha256(Path(args.out).read_bytes()).hexdigest(),
                            render_dir=str(render_dir), **render_summary(verification))
        if "meaning_guard" in rec:                   # the renderer draws no caption card (docs/AVATAR_RENDER.md)
            rec["video"]["meaning_label"] = dict(status=rec["meaning_guard"]["status"], where="record only",
                                                 why="the avatar renderer has no caption or title card")
        if not args.keep_frames:
            shutil.rmtree(render_dir / "frames", ignore_errors=True)
            shutil.rmtree(render_dir / "rerender", ignore_errors=True)
    seconds["total"] = round(time.time() - clock["start"], 2)
    rec["timing_seconds"] = seconds
    rec["form"] = form_label(rec)
    _write_record(rec, record_path(args))
    print(output_line(rec), flush=True)
    return rec


def output_line(rec: dict) -> str:
    """The line printed for each request after the record's path: the output (video, else state), the meaning trace's
    summary beside it (COMPLETE, UNCERTAIN or INCOMPLETE and the items missing: ``meaning_trace.describe``), and the form
    that ran (``form_label``: e.g. ``rc0-candidate-v4``, ``rc0-candidate-v3 (FALLBACK: <reason>)``,
    ``rc0-candidate-v2 (FALLBACK: <reason>)`` or ``official (FALLBACK: <reason>)``)."""
    out = (rec.get("video") or {}).get("path") or (rec.get("state") or {}).get("path") or "(no output: nothing to sign)"
    g = rec.get("meaning_guard")
    if g is None:
        meaning = "not traced (--meaning-guard off)" if rec.get("mode") == "translate" else "not traced (--from-state)"
    else:
        meaning = g["summary"]
    return f"{out}\tmeaning: {meaning}\tform: {rec.get('form') or form_label(rec)}"


def _write_record(rec: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "x") as f:
        f.write(json.dumps(rec, indent=1, default=float) + "\n")
    print(str(path), flush=True)


# ---- verify -------------------------------------------------------------------------------------------------------

def verify(args) -> dict:
    """Rebuild the stored official export's states (D20 rater rows, read in memory only: nothing is rendered, written or
    printed but counts) and compare their SHA-256. Official configuration only."""
    config, config_sha = load_config(config_path(args.config))
    if not is_official(config) or config["draw_consensus"]:
        raise SystemExit("verify compares the pinned official configuration with its stored export")
    store = open_store(args.store, Path(args.work_dir))
    bundle, _ = ensure_bundle(args, config, config_sha, store)
    export = pinned_json(store, *EXPORT_INDEX)
    rows = [r for r in export["states"] if r["form"] == EXPORT_FORM and not r["empty"]][:args.count]
    same = frames_same = cached = 0
    for r in rows:
        plan = plan_text(bundle, r["text"])
        if plan["entries"] != [w["word"] for w in r["words"]]:
            continue                                     # counted: same_words falls short, and verify fails below
        states, rows_ = resolve_words(plan["entries"], bundle, config, store, Path(args.work_dir), missing="fail", device="cpu")
        cached += 1
        state, frame_plan, _ = compose(bundle, config, plan, states, r["text"], sample_id=r["sample_id"])
        with tempfile.TemporaryDirectory() as t:
            sha = state.save(Path(t) / "s.npz")
        same += sha == r["state_sha256"]
        frames_same += frame_plan["frames"] == r["frames"]
    out = dict(checked=len(rows), same_words=cached, same_frames=frames_same, same_sha256=same)
    print(json.dumps(out), flush=True)
    if not rows or same != len(rows) or cached != len(rows) or frames_same != len(rows):
        raise SystemExit("the rebuilt states differ from the stored export")
    return out


# ---- command line --------------------------------------------------------------------------------------------------

#: ``--meaning-guard``'s optional version argument -> ``meaning_trace``'s version
GUARD_VERSIONS = ("v1", "v2")


def _guard_version_argv(argv: list[str]) -> list[str]:
    """``--meaning-guard v2`` and ``--meaning-guard=v2`` as ``--meaning-guard --meaning-guard-version v2``: the flag
    stays a switch, so ``--meaning-guard "Some text"`` still reads the text as the sentence (only a following ``v1``
    or ``v2`` is taken as the version)."""
    out, k = [], 0
    while k < len(argv):
        a = argv[k]
        if a.startswith("--meaning-guard="):
            out += ["--meaning-guard", "--meaning-guard-version", a.split("=", 1)[1]]
        elif a == "--meaning-guard" and k + 1 < len(argv) and argv[k + 1] in GUARD_VERSIONS:
            out += ["--meaning-guard", "--meaning-guard-version", argv[k + 1]]
            k += 1
        else:
            out.append(a)
        k += 1
    return out


def parse_args(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in SUBCOMMANDS and argv[0] not in ("-h", "--help"):
        argv = ["translate", *argv]
    argv = _guard_version_argv(argv)
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("translate", help="English text (or a stored state) to an avatar video and its record")
    t.add_argument("text", nargs="?", help="the English sentence")
    t.add_argument("--from-state", help="render this local canonical-state .npz instead of composing (no text step)")
    t.add_argument("--sha256", help="--from-state's expected SHA-256")
    t.add_argument("--out", help="the video to write (.mp4); omit with --no-render")
    t.add_argument("--no-render", action="store_true", help="stop after the composed state (needs --state-out)")
    t.add_argument("--state-out", help="where the composed state goes (default: <out>.state.npz)")
    t.add_argument("--record", help="the record (default: <out>.json)")
    t.add_argument("--render-dir", help="the render's folder (default: <out>.render)")
    t.add_argument("--keep-frames", action="store_true", help="keep the rendered PNG frames")
    t.add_argument("--missing", default="generate", choices=("generate", "fail"),
                   help="a word no stored cache holds: generate it here (default) or stop")
    t.add_argument("--device", default="cpu", choices=("cpu",), help="where missing words are generated (MPS: the prior "
                   "loads float64 buffers MPS refuses)")
    t.add_argument("--allow-candidate", action="store_true", help="run a configuration not adopted by a declared read")
    t.add_argument("--require-switch", action="store_true", help="a switched candidate (rc0, rc0-candidate-v4, "
                   "rc0-candidate-v3, rc0-candidate-v2, rc0-candidate) must be switched on by its stored verdict(s): exit "
                   "non-zero instead of falling back")
    t.add_argument("--sample-id", help=argparse.SUPPRESS)
    t.add_argument("--blender", default=str(DEFAULT_BLENDER))
    t.add_argument("--nice", type=int, default=10, help="niceness of the render process (0: none)")
    t.add_argument("--nmm", action="store_true", help="draw the non-manual markers (negation, wh, yes/no) after composition "
                   "(signtranslator/grammar/nmm_layer.py; off by default)")
    t.add_argument("--meaning-guard", action="store_true", help="trace the English's negation, modality, numbers, "
                   "questions, names and pronouns to the plan, write <record>.meaning_trace.json and mark the record "
                   "incomplete when a negation, modal or number is missing (signtranslator/planning/meaning_trace.py; "
                   "off by default). --meaning-guard v2: the trace's version 2, which also makes questions, suggestions "
                   "and names critical (opt-in until reviewed; alone, the flag runs v1)")
    t.add_argument("--meaning-guard-version", choices=GUARD_VERSIONS, default=None, help=argparse.SUPPRESS)
    t.add_argument("--explicit-face-baseline", action="store_true", help="always render with a brow baseline file: the "
                   "state's own medians when the layer wrote none (a rater arm with the layer off), so every arm has one "
                   "settings-hash form; off by default")
    b = sub.add_parser("build-bundle", help="build (or rebuild into a new file) the configuration's bundle")
    b.add_argument("--out", required=True)
    v = sub.add_parser("verify", help="rebuild stored official states and compare their hashes")
    v.add_argument("--count", type=int, default=20)
    for q in (t, b, v):
        q.add_argument("--config", default=RC0_ALIAS if q is t else str(DEFAULT_CONFIG),
                       help="a configuration file, or a name: rc0 (translate's default: RC0 as it ships, i.e. candidate "
                       "v5, configs/rc0/candidate_v5.json, when the four stored verdicts pinned in the code, the timed "
                       "vocabulary read's, the timing floor and cap read's, the meaning pack read's and the L-confirm "
                       "read's, switch it on; else candidate v4 when the first three do; else candidate v3 when the first "
                       "two do; else candidate v2 when the timed verdict alone does; else the official configuration with "
                       "the meaning guard; each fallback with a message), rc0-candidate-v5 (the same as rc0), "
                       "rc0-candidate-v4 (configs/rc0/candidate_v4.json, switched on by the first three verdicts, else "
                       "candidate v3, v2 or the official configuration), rc0-candidate-v3 (configs/rc0/candidate_v3.json, switched on by the timed and "
                       "T* verdicts, else candidate v2 or the official configuration), rc0-official (the official "
                       "configuration; build-bundle's and verify's default), rc0-candidate-v2 (configs/rc0/candidate_v2.json, "
                       "switched on by the timed verdict, else the official configuration), or rc0-candidate "
                       "(configs/rc0/candidate_v1.json, run only when the stored stacked verdict switches it on; otherwise "
                       "translate falls back to the official configuration with a message)")
        q.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
        q.add_argument("--store", default="r2", help="r2 (R2_* environment) or dir:/path")
        if q is not b:
            q.add_argument("--bundle", help="a built bundle (default: <work-dir>/bundles/<config>.json, built on first use)")
    args = p.parse_args(argv)
    if args.command == "translate":
        if bool(args.text) == bool(args.from_state):
            p.error("give the English text or --from-state, not both")
        if args.sha256 and not args.from_state:
            p.error("--sha256 goes with --from-state")
        if args.nmm and args.from_state:
            p.error("--nmm reads the English text: not with --from-state")
        if args.meaning_guard and args.from_state:
            p.error("--meaning-guard reads the English text: not with --from-state")
        if args.require_switch and args.from_state:
            p.error("--require-switch reads the switch: not with --from-state (a re-render reads no switch)")
        if args.meaning_guard_version is not None and not args.meaning_guard:
            p.error("the guard's version goes with --meaning-guard")
    if args.command == "translate":
        args.meaning_guard_version = args.meaning_guard_version or "v1"
        if args.no_render:
            if args.out:
                p.error("--no-render writes no video: drop --out")
            if not args.state_out:
                p.error("--no-render needs --state-out")
        elif not args.out:
            p.error("--out is required (or --no-render with --state-out)")
        elif Path(args.out).suffix.lower() != ".mp4":
            p.error("--out must name an .mp4 file")
        if args.text is not None and not args.text.strip():
            p.error("the text is empty")
    if args.command == "verify" and args.count < 1:
        p.error("--count must be at least 1")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.command == "translate":
        translate(args)
    elif args.command == "build-bundle":
        config, config_sha = load_config(config_path(args.config), allow_candidate=True)
        out = Path(args.out)
        if out.exists():
            raise SystemExit(f"{out} exists: refusing to overwrite")
        import asllrp_gloss_corpus as agc
        store = open_store(args.store, Path(args.work_dir))
        fit_store = CachingStore(agc._store(args.store), Path(args.work_dir) / "objects") if args.store == "r2" else store
        bundle = build_bundle(store, config, config_sha, fit_store=fit_store)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "x") as f:
            f.write(json.dumps(bundle, sort_keys=True))
        print(f"{out} {bundle['sha256']}", flush=True)
    else:
        verify(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
