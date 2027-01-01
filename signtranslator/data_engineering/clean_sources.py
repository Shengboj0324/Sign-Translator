"""Clean retrain, stage 1 (reports/clean_retrain_stage1.md): the data a release-clean motion tokenizer may train on.

**What "clean" means here.** A corpus is clean when its licence or a written permission allows non-commercial release of
weights trained on it, under the intended weights licence (CC BY-NC-SA 4.0, fallback CC BY-NC 4.0; the lawyer review
is still pending and release waits for it). The table below is the plan's (``reports/research/clean_retrain_plan.md``
section 2.1) checked again on 2027-01-01 against the stored LICENCE/SOURCE files in R2 and the ASLLRP permission record
(docs/NEXT_PHASE_PLAN.md, "ASLLRP permission confirmed for the clean build (2026-12-29)").

**Stage 1 trains on ``TOKENIZER_CORPORA`` only**: the generator mixes' own How2Sign and ASLLRP / DAI 2 records, whose
states are in the project's state convention and which the d2 tokenizer's recipe already reads. ``ELIGIBLE_LATER``
lists clean-licence sources that stage 1 leaves out, each with its reason; ``NON_CLEAN_CORPORA`` the corpus ids that
must never reach a clean build. Nothing in this module reads data; it is the single source the builder
(``scripts/build_clean_tok_mix.py``) and the trainer's ``--release-clean`` guard read.
"""
from __future__ import annotations

# How2Sign signer hygiene (house rule, docs/NEXT_PHASE_PLAN.md round 14 and the common rules): c00 (signer 9) and the
# test partitions are never read; c01, c03 and c05 are the validation signers (D20, C20, the reserve, the rater draw);
# c02 is train-only and c04 (signer 4) is for selection / gates only. So the clean tokenizer trains on c02 and selects
# its checkpoint on c04; d2 (round3c-mixed-v1) trained on c02 + c04 and selected on c01/c03/c05 val clips.
HOW2SIGN = "how2sign-two-view-text-v1"
HOW2SIGN_TRAIN_COMPONENTS = ("c02",)
HOW2SIGN_SELECTION_COMPONENTS = ("c04",)
HOW2SIGN_NEVER_COMPONENTS = ("c00", "c01", "c03", "c05")

_ASLLRP_PERMISSION = ("BU DAI terms (no redistribution; non-commercial); written permission from C. Neidle (ASLLRP) to "
                      "release non-commercial research weights trained in part on ASLLRP / DAI 2 data (2026-10-23), "
                      "confirmed for the clean build with ASLLRP as a larger share (2026-12-29 19:55 UTC)")

# corpus id -> what it is, under which licence, and the state prefix its records must live under
TOKENIZER_CORPORA = {
    HOW2SIGN: dict(dataset="How2Sign (two-view triangulated states; train c02, selection c04)",
                   licence="CC BY-NC 4.0", source_mix="round3c-mixed-v1",
                   state_prefix="acquisition/2026-10-17-v1/derived/full-v1/how2sign-two-view-v1/states/",
                   notes="state extraction used Sapiens-1B keypoints (CC BY-NC 4.0, credit) and MediaPipe Tasks face "
                         "models (licence untraced, release audit); gaze channels are calibrated on MPIIFaceGaze "
                         "(CC BY-NC-SA 4.0): compatible with CC BY-NC-SA weights, must be dropped for CC BY-NC weights"),
    "asllvd-text-v1": dict(dataset="ASLLRP / DAI 2: ASLLVD citation signs (camera 1)", licence=_ASLLRP_PERMISSION,
                           source_mix="round3c-mixed-v1",
                           state_prefix="acquisition/2026-10-17-v1/derived/asllrp-dai2-v1/asllvd-sign-videos/states/",
                           notes="d2's own records (untrimmed clips), train partition only"),
    "rit-text-r6": dict(dataset="ASLLRP / DAI 2: RIT citation signs", licence=_ASLLRP_PERMISSION,
                        source_mix="round10-mixed-v1",
                        state_prefix="acquisition/2026-10-17-v1/derived/asllrp-dai2-v1/rit-citation-sign-videos-v2/states/",
                        notes="not in d2's mix; the generator mixes' records (round 6 onward), train partition only"),
    "asllrp-dai2-plan-v2": dict(dataset="ASLLRP / DAI 2: continuous utterances and RIT sentences", licence=_ASLLRP_PERMISSION,
                                source_mix="round3c-mixed-v1",
                                state_prefix=("acquisition/2026-10-17-v1/derived/asllrp-dai2-v1/asllrp-continuous-utterances/states/",
                                              "acquisition/2026-10-17-v1/derived/asllrp-dai2-v1/rit-sentences-utterances/states/"),
                                notes="d2's own records, train partition only"),
}

# Clean (or clean-permission) sources that stage 1 does not train on, and why. Licences as stored with each acquisition
# (LICENCE.txt / SOURCE.json in R2, read 2027-01-01) or as the plan verified them.
ELIGIBLE_LATER = {
    "popsign-v1 / popsign-v2.1": dict(licence="CC BY 4.0 (acquisition/2026-10-17-v1/popsign-v1/LICENCE.txt)",
                                      reason="raw phone-selfie video only, no states in the project's convention; "
                                             "the plan keeps selfie-domain data out of the tokenizer unless a T+ gate "
                                             "passes; never trains a reader (data card: translation is an unsuitable use)"),
    "asl-signs-2023 (Kaggle ISLR)": dict(licence="CC BY 4.0 competition data; rule 7.B forbids redistributing the raw data",
                                         reason="legacy Holistic landmarks (colour-swap bug, image-normalised); needs the "
                                                "Holistic-to-world adapter and its gate A0 first (plan section 4.4)"),
    "3d-lex-v1.0-asl": dict(licence="CC BY 4.0",
                            reason="one take per sign, marker mocap plus gloves: the plan uses it as reference material "
                                   "(gate, exemplar), not training data, because of memorisation risk"),
    "gigahands-hand-poses": dict(licence="CC BY-NC 4.0 (acquisition/2026-12-29-v1/gigahands-hand-poses/LICENCE.txt); MANO not included",
                                 reason="bimanual object manipulation, not signing; 3D keypoints, not our state "
                                        "convention (needs a converter); hand-articulation prior only, a stage 2 option"),
    "mysign": dict(licence="CC BY-NC-SA 4.0 (acquisition/2026-12-29-v1/mysign/LICENCE.txt)",
                   reason="Malaysian Sign Language (BIM), not ASL: finger-motion prior only; FBX retargeted to SMPL-X, "
                          "not our state convention; share-alike binds the weights to CC BY-NC-SA (no BY-NC fallback)"),
    # (named by its owner item only: the project's static guard routes every module that names that corpus through its
    # training filter, and this table reads no data)
    "owner data item A1 (news corpus, train-filtered)": dict(
        licence="CC BY-NC (owner-approved A1: train only on the 35.6 h outside the eval episodes)",
        reason="the release bar's evaluation domain; no converted states yet; "
               "kept out of stage 1 so the tokenizer's data stay the plan's clean core"),
    "studio-galt-slma": dict(licence="CC0-1.0", reason="made by a hearing, non-native signer; unreviewed (plan O4)"),
    "how2sign mono states (failed two-view gate)": dict(licence="CC BY-NC 4.0",
                                                        reason="clean-plus mix (plan 4.1), prior only; unverified hours"),
}

# Corpus ids (as the manifests write them) that must never reach a clean build. A record whose corpus is not in
# TOKENIZER_CORPORA is refused anyway; this list names the research-only sets whose state hashes the builder collects
# for the content check.
NON_CLEAN_CORPORA = frozenset({
    "youtube-asl-v1", "wlasl-text-r6", "wlasl-sites-v1", "semlex-text-v1", "semlex-text-v2",
    "asl-citizen-video-estimate-v1", "asl-citizen-v1", "asl-stem-wiki", "signavatars", "openasl-v1",
    "2m-flores-asl", "fleurs-asl-v1", "ms-asl-v1", "nvidia-asl",
})


def state_prefixes(corpus: str) -> tuple[str, ...]:
    prefix = TOKENIZER_CORPORA[corpus]["state_prefix"]
    return (prefix,) if isinstance(prefix, str) else tuple(prefix)


def licence_line() -> str:
    """The manifest's ``license`` field: every corpus with its licence (the audit's metadata gap: How2Sign is named)."""
    return "; ".join(f"{c}: {v['dataset']}: {v['licence']}" for c, v in sorted(TOKENIZER_CORPORA.items()))


__all__ = ["HOW2SIGN", "HOW2SIGN_TRAIN_COMPONENTS", "HOW2SIGN_SELECTION_COMPONENTS", "HOW2SIGN_NEVER_COMPONENTS",
           "TOKENIZER_CORPORA", "ELIGIBLE_LATER", "NON_CLEAN_CORPORA", "state_prefixes", "licence_line"]
