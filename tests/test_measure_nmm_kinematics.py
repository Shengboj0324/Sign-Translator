"""The NMM kinematics measurement reads signer groups c02 and c04 only: never c00 (held out) nor the validation signers
c01, c03, c05 (round20_lib.COMPONENTS: D20, C20, the reserve and the rater draw), whose rows sit in How2Sign's train CSV.
Checked on the real fold plan with a store that records every state key asked for."""
import collections
import json

import pytest

import scripts.measure_nmm_kinematics as M
from scripts.round20_lib import COMPONENTS

PLAN = json.loads(M.PLAN.read_text())["sample_components"]


def names_by_component(k=12):
    out = collections.defaultdict(list)
    for name, comp in sorted(PLAN.items()):
        if len(out[comp]) < k:
            out[comp].append(name)
    return out


def test_the_forbidden_groups_are_the_held_out_and_validation_signers():
    assert set(M.forbidden_components()) == {"c00", *COMPONENTS} and set(M.MEASURED_COMPONENTS) == {"c02", "c04"}
    assert not set(M.forbidden_components()) & set(M.MEASURED_COMPONENTS)


@pytest.mark.parametrize("comp", ["c00", "c01", "c03", "c05"])
def test_a_forbidden_clip_is_refused(comp):
    name = names_by_component()[comp][0]
    assert M.eligible([dict(SENTENCE_NAME=name)], PLAN) == []
    with pytest.raises(SystemExit, match="refused before any state is read"):
        M.check_rows([dict(SENTENCE_NAME=name)], PLAN)
    M.check_rows([dict(SENTENCE_NAME=names_by_component()["c02"][0])], PLAN)
    with pytest.raises(SystemExit):
        M.check_rows([dict(SENTENCE_NAME="not-in-the-fold-plan")], PLAN)


def test_the_measurement_reads_no_state_of_a_forbidden_group(tmp_path, monkeypatch):
    names = names_by_component()
    texts = ["I don't like it.", "Where is it?", "Is it good?", "Cut the onion."]
    rows = [f"v\tv\t{k}\t{n}\t0\t1\t{texts[k % 4]}" for comp in sorted(names) for k, n in enumerate(names[comp])]
    csv = ("VIDEO_ID\tVIDEO_NAME\tSENTENCE_ID\tSENTENCE_NAME\tSTART_REALIGNED\tEND_REALIGNED\tSENTENCE\n" + "\n".join(rows)).encode()
    asked = []

    class Store:
        def __init__(self, env):
            pass

        def get(self, key):
            if key == M.CSV_KEY:
                return csv
            asked.append(key)
            raise KeyError(key)
    import signtranslator.data.text_motion_dataset as tmd
    monkeypatch.setattr(tmd, "R2Store", Store)
    out = tmp_path / "k.json"
    assert M.main(["--output", str(out), "--workers", "1"]) == 0
    read = [k.rsplit("/", 1)[-1].removesuffix(".npz") for k in asked]
    assert read and {PLAN[n] for n in read} <= set(M.MEASURED_COMPONENTS)
    summary = json.loads(out.read_text())
    assert summary["measured_components"] == ["c02", "c04"] and summary["forbidden_components"] == ["c00", "c01", "c03", "c05"]
