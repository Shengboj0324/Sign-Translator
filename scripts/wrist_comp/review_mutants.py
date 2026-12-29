"""Mutation run of the independent review (``reports/wrist_composition_review.md``): each mutant of
``signtranslator/generation/wrist_composition.py`` is loaded in place of the module (a pytest plugin written to a temporary folder; the
repository is never edited) and the given test files are run against it with ``-W error``. Prints killed / SURVIVED per mutant.

    OMP_NUM_THREADS=1 nice python scripts/wrist_comp/review_mutants.py tests/test_wrist_composition.py [tests/test_wrist_composition_review.py]
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
MODULE = ROOT / "signtranslator/generation/wrist_composition.py"

PLUGIN = '''import importlib.util, os, sys
import signtranslator.generation as pkg
spec = importlib.util.spec_from_file_location("signtranslator.generation.wrist_composition", os.environ["WC_MUTANT"])
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
pkg.wrist_composition = mod
'''

MUTANTS = [
    ("trim: <= tau -> < tau", "<= tau)) if ok.any()", "< tau)) if ok.any()"),
    ("trim: lead compares to the adjacent frame (step size), not the sign pose", "near(a - 1, lo0)", "near(a - 1, a)"),
    ("trim: trail compares to the adjacent frame (step size), not the sign pose", "near(b + 1, hi0)", "near(b + 1, b)"),
    ("trim: every wrist -> any wrist", "np.all(np.linalg.norm(wrists[t] - wrists[ref]", "np.any(np.linalg.norm(wrists[t] - wrists[ref]"),
    ("trim: no valid pair -> far (cut)", "if ok.any() else True", "if ok.any() else False"),
    ("trim: reference validity ignored", "ok = valid[t] & valid[ref]", "ok = valid[t] | True & valid[t]"),
    ("trim: lead stops one frame early", "while a - 1 >= lo and", "while a - 1 > lo and"),
    ("trim: trail stops one frame early", "while b + 1 <= hi and", "while b + 1 < hi and"),
    ("trim: nesting check dropped", "if not (lo <= lo0 <= hi0 <= hi):", "if False:"),
    ("final_lengthening: last core, not last non-empty", "k = max((i for i, c in enumerate(cores) if c > 0), default=None)",
     "k = len(cores) - 1 if cores else None"),
    ("final_lengthening: floor instead of round", "int(round(cores[k] * float(factor)))", "int(cores[k] * float(factor))"),
    ("final_lengthening: frames not updated", 'frames = int(plan["frames"]) + added', 'frames = int(plan["frames"])'),
    ("core_spans: lead ignored", 't = [], int(plan.get("lead") or 0)', "t = [], 0"),
    ("core_spans: gap not added", '            t += int(plan["gaps"][k])', "            t += 0"),
    ("clip_wrists: mean midpoint", "mid = np.median((p[both, 0] + p[both, 1]) / 2, axis=0)", "mid = np.mean((p[both, 0] + p[both, 1]) / 2, axis=0)"),
    ("clip_wrists: wrists swapped", "WRISTS = (4, 5)", "WRISTS = (5, 4)"),
    ("hold: perseveration takes the preceding sign's first frame", "range(spans[a - 1][1], spans[a - 1][0] - 1, -1)",
     "range(spans[a - 1][0], spans[a - 1][1] + 1)"),
    ("hold: anticipation takes the following sign's last frame", "range(spans[b + 1][0], spans[b + 1][1] + 1)",
     "range(spans[b + 1][1], spans[b + 1][0] - 1, -1)"),
    ("hold: untracked source frames allowed (N5)", "tracked = body.valid[:, cols].all(axis=1)", "tracked = np.ones(T, bool)"),
    ("hold: medoid -> argmax", "return int(np.argmin(d))", "return int(np.argmax(d))"),
    ("hold: joins not re-bridged", "        if held[g0 - 1] and held[g1 + 1]:\n            continue", "        if True:\n            continue"),
    ("hold: re-bridge weights include the endpoints", "alpha = (np.arange(n) + 1.) / (n + 1)", "alpha = np.arange(n) / max(n - 1, 1)"),
    ("hold: validity ignored", "values=np.where(c.valid[..., None], v, 0.)", "values=np.where(True, v, 0.)"),
    ("hold: strength 0 allowed", "if not 0. < float(strength) <= 1.:", "if not 0. <= float(strength) <= 1.:"),
    ("variant_key: variant dropped (B2)", "    return tuple(words), tuple(groups), int(frames), v\n", "    return tuple(words), tuple(groups), int(frames)\n"),
    ("nested_windows: no clamp (N1)", "a = min(max(int(lo0), lo), hi)", "a = int(lo0)"),
    ("trim_window: trail uses the lead tau", "tau if tau_trail is None else tau_trail", "tau"),
    ("freeze: the other side not masked", "only[:, 1 - j] = False\n        a, b = travel_trim_window(w, only, lo, hi, lo0, hi0, t)\n        cols",
     "pass\n        a, b = travel_trim_window(w, only, lo, hi, lo0, hi0, t)\n        cols"),
    ("freeze: trail held at the window's end, not the near frame", "(range(b + 1, hi + 1), b)", "(range(b + 1, hi + 1), hi)"),
    ("distance_joins: one frame too many", "int(np.ceil(d * FPS / v)) - 1", "int(np.ceil(d * FPS / v))"),
    ("frozen_margin_frames: trail not counted", "n += (a - lo) + (hi - b)", "n += (a - lo)"),
    ("final_hold: holds the first frame", "np.full(int(frames), len(state.timestamps) - 1, dtype=int)", "np.full(int(frames), 0, dtype=int)"),
]


def run(tests, source: str, tmp: Path) -> int:
    (tmp / "wc_mutant.py").write_text(source)
    env = dict(os.environ, WC_MUTANT=str(tmp / "wc_mutant.py"), PYTHONPATH=f"{tmp}{os.pathsep}{ROOT}", OMP_NUM_THREADS="1")
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-W", "error", "-p", "no:cacheprovider", "-p", "wc_mutplugin", *tests],
                          cwd=ROOT, env=env, capture_output=True, text=True).returncode


def main(argv=None) -> int:
    tests = list(argv if argv is not None else sys.argv[1:]) or ["tests/test_wrist_composition.py"]
    src = MODULE.read_text()
    survivors = []
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        (tmp / "wc_mutplugin.py").write_text(PLUGIN)
        if run(tests, src, tmp) != 0:
            raise SystemExit("the unmutated module fails under the plugin")
        for name, a, b in MUTANTS:
            if src.count(a) != 1:
                raise SystemExit(f"{name}: pattern found {src.count(a)} times")
            rc = run(tests, src.replace(a, b), tmp)
            print(f"{'killed' if rc else 'SURVIVED':9s} {name}", flush=True)
            if not rc:
                survivors.append(name)
    print(f"{len(MUTANTS) - len(survivors)} of {len(MUTANTS)} killed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
