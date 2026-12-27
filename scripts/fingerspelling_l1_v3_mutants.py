"""L1 v3 mutation harness: each mutant edits one line of v3 code, runs tests/test_fingerspelling_l1_v3.py, restores the file.
Every mutant must be KILLED (a test fails). Run from a clean checkout: python scripts/fingerspelling_l1_v3_mutants.py"""
import subprocess, sys
from pathlib import Path
W = str(Path(__file__).resolve().parents[1])
V3F, F3F, S3F = ('scripts/fingerspelling_l1_v3.py', 'signtranslator/data_engineering/fingerspelling_v3.py',
                 'scripts/fingerspelling_l1_v3_sets.py')
muts = [
 ('align skip rule', F3F, 'skip_ok[2:] = (ext[2:] != BLANK) & (ext[2:] != ext[:-2])', 'skip_ok[2:] = ext[2:] != BLANK'),
 ('align end state', F3F, '    end = [s_len - 1, s_len - 2] if s_len > 1 else [0]', '    end = [s_len - 1] if s_len > 1 else [0]'),
 ('span limits', F3F, '        s["lo"] = 0 if k == 0 else (out[k - 1]["last"] + s["first"]) // 2 + 1', '        s["lo"] = 0 if k == 0 else out[k - 1]["last"]'),
 ('crop limits', F3F, '    start = max(spans[i]["lo"], spans[i]["first"] - int(margin_left))', '    start = spans[i]["first"] - int(margin_left)'),
 ('crop one word', F3F, '        if "a" <= ch <= "z":', '        if ch != " ":'),
 ('held drop', F3F, '    if drop_p > 0:\n        drop = rng.random(n) < drop_p', '    if False:\n        drop = rng.random(n) < drop_p'),
 ('held noise', F3F, '    hl, hr = hand_noise(hl, noise_sd, rng), hand_noise(hr, noise_sd, rng)', '    pass'),
 ('plan replacement', F3F, '            idx += [int(i) for i in rng.permutation(size)]', '            idx += [int(i) for i in rng.integers(0, size, size=size)]'),
 ('plan full once', F3F, '    plan = [("full", k) for k in range(n_full)]', '    plan = [("full", int(k)) for k in rng.integers(0, n_full, size=n_full)]'),
 ('wilson z', F3F, 'def wilson_lower(successes: int, n: int, z: float = 1.959963984540054)', 'def wilson_lower(successes: int, n: int, z: float = 1.6448536269514722)'),
 ('style pair gate', V3F, '                       and le(fa(n, "clean") - fa(n, "swap"), g["style_pair_max_rise"])', '                       and True'),
 ('GX all read', V3F, '        GX=gx.get("clips") == g["gx_clips"] and', '        GX=True and'),
 ('GF min items', V3F, '        GF_rest=fa_n("aslc_rest", "clean") >= g["gf_min_items"] and', '        GF_rest=True and'),
 ('GF clean style', V3F, '        GF_lex=fa_n("aslc_lex", "clean") >= g["gf_min_items"] and le(fa("aslc_lex", "clean"), g["gf_lex_max_letters"]),', '        GF_lex=fa_n("aslc_lex", "clean") >= g["gf_min_items"] and le(fa("aslc_lex", "swap"), g["gf_lex_max_letters"]),'),
 ('held correct share', V3F, '        and (held.get("correct_share") or 0) >= g["g3b_held_min_correct"],', '        and True,'),
 ('frozen bound', V3F, '        G3g_frozen=le(ctl("frozen_shape", "letters_per_clip"), g["g3g_frozen_max_letters"]),', '        G3g_frozen=True,'),
 ('nan fails', V3F, '        return v is not None and v == v and v <= bound', '        return v is not None and not v > bound'),
 ('h2s out of negdev', V3F, '                if not h2s and negdev_participant(e.signer, salt, frac):', '                if negdev_participant(e.signer, salt, frac):'),
 ('rest kind', V3F, '                key = "neg_sign_h2s" if h2s else ("neg_sign" if kind == "whole" else "neg_rest")', '                key = "neg_sign_h2s" if h2s else "neg_sign"'),
 ('preflight GX selection', V3F, '    if len(recs) != sel["total"] or got != want:', '    if False:'),
 ('preflight before marker', V3F, '    pre = preflight(store, d, run_prefix)                         # every metadata/SHA check BEFORE the marker', '    pre = None'),
 ('read once', V3F, '    if store.exists(f"{run_prefix}/validation/validation.json") or store.exists(f"{run_prefix}/validation/started.json"):', '    if False:'),
 ('load_set SHA', V3F, '        if hashlib.sha256(b).hexdigest() != s["sha256"]:\n            raise SystemExit(f"ALERT {s[\'key\']} differs from its pin")\n        out.append(b)', '        out.append(b)'),
 ('v2 checkpoint pin in preflight', V3F, '    if hashlib.sha256(store.get(V2_CHECKPOINT_KEY)).hexdigest() != V2_CHECKPOINT_SHA256:\n        raise SystemExit("ALERT preflight: the frozen v2 checkpoint differs from its pin")', '    pass'),
 ('loss normalisation', V3F, '    return loss / max(1, int(tl.sum()) + sum(1 for t in targets if not t))', '    return loss / max(1, int(tl.sum()))'),
 ('selection FA constraint', V3F, '    ok = [h for h in evals if h["dev_false_alarm"] <= max_fa]', '    ok = evals'),
 ('code digest check', V3F, '    if not m or m.group(1) != code_digest(root):', '    if not m:'),
 ('declared sha check', V3F, '    if declared_sha is not None and sha != declared_sha:', '    if False:'),
 ('held peak middle', V3F, '    k = letters[len(letters) // 2]\n    rec, pose, left, right, times = clip_landmarks(corpus, e)', '    k = letters[0]\n    rec, pose, left, right, times = clip_landmarks(corpus, e)'),
 ('letter exact', V3F, '    correct = sum(1 for r, t in zip(lo, truth) if r == t)', '    correct = sum(1 for r, t in zip(lo, truth) if r.startswith(t))'),
 ('crop ids', V3F, '                ids = e.ids[i0:j0 + 1]', '                ids = e.ids[i0:j0]'),
 ('kind_of strict', V3F, '    if len(parts) < 3 or parts[-2] not in ("whole", "rest-start", "rest-end"):', '    if len(parts) < 3:'),
 ('lexical initialized', S3F, '    if rec.get("Initialized.2.0") == "1" or rec.get("LexicalClass") == "Name":', '    if rec.get("LexicalClass") == "Name":'),
 ('lexical loan', S3F, '    if rec.get("FingerspelledLoanSign.2.0") == "1":\n        return "excluded"', '    if False:\n        return "excluded"'),
 ('number words', S3F, 'or b in NUMBER_WORDS or', 'or'),
 ('name filter', S3F, '        if k > 0 and core[:1].isupper() and core not in ("I", "I\'m", "I\'ll", "I\'ve", "I\'d"):', '        if False:'),
 ('signer side', S3F, '        side = "gate" if gate_participant(r["Participant ID"]) else "train"', '        side = "gate" if hash(r["Video file"]) % 5 == 0 else "train"'),
 ('rest end', S3F, '    return [("rest-start", holistic[:k], times[:k]), ("rest-end", holistic[n - k:], times[n - k:])]', '    return [("rest-start", holistic[:k], times[:k]), ("rest-end", holistic[n - k:], times[:k])]'),
 ('gx camera', S3F, '        if re.fullmatch(r"[A-Z]", lab) and r["source"].get("camera") == 1:', '        if re.fullmatch(r"[A-Z]", lab):'),
 ('align training only', V3F, '    train = [e for e in corpus.entries if e.split == "train"]          # TRAINING clips only', '    train = list(corpus.entries)'),
 ('alignment cache bind', V3F, '    if a["v2_checkpoint_sha256"] != V2_CHECKPOINT_SHA256 or a["cache_digest"] != cache_digest(manifest):', '    if a["v2_checkpoint_sha256"] != V2_CHECKPOINT_SHA256:'),
 ('pools guard', V3F, '    if len(data.aligned) < MIN_ALIGNED_SHARE * n_train:', '    if False:'),
 ('align once', V3F, '    if store.exists(key):\n        raise SystemExit(f"ALERT {key} exists: an alignment is written once")', '    pass'),
 ('hold offset', V3F, '    return min(span["peak"] + HOLD_OFFSET_FRAMES, span["hi"])', '    return span["peak"]'),
 ('kind_of strict', V3F, '    if len(parts) < 3 or parts[-2] not in ("whole", "rest-start", "rest-end"):', '    if len(parts) < 3:'),
 ('letter tokens', V3F, '    return [k for k, ch in enumerate(token_text(e)) if ch in LETTERS]', '    return [k for k, ch in enumerate(e.prompt) if ch in LETTERS]'),
 ('token text in crops', V3F, '                ij = F3.pick_crop(token_text(e), rng, c["max_letters"], c["p_single"])', '                ij = F3.pick_crop(e.prompt, rng, c["max_letters"], c["p_single"])'),
 ('present frame', F3F, '    idx = np.flatnonzero(np.asarray(present, dtype=bool) & (c >= t_lo - 1e-6) & (c <= t_hi + 1e-6))', '    idx = np.flatnonzero((c >= t_lo - 1e-6) & (c <= t_hi + 1e-6))'),
 ('GI no-hand skip', V3F, '    if not spelling_present(left, right).any():\n        return "no_hand"', '    if False:\n        return "no_hand"'),
 ('GF visible filter', V3F, '                    if kind_of(vn) in kinds and (not need_visible or item_key(vn) in visible):', '                    if kind_of(vn) in kinds:'),
 ('GF pairing key', V3F, '    return video_name.rsplit(":", 1)[0]', '    return video_name'),
 ('job preflight order', 'runpod/fleet/fingerspelling_l1_v3.sh', 'if [ "$PHASE" = validate ]; then\n  run_in "$STEP_TIMEOUT" preflight', 'if [ "$PHASE" = validate ]; then\n  true || run_in "$STEP_TIMEOUT" preflight_'),
]
tests = ['tests/test_fingerspelling_l1_v3.py']
killed = 0
for name, f, old, new in muts:
    p = Path(W) / f
    src = p.read_text()
    if src.count(old) != 1:
        print(f"{name}: PATTERN {src.count(old)}", flush=True)
        continue
    p.write_text(src.replace(old, new))
    try:
        r = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-x', '-W', 'error', *tests], cwd=W, capture_output=True, text=True)
    finally:
        p.write_text(src)
    killed += bool(r.returncode)
    print(f"{name}: {'KILLED' if r.returncode else 'SURVIVED'}", flush=True)
print(f"{killed} of {len(muts)} killed")
