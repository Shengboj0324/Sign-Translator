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
 ('held correct share', V3F, '        and ge(((held.get("person_t") or {}).get("correct_share") or {}).get("lo"), g["g3b_held_min_correct"]),', '        and True,'),
 ('frozen bound', V3F, '        G3g_frozen=le(ctl("frozen_shape", "letters_per_clip"), g["g3g_frozen_max_letters"]),', '        G3g_frozen=True,'),
 ('nan fails', V3F, '        return v is not None and v == v and v <= bound', '        return v is not None and not v > bound'),
 ('h2s out of negdev', V3F, '                if not h2s and e.signer in dev_people:', '                if e.signer in dev_people:'),
 ('rest kind', V3F, '                key = "neg_sign_h2s" if h2s else ("neg_sign" if kind == "whole" else "neg_rest")', '                key = "neg_sign_h2s" if h2s else "neg_sign"'),
 ('preflight GX selection', V3F, '    if len(recs) != sel["total"] or got != want:', '    if False:'),
 ('preflight before marker', V3F, '    pre = preflight(store, d, run_prefix)                         # every metadata/SHA check BEFORE the marker', '    pre = None'),
 ('read once', V3F, '    if store.exists(f"{run_prefix}/validation/validation.json") or store.exists(f"{run_prefix}/validation/started.json"):', '    if False:'),
 ('load_set SHA', V3F, '        if hashlib.sha256(b).hexdigest() != s["sha256"]:\n            raise SystemExit(f"ALERT {s[\'key\']} differs from its pin")\n        out.append(b)', '        out.append(b)'),
 ('v2 checkpoint pin in preflight', V3F, '    if hashlib.sha256(store.get(V2_CHECKPOINT_KEY)).hexdigest() != V2_CHECKPOINT_SHA256:\n        raise SystemExit("ALERT preflight: the frozen v2 checkpoint differs from its pin")', '    pass'),
 ('loss normalisation', V3F, '    return loss / max(1, int(tl.sum()) + sum(1 for t in targets if not t))', '    return loss / max(1, int(tl.sum()))'),
 ('selection FA constraint', V3F, '    ok = [h for h in evals if h["dev_false_alarm"] == h["dev_false_alarm"] and h["dev_false_alarm"] <= max_fa]', '    ok = evals'),
 ('selection fallback', V3F, '    if not ok:\n        return None\n    pick', '    if not ok:\n        ok = evals[:1]\n    pick'),
 ('selection nan', V3F, '    ok = [h for h in evals if h["dev_false_alarm"] == h["dev_false_alarm"] and h["dev_false_alarm"] <= max_fa]', '    ok = [h for h in evals if not h["dev_false_alarm"] > max_fa]'),
 ('train fails without epoch', V3F, '    if best is None:\n        raise SystemExit("ALERT the run FAILED', '    if False:\n        raise SystemExit("ALERT the run FAILED'),
 ('dev lexical only', V3F, '                    (self.dev if kind == "whole" else self.dev_rest).append((name, e))', '                    self.dev.append((name, e))'),
 ('negdev count', V3F, '    if len(people) < int(v3["negatives"]["dev_signers"]):', '    if not people:'),
 ('rest visible filter', V3F, '                    if not spelling_present(left, right).any():\n                        self.rest_without_hand += 1\n                        continue', '                    pass'),
 ('hold distance cap', V3F, '    if abs(off) > HOLD_MAX_DISTANCE_FRAMES + 1e-6:', '    if False:'),
 ('held label', V3F, '    return rec, got, e.ids[k:k + 1]', '    return rec, got, e.ids[letters[0]:letters[0] + 1]'),
 ('usable precondition', V3F, '    usable_ok = at.get("clips", 0) > 0 and at.get("usable", 0) >= g["usable_min_share"] * at["clips"]', '    usable_ok = True'),
 ('GI person bound', V3F, '        and ge(((gi.get("person_t") or {}).get("accuracy") or {}).get("lo"), g["gi_min_lower"]),', '        and True,'),
 ('G3b person letters', V3F, '        and le(((held.get("person_t") or {}).get("letters_per_clip") or {}).get("hi"), g["g3b_held_max_letters"])', '        and True'),
 ('person t lower', V3F, '    return dict(up, lo=2 * up["mean"] - up["hi"])', '    return dict(up, lo=up["mean"])'),
 ('GX per source', V3F, '        and all(ge(((gx.get("by_source") or {}).get(src) or {}).get("accuracy"), g["gx_min_source_accuracy"])', '        and all(True'),
 ('GF lex visible gate', V3F, '        and le(fa("aslc_lex_visible", "clean"), g["gf_lex_visible_max_letters"]),', '        and True,'),
 ('lex visible rule', V3F, '        return share >= LEX_VISIBLE_SHARE and frames >= LEX_VISIBLE_MIN_FRAMES', '        return frames >= LEX_VISIBLE_MIN_FRAMES'),
 ('visibility span', V3F, '    return float(p[idx[0]:idx[-1] + 1].mean()), int(p.sum())', '    return float(p.mean()), int(p.sum())'),
 ('plan rounding', F3F, '        want = int(round(total * share))', '        want = int(total * share)'),
 ('negative window', V3F, '            x = x[s:s + mf]', '            x = x[:mf]'),
 ('aug applied', V3F, '    if aug is not None and rng is not None and rng.random() < aug.get("p", 1.0):\n        pose, left, right, stretch = L1.augment', '    if False:\n        pose, left, right, stretch = L1.augment'),
 ('held style drop', V3F, '                         drop_p=spelling_missing_rate(left, right), hold_index=p)', '                         drop_p=0.0, hold_index=p)'),
 ('set count pin', V3F, '        if want is not None and clips != want:', '        if False:'),
 ('preflight gate pins', V3F, '    counts = check_set_pins(store, sets, gate_sets)', '    counts = {}'),
 ('preflight flores2m pin', V3F, '    if sets.get("flores2m") and hashlib.sha256(store.get(sets["flores2m"]["key"])).hexdigest() != sets["flores2m"]["sha256"]:', '    if False:'),
 ('alignment checkpoint bind', V3F, '    if a["v2_checkpoint_sha256"] != V2_CHECKPOINT_SHA256 or a["cache_digest"] != cache_digest(manifest):', '    if a["cache_digest"] != cache_digest(manifest):'),
 ('reading cer filter', V3F, '                        if (a := alignment.get(f"{e.shard}:{e.clip}")) and a["reading_cer"] <= cap', '                        if (a := alignment.get(f"{e.shard}:{e.clip}"))'),
 ('check_run code', V3F, '                                ("code_digest", manifest.get("code_digest") == code_digest()),', '                                ("code_digest", True),'),
 ('gi margins', V3F, '    rec, got = crop_item(corpus, e, spans, k, k, int(rng.integers(3, 11)), int(rng.integers(3, 11)))', '    rec, got = crop_item(corpus, e, spans, k, k, 30, 30)'),
 ('GX by source study', V3F, '        ks = [k for k, e in enumerate(corpus.entries) if corpus.shards[e.shard].index["clips"][e.clip]["study"] == src]', '        ks = list(range(len(corpus.entries)))'),
 ('held after times', F3F, '    t_after = (c[after] - c[after[0]] + t_hold[-1] + 1 / fps) if len(after) else np.zeros(0)', '    t_after = c[after] if len(after) else np.zeros(0)'),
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
 ('GF visible filter', V3F, '                    if kind_of(vn) in kinds and (rule is None or item_key(vn) in keep[rule]):', '                    if kind_of(vn) in kinds:'),
 ('GF pairing key', V3F, '    return video_name.rsplit(":", 1)[0]', '    return video_name'),
 ('Q7 validate usable filter', V3F, '    usable = [e for e in test if (a := aligned["entries"].get(f"{e.shard}:{e.clip}")) and a["reading_cer"] <= cap]', '    usable = [e for e in test if (a := aligned["entries"].get(f"{e.shard}:{e.clip}"))]'),
 ('Q15 validate check_run', V3F, '    check_run(json.loads(store.get(f"{run_prefix}/manifest.json")), sha, split_dir)', '    pass'),
 ('R7 selection fed rest', V3F, '            dev_fa = dev_false_alarms(model, negatives, negatives.dev, device)', '            dev_fa = dev_false_alarms(model, negatives, negatives.dev_rest, device)'),
 ('Q21 negatives unaugmented', V3F, '        x = corpus.features(e, rng=rng, aug=self.aug)', '        x = corpus.features(e, rng=rng, aug=None)'),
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
