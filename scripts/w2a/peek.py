import json, sys
S = json.load(open(sys.argv[1]))
print({k: S[k] for k in ('clips', 'signers', 'swap_frames_total', 'frames_total', 'near_hand_counts', 'dominant_counts', 'excluded_unaligned_or_short', 'abs_residual_delta_median')})
for g in ('all', 'dominant', 'side_near', 'side_far'):
    for F in ('raw', '6hz', '3hz'):
        L = S['levels'][f'{g}|{F}|bends']; R = S['rates'][f'{g}|{F}|bends']; V = S['vec'][f'{g}|{F}']; M = S['speed_magnitude'][f'{g}|{F}']
        print(g, F, 'LEV r', L['corr']['est'], L['corr']['ci95'], 'lag0', L['corr_unaligned_lag0']['est'], 'mm', L['corr_null_mismatched']['est'], 'shf', L['corr_null_shifted']['est'], 'share', L['shared_share_front_vs_mismatched']['est'], 'shareShift', L['shared_share_front_vs_shifted']['est'],
              '| RATE r', R['corr']['est'], 'mm', R['corr_null_mismatched']['est'], '| VEC share', V['shared_power_front']['est'], V['shared_power_front']['ci95'], 'side', V['shared_power_side']['est'], 'lag0', V['shared_power_front_unaligned_lag0']['est'], 'rmsF', V['rms_speed_front']['est'], 'rmsS', V['rms_speed_side']['est'], '| SPD r', M['corr']['est'], 'mm', M['corr_null_mismatched']['est'])
for g in ('all', 'side_near', 'side_far'):
    sp = S['spectral'][g]
    print(g, 'spec shared', [(f, x['est']) for f, x in zip(sp['freqs'], sp['shared_fraction_by_freq'])][:25])
    print(g, 'int-only', sp['shared_fraction_by_freq_integer_alignment_only'])
    print(g, 'coh', sp['coherence_re_by_freq'])
    print(g, 'vel share', sp['shared_velocity_power_front'])
    for fc, d in sp['cutoff_split_of_front_velocity_power'].items(): print('  fc', fc, {k: v['est'] for k, v in d.items()})
for F, d in S['speeds_dominant'].items(): print(F, {k: (v['est'], v['ci95']) if isinstance(v, dict) else v for k, v in d.items()})
