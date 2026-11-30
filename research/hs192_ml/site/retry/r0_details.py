"""Join the wave-one per-arm audit to native phase and corpus provenance records."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text()) if path.is_file() else None


def rows(path):
    if not path.is_file():
        return []
    with path.open() as stream:
        return list(csv.DictReader(stream))


def enrich(research, item):
    arm = research / 'factorial' / item['case'] / item['arm']
    record = read(arm / 'arm.json')
    active = arm / (record.get('active_solve') or 'solve')
    stages = rows(active / 'run/stages.csv')
    trace = rows(arm / 'solve/run/hsml-evaluations.csv')
    events = rows(active / 'run/stability-events.csv')
    native_audits = [event for event in trace if event['event'] in ('native-audit-passed', 'native-audit-rollback')]
    restored = [event for event in trace if event['event'] == 'anchor-restored']
    return {**item, 'native_pair': next((event for event in events if event['event'] == 'native_pair'), None),
            'precision_handoff': next((stage for stage in stages if stage['phase'] == 'fp64_density_done'), None),
            'model_load_observed': any(event['event'] == 'learned' and event.get('model_load_s') for event in trace),
            'seed_force_launch': read(arm / 'seed-probe/outer-clock.json'),
            'native_audits': native_audits, 'anchor_restores': restored,
            'active_outer_clock': read(active / 'outer-clock.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prior', type=Path)
    parser.add_argument('audit', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = read(args.audit)
    research = args.prior / 'research'
    arms = [enrich(research, row) for row in report['cases']]
    corpus = args.prior / 'corpus'
    counts = {}
    matched_precision = []
    for case in sorted((corpus / 'cases').iterdir()):
        states = case / 'solve/run/native-training-states'
        metadata = [read(path) for path in sorted(states.glob('*/state.json'))]
        for phase in metadata:
            key = (phase['phase'], 'FP64' if phase['fp64'] else 'mixed')
            counts[key] = counts.get(key, 0) + 1
        paired = {phase['phase']: phase for phase in metadata if phase['phase'].startswith('transition-')}
        if {'transition-before', 'transition-after'} <= paired.keys():
            matched_precision.append({'draw': case.name, 'states': paired})
    deployed = []
    for item in arms:
        if item['trace'] and item['trace']['learned_evaluations'] == 1:
            values = item['trace']['learned_event_timing_s']
            deployed.append(sum(values[key]['sum'] for key in ('packing_s', 'inference_s', 'scatter_s')))
    seed_pre = [item['clocks_s']['pre_solve_s'] for item in arms if item['arm'] in 'BD']
    mixed_call, fp64_call = .214316, .570593
    warm = median(deployed)
    details = {'arms': arms, 'phase_count_by_precision': {f'{phase} {prec}': value
               for (phase, prec), value in sorted(counts.items())}, 'transition_pairs': matched_precision,
               'fp64_fixed_relabels': [str(path) for path in sorted((research / 'corpus-replays').rglob('fixed-fp64/run/fixed.json'))],
               'off_trajectory_index': str(research / 'operator-lab/extra-pairs.json'),
               'clock_budget': {'native_mixed_call_s': mixed_call, 'native_fp64_call_s': fp64_call,
                                'learned_pack_forward_scatter_s': {'median': warm, 'min': min(deployed), 'max': max(deployed),
                                                                  'samples': len(deployed)},
                                'median_seed_arm_pre_solve_s': median(seed_pre),
                                'deployed_direct_net_per_mixed_call_s_before_audits': mixed_call - warm,
                                'deployed_direct_net_per_fp64_call_s_before_audits': fp64_call - warm,
                                'max_zero_cost_one_shot_eight_mixed_calls_s': 8 * mixed_call,
                                'illustrative_fp16_net_per_mixed_call_s_before_audits': mixed_call - .0628},
               'limitations': ('Native audit and anchor-restore events are counted. Their separate synchronized durations '
                               'were not recorded in wave one.')}
    args.output.write_text(json.dumps(details, indent=2, allow_nan=False) + '\n')
    print(json.dumps({key: details[key] for key in ('phase_count_by_precision', 'clock_budget')}, indent=2))


if __name__ == '__main__':
    main()
