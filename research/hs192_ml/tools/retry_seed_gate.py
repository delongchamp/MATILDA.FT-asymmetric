"""Freeze and confirm a seed policy only after matched validation shows a benefit."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import copy
import csv
from hashlib import file_digest
from pathlib import Path
from statistics import median
import time

from campaign import card
from corpus_dispatch import put_json, read_json
from qualification_audit import audit
from retry_field_correction import FieldExperiments


SEEDS = {'table': ('table', .5), 'projection': ('projection', 0), 'anchor-damped': ('anchor-damped', .5),
         'nearest-half': ('nearest', .5), 'geometry-half': ('geometry', .5),
         'geometry-full': ('geometry', 1), 'anchor-half': ('anchor', .5)}


def verified(row):
    score = row.get('qualification')
    return score is not None and all(value['qualifies'] for value in score.values())


def effect(pairs, arm, anchor='interface'):
    comparisons = []
    finite = []
    for draw, pair in pairs.items():
        base, proposal = (pair['arms'].get(name) for name in (anchor, arm))
        if proposal is None or not (verified(base) and verified(proposal)):
            continue
        normal, trial = (row['clock'] for row in (base, proposal))
        comparisons.append({'draw': draw, 'order': pair['order'], 'gpu': proposal['gpu'],
                            'seconds_saved': normal['held_fields_s'] - trial['held_fields_s'],
                            'ratio': trial['held_fields_s'] / normal['held_fields_s'],
                            'candidate_ratio': trial['candidate_fields_s'] / normal['candidate_fields_s'],
                            'fallback': proposal['fallback']})
        guard = proposal['initial_scalar']
        if guard and guard['finite'] and not proposal['fallback']:
            finite.append(guard)
    return {'trials': comparisons, 'ratio_median': median(row['ratio'] for row in comparisons) if comparisons else None,
            'seed_guard': {key: 1.05 * max(row[key] for row in finite) for key in ('pressure', 'exchange')} if finite else None}


def qualify(experiment, draw, root, rows, reference):
    baseline = root / 'interface/solve'
    for name, entry in rows.items():
        if not entry['solve']['stable_verified'] or not rows['interface']['solve']['stable_verified']:
            continue
        trial = root / name / 'solve'
        entry['qualification'] = {'native': audit(experiment.fixture(draw), trial, baseline, experiment.comparator),
                                  'fp64': audit(experiment.fixture(draw), trial, reference, experiment.comparator)}


def run_pair(experiment, draw, root, order, reference, guards):
    rows = {}
    saved_guard = experiment.frozen_guard
    with card(experiment.args.gpu):
        try:
            for name in order:
                experiment.frozen_guard = guards.get(name)
                rows[name] = experiment.run(draw, root / name, *SEEDS.get(name, ('interface', 0)))
        finally:
            experiment.frozen_guard = saved_guard
    qualify(experiment, draw, root, rows, reference)
    return {'order': order, 'arms': rows}


def test_cases(prior):
    with (prior / 'corpus/index.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    parents = {}
    for row in rows:
        draw = row['draw_id']
        if row['split'] != 'test' or row['independent_pass'] != 'True' or row['parent'] in parents:
            continue
        ref = prior / 'research/factorial' / draw / 'reference/solve'
        if (ref / 'run/solver.json').is_file():
            parents[row['parent']] = (int(draw), ref)
    return sorted(parents.values())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('prior', 'target', 'native_source', 'native_binary', 'scalar_source', 'scalar_binary', 'ml_python'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--gpu', required=True)
    cli.add_argument('--second-gpu', required=True)
    args = cli.parse_args()
    args.target.mkdir(parents=True)
    data = args.target.parent
    control = read_json(data / 'R0-controls/comparisons.json')
    origin = control['arms']['A1']['held_fields_s']
    jitter = abs(control['same_card_A2_minus_A1_s']['held_fields_s']) / origin
    field = data / 'R2-fields'
    model_path = field / 'models.json'
    definitions = read_json(model_path)['models']
    selection = read_json(field / 'selection.json')
    comparisons = read_json(field / 'held/comparisons.json')
    table = read_json(data / 'R1-seeds/table-hold/comparisons.json')
    measures = {name: effect(comparisons, name) for name in (selection['cheap'], selection['learned'])}
    if 'table' not in measures:
        measures['table'] = effect(table, 'table')
    threshold = max(.02, jitter)
    promising = [name for name, row in measures.items() if len(row['trials']) >= 2 and row['seed_guard']
                 and row['ratio_median'] <= 1 - threshold
                 and all(t['ratio'] < 1 and not t['fallback'] for t in row['trials'])]
    report = {'same_card_relative_jitter': jitter, 'validation_threshold': threshold,
              'validation': measures, 'advanced': promising}
    out = args.target / 'seed-decision.json'
    put_json(out, report)
    if not promising:
        print('No seed route passed the validation timing gate', flush=True)
        return

    finalists = [min(promising, key=lambda name: measures[name]['ratio_median'])]
    if selection['learned'] in promising and selection['learned'] not in finalists:
        finalists.append(selection['learned'])
    for name in finalists:
        experiment = FieldExperiments(args, definitions)
        experiment.frozen_guard = measures[name]['seed_guard']
        stage = args.target / name
        stage.mkdir()
        weights = model_path
        if name == 'table':
            weights = experiment.policy_path.parent / experiment.policy['table']
        with weights.open('rb') as stream:
            checksum = file_digest(stream, 'sha256').hexdigest()
        cheap = selection['cheap'] if name == selection['learned'] else None
        guards = {name: experiment.frozen_guard}
        if cheap:
            guards[cheap] = measures[cheap]['seed_guard']
        put_json(stage / 'frozen-policy.json', {'arm': name, 'parameters': SEEDS[name],
                 'native_initial_force_guard': experiment.frozen_guard, 'model_sha256': checksum, 'model': str(weights),
                 'cheap_attribution_arm': cheap, 'frozen_guards': guards,
                 'evidence_cases': [row['draw'] for row in measures[name]['trials']]})
        draw = int(measures[name]['trials'][0]['draw'])
        reference = experiment.reference(draw)
        rounds = {}
        for index, reverse in enumerate((False, True, False), 1):
            order = ('interface', cheap, name) if cheap else ('interface', name)
            if reverse:
                order = tuple(reversed(order))
            rounds[str(index)] = run_pair(experiment, draw, stage / f'primary-{index}', order, reference, guards)
        primary = effect(rounds, name)
        candidate = (len(primary['trials']) == 3 and primary['ratio_median'] <= .95
                     and all(not t['fallback'] for t in primary['trials']))
        result = {'primary': primary, 'primary_gate_passed': candidate, 'test_policy': 'Held-out reuse from wave one'}
        if cheap:
            result['primary_versus_cheap'] = effect(rounds, name, cheap)
            result['cheap_versus_native'] = effect(rounds, cheap)
        report.setdefault('confirmation', {})[name] = result
        put_json(out, report)
        per_case = {}
        held = test_cases(args.prior)
        for index, (draw, reference) in enumerate(held):
            order = ('interface', name) if index % 2 == 0 else (name, 'interface')
            per_case[draw] = run_pair(experiment, draw, stage / f'held-{draw}', order, reference, guards)
            result['held_out'] = effect(per_case, name)
            put_json(out, report)
        if candidate and len(held) >= 2 and len(result['held_out']['trials']) >= 2:
            control = copy(args)
            control.gpu = args.second_gpu
            second = FieldExperiments(control, definitions)
            second.frozen_guard = experiment.frozen_guard
            hardware = (experiment, second)
            rounds = {}
            for arm in ('interface', name):
                start = time.monotonic()
                work = []
                with ThreadPoolExecutor(2) as pool:
                    for (draw, _), driver in zip(held[:2], hardware, strict=True):
                        def run(driver, draw):
                            with card(driver.args.gpu):
                                return driver.run(draw, stage / f'ensemble-{arm}-{draw}', *SEEDS.get(arm, ('interface', 0)))
                        work.append(pool.submit(run, driver, draw))
                rounds[arm] = {'wall_s': time.monotonic() - start, 'arms': [task.result() for task in work]}
            result['ensemble'] = rounds
            put_json(out, report)


if __name__ == '__main__':
    main()
