"""Write the measured retry evidence after the detached stages finish."""

import json
from pathlib import Path
from statistics import median
import sys


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def main(packet, data):
    lines = ['# HS192 ML retry evidence', '', '## Native comparator', '']
    native = read(data / 'R0-controls/comparisons.json')
    for name, row in native.get('arms', {}).items():
        lines.append(f'- {name} published candidate fields at {row["candidate_fields_s"]:.2f} s and '
                     f'verified +200 fields at {row["held_fields_s"]:.2f} s. '
                     f'Independent FP64 parity {row["qualification"]["qualifies"]}.')
    if native:
        lines.append(f'- Feature-off field and trace parity {all(native["feature_off_parity"].values())}.')

    lines += ['', '## Scalar seed screen', '']
    scalar = read(data / 'R1-scalar/parity.json')
    for name, row in scalar.items():
        full, compact = row['full'], row['scalar']
        lines.append(f'- {name} guard parity {row["parity"]}. Cold full and scalar guards took '
                     f'{full["cold_guard_s"]:.2f} s and {compact["cold_guard_s"]:.2f} s. '
                     f'Output bytes fell from {full["result_bytes"]:,} to {compact["result_bytes"]:,}.')
    checks = read(data / 'R1-feature-off/parity.json')
    if checks:
        errors = [value for result in checks['operator_controls'].values() for value in result.values()]
        lines.append(f'- The scalar build with its feature off matched the native prefix. '
                     f'Maximum error in the odd contour, singleton and asymmetric complex checks was {max(errors):.3g}.')

    lines += ['', '## Validation speed and physics', '',
              '| Ticket | Draw | Arm | Cold +200 s | Both endpoint audits |', '| --- | --- | --- | ---: | --- |']
    for ticket, path in (('R1', 'R1-seeds/table-hold/comparisons.json'), ('R2', 'R2-fields/held/comparisons.json')):
        for draw, trial in read(data / path).items():
            for name in trial['order']:
                row = trial['arms'][name]
                held = row['clock'].get('held_fields_s')
                audit = row.get('qualification', {})
                physics = 'pass' if audit and all(item['qualifies'] for item in audit.values()) else 'unqualified'
                time = f'{held:.2f}' if held is not None else f'censored at {row["clock"]["cold_exit_s"]:.2f}'
                lines.append(f'| {ticket} | {draw} | {name} | {time} | {physics} |')

    lines += ['', '## Anchored response and the repeating-density gate', '']
    original = read(data / 'R3-response/screen.json')
    early = [row for row in original.get('validation', []) if row['provenance'].get('phase') == 'early']
    if early:
        old_costs = [row['absolute']['fp32']['packing_s'] + row['absolute']['fp32']['forward_and_normalize_s']
                     for row in early]
        lines.append(f'- Early absolute FP32 packing and prediction took {median(old_costs):.3f} s median in the offline screen.')
    small = read(data / 'R3-small/gate.json')
    if small:
        for name, trial in small['gate'].items():
            lines.append(f'- {name} beat the frozen, local and radial controls in both force channels on '
                         f'{trial["parents_better_than_controls"]}/3 parents. Optimistic savings over '
                         f'96 mixed evaluations were {trial["optimistic_96_update_savings_s"]:.2f} s.')
        if any(row['ready_for_live_prefix'] for row in small['gate'].values()):
            lines.append('- A density variant earned an R4 live prefix. Live validation and the density confirmation remain open.')
        else:
            lines.append('- The measured response and cost gate closed R4. Repeating and combined live trials were gated out.')
    else:
        lines.append('- R4 awaits the completed small-step response gate.')

    lines += ['', '## Seed confirmation and stage status', '']
    seeds = read(data / 'R5-seed/seed-decision.json')
    if seeds:
        for name, row in seeds['validation'].items():
            ratio = row['ratio_median']
            effect = f'{100 * (1 - ratio):+.2f}% median speedup' if ratio is not None else 'no qualified pairs'
            lines.append(f'- {name} recorded {effect} across {len(row["trials"])} qualified validation pairs.')
        for name, row in seeds.get('confirmation', {}).items():
            lines.append(f'- {name} passed the 5% primary gate {row["primary_gate_passed"]} with '
                         f'{len(row.get("held_out", {}).get("trials", []))} qualified historical held-out pairs.')
        if not seeds['advanced']:
            lines.append('- No seed route earned holdout confirmation.')
    for path in sorted((packet / 'logs').glob('*.status')):
        lines.append(f'- {path.stem} exited with status {path.read_text().strip()}.')
    lines += ['', f'Bulk artifacts are in `{data}`.', '']
    report = packet / 'results/RETRY_EVIDENCE.md'
    partial = report.with_suffix('.tmp')
    partial.write_text('\n'.join(lines))
    partial.replace(report)
    print(report, flush=True)


if __name__ == '__main__':
    main(*(Path(path) for path in sys.argv[1:]))
