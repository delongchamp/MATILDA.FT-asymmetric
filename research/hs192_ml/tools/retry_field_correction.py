"""Fit train-only effective-field corrections and test native validation trajectories."""

import argparse
from pathlib import Path
from statistics import median

import numpy as np
from scipy import fft

from campaign import card
from corpus_dispatch import put_json, read_json
from infer_seed import NAMES, feature_maps, particle_table, RG
from qualification_audit import audit
from replay_case import array
from retry_seed_controls import R1_DRAWS, SeedExperiments


POTENTIALS = ('w_ps', 'w_pmma')
DENSITIES = ('density_ps', 'density_pmma')


def second_surface(fixture, shape, box):
    xyzr = np.asarray(particle_table(fixture / 'particles.csv') / RG, dtype=np.float32).astype(float) * RG
    axes = [np.arange(n) * (box / n) for n in shape]
    nearest, second = [np.full(shape, np.inf, dtype=np.float32) for _ in range(2)]
    for x, y, z, radius in xyzr:
        delta = [a - v for a, v in zip(axes, (z, y, x), strict=True)]
        dz, dy, dx = np.ix_(*(d - box * np.rint(d / box) for d in delta))
        distance = (np.sqrt(dx * dx + dy * dy + dz * dz) - radius).astype(np.float32)
        np.minimum(second, np.maximum(nearest, distance), out=second)
        np.minimum(nearest, distance, out=nearest)
    return second


def squared_wavevectors(shape, pitch):
    vectors = [fft.fftfreq(n, d=pitch) for n in shape[:-1]] + [fft.rfftfreq(shape[-1], d=pitch)]
    z, y, x = np.ix_(*(np.asarray(2 * np.pi * item, dtype=np.float32) for item in vectors))
    return z * z + y * y + x * x


def geometry_features(fixture, cfg, extended=True):
    mask, wall, analytic = feature_maps(fixture, cfg)
    fraction = cfg['polymer_fraction_of_accessible_volume']['PMMA']
    full = cfg['expected_full_box_means']['PMMA']
    fields = [mask, wall, analytic.real, np.asarray(fraction), np.asarray(full)]
    if extended:
        box = float(np.float32(cfg['box_lengths_nm'][0] / RG)) * RG
        nearest_neighbor = second_surface(fixture, mask.shape, box)
        k2 = squared_wavevectors(mask.shape, cfg['pitch_nm'])
        spectrum = fft.rfftn(mask.astype(np.float32), workers=2)
        smooth = [fft.irfftn(spectrum * np.exp(-.5 * sigma**2 * k2), s=mask.shape, workers=2)
                  for sigma in (cfg['xi_nm'], RG / 2, RG)]
        fields += [nearest_neighbor, *smooth]
    return fields


def select(fields, index):
    count = index.stop - index.start if isinstance(index, slice) else len(index)
    return [field.ravel()[index] if field.ndim else np.full(count, field) for field in fields]


def design(fields, index, extended):
    mask, wall, analytic, fraction, full, *context = select(fields, index)
    w = np.clip(wall, -10, 18)
    shell = np.exp(-.5 * (w / 1.5)**2)
    radial = [np.exp(-.5 * ((w - nm) / sigma)**2)
              for nm, sigma in ((-4, 2), (-2, 1), (0, 1), (1.5, 1), (3, 1.4), (6, 2), (10, 4))]
    values = [mask, w, analytic, fraction, full, fraction * shell, *radial]
    if extended:
        neighbor, thin, intermediate, broad = context
        throat = np.exp(-np.maximum(neighbor, 0) / 3) * (1 - mask)
        values += [np.clip(neighbor - wall, 0, 20), throat, thin, intermediate, broad,
                   shell * intermediate, throat * fraction]
    return np.column_stack(values).astype(np.float32, copy=False)


def field_shift(first, second, nr):
    da, db = (b - a for a, b in zip(first, second, strict=True))
    common = -0.5j * nr * (da + db)
    exchange = 0.5 * nr * (db - da)
    for calculated, original in ((1j * common - exchange, nr * da), (1j * common + exchange, nr * db)):
        if not np.allclose(calculated, original, rtol=1e-10, atol=1e-10):
            raise ValueError('Effective-field inversion failed')
    return np.column_stack((common.real, common.imag, exchange.real, exchange.imag))


def fit(x, y):
    location = x.mean(axis=0, dtype=np.float64)
    scale = np.maximum(x.std(axis=0, dtype=np.float64), 1e-5)
    normalized = (x - location) / scale
    center = y.mean(axis=0)
    penalty = np.eye(x.shape[1]) * (0.005 * len(x))
    coefficients = np.linalg.solve(normalized.T @ normalized + penalty, normalized.T @ (y - center))
    return {'center': center.tolist(), 'location': location.tolist(), 'scale': scale.tolist(),
            'coefficients': coefficients.tolist()}


def train(prior, path):
    rng = np.random.default_rng(247)
    corpus = prior / 'corpus'
    training = [row for path in sorted((corpus / 'queue/finished').glob('*.json'))
                if (row := read_json(path))['split'] == 'train' and row['status'] == 'native_held']
    if len(training) != 64 or len({row['parent'] for row in training}) != 4:
        raise ValueError('Field correction requires the 64 training draws and four parents')
    features = {label: [] for label in ('nearest', 'geometry', 'anchor')}
    targets = {label: [] for label in ('geometry', 'anchor')}
    for row in training:
        case = corpus / 'cases' / str(row['draw_id'])
        fixture = case / 'fixture'
        cfg = read_json(fixture / 'case.json')
        fields = geometry_features(fixture, cfg)
        mask, distance = fields[:2]
        positions = rng.integers(mask.size, size=32000)
        wall = distance.ravel()[positions]
        neighbor = fields[5].ravel()[positions]
        throat = (wall > -.5) & (wall < 3) & (neighbor < 4)
        groups = (np.ones(positions.shape, dtype=bool), np.abs(wall) <= 2, throat, wall >= 8)
        selected = np.concatenate([rng.choice(positions[group], 1024, replace=True) for group in groups
                                   if np.any(group)])
        run = case / 'solve/run'
        shape = tuple(cfg['shape_zyx'])
        initial = [np.memmap(fixture / 'initial_aux' / f'{name}.raw', dtype='<c16', mode='r', shape=shape)
                   for name in NAMES]
        native = [array(run / 'auxiliary', name) for name in NAMES]
        dp, dplus, dex = [a - b for a, b in zip(select(native, selected), select(initial, selected), strict=True)]
        common = dp + dplus
        targets['geometry'].append(np.column_stack((common.real, common.imag, dex.real, dex.imag)))
        features['nearest'].append(design(fields[:5], selected, False))
        features['geometry'].append(design(fields, selected, True))
        states = run / 'native-training-states'
        anchor = states / 'early'
        handover = states / 'transition-before'
        meta = read_json(anchor / 'state.json')
        if meta['fp64'] or read_json(handover / 'state.json')['fp64']:
            raise ValueError('Anchor correction must use matching mixed-bond labels')
        current = [array(anchor, name) for name in POTENTIALS]
        after = [array(handover, name) for name in POTENTIALS]
        density = [array(anchor, name) for name in DENSITIES]
        a = [*select(current, selected), *[v * meta['polymer_fraction_from_raw_density']
                                         for v in select(density, selected)]]
        features['anchor'].append(np.column_stack((design(fields, selected, True),
                                                  anchor_features(a, mask.ravel()[selected]))))
        targets['anchor'].append(field_shift(select(current, selected), select(after, selected), cfg['reference_sites']))
        print('training draw', row['draw_id'], 'sampled voxels', len(selected), flush=True)
    y_geo, y_anchor = [np.concatenate(targets[name]) for name in ('geometry', 'anchor')]
    models = {key: fit(np.concatenate(value), y_anchor if key == 'anchor' else y_geo) for key, value in features.items()}
    put_json(path, {'training_draws': [row['draw_id'] for row in training], 'models': models,
                    'sampled_voxels': len(y_geo), 'anchor_target': 'mixed u20 to mixed pre-transition'})


def anchor_features(fields, mask):
    wa, wb, pa, pb = fields
    pressure = 1j * (pa + pb + mask - 1)
    return np.column_stack([part for value in (wa, wb, pa, pb, pressure, pb - pa)
                            for part in (value.real, value.imag)])


def prediction(model, fields, index, extended, anchor):
    x = design(fields, index, extended)
    if anchor is not None:
        x = np.column_stack((x, anchor_features(select(anchor, index), select(fields[:1], index)[0])))
    return ((x - model['location']) / model['scale']) @ model['coefficients'] + model['center']


def low_k(case, run):
    cfg = read_json(case / 'case.json')
    ps, pmma, particle, wa, wb = [array(run, name) for name in ('phi_ps', 'phi_pmma', 'np_fraction', *POTENTIALS)]
    sites = cfg['reference_sites']
    affinity = (cfg['chi_PS_NP'] - cfg['chi_PMMA_NP']) * sites
    pressure = ps + pmma + particle - 1
    exchange = sites * (wa.real - wb.real) - cfg['chiN'] * (pmma - ps) - affinity * particle
    energies = {}
    k2 = squared_wavevectors(ps.shape, cfg['pitch_nm'])
    low = k2 <= (2 * np.pi / cfg['Rg_ref_nm'])**2
    weights = np.full(k2.shape[-1], 2)
    weights[[0, -1]] = 1
    for name, field in (('pressure', pressure), ('exchange', exchange)):
        spectrum = fft.rfftn(field, norm='ortho', workers=2)
        energy = np.abs(spectrum)**2 * weights
        energies[name] = {'mean_square_total': float(energy.sum() / ps.size),
                          'mean_square_below_2pi_over_Rg': float(energy[low].sum() / ps.size)}
    return energies


def check_projection(experiment, args):
    result = args.target / 'projection-check'
    fixture = experiment.fixture(R1_DRAWS[0])
    with card(args.gpu):
        experiment.native(fixture, result, 90, extra=['--mode', 'force-probe', '--precision', '0',
                          '--set', 'PROBE_PROJECTION', '1'], scalar=True)
    run = result / 'run'
    projected = run / 'projected'
    names = (*POTENTIALS, *DENSITIES, 'force_pressure', 'force_plus', 'force_minus')
    maximum = {name: float(np.max(np.abs(array(run, name) - array(projected, name)))) for name in names}
    if max(maximum[name] for name in POTENTIALS) > 1e-12:
        raise ValueError('The native projection changed the effective fields')
    put_json(args.target / 'projection.json', {'max_abs_native_change': maximum,
             'initial': read_json(run / 'force.json'), 'projected': read_json(projected / 'force.json')})


class FieldExperiments(SeedExperiments):
    def __init__(self, args, models):
        super().__init__(args)
        self.models = models

    def seed(self, fixture, output, method, gain):
        if method in ('interface', 'table'):
            return super().seed(fixture, output, method, gain)
        cfg = read_json(fixture / 'case.json')
        shape = tuple(cfg['shape_zyx'])
        extended = method in ('geometry', 'anchor')
        fields = geometry_features(fixture, cfg, extended)
        mask = fields[0]
        anchor_features_on_case = None
        if method.startswith('anchor'):
            prefix = output / 'anchor-native'
            self.native(fixture, prefix, 90, extra=['--steps', '20', '--unset', 'STABLE_ENDPOINT'])
            auxiliary = [array(prefix / 'run/auxiliary', name) for name in NAMES]
            if method in ('anchor', 'anchor-damped'):
                raw = output / 'anchor-native-seed'
                raw.mkdir()
                for name, field in zip(NAMES, auxiliary, strict=True):
                    field.tofile(raw / f'{name}.raw')
                probe = output / 'anchor-force'
                self.native(fixture, probe, 70, extra=['--mode', 'force-probe', '--precision', '1', '--seed', str(raw)],
                            scalar=True)
                folder = probe / 'run'
                if method == 'anchor':
                    scale = 1 / (cfg['C'] * cfg['reference_sites'])
                    anchor_features_on_case = [*[array(folder, name) for name in POTENTIALS],
                                               *[array(folder, name) * scale for name in DENSITIES]]
        else:
            auxiliary = [np.memmap(fixture / 'initial_aux' / f'{name}.raw', dtype='<c16', mode='r', shape=shape)
                         for name in NAMES]
        common = auxiliary[0] + auxiliary[1]
        exchange = np.array(auxiliary[2])
        plus = -0.5j * cfg['chiN'] * (1 - mask)
        if method == 'anchor-damped':
            calibration = read_json(folder / 'force.json')['timesteps']
            common -= gain * (calibration[0] * array(folder, 'force_pressure') + calibration[1] * array(folder, 'force_plus'))
            exchange -= gain * calibration[2] * array(folder, 'force_minus')
        if method in self.models:
            model = self.models[method]
            for start in range(0, mask.size, 262144):
                window = slice(start, min(mask.size, start + 262144))
                a, b, c, d = prediction(model, fields, window, extended, anchor_features_on_case).T
                common.ravel()[window] += gain * (a + 1j * b)
                exchange.ravel()[window] += gain * (c + 1j * d)
        raw = output / 'auxiliary'
        raw.mkdir()
        for name, field in zip(NAMES, (common - plus, plus, exchange), strict=True):
            if not np.isfinite(field).all():
                raise ValueError(f'Nonfinite correction in {name}')
            np.asarray(field, dtype='<c16').tofile(raw / f'{name}.raw')
        return raw, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prior', 'target', 'native_source', 'native_binary', 'scalar_source', 'scalar_binary', 'ml_python'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--gpu', required=True)
    args = parser.parse_args()
    args.target.mkdir(parents=True)
    model = args.target / 'models.json'
    train(args.prior, model)
    experiment = FieldExperiments(args, read_json(model)['models'])
    check_projection(experiment, args)
    choices = {'interface': ('interface', 0), 'projection': ('projection', 0), 'nearest-half': ('nearest', .5),
               'geometry-half': ('geometry', .5), 'geometry-full': ('geometry', 1), 'table': ('table', .5),
               'anchor-projection': ('anchor-projection', 0), 'anchor-damped': ('anchor-damped', .5),
               'anchor-half': ('anchor', .5)}
    output = {}
    for draw in R1_DRAWS:
        root = args.target / 'prefix' / str(draw)
        with card(args.gpu):
            output[draw] = {name: experiment.run(draw, root / name, *selection, steps=20, budget=150)
                            for name, selection in choices.items()}
        for name, entry in output[draw].items():
            entry['low_k'] = low_k(experiment.fixture(draw), root / name / 'solve/run')
        put_json(args.target / 'prefixes.json', output)

    def rank(name):
        baseline = 'anchor-projection' if name.startswith('anchor') else 'interface'
        ratios = [max(rows[name]['solve'][metric] / max(1e-12, rows[baseline]['solve'][metric])
                      for metric in ('closure_rms', 'exchange_rms')) for rows in output.values()]
        return median(ratios), median(rows[name]['elapsed_s'] for rows in output.values())

    cheap = min(('projection', 'table', 'anchor-damped'), key=rank)
    learned = min(('nearest-half', 'geometry-half', 'geometry-full', 'anchor-half'), key=rank)
    selection = {'cheap': cheap, 'learned': learned, 'prefix_ranking': {name: rank(name) for name in choices}}
    put_json(args.target / 'selection.json', selection)
    print('Selected full cold arms', selection, flush=True)
    holds = {}
    for index, draw in enumerate(R1_DRAWS[:2]):
        root = args.target / 'held' / str(draw)
        order = ('interface', cheap, learned) if index == 0 else (learned, cheap, 'interface')
        with card(args.gpu):
            rows = {name: experiment.run(draw, root / name, *choices[name]) for name in order}
        fixture = experiment.fixture(draw)
        native = root / 'interface/solve'
        reference = experiment.reference(draw)
        for name, entry in rows.items():
            if entry['solve']['stable_verified'] and rows['interface']['solve']['stable_verified']:
                solve = root / name / 'solve'
                entry['qualification'] = {'native': audit(fixture, solve, native, experiment.comparator),
                                          'fp64': audit(fixture, solve, reference, experiment.comparator)}
        holds[draw] = {'order': order, 'arms': rows}
        put_json(args.target / 'held/comparisons.json', holds)
        print(draw, 'verified seconds', {name: row['clock'].get('held_fields_s') for name, row in rows.items()}, flush=True)


if __name__ == '__main__':
    main()
