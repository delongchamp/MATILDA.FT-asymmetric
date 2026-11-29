"""Find triangular entrances and four-sphere voids in an isolated finite cluster."""
import argparse
import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np
from scipy.optimize import root
from scipy.spatial.distance import pdist


def landmarks(particles, side):
    centers, radii = particles[:, :3], particles[:, 3]
    images = [np.array(v) * side for v in product((-1, 0, 1), repeat=3) if any(v)]
    for k in (3, 4):
        for members in combinations(range(len(radii)), k):
            idx = np.array(members)
            axes = centers[idx[1:]] - centers[idx[0]]
            left, right = np.triu_indices(k, 1)
            touch = radii[idx[left]] + radii[idx[right]]
            record = dict(kind="entrance" if k == 3 else "void", particle_ids=" ".join(str(i+1) for i in idx),
                          all_pairs_first_shell=bool(np.all(pdist(centers[idx]) <= 1.2 * touch)),
                          status="degenerate", x_nm=None, y_nm=None, z_nm=None,
                          defining_clearance_nm=None, other_surface_clearance_nm=None, available_clearance_nm=None)
            if np.linalg.matrix_rank(axes) < k-1:
                yield record
                continue

            def gaps(coefficients):
                point = centers[idx[0]] + coefficients @ axes
                return np.linalg.norm(centers[idx] - point, axis=1) - radii[idx]

            def errors(coefficients):
                g = gaps(coefficients)
                return g[1:] - g[0]

            solved = root(errors, np.full(k-1, 1.0/k))
            if not solved.success or np.max(np.abs(errors(solved.x))) > 1.e-7:
                record["status"] = "no_valid_root"
                yield record
                continue
            if min(np.min(solved.x), 1-solved.x.sum()) < -1.e-8:
                record["status"] = "outside_simplex"
                yield record
                continue
            point = centers[idx[0]] + solved.x @ axes
            defining = float(gaps(solved.x)[0])
            rest = np.ones(len(radii), dtype=bool)
            rest[idx] = False
            other_gaps = list(np.linalg.norm(centers[rest]-point, axis=1)-radii[rest])
            for shift in images:
                other_gaps.extend(np.linalg.norm(centers+shift-point, axis=1)-radii)
            other = float(min(other_gaps))
            available = min(other, defining)
            status = "occluded" if available <= 0 else ("other_surface_limits" if other < defining-1.e-7 else "open")
            record.update(status=status, x_nm=point[0], y_nm=point[1], z_nm=point[2],
                          defining_clearance_nm=defining, other_surface_clearance_nm=other,
                          available_clearance_nm=available)
            yield record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("particles", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side-nm", type=float, default=76.8)
    args = parser.parse_args()
    coords = np.loadtxt(args.particles, delimiter=",", skiprows=1, ndmin=2)
    records = list(landmarks(coords,args.side_nm))
    if not records:
        parser.error("Expected at least three spheres")
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
