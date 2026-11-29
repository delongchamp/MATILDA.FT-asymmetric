"""Survey fixed diameter draws and register parent-exclusive corpus cohorts."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import truncnorm

from hs192 import MARGIN, POSES, PROPOSALS, SIDE, load_parent_bank, search
from parents import MU, SIGMA
from scattering import debye, table


def write_atomic(path, text):
    pending = path.with_suffix(path.suffix + ".partial")
    pending.write_text(text)
    pending.replace(path)


def survey(split, spec, parent_dir):
    bank = load_parent_bank(parent_dir, spec["parent_seeds"])
    for draw_id in range(spec["first_draw"], spec["first_draw"] + spec["survey_count"]):
        sizes, matches, clearance, consumed = search(draw_id, 4, bank)
        hit = matches.get(MARGIN)
        row = dict(draw_id=draw_id, rng_seed=draw_id, split=split, requested_particles=4,
                   achieved_particles=4 if hit else 0, requested_margin_nm=MARGIN, side_nm=SIDE,
                   parent_candidates=spec["parent_seeds"], proposed_diameter_nm=sizes.tolist(),
                   tried_proposals=hit["proposal"] if hit else PROPOSALS, poses_per_proposal=POSES,
                   valid_templates_examined=consumed, best_clearance_nm=clearance)
        if hit:
            centers = np.array(hit["xyz_nm"])
            a, b = np.triu_indices(4, 1)
            distance = np.linalg.norm(centers[a] - centers[b], axis=1)
            pairs = distance - (sizes[a] + sizes[b]) / 2
            assert min(pairs) >= 0 and hit["actual_min_face_nm"] >= MARGIN
            row.update(status="accepted", pair_gaps_nm=pairs.tolist(), **hit)
        else:
            row.update(status="placement_failed", rejection_reason="proposal budget exhausted")
        yield row


def sizes_for(rows):
    return np.array([row["proposed_diameter_nm"] for row in rows])


def profile(rows):
    sizes = sizes_for(rows)
    quantiles = (0.05, 0.25, 0.5, 0.75, 0.95)
    return dict(draws=len(rows), mean_diameter_nm=float(sizes.mean()),
                diameter_sd_nm=float(sizes.std()), p05_p25_p50_p75_p95_nm=np.quantile(sizes, quantiles).tolist())


def register(plan, rows):
    cohorts = {}
    for split, spec in plan.items():
        accepted = [row for row in rows if row["split"] == split and row["status"] == "accepted"]
        # Every split keeps a frozen reserve in issued draw order.
        assert len(accepted) >= spec["verified_target"], (split, len(accepted))
        cohort = dict(target=spec["verified_target"], nominal=[], reserve=[])
        for index, row in enumerate(accepted):
            cohort["nominal" if index < cohort["target"] else "reserve"].append(row["draw_id"])
        cohorts[split] = cohort
    test_draws = set(cohorts["test"]["nominal"])
    test_parents = sorted(set(row["parent_seed"] for row in rows if row["draw_id"] in test_draws))
    selected = []
    for parent in test_parents:
        candidates = [row for row in rows if row["draw_id"] in test_draws and row["parent_seed"] == parent]
        assert len(candidates) >= 2, (parent, len(candidates))
        tight = min(candidates, key=lambda row: (min(row["pair_gaps_nm"]), row["draw_id"]))
        open_face = max((row for row in candidates if row is not tight),
                        key=lambda row: (row["actual_min_face_nm"], -row["draw_id"]))
        selected.extend([tight["draw_id"], open_face["draw_id"]])
    assert len(selected) == 6, selected
    return dict(cohorts=cohorts, pilot=cohorts["train"]["nominal"][:8] + cohorts["validation"]["nominal"][:2],
                sealed_factorial=selected)


def report(directory, rows, cohorts):
    accepted = [row for row in rows if row["status"] == "accepted"]
    nominal = {draw for split in cohorts.values() for draw in split["nominal"]}
    chosen = [row for row in accepted if row["draw_id"] in nominal]
    stats = {name: profile(subset) for name, subset in
             (("issued", rows), ("geometry_accepted", accepted), ("selected_for_scft", chosen))}
    theoretical = truncnorm(-2, 2, loc=MU, scale=SIGMA)
    stats["truncated_law"] = dict(mean_nm=theoretical.mean(), sd_nm=theoretical.std(),
                                  p05_p25_p50_p75_p95_nm=theoretical.ppf([.05,.25,.5,.75,.95]).tolist())
    stats["parent_counts"] = {str(parent): sum(row["parent_seed"] == parent for row in accepted)
                              for parent in sorted({row["parent_seed"] for row in accepted})}
    stats["min_gap_nm"] = [float(np.min([min(row["pair_gaps_nm"]) for row in accepted])),
                           float(np.median([min(row["pair_gaps_nm"]) for row in accepted]))]
    stats["selected_parent_gap_mean_nm"] = float(np.mean([row["parent_pair_gaps_nm"] for row in accepted]))
    stats["placed_pair_gap_mean_nm"] = float(np.mean([row["pair_gaps_nm"] for row in accepted]))
    write_atomic(directory / "survey-summary.json", json.dumps(stats, indent=2) + "\n")
    q = np.arange(1051) / 1000
    result = []
    for subset in (accepted, chosen):
        curves = [debye(np.array(row["proposed_diameter_nm"]), np.array(row["xyz_nm"]), q) for row in subset]
        result.extend(np.mean(curves, axis=0))
    table(directory / "survey-debye.csv", ["q_nm_inv", "accepted_self", "accepted_cluster",
                                          "selected_self", "selected_cluster"], [q, *result])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    frozen = json.loads(args.plan.read_text())
    plan = {split: frozen[split] for split in ("train", "validation", "test")}
    parents = [parent for spec in plan.values() for parent in spec["parent_seeds"]]
    assert len(set(parents)) == len(parents) and not set(parents).intersection(frozen["prior_exclusions"])
    rows = [row for split, spec in plan.items() for row in survey(split, spec, args.directory / "parents")]
    assert len({row["draw_id"] for row in rows}) == len(rows)
    write_atomic(args.directory / "attempts.jsonl", "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
    registered = register(plan, rows)
    report(args.directory, rows, registered["cohorts"])
    write_atomic(args.directory / "registered-draws.json", json.dumps(registered, indent=2) + "\n")
    print(json.dumps({"issued": len(rows), "accepted": sum(row["status"] == "accepted" for row in rows),
                      "pilot": registered["pilot"], "factorial": registered["sealed_factorial"]}))


if __name__ == "__main__":
    main()
