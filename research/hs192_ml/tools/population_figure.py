"""Plot finite-box population conditioning and the silica-only Debye check."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.stats import truncnorm

from parents import MU, SIGMA


def ecdf(axis, rows, color, label):
    diameters = np.sort(np.array([row["proposed_diameter_nm"] for row in rows]).ravel())
    axis.step(diameters, np.arange(1, len(diameters) + 1) / len(diameters),
              color=color, linewidth=1.5, label=label)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("corpus", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    population = args.corpus / "population"
    rows = [json.loads(line) for line in (population / "attempts.jsonl").read_text().splitlines()]
    accepted = [row for row in rows if row["status"] == "accepted"]
    register = json.loads((population / "registered-draws.json").read_text())
    selected = {draw for cohort in register["cohorts"].values() for draw in cohort["nominal"]}
    nominal = [row for row in accepted if row["draw_id"] in selected]
    verified = {int(path.stem) for path in (args.corpus / "queue/finished").glob("*.json")
                if json.loads(path.read_text())["status"] == "native_held"}
    held = [row for row in accepted if row["draw_id"] in verified]

    plt.style.use("dark_background")
    plt.rcParams.update({"font.size": 16, "axes.labelsize": 17, "axes.titlesize": 18,
                         "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14})
    fig, axes = plt.subplots(2, 2, figsize=(19.2, 10.8), dpi=100, layout="constrained")
    cdf, rate, gap, scatter = axes.ravel()
    fig.suptitle("HS192 raspberry population", fontsize=22)
    theory = truncnorm(-2, 2, loc=MU, scale=SIGMA)
    diameter_range = np.linspace(MU - 2 * SIGMA, MU + 2 * SIGMA, 300)
    cdf.plot(diameter_range, theory.cdf(diameter_range), "--", color="white", lw=1, label="Truncated input law")
    for selected_rows, color, label in (
        (rows, "xkcd:bright blue", "Issued"), (accepted, "xkcd:frog green", "Geometry accepted"),
        (nominal, "xkcd:gold", "Nominal SCFT cohort"), (held, "xkcd:bright red", "Native held")
    ):
        if selected_rows:
            ecdf(cdf, selected_rows, color, f"{label} ({len(selected_rows)})")
    cdf.set(xlabel="Particle diameter (nm)", ylabel="Empirical CDF")
    cdf.legend(frameon=False)

    marks = np.array([row["proposed_diameter_nm"] for row in rows])
    accepted_flag = np.array([row["status"] == "accepted" for row in rows])
    for metric, color, label in ((marks.mean(1), "xkcd:bright blue", "Mean diameter"),
                                 (marks.max(1), "xkcd:gold", "Maximum diameter")):
        bins = np.unique(np.quantile(metric, np.linspace(0, 1, 11)))
        count, _ = np.histogram(metric, bins)
        passed, _ = np.histogram(metric[accepted_flag], bins)
        rate.plot((bins[:-1] + bins[1:]) / 2, 100 * passed / count, marker="o", color=color,
                  markersize=5, lw=1.5, label=label)
    rate.set(xlabel="Case diameter metric (nm)", ylabel="Geometry acceptance (%)", ylim=(0, 100))
    rate.legend(frameon=False)

    for column, color, label in (("parent_pair_gaps_nm", "xkcd:bright blue", "Parent template"),
                                 ("pair_gaps_nm", "xkcd:frog green", "Placed geometry")):
        nearest = np.sort([min(row[column]) for row in accepted])
        gap.step(nearest, np.arange(1, len(nearest) + 1) / len(nearest),
                 color=color, lw=1.5, label=label)
    gap.set(xlabel="Minimum surface gap (nm)", ylabel="Empirical CDF")
    gap.legend(frameon=False)

    series = np.loadtxt(population / "survey-debye.csv", delimiter=",", skiprows=1)
    q, self_term, cluster, _, selected_cluster = series.T
    for trace, color, label in ((cluster, "xkcd:frog green", "Geometry accepted"),
                                (selected_cluster, "xkcd:gold", "Nominal SCFT cohort"),
                                (self_term, "xkcd:bright blue", "Incoherent self term")):
        scatter.plot(q, trace, color=color, lw=1.5, label=label)
    scatter.set(xlabel="q (nm$^{-1}$)", ylabel="Silica intensity per particle", xlim=(.06, .30), yscale="log")
    scatter.legend(frameon=False)
    fig.savefig(args.output, dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
