"""Regenerate the quantitative plots and tables from the archived observations."""
import argparse
import csv
from collections import defaultdict
from math import hypot, pi, sqrt
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from verify import REF, table


def figures(cases, out):
    out.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
        plt.close(fig)

    def csv_table(name, header, rows):
        with (out / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    for strategy in ("global", "fixed_number"):
        lines = (REF / f"convergence_{strategy}_errors.txt").read_text().splitlines()
        data = [line.split() for line in lines[1:] if line.strip() and not line.startswith("%")]
        h = [(float(r[1]) / 2)**-0.5 for r in data]
        for i, norm in [(2, "L2"), (6, "H1")]:
            axes[0].loglog(h, [float(r[i]) for r in data], ".-", label=f"{strategy} {norm}")
        exact = 12 * pi * .1 / (1 - .2**2)
        axes[1].loglog(h, [abs(abs(float(r[8])) / 2 - exact) for r in data], ".-", label=strategy)
    for ax, label in zip(axes, ("Displacement error", "Multiplier error")):
        ax.set(xlabel="Resolution h", ylabel=label)
        ax.legend(fontsize=7)
    save(fig, "disk")

    modal = table(REF / "test3_lambdas.txt")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), layout="constrained")
    shares = []
    for r in modal:
        n = int(r["modes"])
        norm = r["lambda1norm"]
        x, y = (r[k]**2 / norm for k in ("lambda14", "lambda15"))
        shares.append((r["ri"], n, norm, x, y, max(0, 1 - x - y)))
        if n == 8:
            for j, ax in enumerate(axes):
                cols = [14 + j, *range(16 + j, 28, 2)]
                ax.semilogy([1 + j, *range(3, 9)], [abs(r[f"lambda{k}"]) / sqrt(norm)
                            for k in cols], "o", label=f"r = {r['ri']}")
                ax.set(xlabel="Angular mode", ylabel="Normalized coefficient")
                ax.legend(fontsize=8)
    save(fig, "modes")
    csv_table("modal_shares", ("radius", "N", "squared_norm", "share_x", "share_y", "tail_share"), shares)
    differences = []
    for radius in sorted({r["ri"] for r in modal}):
        a, b = [next(r for r in modal if r["ri"] == radius and r["modes"] == n) for n in (2, 8)]
        differences.append((radius, hypot(a["lambda14"]-b["lambda14"], a["lambda15"]-b["lambda15"])
                            / hypot(b["lambda14"], b["lambda15"])))
    csv_table("leading_modes", ("radius", "relative_change"), differences)

    def layouts(names, titles, filename):
        fig, axes = plt.subplots(1, len(names), figsize=(1.7 * len(names), 2), layout="constrained")
        for ax, name, title in zip(axes, names, titles, strict=True):
            for line in (cases / name / "points.txt").read_text().splitlines():
                x, y, radius = map(float, line.split())
                ax.add_patch(Circle((x, y), radius, fill=False, linewidth=.55))
            ax.set(xlim=(-1, 1), ylim=(-1, 1), aspect="equal", xticks=[], yticks=[], title=title)
        save(fig, filename)

    layouts(["regular-25", "one-per-cell-25", "random-figure-25_random"],
            ["Regular", "One per cell", "Random"], "layouts")
    counts = [21, 37, 61, 93, 133]
    layouts([f"core-{m}-0.005" for m in counts], list(map(str, counts)), "core_arrays")
    by_count = defaultdict(list)
    for r in table(REF / "forces_random_all_01.txt"):
        by_count[int(r["inclusions"])].append(r)
    if len(by_count) != 15 or any(len(samples) != 20 for samples in by_count.values()):
        raise ValueError("Incomplete random ensemble")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), layout="constrained")
    ensemble = []
    for ax, k in zip(axes, ("boundaryStressX_0", "boundaryStressY_2")):
        stats = []
        for m, rows in sorted(by_count.items()):
            values = [r[k] for r in rows]
            stats.append((m*pi*.05**2/4, mean(values), stdev(values)))
            ensemble.append((m, k, len(values), mean(values), stdev(values)))
        f, avg, sd = zip(*stats)
        ax.errorbar(f, avg, yerr=sd, fmt=".", capsize=2, label="Random")
        for flag, label in [(-1, "Regular"), (0, "One per cell")]:
            rows = [r for r in table(REF / "test4_1static.txt") if r["random"] == flag]
            ax.plot([r["inclusions"]*pi*.05**2/4 for r in rows], [r[k] for r in rows],
                    "o", fillstyle="none", label=label)
        ax.set(xlabel="Reference area fraction", ylabel=k)
        ax.legend(fontsize=8)
    save(fig, "normal_reactions")
    csv_table("ensemble", ("count", "component", "n", "mean", "sample_sd"), ensemble)

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), layout="constrained")
    square = table(REF / "test4_2_core_static.txt") + table(REF / "expanded_133.txt")
    for ax, data, k, title in [(axes[0], square, "boundaryStressX_0", "Square"),
                                (axes[1], table(REF / "fibers_static_xyz.txt"), "sigmanX_0", "Cube")]:
        for m in sorted({int(r["inclusions"]) for r in data}):
            points = sorted((r["di"]/.05, r[k]) for r in data if r["inclusions"] == m)
            ax.plot(*zip(*points), ".-", label=str(m))
        ax.set(xlabel="Relative radial displacement", ylabel="Mean normal traction", title=title)
        ax.legend(fontsize=8)
    save(fig, "core_normal_reactions")
    loads = {(int(r["inclusions"]), r["ci"], r["di"]): r["sigmanX_0"]
             for r in table(REF / "test5_2_core_compression.txt")}
    paired = []
    for m in counts[:-1]:
        c, u, both = (loads[m, ci, di] for ci, di in [(0.05, 0), (0, .005), (.05, .005)])
        paired.append((m, c, u, both, 100*u/c, both-c-u))
    csv_table("paired_loads", ("count", "compression", "expansion", "combined", "percent", "residual"), paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="prepared 2D geometry directories")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    figures(args.cases, args.output)
