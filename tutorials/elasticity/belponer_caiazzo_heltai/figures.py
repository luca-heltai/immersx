"""Regenerate the quantitative plots and tables from solver output."""
import argparse
import csv
from collections import defaultdict
from math import hypot, pi, sqrt
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from collect import table
import meshio
import numpy as np


def figures(cases, results, out):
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
        data = table(results / f"disk-{strategy}.txt")
        h = [(r["dofs"] / 2)**-0.5 for r in data]
        label = {"global": "global", "fixed_number": "adaptive"}[strategy]
        for norm in ("L2", "H1"):
            axes[0].loglog(h, [r[norm] for r in data], ".-", label=f"{label} {norm}")
        exact = 12 * pi * .1 / (1 - .2**2)
        axes[1].loglog(h, [abs(abs(r["lambda"]) / 2 - exact) for r in data], ".-", label=label)
    for ax, label in zip(axes, ("Displacement error", "Multiplier error")):
        ax.set(xlabel="Resolution h", ylabel=label)
        ax.legend(fontsize=7)
    save(fig, "disk")

    field = meshio.read(cases / "modes-0.2-8/solution_3.vtu")
    quads = field.cells_dict["quad"]
    triangles = np.vstack((quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]))
    fig, ax = plt.subplots(figsize=(4.6, 3.6), layout="constrained")
    magnitude = np.linalg.norm(field.point_data["displacement"], axis=1)
    colors = ax.tripcolor(*field.points[:, :2].T, triangles, magnitude, shading="gouraud",
                          rasterized=True, cmap="viridis")
    for i, center in enumerate([(0.3, 0.3), (-0.4, 0.3), (0.1, -0.3)], start=1):
        ax.add_patch(Circle(center, .2, fill=False, edgecolor="white", linewidth=.8))
        ax.text(*center, str(i), ha="center", va="center", color="white")
    ax.set(aspect="equal", xlim=(-1, 1), ylim=(-1, 1), xlabel="x", ylabel="y")
    fig.colorbar(colors, ax=ax, label=r"$|u_h|$")
    save(fig, "displacement")
    modal = table(results / "modes.txt")
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.3), layout="constrained")
    shares = []
    for r in modal:
        n = int(r["modes"])
        norm = r["lambda1norm"]
        x, y = (r[k]**2 / norm for k in ("lambda14", "lambda15"))
        shares.append((r["ri"], n, norm, x, y, r["tail_share"]))
        if n == 8:
            for j, ax in enumerate(axes):
                cols = [14 + j, *range(16 + j, 28, 2)]
                ax.semilogy([1 + j, *range(3, 9)], [abs(r[f"lambda{k}"]) / sqrt(norm)
                            for k in cols], "o", label=f"r = {r['ri']}")
                ax.set(xlabel="Angular mode", ylabel="Normalized coefficient",
                       title=("x component", "y component")[j])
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

    layouts(["regular-25", "one-per-cell-25", "random-25-01"],
            ["Regular", "One per cell", "Random"], "layouts")
    counts = [21, 37, 61, 93, 133]
    layouts([f"core-{m}-0.005" for m in counts], list(map(str, counts)), "core_arrays")
    by_count = defaultdict(list)
    for r in table(results / "random.txt"):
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
            rows = [r for r in table(results / "layouts.txt") if r["random"] == flag]
            ax.plot([r["inclusions"]*pi*.05**2/4 for r in rows], [r[k] for r in rows],
                    "o", fillstyle="none", label=label)
        ax.set(xlabel="Reference area fraction", ylabel=r"$T_x^0/\mu$" if k == "boundaryStressX_0" else r"$T_y^2/\mu$")
        ax.legend(fontsize=8)
    save(fig, "normal_reactions")
    csv_table("ensemble", ("count", "component", "n", "mean", "sample_sd"), ensemble)

    fig, ax = plt.subplots(figsize=(5.4, 3.4), layout="constrained")
    core = table(results / "core.txt")
    for m in counts:
        points = sorted((r["di"]/.05, r["boundaryStressX_0"]) for r in core if r["inclusions"] == m)
        ax.plot(*zip(*points), ".-", label=str(m))
    ax.set(xlabel=r"Prescribed expansion $\bar u/r_i$", ylabel=r"$T_x^0/\mu$")
    ax.legend(title="Inclusions", fontsize=8)
    save(fig, "core_normal_reactions")
    loads = {(r["ci"], r["di"]): r["Tx0"] for r in table(results / "cube.txt")}
    c, u, both = (loads[k] for k in [(0.05, 0), (0, .005), (.05, .005)])
    csv_table("paired_loads", ("count", "compression", "expansion", "combined", "percent", "residual"),
              [(21, c, u, both, 100*(both-c)/c, both-c-u)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, help="prepared 2D geometry directories")
    parser.add_argument("results", type=Path, help="tables written by collect.py")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    figures(args.cases, args.results, args.output)
