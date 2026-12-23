# Copyright (C) 2026 by Luca Heltai
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Plot the energy budget and check the per-step identity of the pulse tutorial."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(exist_ok=True, parents=True)
    data = np.genfromtxt(args.table, names=True, delimiter=",")
    t = data["time"]
    if t.size < 2 or not np.all(np.diff(t) > 0):
        parser.error("Expected a time series with strictly increasing times.")

    work = data["external_work"] + data["spring_work"]
    solid = data["viscous_loss"] + data["bulk_loss"]
    dissipated = solid + data["darcy_loss"] + data["algorithmic_loss"]
    change = np.diff(data["energy"], prepend=data["energy"][0])
    raw = change + dissipated - work
    defect = raw + data["projection_work"]
    np.testing.assert_allclose(defect, data["energy_defect"], atol=1e-18, rtol=1e-8)

    ink, blue, teal, amber, purple = (
        "#172e45", "#1766ad", "#087f74", "#c66014", "#8d4498"
    )
    plt.rcParams.update({
        "font.size": 12, "text.color": ink, "axes.labelcolor": ink,
        "axes.titleweight": "bold", "axes.titlecolor": ink,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#adbac7", "xtick.color": ink, "ytick.color": ink,
        "svg.hashsalt": "immersx-pulse",
    })

    def figure():
        fig, axes = plt.subplots(2, 1, figsize=(9.6, 6.8), sharex=True,
                                 layout="constrained")
        for ax in axes:
            ax.set_xlim(t[0], t[-1])
            ax.axvspan(t[0], 0.16, color="#eaf1fa", zorder=-2)
            ax.grid(axis="y", color="#dce4ec", linewidth=0.8)
            ax.set_axisbelow(True)
        axes[-1].set_xlabel("Time")
        return fig, axes

    def save(fig, name):
        path = args.directory / name
        fig.savefig(path, metadata={"Date": None})
        lines = path.read_text(encoding="utf-8").splitlines()
        path.write_text("".join(line.rstrip() + "\n" for line in lines), encoding="utf-8")
        plt.close(fig)

    fig, (a, b) = figure()
    a.set_title("Energy in the solid and fluid", loc="left")
    a.set_ylabel("Energy  (×10⁻⁶)")
    for field, label, color in [
        ("energy", "Total", ink), ("kinetic", "Kinetic", blue),
        ("elastic_and_springs", "Elastic", teal), ("bulk", "Bulk", amber),
        ("storage", "Storage", purple),
    ]:
        a.plot(t, 1e6 * data[field], label=label, color=color, lw=2)
    a.legend(frameon=False, loc="upper right", ncol=3, columnspacing=1.1)

    b.set_title("Where the applied work goes", loc="left")
    b.set_ylabel("Energy  (×10⁻⁶)")
    b.stackplot(t, 1e6 * (data["energy"] - data["energy"][0]),
                1e6 * np.cumsum(solid), 1e6 * np.cumsum(data["darcy_loss"]),
                labels=["Retained", "Viscous loss", "Darcy loss"],
                colors=["#9ac7ec", "#63bdb0", "#f7bf83"])
    b.plot(t, 1e6 * np.cumsum(work), color=ink, lw=2, label="Work")
    b.legend(loc="lower center", ncol=4, frameon=True, framealpha=0.94,
             fontsize=11, columnspacing=1.2)
    save(fig, "energy.svg")

    fig, (a, b) = figure()
    a.set_title("Mixed finite element contribution per step", loc="left")
    a.set_ylabel("Energy  (×10⁻⁶)")
    a.plot(t, 1e6 * raw, lw=2, color=blue, label="ΔE + losses − work")
    a.plot(t, 1e6 * data["projection_work"], lw=2, color=amber,
           label="Projection work")
    a.legend(frameon=False, loc="upper right", ncol=2)
    b.set_title("Energy defect including projection work", loc="left")
    b.set_ylabel("Energy  (×10⁻¹⁴)")
    b.axhline(0, color=ink, lw=0.8)
    b.plot(t, 1e14 * data["energy_defect"], lw=1.5, color=teal)
    save(fig, "energy-defect.svg")


if __name__ == "__main__":
    main()
