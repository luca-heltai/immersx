"""Compare two- and three-dimensional solver outputs against the manuscript tables."""
import argparse
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from collect import collect
from prepare import COUNTS, REPLICATES, random_points

REF = Path(__file__).resolve().parent / "reference"
NORMALS = ("boundaryStressX_0", "boundaryStressX_1", "boundaryStressY_2", "boundaryStressY_3")


def table(path):
    lines = [line.split() for line in path.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("%")]
    return [dict(zip(lines[0], map(float, row), strict=True)) for row in lines[1:]]


def close(label, actual, expected, relative=2e-5, absolute=1e-7):
    if not math.isclose(actual, expected, rel_tol=relative, abs_tol=absolute):
        raise ValueError(f"{label}: got {actual}, expected {expected}")


def verify(runs, cubes):
    for strategy in ("global", "fixed_number"):
        case = runs / ("disk-" + strategy)
        raw = (case / "solve.log").read_text().split("u_H1_norm")[-1]
        errors = [line.split() for line in raw.splitlines() if re.match(r"^\s*\d+\s+\d+\s+", line)]
        pressure = table(case / "externalPressure.txt")
        source = (REF / f"convergence_{strategy}_errors.txt").read_text().splitlines()
        reference = [line.split() for line in source[1:] if line.strip() and not line.startswith("%")]
        for obs, multiplier, ref in zip(errors, pressure, reference, strict=True):
            if obs[:2] != ref[:2]:
                raise ValueError(f"{strategy}: unexpected mesh {obs[:2]}")
            for i in (2, 4, 6):
                close(f"{strategy} {ref[0]} column {i}", float(obs[i]), float(ref[i]), 5e-4)
            close(strategy + " multiplier", multiplier["vessel0"], float(ref[8]), 5e-4)

    for ref in table(REF / "test3_lambdas.txt"):
        name = f"modes-{ref['ri']}-{int(ref['modes'])}"
        case = runs / name
        actual, = table(case / "lambda.txt")
        keys = {f"lambda{i}" for i in range(42)} | {f"lambda{i}norm" for i in range(3)}
        if actual.keys() != keys:
            raise ValueError(f"{name}: missing or unexpected coefficients")
        for key in keys:
            close(name + " " + key, actual[key], ref[key], absolute=1e-6)
        norms = re.findall(r"u norm: (\S+), lambda norm: (\S+)", (case / "solve.log").read_text())
        u, multiplier = map(float, norms[-1])
        close(name + " displacement norm", u, ref["unorm"])
        close(name + " multiplier norm", multiplier, ref["lambdanorm"])

    def check_faces(name, ref):
        actual, = table(runs / name / "forces.txt")
        for key in NORMALS:
            close(name + " " + key, actual[key], ref[key], absolute=1e-6)

    for ref in table(REF / "test4_1static.txt"):
        layout = {-1: "regular", 0: "one-per-cell"}[ref["random"]]
        check_faces(f"{layout}-{int(ref['inclusions'])}", ref)
    for ref in table(REF / "test4_2_core_static.txt") + table(REF / "expanded_133.txt"):
        check_faces(f"core-{int(ref['inclusions'])}-{ref['di']}", ref)
    # Historical disk, modal and deterministic square observations above are
    # independent checks. Compare every newly published case with its keyed row.
    for count in COUNTS:
        for replicate in range(1, REPLICATES + 1):
            points = runs / f"random-{count}-{replicate:02d}" / "points.txt"
            if points.read_text() != random_points(count, replicate):
                raise ValueError(f"Seed and point file disagree for {points.parent.name}")
    published = REF.parent / "results"
    with TemporaryDirectory() as temp:
        actual = Path(temp)
        collect(runs, cubes, actual)
        for result in sorted(actual.glob("*.txt")):
            expected = table(published / result.name)
            for i, (row, ref) in enumerate(zip(table(result), expected, strict=True)):
                if row.keys() != ref.keys():
                    raise ValueError(f"Unexpected columns in {result.name}")
                for key, value in row.items():
                    label = f"{result.name} row {i+1} {key}"
                    if key in {"seed", "replicate", "inclusions", "random", "dofs", "cells",
                               "ri", "modes", "di", "ci"}:
                        if value != ref[key]:
                            raise ValueError(label)
                    else:
                        close(label, value, ref[key], absolute=1e-6)
        compression, expansion, combined = table(actual / "cube.txt")
        close("independent cube load superposition", combined["Tx0"],
              compression["Tx0"] + expansion["Tx0"], relative=1e-4)
    print("Verified 355 square/disk solves, including 300 random specimens, and three cube loads.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("cubes", type=Path)
    args = parser.parse_args()
    verify(args.runs, args.cubes)
