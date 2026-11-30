"""Compare independent 2D solver outputs against the manuscript tables."""
import argparse
import math
from pathlib import Path
import re

REF = Path(__file__).resolve().parent / "reference"
NORMALS = ("boundaryStressX_0", "boundaryStressX_1", "boundaryStressY_2", "boundaryStressY_3")


def table(path):
    lines = [line.split() for line in path.read_text().splitlines()
             if line.strip() and not line.lstrip().startswith("%")]
    return [dict(zip(lines[0], map(float, row), strict=True)) for row in lines[1:]]


def close(label, actual, expected, relative=2e-5, absolute=1e-7):
    if not math.isclose(actual, expected, rel_tol=relative, abs_tol=absolute):
        raise ValueError(f"{label}: got {actual}, expected {expected}")


def verify(runs):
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
    random = table(REF / "forces_random_all_01.txt")
    counts = {int(r["inclusions"]) for r in random}
    if len(counts) != 15:
        raise ValueError("Expected 15 published random counts")
    for count in sorted(counts):
        samples = [r for r in random if r["inclusions"] == count]
        if len(samples) != 20:
            raise ValueError(f"Expected 20 realizations for {count}")
        check_faces(f"random-example-{count}", samples[0])
        if count == 40:
            check_faces("random-figure-40_random_14_high", samples[5])
            check_faces("random-figure-40_random_20_low", samples[12])
    print("Verified 11 disk meshes, 21 modal solutions and the four signed normal")
    print("reactions for 12 layouts, 20 core loads and 17 archived random samples.")
    print("Random ensemble coverage: 17/300. The historical 3D solver inputs are missing.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    verify(parser.parse_args().runs)
