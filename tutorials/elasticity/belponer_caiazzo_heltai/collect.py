"""Extract the observations used in the paper from completed solver runs."""
import argparse
from pathlib import Path
import re

from prepare import COUNTS, REPLICATES, random_seed

NORMALS = ("boundaryStressX_0", "boundaryStressX_1", "boundaryStressY_2", "boundaryStressY_3")


def table(path):
    lines = [line.split() for line in path.read_text().splitlines() if line.strip()]
    return [dict(zip(lines[0], map(float, row), strict=True)) for row in lines[1:]]


def write_table(path, header, rows):
    with path.open("w") as stream:
        print(*header, file=stream)
        for row in rows:
            print(*row, file=stream)


def completed(case):
    log = (case / "solve.log").read_text()
    if "Total wallclock time elapsed" not in log or "Solved for u in" not in log or "Aborting!" in log:
        raise ValueError(f"Incomplete solve in {case}")
    return log


def signed_faces(case):
    completed(case)
    row, = table(case / "forces.txt")
    if any(row[f"perimeter{i}"] != 2 for i in range(4)):
        raise ValueError(f"Unexpected face lengths in {case}")
    return [row[key] for key in NORMALS]


def collect(cases, cubes, out):
    out.mkdir(parents=True, exist_ok=True)
    for strategy, cycles in [("global", 5), ("fixed_number", 6)]:
        case = cases / f"disk-{strategy}"
        errors = completed(case).rsplit("u_H1_norm", 1)[1]
        meshes = [line.split() for line in errors.splitlines() if re.match(r"^\s*\d+\s+\d+\s+", line)]
        pressure = table(case / "externalPressure.txt")
        rows = []
        for i, (mesh, obs) in enumerate(zip(meshes, pressure, strict=True)):
            if obs["cycle"] != i or len(mesh) != 8:
                raise ValueError(f"Unexpected disk output at cycle {i}")
            rows.append([mesh[0], mesh[1], mesh[2], mesh[4], mesh[6], obs["vessel0"]])
        if len(rows) != cycles:
            raise ValueError(f"Expected {cycles} mesh levels")
        write_table(out / f"disk-{strategy}.txt", ["cells", "dofs", "L2", "Linfty", "H1", "lambda"], rows)

    rows = []
    coeffs = [key for j in range(3) for key in
              [*(f"lambda{i}" for i in range(14*j, 14*j+14)), f"lambda{j}norm"]]
    for radius in (0.05, 0.1, 0.2):
        for n in range(2, 9):
            case = cases / f"modes-{radius}-{n}"
            norms = re.findall(r"u norm: (\S+), lambda norm: (\S+)", completed(case))
            values, = table(case / "lambda.txt")
            tail = sum(values[f"lambda{i}"]**2 for i in range(16, 28)) / values["lambda1norm"]
            rows.append([radius, n, *norms[-1], *(values[k] for k in coeffs), tail])
    write_table(out / "modes.txt", ["ri", "modes", "unorm", "lambdanorm", *coeffs, "tail_share"], rows)

    layouts = [[m, flag, *signed_faces(cases / f"{layout}-{m}")]
               for m in (4, 9, 16, 25, 36, 49) for flag, layout in [(-1, "regular"), (0, "one-per-cell")]]
    write_table(out / "layouts.txt", ["inclusions", "random", *NORMALS], layouts)
    random = [[m, j, random_seed(m, j), *signed_faces(cases / f"random-{m}-{j:02d}")]
              for m in COUNTS for j in range(1, REPLICATES + 1)]
    write_table(out / "random.txt", ["inclusions", "replicate", "seed", *NORMALS], random)
    core = [[m, u, *signed_faces(cases / f"core-{m}-{u}")] for m in (21, 37, 61, 93, 133)
            for u in (0.005, 0.01, 0.025, 0.05)]
    write_table(out / "core.txt", ["inclusions", "di", *NORMALS], core)

    rows = []
    for c, u in [(0.05, 0), (0, 0.005), (0.05, 0.005)]:
        case = cubes / f"lateral-21-{c}-{u}"
        completed(case)
        # The legacy header interleaves areas and tractions. The numeric row
        # gives all six areas first, then (Tx, Ty, Tz, integral u.n) per face.
        _, numeric = (case / "forces.txt").read_text().splitlines()
        v = list(map(float, numeric.split()))
        if len(v) != 31 or v[1:7] != [4.0]*6:
            raise ValueError(f"Unexpected cube output in {case}")
        rows.append([21, c, u, *(v[7 + 4*i + i//2] for i in range(6))])
    write_table(out / "cube.txt", ["inclusions", "ci", "di", "Tx0", "Tx1", "Ty2", "Ty3", "Tz4", "Tz5"], rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cases", "cubes", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    collect(args.cases, args.cubes, args.output)
