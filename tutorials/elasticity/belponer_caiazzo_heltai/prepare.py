"""Write self-contained run directories for the recoverable experiments."""
import argparse
from pathlib import Path
import re
import shutil

HERE = Path(__file__).resolve().parent


def parameters(template, changes):
    source = (HERE / "templates" / (template + ".prm")).read_text()
    for key, value in changes.items():
        pattern = rf"(?m)^(\s*set {re.escape(key)}\s*=)[^\n]*$"
        source, count = re.subn(pattern, lambda m: m[1] + " " + str(value), source)
        if count != 1:
            raise ValueError(f"{template}: expected one setting for {key}, found {count}")
    return source


def prepare(output, geometry_root, cube=False):
    def write(name, template, changes, geometry=None):
        directory = output / name
        directory.mkdir(parents=True, exist_ok=False)
        if geometry:
            shutil.copyfile(geometry, directory / "points.txt")
            changes["Inclusions file"] = "points.txt"
        filename = "case_3d.prm" if template == "cube_3d" else "case.prm"
        (directory / filename).write_text(parameters(template, changes))

    if cube:
        planes = geometry_root / "input_data_3d"
        original = (planes / "inclusions_points_21.txt").read_text().splitlines()
        heights = [line.split()[2] for line in original[:50]]
        centers = (HERE / "geometry/inclusion_points_133_expanded.txt").read_text().splitlines()
        expanded = output / "inclusions_points_133_expanded_3d.txt"
        with expanded.open("w") as stream:
            for vessel, line in enumerate(centers):
                x, y, r = line.split()
                for z in heights:
                    print(x, y, z, 0, 0, 1, r, vessel, file=stream)
        for count in (21, 37, 61, 93, 133):
            geometry = expanded if count == 133 else planes / f"inclusions_points_{count}.txt"
            loads = [("clamped", 0, u) for u in (0.005, 0.01, 0.025, 0.05)]
            loads += [("lateral", c, u) for c, u in [(0.05, 0), (0, 0.005), (0.05, 0.005)]]
            for boundary, c, u in loads:
                faces = "0,1,2,3,4,5" if boundary == "clamped" else "0,1,2,3"
                write(f"{boundary}-{count}-{c}-{u}", "cube_3d", {
                    "Dirichlet boundary ids": faces, "Function constants": f"c={c}",
                    "Reference inclusion data": f"0,0,0,{u},0,0,0,{u},0"}, geometry)
        return

    for strategy, cycles in [("global", 5), ("fixed_number", 6)]:
        write("disk-" + strategy, "disk", {"Strategy": strategy,
                                             "Number of refinement cycles": cycles})
    for radius in (0.05, 0.1, 0.2):
        for n in range(2, 9):
            selection = [2, 5, *range(6, 2 * n + 2)]
            points = "; ".join(f"{x}, {y}, {radius}"
                               for x, y in [(0.3, 0.3), (-0.4, 0.3), (0.1, -0.3)])
            write(f"modes-{radius}-{n}", "modes", {
                "Inclusions": points, "Number of fourier coefficients": len(selection),
                "Selection of Fourier coefficients": ", ".join(map(str, selection))})

    samples = geometry_root / "input_data"
    for count in (4, 9, 16, 25, 36, 49):
        for layout, suffix in [("regular", "_ordered"), ("one-per-cell", "")]:
            write(f"{layout}-{count}", "square", {},
                  samples / f"inclusion_points_{count}{suffix}.txt")
    for path in sorted(samples.glob("inclusion_points_*_random.txt")):
        count = path.stem.split("_")[2]
        write(f"random-example-{count}", "square", {}, path)
    for path in sorted((HERE / "geometry").glob("*random*.txt")):
        write("random-figure-" + path.stem.removeprefix("inclusion_points_"),
              "square", {}, path)
    for count in (21, 37, 61, 93, 133):
        points = (HERE / "geometry/inclusion_points_133_expanded.txt"
                  if count == 133 else samples / f"inclusion_points_{count}_compressed.txt")
        for amplitude in (0.005, 0.01, 0.025, 0.05):
            write(f"core-{count}-{amplitude}", "square", {
                "Reference inclusion data": f"0, 0, {amplitude}, 0, 0, {amplitude}"}, points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory for the run inputs")
    parser.add_argument("--geometry-root", type=Path,
                        default=HERE.parents[2] / "data/elasticity")
    parser.add_argument("--cube", action="store_true", help="prepare the separate 3D reconstruction")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    prepare(args.output, args.geometry_root, args.cube)
