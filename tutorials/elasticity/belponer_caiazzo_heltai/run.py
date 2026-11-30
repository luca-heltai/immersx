"""Run prepared cases in isolation, recording the solver log for each one."""
import argparse
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--case", default="*", help="case directory name or glob")
    parser.add_argument("--ranks", type=int, default=1)
    args = parser.parse_args()
    solver = args.solver.resolve(strict=True)
    inputs = sorted(p for d in args.cases.glob(args.case) if d.is_dir()
                    for p in d.glob("case*.prm"))
    if not inputs:
        parser.error("No prepared case matches the selection")
    if args.ranks < 1 or (args.ranks != 1 and any(p.name == "case.prm" for p in inputs)):
        parser.error("Use one rank for the 2D coefficient and pressure files")
    for prm in inputs:
        print(f"Running {prm.parent.name}", flush=True)
        command = [str(solver), prm.name]
        if args.ranks > 1:
            command = ["mpirun", "-np", str(args.ranks), *command]
        with (prm.parent / "solve.log").open("w") as log:
            subprocess.run(command, cwd=prm.parent, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
