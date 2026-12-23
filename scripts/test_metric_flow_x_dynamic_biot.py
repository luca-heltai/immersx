# Copyright (C) 2026 by Luca Heltai
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Verify the tissue response and volume balance of the Biot vessel examples."""

import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

from test_theta_applications import series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", default="immersed")
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--mpiexec", default="mpirun")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output) as directory:
        work = Path(directory)
        flow, tissue = work / "flow", work / "tissue"
        prm = work / "case.prm"
        prm.write_text(args.parameters.read_text() + f"""
subsection Dynamic Biot
  set Output directory = {tissue}
end
subsection MetricFlowSystem<1, 3>
  set Output directory = {flow}
  set Output mass conservation CSV file = mass.csv
end
""")
        command = [str(args.executable), str(prm)]
        if args.ranks > 1:
            command = [args.mpiexec, "-np", str(args.ranks)] + command
        result = subprocess.run(command, cwd=work, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        (args.output / "run.log").write_text(result.stdout)
        if result.returncode:
            if ("permeable" in args.case and "package with the wall exchange API" in result.stdout
                    or "resolved" in args.case and "package with MixedVessel" in result.stdout):
                return 77
            raise RuntimeError(result.stdout[-3600:])
        assert "ThetaMethodAdapter accepted 2 steps (trapezoidal)" in result.stdout
        fields = series(tissue / "tissue.pvd", [0., .0005, .001])
        for name in ("displacement", "velocity", "total_pressure", "pore_pressure"):
            assert max(map(abs, fields[name])) > 0., name
        if args.case.startswith("resolved"):
            with (tissue / "resolved_balance.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 3 and abs(float(rows[-1]["time"]) - .001) < 1.e-14
            assert float(rows[-1]["volume"]) > 0.
            assert abs(float(rows[-1]["vessel_loss"])) > 1.e-16
            for row in rows:
                assert abs(float(row["vessel_loss"]) - float(row["tissue_gain"])) < 1.e-14, row
                assert abs(float(row["defect"])) < 5.e-13, row
            return 0
        with (flow / "mass.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 3 and abs(float(rows[-1]["t"]) - .001) < 1.e-14
        assert abs(float(rows[-1]["net_flux"])) > 1.e-16
        if "permeable" in args.case:
            with (tissue / "wall_exchange.csv").open() as stream:
                exchange = list(csv.DictReader(stream))
            assert len(exchange) == len(rows)
            assert max(abs(float(row["vessel_loss"])) for row in exchange) > 1.e-16
            for wall, bulk in zip(exchange, rows):
                assert abs(float(wall["defect"])) < 1.e-17, wall
                assert abs(float(bulk["imbalance"]) + float(wall["vessel_loss"])) < 1.e-14, (wall, bulk)
        else:
            assert all(abs(float(row["imbalance"])) < 1.e-14 for row in rows), rows
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
