# Copyright (C) 2026 by Luca Heltai
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Run the standalone theta paths and check the accepted states."""

import argparse
import csv
import math
import re
from pathlib import Path
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from test_metric_flow_x_robin import point_arrays


def series(path, times):
    entries = ET.parse(path).findall(".//DataSet")
    assert len(entries) == len(times), entries
    for entry, time in zip(entries, times):
        assert math.isclose(float(entry.attrib["timestep"]), time, abs_tol=1e-14)
    return point_arrays(path.parent / entries[-1].attrib["file"])


def run(args, folder, strategy):
    solid = folder / "solid"
    flow = folder / "flow"
    solid.mkdir()
    flow.mkdir()
    coupled = args.app == "metric_flow_x_elastodynamics"
    has_flow = args.app.startswith("metric_flow_x")
    text = args.parameters.read_text()
    if not has_flow:
        text += f"""
subsection Elastodynamics
  set Output directory = {solid}
  subsection Fixed step
    set Strategy = {strategy}
    set Linear relative tolerance = 2e-8
    set Linear absolute tolerance = 1e-8
  end
end
"""
    else:
        if coupled:
            text += f"""
subsection Elastodynamics
  set Output directory = {solid}
  subsection Domain
    set Initial refinement = 0
  end
end
subsection MetricFlowX vessel wall lift
  subsection Cross section
    set Refinement level = 0
    set Number of points = 3
  end
end
"""
        end = 0.001 if coupled else 0.0001
        text += f"""
subsection MetricFlowSystem<1, 3>
  set Output directory = {flow}
  set Output mass conservation CSV file = mass.csv
  subsection IDA parameters
    set Final time = {end}
    set Time interval between each output = {end/2}
  end
  subsection Fixed step
    set Use theta method = true
    set Number of time steps = 2
    set Strategy = {strategy}
  end
end
"""
    prm = folder / "case.prm"
    prm.write_text(text)
    command = [str(args.executable), str(prm)]
    if args.ranks > 1:
        command = [args.mpiexec, "-np", str(args.ranks)] + command
    result = subprocess.run(command, cwd=folder, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    (args.output / (strategy + ".log")).write_text(result.stdout)
    steps = 2 if has_flow else 3
    if result.returncode or f"ThetaMethodAdapter accepted {steps} steps ({strategy})" not in result.stdout:
        raise RuntimeError(result.stdout[-3600:])
    if not has_flow:
        if args.app == "elastodynamics_adapter":
            # The first assembled load has norm 0.75 (CN) or 0.375 (BE).
            # Both targets exceed the independent IDA Krylov cap.
            target = re.search(r"target ([0-9.eE+-]+) \(theta\)", result.stdout)
            expected = 1.5e-8 if strategy == "trapezoidal" else 1e-8
            assert target and math.isclose(float(target[1]), expected), target
        fields = series(solid / "translation.pvd", [0., .01, .02, .025])
        # Backward Euler integrates the right endpoint velocity, including
        # the shortened final step. The trapezoidal rule is exact here.
        u = .025**2 / 2 if strategy == "trapezoidal" else .01**2 + .02*.01 + .025*.005
        for field, expected in (("displacement", u), ("velocity", .025)):
            values = fields[field]
            assert all(math.isclose(v, expected, rel_tol=1e-5) for v in values[::3]), values
        return
    with (flow / "mass.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    times = [0., end/2, end]
    assert len(rows) == len(times), rows
    for row, time in zip(rows, times):
        assert math.isclose(float(row["t"]), time, abs_tol=1e-14)
        assert abs(float(row["imbalance"])) < 1e-14, row
    assert all(float(row["total_volume"]) > 0 for row in rows)
    assert any(abs(float(row["net_flux"])) > 1e-16 for row in rows)
    # The first step may use backward Euler to establish consistent rates.
    # Check the requested quadrature on the next step using boundary fluxes.
    change = float(rows[2]["total_volume"]) - float(rows[1]["total_volume"])
    flux = float(rows[2]["net_flux"])
    if strategy == "trapezoidal":
        flux = (flux + float(rows[1]["net_flux"])) / 2
    assert math.isclose(change, end/2 * flux, abs_tol=1e-17), rows
    if coupled:
        for path, field in [(solid / "solid.pvd", "displacement"),
                            (flow / "pressure_jump.pvd", "pressure_jump")]:
            assert max(map(abs, series(path, times)[field])) > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app", required=True)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--parameters", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranks", type=int, default=1)
    parser.add_argument("--mpiexec", default="mpirun")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for strategy in ("trapezoidal", "backward_euler"):
        with tempfile.TemporaryDirectory(dir=args.output) as directory:
            run(args, Path(directory), strategy)


if __name__ == "__main__":
    main()
