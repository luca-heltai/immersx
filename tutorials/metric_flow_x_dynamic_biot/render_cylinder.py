# Copyright (C) 2026 by Luca Heltai
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Export the coupled cylinder from its ParaView state and accepted steps."""

import argparse
import csv
from math import isclose
from pathlib import Path
import xml.etree.ElementTree as ET

from paraview.simple import GetAnimationScene, GetLayouts, GetTimeKeeper
from paraview.simple import LoadState, SaveAnimation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("data", type=Path, help="pulse directory with tissue/ and flow/")
parser.add_argument("frames", type=Path, help="new directory for the PNG frames")
args = parser.parse_args()
root = args.data.resolve()
pvd = root / "tissue/tissue.pvd"
steps = ET.parse(pvd).findall("./Collection/DataSet")
times = [float(step.attrib["timestep"]) for step in steps]
if len(times) < 2 or any(b <= a for a, b in zip(times, times[1:])):
    parser.error("Expected increasing output times in tissue.pvd.")
for step in steps:
    path = pvd.parent / step.attrib["file"]
    if not path.is_file():
        parser.error(f"Missing tissue output {path}")

# ParaView can draw a curve from an earlier run even if its clock differs.
for name, key in [("flow/vessel_probes.csv", "time_s"), ("tissue/wall_exchange.csv", "time")]:
    with (root / name).open(newline="") as stream:
        samples = [float(row[key]) for row in csv.DictReader(stream)]
    if len(samples) != len(times) or not all(map(isclose, times, samples)):
        parser.error(f"{name} and tissue.pvd must cover the same output times.")

state = Path(__file__).resolve().with_name("cylinder.pvsm")
LoadState(str(state), data_directory=str(root), restrict_to_data_directory=True)
layout, = GetLayouts().values()
scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()
if list(GetTimeKeeper().TimestepValues) != times:
    parser.error("ParaView did not load the complete tissue series.")
args.frames.mkdir(parents=True)
SaveAnimation(
    str(args.frames.resolve() / "frame.png"),
    layout,
    ImageResolution=[1600, 900],
    FrameWindow=[0, len(times) - 1],
)
