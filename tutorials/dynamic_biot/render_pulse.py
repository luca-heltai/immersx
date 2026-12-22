"""Export the dynamic Biot pulse from the saved ParaView state."""

import argparse
from pathlib import Path

from paraview.simple import GetAnimationScene, GetLayouts, GetTimeKeeper
from paraview.simple import LoadState, SaveAnimation

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("data", type=Path, help="directory containing pulse.pvd and its VTUs")
parser.add_argument("frames", type=Path, help="new directory for the PNG frames")
args = parser.parse_args()

state = Path(__file__).resolve().with_name("pulse.pvsm")
LoadState(str(state), data_directory=str(args.data.resolve()), restrict_to_data_directory=True)
layout, = GetLayouts().values()
scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()
times = list(GetTimeKeeper().TimestepValues)
if len(times) < 2:
    parser.error("The pulse needs a PVD series with at least two states.")
args.frames.mkdir(parents=True)
SaveAnimation(
    str(args.frames.resolve() / "frame.png"),
    layout,
    ImageResolution=[1120, 520],
    FrameWindow=[0, len(times) - 1],
)
