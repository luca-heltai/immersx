"""Export animation frames from the Biot tutorial's ParaView state."""

import argparse
from pathlib import Path

from paraview.simple import GetAnimationScene, GetLayouts, GetSources, LoadState
from paraview.simple import SaveAnimation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_directory", type=Path, help="directory with both PVD series")
    parser.add_argument("frames_directory", type=Path, help="new directory for PNG frames")
    args = parser.parse_args()

    state = Path(__file__).with_name("anisotropic_injection.pvsm").resolve()
    data_directory = args.data_directory.resolve()
    LoadState(str(state), data_directory=str(data_directory), restrict_to_data_directory=True)
    readers = {name: proxy for (name, _), proxy in GetSources().items()}
    times = list(readers["anisotropic.pvd"].TimestepValues)
    if not times or times != list(readers["isotropic.pvd"].TimestepValues):
        parser.error("The anisotropic and isotropic PVD series must have the same times.")

    layout, = GetLayouts().values()
    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    args.frames_directory.mkdir(parents=True)
    SaveAnimation(
        str(args.frames_directory / "frame.png"),
        layout,
        ImageResolution=[1120, 520],
        FrameWindow=[0, len(times) - 1],
    )


if __name__ == "__main__":
    main()
