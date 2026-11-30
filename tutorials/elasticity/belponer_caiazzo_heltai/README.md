# Mixed-dimensional modeling of vascular tissues with reduced Lagrange multipliers

Camilla Belponer, Alfonso Caiazzo and Luca Heltai. This directory accompanies the IJNBME revision. Figure and table numbers below refer to that revision. The historical inputs use the parameter names and Schur solver in ImmersX revision `d69cbdcd8a52007da87977e58cc314b8c092776e`. The original output tables contain no executable identifier. The comparisons below report which results we obtained independently with that revision.

## Build the solver

From the root of a full Git checkout containing this directory, set `DEAL_II_DIR` to a deal.II installation with MPI, p4est and Trilinos. Use a new build directory. The following commands export the pinned source, enable its existing serial multiplier writer, and build the release executable. The patch changes only the call to the output routine after the solve. Python 3.10 or later is required for the scripts, and Matplotlib is required for the figures.

```sh
set -eu
paper="$PWD/tutorials/elasticity/belponer_caiazzo_heltai"
work="$(mktemp -d)"
mkdir "$work/source"
git archive d69cbdcd8a52007da87977e58cc314b8c092776e | tar -x -C "$work/source"
(cd "$work/source" && patch -p1 < "$paper/modal-output.patch")
cmake -S "$work/source" -B "$work/build" -DDEAL_II_DIR="$DEAL_II_DIR" \
  -DCMAKE_BUILD_TYPE=Release -DENABLE_GOOGLE_TESTING=OFF -DENABLE_DEAL_II_APP_TESTING=OFF
cmake --build "$work/build" --target elasticity -j 4
```

For a downloaded release archive, obtain the solver source separately with `git clone https://github.com/luca-heltai/immersx.git` and run `git -C /path/to/clone archive` in the command above. Keep `paper` pointing at this directory in the release. Record the two revision identifiers, deal.II and Trilinos versions, rank count, PRM and log when reporting a new run.

## Generate and run the two-dimensional problems

```sh
python3 "$paper/prepare.py" "$work/cases"
python3 "$paper/run.py" "$work/build/elasticity" "$work/cases"
python3 "$paper/verify.py" "$work/cases"
python3 "$paper/figures.py" "$work/cases" "$work/figures"
```

Each case has its own complete `case.prm` and any required `points.txt`. The existing `data/elasticity/input_data` directory supplies the historical coordinates. The generated inputs use local filenames, so individual case directories can be moved to another machine. Use a fresh directory with `prepare.py`. To repeat one case, add e.g. `--case modes-0.2-8` to the run command. Repeating a solve replaces its output files. The 2D workflow uses one MPI rank because the historical pressure and coefficient writers are serial. The driver stops on a solver failure. The verifier exits with an error on a missing result or numerical mismatch.

| Result | Inputs and observable | Coverage |
| --- | --- | --- |
| Fig. 1, Table 2 | Model schematic and specimen definitions | No finite element solve |
| Fig. 2 | `disk-global` and `disk-fixed_number`. Errors from `solve.log` and sum of the two multiplier components from `externalPressure.txt` | All five global and six adaptive meshes |
| Fig. 3 | `modes-0.2-*`. Open `solution.pvd` in ParaView and select the final displacement field | Solver fields available. Camera, warp settings and mode count of the original illustrative screenshot were not recorded |
| Table 1, Fig. 4 | `modes-{0.05,0.1,0.2}-{2,...,8}`. Read the second inclusion in `lambda.txt`. Each angular space has its own solve | All 21 solves, with coefficients, squared norms and solution norms |
| Figs. 5–6 | `regular-*`, `one-per-cell-*`, `random-example-*`, `random-figure-*`. Use signed face means from `forces.txt` | Twelve regular and one-per-cell layouts, one random run per count and two additional 40-vessel runs match archived reactions |
| Figs. 7–8, square | `core-{21,37,61,93,133}-{0.005,0.01,0.025,0.05}` | The first sixteen reactions reproduce the historical series. Four new solves use the enlarged 133-vessel core with initial wall gap 0.02 |
| Fig. 8, cube; Table 3 | `reference/fibers_static_xyz.txt` and `reference/test5_2_core_compression.txt` | Curves and load superposition from the original observations. The original 3D mesh and expanded boundary parameters remain unavailable |

The reference tables preserve the numbers printed by the authors' solvers. The disk comparison requires identical cell and displacement DoF counts and a relative tolerance of 0.0005 on errors and multiplier sums. The modal check compares every coefficient and squared norm with relative tolerance 0.00002 and absolute tolerance 0.000001. A near-zero coefficient inherits the stopping error of the full solution. All four signed normal components of each matched 2D reaction use relative tolerance 0.00002 and absolute tolerance 0.0000001. Tangential components in the historical postprocessor use the full displacement gradient. They do not enter these comparisons.

`figures.py` reads the archived observations and the prepared geometry files. It produces six quantitative or geometry PDFs, the modal shares and leading-coefficient changes, the sample means and standard deviations, and the three independent loads for each row of Table 3. It can be run immediately after `prepare.py`. Only `verify.py` compares independent solves with the reference tables.

For the random ensemble, `forces_random_all_01.txt` contains twenty rows for each of fifteen counts. The historical repository geometry at each count matches row 1 within that count. The archived files labelled `40_random_14_high` and `40_random_20_low` match rows 6 and 13, respectively, using all four signed normal components. The 25-vessel geometry used to illustrate random placement in Fig. 5 has no identified row in that ensemble. The remaining 283 sets of coordinates or equivalent generator state are needed to repeat those realizations. At 25 vessels the face-0 mean is 0.0618440 and the sample standard deviation is 0.0057261.

## Three-dimensional reconstruction

To investigate the archived 3D series, prepare the following inputs in a separate directory. The file name `case_3d.prm` selects the 3D specialization in the historical executable.

```sh
python3 "$paper/prepare.py" --cube "$work/cubes"
python3 "$paper/run.py" "$work/build/elasticity" "$work/cubes" \
  --case lateral-21-0.05-0.005 --ranks 2
```

The reconstruction uses a uniform grid of 32 by 32 by 64 hexahedra, Q1 displacements, 50 sections per vessel, 50 circumferential quadrature points, and modes 3 and 7 in the legacy numbering. The directory names give the boundary condition, number of vessels, nominal compression and wall expansion. The clamped series fixes all faces. The lateral series imposes the full displacement vector $( -\\sqrt{2} c x, -\\sqrt{2} c y, 0 )$ on faces 0–3, following the historical square loading convention, and homogeneous natural traction on faces 4 and 5. These are explicit choices for this reconstruction. The archived mesh image describes roughly two million displacement DoFs for 21 vessels, whereas this grid has 212355. The 133-vessel extrusion uses the corrected cross-section and the axial coordinates of the original 21-vessel file.

The 21-vessel combined reconstruction returned 0.333429 on face 0 with two MPI ranks. Table 3 gives 0.307920. Recover the original mesh/refinement sequence and per-face constraints before using these inputs to reproduce the historical 3D series. In the legacy 3D `forces.txt`, read the numeric row in writer order (cycle, six face areas, then four entries for each face in ID order: three traction components and the displacement integral). Its printed column header interleaves the areas incorrectly.

## Verification environment

The comparison used a release build on macOS arm64, deal.II 9.8.0-rc1 and Trilinos 16.1.0. All 73 prepared 2D cases completed. For the enlarged 133-vessel square the face-0 tractions at the four prescribed expansions were 0.209164, 0.418328, 1.04582 and 2.09164. Its 3D reaction has no historical reference. The two-rank 3D run above is a check of the reconstruction.
