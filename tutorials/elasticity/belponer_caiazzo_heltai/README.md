# Mixed-dimensional modeling of vascular tissues with reduced Lagrange multipliers

Camilla Belponer, Alfonso Caiazzo and Luca Heltai. This directory accompanies the IJNBME revision. Figure and table numbers below refer to that revision. All numerical figures and tables in this revision use the solver outputs in `results/`. The reruns comprise 355 two-dimensional solves and three independent loads on a 21-vessel cube. The parameter files use the Schur solver at ImmersX revision `d69cbdcd8a52007da87977e58cc314b8c092776e`.

## Build the solver

From the root of a full Git checkout containing this directory, set `DEAL_II_DIR` to a deal.II installation with MPI, p4est and Trilinos. Use a new build directory. The following commands export the pinned source, enable its existing serial multiplier writer, and build the release executable. The patch changes only the call to the output routine after the solve. Python 3.10 or later is required for the scripts, and the figures use NumPy, Matplotlib and meshio.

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

## Run the simulations and regenerate the figures

Continue in the shell used for the build. The two preparation commands create new directories; each case contains a complete input file and any geometry it needs. All published results, including the three cube loads, were computed with one MPI rank per solve. Independent cases can run concurrently in separate directories.

```sh
python3 "$paper/prepare.py" "$work/cases"
python3 "$paper/prepare.py" --cube "$work/cubes"
python3 "$paper/run.py" "$work/build/elasticity" "$work/cases"
python3 "$paper/run.py" "$work/build/elasticity" "$work/cubes"
python3 "$paper/collect.py" "$work/cases" "$work/cubes" "$work/results"
python3 "$paper/verify.py" "$work/cases" "$work/cubes"
python3 "$paper/figures.py" "$work/cases" "$work/results" "$work/figures"
```

To repeat one solve, append e.g. `--case modes-0.2-8` to the corresponding run command. This replaces the output for that case. The driver stops on a solver failure. The historical executable selects the 3D specialization from the name `case_3d.prm`.

| Paper result | Cases | Data and plotted quantity |
| --- | --- | --- |
| Fig. 1 and Table 2 | Geometry and loading definitions | No solve |
| Fig. 2 | `disk-global`, `disk-fixed_number` | Displacement errors on five global and six adaptive meshes, plus the sum of the two angular coefficients from `externalPressure.txt` |
| Fig. 3 | `modes-0.2-8` | Magnitude of the final displacement field in `solution_3.vtu`, shown on the reference mesh |
| Table 1 and Fig. 4 | `modes-{radius}-{N}` | Coefficients of the second inclusion in each of the 21 independently solved systems. Norms in `lambda.txt` are squared |
| Figs. 5–6 | `regular-*`, `one-per-cell-*`, `random-*-*` | Four signed, face-averaged normal components per specimen. Fig. 5 uses random replicate 01 at 25 inclusions |
| Figs. 7–8 | `core-{count}-{amplitude}` | Five square arrays, each evaluated at four expansions. The enlarged 133-vessel core has an initial wall-to-wall gap of 0.02 |
| Table 3 | `lateral-21-{c}-{u}` | Six face-averaged normal components for each of three independently solved load cases |

### Random specimens

For each of the 15 counts in `prepare.COUNTS`, we draw 20 independent specimens. For count `m` and replicate `j` from 1 to 20, Python's `random.Random` uses the integer seed `20261130 * 10000 + 100 * m + j`. Each candidate center has independent uniform coordinates in [−0.95, 0.95]. Reject it if its distance to any accepted center is less than 0.1. The radius is 0.05. Each generated `points.txt` records all accepted centers in insertion order, and `results/random.txt` gives the seed, replicate and four signed normal tractions. The plotted error bars are one sample standard deviation across specimens at each count.

### Three-dimensional loading

The grid has 32 by 32 by 64 hexahedra, 212355 displacement DoFs and 2100 multiplier DoFs. The 21 straight vessels have 50 axial sections apiece, 50 quadrature points per circle and two angular coefficients per section. On faces 0–3 the prescribed displacement is `(-sqrt(2)*c*x, -sqrt(2)*c*y, 0)`. Faces 4 and 5 have homogeneous natural traction. The nominal lateral shortening divided by the initial width is `sqrt(2)*c`. The mesh, essential constraints and solver tolerances are identical in the three runs. The two-rank configuration produced a nonfinite residual in testing; the reproduction commands above use one rank.

The raw 3D `forces.txt` header interleaves areas and tractions incorrectly. The numeric row gives the cycle, six face areas, then four entries (three traction components and a displacement integral) for each face. The collector checks the six areas and extracts the signed normal component on each coordinate face. The two end values measure traction recovered from the displacement gradient. Natural end conditions hold in the weak formulation.

### Verification

`collect.py` reads the convergence logs, multipliers and forces from completed solves. It writes one row per observed mesh, mode space, specimen or load to a new set of tables. `verify.py` compares every result with the shipped tables, including the random specimen identifiers. It checks the sum of the independent compression-only and expansion-only reactions against the combined reaction. The disk, modal and deterministic square cases also retain checks against the historical numerical references under `reference/`. The historical random and 3D tables are retained there for provenance. All published application statistics come from the new runs.

The calculations used the release build on macOS arm64 with deal.II 9.8.0-rc1 and Trilinos 16.1.0. `figures.py` writes seven PDFs and four CSV summaries, including the independent-load residual and the sample standard deviations. The displacement plot reads the solved VTU field. For all other plots the inputs are the tabulated observations and prepared coordinates.
