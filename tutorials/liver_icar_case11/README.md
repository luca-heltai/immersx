# Coupled IRCAD11 liver simulation

This tutorial records the coupled liver setup for 3D-IRCADb-01 case 11. It follows the structure of the [IRCAD12 solver pilot](liver-icar-coupled), but uses case 11 assets and records their current limits. Case 11 is not a calibrated patient model. The vessel network is an anatomically seeded, model-grown approximation; it is not a complete segmented vascular tree.

## Inputs and provenance

Download the [case11 reproducibility snapshot](https://github.com/luca-heltai/immersx/releases/download/liver-h-scaled-2026-11-10/ircad-case11-reproducibility-2026-11-11-v2.zip) linked from [issue #393](https://github.com/luca-heltai/immersx/issues/393). It contains scripts, parameter files, manifests, audit reports and the two figures below; it does **not** contain the original or derived anatomical meshes, native network binaries or run outputs. Keep the ZIP SHA256 (`3c45d3088ee3648fcfc6cda10c84827fe186c6b0e1c9df3e87b4444570cd6461`), provenance and IRCAD attribution with the extracted files.

The reproducibility snapshot's `download_case11.py` retrieves all 11 original VTKs and checks their CRC/SHA256. Preparation converts their coordinates from millimetres to metres, extracts the case-specific anatomy, builds the modeled arterial feeder, meshes the liver and grows the dense network. The command sequence and required VMTK/VTK/Gmsh environments are recorded in issue #393. The parameter templates in `data/liver_icar_case11/` expect the verified and prepared files under `assets/`:

```text
assets/
  meshes/small.msh
  meshes/medium.msh
  network/manifest
  network/part-*.txt
```

The current coupled inputs include one physical HA/PV/HV archive. Both supplied profiles load that same archive and discretize it on different tissue meshes. Thus they do not yet implement the intended three-network refinement study. The small mesh has 4,804 tetrahedra and the medium mesh has 71,272 tetrahedra. The planned fine mesh has 1,052,000 tetrahedra, but its independently grown vascular archive is not complete. Do not use the IRCAD12 networks as substitutes.

The parameter templates are relocatable equivalents of the supplied small and medium profiles. Set the input asset root and output root in a private copy if they are not at the paths expanded by the build. The `tiny` profile reuses the small mesh and network with P1 solid elements. It is a setup/debug profile, not a validated 100k-DoF case.

![Case 11 vascular growth before and after](https://github.com/luca-heltai/immersx/releases/download/liver-h-scaled-2026-11-10/ircad-case11-dense-before-after.png)

![Case 11 liver volume and section](https://github.com/luca-heltai/immersx/releases/download/liver-h-scaled-2026-11-10/ircad-case11-dense-volume-section.png)

Download and verify the snapshot, then prepare the anatomy with the environments recorded in issue #393:

```sh
curl -L \
  https://github.com/luca-heltai/immersx/releases/download/liver-h-scaled-2026-11-10/ircad-case11-reproducibility-2026-11-11-v2.zip \
  -o ircad-case11-reproducibility.zip
echo '3c45d3088ee3648fcfc6cda10c84827fe186c6b0e1c9df3e87b4444570cd6461  ircad-case11-reproducibility.zip' | sha256sum -c -
mkdir case11-repro
unzip ircad-case11-reproducibility.zip -d case11-repro
cd case11-repro
python3 download_case11.py
/path/to/vmtk/python prepare_case11.py inputs --mesh-archive MESHES_VTK.zip --with-portal
/path/to/vtk-numpy/python create_arterial_feeder.py
/path/to/vtk/python select_growth_leaves.py
/path/to/gmsh-vtk/python generate_meshes.py
```

Run the accepted coarse growth and the independent audits as recorded in the snapshot:

```sh
/path/to/build/liver_vascular generate-dense-no-geometry-distinct.prm
python3 check_topology_hydraulics.py inputs generation-dense-4804-no-geometry-distinct \
  --triplets 4804 --separation .004 --portal-separation .003 \
  --portal-flow-fraction .69576933619234205 --viscosity .00371
python3 check_coverage.py generation-dense-4804-no-geometry-distinct
python3 prepare_parameters.py
```

Place the prepared `meshes/` and `network/` under the `assets/` layout above, or edit a private parameter copy to point to their actual paths. Current boundary inputs come from the generated Z-Anatomy CSVs described below; the snapshot's legacy `inputs/inlet_ha.csv` is no longer read. The build expands `@TEST_DATA_DIR@` and `@TEST_OUTPUT_DIR@` in the checked-in `.prm.in` templates.

## Anatomy and model assumptions

The source VTK coordinates are millimetres; the preparation step scales them by `.001` to metres. Eleven source VTKs are checksum-verified. VMTK found no usable intrahepatic arterial points in this case (1,247 extracted points on 105 lines, zero inside the liver). With explicit authorization, the pipeline adds a modeled 15 mm arterial feeder with 2.2 mm radius. Case 11's selected image-extracted trees contain 888 hepatic venous nodes and 301 portal nodes; other disconnected components are excluded and recorded in the provenance report.

The accepted dense graph has 4,804 HA/PV/HV terminal triplets and 30,011 physical segments. It was grown with geometric admissibility disabled; topology, archive import and hydraulic checks pass, but geometric containment is not certified. The report finds 197 portal and 271 venous terminal locations outside the background volume. The independent whole-cell `2H` distance certificate covers all coarse background cells, but measures proximity rather than containment or perfusion. Do not describe the graph as a validated anatomical vasculature.

| Background | Target edge length | Tetrahedra | Volume |
| --- | ---: | ---: | ---: |
| small | 12 mm | 4,804 | 1.37208 L |
| medium | 4.5 mm | 71,272 | 1.38616 L |
| large | 1.8 mm | 1,052,000 | 1.38826 L |

The historical small and medium profiles used a hydraulic reference flow of `2e-9 m^3/s` (0.12 mL/min), with portal fraction 0.6957693362. These are demonstrative model values, not patient calibration, and are not the inlet conditions for the full MOX/systemic v3 runs below. Their legacy arterial input was rescaled from the MOX tutorial signal to this target. Current parameter templates use the unscaled Z-Anatomy vessel traces. Mechanical material properties and exterior Robin support are also modeling assumptions.

The effective lift scale is the local reference radius `sqrt(A0/pi)`, derived from the archived physical radii and taper and frozen in time. Although the parameter template contains `MetricFlowX vessel wall lift/Thickness = .001`, the application explicitly passes that local radius to `lift`; the configured 1 mm value does not define the effective lift thickness for this coupled case.

## Build and prepare a run

Build the coupled executable against compatible deal.II, MetricFlowX, SUNDIALS and MPI installations. The MetricFlowX dependency must include the corrections recorded in [PR #87](https://github.com/luca-heltai/metric-flow-x/pull/87).

```bash
cmake -S . -B /absolute/path/to/build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DENABLE_COUPLED_PROBLEMS=OFF \
  -DMetricFlowX_DIR=/absolute/path/to/metric-flow-x/lib/cmake/MetricFlowX
cmake --build /absolute/path/to/build --target metric_flow_x_elastodynamics -j 4
```

Copy the downloaded bundle to the build-tree data location expected by the templates, or edit their `@TEST_DATA_DIR@` paths in a private parameter copy. Keep outputs outside the source tree. To inspect the effective input before launching the solver:

```bash
mpirun -np 16 /absolute/path/to/build/apps/metric_flow_x_elastodynamics \
  /absolute/path/to/build/data/liver_icar_case11/small.prm
```

Choose a fresh output directory in the parameter file for each run. The supplied small and medium profiles are legacy demonstrations with deliberately permissive tolerances from the case11 campaign: IDA absolute tolerance `1e-1`, relative tolerance `1`, an initial absolute and relative tolerance factor of `1e8` ramped down by 7.4 s, and loose component tolerances for area, velocity, displacement and wall pressure. These settings let the solver return output for diagnosis; they do not give accurate trajectories. The earlier small and medium runs completed with return code 0, but they reused the same network and are not physically validated. The full-v3 configurations use different input and solver settings, described below.

## Saved microvascular resistance controls

Both coupled applications (`metric_flow_x_elastodynamics` and
`metric_flow_x_elastostatic`) accept the following optional setting:

```text
subsection MetricFlowX coupling
  subsection Archived network
    set Triplet arm resistance factors = 1, 1, 1
  end
end
```

The entries multiply the saved three-arm compartment resistances in
**arterial, portal, venous** order. This differs from the arterial, venous,
portal order of the wall material lists. Each factor and each resulting arm
must be finite and strictly positive, and all MPI ranks must supply the same
factors. The default preserves the saved resistances exactly.

The application applies these factors to temporary native coefficients on each
setup. It retains the archive, radii, topology, terminal identities, two-terminal
beds, root reservoir resistances and any boundary capacitances. Reusing the same
loaded archive therefore does not accumulate scaling. Resistance factors are an
explicit model configuration: they do not automatically follow the inlet flow,
change wall compliance, or establish physiological calibration. Record chosen
values and their pressure/flow targets with the run parameters; no final factors
are prescribed by this tutorial.

## Profiles and solver settings

| Profile | Tissue mesh | Solid / flow FE | Linear solver | Evidence and limits |
| --- | ---: | --- | --- | --- |
| `tiny` | small, 4,804 cells | P1 / DG2 | MUMPS | Setup/debug profile only; not a validated 100k-DoF run |
| `small` | small, 4,804 cells | P2 / DG2 | MUMPS | Completed in the campaign with very loose tolerances; not physically validated |
| `small-blr-diagnostic` | small, 4,804 cells | P2 / DG2 | MUMPS-BLR-FGMRES | Historical 16-rank run from an isolated pre-merge source snapshot; reached 7.27 s over 0.07 s, not a full beat or current-path validation |
| `medium` | medium, 71,272 cells | P2 / DG2 | Iterative | Legacy template: replicated-flow inverse limit 2,048 and materialized Schur limit 512; no validated case11 transient |
| `fine` | 1,052,000 cells | P2 / DG2 | Iterative | Network generation remains incomplete; not runnable as a matched case |

The `small` profile uses direct MUMPS. The historical `small-blr-diagnostic` run used MUMPS with block low-rank compression and FGMRES, 16 MPI ranks, an FGMRES limit of 100 iterations and workspace relaxation 20,000. Its isolated source snapshot predates the merged coupled IDA support in [PR #416](https://github.com/luca-heltai/immersx/pull/416). Current `master` exposes `mumps-blr-fgmres` under `/MetricFlowSystem<1, 3>/IDA parameters/Linear solver/Type`. Leave `Block preconditioner` at `automatic`; this solver supplies its own full-system preconditioner. It requires deal.II configured with MUMPS and the Trilinos vector backend. The old short run does not validate the merged implementation or establish a solver choice for the medium case. The `medium` profile uses an iterative solver, limits the replicated flow inverse to 2,048 DoFs and materializes the Schur operator only up to 512 DoFs. All profiles preserve the large tolerance ramp from the campaign; do not interpret process completion as physical validation. The checked-in parameter templates reproduce the supplied small and medium settings. The BLR-FGMRES overlay is recorded in issue #393's run artifacts.

The coupled case11 profiles explicitly select `Interior transmission = flux`.
MetricFlowX defaults to `state`; in the generated-network reproducer in
[issue #481](https://github.com/luca-heltai/immersx/issues/481), changing only
this setting to `flux` stopped the growing terminal circulation while keeping
HLL unchanged. This result is specific to that reproducer and does not validate
a complete case11 trajectory.

## Z-Anatomy boundary inputs

All checked-in IRCAD11 profiles now read the signed flow at proper hepatic
artery vessel 94 and static pressure at cranial IVC vessel 7298 (vertex 6810)
from the [Z-Anatomy liver release](https://github.com/luca-heltai/immersx/releases/tag/z-anatomy-liver-v1).
CMake generates both CSVs under `<build>/data/liver_systemic/normal_pressure/`.
The common deck includes `<build>/data/liver_systemic/normal_pressure.prm`;
the default run interval stays 7.2–8 s. Neither trace is rescaled or clipped.
The time-dependent caval pressure replaces the old constant reservoir; the
portal reservoir remains 8 mmHg. Wall reference pressures and saved network
resistances are unchanged model parameters.

The severe traces are generated under
`<build>/data/liver_systemic/severe_hypertension/`. To select them, include
`<build>/data/liver_systemic/severe_hypertension.prm` after the generated case
deck in a private parameter file. Select an IDA interval within 0–11.636 s;
the last recorded beat spans 10.9090909091–11.636 s. For a full-history run,
start at zero and adapt the tolerance-ramp times to that interval. The
normotensive history has 801 samples and the severe history 1,165. The source
hashes and attribution are in [input provenance](https://github.com/luca-heltai/immersx/blob/master/data/liver_systemic/README.md).
The archived results below used the earlier terminal sums and have not been
recomputed with the new boundary conditions.

Signed MOX aortic-valve flow drives the
[Z-Anatomy systemic circulation](https://luca-heltai.github.io/metric-flow-x/tutorials/z_anatomy_systemic.html).
Its geometry derives from [Z-Anatomy](https://github.com/Z-Anatomy/Models-of-human-anatomy/blob/44ccea2c004249e4c62f160c5d2eb88eb31d5f88/License.txt)
(CC BY-SA 4.0), itself derived from
[BodyParts3D](https://dbarchive.biosciencedbc.jp/en/bodyparts3d/download.html)
(The Database Center for Life Science, CC BY-SA 2.1 Japan). The IRCAD11 organ
anatomy retains its own provenance.

## Historical full MOX/systemic v3 configuration

The full-data comparison uses the paired MOX/systemic v3 input series rather than
one representative beat: the normal series contains 801 samples over 10 beats
from 0 to 8 s; the hypertensive series contains 1,165 samples over 16 beats
from 0 to 11.636 s. The inlet combines systemic hepatic-artery terminals 900, 901,
and 903–908; cystic terminal 902 is excluded. Across the supplied traces, the
normal hepatic-artery flow has a mean/peak of 329.81/778.41 mL/min and the
hypertensive flow has a mean/peak of 325.73/731.67 mL/min. Trapezoidal time
means of the per-sample, flow-weighted hepatic-artery pressure-reference
traces are 8.6967 and 11.7753 kPa (8.70 and 11.78 kPa rounded to two decimals),
respectively. The measured IVC pressure series spans 624–630 Pa. Final-beat
MOX pARSYS mean pressures are 86.23 mmHg for normal and
104.85 mmHg for hypertension. The portal boundary is
fixed at 1,066.57909932 Pa (8 mmHg) because no portal-pressure trace is
available. These input summaries and the configuration rationale are recorded
in the [iCard11 campaign setup](https://github.com/luca-heltai/immersx/issues/446#issuecomment-6967602659).

Both cases reuse the pre-generated medium tissue mesh (71,272 tetrahedra) and
the existing archived HA/PV/HV network. The grid and network topology are not
regenerated or geometrically filtered for these runs. The normal case uses the
pressure-budget-0.5 radius/resistance candidate. The hypertensive case retains
that mesh and topology and applies an arterial triplet-arm resistance factor
of `1.3983994344579869`, derived from ORG11; portal and venous factors remain
1. This is a resistance sensitivity candidate, not a fitted patient model,
and it does not change wall compliance.

The configured flow boundaries use RCR outlets, a venous pressure trace from
the measured IVC series, and the fixed portal pressure above. Blood density is
1,060 kg/m³ and viscosity is 0.00371 Pa·s. The vessel wall uses the
square-root tube law; the arterial, venous, and portal Young's moduli are
400 kPa and their wall-thickness ratios are 0.1. Their archived reference
pressures are 10,064.536060 Pa, 629.597396 Pa, and 1,066.579099 Pa in that
order; the root resistance is 100,000. The P2 tissue solid uses density
1,060 kg/m³, Lamé parameters `mu = 2,013.422819 Pa` and
`lambda = 98,657.718121 Pa`, viscosity `eta = 4.2`, zero Rayleigh damping,
and Robin coefficient 100,000. Initial displacement, initial velocity, and
body force are zero. These values document the configured model. Flow,
conservation, and solver-convergence results are reported with the runs.

Both full-data jobs use 32 MPI ranks, P2 solid and DG2 flow elements,
HLL-HDG flux, `Interior transmission = flux`, and second-order BDF time
integration. Both use direct MUMPS, a true relative residual target of
`1e-8`, and a `Cj setup difference factor` of 0.25. Normal uses pivot
threshold `1.0`, iterative-8 scaling, up to eight direct corrections, up to
64 Krylov corrections, and a per-rank MUMPS memory cap of 49,152 MiB.
Hypertension uses the default pivot/scaling settings, up to three direct and
32 Krylov corrections, and a per-rank memory cap of 28,672 MiB. Its MUMPS
workspace relaxation is 3,000%; the normal run uses 1,000%.
Although both parameter files retain `Block preconditioner = automatic`, these
direct-solver runs do not use an iterative block or BLR preconditioner. The
steady KINSOL initialization allows at most five nonlinear iterations between
Jacobian setups. These runs use direct MUMPS, not the experimental
MUMPS-BLR-FGMRES path.

Both runs use the Debug/Release installation built from ImmersX master
`ebf7c8ef9764fef50544cb5980d17b201fbe4218`, including MUMPS pivot control
from [PR #537](https://github.com/luca-heltai/immersx/pull/537) and
assembled-global-matrix reuse from
[PR #538](https://github.com/luca-heltai/immersx/pull/538). They use
MetricFlowX main `5f347e7335ec8e2bbf5fbfe72915b0c57c6d8487` and deal.II
9.9.0-pre. The current `installations-gpu/current` prefix has since been
updated to ImmersX master
`ef177be3f2738e6c332f4f8a23e79aa1564b2f7d`, including merged
[PR #539](https://github.com/luca-heltai/immersx/pull/539). That change skips
two unused homogeneous matrices in the coupled path; the already-running
simulations retain their original executable and inputs.

The first hypertensive retry stopped at 11.472727 s with MUMPS
`INFOG(1)=-20` and `INFOG(2)=220653460`, indicating that its internal MPI
receive buffer was too small. The current retry raises the workspace
relaxation from 1,000% to 3,000% and the per-rank memory limit from 24,576 to
28,672 MiB.

The coupled adapter retains assembled global matrices for fixed wall operators
and their scaled forms/transposes across Jacobian snapshots. The exterior
multiplier mass term follows the same fixed-geometry reuse contract. No local
element matrices are cached. PR #428 added this fixed-operator reuse and
avoided extra pressure-transpose materialization; candidate-state pressure
derivatives still use current values. PR #530 marks each freshly assembled
nonlinear global matrix immutable for its own retained Jacobian snapshot,
avoiding a second full sparse copy while still rebuilding nonlinear values at
the next candidate state. Time-dependent body force and prescribed-flow data
are evaluated at the candidate time; state-dependent flow/wall Jacobian
values are rebuilt at IDA setup points while global sparsity patterns are
reused. Direct block materialization writes into its destination to avoid
keeping a second large sparse sum alive. PR #531 keeps the best finite
solution by true MUMPS residual and fixes the Jx-b sign used during refinement.

Solver comparison and its current limitations are recorded in the
[iCard11 campaign results](https://github.com/luca-heltai/immersx/issues/446#issuecomment-6967602659).

The IDA error-control tolerances are absolute `1e-7` and relative `1e-4`; the
initial absolute and relative factors are both 1,000, with algebraic variables
protected during the ramp and the ramp also applied to solid fields. Normal
holds the relaxed factors through 4.4 s and ramps to native tolerances by
5.6 s over one 0.8 s cycle, leaving the final three 0.8 s cycles at native
tolerances. Hypertension holds them through 9.090909 s and reaches native
tolerances at 9.454545 s, leaving the final three 0.727273 s cycles at native
tolerances. Both runs write flow output every 0.018181818 s. The final
single-cycle windows are 7.2–8.0 s and 10.909091–11.636 s, respectively.


## Historical full v3 run results

The earlier #531 hypertensive full-history baseline completed from 0 to
11.636 s with 32 MPI ranks. IDA accepted 4,316 steps, set up the Jacobian 313
times, and performed 10,944 linear solves. Its final-time relative mass
imbalance was `8.21e-5`; the maximum over its final three cycles was
`2.83e-4`. The largest reported MUMPS workspace was 24,347 MiB per rank, below
the 24,576 MiB limit, and wall-clock time was about 21.6 hours.

The current-code normal full-history rerun completed from 0 to 8 s with
32 MPI ranks and 441 synchronized output frames. Its replay history contains
all 441 output times. Over the final three native-tolerance cycles (5.6-8.0 s,
133 samples), the maximum absolute relative mass imbalance was `2.6306e-4`
at 7.963636 s; it was `2.5193e-5` at the final time. Wall-clock time was
26 h 17 min. A separate first-factorization comparison took 86 s on 32 ranks
versus 120 s on 64, so the campaign uses 32 ranks.

The current-code hypertensive full-history rerun completed from 0 to 11.636 s
with 641 synchronized flow, pressure-jump, and solid output frames. Its replay
history contains all 641 output times, and the run exited with code 0. IDA
accepted 4,357 steps, set up the Jacobian 322 times, and performed 10,948
linear solves. Over the final three native-tolerance cycles (9.454545–11.636 s,
121 samples), the maximum absolute relative mass imbalance was `2.8335e-4` at
9.454545 s; the final value was `3.0422e-5`. The maximum absolute dimensional
imbalance was `2.8116e-9 m^3/s`. The run used 32 MPI ranks and completed in 18 h
31 min. Direct MUMPS used up to 3 direct and 32 Krylov corrections, relative
target `1e-8`, ICNTL(14)=3,000%, and a 28,672 MiB/rank memory limit. The earlier
attempt with 1,000% workspace and 24,576 MiB/rank failed near 11.472727 s with
`INFOG(1)=-20` and `INFOG(2)=220653460`; raising the workspace let this rerun
finish. Both runs write the complete coupling-field history needed by replay
in addition to the VTK snapshots.

The final-cycle-only analysis archive is available on shared scratch at
`/scratch/lheltai/archive/codes/ircad11-v3-final-cycles-imm538-20261202.tar.gz`
(SHA256 `980127200a9ef6ec9b4feb212952bd4dcc256ecd54b0489b881c8577da763f6d`).
It contains normal frames 396–440 (45 samples, 7.2–8.0 s) and hypertensive
frames 600–640 (41 samples, 10.909091–11.636 s), with referenced VTK pieces,
filtered time series, and replay snapshots. The 11.636 s endpoint is clipped
to the input horizon; the package manifest records this offset from the nominal
cycle endpoint. The tar contains 11,744 entries, and its sidecar validates
11,637 files.

Each run sets a distinct `MetricFlowX coupling/Flow history directory` under
its output root. This directory stores the full coupling history used by the
replay application; preserve it intact when replay is required. Replay history
is separate from the VTK snapshots and from the optional IDA step-history CSV.
The final-cycle analysis package can be smaller than the complete run output,
but it is not a substitute for the full replay-history directory.

The case11 exploratory campaign also produced runs that completed with return code 0 under fixed steps and very loose tolerances. That exit status only confirms that the executable finished. It does not establish physical validity. In particular, runs that disable geometric constraints or accept non-finite/negative physical states must not be presented as successful simulations.

## Vascular refinement and target sizes

The intended tutorial targets are approximately 100k, 1M and 10M coupled DoFs, with three separately grown HA/PV/HV networks matched to the small, medium and fine tissue meshes. The available archive does not yet meet that contract: the supplied small and medium profiles share one network, and the fine generation has not produced a complete archive. Therefore this page does not claim those three target sizes or a network-refinement result. Once each role-specific archive is complete, update each profile's `Archived network/Directory` to its own archive and record the measured coupled DoFs and vessel-interval to background-cell ratios.

The small and medium tissue meshes are independent Gmsh remeshes, so their discrete domains differ slightly. Report their actual volumes and mesh statistics with any comparison. Retain all per-run parameter files, `run.json`, logs, output VTK files and network manifests together so the solver choice and network identity remain auditable.

## Interpretation

This is a reproducibility guide for the current case11 inputs and solver experiments. It does not assert convergence, physiological calibration, geometric admissibility of the dense network, or a completed 100k/1M/10M comparison. For anatomy preparation and the separate vascular growth workflow, see [Vascularize a liver](liver-vascularization).
