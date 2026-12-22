# MetricFlowX and elastodynamics

The `metric_flow_x_elastodynamics` application composes a 1D-in-3D
MetricFlowX flow Problem and a 3D elastodynamics Problem. The default
time integrator is IDA.
The runnable example uses one parameter file:

```text
tutorials/metric_flow_x_elastodynamics/two_way.prm.in
```

The [one-vessel manufactured solution](metric-flow-x-elastodynamics-mms)
provides a piecewise manufactured target in a cube, with forcing for all five
residual rows, volume supplied by the inlet, and measured field errors.

MetricFlowX must provide the same build configuration as ImmersX.
DebugRelease requires a dual-variant package exporting
`MetricFlowX::metric_flow_x_Debug` and
`MetricFlowX::metric_flow_x_Release`. ImmersX links each library and its
tests to the matching concrete target, keeping the deal.II variants separate.
Older packages exporting only `MetricFlowX::metric_flow_x` remain supported
in compatible single-variant builds; incompatible packages are disabled.
For a Debug-only installation, configure a separate Debug build:

```bash
cmake -S . -B build-metric-debug -DCMAKE_BUILD_TYPE=Debug \
  -DMetricFlowX_DIR="$HOME/dualistic/installations/lib/cmake/MetricFlowX"
cmake --build build-metric-debug -j2
ctest --test-dir build-metric-debug -R MetricFlowX --output-on-failure
```

The configure output must report `MetricFlowX support enabled`. CTest checks
the standalone residual and Jacobians against the native matrices and runs the
nonzero-inflow coupled example in serial and on two MPI ranks, using degree
two to check automatic multiplier selection. Coupled cases write to separate
build-tree output directories.

The coupled application can assign vessel cells to the owners of the solid
cells containing their centers:

```text
subsection MetricFlowX coupling
  set Embedded partitioning policy = immersed
end
```

The default value, `default`, retains ordinary Domain partitioning. With
`immersed`, the solid mesh is built first and supplies the ownership policy
when the flow Domain is finalized. The multiplier and imported vessel data
are then initialized on that final mesh. This policy improves proximity to
the solid; its load balance follows the solid partition and vessel locations.
It can leave ranks without vessels and does not guarantee connected vessel
subdomains. Vessel cell centers must lie inside the solid mesh.

With
[MetricFlowX PR #82](https://github.com/luca-heltai/metric-flow-x/pull/82),
both policies keep each RCR capacitor pressure on the rank owning its
terminal cell. MetricFlowX represents that pressure as component 4 of its
hp finite element: `FE_DGQ(0)` on capacitive terminal cells and `FE_Nothing`
elsewhere. Area, velocity, traces and capacitor pressures share the native
`DoFHandler` numbering; the adapter uses that numbering directly and retains
MetricFlowX's relevant indices for distant terminal links. There is no
separate FE-to-state conversion. Observable evaluation and weak-term
linearization select each cell's active element and local DoF count.
Imported reference areas and multiplier fields keep their own FE spaces.

Use a MetricFlowX version containing PR #82's hp representation. The earlier
rank-local layout with manually appended capacitor indices is no longer
supported by this adapter.

MetricFlowX and ImmersX must also use the same linear algebra backend. When
deal.II provides Trilinos, configure MetricFlowX with
`-DMETRIC_FLOW_X_BACKEND=Trilinos` for this application.

The inflow starts with $Q(0)=Q'(0)=0$, matching the initially resting solid
and zero initial acceleration. Displacement compatibility also imposes
conditions on the initial velocity and acceleration; a nonzero initial
inflow derivative is incompatible with these zero initial data.

After configuring and building with MetricFlowX and deal.II SUNDIALS enabled,
run the generated build-tree input:

```bash
build/metric_flow_x_elastodynamics_debug \
  build/tutorials/metric_flow_x_elastodynamics/two_way.prm
```

Both the standalone `metric_flow_x` application and this coupled application
use MetricFlowX's native IDA section for time bounds, output cadence, solver
controls, and tolerance ramps:

```text
subsection MetricFlowSystem<1, 3>
  subsection IDA parameters
    set Initial time = 0
    set Final time = 0.02
    set Time interval between each output = 0.01
    subsection Running parameters
      set Initial step size = 0.001
      set Maximum order of BDF = 2
    end
    subsection Error control
      set Absolute error tolerance = 1e-6
      set Relative error tolerance = 1e-5
    end
  end
end
```

`Initial step size` controls the adaptive integrator's first step.
`Time interval between each output` controls the shared flow, solid, and
multiplier output callbacks. MetricFlowX's separate `Output time interval`
entry is an optional flow-file throttle; its default zero writes at every
shared callback.

To switch either `metric_flow_x` or `metric_flow_x_elastodynamics` to
`ThetaMethodAdapter`, add this section to the input.

```text
subsection MetricFlowSystem<1, 3>
  subsection Fixed step
    set Use theta method = true
    set Strategy = trapezoidal
    set Policy = number_of_steps
    set Number of time steps = 40
    set Linear relative tolerance = 1e-10
    set Linear absolute tolerance = 0
  end
end
```

With the time interval above, 40 steps give $\Delta t=0.0005$. Use
`Strategy = backward_euler` for first-order integration. Alternatively,
`Policy = fixed` uses `Time step` and shortens the last step as needed.
The interval and output period still come from `IDA parameters`.
The fixed-step solve reuses the configured linear solver and evaluates
all coupled equations at the new endpoint. IDA's BDF order, error weights
and adaptive step controls apply only to IDA.

For each Newton correction $J\delta=b$, the iterative solver uses
$\max(\text{atol},\text{rtol}\,\|b\|_2)$ with the two linear tolerances
shown above. These defaults keep the target proportional to small loads.
A positive absolute tolerance sets a floor. Keep it below the residual
you need to resolve. IDA's relative Krylov cap does not apply to theta steps.

Crank–Nicolson needs a consistent initial derivative. If the norm of the
initial residual exceeds `Initial residual tolerance` (default $10^{-10}$),
the adapter takes one backward Euler step before switching to the
trapezoidal rule. During Newton iteration the solver halves a correction
until both cell and trace areas are positive. The step fails if this
requires a factor below `Minimum Newton damping` (default $10^{-8}$) or
more than `Maximum Newton iterations` corrections (default 12).
Newton stops when the residual norm falls below the larger of
`Newton absolute tolerance` (default $10^{-10}$ for flow) and
`Newton relative tolerance` (default $10^{-10}$) times the first
residual norm of the step. The norm mixes pressure and flow equations. If you rescale the model, check the mass balance in the
CSV and adjust the absolute tolerance under `Fixed step` as needed.
A failed step stops the simulation. Reduce the fixed step if necessary.
Output uses accepted step endpoints, including the final time. Align the
step length with the output period to sample at the requested times.

Migrate older ImmersX inputs by moving `/IDA/` or
`/MetricFlowSystem<1, 3>/IDA/` into this section. Move the entries from
`Time interval` into the same section and rename `Output time interval` to
`Time interval between each output`. Move the old `MetricFlowX coupled solver`
selection to `IDA parameters/Linear solver/Type` (`iterative`, `umfpack`, or
`mumps`). The solid shares the same time interval
and IDA configuration. The IDA controls also include initial-condition
correction, nonlinear and linear solver options, and the startup tolerance ramp.

`IDA parameters/Linear solver` also holds the stopping criteria of the linear
solves that the IDA adapter runs inside each Newton iteration. The values
below are the defaults:

```text
subsection MetricFlowSystem<1, 3>
  subsection IDA parameters
    subsection Linear solver
      set Type = iterative
      set Linear tolerance factor = 0.05
      subsection Krylov
        set Maximum iterations = 5000
        set Relative tolerance = 1e-8
      end
      subsection Schur complement
        set Maximum iterations = 1000
        set Relative tolerance = 1e-9
      end
      subsection Second-order block
        set Maximum iterations = 1000
        set Relative tolerance = 0.01
      end
      subsection MUMPS
        set Maximum corrections = 3
        set Maximum Krylov corrections = 8
        set Relative tolerance = 1e-8
      end
    end
  end
end
```

The outer FGMRES stops when the residual is below the smaller of the
tolerance IDA requests and `Krylov/Relative tolerance` times the norm of the
right-hand side. IDA's own request follows from `Linear tolerance factor`,
`Nonlinear solver/Convergence coefficient` and the error weights. The log line
`IDAAdapter: FGMRES converged in ...` prints both values, so it shows which
one is active. `Schur complement` and `Second-order block` control the inner
solves of the preconditioner. `MUMPS` sets the residual check after each
direct backsolve; UMFPACK runs no check.

Set `MetricFlowSystem<1, 3>/IDA parameters/Print nonlinear diagnostics = true`
to diagnose initialization or integration failures. The default is false.
Each residual trial reports the unscaled residual L2 and maximum norms and
state range for each named semantic field, including counts of nonfinite
entries. These residual rows have different physical units; their raw norms
are not a common convergence measure. A native flow state remains one semantic
field, containing its area, velocity and capacitor-pressure components.
Each linear solve reports the Newton correction's WRMS per field and over the
whole state using the actual current IDA error weights. These are corrections
before IDA's line search, not the accepted step. MUMPS also reports each
field's final linear defect and RHS norm, and logs the correction before a
failed residual check can throw. These reuse the existing refinement defect;
no extra Jacobian action is evaluated. Expert solves outside an initialized
IDA instance report that WRMS weights are unavailable. Recoverable callback reasons
include the originating rank, and a final summary prints IDA's native
backtrack, residual and nonlinear iteration counters even after a solve fails.
The original exception is logged and rethrown, so an inner solver failure is
kept distinct from a secondary error message printed by IDA.
Trial ranges describe evaluated states; candidates rejected internally by
IDA's inequality constraints need not trigger a residual callback.
This option adds vector reductions and a temporary weight vector; it does not
assemble extra residuals or matrices, change tolerances, or alter convergence
tests. Disable it for performance measurements.

Set `Linear solver/Type = mumps-blr-fgmres` to run outer FGMRES on the full
coupled Jacobian. For compatible second-order pairs, the preconditioner uses
the same kinematic condensation as the direct solver: the global kinematic
mass is solved exactly, MUMPS BLR factors only the reduced sparse matrix, and
the displacement/velocity pair is reconstructed. Its immutable mass factors
are reused while the global matrix entries remain identical. If no compatible
pair exists, or a reduced factor has fewer unknowns than MPI ranks, BLR
factors the full matrix as before. No dense Schur complement
or cache of cell-local matrices is created. The condensed preconditioner is
forward-only; a transpose request is explicitly unsupported, rather than
applying an incorrect transpose of the elimination maps.
IDA reuses that factorization for the linear solves associated with the current
Jacobian and rebuilds it when IDA requests a new Jacobian. Configure
`Linear solver/MUMPS BLR/Tolerance` for the BLR truncation threshold,
`Memory limit MB per rank` for MUMPS's per-rank limit (zero means unlimited),
and `Output details` to enable MUMPS diagnostics. This mode requires MUMPS and
the Trilinos vector backend; the normal block preconditioner setting must remain
`automatic`. It provides an approximate inverse, so FGMRES still controls the
physical solve residual. The reduced or full BLR factorization is not reused across changed
Jacobians.

`MetricFlowX coupling/MUMPS workspace relaxation` sets the extra workspace percentage
for both the exact MUMPS solver and the BLR preconditioner. Without an explicit
override, each retains the native MUMPS default. This is allocation headroom,
not a memory limit; the BLR per-rank working-memory limit remains under
`Linear solver/MUMPS BLR/Memory limit MB per rank`.

For exact `Linear solver/Type = mumps` factorizations, `Linear solver/MUMPS
scaling = iterative-8` selects MUMPS iterative row/column scaling (ICNTL(8)=8), the more rigorous and more expensive variant.
The default `automatic` leaves MUMPS's scaling selection unchanged. This
setting does not affect the BLR FGMRES path, which already enables scaling
before truncating its frontal matrices.

For exact `Linear solver/Type = mumps` factorizations,
`Linear solver/MUMPS pivot threshold` overrides MUMPS `CNTL(1)`, the relative
threshold for numerical pivoting. The default `-1` preserves MUMPS's native
choice; values in `[0,1]` set an explicit threshold. A value of zero disables
numerical pivoting and can fail on a zero pivot; larger values may improve
stability at the cost of additional fill. This setting does not affect the BLR
FGMRES path. Explicit values require a deal.II version exposing
`SparseDirectMUMPS::get_cntl()`; otherwise the application reports an error.

The wall relation is imposed weakly. With (A) the flow area, (A_0) its
reference area, (u) the solid displacement, (n) the radial direction and
(lambda) the pressure-jump multiplier, the lifted kinematic row represents

```text
integral_Gamma (u - (sqrt(A/pi) - sqrt(A0/pi))*n) dot (mu*n) dGamma = 0.
```

The application supplies native external pressure

```text
p_external = -lambda.
```

Native assembly includes volume, face, boundary, and junction contributions.
The solid receives the positive multiplier traction in momentum. All coupling
terms appear together in the application.

The application imports `a0` from the VTK mesh already configured for
MetricFlowX. It represents `a0` as a frozen `FE_DGQ(0)` Observable, so adjacent
cells can keep different reference areas. The same Observable defines both
the radial increment and the lift thickness. The multiplier has an independent
scalar `FiniteElementSpace<1,3>` on the centerline triangulation. Its default
`auto` selection follows the parsed MetricFlowX area degree. The application
checks that the local scalar FE basis matches. One time integrator advances both Problems,
and output includes flow, solid, and multiplier fields.

The solid can also be read from a mesh file, including a tetrahedral one:
set `Grid generator` in `subsection Elastodynamics/Domain` to the file name
and `Triangulation type = fullydistributed`, and use `Grid scale` when the
mesh and the VTK network use different length units. At startup the
application prints the solid boundary ids and the number of vessel cells with
a vertex outside the solid mesh. This only checks centreline vertices: the
lifted wall points lie one radius away from the centreline, so a count of zero
does not guarantee that the lifted wall is inside the solid. Lifted points
outside the solid stop the assembly with "Some lifted integration points lie
outside the background mesh".

The solid output directory also contains `energies.csv`, with one row per
accepted output time. `elastic_and_robin_energy_J` is
$\tfrac12 u^T K(t)u$, including the elastic strain and Robin spring energy.
`applied_load_work_J` is $u^T f(t)$ for the prescribed body, Neumann and Robin
loads. Both quantities use the raw physical operators and have units of joules;
they do not include kinetic energy, immersed pressure work or Dirichlet
reaction work.
