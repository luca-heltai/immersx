# coral-cpp backend

ImmersX can build optional plugins for coral-cpp, the C++ graph runtime used by the Coral platform.

## Configure and build

Start with the [shared Coral v1 SDK](../dealiiX-platform/index.md).
Build the plugin and the host against the same core. The plugin requires
explicit operation IDs, ordinary result ports and native graph validation.

```bash
cmake -S . -B build-coral \
  -DCMAKE_BUILD_TYPE=Debug \
  -Dcoral_DIR="$HOME/.local/coral/lib/cmake/coral" \
  -DIMMERSX_BUILD_CORAL_PLUGINS=ON
cmake --build build-coral -j
```

The option defaults to `ON`, but plugin targets are created only when CMake
finds a compatible shared `coral::core` target. To build the ordinary ImmersX
library without the coral-cpp plugins, use:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Debug \
  -DIMMERSX_BUILD_CORAL_PLUGINS=OFF
```

`DebugRelease` requires both Debug and Release configurations from coral-cpp. If
the package exposes only one configuration, CMake disables the coral-cpp plugins
and prints a warning instead of mixing ABI variants.

## Plugins and dimensions

The build produces one plugin for each ambient dimension:

```text
build-coral/coral/libcoral_backend_immersx_1_debug.so
build-coral/coral/libcoral_backend_immersx_2_debug.so
build-coral/coral/libcoral_backend_immersx_3_debug.so
```

Each plugin registers only intrinsic dimensions valid for its ambient space:

| plugin | registered `(dim, spacedim)` pairs |
|---|---|
| 1D | `(1,1)` |
| 2D | `(1,2)`, `(2,2)` |
| 3D | `(1,3)`, `(2,3)`, `(3,3)` |

The current stable problem names are `ImmersX::Poisson<dim,spacedim>`,
`ImmersX::ElasticStatic<dim,spacedim>`, and
`ImmersX::Elastodynamics<dim,spacedim>`. Their parameter objects and lifecycle
operations are registered under the same dimension-qualified naming scheme.

## Run a native class

For a complete simulation, start with `coral/examples/dynamic_biot_2d.json`
and `dynamic_biot_2d.prm`. Run the following in a writable copy of the
example directory. Set `CORAL` to the absolute path of the coral-cpp
executable and `PLUGIN` to the 2D module from the same build.

```bash
"$CORAL" -p "$PLUGIN" validate dynamic_biot_2d.json
"$CORAL" -p "$PLUGIN" run dynamic_biot_2d.json
```

The graph follows the C++ application directly.

1. Connect the string `/Dynamic Biot/` to the `subsection` input of
   `ImmersX::DynamicBiotParameters<2>`.
2. Connect its `result` and the file name to
   `ImmersX::initialize_parameters<1>`. The number in angle brackets counts
   live parameter objects, independently of mesh dimension.
3. Connect the initialized `parameter_1` output to `parameters` on
   `ImmersX::DynamicBiotProblem<2>`. The edge orders parsing before
   construction and keeps the concrete parameter object available.
4. Connect the constructor's `result` to `problem` on
   `ImmersX::DynamicBiotProblem<2>::run`. The two-step example writes
   `output/biot_0.vtu` and `output/biot_balances.csv`. The balance table
   contains the initial state and both accepted times.

Each operation calls C++ in the loaded module. The plugin owns the MPI
session. Run all collective calls in the same order on every rank. Use
a fresh output directory for each independent simulation.

### Find the right family

The list below uses names relative to `ImmersX::` unless stated otherwise.
Query the loaded plugin for the full keys and port types. A parameter
constructor with a fixed section has no `subsection` input.

| Family | Available variants and entry points |
|---|---|
| Poisson and solids | `Poisson`, `ElasticStatic`, `Elastodynamics`, `ElasticityFreqProblem` and `FiberReinforcedElasticityFreq` for every pair in the dimension table. Use `run` for a complete solve. |
| Immersed problems | `PoissonProblem`, `ElasticityProblem` and `ElasticityExplicit` for (2,2), (2,3) and (3,3). The two elasticity drivers share `ElasticityProblemParameters`. |
| Full-dimensional problems | `StaticBiotProblem`, `DynamicBiotProblem`, `NavierStokesSolver` and `LiftedElasticity` in 2D and 3D. Use `initialize` on dynamic Biot before attaching a time adapter. |
| Reduced Poisson | With VTK, use `ReducedPoisson<dim,spacedim,reduced_dim,cross_dim>`. For each ambient dimension 2 or 3 the last two indices can be (0,dim) for every intrinsic dimension, or (1,2) for the full-dimensional problem. |
| Lifted Poisson | In 3D connect `LiftedPoissonParameters` to `run_lifted_poisson` or build the weak form from the primitive example. |
| Coupling | Use `VesselElasticityProblem<3,3>` for tissue stepping, the coupled Poisson graph for two scalar spaces, and the coupled Poisson–elasticity and fiber examples for the packaged workflows. |
| Vascularization | In 3D use `Vascularization::ApplicationParameters` and `Vascularization::run`. Pass the result to `valid` or `effective_terminal_count`. `Vascularization::FittedVesselMesh` is a parameter object with a `run` method and requires one rank. With VTK, `Vascularization::LiverVascular` takes the native file path directly and resolves relative paths against it before `run`. |
| MetricFlowX | The 3D plugin with MetricFlowX and SUNDIALS exposes `MetricFlowX::BloodFlowSystem<1,3>`, `initialize_params`, `setup` and the two time adapters. `MetricFlowXElastostaticReplay` supports a complete `run` or `setup`, `solve_step`, `output_step` and diagnostics. |

Use a dedicated graph for replay. Its native `setup` clears the global
deal.II parameter registry to read the flow checkpoint. Finish reading all
configuration before invoking it. Call either `run` or the individual steps
on an instance. A mutex serializes registry access but cannot restore a
cleared registry. For vascular network generation use absolute paths or
paths relative to the working directory. The native CLI's argument parsing
and path rewriting are outside the graph.

### Compose a solver with an adapter

Use `theta_biot_2d.json` and `theta_biot_2d.prm` to control the integration
separately. The graph exposes the pore pressure as a distributed vector.

1. Declare the Biot, time interval and fixed-step objects. Pass them together
   to `initialize_parameters<3>`. Set a positive step count for the
   `number_of_steps` policy. To expose additional tolerances, insert
   `FixedStepParameters::offer_theta_method` before initialization.
2. Construct and initialize the problem. Connect the other two initialized
   objects to `ThetaMethodAdapter::create`.
3. Connect them through `ThetaMethodAdapter::add_dynamic_biot<2>` with
   a unique field prefix. Keep the returned field handle. Chain the
   pass-through `adapter` output through every additional contributor
   before allocating any state.
4. Call `make_state` twice on the final adapter, once for the state and
   once for its derivative. The contributor's `::initialize` node fills
   its own blocks. Chain both mutable outputs through each initializer.
5. Connect the final state and derivative to `solve` with cycle zero.
   Use the returned `state` and the original field handle with
   `::pore_pressure`, `::total_pressure`, `::velocity` or `::displacement`.
   Always use the same execution for a handle and its state.

The linear adapter supports Poisson and static elasticity. With SUNDIALS,
`kinsol_poisson_2d.json` reuses `poisson_2d.prm` to solve Poisson through
`KINSOLAdapter`, extract the solution, apply it to the native problem and
write the output. KINSOL uses a single state. IDA and Theta take both a
state and a derivative for elastodynamics, flow and dynamic Biot. IDA uses
adaptive time integration and has no cycle input. See `ida_biot_2d.json`
and `ida_biot_2d.prm` for the same pressure extraction with IDA.
The IDA solve node releases its internal work vectors on the executing
worker before returning. State and rate remain available to downstream
nodes. Calling solve again starts a fresh integration.

Native applications may
also install callbacks for output or boundary updates. Add those operations
explicitly when the graph needs the corresponding behavior.

## Declare a solver operation

Start with the public C++ signatures used by the application. In
`coral/include/immersx/coral/poisson.h`, `register_poisson_types` first
registers the parameter type. It then declares the solver constructor
and each member in the order below. Here `Problem` is the concrete
`ImmersX::PoissonSolver<dim, spacedim>` specialization.

```cpp
const auto name = operation_id("Poisson", dim, spacedim);
register_parameter_type<Parameters>(
  operation_id("PoissonParameters", dim, spacedim), "Poisson parameters");
coral::register_constructor<Problem, const Parameters &>(name)
  .input("parameters", "Parameters")
  .display_name("Poisson")
  .description("Create the Poisson problem from initialized parameters.")
  .output("result", "Poisson")
  .category("ImmersX/Poisson");
coral::register_method(name + "::make_grid", &Problem::make_grid)
  .receiver("problem", "Problem")
  .display_name("Create mesh")
  .description("Generate the configured mesh.")
  .category("ImmersX/Poisson");
```

The constructor's `result` owns the solver. Connect it to `problem` on
`make_grid` and forward that method's `problem` output to `setup_fe`.
Each mutable receiver forwards the same solver. A const method reads it
without introducing another solver output. Select overloaded C++ members
with an explicit member pointer cast, as in `output_results`.

For a new free function, pass the stable operation ID and callable to
`coral::register_function`, then name each parameter with `.input()` in
source order. Set `.output()` only to customize a return value. Use
`.metadata()` to share descriptions across generated specializations.
After rebuilding, inspect the registry in every supported dimension and
validate the native example before composing an MCP workflow.

## Discover operations and connect ports

Use the SDK executable with the plugin for the desired ambient dimension.
For a Debug installation on Linux, run these commands from the ImmersX root.

```bash
export CORAL="$HOME/.local/coral/bin/Debug/coral-cpp"
export PLUGIN="$PWD/build-coral/coral/libcoral_backend_immersx_2_debug.so"
export LD_LIBRARY_PATH="$HOME/.local/coral/lib/Debug${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
"$CORAL" -p "$PLUGIN" register --registry-path /tmp/immersx-2d.json
"$CORAL" -p "$PLUGIN" validate coral/examples/coupled_poisson_2d.json
```

On macOS, set `DYLD_LIBRARY_PATH` in place of `LD_LIBRARY_PATH`. Validation
checks the graph against the loaded registry without running a simulation.

A node instance stores the exact registry key in `type`. For example,
`ImmersX::gradient<2,2,Scalar>` and `ImmersX::test_gradient<2,2,Scalar>`
belong to the same `Gradient` operation family. The first takes a field,
the second a test expression. The key identifies one overload independently
of compiler spelling and human-readable labels. A workflow written against
the signature-based API must be rebuilt with the new keys and ports.

A port ID is local to one operation. Read the ordered inputs and outputs
from the chosen plugin. In the native registry these are indices into
`arguments`. In a native workflow edge, `source_output` and `target_input`
are zero-based positions within the respective lists. This example prints
the mapping used by the coupled Poisson graph.

```python
import json

with open("/tmp/immersx-2d.json") as stream:
    registry = json.load(stream)
node = registry["ImmersX::add_poisson<2,2>"]
for side in ("inputs", "outputs"):
    for ordinal, index in enumerate(node[side]):
        port = node["arguments"][index]
        print(side, ordinal, port["port_id"], port["type"])
```

| Side | Ordinal | Port ID | Meaning |
|---|---|---|---|
| Input | 0 | `adapter` | Linear execution to extend |
| Input | 1 | `problem` | Assembled Poisson problem |
| Input | 2 | `prefix` | Problem name in the composition |
| Output | 0 | `result` | Problem handle for `ImmersX::solution_field<2,2>` |
| Output | 1 | `adapter` | Updated execution for the next operation |

Constructors and functions expose ordinary `result` ports. A mutable
reference reappears under its input ID as a pass-through output. For example,
`ImmersX::generate_domain<2,2>` mutates the domain in place and has just one
output, `domain`. Wire that output to the finite element space constructor
to enforce the order. The domain, field and solver stay in the backend.

For a Coral MCP workflow, configure the local plugin, use `search_nodes`
to find a family and `describe_node` to read the selected overload. Pass
the exact type ID to `add_workflow_node` and use the declared port IDs with
`connect_workflow_ports`. Let the tools generate the editor signatures.
Run `validate_workflow` against the target plugin before submitting. Public
Coral workflows and the native CLI examples use different file formats.

To check the MCP connection without assembling a finite element system,
add two `double` nodes with values `21` and `23` in the same execution
stage as `ImmersX::assert_finite_below`. Connect their `result` ports to
`value` and `limit`, respectively. Submit the validated workflow with
`submit_workflow` and check for `succeeded` in `inspect_workflow_run`.
This operation has no outputs. It fails if the value is nonfinite or
is greater than or equal to the bound.

## Poisson graph

The checked-in graph and parameter file are installed below
`share/immersx/coral/examples`:

```text
poisson_2d.json
poisson_2d.prm
```

The graph makes the mutable lifecycle explicit:

```text
parameters -> initialize -> Poisson -> make_grid -> setup_fe
                                      -> setup_system -> assemble -> solve -> output
```

The edges between mutating operations are required. coral-cpp may execute
independent nodes concurrently, so a graph must pass the object through each
mutation when the order matters.

The plugin initialization block enables MPI. Run the graph with the same MPI
launcher and runtime library used by the deal.II installation, for example:

```bash
cd /path/to/installed/examples
mpirun -np 1 env \
  LD_LIBRARY_PATH="$HOME/.local/coral/lib/Debug:/path/to/immersx/lib" \
  THREADS=1 \
  "$HOME/.local/coral/bin/Debug/coral-cpp" \
  -p /path/to/immersx/lib/immersx/coral/libcoral_backend_immersx_2_debug.so \
  run poisson_2d.json --graph poisson_2d.dot
```

The parameter file path is resolved by coral-cpp from the process working
directory. Therefore the example command is run from the directory containing
the installed graph and parameter file. Output remains controlled by the
parameter file.

The parameter registry and its current subsection are shared by all
`dealii::ParameterAcceptor` instances in a process. Two independent
constructors can therefore interfere even when the file names or section
names differ. The plugin gives each constructor and each initialization
operation the same named mutex.

```cpp
coral::register_constructor<Parameters, const std::string &>(type_name)
  .input("subsection")
  .mutex(parameter_acceptor_mutex);
```

Use `register_parameter_type<Parameters>(type_name, label)` for new parameter types. For a node that
constructs acceptors internally or calls initialization itself, add
`.mutex(parameter_acceptor_mutex)` to its registration. This also covers
the constructors that load a file directly for coupled Poisson–elasticity,
reduced Poisson, IDA elastodynamics and fiber reinforcement.

Connect all required parameter objects to the same initialization node.
The edges ensure construction precedes parsing. The mutex only prevents
overlapping calls in one process. It cannot order MPI collectives, isolate
different parameter sets, or coordinate files shared by separate jobs.
Keep distinct working directories for concurrent runs.

If an `Initialize parameters` node refers to a parameter file that does not
exist, the plugin creates its parent directories, declares all connected
`ParameterAcceptor` objects, and writes a documented `ParameterHandler` file
using `DefaultStyle`. Rank zero performs the write and the other ranks wait
before parsing it. The graph then parses the generated file and continues in
the same execution with the default values. An existing file is still parsed
normally, so invalid or unreadable files remain errors. A subsequent
Coral run can detect the persistent file and stage it in its run
directory.

The same pass-through lifecycle is used by the checked-in static-elasticity
and standalone-elastodynamics graphs:

```text
elastic_static_2d.json       elastic_static_2d.prm
elastodynamics_2d.json       elastodynamics_2d.prm
```

They use the 2D plugin and expose the parameter bundle, problem construction,
and ordered mutating operations as separate nodes.

When deal.II has SUNDIALS support, the 2D plugin also provides an IDA-backed
execution seam:

```text
ida_elastodynamics_2d.json       ida_elastodynamics_2d.prm
```

`ImmersX::IDAElastodynamics<2,2>` keeps IDA state initialization, accepted
state handoff, and output callbacks inside the binding. The graph exposes only
`run`, finiteness, and current-time nodes.

The 2D and 3D fiber examples are also installed. Their graph exposes the
composition explicitly:

```text
FiberReinforcedElastodynamicsGraph
        |
        +--> matrix Problem ------+
        |                         |
        +--> embedded fiber ------+--> velocity-continuity Interaction
        |                                               |
        +--> Fiber execution adapter -------------------+
                                                        |
                                                       IDA
```

The four accessors on `FiberReinforcedElastodynamicsGraph` each take one
`graph` input and return an initialized component on `result`. The matrix
problem, embedded problem, velocity interaction and execution adapter are
output-only types. Connect them directly to their consumers. The execution
adapter owns the IDA state and accepted-state output; when SUNDIALS is not
available, it uses the existing fixed-step fallback. The driver remains the
native owner of the physical assembly and writes matrix, fiber, and multiplier
outputs under the configured output directory.

The 2D plugin also exposes the bulk/embedded Poisson workflow through generic
Problem, finite-element-space, Constraint, and LinearAdapter nodes. Its example
is:

```text
coupled_poisson_2d.json
coupled_poisson_2d.prm
```

The graph constructs two existing `PoissonSolver` Problems, creates the
multiplier finite-element space on the embedded mesh, adds both Problems and a
continuity Constraint to one `LinearAdapter`, transfers the solved fields back
to the Problems, writes bulk, embedded, and multiplier output, and checks the
composed residual. The old standalone `ImmersX::CoupledPoisson<2>` façade is
not part of the 2D registry.

## Primitive scalar solve

The 2D plugin also exposes the lower-level generic path. The checked-in example
`poisson_primitives_2d.json` creates an owning `Domain`, creates an owning
`FiniteElementSpace` directly from that domain, selects boundary conditions for
a field, registers the constrained field as an algebraic execution field, and adds
the weak term

```cpp
weak_term(gradient(u), gradient(test(u)))
```

to one `LinearAdapter`. The same path is available directly in C++:

```cpp
Domain<2> domain(domain_parameters);
domain.make_grid();
FiniteElementSpace<2> space(domain.triangulation(), space_parameters);
BoundaryConditions<2> boundary_conditions(space);
dealii::Functions::ConstantFunction<2> boundary_value(1.0);
boundary_conditions.add_dirichlet(0, boundary_value);
boundary_conditions.update(0.);

const auto unregistered = space.view().field("u");
const auto registration =
  adapter.add(algebraic_field(unregistered), "solution");
const auto u = registration.fields();
adapter.add_preconditioner(
  u.id(), [](const auto &matrix, const auto &reinit_vector) {
    return make_amg_preconditioner(matrix, reinit_vector);
  });
adapter.add(weak_term(gradient(u), gradient(test(u))), "laplace");

auto state = adapter.make_state();
adapter.solve(state);
```

The coral-cpp expression binding follows the same compositional grammar as the
C++ API:

```text
Field -> Test -> FE operation
Field -> FE operation
FE expression + test-side FE expression -> Weak term
```

For the Poisson primitive graph, the variational path is therefore:

```text
Field -> Gradient
Field -> Test -> Gradient
Gradient + Test Gradient -> Weak term
```

The coral-cpp primitive `Register algebraic field` registers the same AMG local
preconditioner automatically. This makes the default `automatic` linear
adapter policy usable for the checked-in graph.

`Test`, `Value`, `Gradient`, `Divergence`, `Symmetric gradient`, and `Curl`
are operation families registered for the supported scalar/vector overloads.
Use the exact overload key and follow the declared port types to choose
compatible trial and test expressions. `Weak term` consumes those expression
outputs directly.

Boundary conditions follow the same explicit data-flow style:

```text
Field -> Boundary conditions -> Dirichlet boundary condition
Constant function + boundary id + Boundary conditions
    -> Dirichlet boundary condition
Boundary conditions + Field -> Apply boundary conditions -> Field
```

`Boundary conditions` creates the persistent condition set associated with a
field. `Constant function` is a reusable boundary-function node, and
`Dirichlet boundary condition` returns an updated condition set. `Apply boundary
conditions` evaluates that set and passes the constrained field to subsequent
execution nodes. Boundary-function nodes are owned by the condition set, so the
graph does not depend on the lifetime of a temporary C++ function object. The
specialized `Set constant Dirichlet boundary condition` node has been removed;
there is no compatibility alias for it.

The three concrete function sources converge on the same handle:

```cpp
using FunctionHandle =
  std::shared_ptr<const dealii::Function<spacedim>>;
```

coral-cpp transports that handle in `ImmersX::Function<spacedim>`, whose
`value` member has type `FunctionHandle`. In addition to `Constant function`,
the `Parsed function` operation has two variants:

- `Expression` accepts exactly `const std::string &expression` and constructs
  a scalar `dealii::FunctionParser<spacedim>` with
  `default_variable_names() + ",t"`. It supplies the constants string
  `E=<value>,PI=<value>` using `dealii::numbers::E`, `dealii::numbers::PI`, and
  `std::numeric_limits<double>::max_digits10` precision.
- `Parameterized` uses the existing
  `ImmersX::ModulatedParsedFunction<spacedim>`. The concrete object is a
  `ParameterAcceptor` derived type, so it can be connected to the generic
  `Initialize parameters` operation before it is converted to the common
  function handle. Its parameters are `Function constants`, `Function
  expression`, `Variable names`, `Modulation frequency`, and `Phase shift`.

Boundary conditions and known terms consume the same function handle.
For example, `ImmersX::parsed_term<2,2>` combines the handle with a scalar
test expression. Use `ImmersX::add_known_term<2,2,Scalar>` to attach the
result to the linear execution.

The boundary helper rebuilds hanging-node and Dirichlet constraints on the
owning space. For an inhomogeneous boundary, the linear weak-term assembly
includes the corresponding affine contribution in the residual. Output uses
the generic `OutputHandler` and the semantic field name; the example writes
`output/solution.pvd`.

The 3D plugin provides the corresponding Poisson-to-elasticity example:

```text
coupled_poisson_elasticity_3d.json
coupled_poisson_elasticity_3d.prm
```

`ImmersX::CoupledPoissonElasticity<3>` uses the existing `value`, scaled
`TensorProductLift`, `normal`, `weak_term`, and `LinearAdapter` components.
Its graph exposes the coupled residual, pressure-scale, and traction-balance
diagnostics after the native Poisson and elasticity outputs are written.

The 3D plugin also provides a point-backed ReducedPoisson example:

```text
reduced_poisson_3d.json       reduced_poisson_3d.prm
```

`ImmersX::ReducedPoissonWorkflow<3>` delegates to the existing
`ReducedPoisson<3,3,0,3>` implementation. The binding supplies one
representative point at `(0.5, 0.5, 0.5)`, so the installed graph does not
depend on a source-tree VTK point-cloud file. It exposes the reduced DoF count,
coupling-matrix norm, solution norms, and a finiteness check after `run`.

## Local co-refinement

The plugins expose `Co-refine domains` for every pair of positive intrinsic
dimensions up to the plugin's ambient dimension, including reversed space and
embedded roles. This operation calls `LocalCoRefinement<d1,d2,spacedim>::run()`;
it does not duplicate the refinement algorithm.

Use this graph order:

```text
Initialize parameters (both domains, refinement, FE space, adapter, output)
  |
  +-> Create domain (space) ----+
  +-> Create domain (embedded) -+-> Co-refine domains
  +-> refinement parameters ---+       |
                                       +-> result (report)
                                       +-> space -> Create finite element space
                                       +-> embedded
```

Connect `ImmersX::RefinementParameters<d2>` to the third input. Its constructor
accepts a subsection path, for example `/Co-refinement/`, so independent
co-refinement operations can use separate parameter groups. The default C++
constructor still uses `Local refinement parameters`.

The outputs of `ImmersX::co_refine<2,1,2>`, in order, are the
`ImmersX::LocalCoRefinementReport` (`result`, port 0), the updated owning
space handle (`space`, port 1) and the updated owning embedded handle
(`embedded`, port 2). Both domains are finalized before
any output becomes available. Do not insert `Generate domain` before this
operation: it finalizes the mesh too early. Do not reuse a finalized domain in
another co-refinement operation or attach application FE spaces before refinement.

Report operations expose the global intersecting-pair, lower-violation, and
upper-violation counts, and `Co-refinement satisfied` returns a Boolean.
Remaining violations are nonfatal. Connect the report to
`Require satisfied co-refinement` only when the graph should fail on remaining
violations. Neither satisfaction check proves geometric coverage: zero
intersecting pairs also satisfy the bounds.

The installed example consists of:

```text
local_co_refinement_2d.json
local_co_refinement_2d.prm
local_co_refinement_space_2d.vtk
local_co_refinement_embedded_2d.vtk
```

It uses `both` with bounds `0.5` and `2`, and unequal embedded segments that
require refinement of both meshes. Both final backends are
`fullydistributed`. After refinement, the graph reads the embedded
discontinuous `radius` field and uses the retained affine bulk `rhs` field in
the primitive Poisson solve. The explicit report check requires both size
bounds to hold. Run it from the installed examples directory with the same
coral-cpp command shown above, replacing `poisson_2d.json` with
`local_co_refinement_2d.json`. Use the same graph on every MPI rank and
`THREADS=1` for collective execution.

See [Local co-refinement](local-co-refinement.md) for bounds, level caps,
pre/post-refinement, and field-transfer semantics.

## Tests

When the coral-cpp executable target is available, CTest registers one registry
test for each plugin. These tests verify dimensions, exact operation
IDs, output-only types, result ports and mutable aliases. Run them with

```bash
ctest --test-dir build-coral -R 'ImmersX.Coral.Registry' \
  --output-on-failure
```

The numerical graph tests are opt-in because they need a working MPI runtime
in addition to the coral-cpp package:

```bash
cmake -S . -B build-coral \
  -DCMAKE_BUILD_TYPE=Debug \
  -Dcoral_DIR="$HOME/.local/coral/lib/cmake/coral" \
  -DIMMERSX_ENABLE_CORAL_GRAPH_TESTS=ON
ctest --test-dir build-coral -R 'ImmersX.Coral.Graph' \
  --output-on-failure
```

CTest runs the native Biot driver and the explicit Theta graph. With
SUNDIALS it also checks the Poisson output from KINSOL and extracts pore
pressure after an IDA solve. The 3D graphs check the mesh and diagnostic
files from `fitted_vessel_3d.json` and the synthetic liver summary when
the build includes VTK and the Gmsh API.
CTest validates the three editor examples directly. The
`ThreadedParameters2D` test uses four Coral workers in one process to
construct two Poisson parameter objects, read a single file and check both
output names in `threaded_parameters_used.prm`. The numerical tests use
one Coral worker and one deal.II thread per rank. They check the Graphviz
files and the configured native output
for Poisson, static elasticity, elastodynamics, both coupled workflows, fiber
reinforcement, and ReducedPoisson. The co-refinement graph runs with one rank
and, when an MPI launcher is available, two ranks.

The registry tests do not replace numerical application tests. Graph execution
also requires a working MPI runtime because the current distributed ImmersX
problems use `MPI_COMM_WORLD` during construction.
