# Coral integration

[Coral](https://github.com/2listic/coral) is the graph
editor and application interface for coral-cpp workflows. ImmersX supplies coral-cpp
plugins; it does not include the coral-cpp runtime or the platform itself.

The three projects have separate roles:

- [coral-cpp](https://github.com/2listic/coral-cpp) provides the graph runtime, command
  line executable, plugin ABI, and CMake package.
- [ImmersX](https://github.com/luca-heltai/immersx) provides the numerical
  problems and the `coral_backend_immersx_*` plugins.
- [Coral Visualizer](https://github.com/2listic/coral-visualizer) displays the
  output files produced by a graph. It is not needed to build or run a plugin.

## Build and install coral-cpp

Install coral-cpp before configuring ImmersX. The checkout must include
the coral-cpp `entt` submodule:

```bash
git clone --recurse-submodules https://github.com/2listic/coral-cpp.git coral
cd coral
git checkout installable-plugin-sdk
cd /path/to/immersx
base64 -d .github/coral/coral-api.patch.gz.b64 | gzip -d | \
  git -C /path/to/coral apply
```

The remote `installable-plugin-sdk` branch currently predates the registry API
used by ImmersX. Omit the patch step after coral-cpp publishes that API on the
branch. Use a shared coral-cpp core. The plugin and the coral-cpp executable must use
that same core library because the core owns the coral-cpp runtime type registry. The following
build installs both configurations side by side:

```bash
cmake -S . -B build -G "Ninja Multi-Config" \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local/coral" \
  -DCORAL_BUILD_BACKEND_DEALII=OFF \
  -DCORAL_BUILD_SHARED_CORE=ON \
  -DCORAL_BUILD_TESTS=OFF \
  -DCORAL_INSTALL=ON
cmake --build build --config Debug
cmake --build build --config Release
cmake --install build --config Debug
cmake --install build --config Release
```

This installs the coral-cpp CMake package at:

```text
$HOME/.local/coral/lib/cmake/coral
```

If the installable package changes have been merged into the coral-cpp branch you
are using, the explicit `git checkout installable-plugin-sdk` step is not
needed. Keep the recursive submodule checkout and the shared-core options.

## Build an ImmersX plugin for coral-cpp

Configure ImmersX with the installed coral-cpp package. A `DebugRelease` build is
useful when both coral-cpp configurations are installed:

```bash
cd /path/to/immersx
cmake -S . -B build-coral -G Ninja \
  -DCMAKE_BUILD_TYPE=DebugRelease \
  -Dcoral_DIR="$HOME/.local/coral/lib/cmake/coral" \
  -DIMMERSX_BUILD_CORAL_PLUGINS=ON \
  -DIMMERSX_ENABLE_CORAL_GRAPH_TESTS=ON \
  -DENABLE_GOOGLE_TESTING=OFF \
  -DENABLE_DEAL_II_APP_TESTING=OFF
cmake --build build-coral -j
```

CMake must report:

```text
ImmersX Coral plugins enabled
```

The build creates one plugin for each ambient dimension. In a `DebugRelease`
build, the normal names are Release and the `_debug` names are Debug:

```text
build-coral/coral/libcoral_backend_immersx_1.so
build-coral/coral/libcoral_backend_immersx_2.so
build-coral/coral/libcoral_backend_immersx_3.so
build-coral/coral/libcoral_backend_immersx_1_debug.so
build-coral/coral/libcoral_backend_immersx_2_debug.so
build-coral/coral/libcoral_backend_immersx_3_debug.so
```

The extension is `.dylib` on macOS. For a single-configuration Debug or
Release build, only the matching set is created. The plugin targets link to
both the ImmersX library and `coral::core`; do not link a plugin to a different
coral-cpp build.

To install the plugin and its graph examples:

```bash
cmake --install build-coral --prefix "$HOME/.local/immersx-coral"
```

The installed plugin directory is:

```text
$HOME/.local/immersx-coral/lib/immersx/coral
```

The installed graph and parameter files are under:

```text
$HOME/.local/immersx-coral/share/immersx/coral/examples
```

## Run a coral-cpp workflow

The checked-in examples exercise complete ImmersX workflows. They include
Poisson, weak-term Poisson, static elasticity, fixed-step and IDA
elastodynamics, coupled Poisson, coupled Poisson/elasticity, fiber-reinforced
elastodynamics, and ReducedPoisson.

Run the registry check first:

```bash
ctest --test-dir build-coral -R '^ImmersX\.Coral\.Registry' \
  --output-on-failure
```

Run the complete graph collection with:

```bash
ctest --test-dir build-coral -R '^ImmersX\.Coral\.' \
  --output-on-failure
```

To run a graph directly, use a working directory containing both the JSON graph
and its parameter file. For example, after installing ImmersX:

```bash
cd "$HOME/.local/immersx-coral/share/immersx/coral/examples"
export CORAL_LIBRARY_DIR="$HOME/.local/coral/lib/Debug"
export PLUGIN="$HOME/.local/immersx-coral/lib/immersx/coral/libcoral_backend_immersx_2_debug.so"

LD_LIBRARY_PATH="$CORAL_LIBRARY_DIR:$HOME/.local/immersx-coral/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  "$HOME/.local/coral/bin/Debug/coral-cpp" \
  -p "$PLUGIN" run poisson_2d.json --graph poisson_2d.dot
```

On macOS, use `DYLD_LIBRARY_PATH` instead of `LD_LIBRARY_PATH`. The graph
parameter file is resolved relative to the working directory, and its output
is written below the configured output directory. The graph's MPI block should
be run with the MPI implementation used by deal.II and coral-cpp.

## Use the plugin in Coral

The platform needs three paths for a local coral-cpp workflow:

1. the coral-cpp executable, such as `$HOME/.local/coral/bin/Debug/coral-cpp`;
2. the ImmersX plugin, such as
   `$HOME/.local/immersx-coral/lib/immersx/coral/libcoral_backend_immersx_2_debug.so`;
3. the working directory containing the graph and parameter files.

Use the platform's local coral-cpp execution mode with those paths. The platform
loads the plugin to obtain its registry, then sends the selected graph to the
coral-cpp executable. The same plugin path can be inspected independently with the
`coral-cpp register` command shown above.

The platform repository documents its local and container workflows here:

- [Run coral-cpp locally](https://github.com/2listic/coral/blob/main/docs/run-coral-local.md)
- [Run coral-cpp in Docker](https://github.com/2listic/coral/blob/main/docs/run-coral-docker.md)

After a graph writes VTK output, open the result with
[Coral Visualizer](https://github.com/2listic/coral-visualizer). Coral
Visualizer consumes graph output; it does not replace the coral-cpp executable or
the ImmersX plugin.

For the ImmersX-side CMake and registry details, see the
[coral-cpp backend how-to](../how-to/coral-backend).
