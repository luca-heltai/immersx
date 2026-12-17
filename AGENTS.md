# AGENTS.md

This file contains repository-specific instructions for coding agents working on
ImmersX.

The detailed contributor guide is
[`doc/developer/contributing.md`](doc/developer/contributing.md).
Read both files before making changes. When the two differ, this file is
normative for agent behavior.

## 1. Before starting work

Before editing the repository:

1. Inspect the current repository state:
   ```bash
   git status
   git branch --show-current
   git rev-parse HEAD
   git worktree list
   ```
2. Fetch and inspect the current remote `master`. Do not assume a previously
   observed SHA is still current.
3. Read this file and `doc/developer/contributing.md`.
4. Inspect the relevant implementation, tests, and documentation before
   proposing a new abstraction.
5. Preserve unrelated local changes. Never reset, clean, stash, overwrite, or
   discard user work unless explicitly requested.
6. Keep temporary plans, drafts, and scratch notes outside the source tree or in
   a gitignored working directory. Do not add them to commits.

For substantial refactors, first identify the smallest application or test that
can serve as a vertical correctness gate.

## 2. General design principles

ImmersX is a deal.II-based application/library. Prefer deal.II concepts and
facilities over introducing equivalent ImmersX abstractions.

In particular:

- Reuse deal.II data structures, algorithms, solver interfaces, and algebraic
  abstractions whenever they already express the required concept.
- Do not create wrappers whose only purpose is to rename or type-erase an
  existing deal.II abstraction.
- Prefer `dealii::LinearOperator`, `dealii::BlockLinearOperator`,
  `dealii::PackagedOperation`, and related deal.II facilities over local
  equivalents when applicable.
- Introduce ImmersX-specific abstractions only for genuinely ImmersX-specific
  semantics.
- Prefer small composable value types, free functions, builders, and callbacks
  over inheritance.
- Do not introduce base classes or virtual interfaces without a concrete need.
- Avoid speculative infrastructure. Add abstractions only when a real
  application or test exercises them.
- Prefer vertical, application-driven changes over broad horizontal
  generalization.
- Use `git mv` when renaming a tracked file so the rename remains visible to
  Git.
- When branching on enum-like values, use explicit `else if` branches for the
  known cases instead of a catch-all `else`.

When a deal.II facility might already solve the problem, inspect the installed
deal.II headers/API before implementing a local substitute.

## 3. Architecture

Use the following ownership boundaries when designing or reviewing code.

### Problem

A Problem owns physical and discretization-specific information, including as
appropriate:

- mesh and DoFHandler;
- finite element and mapping;
- material and physical parameters;
- native matrices/operators;
- forcing and boundary data;
- accepted physical state.

A Problem should not know global coupled-system block numbers.

### Field

A Field is a semantic identity for state and residual rows.

A Field is not:

- a global matrix block number;
- a native Problem block number;
- an execution-adapter block number.

Keep semantic Field identity separate from execution storage.

### FE expression / Observable

A primitive FE expression is a small typed `Observable<Field, Operation>`
derived from a Field. It delegates FE value, gradient, and first-order shape
function operations to deal.II's `FEValuesViews` rather than rebuilding FE
algebra locally.

An Observable is a typed physical quantity derived from one or more Fields. It
may compose pointwise operations or a backend lift, but it does not introduce
another hierarchy or own the physical coupling relation between Problems.

Lifting, point search, retained stencils, and redistribution are execution or
backend details. They should be hidden behind the Observable or Interaction
that needs them rather than exposed as a second architectural concept.

### WeakTerm

A WeakTerm owns the residual and linearization contribution of a variational
expression. Linear weak terms may use cached deal.II operators; nonlinear terms
must evaluate their current state and provide the corresponding derivative.

### Constraint / Interaction

A Constraint or Interaction owns terms that exist because two or more systems
are related.

An Interaction may:

- contribute to residual rows owned by Problems;
- introduce auxiliary Fields, such as Lagrange multipliers;
- own coupling/search/transfer operators and associated geometry state.

### Execution adapter

An execution adapter owns solver and time-integration policy.

The repository provides `LinearAdapter`, `IDAAdapter`, and, when deal.II is
built with SUNDIALS, `KINSOLAdapter`.

Execution adapters may internally own:

- semantic composition state;
- execution block layouts;
- global vectors;
- differential/algebraic masks;
- solver callbacks.

These implementation details should normally not appear in application-level
code.

Prefer application syntax where Problems and Interactions are added directly to
a single execution adapter.

Applications add Problems and Interactions directly to one execution adapter.
The execution adapter owns their semantic composition and execution storage.

## 4. Semidiscrete equations

Use the canonical residual form

```text
F(t, y, ydot) = 0.
```

When exposing linearization information, keep

```text
dF/dy
```

and

```text
dF/dydot
```

separate.

Solver-specific combinations belong to the execution adapter. For example, IDA
constructs

```text
J = dF/dy + alpha * dF/dydot.
```

A Problem or Interaction contributor should not know IDA's `alpha`.

Residual/Jacobian evaluation at a candidate state does not mean that state has
been accepted. Do not update accepted history or previous-solution state merely
because a nonlinear/time integrator evaluates a residual.

## 5. Parallel and distributed code

Do not assume reduced-dimensional or zero-dimensional objects are inherently
serial.

For distributed geometric ownership/search, use the relevant deal.II
distributed facilities. In particular, point-cloud style data associated with a
background distributed mesh should use `Particles::ParticleHandler` ownership
and search facilities where appropriate rather than ad-hoc serial ownership.

Keep native Problem block numbering local to the Problem. Distributed execution
block numbering belongs to the execution adapter.

## 6. Git workflow and commits

During implementation, create small, meaningful intermediate commits at logical
milestones unless the task explicitly requests otherwise.

Use concise, sentence-case commit subjects without trailing periods. When a
commit needs a body, use short bullets with conventional prefixes such as
`fix`, `feat`, `refactor`, `docs`, and `chore`. Do not add `Co-Authored-By` or
generated-attribution trailers.

### Update open pull requests with rebase

Update an open PR branch by rebasing it onto the freshly fetched target branch.
Do not merge the target branch into a PR branch or create an update merge commit.
Resolve conflicts during the rebase, preserving both the PR changes and current
target-branch behavior. Use an isolated checkout if the existing worktree has
local changes or is being used by another worker.

When an authorized PR update rewrites published commits, first record and verify
the remote head, then push with an explicit lease:

```bash
git push --force-with-lease=refs/heads/<pr-branch>:<expected-remote-sha> \
  origin HEAD:refs/heads/<pr-branch>
```

Never use plain `--force`. If the remote head changes, stop, inspect the new
commits, and preserve them before retrying. A rebase update does not authorize
merging the PR. Run the relevant validation on the rebased result and report
pending CI accurately.

### Changelog fragments

Every change to user-visible behavior, the public API, the build system, the
test structure, or the documentation must add a Markdown fragment under
`changelog/<category>/`. Do not edit the shared root `CHANGELOG.md` for a new PR.
That file retains legacy history and is never rewritten by the fragment or
release tools. Do not migrate or reorder its existing entries.

The directory selects the category: `added`, `changed`, `fix`, `removed`,
`docs`, `tutorials`, `build`, or `testing`. A PR may have one fragment in each
relevant category, with several bullets in a fragment.

Name each fragment `YYYY_MM_DD_short_description.md`, using the date work began
and a short lowercase description separated by underscores. For example:
`changelog/build/2026_11_15_changelog_fragments.md`. Keep this name stable when
opening, rebasing, or merging the PR. If another PR uses the same date and
description in that category, choose a distinct meaningful description. The
filename contains no commit identifier and does not depend on the PR number.

Copy [`.github/CHANGELOG_TEMPLATE.md`](.github/CHANGELOG_TEMPLATE.md). Its first
line must contain the actual PR number, for example `PR: #427`, followed by
plain bullet descriptions. Before that number is known, a local draft may use
`PR: pending`; update only that metadata as soon as the PR is opened. CI and
the documentation build require a real number. Do not repeat category headings
or a leading PR link in the file; the renderer supplies them.

New entries are ordered within each category by activity start date, newest
first, then alphabetically by filename for equal dates. PR numbers and merge
dates do not affect fragment ordering. Existing historical text is retained.
The documentation shows current category fragments under Development version,
then versioned release archives, then the read-only legacy history. Old legacy
`[Unreleased]` entries are displayed as historical changes without inventing a
release tag or date. Documentation changes no fragment, archive, or history
file. Do not consolidate fragments after every merge.

At release preparation, preview and then explicitly apply consolidation:

```bash
python3 scripts/changelog.py check
python3 scripts/changelog.py render
python3 scripts/changelog.py release --version 0.5.0 --date 2026-11-15
python3 scripts/changelog.py release --version 0.5.0 --date 2026-11-15 --write
```

The release command is read-only without `--write`. An explicit write creates
`changelog/version_YY_MM_vTAG.md`, for example
`changelog/version_26_11_v0.5.0.md`, and removes the consolidated development
fragments from all category directories. Its heading records the full release
date and version. It never modifies `CHANGELOG.md` or an existing archive and
refuses a version already recorded in any month or year. Category files exist
only for the current development version; released notes live in archives. CI validates PR metadata only on newly added
fragments, preserving original PR references when fixing an existing entry and
allowing release consolidation without a new fragment.

For an automatic release commit and PR, use the same command with `--commit`
instead of `--write`. It implies writing, requires authenticated GitHub CLI and
a clean default-branch checkout exactly matching current `origin`, and creates
`codex/release-vTAG`. It commits only the new archive and consumed fragments,
pushes without force, and opens the release PR. It preserves Git hooks and
signing and checks the commit paths before publishing. Preview and `--write`
remain offline and make no commit. No mode creates a tag or GitHub release.
On failure, inspect the retained branch/commit and follow the reported push/PR
recovery commands instead of repeating consolidation. See
[`doc/developer/changelog.md`](doc/developer/changelog.md).

If asked to open or update a pull request, use the repository's template at
[`.github/PULL_REQUEST_TEMPLATE.md`](.github/PULL_REQUEST_TEMPLATE.md) as the
body and fill in every section:

- `It closes #<issue>` — include this at the top when closing an issue; omit
  it when there is no issue to close;
- `- [ ] Add changelog fragments` — the checklist item for dated fragments
  in the relevant categories and their actual PR metadata;
- `## Overview` — the goal, motivation, and reviewer context;
- `## Summary` — concrete changes, each prefixed with a conventional commit
  type (`feat`, `fix`, `refactor`, `chore`, `docs`);
- `## Test plan` — the checklist of steps used to verify the change.

A good intermediate commit should:

- represent one coherent change;
- build or pass the relevant focused tests where practical;
- avoid mixing unrelated cleanup;
- have a descriptive commit message.

Before **every commit**, without exception:

1. Run from the repository root:
   ```bash
   ./scripts/indent
   ```
2. Review the complete resulting diff:
   ```bash
   git diff
   git diff --check
   ```
3. Confirm that no unrelated user changes or generated files are included.
4. Run the focused build appropriate for that commit. For documentation-only
   changes, reuse a successful build of the unchanged code. Tests may continue
   after the commit and authorized push.

`./scripts/indent` formats the repository globally. Review formatter-induced
changes carefully before committing.

Agents may create local branches and local commits as part of implementation.

Do **not**:

- push branches;
- push commits;
- open or update pull requests;
- merge into `master`;
- force-update remote refs;

unless explicitly requested by the user.

Once the user has authorized publishing a branch or opening/updating a pull
request, push as soon as the relevant compilation succeeds. Do not wait for
local tests or the documentation build to finish or turn green. Run them while
GitHub CI is running, and fix any local or GitHub CI failures with follow-up
commits and pushes. Report pending and failed checks accurately. Complete the
required checks before reporting the PR ready to merge.

Run `./scripts/build_doc.sh` from the repository root while CI runs, and require
it to complete without errors before reporting the PR ready to merge. Fix
documentation errors with follow-up commits and pushes. This check does not
delay an authorized push and remains separate from the requirement to run
`./scripts/indent` before every commit.

For parallel work, prefer separate git worktrees and separate branches. Do not
have multiple workers modify the same branch or share a build directory.

Integrate parallel work through meaningful commits and cherry-picks rather than
copying untracked source trees manually.

## 7. Local development resources

The following local resources may be used when available:

```text
/Users/heltai/c++/immersx-dev-1
/Users/heltai/c++/immersx-dev-2
/Users/heltai/c++/immersx-dev-3
```

These are git worktrees of the ImmersX repository and may be used for parallel
branches.

Agents also have write permission on:

```text
~/.ccache
```

Use a shared ccache if useful, but never share CMake build directories between
worktrees.

Before using a worktree, inspect its current branch, HEAD, and local changes.
Do not overwrite unrelated work.

## 8. Build configuration

Always use an out-of-source CMake build.

Typical Debug configuration:

```bash
cmake -S . -B build-debug \
  -DCMAKE_BUILD_TYPE=Debug
cmake --build build-debug -j
```

ImmersX also supports `-DCMAKE_BUILD_TYPE=DebugRelease` when deal.II provides
both Debug and Release variants. This is a single-config ImmersX mode: normal
target names select Release and `_debug`-suffixed target names select Debug. It
is not a CMake multi-config generator.

Set `DEAL_II_DIR` when required by the local installation.

CMake detects ccache when it is available and configures a shared cache for
all worktrees. The default cache is `$HOME/.ccache`; set `CCACHE_DIR` before
configuration to select another shared cache. The compiler maps source and
build paths to stable fake prefixes so ccache keys and debug information do not
contain worktree-specific paths. Use `-DIMMERSX_USE_CCACHE=OFF` to disable it.

Do not place generated build products in the source tree.

Each parallel worktree must have its own build directory. Sharing the ccache is
fine; sharing a CMake build directory is not.

### Coral and the coral-cpp backend

coral-cpp plugin work requires an installed coral-cpp package before ImmersX is
configured. coral-cpp contains the `entt` submodule, so check it out recursively:

```bash
git clone --recurse-submodules https://github.com/2listic/coral-cpp.git coral
```

The current remote `installable-plugin-sdk` branch predates the registry API
used by ImmersX. Apply the checked-in compatibility patch until Coral publishes
that API on the branch:

```bash
git -C coral checkout installable-plugin-sdk
base64 -d /path/to/immersx/.github/coral/coral-api.patch.gz.b64 | \
  gzip -d | git -C coral apply
```

Build Coral with a shared core and install its CMake package. Use the
`installable-plugin-sdk` branch when working against a Coral checkout that has
not merged the installable package changes:

```bash
cmake -S coral -B coral-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_INSTALL_PREFIX="$HOME/.local/coral" \
  -DCORAL_BUILD_BACKEND_DEALII=OFF \
  -DCORAL_BUILD_SHARED_CORE=ON \
  -DCORAL_BUILD_TESTS=OFF \
  -DCORAL_INSTALL=ON
cmake --build coral-build -j
cmake --install coral-build
```

Configure ImmersX with the installed package and enable the plugin targets:

```bash
cmake -S . -B build-coral \
  -DCMAKE_BUILD_TYPE=Debug \
  -Dcoral_DIR="$HOME/.local/coral/lib/cmake/coral" \
  -DIMMERSX_BUILD_CORAL_PLUGINS=ON \
  -DIMMERSX_ENABLE_CORAL_GRAPH_TESTS=ON
cmake --build build-coral -j
```

The configure output must contain `ImmersX Coral plugins enabled`. Run the
Coral registry and graph tests through CTest:

```bash
ctest --test-dir build-coral -R '^ImmersX\.Coral\.' \
  --output-on-failure
```

The complete coral-cpp workflow and Coral editor instructions are documented
in `doc/how-to/coral-backend.md` and `doc/dealiiX-platform/index.md`.

## 9. Test inputs and generated files

The top-level CMake configuration preprocesses every `.in` file below
`gtests/`, `tests/`, and `data/`.

The generated file is placed in the corresponding location below the build tree
with only the final `.in` suffix removed.

This applies to, among others:

- `.prm.in`;
- `.txt.in`;
- `.vtk.in`;
- `.vtu.in`;
- `.pvtu.in`.

Templates may use:

```text
@IMMERSX_SOURCE_DIR@
@IMMERSX_BINARY_DIR@
@TEST_DATA_DIR@
@TEST_OUTPUT_DIR@
```

CMake expands them with `configure_file(... @ONLY)`.

Runtime code and tests must consume the generated build-tree files.

Do not introduce:

- `../data/...` runtime paths;
- cwd-dependent paths;
- source-tree output paths;
- build-to-source symlink workarounds;
- generated `.prm`, VTK, logs, or result files in the source tree.

GoogleTests should use `gtests/test_paths.h` for test data, generated parameter
files, and output directories.

## 10. GoogleTest conventions

CTest is the authoritative orchestration layer. Tests have one primary label
from `unit`, `integration`, `validation`, or `application`. The `quick` label
is applied to all unit and integration tests, and `mpi` is orthogonal. Pull
requests run `ctest -L quick`; pushes to `master` run the full CTest manifest.
CI must not rerun the aggregate GoogleTest executable outside CTest.

A GoogleTest intended only for MPI execution must contain `MPI_` in the test
name. A GoogleTest intended to run in both serial and MPI modes must contain
`BOTH_` in the test name. Tests without either marker are serial-only.

The common test driver uses these markers to select tests:

- serial execution runs serial-only and `BOTH_` tests, but excludes `MPI_`
  tests;
- MPI execution runs `MPI_` and `BOTH_` tests, but excludes unmarked
  serial-only tests.

Use `BOTH_` when the test body and expected behavior are identical in serial
and MPI. Use separate tests when the serial and MPI cases need different setup,
assertions, or execution paths.

The marker belongs in the GoogleTest name component, not only in the suite
name. A test that is expected to pass in both modes must therefore be named,
for example, `BOTH_TransientConstraintSolve`, even if it uses a distributed
triangulation internally. A test that requires multiple ranks must be named
`MPI_...` and should assert the required rank count when applicable.

Examples:

```cpp
TEST(MyFeature, SerialBehavior)
```

and

```cpp
TEST(MyFeature, MPI_DistributedBehavior)
```

and

```cpp
TEST(MyFeature, BOTH_SerialAndDistributedBehavior)
```

Tests must not depend on their working directory.

For focused runs, prefer the `GTEST_FILTER` environment variable:

```bash
GTEST_FILTER='SuiteName.TestName' \
  /path/to/build-debug/gtests/gtests_debug

mpirun -np 2 \
  -x GTEST_FILTER='SuiteName.MPI_TestName' \
  /path/to/build-debug/gtests/gtests_debug
```

This avoids passing `--gtest_filter` through deal.II's `ParameterHandler`,
which otherwise reports the GoogleTest option as an unused database option.
The driver applies its serial/MPI marker filter automatically for default
runs. With an explicit filter, name the desired `MPI_` or `BOTH_` test
explicitly; do not use a broad suite filter when the distinction between
serial-only and MPI tests matters.

Tests for constrained time-dependent problems must include nonzero forcing or
nonzero time-dependent boundary data. A zero-forcing test can remain exactly
zero and does not exercise the constrained right-hand-side assembly. When the
regression concerns hanging-node constraints, the fixture must also use local
refinement or another mesh with hanging nodes, and should be marked `BOTH_` if
the same assertions apply in serial and MPI.

When relevant, validate the GoogleTest executable from:

1. the build directory;
2. the repository root;
3. an unrelated directory.

At minimum, substantial distributed changes should exercise both:

```bash
/path/to/build-debug/gtests/gtests_debug
```

and

```bash
mpirun -np 2 /path/to/build-debug/gtests/gtests_debug
```

Use focused `--gtest_filter` runs while iterating, then run the relevant broader
suite before finishing.

## 11. deal.II-style regression tests

The `tests/` tree uses the deal.II testsuite infrastructure.

Follow `doc/developer/contributing.md` for source-driven and parameter-driven
regression tests.

Use generated build-tree input files and deterministic output.

Run relevant regression tests with `ctest`, for example:

```bash
ctest --test-dir build-debug -V -R '<regex>'
```

## 12. Validation expectations

Treat the repository's CI workflows as the authoritative reference for the
supported build and test matrix. Inspect the relevant workflow before
reproducing CI locally; do not assume that dependency versions, image tags, or
commands have remained unchanged.

Use the smallest useful test while iterating, but finish a substantial change
with validation appropriate to its scope.

For core, distributed, solver, packaging, or cross-cutting changes, normally
include:

1. focused unit/integration tests;
2. Debug build;
3. serial GoogleTests;
4. two-rank MPI GoogleTests;
5. relevant `ctest` tests;
6. Release build/tests when the change affects templates, configuration,
   packaging, or portable C++ behavior;
7. working-directory robustness checks when files or runtime paths are involved.

Do not weaken or delete an independent correctness oracle merely because a new
execution path duplicates the same computation.

When possible, separate:

- physics/discretization correctness;
- execution-adapter correctness;
- solver convergence/performance.

## 13. CMake and installation

Keep CMake targets relocatable and package-friendly.

Do not encode source-tree or build-tree assumptions into installed targets.

Public headers belong under:

```text
include/immersx/
```

and public API belongs in namespace:

```cpp
namespace ImmersX
{
  // ...
}
```

Installation rules should place:

- headers;
- libraries;
- executables;
- data/resources intended for installation;

in standard CMake/GNUInstallDirs-style locations.

Tests and development-only fixtures should not accidentally become runtime
dependencies of installed applications.

## 14. Documentation

Documentation sources live under `doc/`.

The navigation has nine top-level sections, in this order: Getting started,
Tutorials, How-to guides, Concepts, Reference, Integrations, Performance,
Development, and About. Keep `doc/index.md` limited to those section indexes.
Add each authored page to exactly one owning section or tutorial-group
`toctree`; use ordinary links for other discovery paths. Generated API pages
belong under Reference. Changelog belongs under About.

Classify pages by purpose: first-run instructions under Getting started,
learning sequences under Tutorials, task recipes under How-to guides,
mathematics and explanations under Concepts, factual lookups under Reference,
external-platform workflows under Integrations, benchmark results under
Performance, and contribution or extension instructions under Development.
Tutorials may use the Basic problems, Immersed and coupled problems, Fiber
reinforcement, and MetricFlowX coupling groups. Discuss new top-level sections
or tutorial groups before adding them.

Use `:titlesonly:` in navigation toctrees and `:maxdepth: 1` in section and
group indexes; the root uses `:maxdepth: 2`. The left sidebar lists pages;
the page outline lists internal headings. Each Markdown page has one `#`
title, then `##` sections and `###` subsections without skipped levels. Use
sentence case and descriptive, concise navigation labels. An include-only
page may obtain its title from the included document.

Preserve published page paths when changing navigation ownership. If a page
must move, update incoming links and provide a compatibility page at its old
path. Sphinx's HTML builder emits `page.html` and `section/index.html`;
README links to the published site must use those paths, not invented
extensionless directory URLs. Within MyST, use relative document links.

For navigation changes, build with `./scripts/build_doc.sh`, require no Sphinx
warnings, and inspect the generated sidebar and page outlines on a section
index and a nested page. Check README documentation links against generated
HTML files. Ensure no authored pages are orphaned or registered under multiple
parents. Exercise the performance viewer when its markup or assets change.

Document the normal user-facing API first. Avoid teaching internal plumbing as
the primary workflow when a higher-level API exists.

For reusable extension points, document both:

1. ordinary application usage;
2. how to implement a new Problem, Field-based FE expression/Observable,
   WeakTerm, or Constraint/Interaction.

Document the current public extension points. Do not present internal coupling
or solver plumbing as a second application-facing hierarchy.

Keep documented commands consistent with the actual CMake and test workflow.

## 15. Writing and communication style

Apply these rules to all natural-language text you produce, including
explanations, summaries, plans, documentation, comments, commit messages,
pull-request text, issue descriptions, and user-facing prose, unless the task
explicitly requires a different style.

Write like a competent human speaking plainly to another competent human.

- Use clear, direct, everyday language.
- Prefer short, concrete sentences.
- Get to the point. Do not add introductory filler, scene-setting, or
  unnecessary conclusions.
- Prefer ordinary words over formal, corporate, academic, or fashionable
  alternatives when they mean the same thing.
- Avoid clichés, stock phrases, slogans, marketing language, canned
  transitions, and AI-sounding prose.
- Avoid inflated language. Do not make simple ideas sound important, profound,
  strategic, or sophisticated.
- Avoid vague abstractions when a concrete statement is possible.
- Avoid repetition. Say something once unless repeating it materially improves
  clarity.
- Do not restate the user's request unless doing so resolves an ambiguity.
- Do not announce obvious actions such as "I will now...", "Let's...", "Here
  is...", or "The following..." unless the wording is genuinely useful.
- Do not add praise, encouragement, enthusiasm, or conversational padding unless
  the context calls for it.
- Avoid rhetorical questions and fake quotations.
- Do not use metaphors when a literal explanation is clearer.
- Avoid unnecessary adjectives and adverbs.
- Prefer active voice when it makes the sentence simpler.
- Do not use jargon merely to sound technical. Use technical terminology when
  it is the precise term the domain requires.
- Assume the reader is intelligent. Explain what is necessary, not what is
  obvious.

Preserve precision.

- Never simplify by removing facts, constraints, assumptions, qualifications,
  edge cases, warnings, or instructions that matter.
- Never invent facts or infer unsupported details.
- Distinguish clearly between facts, assumptions, estimates, and
  recommendations.
- Preserve exact names, identifiers, numbers, mathematical notation, filenames,
  paths, URLs, commands, API names, option names, and configuration keys.
- Do not paraphrase code, command lines, literals, diagnostics, or text that
  must remain exact.
- Do not change the semantics of technical material merely to improve its
  prose.

Keep structure proportional to the content.

- Do not create headings, sections, bullet lists, tables, summaries, or key
  takeaways unless they make the answer easier to use.
- Do not turn a short explanation into a framework.
- Do not turn normal prose into a list by default.
- Conversely, use a list when the content is genuinely a sequence or a set of
  distinct items.
- Avoid excessive Markdown and decorative formatting.
- Do not bold words merely for emphasis.
- Keep the response as short as possible while still being complete.

For technical explanations:

- State the relevant fact or conclusion first, then explain why.
- Prefer concrete examples over abstract descriptions when an example
  materially helps.
- Explain cause and effect explicitly.
- When describing a problem, say what is wrong, where it occurs, why it
  matters, and what should change.
- When proposing a change, explain its consequences and trade-offs without
  overselling it.
- Do not call something "robust", "clean", "elegant", "scalable",
  "production-ready", "best practice", or similar unless you can state the
  specific property that justifies the claim.
- Prefer the specific property itself: for example, say "avoids an
  allocation", "handles an empty input", or "keeps the public API unchanged".

For code comments and documentation:

- Explain information that is not obvious from the code.
- Prefer explaining why something exists over narrating what the next line
  does.
- Do not add comments that merely translate code into English.
- Keep terminology consistent with the codebase.
- Match the existing project's tone and conventions when they are clear.

Language:

- Respond in the language requested by the user.
- Preserve intentional mixtures of languages.
- Do not translate technical names or established terminology merely for
  stylistic consistency.

When these style rules conflict with correctness, precision, explicit user
requirements, or established project conventions, correctness and the task
requirements take priority.

Before finalizing natural-language output, silently check:

1. Can any sentence be shorter without losing information?
2. Is there jargon, filler, repetition, or an AI-style stock phrase that can be
   removed?
3. Did I introduce any claim that was not supported?
4. Did simplification remove an important condition or qualification?
5. Does the structure match the actual complexity of the content?

## 16. Scope discipline

Do not opportunistically generalize unrelated parts of the repository.

If a task reveals a broader architectural issue:

- fix it when necessary for the requested vertical slice;
- otherwise record it separately rather than expanding the current change.

Avoid speculative support for solver, geometry, or discretization variants
unless the current application requires it.

Prefer one documented way to use each current public concept over multiple
parallel descriptions of the same behavior.

## 17. Final review

Before reporting a substantial task complete:

1. Inspect:
   ```bash
   git status
   git log --oneline --decorate -n 10
   ```
2. Run the relevant final tests.
3. Run:
   ```bash
   git diff --check
   ```
4. Ensure every intermediate commit is meaningful and reviewable.
5. Confirm that generated outputs are outside the source tree.
6. Summarize:
   - branches/worktrees used;
   - commits created;
   - files changed;
   - tests run and their results;
   - known limitations.
7. Confirm that nothing was pushed and no pull request was opened unless the
   user explicitly requested it.
