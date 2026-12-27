// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include <deal.II/base/mpi.h>

#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/mapping_fe.h>
#include <deal.II/fe/mapping_q1.h>

#include <deal.II/grid/grid_out.h>

#include <deal.II/numerics/data_out.h>

#include <immersx/core/domain.h>
#include <immersx/vascularization/generation.h>
#include <immersx/vascularization/io.h>
#include <immersx/vascularization/liver.h>
#include <immersx/vascularization/mesh_scale.h>

#ifdef DEAL_II_WITH_VTK
#  include <vtkCell.h>
#  include <vtkDataArray.h>
#  include <vtkDataSet.h>
#  include <vtkGenericDataObjectReader.h>
#  include <vtkPointData.h>
#  include <vtkSmartPointer.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <queue>
#include <set>

namespace ImmersX::Vascularization
{
  namespace V = ImmersX::Vascularization;
  using namespace dealii;

  struct LiverVascular::Settings : ParameterAcceptor
  {
    Settings()
      : ParameterAcceptor("/Liver/")
      , domain("/Liver/Domain/")
      , growth("/Liver/Vascularization/")
      , monitoring_parameters("/Liver/Growth monitoring/")
    {
      add_parameter("Arterial grid", arterial_grid);
      add_parameter("Venous grid", venous_grid);
      add_parameter(
        "Portal grid",
        portal_grid,
        "Optional rooted 1D VTK tree; required when Portal network/Enabled is true.");
      add_parameter("Output directory", output_directory);
      add_parameter(
        "Companion checkpoint archive",
        companion_checkpoint,
        "Optional network-only physical checkpoint. Original tree files and Grow selections remain required.");
      add_parameter(
        "Companion continuation phase",
        continuation_phase,
        "portal or venous; existing companion leaves count toward the completed arterial total.");
      add_parameter(
        "Write volume mesh",
        write_volume_mesh,
        "Save the prepared volume as liver.msh before partitioning.");
      add_parameter(
        "Only generate mesh",
        only_generate_mesh,
        "Stop after writing the volume mesh; requires Write volume mesh.");
      monitoring_parameters.add_parameter(
        "Progress interval",
        progress_interval,
        "Seconds between progress CSV records; zero disables periodic records.");
      monitoring_parameters.add_parameter(
        "Checkpoint interval",
        checkpoint_interval,
        "Seconds between native accepted-state archives and diagnostic VTK checkpoints; zero disables periodic checkpoints.");
      monitoring_parameters.add_parameter(
        "Maximum generation wall time",
        maximum_generation_wall_time,
        "Cooperative generation deadline in seconds; zero disables it. Checked after bootstrap and completed batches, with finalization afterwards.");
      domain.triangulation_type               = "fullydistributed";
      domain.surface_mesh_size                = .012;
      domain.surface_feature_angle            = 60.;
      growth.length_scale                     = "meter";
      growth.terminal_count_multiplier_factor = "none";
      growth.minimum_length                   = 0.;
      growth.density_beta                     = 0.;
      growth.coverage.service_radius          = 0.;
      growth.viscosity                        = .004;
      growth.seed_length                      = .003;
      growth.terminal_count                   = 1000;
      growth.candidate_count                  = 16;
      growth.venous.enabled                   = true;
      growth.venous.terminal_separation       = .003;
    }
    std::string arterial_grid, venous_grid, portal_grid, output_directory;
    std::string companion_checkpoint, continuation_phase = "portal";
    bool        write_volume_mesh = false, only_generate_mesh = false;
    ImmersX::DomainParameters<3> domain;
    V::Parameters                growth;
    ParameterAcceptor            monitoring_parameters;
    double progress_interval = 0., checkpoint_interval = 0.,
           maximum_generation_wall_time = 0.;
  };

  namespace
  {
    using MonitoringClock = std::chrono::steady_clock;

    struct MonitoringState
    {
      MPI_Comm                              communicator = MPI_COMM_NULL;
      unsigned int                          rank         = 0;
      std::filesystem::path                 directory;
      std::shared_ptr<const V::NetworkData> initial;
      MonitoringClock::time_point           started;
      double progress_interval = 0., checkpoint_interval = 0.,
             maximum_wall_time                   = 0.;
      double                       last_progress = 0., last_checkpoint = 0.;
      std::ofstream                progress;
      std::array<bool, 3>          growing{}, completed{};
      std::array<std::uint64_t, 3> accepted{};
      unsigned int                 requested = 0, checkpoint_index = 0;
      V::System                    active = V::System::arterial;
      bool has_active = false, deadline_requested = false;
    };

    unsigned int
    role_index(const V::System role)
    {
      if (role == V::System::arterial)
        return 0;
      else if (role == V::System::venous)
        return 1;
      else if (role == V::System::portal)
        return 2;
      AssertThrow(false,
                  ExcMessage("Unknown vascular role in growth monitoring."));
      return 0;
    }

    const char *
    role_name(const V::System role)
    {
      if (role == V::System::arterial)
        return "arterial";
      else if (role == V::System::venous)
        return "venous";
      else if (role == V::System::portal)
        return "portal";
      AssertThrow(false,
                  ExcMessage("Unknown vascular role in growth monitoring."));
      return "";
    }

    double
    monitoring_elapsed(const MonitoringState &state)
    {
      return std::chrono::duration<double>(MonitoringClock::now() -
                                           state.started)
        .count();
    }

    template <typename Settings>
    std::shared_ptr<MonitoringState>
    make_monitoring_state(const Settings       &settings,
                          const V::NetworkData &initial,
                          const MPI_Comm        comm)
    {
      if (settings.progress_interval == 0. &&
          settings.checkpoint_interval == 0. &&
          settings.maximum_generation_wall_time == 0.)
        return {};
      AssertThrow(
        settings.companion_checkpoint.empty(),
        ExcMessage(
          "Growth monitoring applies to fresh generation, not companion continuation."));
      for (const auto interval : {settings.progress_interval,
                                  settings.checkpoint_interval,
                                  settings.maximum_generation_wall_time})
        AssertThrow(
          std::isfinite(interval) && interval >= 0.,
          ExcMessage(
            "Growth monitoring intervals must be finite and nonnegative."));
      auto state          = std::make_shared<MonitoringState>();
      state->communicator = comm;
      state->rank         = Utilities::MPI::this_mpi_process(comm);
      state->directory    = settings.output_directory;
      // One immutable input copy is retained only when monitoring is enabled.
      // Callback copies share it; they never copy a growing physical network.
      if (settings.checkpoint_interval > 0. ||
          settings.maximum_generation_wall_time > 0.)
        state->initial = std::make_shared<const V::NetworkData>(initial);
      state->progress_interval   = settings.progress_interval;
      state->checkpoint_interval = settings.checkpoint_interval;
      state->maximum_wall_time   = settings.maximum_generation_wall_time;
      state->started             = MonitoringClock::now();
      return state;
    }

    V::GenerationAction
    poll_monitoring(MonitoringState             &state,
                    const V::GenerationProgress &progress)
    {
      if (state.requested != progress.requested_terminals)
        {
          state.growing.fill(false);
          state.completed.fill(false);
          state.accepted.fill(0);
          state.has_active = false;
          state.requested  = progress.requested_terminals;
        }
      const bool changed = !state.has_active || state.active != progress.system;
      if (state.has_active && changed)
        {
          const auto previous = role_index(state.active);
          state.completed[previous] =
            state.accepted[previous] >= state.requested;
        }
      state.active          = progress.system;
      state.has_active      = true;
      const auto index      = role_index(progress.system);
      state.growing[index]  = true;
      state.accepted[index] = progress.accepted_terminals;
      V::GenerationAction action;
      if (state.rank == 0)
        {
          const double elapsed = monitoring_elapsed(state);
          // Opening and flushing the rank-zero stream belongs to poll: any I/O
          // error then participates in the core's collective decision.
          if (state.progress_interval > 0. && !state.progress.is_open())
            {
              state.progress.open(state.directory / "progress.csv");
              state.progress.precision(17);
              state.progress
                << "elapsed_s,system,requested_terminals,accepted_terminals,batches\n";
              state.progress.flush();
              AssertThrow(state.progress.good(),
                          ExcMessage("Cannot open the growth progress CSV."));
            }
          if (state.progress.is_open() &&
              (changed ||
               elapsed - state.last_progress >= state.progress_interval))
            {
              state.progress << elapsed << ',' << role_name(progress.system)
                             << ',' << progress.requested_terminals << ','
                             << progress.accepted_terminals << ','
                             << progress.batches << '\n';
              state.progress.flush();
              AssertThrow(state.progress.good(),
                          ExcMessage("Cannot flush growth progress CSV."));
              state.last_progress = elapsed;
            }
          action.checkpoint =
            state.checkpoint_interval > 0. &&
            elapsed - state.last_checkpoint >= state.checkpoint_interval;
          action.stop =
            state.maximum_wall_time > 0. && elapsed >= state.maximum_wall_time;
          state.deadline_requested = state.deadline_requested || action.stop;
        }
      return action;
    }

    V::NetworkData
    checkpoint_view(V::NetworkData network, const MonitoringState &state)
    {
      // A reserved companion port is not a grown companion forest. Keep those
      // roles equal to the imported snapshots until their growth actually
      // starts.
      for (auto entry = network.vessels.begin();
           entry != network.vessels.end();)
        if (!state.growing[role_index(entry->second.system)])
          entry = network.vessels.erase(entry);
        else
          ++entry;
      for (auto entry = network.terminals.begin();
           entry != network.terminals.end();)
        if (!state.growing[role_index(entry->second.system)])
          entry = network.terminals.erase(entry);
        else
          ++entry;
      std::set<V::Id> needed;
      for (const auto &[id, vessel] : network.vessels)
        needed.insert(vessel.nodes.begin(), vessel.nodes.end());
      for (const auto &[id, terminal] : network.terminals)
        needed.insert(terminal.node);
      for (auto entry = network.nodes.begin(); entry != network.nodes.end();)
        if (needed.count(entry->first) == 0)
          entry = network.nodes.erase(entry);
        else
          ++entry;
      for (const auto &[id, vessel] : state.initial->vessels)
        if (!state.growing[role_index(vessel.system)])
          {
            network.vessels.emplace(id, vessel);
            for (const auto node : vessel.nodes)
              network.nodes.emplace(node, state.initial->nodes.at(node));
          }
      for (const auto &[id, terminal] : state.initial->terminals)
        if (!state.growing[role_index(terminal.system)])
          {
            network.terminals.emplace(id, terminal);
            network.nodes.emplace(terminal.node,
                                  state.initial->nodes.at(terminal.node));
          }
      return network;
    }

    void
    publish_checkpoint(MonitoringState             &state,
                       const V::GenerationProgress &progress,
                       V::NetworkData               network,
                       const bool                   stopping)
    {
      const auto staging  = state.directory / "checkpoint-staging";
      const auto latest   = state.directory / "latest-checkpoint";
      const auto previous = state.directory / "checkpoint-previous";
      bool       ready    = true;
      if (state.rank == 0)
        try
          {
            AssertThrow(
              !std::filesystem::exists(staging) &&
                !std::filesystem::exists(previous),
              ExcMessage(
                "Checkpoint staging or previous output already exists."));
          }
        catch (const std::exception &error)
          {
            std::cerr << error.what() << '\n';
            ready = false;
          }
      AssertThrow(Utilities::MPI::min(ready ? 1u : 0u, state.communicator) == 1,
                  ExcMessage("Cannot prepare a growth checkpoint directory."));
      V::ValidationReport diagnostic;
      diagnostic.issues.push_back(
        {"checkpoint",
         V::invalid_id,
         "Incomplete generation checkpoint: diagnostic only, not adoptable or resumable."});
      V::write_diagnostic_vtk(staging,
                              checkpoint_view(network, state),
                              diagnostic,
                              state.communicator);
      // Preserve the accepted registry, including the metadata omitted by VTK.
      // Empty bed tables keep unfinished compartments out of the archive.
      V::save_network(staging / "network", network, {}, {}, state.communicator);
      const bool resumable =
        progress.system != V::System::arterial &&
        state.completed[role_index(V::System::arterial)] &&
        (progress.system == V::System::portal ||
         state.accepted[role_index(V::System::portal)] == 0 ||
         state.completed[role_index(V::System::portal)]);
      std::array<std::uint64_t, 3> vessels{};
      for (const auto &[id, vessel] : network.vessels)
        if (vessel.owner == state.rank)
          ++vessels[role_index(vessel.system)];
      for (auto &count : vessels)
        count = Utilities::MPI::sum(count, state.communicator);
      ++state.checkpoint_index;
      bool published = true;
      if (state.rank == 0)
        try
          {
            std::ofstream marker(staging / "checkpoint.json");
            marker
              << std::boolalpha << std::setprecision(17)
              << "{\n  \"diagnostic_only\": true,\n  \"generation_complete\": false,\n"
                 "  \"archive_adoptable\": false,\n  \"resumable\": false,\n"
                 "  \"hydraulic_fields_final\": false,\n  \"controlled_stop\": "
              << stopping
              << ",\n  \"native_checkpoint\": {\"directory\": \"network\", \"resumable\": "
              << resumable << ", \"continuation_phase\": "
              << (resumable ?
                    std::string("\"") + role_name(progress.system) + "\"" :
                    "null")
              << "},\n  \"checkpoint_index\": " << state.checkpoint_index
              << ",\n  \"elapsed_s\": " << monitoring_elapsed(state)
              << ",\n  \"active_role\": \"" << role_name(progress.system)
              << "\",\n  \"requested_terminals_per_role\": "
              << progress.requested_terminals << ",\n  \"roles\": {\n";
            unsigned int written = 0;
            for (const auto role :
                 {V::System::arterial, V::System::portal, V::System::venous})
              {
                const auto i = role_index(role);
                marker
                  << "    \"" << role_name(role) << "\": {\"source\": \""
                  << (state.growing[i] ? "accepted_growth" : "original_input")
                  << "\", \"growth_accepted_terminals\": " << state.accepted[i]
                  << ", \"growth_phase_complete\": " << state.completed[i]
                  << ", \"hydraulic_fields_final\": false, \"physical_vessels\": "
                  << vessels[i] << "}" << (++written == 3 ? "\n" : ",\n");
              }
            marker << "  }\n}\n";
            marker.close();
            AssertThrow(marker.good(),
                        ExcMessage("Cannot finish the checkpoint manifest."));
            if (std::filesystem::exists(latest))
              std::filesystem::rename(latest, previous);
            try
              {
                std::filesystem::rename(staging, latest);
              }
            catch (...)
              {
                if (std::filesystem::exists(previous) &&
                    !std::filesystem::exists(latest))
                  std::filesystem::rename(previous, latest);
                throw;
              }
            if (std::filesystem::exists(previous))
              std::filesystem::remove_all(previous);
          }
        catch (const std::exception &error)
          {
            std::cerr << error.what() << '\n';
            published = false;
          }
      AssertThrow(Utilities::MPI::min(published ? 1u : 0u,
                                      state.communicator) == 1,
                  ExcMessage("Cannot publish a complete growth checkpoint."));
      state.last_checkpoint = monitoring_elapsed(state);
    }

#ifdef DEAL_II_WITH_VTK
    void
    read_tree(const std::string  &filename,
              const V::System     system,
              const double        viscosity,
              V::NetworkData     &network,
              std::vector<V::Id> &selected)
    {
      auto reader = vtkSmartPointer<vtkGenericDataObjectReader>::New();
      reader->SetFileName(filename.c_str());
      reader->ReadAllScalarsOn();
      reader->ReadAllFieldsOn();
      reader->Update();
      auto *grid = vtkDataSet::SafeDownCast(reader->GetOutput());
      AssertThrow(grid != nullptr && grid->GetNumberOfPoints() > 1,
                  ExcMessage("Expected a legacy VTK 1D tree: " + filename));
      auto *radius     = grid->GetPointData()->GetArray("Radius");
      auto *root_flags = grid->GetPointData()->GetArray("Root");
      auto *grow_flags = grid->GetPointData()->GetArray("Grow");
      AssertThrow(radius && root_flags && grow_flags,
                  ExcMessage(
                    "Line grids require Radius, Root and Grow point arrays."));
      const auto count = static_cast<std::size_t>(grid->GetNumberOfPoints());
      for (auto *array : {radius, root_flags, grow_flags})
        AssertThrow(
          array->GetNumberOfComponents() == 1 &&
            static_cast<std::size_t>(array->GetNumberOfTuples()) == count,
          ExcMessage("Tree point arrays must contain one scalar per point."));
      const V::Id                        offset = network.nodes.size();
      std::vector<std::set<std::size_t>> adjacency(count);
      std::size_t                        edge_count = 0;
      for (vtkIdType c = 0; c < grid->GetNumberOfCells(); ++c)
        {
          auto *cell = grid->GetCell(c);
          AssertThrow(cell->GetCellDimension() == 1,
                      ExcMessage(
                        "The input tree must contain only line cells."));
          for (vtkIdType j = 1; j < cell->GetNumberOfPoints(); ++j)
            {
              const auto a = static_cast<std::size_t>(cell->GetPointId(j - 1));
              const auto b = static_cast<std::size_t>(cell->GetPointId(j));
              AssertThrow(a != b && adjacency[a].insert(b).second,
                          ExcMessage(
                            "Tree contains a repeated or collapsed edge."));
              adjacency[b].insert(a);
              ++edge_count;
            }
        }
      std::size_t root = count;
      for (std::size_t i = 0; i < count; ++i)
        {
          const double r = radius->GetTuple1(i);
          AssertThrow(std::isfinite(r) && r > 0.,
                      ExcMessage("Tree radii must be positive metres."));
          const auto *x             = grid->GetPoint(i);
          network.nodes[offset + i] = {Point<3>(x[0], x[1], x[2])};
          if (root_flags->GetTuple1(i) != 0.)
            {
              AssertThrow(root == count,
                          ExcMessage(
                            "A tree must have exactly one Root point."));
              root = i;
            }
        }
      AssertThrow(root < count && adjacency[root].size() == 1 &&
                    edge_count == count - 1,
                  ExcMessage("Expected a tree rooted at one leaf."));
      if (system == V::System::arterial)
        network.nodes.at(offset + root).port = V::Port::arterial_inlet;
      else if (system == V::System::venous)
        network.nodes.at(offset + root).port = V::Port::venous_outlet;
      else if (system == V::System::portal)
        network.nodes.at(offset + root).port = V::Port::portal_inlet;
      std::set<std::size_t>   seen{root};
      std::queue<std::size_t> pending;
      pending.push(root);
      while (!pending.empty())
        {
          const auto a = pending.front();
          pending.pop();
          for (const auto b : adjacency[a])
            if (seen.insert(b).second)
              {
                pending.push(b);
                V::Vessel vessel;
                vessel.nodes = {{offset + a, offset + b}};
                vessel.radii = {{radius->GetTuple1(a), radius->GetTuple1(b)}};
                vessel.viscosity = viscosity;
                vessel.system    = system;
                network.vessels.emplace(network.vessels.size(), vessel);
              }
        }
      AssertThrow(seen.size() == count,
                  ExcMessage("Input tree is disconnected."));
      for (std::size_t i = 0; i < count; ++i)
        {
          const bool leaf = i != root && adjacency[i].size() == 1;
          if (leaf)
            network.terminals[offset + i] = {
              offset + i, V::invalid_id, system, 0, 1.};
          if (grow_flags->GetTuple1(i) != 0.)
            {
              AssertThrow(leaf,
                          ExcMessage("Grow must mark non-root leaf points."));
              selected.push_back(offset + i);
            }
        }
      AssertThrow(!selected.empty(),
                  ExcMessage("Each tree needs at least one Grow leaf."));
    }
#endif
  } // namespace

  LiverVascular::~LiverVascular() = default;

  LiverVascular::LiverVascular(const std::string &parameter_file)
    : settings_(std::make_unique<Settings>())
  {
    auto         &settings = *settings_;
    const auto    input    = std::filesystem::absolute(parameter_file);
    std::ifstream prm(input);
    AssertThrow(prm.good(), ExcMessage("Cannot open liver parameter file."));
    ParameterAcceptor::initialize(prm);
    for (auto *path : {&settings.arterial_grid,
                       &settings.venous_grid,
                       &settings.output_directory,
                       &settings.domain.name_of_grid})
      *path = (input.parent_path() / *path).lexically_normal().string();
    if (!settings.portal_grid.empty())
      settings.portal_grid = (input.parent_path() / settings.portal_grid)
                               .lexically_normal()
                               .string();
    if (!settings.companion_checkpoint.empty())
      settings.companion_checkpoint =
        (input.parent_path() / settings.companion_checkpoint)
          .lexically_normal()
          .string();
    AssertThrow(settings.growth.portal.enabled == !settings.portal_grid.empty(),
                ExcMessage(
                  "Supply Portal grid and enable Portal network together."));
  }

  int
  LiverVascular::run()
  {
    auto              &settings = *settings_;
    const auto         comm     = MPI_COMM_WORLD;
    const auto         rank     = Utilities::MPI::this_mpi_process(comm);
    bool               valid    = true;
    V::NetworkData     initial;
    std::vector<V::Id> arterial, venous, portal;
    if (rank == 0)
      try
        {
#ifdef DEAL_II_WITH_VTK
          read_tree(settings.arterial_grid,
                    V::System::arterial,
                    settings.growth.viscosity,
                    initial,
                    arterial);
          read_tree(settings.venous_grid,
                    V::System::venous,
                    settings.growth.viscosity,
                    initial,
                    venous);
          if (settings.growth.portal.enabled)
            read_tree(settings.portal_grid,
                      V::System::portal,
                      settings.growth.viscosity,
                      initial,
                      portal);
#else
          AssertThrow(false,
                      ExcMessage("The liver tutorial requires VTK support."));
#endif
          AssertThrow(!std::filesystem::exists(settings.output_directory),
                      ExcMessage("Output directory must be new."));
          std::filesystem::create_directories(settings.output_directory);
        }
      catch (const std::exception &error)
        {
          std::cerr << error.what() << '\n';
          valid = false;
        }
    AssertThrow(Utilities::MPI::min(static_cast<unsigned int>(valid), comm) ==
                  1,
                ExcMessage("Cannot prepare liver input and output files."));
    settings.growth.selected_terminals =
      Utilities::MPI::broadcast(comm, arterial, 0);
    settings.growth.venous.selected_terminals =
      Utilities::MPI::broadcast(comm, venous, 0);
    settings.growth.portal.selected_terminals =
      Utilities::MPI::broadcast(comm, portal, 0);
    ImmersX::Domain<3> domain(settings.domain, comm);
    AssertThrow(!settings.only_generate_mesh || settings.write_volume_mesh,
                ExcMessage("Only generate mesh requires Write volume mesh."));
    domain.prepare_grid();
    if (settings.write_volume_mesh)
      {
        bool mesh_written = true;
        if (rank == 0)
          try
            {
              std::ofstream mesh(
                std::filesystem::path(settings.output_directory) / "liver.msh");
              mesh.precision(17);
              GridOut().write_msh(domain.refinement_triangulation(), mesh);
              mesh_written = mesh.good();
            }
          catch (const std::exception &error)
            {
              std::cerr << error.what() << '\n';
              mesh_written = false;
            }
        AssertThrow(Utilities::MPI::min(mesh_written ? 1u : 0u, comm) == 1,
                    ExcMessage("Cannot write the prepared liver volume mesh."));
      }
    if (settings.only_generate_mesh)
      {
        if (rank == 0)
          std::cout << "Prepared liver volume cells: "
                    << domain.refinement_triangulation().n_active_cells()
                    << std::endl;
        return 0;
      }
    domain.finalize_grid();
    const auto reference_cell =
      ImmersX::detail::uniform_reference_cell(domain.triangulation());
    AssertThrow(reference_cell.has_value(),
                ExcMessage("The liver mesh is empty."));
    std::unique_ptr<Mapping<3>> mapping;
    if (reference_cell->is_simplex())
      mapping = std::make_unique<MappingFE<3>>(FE_SimplexP<3>(1));
    else if (reference_cell->is_hyper_cube())
      mapping = std::make_unique<MappingQ1<3>>();
    V::write_diagnostic_vtk(
      std::filesystem::path(settings.output_directory) / "initial-input",
      initial,
      V::validate_data(initial, Utilities::MPI::n_mpi_processes(comm)),
      comm);
    if (rank == 0)
      std::cout << "Initial input VTK: " << settings.output_directory
                << "/initial-input/" << std::endl;
    const auto monitoring = make_monitoring_state(settings, initial, comm);
    V::GenerationControl control;
    if (monitoring)
      {
        control.poll = [monitoring](const V::GenerationProgress &progress) {
          return poll_monitoring(*monitoring, progress);
        };
        if (monitoring->initial)
          control.checkpoint =
            [monitoring](const V::GenerationProgress &progress,
                         V::NetworkData               snapshot,
                         const bool                   stopping) {
              publish_checkpoint(*monitoring,
                                 progress,
                                 std::move(snapshot),
                                 stopping);
            };
      }
    V::GenerationResult result;
    if (settings.companion_checkpoint.empty())
      result = V::generate(domain.triangulation(),
                           *mapping,
                           initial,
                           settings.growth,
                           comm,
                           control);
    else
      {
        AssertThrow(
          settings.continuation_phase == "portal" ||
            settings.continuation_phase == "venous",
          ExcMessage("Companion continuation phase must be portal or venous."));
        const auto scale = V::mesh_length_scale(domain.triangulation(),
                                                settings.growth.length_scale,
                                                comm);
        const auto restored =
          V::load_network(settings.companion_checkpoint,
                          domain.triangulation(),
                          *mapping,
                          scale.physical_length(settings.growth.clearance,
                                                scale.maximum()),
                          comm);
        AssertThrow(
          Utilities::MPI::sum(static_cast<std::uint64_t>(
                                restored.territories.size() +
                                restored.terminal_pairs.size() +
                                restored.terminal_triplets.size()),
                              comm) == 0,
          ExcMessage(
            "A continuation checkpoint must be a network-only physical archive, not a completed compartment archive."));
        result = V::resume_companions(domain.triangulation(),
                                      *mapping,
                                      initial,
                                      restored.network,
                                      settings.growth,
                                      comm,
                                      settings.continuation_phase == "portal" ?
                                        V::System::portal :
                                        V::System::venous);
      }
    for (const auto &issue : result.validation.issues)
      std::cerr << "Rank " << rank << ": " << issue.entity << ' ' << issue.id
                << ": " << issue.message << '\n';
    const bool growth_valid =
      Utilities::MPI::min(result.validation.valid() ? 1u : 0u, comm) == 1;
    if (result.controlled_stop && monitoring && monitoring->initial)
      result.network = checkpoint_view(std::move(result.network), *monitoring);
    V::write_diagnostic_vtk(std::filesystem::path(settings.output_directory) /
                              (growth_valid ? "physical-vtk" :
                                              "invalid-result"),
                            result.network,
                            result.validation,
                            comm);
    if (!growth_valid)
      {
        DataOut<3> background;
        background.attach_triangulation(domain.triangulation());
        background.build_patches(*mapping);
        background.write_vtu_with_pvtu_record(
          settings.output_directory + "/invalid-result/", "liver", 0, comm);
        if (rank == 0)
          std::cout << "Invalid network VTK: " << settings.output_directory
                    << "/invalid-result/" << std::endl;
      }
    if (result.controlled_stop)
      return Utilities::MPI::max(monitoring && monitoring->deadline_requested ?
                                   1u :
                                   0u,
                                 comm) == 1 ?
               2 :
               1;
    AssertThrow(
      growth_valid,
      ExcMessage(
        "Liver vascular growth failed; diagnostic VTK output was saved."));

    V::save_network(std::filesystem::path(settings.output_directory) /
                      "network",
                    result.network,
                    result.territories,
                    result.terminal_pairs,
                    result.terminal_triplets,
                    comm);
    parallel::fullydistributed::Triangulation<1, 3> lines(comm);
    const auto                                      references =
      V::create_triangulation(result.network, result.discretization, lines);
    Vector<float> systems(lines.n_active_cells()),
      generated(lines.n_active_cells()), radii(lines.n_active_cells());
    for (const auto &cell : lines.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto  reference = V::physical_reference(cell->id(), references);
          const auto &vessel    = result.network.vessels.at(reference.vessel);
          const auto  index     = cell->active_cell_index();
          systems[index]        = static_cast<unsigned int>(vessel.system);
          generated[index]      = static_cast<unsigned int>(vessel.provenance);
          const double midpoint = .5 * (reference.begin + reference.end);
          radii[index] =
            (1. - midpoint) * vessel.radii[0] + midpoint * vessel.radii[1];
        }
    DataOut<1, 3> line_output;
    line_output.attach_triangulation(lines);
    line_output.add_data_vector(systems, "System");
    line_output.add_data_vector(generated, "Generated");
    line_output.add_data_vector(radii, "Radius");
    line_output.build_patches();
    line_output.write_vtu_with_pvtu_record(settings.output_directory + "/",
                                           "vessels",
                                           0,
                                           comm);
    DataOut<3> background_output;
    background_output.attach_triangulation(domain.triangulation());
    background_output.build_patches(*mapping);
    background_output.write_vtu_with_pvtu_record(
      settings.output_directory + "/", "liver", 0, comm);
    const auto table = [&](const std::string &name) {
      std::ofstream out;
      out.exceptions(std::ios::failbit | std::ios::badbit);
      out.open(std::filesystem::path(settings.output_directory) /
               (name + "-" + std::to_string(rank) + ".csv"));
      out << std::setprecision(17);
      return out;
    };
    {
      auto out = table("nodes");
      out << "id,x,y,z,port,provenance,pressure_Pa,boundary_inflow_m3_s\n";
      for (const auto &[id, node] : result.network.nodes)
        if (node.owner == rank)
          {
            out << id << ',' << node.position[0] << ',' << node.position[1]
                << ',' << node.position[2] << ','
                << static_cast<unsigned int>(node.port) << ','
                << static_cast<unsigned int>(node.provenance) << ',';
            if (const auto pressure = result.reference.pressures.find(id);
                pressure != result.reference.pressures.end())
              out << pressure->second;
            out << ',';
            const auto inflow = result.reference.boundary_inflows.find(id);
            out << (inflow == result.reference.boundary_inflows.end() ?
                      0. :
                      inflow->second)
                << '\n';
          }
    }
    {
      auto out = table("vessels");
      out
        << "id,node0,node1,radius0,radius1,viscosity,system,provenance,resistance_Pa_s_per_m3,flow_m3_s\n";
      for (const auto &[id, vessel] : result.network.vessels)
        if (vessel.owner == rank)
          {
            out << id << ',' << vessel.nodes[0] << ',' << vessel.nodes[1] << ','
                << vessel.radii[0] << ',' << vessel.radii[1] << ','
                << vessel.viscosity << ','
                << static_cast<unsigned int>(vessel.system) << ','
                << static_cast<unsigned int>(vessel.provenance) << ',';
            if (const auto reference = result.reference.vessels.find(id);
                reference != result.reference.vessels.end())
              out << reference->second.resistance << ','
                  << reference->second.flow;
            else
              out << ',';
            out << '\n';
          }
    }
    {
      auto out = table("terminals");
      out << "id,node,territory,system,demand\n";
      for (const auto &[id, terminal] : result.network.terminals)
        if (terminal.owner == rank)
          out << id << ',' << terminal.node << ',' << terminal.territory << ','
              << static_cast<unsigned int>(terminal.system) << ','
              << terminal.demand << '\n';
    }
    {
      auto out = table("pairs");
      out << "territory,arterial,venous,resistance\n";
      for (const auto &pair : result.terminal_pairs)
        out << pair.territory << ',' << pair.arterial << ',' << pair.venous
            << ',' << pair.resistance << '\n';
    }
    {
      auto out = table("triplets");
      out
        << "territory,arterial,portal,venous,arterial_resistance,portal_resistance,venous_resistance,arterial_flow,portal_flow,venous_flow,compartment_pressure\n";
      for (const auto &t : result.terminal_triplets)
        {
          const auto &reference = result.reference.territories.at(t.territory);
          out << t.territory << ',' << t.arterial << ',' << t.portal << ','
              << t.venous;
          for (double r : t.resistances)
            out << ',' << r;
          out << ',' << reference.arterial_flow << ',' << reference.portal_flow
              << ',' << reference.venous_flow << ','
              << reference.compartment_pressure << '\n';
        }
    }
    const auto pairs = Utilities::MPI::sum(result.terminal_pairs.size(), comm);
    const auto triplets =
      Utilities::MPI::sum(result.terminal_triplets.size(), comm);
    const auto vessels =
      Utilities::MPI::sum(static_cast<V::Id>(
                            std::count_if(result.network.vessels.begin(),
                                          result.network.vessels.end(),
                                          [rank](const auto &entry) {
                                            return entry.second.owner == rank;
                                          })),
                          comm);
    if (rank == 0)
      {
        std::ofstream summary(std::filesystem::path(settings.output_directory) /
                              "summary.csv");
        summary
          << "background_cells,vessels,new_pairs,volume_fraction,new_triplets\n"
          << domain.triangulation().n_global_active_cells() << ',' << vessels
          << ',' << pairs << ',' << result.tissue.volume_fraction << ','
          << triplets << '\n';
        std::cout << "Liver cells: "
                  << domain.triangulation().n_global_active_cells()
                  << ", physical vessels: " << vessels
                  << ", tissue pairs: " << pairs;
        if (settings.growth.portal.enabled)
          std::cout << ", tissue triplets: " << triplets;
        std::cout << '\n';
      }
    return 0;
  }
} // namespace ImmersX::Vascularization
