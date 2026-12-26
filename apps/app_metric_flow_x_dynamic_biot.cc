// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <deal.II/base/mpi.h>

#include <deal.II/grid/grid_tools_cache.h>

#include <deal.II/numerics/data_out.h>

#include <immersx/config.h>
#include <immersx/core/sundials_ida_adapter.h>
#include <immersx/physics/dynamic_biot_semidiscrete.h>
#include <immersx/physics/metric_flow_x.h>
#include <immersx/physics/metric_flow_x_starling.h>
#include <immersx/physics/metric_flow_x_wall.h>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>

#include "metric_flow_x_dynamic_biot_resolved.h"

namespace
{
  using namespace dealii;
  using namespace ImmersX;
  using Flow        = MetricFlowX::BloodFlowSystem<1, 3>;
  using FieldVector = MetricFlowX::VectorType;
  using State       = ImmersXLA::MPI::BlockVector;
  using Adapter     = IDAAdapter<FieldVector, State>;

  void
  run(const std::string &filename, const MPI_Comm comm)
  {
    Flow                   flow(comm);
    TimeIntervalParameters time("/", false);
    IDAParameters       ida("/MetricFlowSystem<1, 3>/IDA parameters/", &time);
    FixedStepParameters steps("/MetricFlowSystem<1, 3>/Fixed step/");
    steps.offer_theta_method();
    steps.time_step_strategy = "trapezoidal";
    steps.number_of_steps    = 10;
    DynamicBiotParameters<3>      parameters("/Dynamic Biot/");
    TensorProductLift<1, 2, 3, 3> wall_lift("/MetricFlowX vessel wall lift/");
    FiniteElementSpaceParameters<1, 3> multiplier_parameters(
      "/MetricFlowX multiplier space/", "auto");
    ParameterAcceptor linear(
      "/MetricFlowSystem<1, 3>/IDA parameters/Linear solver/");
    std::string linear_solver = "iterative";
    linear.add_parameter("Type",
                         linear_solver,
                         "Linear solver for the coupled Jacobian.",
                         ParameterAcceptor::prm,
                         Patterns::Selection("iterative|umfpack|mumps"));
    ParameterAcceptor geometry("/MetricFlowX Biot coupling/");
    std::string       tissue_domain = "extended";
    double            ghost_penalty = .05;
    geometry.add_parameter(
      "Tissue domain",
      tissue_domain,
      "Use the extended Biot tissue or exclude a straight cylindrical lumen.",
      ParameterAcceptor::prm,
      Patterns::Selection("extended|exclude_lumen|resolved_lumen"));
    geometry.add_parameter(
      "Ghost penalty",
      ghost_penalty,
      "Penalty multiplier on tissue faces adjacent to the cut.",
      ParameterAcceptor::prm,
      Patterns::Double(0.));
    unsigned int circumference_points = 16;
    geometry.add_parameter(
      "Circumference points",
      circumference_points,
      "Number of quadrature points around each reference wall section.",
      ParameterAcceptor::prm,
      Patterns::Integer(3));
    double wall_conductivity = 0., oncotic_pressure = 0.;
    geometry.add_parameter(
      "Wall hydraulic conductivity",
      wall_conductivity,
      "Hydraulic conductivity of the reference wall. Zero gives an impermeable wall.",
      ParameterAcceptor::prm,
      Patterns::Double(0.));
    geometry.add_parameter(
      "Oncotic pressure difference",
      oncotic_pressure,
      "Effective blood minus tissue oncotic pressure in the Starling law.");
    Application::ResolvedVesselParameters resolved_parameters;
    flow.initialize_params(filename);
    if (tissue_domain == "resolved_lumen")
      {
#ifdef IMMERSX_METRIC_FLOW_X_RESOLVED_LUMEN
        AssertThrow(
          wall_conductivity == 0. && oncotic_pressure == 0.,
          ExcMessage(
            "The resolved lumen uses pressure continuity across the open surface."));
        Application::run_resolved_lumen(resolved_parameters,
                                        parameters,
                                        time,
                                        ida,
                                        steps,
                                        linear_solver,
                                        comm);
        return;
#else
        AssertThrow(
          false,
          ExcMessage(
            "The resolved lumen requires a MetricFlowX package with MixedVessel."));
#endif
      }
    wall_lift.circumference_points = circumference_points;
    flow.setup();

    // Use the same time interval when projecting the Biot initial data.
    parameters.initial_time = time.initial_time;
    parameters.final_time   = time.final_time;
    DynamicBiotProblem<3> tissue(parameters, comm);
    if (tissue_domain == "exclude_lumen")
      {
        std::array<double, 3> low, high;
        low.fill(std::numeric_limits<double>::infinity());
        high.fill(-std::numeric_limits<double>::infinity());
        for (const auto &cell : flow.dof_handler().active_cell_iterators())
          if (cell->is_locally_owned())
            for (const auto vertex : cell->vertex_indices())
              {
                const auto                  point = cell->vertex(vertex);
                const std::array<double, 3> values{
                  {point[1], point[2], flow.reference_area(cell, point)}};
                for (unsigned int i = 0; i < values.size(); ++i)
                  {
                    low[i]  = std::min(low[i], values[i]);
                    high[i] = std::max(high[i], values[i]);
                  }
              }
        for (unsigned int i = 0; i < low.size(); ++i)
          {
            low[i]  = Utilities::MPI::min(low[i], comm);
            high[i] = Utilities::MPI::max(high[i], comm);
          }
        AssertThrow(
          low[0] == high[0] && low[1] == high[1] && low[2] == high[2] &&
            low[2] > 0.,
          ExcMessage(
            "Cylindrical exclusion requires a single x-aligned vessel of constant radius."));
        tissue.exclude_cylinder(Point<3>(0., low[0], low[1]),
                                std::sqrt(low[2] / numbers::PI),
                                ghost_penalty);
      }
    tissue.initialize();

    if (multiplier_parameters.finite_element == "auto")
      multiplier_parameters.finite_element =
        "FE_DGQ(" +
        std::to_string(flow.finite_element().base_element(0).degree) + ")";
    FiniteElementSpace<1, 3> multiplier_space(flow.triangulation(),
                                              multiplier_parameters);
    const auto               multiplier_view = multiplier_space.view();
    const auto               lambda          = multiplier_view.field("lambda");

    Adapter adapter(time, ida, comm);
    adapter.set_schur_primal_coupling();
    if (linear_solver == "umfpack")
      adapter.set_linear_solver(Adapter::LinearSolver::umfpack);
    else if (linear_solver == "mumps")
      adapter.set_linear_solver(Adapter::LinearSolver::mumps);

    const auto  tissue_handle = adapter.add(tissue, "tissue");
    const auto  flow_handle   = adapter.add(metric_flow_x(flow), "blood-flow");
    const auto &solid         = tissue_handle.fields();
    const auto &vessel        = flow_handle.fields();

    auto reference_area = flow.make_state();
    flow.interpolate_reference_area(reference_area);
    FieldVector reference;
    reference.reinit(flow.locally_owned_dofs(),
                     flow.locally_relevant_dofs(),
                     comm);
    reference = reference_area;
    reference.update_ghost_values();
    const auto radius = sqrt(frozen(vessel.area, reference) / numbers::PI);
    const auto reference_wall = lift(value(lambda), wall_lift, radius);
    GridTools::Cache<3> tissue_cache(tissue.dof_handler().get_triangulation(),
                                     tissue.mapping());
    const auto          supports =
      make_overlap_supports(IntegrationSupport<1, 3>(flow.triangulation()),
                            lambda.mapping(),
                            reference_wall.representative_quadrature(),
                            reference_wall.lifted_points(),
                            tissue_cache);
    const auto [projection, metric] =
      make_metric_flow_x_pressure_projection(lambda, supports.overlap);
    const auto coupling =
      adapter.add(metric_flow_x_wall_constraint<true>(
                    flow,
                    solid.displacement,
                    vessel,
                    lambda,
                    wall_lift,
                    radius,
                    supports,
                    projection,
                    metric,
                    solid.displacement.with_id(solid.velocity.id()),
                    {solid.displacement.id(),
                     solid.velocity.id(),
                     solid.total_pressure.id(),
                     solid.pore_pressure.id(),
                     vessel.state}),
                  "wall");

    const auto wall_exchange =
      add_starling_exchange(adapter,
                            flow,
                            vessel.state,
                            solid.pore_pressure,
                            coupling.fields().multiplier,
                            projection,
                            circumference_points,
                            wall_conductivity,
                            oncotic_pressure);

    auto state = adapter.make_state(), rate = adapter.make_state();
    initialize_dynamic_biot_adapter_state(
      adapter, tissue_handle, tissue, state, rate);
    flow.initialize_state(adapter.field(state, vessel.state),
                          time.initial_time);
    flow.initialize_state_derivative(adapter.field(rate, vessel.state),
                                     time.initial_time);
    auto  positive  = adapter.make_state();
    auto &flow_mask = adapter.field(positive, vessel.state);
    for (const auto component :
         {Flow::Component::area, Flow::Component::area_trace})
      for (const auto index : flow.component_dofs(component))
        flow_mask[index] = 2.;
    positive.compress(VectorOperation::insert);

    const auto &wall_pressure = coupling.fields().multiplier;
    State tissue_state(tissue.solution()), tissue_rate(tissue.initial_rate());
    const std::array<FieldId, 4> solid_ids{{solid.displacement.id(),
                                            solid.velocity.id(),
                                            solid.total_pressure.id(),
                                            solid.pore_pressure.id()}};
    const auto                   output_directory =
      std::filesystem::path(parameters.output_directory);
    std::filesystem::create_directories(output_directory);
    std::vector<std::pair<double, std::string>> records;
    std::ofstream                               exchange_history;
    if (wall_exchange && Utilities::MPI::this_mpi_process(comm) == 0)
      {
        exchange_history.open(output_directory / "wall_exchange.csv");
        exchange_history << "time,vessel_loss,tissue_gain,defect\n";
      }
    const unsigned int exchange_output_ok =
      !wall_exchange || Utilities::MPI::this_mpi_process(comm) != 0 ||
      exchange_history.good();
    AssertThrow(Utilities::MPI::min(exchange_output_ok, comm), ExcIO());
    flow.open_output_files();
    adapter.set_output_step([&](const double       t,
                                const State       &y,
                                const State       &ydot,
                                const unsigned int step) {
      auto pressure =
        metric_flow_x_pressure_provider(-1. * value(wall_pressure),
                                        adapter.field(y, wall_pressure),
                                        projection);
      flow.set_external_pressure_provider(std::move(pressure));
      flow.write_output_step(t,
                             adapter.field(y, vessel.state),
                             &adapter.field(ydot, vessel.state));
      flow.clear_external_pressure_provider();
      for (unsigned int i = 0; i < solid_ids.size(); ++i)
        {
          tissue_state.block(i) = adapter.field(y, solid_ids[i]);
          tissue_rate.block(i)  = adapter.field(ydot, solid_ids[i]);
        }
      if (wall_exchange)
        {
          const auto [vessel_loss, tissue_gain] =
            wall_exchange(t,
                          adapter.field(y, vessel.state),
                          adapter.field(y, solid.pore_pressure),
                          adapter.field(y, wall_pressure));
          if (Utilities::MPI::this_mpi_process(comm) == 0)
            exchange_history << std::setprecision(17) << t << ',' << vessel_loss
                             << ',' << tissue_gain << ','
                             << vessel_loss - tissue_gain << '\n';
        }
      tissue.accept_state(tissue_state, tissue_rate, t);
      const auto name =
        parameters.output_name + "_" + std::to_string(step) + ".vtu";
      tissue.output_results(name);
      if (Utilities::MPI::this_mpi_process(comm) == 0)
        {
          records.emplace_back(t, name);
          std::ofstream pvd(output_directory /
                            (parameters.output_name + ".pvd"));
          AssertThrow(pvd, ExcIO());
          DataOutBase::write_pvd_record(pvd, records);
        }
    });
    adapter.solver().get_constraint_vector = [&]() -> State & {
      return positive;
    };
    if (steps.use_theta_method)
      adapter.solve_with_theta(state, rate, steps, 0, &positive);
    else
      adapter.solve(state, rate);
  }
} // namespace

int
main(int argc, char **argv)
{
  try
    {
      dealii::Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
      AssertThrow(argc == 2,
                  dealii::ExcMessage(
                    "Usage: metric_flow_x_dynamic_biot input.prm"));
      run(argv[1], MPI_COMM_WORLD);
    }
  catch (const std::exception &error)
    {
      std::cerr << error.what() << std::endl;
      return 1;
    }
}
