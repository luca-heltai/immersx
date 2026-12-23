// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <deal.II/base/mpi.h>

#include <deal.II/grid/grid_tools_cache.h>

#include <deal.II/numerics/data_out.h>

#include <immersx/config.h>
#include <immersx/core/sundials_ida_adapter.h>
#include <immersx/physics/dynamic_biot_semidiscrete.h>
#include <immersx/physics/metric_flow_x.h>
#include <immersx/physics/metric_flow_x_wall.h>

#include <filesystem>
#include <fstream>
#include <iostream>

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
    flow.initialize_params(filename);
    flow.setup();

    // Use the same time interval when projecting the Biot initial data.
    parameters.initial_time = time.initial_time;
    parameters.final_time   = time.final_time;
    DynamicBiotProblem<3> tissue(parameters, comm);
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
