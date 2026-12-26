// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on
// the deal.II library.
//
// ---------------------------------------------------------------------

#include <deal.II/base/config.h>

#include <deal.II/base/exceptions.h>
#include <deal.II/base/mpi.h>

#include <immersx/physics/elastodynamics.h>

#ifdef DEAL_II_WITH_SUNDIALS
#  include <immersx/core/sundials_ida_adapter.h>
#  include <immersx/physics/elastodynamics_semidiscrete.h>
#endif

#include <iostream>
#include <string>

using namespace ImmersX;
#include <immersx/io/utils.h>

namespace
{
#ifdef DEAL_II_WITH_SUNDIALS
  template <int dim, int spacedim = dim>
  void
  run_elastodynamics_adapter(const std::string &parameter_file)
  {
    ElastodynamicsParameters<dim, spacedim> parameters("/Elastodynamics/");
    auto &fixed_step = parameters.fixed_step_parameters;
    fixed_step.offer_theta_method();
    fixed_step.time_step_strategy = "trapezoidal";
    ParameterAcceptor linear_solver_parameters(
      "/Elastodynamics/IDA/Linear solver/");
    std::string linear_solver = "iterative";
    linear_solver_parameters.add_parameter(
      "Type",
      linear_solver,
      "IDA linear solver. UMFPACK requires one rank; MUMPS supports MPI. Direct solvers condense the kinematic rows.",
      ParameterAcceptor::prm,
      Patterns::Selection("iterative|umfpack|mumps"));
    initialize_parameters(parameter_file);

    ElastodynamicsSolver<dim, spacedim> problem(parameters);
    problem.make_grid();
    problem.setup_fe();

    AssertThrow(parameters.domain_parameters.triangulation_type !=
                    "fullydistributed" ||
                  parameters.n_refinement_cycles <= 1,
                ExcMessage(
                  "parallel::fullydistributed::Triangulation supports only one "
                  "elastodynamics adapter refinement cycle."));

    using FieldVector =
      typename ElastodynamicsSolver<dim, spacedim>::VectorType;
    using GlobalVector = ImmersXLA::MPI::BlockVector;
    using Adapter      = IDAAdapter<FieldVector, GlobalVector>;

    for (unsigned int cycle = 0; cycle < parameters.n_refinement_cycles;
         ++cycle)
      {
        problem.setup_system();
        problem.assemble_operators();
        problem.set_initial_conditions();

        Adapter adapter(parameters.time_parameters,
                        parameters.ida_parameters,
                        MPI_COMM_WORLD);
        if (linear_solver == "iterative")
          adapter.set_linear_solver(Adapter::LinearSolver::iterative);
        else if (linear_solver == "umfpack")
          adapter.set_linear_solver(Adapter::LinearSolver::umfpack);
        else if (linear_solver == "mumps")
          adapter.set_linear_solver(Adapter::LinearSolver::mumps);
        const auto fields = adapter.add(problem, "elastodynamics");
        adapter.set_output_step([&problem, &adapter, fields, &parameters](
                                  const double        time,
                                  const GlobalVector &state,
                                  const GlobalVector &state_dot,
                                  const unsigned int  step) {
          problem.accept_state(adapter.field(state,
                                             fields.fields().displacement),
                               adapter.field(state, fields.fields().velocity),
                               time,
                               step);
          if (!parameters.fixed_step_parameters.use_theta_method ||
              parameters.time_parameters.output_time_interval > 0.)
            problem.output_results();
          (void)step;
          (void)state_dot;
        });

        auto state     = adapter.make_state();
        auto state_dot = adapter.make_state();
        initialize_elastodynamics_adapter_state(
          adapter, fields, problem, state, state_dot);

        if (fixed_step.use_theta_method)
          adapter.solve_with_theta(state, state_dot, fixed_step, cycle);
        else
          adapter.solve(state, state_dot);
        if (problem.dof_handler().get_fe().reference_cell().is_hyper_cube())
          problem.compute_error();

        if (cycle + 1 < parameters.n_refinement_cycles)
          problem.refine_global();
      }

    if (problem.dof_handler().get_fe().reference_cell().is_hyper_cube() &&
        dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
      parameters.convergence_table.output_table(std::cout);
  }
#else
  template <int dim, int spacedim = dim>
  void
  run_elastodynamics_adapter(const std::string &)
  {
    AssertThrow(false,
                dealii::ExcMessage(
                  "elastodynamics_adapter requires deal.II with SUNDIALS "
                  "support."));
  }
#endif
} // namespace

int
main(int argc, char *argv[])
{
  using namespace dealii;

  try
    {
      Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);

      const std::string prm_file   = argc > 1 ? argv[1] : "parameters.prm";
      const auto        dimensions = get_dimension_parameters(prm_file);

      if (dimensions.dimension == 1 && dimensions.space_dimension == 1)
        run_elastodynamics_adapter<1, 1>(prm_file);
      else if (dimensions.dimension == 1 && dimensions.space_dimension == 2)
        run_elastodynamics_adapter<1, 2>(prm_file);
      else if (dimensions.dimension == 1 && dimensions.space_dimension == 3)
        run_elastodynamics_adapter<1, 3>(prm_file);
      else if (dimensions.dimension == 2 && dimensions.space_dimension == 2)
        run_elastodynamics_adapter<2, 2>(prm_file);
      else if (dimensions.dimension == 2 && dimensions.space_dimension == 3)
        run_elastodynamics_adapter<2, 3>(prm_file);
      else if (dimensions.dimension == 3 && dimensions.space_dimension == 3)
        run_elastodynamics_adapter<3, 3>(prm_file);
      else
        throw_unsupported_dimension_combination(dimensions);
    }
  catch (const std::exception &exc)
    {
      std::cerr << "Exception on processing: " << exc.what() << std::endl;
      return 1;
    }
  catch (...)
    {
      std::cerr << "Unknown exception!" << std::endl;
      return 1;
    }

  return 0;
}
