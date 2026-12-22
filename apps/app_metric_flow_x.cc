// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II
// library.
//
// ---------------------------------------------------------------------

#include <deal.II/base/mpi.h>

#include <immersx/config.h>

#ifdef IMMERSX_WITH_METRIC_FLOW_X

#  include <immersx/core/sundials_ida_adapter.h>
#  include <immersx/physics/metric_flow_x.h>

#  include <iostream>
#  include <stdexcept>
#  include <string>

namespace
{
  void
  run_metric_flow_x(const std::string &parameter_file)
  {
    using Problem      = MetricFlowX::BloodFlowSystem<1, 3>;
    using FieldVector  = MetricFlowX::VectorType;
    using GlobalVector = ImmersX::ImmersXLA::MPI::BlockVector;
    using Adapter      = ImmersX::IDAAdapter<FieldVector, GlobalVector>;

    Problem                         problem(MPI_COMM_WORLD);
    ImmersX::TimeIntervalParameters time_parameters("/", false);
    ImmersX::IDAParameters          ida_parameters(
      "/MetricFlowSystem<1, 3>/IDA parameters/", &time_parameters);
    ImmersX::FixedStepParameters fixed_step(
      "/MetricFlowSystem<1, 3>/Fixed step/");
    fixed_step.offer_theta_method(1.e-10);
    fixed_step.time_step_strategy = "trapezoidal";
    fixed_step.number_of_steps    = 10;
    problem.initialize_params(parameter_file);
    problem.setup();

    Adapter    adapter(time_parameters, ida_parameters, MPI_COMM_WORLD);
    const auto fields =
      adapter.add(ImmersX::metric_flow_x(problem), "blood-flow");

    auto state     = adapter.make_state();
    auto state_dot = adapter.make_state();
    problem.initialize_state(adapter.field(state, fields.fields().state),
                             time_parameters.initial_time);
    problem.initialize_state_derivative(adapter.field(state_dot,
                                                      fields.fields().state),
                                        time_parameters.initial_time);

    adapter.set_compute_consistent_initial_conditions(
      [&problem, &adapter, fields](const double  time,
                                   GlobalVector &state,
                                   GlobalVector &state_dot) {
        problem.initialize_state_derivative(
          adapter.field(state_dot, fields.fields().state), time);
        (void)state;
      });

    if (fixed_step.use_theta_method)
      {
        problem.open_output_files();
        adapter.set_output_step([&](double              time,
                                    const GlobalVector &y,
                                    const GlobalVector &rate,
                                    unsigned int) {
          if (time_parameters.output_time_interval > 0.)
            problem.write_output_step(time,
                                      adapter.field(y, fields.fields().state),
                                      &adapter.field(rate,
                                                     fields.fields().state));
        });
        auto  positive = adapter.make_state();
        auto &mask     = adapter.field(positive, fields.fields().state);
        for (const auto component :
             {Problem::Component::area, Problem::Component::area_trace})
          for (const auto i : problem.component_dofs(component))
            mask[i] = 2.;
        positive.compress(dealii::VectorOperation::insert);
        adapter.solve_with_theta(state, state_dot, fixed_step, 0, &positive);
      }
    else
      adapter.solve(state, state_dot);
  }
} // namespace

int
main(int argc, char *argv[])
{
  try
    {
      dealii::Utilities::MPI::MPI_InitFinalize mpi_initialization(argc,
                                                                  argv,
                                                                  1);
      if (argc != 2)
        throw std::invalid_argument("usage: metric_flow_x PARAMETER_FILE");

      run_metric_flow_x(argv[1]);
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

#else

int
main()
{
  return 0;
}

#endif // IMMERSX_WITH_METRIC_FLOW_X
