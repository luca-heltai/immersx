// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II
// library.
//
// ---------------------------------------------------------------------

#include <deal.II/base/config.h>

#include <gtest/gtest.h>
#include <immersx/algebra/linear_algebra.h>
#include <immersx/algebra/local_preconditioner.h>
#include <immersx/core/sundials_ida_adapter.h>

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

using namespace ImmersX;

#ifdef DEAL_II_WITH_SUNDIALS

namespace
{
  using FieldVector  = ImmersXLA::MPI::Vector;
  using GlobalVector = ImmersXLA::MPI::BlockVector;
  using Adapter      = IDAAdapter<FieldVector, GlobalVector>;

  struct CountingMumpsMatrix
  {};

  struct CountingMumpsSolver
  {
    void
    analyze(const CountingMumpsMatrix &)
    {
      ++analysis_calls;
    }

    void
    factorize(const CountingMumpsMatrix &)
    {
      ++factorization_calls;
    }

    unsigned int analysis_calls      = 0;
    unsigned int factorization_calls = 0;
  };

  template <typename AdapterType>
  auto
  add_identity_field(AdapterType       &adapter,
                     const unsigned int size,
                     bool              *initial_output = nullptr,
                     bool              *early_residual = nullptr,
                     const MPI_Comm     communicator   = MPI_COMM_SELF)
  {
    return adapter.add(
      [=](auto &builder) {
        using Model = typename std::decay_t<decltype(builder)>::Model;

        dealii::IndexSet owned(size);
        if (dealii::Utilities::MPI::this_mpi_process(communicator) == 0)
          owned.add_range(0, size);
        owned.compress();
        const auto field = builder.differential_field("value", owned);

        typename Model::OperatorFactory identity_factory =
          [field](const auto &context) {
            const auto              &reference = context.state(field);
            typename Model::Operator result;
            result.reinit_range_vector = [reference](FieldVector &vector,
                                                     bool) {
              vector.reinit(reference);
            };
            result.reinit_domain_vector = result.reinit_range_vector;
            result.vmult                = [](FieldVector       &destination,
                              const FieldVector &source) {
              destination = source;
            };
            result.vmult_add = [](FieldVector       &destination,
                                  const FieldVector &source) {
              destination += source;
            };
            result.Tvmult     = result.vmult;
            result.Tvmult_add = result.vmult_add;
            return result;
          };

        builder.term(field, "identity")
          .residual(
            [field, initial_output, early_residual](const auto &context) {
              const auto &state     = context.state(field);
              const auto &state_dot = context.derivative(field);
              if (early_residual != nullptr && initial_output != nullptr &&
                  *initial_output == false)
                *early_residual = true;

              typename Model::Operation result;
              result.reinit_vector = [state](FieldVector &vector, bool) {
                vector.reinit(state);
              };
              result.apply = [state, state_dot](FieldVector &vector) {
                vector = state_dot;
                vector += state;
              };
              result.apply_add = [state, state_dot](FieldVector &vector) {
                FieldVector contribution;
                contribution.reinit(state);
                contribution = state_dot;
                contribution += state;
                vector += contribution;
              };
              return result;
            })
          .state(field, identity_factory)
          .derivative(field, identity_factory);
        return field;
      },
      "identity");
  }
} // namespace

TEST(DistributedIDA, SplitMumpsApiReusesSymbolicAnalysis)
{
  CountingMumpsMatrix matrix;
  CountingMumpsSolver solver;
  detail::analyze_and_factorize_mumps(solver, matrix, false);
  detail::analyze_and_factorize_mumps(solver, matrix, true);
  EXPECT_EQ(solver.analysis_calls, 1u);
  EXPECT_EQ(solver.factorization_calls, 2u);
}

TEST(DistributedIDA, ApplicationConsistentInitialConditions) // NOLINT
{
  TimeIntervalParameters time_parameters;
  FixedStepParameters    fixed_step_parameters;
  IDAParameters          ida_parameters;
  time_parameters.initial_time                     = 0.;
  time_parameters.final_time                       = 0.01;
  fixed_step_parameters.time_step                  = 0.01;
  time_parameters.output_time_interval             = 0.01;
  ida_parameters.initial_step_size                 = 0.01;
  ida_parameters.maximum_order                     = 1;
  ida_parameters.minimum_step_size                 = 1.e-6;
  ida_parameters.maximum_non_linear_iterations     = 10;
  ida_parameters.absolute_tolerance                = 1.e-6;
  ida_parameters.relative_tolerance                = 1.e-5;
  ida_parameters.maximum_non_linear_iterations_ic  = 5;
  ida_parameters.ls_norm_factor                    = 0.;
  ida_parameters.correction_type_at_initial_time   = "use_y_diff";
  ida_parameters.correction_type_after_restart     = "none";
  ida_parameters.ignore_algebraic_terms_for_errors = false;

  Adapter      adapter(time_parameters, ida_parameters, MPI_COMM_SELF);
  bool         initial_output     = false;
  bool         early_residual     = false;
  unsigned int callback_count     = 0;
  double       initial_state_norm = 0.;
  double       initial_dot_norm   = 0.;
  const auto   field =
    add_identity_field(adapter, 2, &initial_output, &early_residual);
  auto state = adapter.make_state();
  auto dot   = adapter.make_state();

  adapter.set_compute_consistent_initial_conditions(
    [&](const double time, GlobalVector &y, GlobalVector &y_dot) {
      EXPECT_DOUBLE_EQ(time, 0.);
      ++callback_count;
      adapter.field(y, field.fields())     = 2.;
      adapter.field(y_dot, field.fields()) = -2.;
    });
  adapter.set_output_step([&](const double,
                              const GlobalVector &y,
                              const GlobalVector &y_dot,
                              const unsigned int  step) {
    if (step == 0)
      {
        initial_output     = true;
        initial_state_norm = adapter.field(y, field.fields()).l2_norm();
        initial_dot_norm   = adapter.field(y_dot, field.fields()).l2_norm();
      }
  });

  EXPECT_GT(adapter.solve(state, dot), 0u);
  EXPECT_EQ(callback_count, 1u);
  EXPECT_TRUE(initial_output);
  EXPECT_FALSE(early_residual);
  EXPECT_DOUBLE_EQ(initial_state_norm, std::sqrt(8.));
  EXPECT_DOUBLE_EQ(initial_dot_norm, std::sqrt(8.));
}

TEST(DistributedIDA, CompleteParameterControls)
{
  TimeIntervalParameters   time;
  IDAParameters            parameters;
  dealii::ParameterHandler prm;
  parameters.declare_parameters(prm);
  prm.parse_input_from_string(R"(
subsection Running parameters
  set Maximum step size = 0.002
  set Maximum number of steps = 123
  set Maximum error test failures = 7
  set Maximum nonlinear convergence failures = 8
end
subsection Nonlinear solver
  set Convergence coefficient = 0.2
end
subsection Initial condition correction parameters
  set Maximum number of steps = 9
  set Maximum number of Jacobians = 6
  set Maximum number of backtracks = 12
  set Line search enabled = false
  set Correction type at initial time = use_y_diff
end
subsection Linear solver
  set Linear tolerance factor = 0.04
  set Difference quotient increment factor = 0.9
  set Linear solution scaling = false
end
)");
  const auto data = parameters.additional_data<GlobalVector>(time);
  EXPECT_DOUBLE_EQ(data.maximum_step_size, 0.002);
  EXPECT_EQ(data.maximum_number_of_steps, 123);
  EXPECT_EQ(data.maximum_error_test_failures, 7u);
  EXPECT_EQ(data.maximum_convergence_failures, 8u);
  EXPECT_DOUBLE_EQ(data.nonlinear_convergence_coefficient, 0.2);
  EXPECT_EQ(data.maximum_number_of_steps_ic, 9u);
  EXPECT_EQ(data.maximum_number_of_jacobians_ic, 6u);
  EXPECT_EQ(data.maximum_number_of_backtracks_ic, 12u);
  EXPECT_FALSE(data.line_search_enabled_ic);
  EXPECT_EQ(data.ic_type, Adapter::AdditionalData::use_y_diff);
  EXPECT_DOUBLE_EQ(data.linear_tolerance_factor, 0.04);
  EXPECT_DOUBLE_EQ(data.increment_factor, 0.9);
  EXPECT_FALSE(data.linear_solution_scaling);
  EXPECT_EQ(data.maximum_order, 1u);
  EXPECT_DOUBLE_EQ(data.absolute_tolerance, 1.e-4);
}

#  if defined(DEAL_II_WITH_MUMPS) && !defined(IMMERSX_USE_PETSC_LA)
TEST(DistributedIDA, BOTH_MumpsBlrFgmresSolvesCoupledDae)
{
  TimeIntervalParameters time;
  IDAParameters          parameters;
  time.initial_time                            = 0.;
  time.final_time                              = 0.02;
  time.output_time_interval                    = 0.01;
  parameters.initial_step_size                 = 0.005;
  parameters.maximum_step_size                 = 0.01;
  parameters.maximum_order                     = 1;
  parameters.absolute_tolerance                = 1.e-8;
  parameters.relative_tolerance                = 1.e-7;
  parameters.ignore_algebraic_terms_for_errors = false;
  parameters.nonlinear_convergence_coefficient = 1.e-4;

  const auto communicator = MPI_COMM_WORLD;
  const auto size = 2 * dealii::Utilities::MPI::n_mpi_processes(communicator);
  const auto owned =
    dealii::Utilities::MPI::create_evenly_distributed_partitioning(communicator,
                                                                   size);
  Adapter                        adapter(time, parameters, communicator);
  dealii::DynamicSparsityPattern sparsity(size, size, owned);
  for (const auto i : owned)
    {
      sparsity.add(i, i);
      sparsity.add(i, (i + 1) % size);
    }
  auto identity  = std::make_shared<ImmersXLA::MPI::SparseMatrix>();
  auto stiffness = std::make_shared<ImmersXLA::MPI::SparseMatrix>();
  identity->reinit(owned, owned, sparsity, communicator);
  stiffness->reinit(owned, owned, sparsity, communicator);
  for (const auto i : owned)
    {
      identity->set(i, i, 1.);
      stiffness->set(i, i, 2.);
      stiffness->set(i, (i + 1) % size, -1.);
    }
  identity->compress(dealii::VectorOperation::insert);
  stiffness->compress(dealii::VectorOperation::insert);
  const auto field = adapter.add(
    [owned, identity, stiffness](auto &builder) {
      using Model        = typename std::decay_t<decltype(builder)>::Model;
      const auto value   = builder.differential_field("value", owned);
      const auto mass    = builder.matrix_operator(*identity);
      const auto spatial = builder.matrix_operator(*stiffness);
      builder.term(value, "coupled decay")
        .residual([value, stiffness](const auto &context) {
          const auto               &state     = context.state(value);
          const auto               &state_dot = context.derivative(value);
          typename Model::Operation result;
          result.reinit_vector = [state](FieldVector &vector, bool) {
            vector.reinit(state);
          };
          result.apply = [state, state_dot, stiffness](FieldVector &vector) {
            stiffness->vmult(vector, state);
            vector += state_dot;
          };
          result.apply_add =
            [state, state_dot, stiffness](FieldVector &vector) {
              FieldVector contribution;
              contribution.reinit(state);
              stiffness->vmult(contribution, state);
              contribution += state_dot;
              vector += contribution;
            };
          return result;
        })
        .state(value, spatial)
        .derivative(value, mass);
      return value;
    },
    "coupled decay");
  adapter.set_linear_solver(Adapter::LinearSolver::mumps_blr_fgmres);
  adapter.set_mumps_blr_parameters(1.e-5);
  adapter.set_stop_at_output_times(true);
  auto state = adapter.make_state();
  auto dot   = adapter.make_state();
  state      = 1.;
  dot        = -1.;

  EXPECT_GT(adapter.solve(state, dot), 0u);
  const auto statistics = adapter.statistics();
  EXPECT_GT(statistics.jacobian_setups, 0u);
  EXPECT_GT(statistics.linear_solves, 0u);
  const auto &solution   = adapter.field(state, field.fields());
  const auto &derivative = adapter.field(dot, field.fields());
  // Every matrix row sums to one, including the rows coupled across ranks.
  // The all-ones initial state therefore decays as exp(-t).
  const double expected = std::exp(-time.final_time);
  for (const auto i : owned)
    {
      EXPECT_NEAR(solution[i], expected, 1.e-4);
      EXPECT_NEAR(derivative[i], -expected, 1.e-4);
    }
  FieldVector residual;
  residual.reinit(solution);
  stiffness->vmult(residual, solution);
  residual += derivative;
  EXPECT_LT(residual.l2_norm(), 1.e-8 * std::sqrt(static_cast<double>(size)));
}

#  endif

TEST(DistributedIDA, NativeSetupFailureThrows)
{
  TimeIntervalParameters time;
  IDAParameters          parameters;
  parameters.maximum_order = 6;
  Adapter adapter(time, parameters, MPI_COMM_SELF);
  add_identity_field(adapter, 1);
  auto y = adapter.make_state(), yp = adapter.make_state();
  y  = 1.;
  yp = -1.;
  EXPECT_THROW(adapter.solve(y, yp), dealii::ExceptionBase);
}

TEST(DistributedIDA, NativeWorkLimitThrows)
{
  TimeIntervalParameters time;
  IDAParameters          parameters;
  time.initial_time                  = 0.25;
  time.final_time                    = 0.35;
  time.output_time_interval          = 0.1;
  parameters.initial_step_size       = 1.e-4;
  parameters.maximum_step_size       = 1.e-4;
  parameters.maximum_number_of_steps = 2;
  Adapter adapter(time, parameters, MPI_COMM_SELF);
  add_identity_field(adapter, 1);
  auto y = adapter.make_state(), yp = adapter.make_state();
  y  = 1.;
  yp = -1.;
  adapter.set_output_step(
    [&](double t, const auto &, const auto &, unsigned int step) {
      if (step == 0)
        {
          EXPECT_DOUBLE_EQ(t, time.initial_time);
        }
    });
  EXPECT_THROW(adapter.solve(y, yp), dealii::ExceptionBase);
}

TEST(DistributedIDA, BackportedControlsAndConstraints) // NOLINT
{
  TimeIntervalParameters time;
  IDAParameters          parameters;
  time.final_time                              = 0.01;
  time.output_time_interval                    = 0.01;
  parameters.ignore_algebraic_terms_for_errors = false;
  Adapter    adapter(time, parameters, MPI_COMM_SELF);
  const auto field        = add_identity_field(adapter, 1);
  auto       state        = adapter.make_state();
  auto       dot          = adapter.make_state();
  auto       constraints  = adapter.make_state();
  state                   = 2.;
  dot                     = -2.;
  constraints             = 2.;
  auto data               = adapter.additional_data();
  data.maximum_step_size  = 0.001;
  data.initial_step_size  = 0.001;
  data.absolute_tolerance = 1.e-8;
  data.relative_tolerance = 1.e-8;
  adapter.set_additional_data(data);
  unsigned int setup_count      = 0;
  adapter.solver().custom_setup = [&](void *memory) {
    ++setup_count;
    EXPECT_EQ(memory, adapter.solver().get_ida_memory());
  };
  adapter.solver().get_constraint_vector = [&]() -> GlobalVector & {
    return constraints;
  };
  EXPECT_THROW(adapter.set_additional_data(data), dealii::ExceptionBase);
  EXPECT_GE(adapter.solve(state, dot), 10u);
  EXPECT_EQ(setup_count, 1u);
  EXPECT_NEAR(adapter.field(state, field.fields())[0],
              2. * std::exp(-time.final_time),
              1.e-6);
}

TEST(DistributedIDA, IDACalcICFallbackRemainsAvailable) // NOLINT
{
  TimeIntervalParameters time_parameters;
  FixedStepParameters    fixed_step_parameters;
  IDAParameters          ida_parameters;
  time_parameters.initial_time                     = 0.;
  time_parameters.final_time                       = 0.01;
  fixed_step_parameters.time_step                  = 0.01;
  time_parameters.output_time_interval             = 0.01;
  ida_parameters.initial_step_size                 = 0.01;
  ida_parameters.maximum_order                     = 1;
  ida_parameters.minimum_step_size                 = 1.e-6;
  ida_parameters.maximum_non_linear_iterations     = 10;
  ida_parameters.absolute_tolerance                = 1.e-6;
  ida_parameters.relative_tolerance                = 1.e-5;
  ida_parameters.maximum_non_linear_iterations_ic  = 5;
  ida_parameters.ls_norm_factor                    = 0.;
  ida_parameters.correction_type_at_initial_time   = "use_y_diff";
  ida_parameters.correction_type_after_restart     = "none";
  ida_parameters.ignore_algebraic_terms_for_errors = false;

  Adapter    adapter(time_parameters, ida_parameters, MPI_COMM_SELF);
  const auto field                     = add_identity_field(adapter, 2);
  auto       state                     = adapter.make_state();
  auto       dot                       = adapter.make_state();
  adapter.field(state, field.fields()) = 1.;
  double initial_dot_norm              = 0.;
  adapter.set_output_step([&](const double,
                              const GlobalVector &,
                              const GlobalVector &y_dot,
                              const unsigned int  step) {
    if (step == 0)
      initial_dot_norm = adapter.field(y_dot, field.fields()).l2_norm();
  });

  EXPECT_GT(adapter.solve(state, dot), 0u);
  EXPECT_NEAR(initial_dot_norm, std::sqrt(2.), 1.e-8);
}

TEST(DistributedIDA,
     ApplicationConsistentInitialConditionFailurePropagates) // NOLINT
{
  TimeIntervalParameters time_parameters;
  FixedStepParameters    fixed_step_parameters;
  IDAParameters          ida_parameters;
  time_parameters.final_time                      = 0.01;
  fixed_step_parameters.time_step                 = 0.01;
  time_parameters.output_time_interval            = 0.01;
  ida_parameters.initial_step_size                = 1.e-2;
  ida_parameters.maximum_order                    = 5;
  ida_parameters.minimum_step_size                = 1.e-6;
  ida_parameters.maximum_non_linear_iterations    = 10;
  ida_parameters.absolute_tolerance               = 1.e-6;
  ida_parameters.relative_tolerance               = 1.e-5;
  ida_parameters.maximum_non_linear_iterations_ic = 5;
  ida_parameters.ls_norm_factor                   = 0.;
  ida_parameters.correction_type_at_initial_time  = "use_y_diff";

  Adapter adapter(time_parameters, ida_parameters, MPI_COMM_SELF);
  auto    field = add_identity_field(adapter, 2);
  auto    state = adapter.make_state();
  auto    dot   = adapter.make_state();
  (void)field;
  adapter.set_compute_consistent_initial_conditions(
    [](const double, GlobalVector &, GlobalVector &) {
      throw std::runtime_error("consistent initial condition failure");
    });

  EXPECT_THROW(adapter.solve(state, dot), std::runtime_error);
}

TEST(DistributedIDA, NoneLeavesInitialConditionsUntouched) // NOLINT
{
  TimeIntervalParameters time_parameters;
  FixedStepParameters    fixed_step_parameters;
  IDAParameters          ida_parameters;
  time_parameters.initial_time                     = 0.;
  time_parameters.final_time                       = 0.01;
  fixed_step_parameters.time_step                  = 0.01;
  time_parameters.output_time_interval             = 0.01;
  ida_parameters.initial_step_size                 = 0.01;
  ida_parameters.maximum_order                     = 1;
  ida_parameters.minimum_step_size                 = 1.e-6;
  ida_parameters.maximum_non_linear_iterations     = 10;
  ida_parameters.absolute_tolerance                = 1.e-6;
  ida_parameters.relative_tolerance                = 1.e-5;
  ida_parameters.maximum_non_linear_iterations_ic  = 5;
  ida_parameters.ls_norm_factor                    = 0.;
  ida_parameters.correction_type_at_initial_time   = "none";
  ida_parameters.correction_type_after_restart     = "none";
  ida_parameters.ignore_algebraic_terms_for_errors = false;

  Adapter    adapter(time_parameters, ida_parameters, MPI_COMM_SELF);
  const auto field                     = add_identity_field(adapter, 2);
  auto       state                     = adapter.make_state();
  auto       dot                       = adapter.make_state();
  adapter.field(state, field.fields()) = 1.;
  bool   initial_output                = false;
  double initial_dot_norm              = 0.;
  adapter.set_output_step([&](const double,
                              const GlobalVector &,
                              const GlobalVector &y_dot,
                              const unsigned int  step) {
    if (step == 0)
      {
        initial_output   = true;
        initial_dot_norm = adapter.field(y_dot, field.fields()).l2_norm();
      }
  });

  EXPECT_GT(adapter.solve(state, dot), 0u);
  EXPECT_TRUE(initial_output);
  EXPECT_DOUBLE_EQ(initial_dot_norm, 0.);
}

namespace
{
  void
  check_resized_native_restart(const MPI_Comm communicator,
                               const bool     diagnostics = false)
  {
    TimeIntervalParameters time_parameters;
    FixedStepParameters    fixed_step_parameters;
    IDAParameters          ida_parameters;
    time_parameters.initial_time                     = 0.;
    time_parameters.final_time                       = 0.02;
    fixed_step_parameters.time_step                  = 0.01;
    time_parameters.output_time_interval             = 0.01;
    ida_parameters.initial_step_size                 = 0.01;
    ida_parameters.maximum_order                     = 1;
    ida_parameters.minimum_step_size                 = 1.e-6;
    ida_parameters.maximum_non_linear_iterations     = 10;
    ida_parameters.absolute_tolerance                = 1.e-6;
    ida_parameters.relative_tolerance                = 1.e-5;
    ida_parameters.maximum_non_linear_iterations_ic  = 5;
    ida_parameters.ls_norm_factor                    = 0.;
    ida_parameters.correction_type_at_initial_time   = "use_y_diff";
    ida_parameters.correction_type_after_restart     = "use_y_diff";
    ida_parameters.ignore_algebraic_terms_for_errors = false;
    ida_parameters.print_nonlinear_diagnostics       = diagnostics;

    Adapter    adapter(time_parameters, ida_parameters, communicator);
    const auto field =
      add_identity_field(adapter, 2, nullptr, nullptr, communicator);
    auto         state            = adapter.make_state();
    auto         dot              = adapter.make_state();
    unsigned int restart_count    = 0;
    unsigned int consistent_count = 0;
    unsigned int tolerance_builds = 0;
    adapter.set_local_tolerances(field.fields(), [&](FieldVector &values) {
      ++tolerance_builds;
      EXPECT_EQ(values.size(), tolerance_builds == 1 ? 2u : 3u);
      values = 1.e-6;
    });
    adapter.set_compute_consistent_initial_conditions(
      [&](const double, GlobalVector &y, GlobalVector &y_dot) {
        ++consistent_count;
        adapter.field(y, field.fields())     = 3.;
        adapter.field(y_dot, field.fields()) = -3.;
      });
    adapter.set_solver_should_restart(
      [&](const double, GlobalVector &y, GlobalVector &y_dot) {
        if (restart_count++ != 0)
          return false;
        dealii::IndexSet owned(3);
        if (dealii::Utilities::MPI::this_mpi_process(communicator) == 0)
          owned.add_range(0, 3);
        owned.compress();
        y.reinit(std::vector<dealii::IndexSet>{owned}, communicator);
        y_dot.reinit(std::vector<dealii::IndexSet>{owned}, communicator);
        return true;
      });

    auto                       &native         = adapter.solver();
    const auto                  original_solve = native.solve_with_jacobian;
    std::array<unsigned int, 2> map_checks{{0, 0}};
    native.solve_with_jacobian = [&](const GlobalVector &rhs,
                                     GlobalVector       &answer,
                                     const double        tolerance) {
      GlobalVector weights, domain, range;
      weights.reinit(rhs);
      adapter.current_jacobian().reinit_domain_vector(domain, false);
      adapter.current_jacobian().reinit_range_vector(range, false);
      auto view = Compatibility::SUNDIALS::internal::make_nvector_view(
        weights
#  if DEAL_II_SUNDIALS_VERSION_GTE(6, 0, 0)
        ,
        native.get_sun_context()
#  endif
      );
      EXPECT_EQ(IDAGetErrWeights(native.get_ida_memory(), view), IDA_SUCCESS);
      EXPECT_EQ(adapter.make_state().size(), 2u);
      EXPECT_EQ(domain.size(), rhs.size());
      EXPECT_EQ(range.size(), rhs.size());
      EXPECT_EQ(weights.size(), rhs.size());
      for (unsigned int b = 0; b < rhs.n_blocks(); ++b)
        {
          EXPECT_TRUE(domain.block(b).locally_owned_elements() ==
                      rhs.block(b).locally_owned_elements());
          EXPECT_TRUE(range.block(b).locally_owned_elements() ==
                      rhs.block(b).locally_owned_elements());
          EXPECT_TRUE(weights.block(b).locally_owned_elements() ==
                      rhs.block(b).locally_owned_elements());
        }
      const unsigned int phase = rhs.size() == 3 ? 1 : 0;
      EXPECT_EQ(rhs.size(), phase ? 3u : 2u);
      if (++map_checks[phase] == 1 &&
          dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
        std::cout << "RESTART_NATIVE_MAPS comm_size="
                  << dealii::Utilities::MPI::n_mpi_processes(communicator)
                  << " rhs=" << rhs.size() << " Jacobian=" << domain.size()
                  << " EWT=" << weights.size() << " descriptor=2" << std::endl;
      original_solve(rhs, answer, tolerance);
    };
    EXPECT_GT(adapter.solve(state, dot), 0u);
    EXPECT_GT(map_checks[0], 0u);
    EXPECT_GT(map_checks[1], 0u);
    EXPECT_GE(restart_count, 2u);
    EXPECT_EQ(consistent_count, 2u);
    EXPECT_EQ(tolerance_builds, 2u);
    EXPECT_EQ(state.block(0).size(), 3u);
    EXPECT_EQ(dot.block(0).size(), 3u);
  }

} // namespace
TEST(DistributedIDA, RestartCallbackPrecedesResetAndCanResizeState) // NOLINT
{
  check_resized_native_restart(MPI_COMM_SELF);
}
TEST(DistributedIDA, BOTH_RestartResizeUsesNativeWeightAndJacobianMaps)
{
  check_resized_native_restart(MPI_COMM_WORLD);
}

TEST(DistributedIDA, BOTH_RestartResizeDiagnosticsUseNativeWeights)
{
  check_resized_native_restart(MPI_COMM_WORLD, true);
}

TEST(DistributedIDA, MPI_StateDependentJacobianOwnsEvaluationState) // NOLINT
{
  using FieldVector  = ImmersXLA::MPI::Vector;
  using GlobalVector = ImmersXLA::MPI::BlockVector;
  using Adapter      = IDAAdapter<FieldVector, GlobalVector>;

  TimeIntervalParameters time_parameters;
  FixedStepParameters    fixed_step_parameters;
  IDAParameters          ida_parameters;
  time_parameters.initial_time = 0.;
  time_parameters.final_time   = 0.01;
  Adapter adapter(time_parameters,
                  ida_parameters,
                  MPI_COMM_WORLD,
                  [](const dealii::LinearOperator<GlobalVector> &,
                     const GlobalVector &,
                     GlobalVector &,
                     const double) {});

  const auto field = adapter.add(
    [](auto &builder) {
      dealii::IndexSet owned(2);
      owned.add_index(dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD));
      owned.compress();
      const auto value = builder.algebraic_field("value", owned);
      using Model      = typename std::decay_t<decltype(builder)>::Model;
      typename Model::OperatorFactory factory = [value](const auto &context) {
        const auto              &state = context.state(value);
        typename Model::Operator result;
        result.reinit_range_vector = [state](FieldVector &vector, bool) {
          vector.reinit(state);
        };
        result.reinit_domain_vector = result.reinit_range_vector;
        result.vmult                = [state](FieldVector       &destination,
                               const FieldVector &source) {
          destination = source;
          destination *= state(*state.locally_owned_elements().begin());
        };
        result.vmult_add = [state](FieldVector       &destination,
                                   const FieldVector &source) {
          FieldVector contribution;
          contribution.reinit(source);
          contribution = source;
          contribution *= state(*state.locally_owned_elements().begin());
          destination += contribution;
        };
        result.Tvmult     = result.vmult;
        result.Tvmult_add = result.vmult_add;
        return result;
      };
      builder.term(value, "state-dependent").state(value, factory);
      return value;
    },
    "state");

  auto state                           = adapter.make_state();
  auto state_dot                       = adapter.make_state();
  adapter.field(state, field.fields()) = 3.;
  adapter.solver().setup_jacobian(0., state, state_dot, 0.);

  auto source = adapter.make_state();
  auto result = adapter.make_state();
  source      = 1.;
  adapter.current_jacobian().vmult(result, source);
  const auto rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  EXPECT_EQ(adapter.field(state, field.fields())[rank], 3.);
  EXPECT_EQ(result.block(0)[rank], 3.);
}

TEST(DistributedIDA, MPI_MixedFieldDifferentialComponents) // NOLINT
{
  using FieldVector  = ImmersXLA::MPI::Vector;
  using GlobalVector = ImmersXLA::MPI::BlockVector;
  using Adapter      = IDAAdapter<FieldVector, GlobalVector>;

  ASSERT_EQ(dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD), 2u);

  TimeIntervalParameters time_parameters;
  FixedStepParameters    fixed_step_parameters;
  IDAParameters          ida_parameters;
  Adapter                adapter(time_parameters,
                  ida_parameters,
                  MPI_COMM_WORLD,
                  [](const dealii::LinearOperator<GlobalVector> &,
                     const GlobalVector &,
                     GlobalVector &,
                     const double) {});

  const auto field = adapter.add(
    [](auto &builder) {
      using Model = typename std::decay_t<decltype(builder)>::Model;

      const auto rank =
        dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
      dealii::IndexSet owned(4);
      owned.add_range(2 * rank, 2 * (rank + 1));
      owned.compress();

      dealii::IndexSet differential(4);
      if (rank == 0)
        differential.add_range(0, 2);
      differential.compress();

      const auto mixed = builder.field("mixed_state", owned, {}, differential);

      auto scaled_identity = [](const FieldVector &reference,
                                const double       scale) {
        typename Model::Operator result;
        result.reinit_range_vector = [reference](FieldVector &vector, bool) {
          vector.reinit(reference);
        };
        result.reinit_domain_vector = result.reinit_range_vector;
        result.vmult                = [scale](FieldVector       &destination,
                               const FieldVector &source) {
          destination = source;
          destination *= scale;
        };
        result.vmult_add = [scale](FieldVector       &destination,
                                   const FieldVector &source) {
          FieldVector contribution;
          contribution.reinit(source);
          contribution = source;
          contribution *= scale;
          destination += contribution;
        };
        result.Tvmult     = result.vmult;
        result.Tvmult_add = result.vmult_add;
        return result;
      };

      typename Model::OperatorFactory state_factory =
        [mixed, scaled_identity](const auto &context) {
          return scaled_identity(context.state(mixed), 1.);
        };
      typename Model::OperatorFactory derivative_factory =
        [mixed, scaled_identity](const auto &context) {
          return scaled_identity(context.state(mixed), 1.);
        };

      builder.term(mixed, "mixed-dae")
        .residual([mixed](const auto &context) {
          const auto               &state     = context.state(mixed);
          const auto               &state_dot = context.derivative(mixed);
          typename Model::Operation result;
          result.reinit_vector = [state](FieldVector &vector, bool) {
            vector.reinit(state);
          };
          result.apply = [state, state_dot](FieldVector &vector) {
            vector = state;
            vector += state_dot;
          };
          result.apply_add = [state, state_dot](FieldVector &vector) {
            FieldVector contribution;
            contribution.reinit(state);
            contribution = state;
            contribution += state_dot;
            vector += contribution;
          };
          return result;
        })
        .state(mixed, state_factory)
        .derivative(mixed, derivative_factory);

      return mixed;
    },
    "mixed");

  const auto mask = adapter.differential_components();
  EXPECT_EQ(mask.size(), 4u);
  const auto rank = dealii::Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  EXPECT_EQ(mask.is_element(0), rank == 0);
  EXPECT_EQ(mask.is_element(1), rank == 0);
  EXPECT_FALSE(mask.is_element(2));
  EXPECT_FALSE(mask.is_element(3));

  auto state     = adapter.make_state();
  auto state_dot = adapter.make_state();
  auto residual  = adapter.make_state();
  state          = 1.;
  state_dot      = 2.;
  adapter.solver().residual(0., state, state_dot, residual);
  const auto local_index = 2 * rank;
  EXPECT_EQ(adapter.field(residual, field.fields())[local_index], 3.);

  adapter.solver().setup_jacobian(0., state, state_dot, 3.);
  auto increment = adapter.make_state();
  auto action    = adapter.make_state();
  increment      = 1.;
  adapter.current_jacobian().vmult(action, increment);
  EXPECT_EQ(adapter.field(action, field.fields())[local_index], 4.);

  adapter.solver().setup_jacobian(0., state, state_dot, 4.);
  adapter.current_jacobian().vmult(action, increment);
  EXPECT_EQ(adapter.field(action, field.fields())[local_index], 5.);
}

TEST(DistributedIDA, BOTH_SchurRetainsDisplacementVelocityPath)
{
  using namespace dealii;
  using namespace ImmersX;
  const auto rank = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  const auto size = Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
  IndexSet   owned(size);
  owned.add_index(rank);
  DynamicSparsityPattern sparsity(size, size, owned);
  sparsity.add(rank, rank);
  auto mass = std::make_shared<ImmersXLA::MPI::SparseMatrix>();
  mass->reinit(owned, owned, sparsity, MPI_COMM_WORLD);
  mass->set(rank, rank, 1.);
  mass->compress(VectorOperation::insert);
  Adapter::Composition composition(MPI_COMM_WORLD);
  const auto           fields = composition.add(
    [owned, mass](auto &builder) {
      const auto u = builder.field("u", owned, owned);
      const auto v = builder.field("v", owned, owned);
      const auto lambda = builder.algebraic_field("lambda", owned, owned);
      auto       identity = builder.matrix_operator(*mass);
      builder.term(u, "kinematic")
        .derivative(u, identity)
        .state(v, -1. * identity);
      builder.term(v, "momentum")
        .derivative(v, identity)
        .state(lambda, identity);
      builder.term(lambda, "position").state(u, identity);
      const auto inverse = [](const auto &matrix, const auto &prototype) {
        return make_local_preconditioner<FieldVector,
                                                   ImmersXLA::MPI::SparseMatrix,
                                                   ImmersXLA::MPI::PreconditionJacobi>(
          matrix, prototype);
      };
      builder.preconditioner(u, inverse);
      builder.preconditioner(v, inverse);
      builder.saddle_point(lambda, {u, v}, identity);
      return std::array<FieldId, 3>{{u, v, lambda}};
    },
    "solid");
  auto state        = composition.make_state();
  auto dot          = composition.make_state();
  auto input        = composition.field(state, fields[2]);
  input             = 1.;
  auto       action = input;
  const auto schur  = composition.schur_operator(fields[2], state, &dot, 2.);
  schur.vmult(action, input);
  EXPECT_NEAR(action[rank], 0., 1.e-14);
  const auto coupled =
    composition.schur_operator(fields[2], state, &dot, 2., true);
  coupled.vmult(action, input);
  // For 2u-v=f_u, 2v+lambda=f_v, u=0, elimination gives S=1/4.
  EXPECT_NEAR(action[rank], 0.25, 1.e-14);
  coupled.Tvmult(action, input);
  EXPECT_NEAR(action[rank], 0.25, 1.e-14);

  auto rhs                          = composition.make_state();
  composition.field(rhs, fields[0]) = 1.;
  composition.field(rhs, fields[1]) = 2.;
  composition.field(rhs, fields[2]) = 3.;
  auto       solution               = composition.make_state();
  const auto inverse                = composition.schur_preconditioner(
    fields[2], state, &dot, 2., 100, 1.e-12, true);
  inverse.vmult(solution, rhs);
  EXPECT_NEAR(composition.field(solution, fields[0])[rank], 3., 1.e-12);
  EXPECT_NEAR(composition.field(solution, fields[1])[rank], 5., 1.e-12);
  EXPECT_NEAR(composition.field(solution, fields[2])[rank], -8., 1.e-12);
  inverse.Tvmult(solution, rhs);
  EXPECT_NEAR(composition.field(solution, fields[0])[rank], 4., 1.e-12);
  EXPECT_NEAR(composition.field(solution, fields[1])[rank], 3., 1.e-12);
  EXPECT_NEAR(composition.field(solution, fields[2])[rank], -7., 1.e-12);
}

TEST(DistributedIDA, BOTH_LinearizationRetainsEachMatrixAtItsEvaluationPoint)
{
  using namespace dealii;
  using namespace ImmersX;
  const auto rank = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  const auto size = Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
  IndexSet   owned(size);
  owned.add_index(rank);
  DynamicSparsityPattern sparsity(size, size, owned);
  sparsity.add(rank, rank);
  auto mass = std::make_shared<ImmersXLA::MPI::SparseMatrix>();
  mass->reinit(owned, owned, sparsity, MPI_COMM_WORLD);
  mass->set(rank, rank, 1.);
  mass->compress(VectorOperation::insert);
  unsigned int         factories = 0, materializations = 0;
  Adapter::Composition composition(MPI_COMM_WORLD);
  const auto           fields = composition.add(
    [owned, mass, rank, &factories, &materializations](auto &builder) {
      const auto u = builder.field("u", owned, owned);
      const auto v = builder.field("v", owned, owned);
      const auto lambda = builder.algebraic_field("lambda", owned, owned);
      using Model = typename std::decay_t<decltype(builder)>::Model;
      const auto factory = [&](const double sign) {
        return typename Model::MatrixOperatorFactory(
          [mass, rank, u, sign, &factories, &materializations](
            const auto &context) {
            ++factories;
            const double scale =
              sign * (1. + context.time() + context.state(u)[rank]);
            auto op = matrix_operator<FieldVector>(*mass);
            op.materialize = [mass, rank, scale, &materializations]() {
              ++materializations;
              mass->set(rank, rank, scale);
              mass->compress(VectorOperation::insert);
              return mass;
            };
            return op;
          });
      };
      auto identity = builder.matrix_operator(*mass);
      builder.term(u, "kinematic")
        .derivative(u, factory(1.))
        .state(v, factory(-1.));
      builder.term(v, "momentum")
        .derivative(v, factory(1.))
        .state(lambda, factory(1.));
      builder.term(lambda, "position").state(u, factory(1.));
      const auto inverse = [](const auto &matrix, const auto &prototype) {
        return make_local_preconditioner<FieldVector,
                                                   ImmersXLA::MPI::SparseMatrix,
                                                   ImmersXLA::MPI::PreconditionJacobi>(
          matrix, prototype);
      };
      builder.preconditioner(u, inverse);
      builder.preconditioner(v, inverse);
      builder.saddle_point(lambda, {u, v}, identity);
      return std::array<FieldId, 3>{{u, v, lambda}};
    },
    "solid");
  auto state    = composition.make_state();
  auto dot      = composition.make_state();
  auto snapshot = composition.make_snapshot(0., state, dot, true);
  EXPECT_EQ(factories, 5u);
  EXPECT_EQ(materializations, 5u);
  auto input        = composition.field(state, fields[2]);
  input             = 1.;
  auto       action = input;
  const auto schur  = composition.schur_operator(
    fields[2], state, &dot, 2., false, snapshot.get());
  schur.vmult(action, input);
  EXPECT_NEAR(action[rank], 0., 1.e-14);
  const auto coupled = composition.schur_operator(
    fields[2], state, &dot, 2., true, snapshot.get());
  coupled.vmult(action, input);
  // For 2u-v=f_u, 2v+lambda=f_v, u=0, elimination gives S=1/4.
  EXPECT_NEAR(action[rank], 0.25, 1.e-14);
  coupled.Tvmult(action, input);
  EXPECT_NEAR(action[rank], 0.25, 1.e-14);

  auto rhs                          = composition.make_state();
  composition.field(rhs, fields[0]) = 1.;
  composition.field(rhs, fields[1]) = 2.;
  composition.field(rhs, fields[2]) = 3.;
  auto       solution               = composition.make_state();
  const auto inverse                = composition.schur_preconditioner(
    fields[2], state, &dot, 2., 100, 1.e-12, true, snapshot.get());
  inverse.vmult(solution, rhs);
  EXPECT_NEAR(composition.field(solution, fields[0])[rank], 3., 1.e-12);
  EXPECT_NEAR(composition.field(solution, fields[1])[rank], 5., 1.e-12);
  EXPECT_NEAR(composition.field(solution, fields[2])[rank], -8., 1.e-12);
  inverse.Tvmult(solution, rhs);
  EXPECT_NEAR(composition.field(solution, fields[0])[rank], 4., 1.e-12);
  EXPECT_NEAR(composition.field(solution, fields[1])[rank], 3., 1.e-12);
  EXPECT_NEAR(composition.field(solution, fields[2])[rank], -7., 1.e-12);
  auto global =
    composition.jacobian(snapshot->context, 2., &snapshot->linearization);
  auto vector = composition.make_state();
  vector      = 1.;
  global.vmult(solution, vector);
  EXPECT_NEAR(solution.block(0)[rank], 1., 1.e-12);
  const auto monolithic = composition.monolithic_matrix(
    composition.block_matrix(snapshot->state_storage,
                             &snapshot->derivative_storage,
                             2.,
                             0.,
                             &snapshot->linearization));
  const auto flat_input  = composition.pack(vector);
  auto       flat_action = flat_input;
  monolithic.vmult(flat_action, flat_input);
  flat_action -= composition.pack(solution);
  EXPECT_LT(flat_action.l2_norm(), 1.e-12);
  global.Tvmult(solution, vector);
  EXPECT_EQ(factories, 5u);
  EXPECT_EQ(materializations, 5u);

  composition.field(state, fields[0]) = 1.;
  auto next = composition.make_snapshot(1., state, dot, true);
  EXPECT_EQ(factories, 10u);
  EXPECT_EQ(materializations, 10u);
  const auto next_global =
    composition.jacobian(next->context, 4., &next->linearization);
  next_global.vmult(solution, vector);
  EXPECT_NEAR(solution.block(0)[rank], 9., 1.e-12);
  // Neither native matrix mutation nor a later setup changes the older point.
  global.vmult(solution, vector);
  EXPECT_NEAR(solution.block(0)[rank], 1., 1.e-12);
  coupled.vmult(action, input);
  EXPECT_NEAR(action[rank], 0.25, 1.e-14);
  coupled.Tvmult(action, input);
  EXPECT_NEAR(action[rank], 0.25, 1.e-14);
  EXPECT_EQ(factories, 10u);
  EXPECT_EQ(materializations, 10u);
}

TEST(DistributedIDA, BOTH_ImmutableSingleOperatorMaterializesIntoBlock)
{
  using namespace dealii;
  using namespace ImmersX;
  const auto rank = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  const auto size = Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
  IndexSet   owned(size);
  owned.add_index(rank);
  DynamicSparsityPattern sparsity(size, size, owned);
  sparsity.add(rank, rank);
  auto matrix = std::make_shared<ImmersXLA::MPI::SparseMatrix>();
  matrix->reinit(owned, owned, sparsity, MPI_COMM_WORLD);
  matrix->set(rank, rank, 2. + rank);
  matrix->compress(VectorOperation::insert);

  unsigned int         materialize_calls = 0, materialize_into_calls = 0;
  Adapter::Composition composition(MPI_COMM_WORLD);
  const auto           field = composition.add(
    [owned, matrix, &materialize_calls, &materialize_into_calls](
      auto &builder) {
      const auto u = builder.field("u", owned, owned);
      using Model  = typename std::decay_t<decltype(builder)>::Model;
      typename Model::MatrixOperatorFactory factory =
        [matrix, &materialize_calls, &materialize_into_calls](const auto &) {
          auto op        = matrix_operator<FieldVector>(matrix);
          op.immutable   = true;
          op.materialize = [matrix, &materialize_calls]() {
            ++materialize_calls;
            return detail::clone_matrix(*matrix);
          };
          op.materialize_into = [matrix, &materialize_into_calls](auto &dst) {
            ++materialize_into_calls;
            detail::copy_matrix(dst, *matrix);
          };
          return op;
        };
      builder.term(u, "fixed diagonal").state(u, std::move(factory));
      return u;
    },
    "immutable materialization");

  auto       state  = composition.make_state();
  const auto blocks = composition.block_matrix(state);
  EXPECT_EQ(materialize_calls, 0u);
  EXPECT_EQ(materialize_into_calls, 1u);
  EXPECT_DOUBLE_EQ(blocks.block(0, 0).el(rank, rank), 2. + rank);
  (void)field;
}

TEST(DistributedIDA, BOTH_ImmutableStateAndDerivativeSumMaterializesIntoBlock)
{
  using namespace dealii;
  using namespace ImmersX;
  const auto rank = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  const auto size = Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
  IndexSet   owned(size);
  owned.add_index(rank);

  const auto make_matrix = [&](const bool add_off_diagonal) {
    DynamicSparsityPattern sparsity(size, size, owned);
    sparsity.add(rank, rank);
    if (add_off_diagonal && size > 1)
      sparsity.add(rank, (rank + 1) % size);
    auto matrix = std::make_shared<ImmersXLA::MPI::SparseMatrix>();
    matrix->reinit(owned, owned, sparsity, MPI_COMM_WORLD);
    return matrix;
  };
  const auto state_matrix = make_matrix(false);
  state_matrix->set(rank, rank, 2. + rank);
  state_matrix->compress(VectorOperation::insert);
  const auto derivative_matrix = make_matrix(true);
  derivative_matrix->set(rank, rank, 5. + rank);
  if (size > 1)
    derivative_matrix->set(rank, (rank + 1) % size, -1.);
  derivative_matrix->compress(VectorOperation::insert);

  unsigned int state_materialize_calls = 0, state_materialize_into_calls = 0;
  unsigned int derivative_materialize_calls      = 0,
               derivative_materialize_into_calls = 0;
  Adapter::Composition composition(MPI_COMM_WORLD);
  composition.add(
    [&](auto &builder) {
      using Model  = typename std::decay_t<decltype(builder)>::Model;
      const auto u = builder.differential_field("u", owned);
      const typename Model::MatrixOperatorFactory state_factory =
        [state_matrix, &state_materialize_calls, &state_materialize_into_calls](
          const auto &) {
          const std::shared_ptr<const ImmersXLA::MPI::SparseMatrix> source =
            state_matrix;
          auto op        = matrix_operator<FieldVector>(source);
          op.materialize = [source, &state_materialize_calls]() {
            ++state_materialize_calls;
            return detail::clone_matrix(*source);
          };
          op.materialize_into =
            [source, &state_materialize_into_calls](auto &destination) {
              ++state_materialize_into_calls;
              detail::copy_matrix(destination, *source);
            };
          return op;
        };
      const typename Model::MatrixOperatorFactory derivative_factory =
        [derivative_matrix,
         &derivative_materialize_calls,
         &derivative_materialize_into_calls](const auto &) {
          const std::shared_ptr<const ImmersXLA::MPI::SparseMatrix> source =
            derivative_matrix;
          auto op        = matrix_operator<FieldVector>(source);
          op.materialize = [source, &derivative_materialize_calls]() {
            ++derivative_materialize_calls;
            return detail::clone_matrix(*source);
          };
          op.materialize_into =
            [source, &derivative_materialize_into_calls](auto &destination) {
              ++derivative_materialize_into_calls;
              detail::copy_matrix(destination, *source);
            };
          return op;
        };
      builder.term(u, "state and rate")
        .state(u, state_factory)
        .derivative(u, derivative_factory);
      return u;
    },
    "immutable matrix sum");

  const auto state  = composition.make_state();
  const auto dot    = composition.make_state();
  const auto blocks = composition.block_matrix(state, &dot, 3.);
  EXPECT_EQ(state_materialize_calls, 0u);
  EXPECT_EQ(state_materialize_into_calls, 0u);
  EXPECT_EQ(derivative_materialize_calls, 0u);
  EXPECT_EQ(derivative_materialize_into_calls, 0u);
  EXPECT_DOUBLE_EQ(blocks.block(0, 0).el(rank, rank), 17. + 4. * rank);
  if (size > 1)
    {
      EXPECT_DOUBLE_EQ(blocks.block(0, 0).el(rank, (rank + 1) % size), -3.);
    }
}

TEST(DistributedIDA, BOTH_LinearizationRetainsMixedMatrixAndMatrixFreeTerms)
{
  using namespace dealii;
  const auto rank = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
  const auto size = Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
  IndexSet   owned(size);
  owned.add_index(rank);
  DynamicSparsityPattern sparsity(size, size, owned);
  sparsity.add(rank, rank);
  auto native = std::make_shared<ImmersXLA::MPI::SparseMatrix>();
  native->reinit(owned, owned, sparsity, MPI_COMM_WORLD);
  unsigned int           factories = 0, materializations = 0, actions = 0;
  TimeIntervalParameters time_parameters;
  IDAParameters          ida_parameters;
  Adapter    adapter(time_parameters, ida_parameters, MPI_COMM_WORLD);
  const auto field = adapter.add(
    [&](auto &builder) {
      using Model  = typename std::decay_t<decltype(builder)>::Model;
      const auto u = builder.field("u", owned, owned);
      typename Model::MatrixOperatorFactory matrix_factory =
        [native, rank, u, &factories, &materializations](const auto &context) {
          ++factories;
          native->set(rank, rank, 1. + context.time() + context.state(u)[rank]);
          native->compress(VectorOperation::insert);
          auto       op          = matrix_operator<FieldVector>(*native);
          const auto materialize = op.materialize;
          op.materialize         = [materialize, &materializations]() {
            ++materializations;
            return materialize();
          };
          return op;
        };
      typename Model::OperatorFactory matrix_free =
        [u, rank, &factories, &actions](const auto &context) {
          ++factories;
          const double scale = 2. + context.time() + context.state(u)[rank];
          auto         op    = identity_operator<FieldVector>(
            [reference = context.state(u)](FieldVector &v, const bool) {
              v.reinit(reference);
            });
          op.vmult = [scale, &actions](FieldVector       &dst,
                                       const FieldVector &src) {
            ++actions;
            dst = src;
            dst *= scale;
          };
          op.Tvmult    = op.vmult;
          op.vmult_add = [scale, &actions](FieldVector       &dst,
                                           const FieldVector &src) {
            ++actions;
            dst.add(scale, src);
          };
          op.Tvmult_add = op.vmult_add;
          return op;
        };
      builder.term(u, "explicit").state(u, matrix_factory);
      builder.term(u, "matrix-free").state(u, matrix_free);
      builder.term(u, "mass").derivative(u, matrix_factory);
      return u;
    },
    "mixed");
  auto state = adapter.make_state();
  auto dot   = adapter.make_state();
  adapter.solver().setup_jacobian(0., state, dot, 2.);
  EXPECT_EQ(factories, 3u);
  EXPECT_EQ(materializations, 2u);
  const auto op     = adapter.current_jacobian();
  auto       input  = adapter.make_state();
  auto       output = adapter.make_state();
  input             = 1.;
  op.vmult(output, input);
  EXPECT_NEAR(output.block(0)[rank], 5., 1.e-12);
  op.Tvmult(output, input);
  EXPECT_NEAR(output.block(0)[rank], 5., 1.e-12);
  EXPECT_EQ(actions, 2u);
  EXPECT_EQ(materializations, 2u);
  adapter.field(state, field.fields()) = 3.;
  adapter.solver().setup_jacobian(2., state, dot, 4.);
  const auto next = adapter.current_jacobian();
  next.vmult(output, input);
  EXPECT_NEAR(output.block(0)[rank], 37., 1.e-12);
  op.vmult(output, input);
  EXPECT_NEAR(output.block(0)[rank], 5., 1.e-12);
  EXPECT_EQ(factories, 6u);
  EXPECT_EQ(materializations, 4u);
  EXPECT_EQ(actions, 4u);
}

#  ifdef DEAL_II_WITH_UMFPACK
TEST(DistributedIDA, SerialUMFPACKRetainsFactoriesAtEachLinearization)
{
  using namespace dealii;
  TimeIntervalParameters time_parameters;
  IDAParameters          ida_parameters;
  Adapter adapter(time_parameters, ida_parameters, MPI_COMM_SELF);
  adapter.set_serial_direct_solver();
  IndexSet owned(1);
  owned.add_index(0);
  DynamicSparsityPattern sparsity(1, 1);
  sparsity.add(0, 0);
  auto native = std::make_shared<ImmersXLA::MPI::SparseMatrix>();
  native->reinit(owned, owned, sparsity, MPI_COMM_SELF);
  unsigned int factories = 0, materializations = 0;
  const auto   field    = adapter.add([&](auto &builder) {
    using Model        = typename std::decay_t<decltype(builder)>::Model;
    const auto u       = builder.differential_field("u", owned);
    const auto factory = [&](const bool derivative) {
      return typename Model::MatrixOperatorFactory(
        [native, u, derivative, &factories, &materializations](
          const auto &context) {
          ++factories;
          const double coefficient =
            derivative ? 2. + context.derivative(u)[0] :
                              1. + context.time() + context.state(u)[0];
          native->set(0, 0, coefficient);
          native->compress(VectorOperation::insert);
          auto op        = matrix_operator<FieldVector>(*native);
          op.materialize = [native, &materializations]() {
            ++materializations;
            return native;
          };
          return op;
        });
    };
    builder.term(u, "state-and-rate")
      .state(u, factory(false))
      .derivative(u, factory(true));
    return u;
  });
  auto         state    = adapter.make_state();
  auto         dot      = adapter.make_state();
  auto         rhs      = adapter.make_state();
  auto         solution = adapter.make_state();
  auto         action   = adapter.make_state();
  state                 = 3.;
  dot                   = 2.;
  rhs                   = 26.;
  adapter.solver().setup_jacobian(1., state, dot, 2.);
  EXPECT_EQ(factories, 2u);
  EXPECT_EQ(materializations, 2u);
  const auto first_jacobian = adapter.current_jacobian();
  adapter.solver().solve_with_jacobian(rhs, solution, 1.e-12);
  EXPECT_NEAR(adapter.field(solution, field.fields())[0], 2., 1.e-12);
  adapter.current_jacobian().vmult(action, solution);
  action -= rhs;
  EXPECT_LT(action.l2_norm(), 1.e-12);
  EXPECT_EQ(factories, 2u);
  EXPECT_EQ(materializations, 2u);
  state = -1.;
  dot   = 1.;
  rhs   = 22.;
  adapter.solver().setup_jacobian(2., state, dot, 3.);
  EXPECT_EQ(factories, 4u);
  EXPECT_EQ(materializations, 4u);
  adapter.solver().solve_with_jacobian(rhs, solution, 1.e-12);
  EXPECT_NEAR(adapter.field(solution, field.fields())[0], 2., 1.e-12);
  adapter.current_jacobian().vmult(action, solution);
  action -= rhs;
  EXPECT_LT(action.l2_norm(), 1.e-12);
  solution = 1.;
  first_jacobian.vmult(action, solution);
  EXPECT_NEAR(adapter.field(action, field.fields())[0], 13., 1.e-12);
}

TEST(DistributedIDA, SerialUMFPACKRejectsMatrixFreeJacobian)
{
  TimeIntervalParameters time_parameters;
  IDAParameters          ida_parameters;
  Adapter adapter(time_parameters, ida_parameters, MPI_COMM_SELF);
  adapter.set_serial_direct_solver();
  add_identity_field(adapter, 1);
  auto state = adapter.make_state();
  auto dot   = adapter.make_state();
  EXPECT_THROW(adapter.solver().setup_jacobian(0., state, dot, 1.),
               dealii::ExceptionBase);
}

TEST(DistributedIDA, SerialUMFPACKSolvesCurrentDAEJacobian)
{
  using namespace dealii;
  TimeIntervalParameters time_parameters;
  IDAParameters          ida_parameters;
  Adapter adapter(time_parameters, ida_parameters, MPI_COMM_SELF);
  adapter.set_serial_direct_solver();
  IndexSet owned(1);
  owned.add_index(0);
  DynamicSparsityPattern sparsity(1, 1);
  sparsity.add(0, 0);
  auto mass = std::make_shared<ImmersXLA::MPI::SparseMatrix>();
  mass->reinit(owned, owned, sparsity, MPI_COMM_SELF);
  mass->set(0, 0, 1.);
  mass->compress(VectorOperation::insert);
  const auto fields =
    adapter
      .add([owned, mass](auto &builder) {
        using Model         = typename std::decay_t<decltype(builder)>::Model;
        const auto u        = builder.field("u", owned, owned);
        const auto v        = builder.field("v", owned, owned);
        const auto lambda   = builder.algebraic_field("lambda", owned, owned);
        auto       identity = builder.matrix_operator(*mass);
        typename Model::MatrixOperatorFactory time_coupling =
          [identity](const auto &context) {
            return -context.time() * identity;
          };
        builder.term(u, "kinematic")
          .derivative(u, identity)
          .state(v, time_coupling);
        builder.term(v, "momentum")
          .derivative(v, identity)
          .state(lambda, identity);
        builder.term(lambda, "position").state(u, identity);
        return std::array<FieldId, 3>{{u, v, lambda}};
      })
      .fields();
  auto state                    = adapter.make_state();
  auto dot                      = adapter.make_state();
  auto rhs                      = adapter.make_state();
  auto solution                 = adapter.make_state();
  auto action                   = adapter.make_state();
  adapter.field(rhs, fields[0]) = 1.;
  adapter.field(rhs, fields[1]) = 2.;
  adapter.field(rhs, fields[2]) = 3.;
  adapter.solver().setup_jacobian(1., state, dot, 2.);
  EXPECT_FALSE(adapter.has_current_preconditioner());
  adapter.solver().solve_with_jacobian(rhs, solution, 1.e-12);
  EXPECT_NEAR(adapter.field(solution, fields[0])[0], 3., 1.e-12);
  EXPECT_NEAR(adapter.field(solution, fields[1])[0], 5., 1.e-12);
  EXPECT_NEAR(adapter.field(solution, fields[2])[0], -8., 1.e-12);
  // A second right-hand side reuses this factorization.
  rhs *= 2.;
  adapter.solver().solve_with_jacobian(rhs, solution, 1.e-12);
  adapter.current_jacobian().vmult(action, solution);
  action -= rhs;
  EXPECT_LT(action.l2_norm(), 1.e-12);
  rhs *= .5;
  // Both physical time and IDA's derivative scaling change the matrix.
  adapter.solver().setup_jacobian(2., state, dot, 3.);
  adapter.solver().solve_with_jacobian(rhs, solution, 1.e-12);
  EXPECT_NEAR(adapter.field(solution, fields[0])[0], 3., 1.e-12);
  EXPECT_NEAR(adapter.field(solution, fields[1])[0], 4., 1.e-12);
  EXPECT_NEAR(adapter.field(solution, fields[2])[0], -10., 1.e-12);
  adapter.current_jacobian().vmult(action, solution);
  action -= rhs;
  EXPECT_LT(action.l2_norm(), 1.e-12);
  EXPECT_THROW(adapter.set_serial_direct_solver(false), ExceptionBase);
}
#  endif

#  ifdef DEAL_II_WITH_MUMPS
namespace
{
  void
  check_mumps_jacobian(const bool empty_last_rank)
  {
    using namespace dealii;
    const auto         rank  = Utilities::MPI::this_mpi_process(MPI_COMM_WORLD);
    const auto         ranks = Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
    const unsigned int size  = 2 * (empty_last_rank ? ranks - 1 : ranks);
    IndexSet           owned(size);
    if (!empty_last_rank || rank + 1 < ranks)
      owned.add_range(2 * rank, 2 * rank + 2);
    owned.compress();
    DynamicSparsityPattern sparsity(size, size, owned);
    for (const auto i : owned)
      {
        sparsity.add(i, i);
        sparsity.add(i, (i + 1) % size);
      }
    auto mass = std::make_shared<ImmersXLA::MPI::SparseMatrix>();
    mass->reinit(owned, owned, sparsity, MPI_COMM_WORLD);
    for (const auto i : owned)
      {
        mass->set(i, i, 2.);
        mass->set(i, (i + 1) % size, .25);
      }
    mass->compress(VectorOperation::insert);
    TimeIntervalParameters time_parameters;
    IDAParameters          ida_parameters;
    ida_parameters.print_nonlinear_diagnostics = true;
    std::ostringstream output;
    struct RestoreStream
    {
      std::streambuf *original;
      ~RestoreStream()
      {
        std::cout.rdbuf(original);
      }
    } restore{std::cout.rdbuf(output.rdbuf())};
    Adapter adapter(time_parameters, ida_parameters, MPI_COMM_WORLD);
    adapter.set_linear_solver(Adapter::LinearSolver::mumps);
    adapter.set_mumps_memory_limit_mb(128);
    adapter.set_mumps_output_details(false);
    if constexpr (ImmersX::detail::has_mumps_cntl<
                    dealii::SparseDirectMUMPS>::value)
      adapter.set_mumps_pivot_threshold(0.1);
    const auto fields =
      adapter
        .add([owned, mass](auto &builder) {
          using Model         = typename std::decay_t<decltype(builder)>::Model;
          const auto u        = builder.field("u", owned, owned);
          const auto v        = builder.field("v", owned, owned);
          const auto lambda   = builder.algebraic_field("lambda", owned, owned);
          auto       identity = builder.matrix_operator(*mass);
          typename Model::MatrixOperatorFactory time_coupling =
            [identity](const auto &context) {
              return -context.time() * identity;
            };
          builder.term(u, "kinematic")
            .derivative(u, identity)
            .state(v, time_coupling);
          builder.term(v, "momentum")
            .derivative(v, identity)
            .state(lambda, identity);
          builder.term(lambda, "position").state(u, identity);
          return std::array<FieldId, 3>{{u, v, lambda}};
        })
        .fields();
    auto       state    = adapter.make_state();
    auto       dot      = adapter.make_state();
    auto       rhs      = adapter.make_state();
    auto       solution = adapter.make_state();
    auto       action   = adapter.make_state();
    const auto exact    = [](const unsigned int field, const unsigned int i) {
      if (field == 0)
        return 2. + i;
      else if (field == 1)
        return -1. + 2. * i;
      else if (field == 2)
        return 4. - i;
      return 0.;
    };
    for (unsigned int setup = 0; setup < 2; ++setup)
      {
        const double time = 1. + setup, alpha = 2. + setup;
        for (const auto i : owned)
          {
            const auto m = [&](const unsigned int field) {
              return 2. * exact(field, i) + .25 * exact(field, (i + 1) % size);
            };
            adapter.field(rhs, fields[0])[i] = alpha * m(0) - time * m(1);
            adapter.field(rhs, fields[1])[i] = alpha * m(1) + m(2);
            adapter.field(rhs, fields[2])[i] = m(0);
          }
        rhs.compress(VectorOperation::insert);
        adapter.solver().setup_jacobian(time, state, dot, alpha);
        EXPECT_FALSE(adapter.has_current_preconditioner());
        for (const double scale : {1., -.5})
          {
            auto scaled_rhs = rhs;
            scaled_rhs *= scale;
            adapter.solver().solve_with_jacobian(scaled_rhs, solution, 1.e-12);
            for (unsigned int field = 0; field < fields.size(); ++field)
              for (const auto i : owned)
                EXPECT_NEAR(adapter.field(solution, fields[field])[i],
                            scale * exact(field, i),
                            1.e-11);
            adapter.current_jacobian().vmult(action, solution);
            action -= scaled_rhs;
            EXPECT_LT(action.l2_norm(), 1.e-10);
          }
      }
    if (rank == 0)
      {
        EXPECT_NE(output.str().find("IDA nonlinear linear defect solve="),
                  std::string::npos);
        EXPECT_NE(output.str().find("rhs_l2="), std::string::npos);
        EXPECT_NE(output.str().find("defect_l2="), std::string::npos);
        EXPECT_NE(output.str().find(
                    "wrms=unavailable reason=IDA weights not initialized"),
                  std::string::npos);
      }
    EXPECT_THROW(adapter.set_linear_solver(Adapter::LinearSolver::iterative),
                 ExceptionBase);
    EXPECT_THROW(adapter.set_mumps_memory_limit_mb(64), ExceptionBase);
    EXPECT_THROW(adapter.set_mumps_output_details(true), ExceptionBase);
  }
} // namespace

TEST(DistributedIDA, MUMSPivotThresholdControl)
{
  struct SolverWithControls
  {
    double *
    get_cntl()
    {
      return controls.data();
    }

    std::array<double, 4> controls{};
  };

  struct SolverWithoutControls
  {};

  SolverWithControls          solver;
  const std::optional<double> threshold{0.1};
  ImmersX::detail::set_mumps_pivot_threshold(solver, threshold);
  EXPECT_DOUBLE_EQ(solver.controls[0], 0.1);
  EXPECT_DOUBLE_EQ(solver.controls[1], 0.0);

  SolverWithoutControls unsupported_solver;
  EXPECT_NO_THROW(
    ImmersX::detail::set_mumps_pivot_threshold(unsupported_solver,
                                               std::optional<double>{}));
  EXPECT_THROW(ImmersX::detail::set_mumps_pivot_threshold(unsupported_solver,
                                                          threshold),
               dealii::ExceptionBase);
}

TEST(DistributedIDA, MUMPSRejectsOutOfRangeMemoryLimit)
{
  TimeIntervalParameters time_parameters;
  IDAParameters          ida_parameters;
  Adapter adapter(time_parameters, ida_parameters, MPI_COMM_SELF);
  EXPECT_NO_THROW(adapter.set_mumps_memory_limit_mb(0));
  EXPECT_THROW(adapter.set_mumps_memory_limit_mb(
                 std::numeric_limits<unsigned int>::max()),
               dealii::ExceptionBase);
}

TEST(DistributedIDA, MUMPSRejectsOutOfRangePivotThreshold)
{
  TimeIntervalParameters time_parameters;
  IDAParameters          ida_parameters;
  Adapter adapter(time_parameters, ida_parameters, MPI_COMM_SELF);
  EXPECT_NO_THROW(adapter.set_mumps_pivot_threshold(0.1));
  EXPECT_THROW(adapter.set_mumps_pivot_threshold(-0.1), dealii::ExceptionBase);
  EXPECT_THROW(adapter.set_mumps_pivot_threshold(1.1), dealii::ExceptionBase);
  EXPECT_THROW(adapter.set_mumps_pivot_threshold(
                 std::numeric_limits<double>::quiet_NaN()),
               dealii::ExceptionBase);
}

TEST(DistributedIDA, BOTH_MUMPSSolvesCurrentDAEJacobian)
{
  check_mumps_jacobian(false);
}

TEST(DistributedIDA, MPI_MUMPSHandlesEmptyExecutionRank)
{
  ASSERT_GT(dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD), 1u);
  check_mumps_jacobian(true);
}
#  else
TEST(DistributedIDA, MUMPSRejectsUnavailableBackend)
{
  TimeIntervalParameters time_parameters;
  IDAParameters          ida_parameters;
  Adapter adapter(time_parameters, ida_parameters, MPI_COMM_SELF);
  EXPECT_THROW(adapter.set_linear_solver(Adapter::LinearSolver::mumps),
               dealii::ExceptionBase);
}
#  endif

TEST(DistributedIDA, MPI_UMFPACKRejectsMultipleRanks)
{
  TimeIntervalParameters time_parameters;
  IDAParameters          ida_parameters;
  ASSERT_GT(dealii::Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD), 1u);
  Adapter adapter(time_parameters, ida_parameters, MPI_COMM_WORLD);
  EXPECT_THROW(adapter.set_serial_direct_solver(), dealii::ExceptionBase);
}

TEST(DistributedIDA, BOTH_PreservesFatalCallbackException)
{
  unsigned int calls    = 0;
  const auto   callback = [&calls] {
    ++calls;
    throw std::runtime_error("original callback failure");
  };
  std::exception_ptr pending;
  using Compatibility::SUNDIALS::Utilities::call_and_possibly_capture_exception;
  EXPECT_EQ(call_and_possibly_capture_exception(callback, pending), -1);
  EXPECT_EQ(call_and_possibly_capture_exception(callback, pending), -1);
  EXPECT_EQ(calls, 1u);
  ASSERT_TRUE(pending);
  try
    {
      std::rethrow_exception(pending);
    }
  catch (const std::runtime_error &exception)
    {
      EXPECT_STREQ(exception.what(), "original callback failure");
    }
}

#else

TEST(DistributedIDA, AdapterIsConditionallyUnavailable) // NOLINT
{
  GTEST_SKIP() << "deal.II was configured without SUNDIALS support.";
}

#endif
