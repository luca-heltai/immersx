// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II
// library.
//
// ---------------------------------------------------------------------

#include <deal.II/base/config.h>

#include <deal.II/base/parameter_acceptor.h>

#include <deal.II/grid/grid_tools.h>

#include <gtest/gtest.h>
#include <immersx/core/constraint.h>
#include <immersx/core/domain.h>
#include <immersx/core/observable_lift.h>
#include <immersx/core/overlap_integration_support.h>
#include <immersx/core/sundials_ida_adapter.h>
#include <immersx/coupling/immersed_repartitioner.h>
#include <immersx/io/imported_finite_element_fields.h>
#include <immersx/io/utils.h>
#include <immersx/physics/elastodynamics_semidiscrete.h>
#include <immersx/physics/metric_flow_x.h>
#include <immersx/physics/metric_flow_x_pressure.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

#include "test_paths.h"

#if defined(IMMERSX_WITH_METRIC_FLOW_X) && defined(DEAL_II_WITH_SUNDIALS)

namespace
{
  using Problem      = MetricFlowX::BloodFlowSystem<1, 3>;
  using FieldVector  = MetricFlowX::VectorType;
  using GlobalVector = ImmersX::ImmersXLA::MPI::BlockVector;
  using Adapter      = ImmersX::IDAAdapter<FieldVector, GlobalVector>;

  template <typename Matrix, typename = void>
  struct HasNonzeroCount : std::false_type
  {};

  template <typename Matrix>
  struct HasNonzeroCount<
    Matrix,
    std::void_t<decltype(std::declval<const Matrix &>().n_nonzero_elements())>>
    : std::true_type
  {};

  template <typename Flow, typename Matrix>
  void
  expect_compact_pressure_pattern(const Flow &,
                                  const Matrix &pressure_matrix,
                                  const Matrix &full_state_matrix)
  {
    if constexpr (ImmersX::detail::has_compact_pressure_state_pattern_inputs<
                    Flow>::value)
      {
        if constexpr (HasNonzeroCount<Matrix>::value)
          {
            EXPECT_LT(pressure_matrix.n_nonzero_elements(),
                      full_state_matrix.n_nonzero_elements());
          }
      }
  }

  struct PressureStateJacobianOptions
  {
    enum class NumericalFluxType
    {
      HLL,
      HLL_HDG,
      LAX_FRIEDRICHS,
      UNKNOWN
    };

    enum class InteriorTransmission
    {
      state,
      flux
    };

    using ExternalPressureProvider = int;

    void
    add_external_pressure_state_jacobian(double,
                                         const FieldVector &,
                                         const ExternalPressureProvider &,
                                         MetricFlowX::MatrixType &) const
    {}

    NumericalFluxType
    get_numerical_flux() const
    {
      return numerical_flux;
    }

    InteriorTransmission
    get_interior_transmission() const
    {
      return interior_transmission;
    }

    NumericalFluxType    numerical_flux        = NumericalFluxType::HLL;
    InteriorTransmission interior_transmission = InteriorTransmission::state;
  };

  struct LegacyPressureStateJacobian
  {
    using ExternalPressureProvider = int;

    void
    add_external_pressure_state_jacobian(double,
                                         const FieldVector &,
                                         const ExternalPressureProvider &,
                                         MetricFlowX::MatrixType &) const
    {}
  };

  template <class Flow>
  auto
  initialize_native_parameters(Flow &flow, const std::string &filename, int)
    -> decltype(flow.initialize_params(filename, std::string()), void())
  {
    flow.initialize_params(filename,
                           ImmersX::TestPaths::output_path(
                             "metric-flow-x/last_used_parameters.prm")
                             .string());
  }

  template <class Flow>
  void
  initialize_native_parameters(Flow &flow, const std::string &filename, long)
  {
    flow.initialize_params(filename);
  }

  void
  initialize_problem(Problem &problem)
  {
    const auto parameter_file =
      ImmersX::TestPaths::parameter_path("gtests/parameters/metric_flow_x.prm");
    initialize_native_parameters(problem, parameter_file, 0);
    problem.setup();
  }

  void
  initialize_viscoelastic_problem(Problem &problem)
  {
    const auto parameter_file = ImmersX::TestPaths::parameter_path(
      "gtests/parameters/metric_flow_x_viscoelastic.prm");
    initialize_native_parameters(problem, parameter_file, 0);
    problem.setup();
  }

  template <typename Fields>
  void
  initialize_adapter_state(Problem      &problem,
                           Adapter      &adapter,
                           const Fields &fields,
                           GlobalVector &state,
                           GlobalVector &state_dot)
  {
    problem.initialize_state(adapter.field(state, fields.fields().state), 0.);
    problem.initialize_state_derivative(adapter.field(state_dot,
                                                      fields.fields().state),
                                        0.);
  }

  void
  add_synthetic_residual(Adapter &adapter, const ImmersX::FieldId state)
  {
    adapter.add(
      [state](auto &builder) {
        auto term = builder.term(state, "synthetic");
        term.residual([state](const auto &context) {
          const auto *reference = &context.state(state);
          dealii::PackagedOperation<FieldVector> result;
          result.reinit_vector = [reference](FieldVector &vector, const bool) {
            vector.reinit(*reference);
          };
          result.apply     = [](FieldVector &vector) { vector = 2.5; };
          result.apply_add = [](FieldVector &vector) {
            FieldVector contribution;
            contribution.reinit(vector);
            contribution = 2.5;
            vector += contribution;
          };
          return result;
        });
        return state;
      },
      "synthetic");
  }
} // namespace

TEST(MetricFlowX, FeatureMacroIsEnabled)
{
  SUCCEED();
}

TEST(MetricFlowX, BOTH_RegistersOneMixedStateField)
{
  dealii::ParameterAcceptor::clear();
  Problem                         problem(MPI_COMM_WORLD);
  ImmersX::TimeIntervalParameters time_parameters("/", false);
  ImmersX::IDAParameters          ida_parameters(
    "/MetricFlowSystem<1, 3>/IDA parameters/", &time_parameters);
  initialize_problem(problem);

  Adapter    adapter(time_parameters, ida_parameters, MPI_COMM_WORLD);
  const auto fields =
    adapter.add(ImmersX::metric_flow_x(problem), "blood-flow");

  EXPECT_TRUE(fields.fields().state.is_valid());
  EXPECT_TRUE(adapter.has_local_preconditioner(fields.fields().state));
  EXPECT_EQ(adapter.differential_components(), problem.differential_dofs());
  EXPECT_EQ(fields.fields().area.name(), "area");
  EXPECT_EQ(fields.fields().velocity.name(), "velocity");
  EXPECT_EQ(&fields.fields().area.dof_handler(), &problem.dof_handler());
  EXPECT_EQ(&fields.fields().velocity.dof_handler(), &problem.dof_handler());
  EXPECT_EQ(fields.fields().area.component_mask(),
            problem.finite_element().component_mask(
              dealii::FEValuesExtractors::Scalar(0)));
  EXPECT_EQ(fields.fields().velocity.component_mask(),
            problem.finite_element().component_mask(
              dealii::FEValuesExtractors::Scalar(1)));
  auto state = adapter.make_state();
  EXPECT_EQ(state.n_blocks(), 1u);
}

TEST(MetricFlowX, BOTH_ResidualMatchesNativeAndPreservesAdditivity)
{
  dealii::ParameterAcceptor::clear();
  Problem                         problem(MPI_COMM_WORLD);
  ImmersX::TimeIntervalParameters time_parameters("/", false);
  ImmersX::IDAParameters          ida_parameters(
    "/MetricFlowSystem<1, 3>/IDA parameters/", &time_parameters);
  initialize_problem(problem);

  Adapter    adapter(time_parameters, ida_parameters, MPI_COMM_WORLD);
  const auto fields =
    adapter.add(ImmersX::metric_flow_x(problem), "blood-flow");
  add_synthetic_residual(adapter, fields.fields().state);
  auto state     = adapter.make_state();
  auto state_dot = adapter.make_state();
  initialize_adapter_state(problem, adapter, fields, state, state_dot);

  auto native_residual = problem.make_state();
  problem.assemble_residual(0.,
                            adapter.field(state, fields.fields().state),
                            adapter.field(state_dot, fields.fields().state),
                            native_residual);

  GlobalVector residual;
  adapter.solver().reinit_vector(residual);
  adapter.solver().residual(0., state, state_dot, residual);
  auto difference = adapter.field(residual, fields.fields().state);
  difference -= native_residual;
  for (const auto index : problem.locally_owned_dofs())
    EXPECT_NEAR(difference[index], 2.5, 1.e-12);
}

TEST(MetricFlowX, BOTH_JacobianActionsMatchNativeMatrices)
{
  dealii::ParameterAcceptor::clear();
  Problem                         problem(MPI_COMM_WORLD);
  ImmersX::TimeIntervalParameters time_parameters("/", false);
  ImmersX::IDAParameters          ida_parameters(
    "/MetricFlowSystem<1, 3>/IDA parameters/", &time_parameters);
  initialize_problem(problem);

  Adapter    adapter(time_parameters, ida_parameters, MPI_COMM_WORLD);
  const auto fields =
    adapter.add(ImmersX::metric_flow_x(problem), "blood-flow");
  auto state     = adapter.make_state();
  auto state_dot = adapter.make_state();
  initialize_adapter_state(problem, adapter, fields, state, state_dot);

  auto direction      = adapter.make_state();
  direction           = 0.125;
  auto expected_state = problem.make_state();
  auto expected_dot   = problem.make_state();
  problem.assemble_state_jacobian(0.,
                                  adapter.field(state, fields.fields().state),
                                  adapter.field(state_dot,
                                                fields.fields().state));
  problem.state_jacobian_matrix().vmult(expected_state,
                                        adapter.field(direction,
                                                      fields.fields().state));
  problem.assemble_derivative_jacobian(
    0.,
    adapter.field(state, fields.fields().state),
    adapter.field(state_dot, fields.fields().state));
  problem.derivative_jacobian_matrix().vmult(
    expected_dot, adapter.field(direction, fields.fields().state));

  auto action = adapter.make_state();
  adapter.solver().setup_jacobian(0., state, state_dot, 0.);
  adapter.current_jacobian().vmult(action, direction);
  auto difference = adapter.field(action, fields.fields().state);
  difference -= expected_state;
  EXPECT_NEAR(difference.l2_norm(), 0., 1.e-10);

  adapter.solver().setup_jacobian(0., state, state_dot, 1.);
  auto retained_jacobian = adapter.current_jacobian();
  auto retained_action   = adapter.make_state();
  retained_jacobian.vmult(retained_action, direction);

  auto retained_state_matrix_owner = problem.state_jacobian_matrix_owner();
  std::weak_ptr retained_state_matrix(retained_state_matrix_owner);
  retained_state_matrix_owner.reset();
  ASSERT_FALSE(retained_state_matrix.expired());

  auto changed_state = state;
  changed_state.add(0.25, direction);
  adapter.solver().setup_jacobian(0., changed_state, state_dot, 1.);
  const auto current_state_matrix = problem.state_jacobian_matrix_owner();
  ASSERT_FALSE(retained_state_matrix.expired());
  auto retained_state_matrix_after_reassembly = retained_state_matrix.lock();
  ASSERT_NE(retained_state_matrix_after_reassembly, nullptr);
  EXPECT_NE(retained_state_matrix_after_reassembly.get(),
            current_state_matrix.get());

  auto changed_state_action = problem.make_state();
  current_state_matrix->vmult(changed_state_action,
                              adapter.field(direction, fields.fields().state));
  changed_state_action -= expected_state;
  EXPECT_GT(changed_state_action.l2_norm(), 1.e-12);
  retained_state_matrix_after_reassembly.reset();

  retained_jacobian.vmult(action, direction);
  difference = adapter.field(action, fields.fields().state);
  difference -= adapter.field(retained_action, fields.fields().state);
  EXPECT_NEAR(difference.l2_norm(), 0., 1.e-10);

  dealii::GridTools::scale(2., problem.triangulation());
  problem.build_per_cell_mass_inv();
  adapter.solver().setup_jacobian(0., state, state_dot, 1.);
  retained_jacobian.vmult(action, direction);
  difference = adapter.field(action, fields.fields().state);
  difference -= adapter.field(retained_action, fields.fields().state);
  EXPECT_NEAR(difference.l2_norm(), 0., 1.e-10);

  problem.assemble_state_jacobian(0.,
                                  adapter.field(state, fields.fields().state),
                                  adapter.field(state_dot,
                                                fields.fields().state));
  problem.state_jacobian_matrix().vmult(expected_state,
                                        adapter.field(direction,
                                                      fields.fields().state));
  problem.assemble_derivative_jacobian(
    0.,
    adapter.field(state, fields.fields().state),
    adapter.field(state_dot, fields.fields().state));
  problem.derivative_jacobian_matrix().vmult(
    expected_dot, adapter.field(direction, fields.fields().state));
  adapter.current_jacobian().vmult(action, direction);
  difference = adapter.field(action, fields.fields().state);
  difference -= expected_state;
  difference -= expected_dot;
  EXPECT_NEAR(difference.l2_norm(), 0., 1.e-10);
}

TEST(MetricFlowX, BOTH_ViscoelasticDerivativeOwnerRetainsPriorSnapshot)
{
#  ifndef METRIC_FLOW_X_WALL_LAW_H
  GTEST_SKIP() << "The installed MetricFlowX supports only elastic walls.";
#  endif
  dealii::ParameterAcceptor::clear();
  Problem                         problem(MPI_COMM_WORLD);
  ImmersX::TimeIntervalParameters time_parameters("/", false);
  ImmersX::IDAParameters          ida_parameters(
    "/MetricFlowSystem<1, 3>/IDA parameters/", &time_parameters);
  initialize_viscoelastic_problem(problem);

  ASSERT_FALSE(problem.derivative_jacobian_is_state_independent());

  Adapter    adapter(time_parameters, ida_parameters, MPI_COMM_WORLD);
  const auto fields =
    adapter.add(ImmersX::metric_flow_x(problem), "viscoelastic-flow");
  auto state     = adapter.make_state();
  auto state_dot = adapter.make_state();
  initialize_adapter_state(problem, adapter, fields, state, state_dot);

  auto  direction      = adapter.make_state();
  auto &flow_direction = adapter.field(direction, fields.fields().state);
  flow_direction       = 0.;
  for (const auto index : problem.component_dofs(Problem::Component::area))
    if (problem.locally_owned_dofs().is_element(index))
      flow_direction[index] = 0.125 * (1 + index % 3);
  flow_direction.compress(VectorOperation::insert);

  auto expected_state      = problem.make_state();
  auto expected_derivative = problem.make_state();
  problem.assemble_state_jacobian(0.,
                                  adapter.field(state, fields.fields().state),
                                  adapter.field(state_dot,
                                                fields.fields().state));
  problem.state_jacobian_matrix().vmult(expected_state, flow_direction);
  problem.assemble_derivative_jacobian(
    0.,
    adapter.field(state, fields.fields().state),
    adapter.field(state_dot, fields.fields().state));
  problem.derivative_jacobian_matrix().vmult(expected_derivative,
                                             flow_direction);

  adapter.solver().setup_jacobian(0., state, state_dot, 1.);
  auto retained_jacobian = adapter.current_jacobian();
  auto retained_action   = adapter.make_state();
  retained_jacobian.vmult(retained_action, direction);
  auto expected_action                                  = adapter.make_state();
  adapter.field(expected_action, fields.fields().state) = expected_state;
  adapter.field(expected_action, fields.fields().state) += expected_derivative;
  auto difference = adapter.make_state();
  difference      = retained_action;
  difference -= expected_action;
  EXPECT_NEAR(difference.l2_norm(), 0., 1.e-10);

  std::weak_ptr<const MetricFlowX::MatrixType> retained_derivative_owner =
    problem.derivative_jacobian_matrix_owner();
  ASSERT_FALSE(retained_derivative_owner.expired());

  auto  changed_state = state;
  auto &changed_flow_state =
    adapter.field(changed_state, fields.fields().state);
  for (const auto index : problem.component_dofs(Problem::Component::area))
    if (problem.locally_owned_dofs().is_element(index))
      changed_flow_state[index] *= 1.01;
  changed_flow_state.compress(VectorOperation::insert);
  adapter.solver().setup_jacobian(0., changed_state, state_dot, 1.);

  const auto current_derivative_owner =
    problem.derivative_jacobian_matrix_owner();
  auto old_derivative_owner = retained_derivative_owner.lock();
  ASSERT_NE(old_derivative_owner, nullptr);
  EXPECT_TRUE(
    retained_derivative_owner.owner_before(current_derivative_owner) ||
    current_derivative_owner.owner_before(retained_derivative_owner));

  auto old_derivative_action = problem.make_state();
  old_derivative_owner->vmult(old_derivative_action, flow_direction);
  old_derivative_action -= expected_derivative;
  EXPECT_NEAR(old_derivative_action.l2_norm(), 0., 1.e-10);

  auto current_derivative_action = problem.make_state();
  current_derivative_owner->vmult(current_derivative_action, flow_direction);
  current_derivative_action -= expected_derivative;
  EXPECT_GT(current_derivative_action.l2_norm(), 1.e-12);

  auto expected_current_state      = problem.make_state();
  auto expected_current_derivative = problem.make_state();
  problem.state_jacobian_matrix().vmult(expected_current_state, flow_direction);
  problem.derivative_jacobian_matrix().vmult(expected_current_derivative,
                                             flow_direction);
  auto expected_current_action = adapter.make_state();
  adapter.field(expected_current_action, fields.fields().state) =
    expected_current_state;
  adapter.field(expected_current_action, fields.fields().state) +=
    expected_current_derivative;
  auto current_action = adapter.make_state();
  adapter.current_jacobian().vmult(current_action, direction);
  difference = current_action;
  difference -= expected_current_action;
  EXPECT_NEAR(difference.l2_norm(), 0., 1.e-10);

  retained_jacobian.vmult(current_action, direction);
  difference = current_action;
  difference -= retained_action;
  EXPECT_NEAR(difference.l2_norm(), 0., 1.e-10);
}

TEST(MetricFlowX, BOTH_IDAVerticalSmoke)
{
  dealii::ParameterAcceptor::clear();
  Problem                         problem(MPI_COMM_WORLD);
  ImmersX::TimeIntervalParameters time_parameters("/", false);
  ImmersX::IDAParameters          ida_parameters(
    "/MetricFlowSystem<1, 3>/IDA parameters/", &time_parameters);
  initialize_problem(problem);
  EXPECT_TRUE(problem.triangulation().all_reference_cells_are_simplex());

  Adapter    adapter(time_parameters, ida_parameters, MPI_COMM_WORLD);
  const auto fields =
    adapter.add(ImmersX::metric_flow_x(problem), "blood-flow");
  auto state     = adapter.make_state();
  auto state_dot = adapter.make_state();
  initialize_adapter_state(problem, adapter, fields, state, state_dot);
  adapter.set_compute_consistent_initial_conditions(
    [&problem, &adapter, fields](const double  time,
                                 GlobalVector &state,
                                 GlobalVector &state_dot) {
      problem.initialize_state_derivative(adapter.field(state_dot,
                                                        fields.fields().state),
                                          time);
      (void)state;
    });

  const auto initial_state = state;
  EXPECT_GT(adapter.solve(state, state_dot), 0u);
  state -= initial_state;
  EXPECT_GT(state.l2_norm(), 1.e-12);
}

TEST(MetricFlowX, BOTH_NativeStateInitializesPositiveArea)
{
  dealii::ParameterAcceptor::clear();
  Problem                         problem(MPI_COMM_WORLD);
  ImmersX::TimeIntervalParameters time_parameters("/", false);
  ImmersX::IDAParameters          ida_parameters(
    "/MetricFlowSystem<1, 3>/IDA parameters/", &time_parameters);
  initialize_problem(problem);

  auto state = problem.make_state();
  problem.compute_initial_solution(state, 0.);

  double minimum_area = std::numeric_limits<double>::max();
  for (const auto index : problem.component_dofs(Problem::Component::area))
    if (state.locally_owned_elements().is_element(index))
      minimum_area = std::min(minimum_area, static_cast<double>(state[index]));
  EXPECT_GT(dealii::Utilities::MPI::min(minimum_area, MPI_COMM_WORLD), 0.);
}

namespace
{
  void
  check_wall_traction(const std::string &parameter_file,
                      const std::string &vessel_file)
  {
    using namespace dealii;
    using namespace ImmersX;
    ParameterAcceptor::clear();
    Problem                flow(MPI_COMM_WORLD);
    TimeIntervalParameters time("/", false);
    FixedStepParameters    step("/", false);
    IDAParameters ida("/MetricFlowSystem<1, 3>/IDA parameters/", &time);
    ElastodynamicsParameters<3>        parameters("/Elastodynamics/",
                                           &time,
                                           &step,
                                           &ida);
    TensorProductLift<1, 2, 3, 3>      lift("/MetricFlowX vessel wall lift/");
    FiniteElementSpaceParameters<1, 3> multiplier_parameters(
      "/MetricFlowX multiplier space/", "FE_DGQ(2)");
    ParameterAcceptor coupling_parameters("/MetricFlowX coupling/");
    std::string       partitioning_policy = "default";
    coupling_parameters.add_parameter("Embedded partitioning policy",
                                      partitioning_policy);
    const auto input = TestPaths::parameter_path(parameter_file);
    initialize_parameters(input);
    initialize_native_parameters(flow, input, 0);
    flow.setup();
    multiplier_parameters.finite_element = "FE_DGQ(2)";
    ElastodynamicsSolver<3> solid(parameters);
    solid.make_grid();
    solid.setup_fe();
    solid.setup_system();
    solid.assemble_operators();
    solid.set_initial_conditions();
    FiniteElementSpace<1, 3> multiplier_space(flow.triangulation(),
                                              multiplier_parameters);
    const auto               multiplier_view = multiplier_space.view();
    const auto               multiplier      = multiplier_view.field("lambda");
    ImportedFiniteElementFields<1, 3> imported(TestPaths::data_filename(
                                                 vessel_file),
                                               flow.triangulation(),
                                               MPI_COMM_WORLD);
    const auto                        a0 = imported.field("a0");
    const auto A0 = frozen(a0.field(), a0.coefficients());
    Adapter    adapter(time, ida, MPI_COMM_WORLD);
    adapter.set_schur_primal_coupling();
    const auto solid_fields = adapter.add(solid, "solid");
    const auto flow_fields  = adapter.add(metric_flow_x(flow), "flow");
    const auto wall         = adapter.add(
      [&](auto &builder) {
        const auto id =
          builder.algebraic_field(multiplier.name(),
                                  multiplier.locally_owned_dofs(),
                                  multiplier.locally_relevant_dofs());
        const auto lambda      = multiplier.with_id(id);
        const auto radius      = sqrt(A0 / numbers::PI);
        const auto lambda_wall = ImmersX::lift(value(lambda), lift, radius);
        const auto negative_wall_displacement =
          ImmersX::lift(radius -
                          sqrt(value(flow_fields.fields().area) / numbers::PI),
                        lift,
                        radius);
        weak_term(value(solid_fields.fields().displacement), test(lambda_wall))
          .add(builder);
        weak_term(negative_wall_displacement, test(lambda)).add(builder);
        weak_term(lambda_wall, test(solid_fields.fields().velocity))
          .add(builder);
        const auto pressure      = -1. * value(lambda);
        const auto flow_id       = flow_fields.fields().state;
        auto       pressure_term = builder.term(flow_id, "native-pressure");
        pressure_term.residual([&, pressure, flow_id, id](const auto &context) {
          auto contribution = std::make_shared<FieldVector>(flow.make_state());
          *contribution     = 0.;
          flow.add_external_pressure_residual(
            context.time(),
            context.state(flow_id),
            metric_flow_x_pressure_provider(pressure, context.state(id)),
            *contribution);
          PackagedOperation<FieldVector> result;
          result.reinit_vector = [&flow](auto &dst, const bool) {
            flow.reinit_state(dst);
          };
          result.apply     = [contribution](auto &dst) { dst = *contribution; };
          result.apply_add = [contribution](auto &dst) {
            dst += *contribution;
          };
          return result;
        });
        typename std::decay_t<decltype(builder)>::Model::MatrixOperatorFactory
          pressure_jacobian = [&, pressure, flow_id](const auto &context) {
            return metric_flow_x_pressure_operator(flow,
                                                   pressure,
                                                   context.state(flow_id),
                                                   context.time());
          };
        pressure_term.state(id, std::move(pressure_jacobian));
        if constexpr (detail::has_external_pressure_state_jacobian<
                        std::decay_t<decltype(flow)>>::value)
          {
            typename std::decay_t<decltype(builder)>::Model::
              MatrixOperatorFactory pressure_state_jacobian =
                [&, pressure, flow_id, id](const auto &context) {
                  return metric_flow_x_pressure_state_operator(
                    flow,
                    pressure,
                    context.state(id),
                    context.state(flow_id),
                    context.time());
                };
            pressure_term.state(flow_id, std::move(pressure_state_jacobian));
          }

        builder.saddle_point(id,
                                     {solid_fields.fields().displacement.id(),
                              solid_fields.fields().velocity.id(),
                              flow_fields.fields().state},
                             detail::make_multiplier_metric(builder, lambda));
        return ConstraintFields<std::decay_t<decltype(multiplier)>>{lambda};
      },
      "wall");
    auto state     = adapter.make_state();
    auto state_dot = adapter.make_state();
    flow.initialize_state(adapter.field(state, flow_fields.fields().state), 0.);
    flow.initialize_state_derivative(adapter.field(state_dot,
                                                   flow_fields.fields().state),
                                     0.);
    auto baseline = adapter.make_state();
    auto forced   = adapter.make_state();
    adapter.solver().residual(0., state, state_dot, baseline);
    EXPECT_LT(baseline.l2_norm(), 1.e-10);
    adapter.field(state, wall.fields().multiplier) = 0.5;
    adapter.solver().residual(0., state, state_dot, forced);
    forced -= baseline;
    EXPECT_NEAR(
      adapter.field(forced, solid_fields.fields().displacement).l2_norm(),
      0.,
      1.e-14);
    EXPECT_GT(adapter.field(forced, solid_fields.fields().velocity).l2_norm(),
              1.e-10);
    EXPECT_NEAR(adapter.field(forced, wall.fields().multiplier).l2_norm(),
                0.,
                1.e-14);
    const auto &flow_increment =
      adapter.field(forced, flow_fields.fields().state);
    for (const auto index : flow.component_dofs(Problem::Component::area))
      if (flow.locally_owned_dofs().is_element(index))
        {
          EXPECT_NEAR(flow_increment[index], 0., 1.e-14);
        }

    // Check the complete state/derivative linearization at a nonzero multiplier
    // and an expanded area, so the nonlinear radius derivative is exercised.
    auto &pressure_coefficients =
      adapter.field(state, wall.fields().multiplier);
    for (const auto index : pressure_coefficients.locally_owned_elements())
      pressure_coefficients[index] = 0.5 + 0.05 * (index % 7);
    pressure_coefficients.compress(VectorOperation::insert);
    auto  direction      = adapter.make_state();
    auto &flow_direction = adapter.field(direction, flow_fields.fields().state);
    auto &flow_state     = adapter.field(state, flow_fields.fields().state);
    for (const auto index : flow.component_dofs(Problem::Component::area))
      if (flow.locally_owned_dofs().is_element(index))
        {
          flow_state[index] *= 1.1;
          flow_direction[index] = 0.1 * flow_state[index];
        }
    for (const auto component :
         {Problem::Component::velocity, Problem::Component::velocity_trace})
      for (const auto index : flow.component_dofs(component))
        if (flow.locally_owned_dofs().is_element(index))
          {
            flow_state[index]     = 0.02 * (1 + index % 3);
            flow_direction[index] = 0.01 * (1 + index % 2);
          }
    flow_state.compress(VectorOperation::insert);
    flow_direction.compress(VectorOperation::insert);
    for (const auto &field :
         {solid_fields.fields().displacement, solid_fields.fields().velocity})
      for (const auto index : field.locally_owned_dofs())
        if (!field.constraints().is_constrained(index))
          adapter.field(direction, field)[index] = 0.001;
    adapter.field(direction, wall.fields().multiplier) = 0.2;
    constexpr double alpha                             = 10.;
    adapter.solver().setup_jacobian(0., state, state_dot, alpha);
    auto action = adapter.make_state();
    adapter.current_jacobian().vmult(action, direction);
    constexpr double epsilon   = 1.e-5;
    auto             plus      = state;
    auto             minus     = state;
    auto             dot_plus  = state_dot;
    auto             dot_minus = state_dot;
    plus.add(epsilon, direction);
    minus.add(-epsilon, direction);
    dot_plus.add(alpha * epsilon, direction);
    dot_minus.add(-alpha * epsilon, direction);
    adapter.solver().residual(0., plus, dot_plus, forced);
    adapter.solver().residual(0., minus, dot_minus, baseline);
    forced -= baseline;
    forced *= 0.5 / epsilon;
    forced -= action;
    EXPECT_LT(forced.l2_norm(), 1.e-6 * action.l2_norm() + 1.e-12);
    // The large momentum rows must not hide an incorrect radius derivative.
    for (unsigned int block = 0; block < forced.n_blocks(); ++block)
      EXPECT_LT(forced.block(block).l2_norm(),
                1.e-6 * action.block(block).l2_norm() + 1.e-13)
        << "Jacobian mismatch in block " << block;

    auto  capacitor_direction = adapter.make_state();
    auto &flow_capacitors =
      adapter.field(capacitor_direction, flow_fields.fields().state);
    flow_capacitors = 1.;
    for (const auto component : {Problem::Component::area,
                                 Problem::Component::velocity,
                                 Problem::Component::area_trace,
                                 Problem::Component::velocity_trace})
      for (const auto index : flow.component_dofs(component))
        flow_capacitors[index] = 0.;
    flow_capacitors.compress(VectorOperation::insert);
    auto capacitor_action = adapter.make_state();
    adapter.current_jacobian().vmult(capacitor_action, capacitor_direction);
    EXPECT_LT(
      adapter.field(capacitor_action, wall.fields().multiplier).l2_norm(),
      1.e-14);

    auto small_rhs = action;
    small_rhs *= 1.e-14;
    auto correction = adapter.make_state();
    adapter.solver().solve_with_jacobian(small_rhs, correction, 1.e-10);
    adapter.current_jacobian().vmult(forced, correction);
    forced -= small_rhs;
    EXPECT_LT(forced.l2_norm(), 1.e-6 * small_rhs.l2_norm());
  }

} // namespace

TEST(MetricFlowX, BOTH_WallTractionActsOnMomentumAndPreservesContinuity)
{
  check_wall_traction("gtests/parameters/metric_flow_x_elastodynamics.prm",
                      "metric_flow_x/single_vessel_centered.vtk");
}

TEST(MetricFlowX, BOTH_RCRWallTractionActsOnMomentumAndPreservesContinuity)
{
#  ifdef DEBUG
  const std::string variant = "Debug";
#  else
  const std::string variant = "Release";
#  endif
  check_wall_traction("gtests/parameters/metric_RCRDefault_" + variant +
                        "_Serial.prm",
                      "tests/metric_flow_x_two_vessels_rcr.vtk");
}

// Two outlets on different ranks exercise native hp FE/Pc ownership. The
// scalar wall-radius row has an independent quadrature oracle, rather than
// comparing two paths through the native flow assembler.
TEST(MetricFlowX, BOTH_BackgroundOwnershipKeepsRCRAndFieldValuesLocal)
{
  using namespace dealii;
  using namespace ImmersX;
  ParameterAcceptor::clear();
  Problem flow(MPI_COMM_WORLD);
  initialize_native_parameters(
    flow,
    TestPaths::parameter_path(
      "gtests/parameters/metric_flow_x_rcr_partition.prm"),
    0);
  DomainParameters<3> background_parameters("/RCR ownership/background/");
  background_parameters.arguments_for_grid = "-0.2:0.2:false";
  background_parameters.initial_refinement = 2;
  Domain<3> background(background_parameters);
  background.make_grid();
  DomainParameters<1, 3> vessel_parameters("/RCR ownership/vessels/");
  vessel_parameters.name_of_grid =
    TestPaths::data_filename("tests/metric_flow_x_two_vessels_rcr.vtk");
  vessel_parameters.read_vtk_fields = true;
  Domain<1, 3> vessels(vessel_parameters, flow.triangulation());
  flow.setup([&](const auto &coarse, const unsigned int refinement) {
    vessel_parameters.initial_refinement = refinement;
    vessels.prepare_grid(coarse);
    const ImmersedRepartitioner<1, 3> policy(background.triangulation());
    vessels.finalize_grid(policy);
  });

  unsigned int local_terminals = 0;
  for (const auto &cell : flow.triangulation().active_cell_iterators())
    if (cell->is_locally_owned())
      {
        bool found_background_owner = false;
        for (const auto &bulk :
             background.triangulation().active_cell_iterators())
          if (bulk->is_locally_owned())
            {
              bool inside = true;
              for (unsigned int d = 0; d < 3; ++d)
                inside = inside && cell->center()[d] > bulk->vertex(0)[d] &&
                         cell->center()[d] < bulk->vertex(7)[d];
              found_background_owner = found_background_owner || inside;
            }
        EXPECT_TRUE(found_background_owner);
        for (const auto f : cell->face_indices())
          if (cell->face(f)->at_boundary() &&
              (cell->face(f)->boundary_id() == 1 ||
               cell->face(f)->boundary_id() == 2))
            ++local_terminals;
      }
  const auto local_pc =
    flow.component_dofs(Problem::Component::capacitor_pressure).n_elements();
  EXPECT_EQ(flow.locally_owned_dofs(), flow.dof_handler().locally_owned_dofs());
  EXPECT_EQ(flow.locally_owned_dofs().size(), flow.dof_handler().n_dofs());
  EXPECT_EQ(local_pc, local_terminals);
  EXPECT_EQ(Utilities::MPI::sum(local_terminals, MPI_COMM_WORLD), 2u);
  // Two refinement levels let p4est distribute complete sibling families.
  // One level can keep this entire background mesh on a single rank.
  const auto ranks = Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
  EXPECT_EQ(Utilities::MPI::sum(static_cast<unsigned int>(local_terminals > 0),
                                MPI_COMM_WORLD),
            std::min(2u, ranks));
  if (ranks > 2)
    {
      EXPECT_EQ(
        Utilities::MPI::min(flow.triangulation().n_locally_owned_active_cells(),
                            MPI_COMM_WORLD),
        0u);
    }

  StateLayout                      layout;
  SemiDiscreteModel<FieldVector>   model;
  SemidiscreteBuilder<FieldVector> builder(layout, model);
  const auto   fields      = contribute(builder, metric_flow_x(flow));
  unsigned int unavailable = 0;
  for (const auto i : flow.dof_handler().locally_owned_dofs())
    if (!flow.locally_owned_dofs().is_element(fields.area.execution_index(i)))
      ++unavailable;
  const auto total_unavailable =
    Utilities::MPI::sum(unavailable, MPI_COMM_WORLD);
  EXPECT_EQ(total_unavailable, 0u);
  if (total_unavailable != 0)
    return; // All ranks leave before any weak-term collective.

  FiniteElementSpaceParameters<1, 3> multiplier_parameters(
    "/RCR ownership/multiplier/", "FE_DGQ(2)");
  FiniteElementSpace<1, 3> multiplier_space(flow.triangulation(),
                                            multiplier_parameters);
  const auto               multiplier_view   = multiplier_space.view();
  const auto               native_multiplier = multiplier_view.field("lambda");
  const auto               id =
    builder.algebraic_field("lambda",
                            native_multiplier.locally_owned_dofs(),
                            native_multiplier.locally_relevant_dofs());
  const auto multiplier = native_multiplier.with_id(id);
  const auto a0         = vessels.field("a0");
  const auto A0         = frozen(a0.field(), a0.coefficients());
  weak_term(sqrt(A0 / numbers::PI) - sqrt(value(fields.area) / numbers::PI),
            test(multiplier))
    .add(builder);

  auto state = flow.make_state();
  state = 9000.; // Make accidental reads of capacitor pressures conspicuous.
  for (const auto component :
       {Problem::Component::area, Problem::Component::area_trace})
    for (const auto i : flow.component_dofs(component))
      state[i] = 4.e-4;
  for (const auto component :
       {Problem::Component::velocity, Problem::Component::velocity_trace})
    for (const auto i : flow.component_dofs(component))
      state[i] = .125;
  state.compress(VectorOperation::insert);
  FieldVector lambda, residual, expected, expected_action;
  lambda.reinit(multiplier.locally_owned_dofs(), MPI_COMM_WORLD);
  residual.reinit(lambda);
  expected.reinit(lambda);
  expected_action.reinit(lambda);
  lambda = expected = expected_action = 0.;
  StateView<FieldVector> view(layout, 0.);
  view.bind(fields.state, state);
  view.bind(id, lambda);
  const EvaluationContext<FieldVector> context(0., view);
  model.evaluate_row(id, context, residual);
  const QGauss<1>                      quadrature(4);
  FEValues<1, 3>                       values(multiplier_space.finite_element(),
                        quadrature,
                        update_values | update_JxW_values);
  std::vector<types::global_dof_index> indices(values.dofs_per_cell);
  for (const auto &cell : multiplier_view.dof_handler().active_cell_iterators())
    if (cell->is_locally_owned())
      {
        values.reinit(cell);
        cell->get_dof_indices(indices);
        const double reference = cell->material_id() == 0 ? 1.e-4 : 2.e-4;
        const double radius =
          std::sqrt(reference / numbers::PI) - std::sqrt(4.e-4 / numbers::PI);
        const double derivative =
          -1.e-4 / (2. * std::sqrt(numbers::PI * 4.e-4));
        for (const auto q : values.quadrature_point_indices())
          for (const auto i : values.dof_indices())
            {
              expected[indices[i]] +=
                radius * values.shape_value(i, q) * values.JxW(q);
              expected_action[indices[i]] +=
                derivative * values.shape_value(i, q) * values.JxW(q);
            }
      }
  expected.compress(VectorOperation::add);
  expected_action.compress(VectorOperation::add);
  residual -= expected;
  EXPECT_LT(residual.l2_norm(), 1.e-13);
  auto direction = flow.make_state();
  direction      = 0.;
  for (const auto i : flow.component_dofs(Problem::Component::area))
    direction[i] = 1.e-4;
  direction.compress(VectorOperation::insert);
  FieldVector action;
  action.reinit(lambda);
  model.state_operator(id, fields.state, context).vmult(action, direction);
  action -= expected_action;
  EXPECT_LT(action.l2_norm(), 1.e-13);

  direction = 1.;
  for (const auto component : {Problem::Component::area,
                               Problem::Component::velocity,
                               Problem::Component::area_trace,
                               Problem::Component::velocity_trace})
    for (const auto i : flow.component_dofs(component))
      direction[i] = 0.;
  direction.compress(VectorOperation::insert);
  model.state_operator(id, fields.state, context).vmult(action, direction);
  EXPECT_LT(action.l2_norm(),
            1.e-14); // Capacitor pressures do not change radius.
}

TEST(MetricFlowX, BOTH_IDAFailureDoesNotPublishAnAcceptedStep)
{
  dealii::ParameterAcceptor::clear();
  Problem                         problem(MPI_COMM_WORLD);
  ImmersX::TimeIntervalParameters time_parameters("/", false);
  ImmersX::IDAParameters          ida_parameters(
    "/MetricFlowSystem<1, 3>/IDA parameters/", &time_parameters);
  initialize_problem(problem);
  using IDA = ImmersX::Compatibility::SUNDIALS::IDA<FieldVector>;
  IDA::AdditionalData data;
  data.final_time                    = 1.e-4;
  data.ic_type                       = IDA::AdditionalData::none;
  data.reset_type                    = IDA::AdditionalData::none;
  data.maximum_non_linear_iterations = 2;
  data.maximum_convergence_failures  = 1;
  IDA solver(data, MPI_COMM_WORLD);
  solver.reinit_vector = [&problem](FieldVector &vector) {
    problem.reinit_state(vector);
  };
  solver.residual = [](double, const auto &, const auto &, auto &residual) {
    residual = 1.;
  };
  solver.setup_jacobian = [](double, const auto &, const auto &, double) {};
  solver.solve_with_jacobian = [](const auto &rhs, auto &solution, double) {
    solution = rhs;
  };
  unsigned int outputs = 0;
  solver.output_step =
    [&outputs](double, const auto &, const auto &, unsigned int) {
      // Bound the old Release failure path, which otherwise keeps publishing
      // the failed state and retrying indefinitely.
      if (++outputs > 1)
        throw std::runtime_error("A failed step was published");
    };
  auto state     = problem.make_state();
  auto state_dot = problem.make_state();
  EXPECT_THROW(solver.solve_dae(state, state_dot),
               ImmersX::Compatibility::SUNDIALS::ExcIDAError);
  EXPECT_EQ(outputs, 1u);
}

TEST(MetricFlowX, BOTH_PressureProviderPreservesDGTracesAndGhostValues)
{
  using namespace dealii;
  using namespace ImmersX;
  ParameterAcceptor::clear();
  Problem                problem(MPI_COMM_WORLD);
  TimeIntervalParameters time("/", false);
  IDAParameters          ida("/MetricFlowSystem<1, 3>/IDA parameters/", &time);
  FiniteElementSpaceParameters<1, 3> parameters("/Pressure space/",
                                                "FE_DGQ(1)");
  initialize_native_parameters(
    problem,
    TestPaths::parameter_path("gtests/parameters/metric_flow_x_pressure.prm"),
    0);
  problem.setup();
  FiniteElementSpace<1, 3> space(problem.triangulation(), parameters);
  const auto               view  = space.view();
  const auto               field = view.field("pressure_jump");
  FieldVector              coefficients;
  coefficients.reinit(field.locally_owned_dofs(), MPI_COMM_WORLD);
  const auto                          &fe = space.finite_element();
  std::vector<types::global_dof_index> indices(fe.n_dofs_per_cell());
  for (const auto &cell : view.dof_handler().active_cell_iterators())
    if (cell->is_locally_owned())
      {
        cell->get_dof_indices(indices);
        for (unsigned int j = 0; j < indices.size(); ++j)
          {
            const auto x = view.mapping().transform_unit_to_real_cell(
              cell, fe.get_unit_support_points()[j]);
            coefficients[indices[j]] = 1. + 2. * x[0] - cell->center()[0];
          }
      }
  coefficients.compress(VectorOperation::insert);
  const auto provider =
    metric_flow_x_pressure_provider(-1. * value(field), coefficients);
  unsigned int local_ghosts = 0;
  for (const auto &cell : view.dof_handler().active_cell_iterators())
    if (!cell->is_artificial())
      {
        local_ghosts += cell->is_ghost();
        for (const double coordinate : {0., 0.5, 1.})
          {
            const auto point =
              view.mapping().transform_unit_to_real_cell(cell,
                                                         Point<1>(coordinate));
            EXPECT_NEAR(provider({0., point, cell->material_id(), cell->id()}),
                        -1. - 2. * point[0] + cell->center()[0],
                        1.e-12);
          }
      }
  if (Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD) > 1)
    {
      EXPECT_GT(Utilities::MPI::sum(local_ghosts, MPI_COMM_WORLD), 0u);
    }

  auto state = problem.make_state();
  auto dot   = problem.make_state();
  problem.initialize_state(state, 0.);
  problem.initialize_state_derivative(dot, 0.);
  auto baseline     = problem.make_state();
  auto pressured    = problem.make_state();
  auto contribution = problem.make_state();
  problem.assemble_residual(0., state, dot, baseline);
  problem.set_external_pressure_provider(provider);
  problem.assemble_residual(0., state, dot, pressured);
  problem.clear_external_pressure_provider();
  pressured -= baseline;
  contribution = 0.;
  problem.add_external_pressure_residual(0., state, provider, contribution);
  auto error = pressured;
  error -= contribution;
  EXPECT_LE(error.l2_norm(), 1.e-10 * std::max(1., contribution.l2_norm()));
  EXPECT_GT(contribution.l2_norm(), 1.e-12);
  for (const auto index : problem.component_dofs(Problem::Component::area))
    if (contribution.locally_owned_elements().is_element(index))
      {
        EXPECT_NEAR(contribution[index], 0., 1.e-14);
      }

  const auto op =
    metric_flow_x_pressure_operator(problem, -1. * value(field), state, 0.);
  op.materialize()->vmult(pressured, coefficients);
  pressured -= contribution;
  EXPECT_LE(pressured.l2_norm(), 1.e-13 * contribution.l2_norm());
  auto dual = problem.make_state();
  for (const auto i : dual.locally_owned_elements())
    dual[i] = 1. + 0.1 * i;
  auto transpose = coefficients;
  op.view.Tvmult(transpose, dual);
  EXPECT_NEAR(transpose * coefficients,
              dual * contribution,
              1.e-11 * std::max(1., std::abs(dual * contribution)));
}


TEST(MetricFlowX, BOTH_MaterializedPressureMatchesGlobalBasisOracle)
{
  using namespace dealii;
  using namespace ImmersX;
  if constexpr (!detail::has_external_pressure_jacobian_visitor<Problem>::value)
    GTEST_SKIP()
      << "The installed MetricFlowX predates local pressure derivatives.";
  ParameterAcceptor::clear();
  Problem                problem(MPI_COMM_WORLD);
  TimeIntervalParameters time("/", false);
  IDAParameters          ida("/MetricFlowSystem<1, 3>/IDA parameters/", &time);
  FiniteElementSpaceParameters<1, 3> parameters("/Pressure oracle/",
                                                "FE_DGQ(1)");
  initialize_native_parameters(
    problem,
    TestPaths::parameter_path("gtests/parameters/metric_flow_x_pressure.prm"),
    0);
  problem.setup();
  FiniteElementSpace<1, 3> space(problem.triangulation(), parameters);
  const auto               view  = space.view();
  const auto               field = view.field("pressure_oracle");
  auto                     state = problem.make_state();
  problem.initialize_state(state, 0.);
  FieldVector basis;
  basis.reinit(field.locally_owned_dofs(), MPI_COMM_WORLD);
  auto actual = problem.make_state(), expected = problem.make_state();
  auto projection = std::make_shared<MetricFlowX::MatrixType>();
  DynamicSparsityPattern sparsity(field.locally_relevant_dofs());
  DoFTools::make_sparsity_pattern(view.dof_handler(), sparsity);
  if (field.locally_owned_dofs().is_element(0))
    sparsity.add(0, basis.size() - 1);
  SparsityTools::distribute_sparsity_pattern(sparsity,
                                             field.locally_owned_dofs(),
                                             MPI_COMM_WORLD,
                                             field.locally_relevant_dofs());
  projection->reinit(field.locally_owned_dofs(),
                     field.locally_owned_dofs(),
                     sparsity,
                     MPI_COMM_WORLD,
                     false);
  for (const auto &cell : view.dof_handler().active_cell_iterators())
    if (cell->is_locally_owned())
      {
        std::vector<types::global_dof_index> indices(
          cell->get_fe().n_dofs_per_cell());
        cell->get_dof_indices(indices);
        ASSERT_EQ(indices.size(), 2u);
        projection->set(indices[0], indices[0], .7);
        projection->set(indices[0], indices[1], .2);
        projection->set(indices[1], indices[0], .1);
        projection->set(indices[1], indices[1], .6);
      }
  projection->compress(VectorOperation::insert);
  auto nonlocal_projection = detail::clone_matrix(*projection);
  if (field.locally_owned_dofs().is_element(0))
    nonlocal_projection->set(0, basis.size() - 1, .125);
  nonlocal_projection->compress(VectorOperation::insert);
  const std::vector<std::shared_ptr<const MetricFlowX::MatrixType>> projections{
    nullptr, projection, nonlocal_projection};
  const auto pressure = -1. * value(field);
  for (const auto flux : {Problem::NumericalFluxType::HLL,
                          Problem::NumericalFluxType::LAX_FRIEDRICHS})
    {
      problem.set_numerical_flux(flux);
      for (const auto &selected_projection : projections)
        {
          const auto op = metric_flow_x_pressure_operator(
            problem, pressure, state, 0., selected_projection);
          EXPECT_TRUE(op.immutable);
          EXPECT_EQ(bool(metric_flow_x_pressure_basis_provider(
                      pressure, selected_projection)),
                    selected_projection != nonlocal_projection);
          MetricFlowX::MatrixType matrix;
          op.materialize_into_matrix(matrix);
          // This deliberately keeps the old global-column calculation as an
          // independent oracle for the new native local derivative traversal.
          for (types::global_dof_index column = 0; column < basis.size();
               ++column)
            {
              basis = 0.;
              if (basis.locally_owned_elements().is_element(column))
                basis[column] = 1.;
              basis.compress(VectorOperation::insert);
              op.view.vmult(expected, basis);
              matrix.vmult(actual, basis);
              actual -= expected;
              EXPECT_LE(actual.l2_norm(),
                        2.e-12 * std::max(1., expected.l2_norm()));
            }
        }
    }

  // A retained pressure linearization keeps its own state/time snapshot and
  // assembled matrix cache. A later operator uses a distinct cache for its
  // changed pressure scale, while the first operator remains usable.
  const auto original_pressure = -1. * value(field);
  const auto retained          = metric_flow_x_pressure_operator(
    problem, original_pressure, state, 0., projection);
  const auto updated_pressure = -2. * value(field);
  const auto updated          = metric_flow_x_pressure_operator(
    problem, updated_pressure, state, 0., projection);

  FieldVector coefficients;
  coefficients.reinit(field.locally_owned_dofs(), MPI_COMM_WORLD);
  for (const auto i : coefficients.locally_owned_elements())
    coefficients[i] = 1. + .137 * i * i;
  coefficients.compress(VectorOperation::insert);
  auto retained_before = problem.make_state();
  retained.view.vmult(retained_before, coefficients);

  // Materialize lazily after the caller changes its source vector. Both
  // operators must still use the state they captured at construction.
  state *= 1.25;
  state.compress(VectorOperation::insert);
  MetricFlowX::MatrixType retained_matrix, updated_matrix;
  retained.materialize_into_matrix(retained_matrix);
  updated.materialize_into_matrix(updated_matrix);

  auto retained_action = problem.make_state();
  auto updated_action  = problem.make_state();
  retained_matrix.vmult(retained_action, coefficients);
  updated_matrix.vmult(updated_action, coefficients);
  auto error = retained_action;
  error -= retained_before;
  EXPECT_LE(error.l2_norm(), 2.e-12 * std::max(1., retained_before.l2_norm()));
  auto doubled_retained_action = retained_action;
  doubled_retained_action *= 2.;
  error = updated_action;
  error -= doubled_retained_action;
  EXPECT_LE(error.l2_norm(), 2.e-12 * std::max(1., updated_action.l2_norm()));

  auto retained_view = problem.make_state();
  auto updated_view  = problem.make_state();
  retained.view.vmult(retained_view, coefficients);
  updated.view.vmult(updated_view, coefficients);
  retained_view -= retained_action;
  updated_view -= updated_action;
  EXPECT_LE(retained_view.l2_norm(),
            2.e-12 * std::max(1., retained_action.l2_norm()));
  EXPECT_LE(updated_view.l2_norm(),
            2.e-12 * std::max(1., updated_action.l2_norm()));
}


TEST(MetricFlowX, BOTH_UnsupportedPressureViewsKeepBasisProbeFallback)
{
  using namespace dealii;
  using namespace ImmersX;
  if constexpr (!detail::has_external_pressure_jacobian_visitor<Problem>::value)
    GTEST_SKIP() << "This regression requires the new native API.";
  ParameterAcceptor::clear();
  Problem                problem(MPI_COMM_WORLD);
  TimeIntervalParameters time("/", false);
  IDAParameters          ida("/MetricFlowSystem<1, 3>/IDA parameters/", &time);
  FiniteElementSpaceParameters<1, 3> continuous_parameters(
    "/Continuous pressure/", "FE_Q(1)");
  FiniteElementSpaceParameters<1, 3> dg_parameters("/Reindexed pressure/",
                                                   "FE_DGQ(1)");
  initialize_native_parameters(
    problem,
    TestPaths::parameter_path("gtests/parameters/metric_flow_x_pressure.prm"),
    0);
  problem.setup();
  FiniteElementSpace<1, 3> continuous_space(problem.triangulation(),
                                            continuous_parameters);
  FiniteElementSpace<1, 3> dg_space(problem.triangulation(), dg_parameters);
  const auto               continuous_view = continuous_space.view();
  const auto               dg_view         = dg_space.view();
  const auto continuous = continuous_view.field("continuous_pressure");
  const auto dg         = dg_view.field("dg_pressure");
  std::vector<types::global_dof_index> indices(dg_view.dof_handler().n_dofs());
  for (types::global_dof_index i = 0; i < indices.size(); ++i)
    indices[i] = i;
  const auto reindexed = dg.reindexed("reindexed_pressure",
                                      dg.locally_owned_dofs(),
                                      dg.locally_relevant_dofs(),
                                      indices);
  ASSERT_TRUE(reindexed.is_reindexed());
  auto state = problem.make_state();
  problem.initialize_state(state, 0.);
  const auto check = [&](const auto &field) {
    SCOPED_TRACE(field.name());
    const auto pressure = -1. * value(field);
    EXPECT_FALSE(bool(metric_flow_x_pressure_basis_provider(pressure)));
    FieldVector coefficients;
    coefficients.reinit(field.locally_owned_dofs(), MPI_COMM_WORLD);
    for (const auto i : coefficients.locally_owned_elements())
      coefficients[i] = 1. + .137 * i * i;
    coefficients.compress(VectorOperation::insert);
    const auto op =
      metric_flow_x_pressure_operator(problem, pressure, state, 0.);
    auto actual = problem.make_state(), expected = problem.make_state();
    op.view.vmult(expected, coefficients);
    ASSERT_GT(expected.l2_norm(), 1.e-12);
    op.materialize()->vmult(actual, coefficients);
    actual -= expected;
    EXPECT_LE(actual.l2_norm(), 2.e-12 * std::max(1., expected.l2_norm()));
  };
  check(continuous);
  check(reindexed);
}


TEST(MetricFlowX, BOTH_PressureOperatorOverwritesImportedDestination)
{
#  ifdef METRIC_FLOW_X_WITH_PETSC
  GTEST_SKIP() << "Epetra Import/Insert assembly modes require Trilinos.";
#  else
  using namespace dealii;
  using namespace ImmersX;
  ParameterAcceptor::clear();
  Problem                problem(MPI_COMM_WORLD);
  TimeIntervalParameters time_interval("/", false);
  IDAParameters ida("/MetricFlowSystem<1, 3>/IDA parameters/", &time_interval);
  initialize_native_parameters(
    problem,
    TestPaths::parameter_path(
      "gtests/parameters/metric_flow_x_pressure_vector_state.prm"),
    0);
  DomainParameters<3> background_parameters("/Pressure overwrite/background/");
  background_parameters.arguments_for_grid = "-0.2:0.2:false";
  background_parameters.initial_refinement = 2;
  Domain<3> background(background_parameters);
  background.make_grid();
  DomainParameters<1, 3> vessel_parameters("/Pressure overwrite/vessels/");
  vessel_parameters.name_of_grid =
    TestPaths::data_filename("tests/metric_flow_x_two_vessels_rcr.vtk");
  vessel_parameters.read_vtk_fields = true;
  Domain<1, 3> vessels(vessel_parameters, problem.triangulation());
  problem.setup([&](const auto &coarse, const unsigned int refinement) {
    vessel_parameters.initial_refinement = refinement;
    vessels.prepare_grid(coarse);
    const ImmersedRepartitioner<1, 3> policy(background.triangulation());
    vessels.finalize_grid(policy);
  });
  const auto ranks = Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD);
  if (ranks > 2)
    {
      const auto local_cells =
        problem.triangulation().n_locally_owned_active_cells();
      EXPECT_EQ(Utilities::MPI::sum(static_cast<unsigned int>(local_cells > 0),
                                    MPI_COMM_WORLD),
                2u);
      EXPECT_EQ(Utilities::MPI::min(local_cells, MPI_COMM_WORLD), 0u);
    }

  FiniteElementSpaceParameters<1, 3> parameters("/Pressure overwrite/space/",
                                                "FE_DGQ(1)");
  FiniteElementSpace<1, 3>           space(problem.triangulation(), parameters);
  const auto                         view  = space.view();
  const auto                         field = view.field("pressure");
  FieldVector                        coefficients;
  coefficients.reinit(field.locally_owned_dofs(), MPI_COMM_WORLD);
  for (const auto i : coefficients.locally_owned_elements())
    coefficients[i] = 1. + .125 * i;
  coefficients.compress(VectorOperation::insert);
  const auto       saved_coefficients = coefficients;
  constexpr double time               = .001;
  auto             state              = problem.make_state();
  problem.initialize_state(state, time);
  const auto saved_state = state;
  const auto pressure    = -1. * value(field);
  const auto provider = metric_flow_x_pressure_provider(pressure, coefficients);
  auto       expected = problem.make_state();
  expected            = 0.;
  problem.add_external_pressure_residual(time, state, provider, expected);
  ASSERT_GT(expected.l2_norm(), 1.e-12);
  const auto op =
    metric_flow_x_pressure_operator(problem, pressure, state, time);
  const auto check = [&](const FieldVector &actual,
                         const FieldVector &reference) {
    auto error = problem.make_state();
    error.equ(1., actual);
    error -= reference;
    EXPECT_LE(error.l2_norm(), 1.e-13 * std::max(1., reference.l2_norm()));
    EXPECT_FALSE(actual.has_ghost_elements());
    EXPECT_EQ(actual.locally_owned_elements(), problem.locally_owned_dofs());
  };

  auto destination = problem.make_state();
  op.view.vmult(destination, coefficients);
  check(destination, expected);
  destination = 17.;
  op.view.vmult(destination, coefficients);
  check(destination, expected);

  // A different owned partition forces an Epetra Import/Insert. Scalar zeroing
  // preserves that mode, including on ranks with no destination entries.
  FieldVector source;
  source.reinit(Utilities::MPI::create_evenly_distributed_partitioning(
                  MPI_COMM_WORLD, state.size()),
                MPI_COMM_WORLD);
  source = 11.;
  const auto different_partition =
    source.locally_owned_elements() != destination.locally_owned_elements();
  if (ranks > 2)
    {
      EXPECT_GT(Utilities::MPI::sum(static_cast<unsigned int>(
                                      different_partition),
                                    MPI_COMM_WORLD),
                0u);
    }
  destination = source;
  op.view.vmult(destination, coefficients);
  check(destination, expected);

  auto zero_coefficients = coefficients;
  zero_coefficients      = 0.;
  auto zero              = problem.make_state();
  zero                   = 0.;
  destination            = source;
  op.view.vmult(destination, zero_coefficients);
  check(destination, zero);
  destination = source;
  op.view.vmult(destination, coefficients);
  check(destination, expected);

  auto state_error = problem.make_state();
  state_error.equ(1., state);
  state_error -= saved_state;
  EXPECT_EQ(state_error.l2_norm(), 0.);
  auto coefficient_error = coefficients;
  coefficient_error -= saved_coefficients;
  EXPECT_EQ(coefficient_error.l2_norm(), 0.);
#  endif
}


TEST(MetricFlowX, BOTH_MPI_PartialWallPressureUsesNominalSectionAverage)
{
  using namespace dealii;
  using namespace ImmersX;
  ParameterAcceptor::clear();
  Problem                problem(MPI_COMM_WORLD);
  TimeIntervalParameters time("/", false);
  IDAParameters          ida("/MetricFlowSystem<1, 3>/IDA parameters/", &time);
  FiniteElementSpaceParameters<1, 3> parameters("/Covered pressure space/",
                                                "FE_DGQ(1)");
  initialize_native_parameters(
    problem,
    TestPaths::parameter_path("gtests/parameters/metric_flow_x_pressure.prm"),
    0);
  problem.setup();
  FiniteElementSpace<1, 3> space(problem.triangulation(), parameters);
  const auto               view  = space.view();
  const auto               field = view.field("pressure_jump");
  const QGauss<1>          quadrature(2);
  FEValues<1, 3>           values(view.mapping(),
                        view.finite_element(),
                        quadrature,
                        update_JxW_values);
  std::vector<detail::CouplingPoint<3>> samples;
  for (const auto &cell : view.dof_handler().active_cell_iterators())
    if (cell->is_locally_owned())
      {
        values.reinit(cell);
        for (const auto q : values.quadrature_point_indices())
          for (unsigned int section = 0; section < 2; ++section)
            {
              detail::CouplingPoint<3> point;
              point.point =
                section == 0 ? Point<3>(.5, .5, .5) : Point<3>(2., 2., 2.);
              point.weight                = .5 * values.JxW(q);
              point.source_entity_id      = cell->global_active_cell_index();
              point.representative_qpoint = q;
              point.section_qpoint        = section;
              samples.push_back(point);
            }
      }
  parallel::distributed::Triangulation<3> tissue(MPI_COMM_WORLD);
  GridGenerator::hyper_cube(tissue, 0., 1.);
  tissue.refine_global(1);
  MappingQ1<3>        tissue_mapping;
  GridTools::Cache<3> cache(tissue, tissue_mapping);
  const auto          supports =
    make_overlap_supports(IntegrationSupport<1, 3>(problem.triangulation()),
                          view.mapping(),
                          quadrature,
                          samples,
                          cache);
  const auto [projection, metric] =
    make_metric_flow_x_pressure_projection(field, supports.overlap);
  FieldVector coefficients;
  coefficients.reinit(field.locally_owned_dofs(), MPI_COMM_WORLD);
  std::vector<types::global_dof_index> indices(
    view.finite_element().n_dofs_per_cell());
  for (const auto &cell : view.dof_handler().active_cell_iterators())
    if (cell->is_locally_owned())
      {
        cell->get_dof_indices(indices);
        for (unsigned int j = 0; j < indices.size(); ++j)
          {
            const auto point = view.mapping().transform_unit_to_real_cell(
              cell, view.finite_element().unit_support_point(j));
            coefficients[indices[j]] = 1. + 2. * point[0] - cell->center()[0];
          }
      }
  coefficients.compress(VectorOperation::insert);
  const auto provider = metric_flow_x_pressure_provider(-1. * value(field),
                                                        coefficients,
                                                        projection);
  for (const auto &cell : view.dof_handler().active_cell_iterators())
    if (!cell->is_artificial())
      for (const double coordinate : {0., .5, 1.})
        {
          const auto point =
            view.mapping().transform_unit_to_real_cell(cell,
                                                       Point<1>(coordinate));
          EXPECT_NEAR(provider({0., point, cell->material_id(), cell->id()}),
                      .5 * (-1. - 2. * point[0] + cell->center()[0]),
                      1.e-12);
        }
  auto state = problem.make_state();
  problem.initialize_state(state, 0.);
  auto       actual = problem.make_state(), expected = problem.make_state();
  const auto projected_operator = metric_flow_x_pressure_operator(
    problem, -1. * value(field), state, 0., projection);
  const auto full_operator =
    metric_flow_x_pressure_operator(problem, -1. * value(field), state, 0.);
  projected_operator.materialize()->vmult(actual, coefficients);
  full_operator.view.vmult(expected, coefficients);
  expected *= .5;
  actual -= expected;
  EXPECT_LT(actual.l2_norm(), 1.e-11 * std::max(1., expected.l2_norm()));
  auto dual = problem.make_state();
  for (const auto i : dual.locally_owned_elements())
    dual[i] = 1. + .1 * i;
  auto transpose = coefficients;
  projected_operator.view.Tvmult(transpose, dual);
  EXPECT_NEAR(transpose * coefficients,
              dual * expected,
              1.e-10 * std::max(1., std::abs(dual * expected)));
  const auto pressure_state_sparsity =
    metric_flow_x_pressure_state_sparsity(problem);
  const auto projected_state_operator =
    metric_flow_x_pressure_state_operator(problem,
                                          -1. * value(field),
                                          coefficients,
                                          state,
                                          0.,
                                          projection,
                                          pressure_state_sparsity);
  const auto full_state_operator =
    metric_flow_x_pressure_state_operator(problem,
                                          -1. * value(field),
                                          coefficients,
                                          state,
                                          0.,
                                          {},
                                          pressure_state_sparsity);
  EXPECT_TRUE(projected_state_operator.immutable);
  EXPECT_TRUE(full_state_operator.immutable);
  projected_state_operator.view.vmult(actual, dual);
  full_state_operator.view.vmult(expected, dual);
  EXPECT_GT(expected.l2_norm(), 1.e-12);
  expected *= .5;
  actual -= expected;
  EXPECT_LT(actual.l2_norm(), 1.e-11 * std::max(1., expected.l2_norm()));

  // The compact matrix has the same action as native assembly into the full
  // state-Jacobian pattern, while storing entries only on pressure-dependent
  // trace rows.
  auto full_pattern_pressure_matrix =
    std::make_shared<MetricFlowX::MatrixType>();
  full_pattern_pressure_matrix->reinit(problem.state_jacobian_matrix());
  problem.add_external_pressure_state_jacobian(
    0.,
    state,
    metric_flow_x_pressure_provider(-1. * value(field), coefficients),
    *full_pattern_pressure_matrix);
  auto compact_pressure_matrix = full_state_operator.materialize();
  compact_pressure_matrix->vmult(actual, dual);
  full_pattern_pressure_matrix->vmult(expected, dual);
  actual -= expected;
  EXPECT_LT(actual.l2_norm(), 1.e-11 * std::max(1., expected.l2_norm()));
  expect_compact_pressure_pattern(problem,
                                  *compact_pressure_matrix,
                                  problem.state_jacobian_matrix());

  // A later pressure snapshot must not mutate the matrix retained by an older
  // operator.
  auto retained_before = problem.make_state();
  full_state_operator.view.vmult(retained_before, dual);
  auto changed_coefficients = coefficients;
  changed_coefficients *= 2.;
  const auto changed_operator =
    metric_flow_x_pressure_state_operator(problem,
                                          -1. * value(field),
                                          changed_coefficients,
                                          state,
                                          0.,
                                          {},
                                          pressure_state_sparsity);
  auto retained_after = problem.make_state();
  full_state_operator.view.vmult(retained_after, dual);
  retained_after -= retained_before;
  EXPECT_LT(retained_after.l2_norm(),
            1.e-12 * std::max(1., retained_before.l2_norm()));
  auto changed_action = problem.make_state();
  changed_operator.view.vmult(changed_action, dual);
  changed_action -= retained_before;
  changed_action -= retained_before;
  EXPECT_LT(changed_action.l2_norm(),
            1.e-11 * std::max(1., retained_before.l2_norm()));
}


TEST(MetricFlowX, PressureStateJacobianSelection)
{
  using NumericalFlux = PressureStateJacobianOptions::NumericalFluxType;
  using Transmission  = PressureStateJacobianOptions::InteriorTransmission;

  PressureStateJacobianOptions flow;
  EXPECT_TRUE(ImmersX::detail::needs_external_pressure_state_jacobian(flow));

  flow.interior_transmission = Transmission::flux;
  EXPECT_FALSE(ImmersX::detail::needs_external_pressure_state_jacobian(flow));

  flow.interior_transmission = Transmission::state;
  flow.numerical_flux        = NumericalFlux::HLL_HDG;
  EXPECT_FALSE(ImmersX::detail::needs_external_pressure_state_jacobian(flow));

  flow.numerical_flux = NumericalFlux::LAX_FRIEDRICHS;
  EXPECT_FALSE(ImmersX::detail::needs_external_pressure_state_jacobian(flow));

  flow.numerical_flux = NumericalFlux::UNKNOWN;
  EXPECT_TRUE(ImmersX::detail::needs_external_pressure_state_jacobian(flow));

  EXPECT_TRUE(ImmersX::detail::needs_external_pressure_state_jacobian(
    LegacyPressureStateJacobian{}));
}


#else

TEST(MetricFlowX, FeatureMacroIsEnabled)
{
  GTEST_SKIP() << "MetricFlowX or deal.II SUNDIALS support is unavailable.";
}

#endif
