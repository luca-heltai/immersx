// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on
// the deal.II library.
//
// ---------------------------------------------------------------------

#include <deal.II/base/function.h>
#include <deal.II/base/parameter_acceptor.h>

#include <deal.II/dofs/dof_tools.h>

#include <deal.II/numerics/vector_tools.h>

#include <gtest/gtest.h>
#include <immersx/io/utils.h>
#include <immersx/physics/elastodynamics.h>
#include <immersx/physics/elastodynamics_semidiscrete.h>

#include <cmath>
#include <map>
#include <string>

using namespace dealii;
using namespace ImmersX;

namespace
{
  using Problem    = ElastodynamicsSolver<2>;
  using VectorType = Problem::VectorType;

  void
  configure_reuse_problem(const std::string &additional_parameters)
  {
    initialize_parameters_from_string(R"(
      subsection Elastodynamics
        set Dirichlet boundary ids =
        subsection Domain
          set Grid generator = hyper_cube
          set Grid generator arguments = 0: 1: true
          set Initial refinement = 1
          set Triangulation type = distributed
        end
        subsection Material properties
          subsection default
            set Density = 1
            set Lame mu = 1
            set Lame lambda = 1
            set Rayleigh alpha = 0
            set Rayleigh beta = 0
            set Viscosity eta = 0
          end
        end
        subsection Solver
          subsection Control
            set Max steps = 1000
            set Reduction = 1.e-12
            set Tolerance = 1.e-13
          end
        end
      end
    )" + additional_parameters);
  }

  VectorType
  component_direction(const Problem &problem, const unsigned int component)
  {
    VectorType direction;
    direction.reinit(problem.locally_owned_dofs(), MPI_COMM_WORLD);
    VectorTools::interpolate(problem.mapping(),
                             problem.dof_handler(),
                             ComponentSelectFunction<2>(component, 2),
                             direction);
    return direction;
  }

  double
  resultant(const Problem     &problem,
            const VectorType  &force,
            const unsigned int component)
  {
    // A constant test function integrates the volume and boundary loads.
    return component_direction(problem, component) * force;
  }

  std::map<types::global_dof_index, Point<2>>
  support_points(const Problem &problem)
  {
    return DoFTools::map_dofs_to_support_points(problem.mapping(),
                                                problem.dof_handler());
  }

  void
  refine_lower_left(Problem &problem)
  {
    auto &tria =
      const_cast<parallel::TriangulationBase<2> &>(problem.triangulation());
    // Keep the isolated refinement patch: Domain's island smoothing would
    // otherwise remove its refine flag and leave a uniform mesh.
    tria.set_mesh_smoothing(
      Triangulation<2>::limit_level_difference_at_vertices);
    for (const auto &cell : tria.active_cell_iterators())
      if (cell->is_locally_owned() && cell->center()[0] < 0.5 &&
          cell->center()[1] < 0.5)
        cell->set_refine_flag();
    tria.execute_coarsening_and_refinement();
  }
} // namespace


TEST(Elastodynamics, BOTH_StaticLoadsSurviveRefinementAndRepeatedAssembly)
{
  ParameterAcceptor::clear();
  ElastodynamicsParameters<2> parameters;
  configure_reuse_problem(R"(
    subsection Elastodynamics
      set Dirichlet boundary ids = 0
      set Neumann boundary ids = 1
      subsection Functions
        subsection Body force
          set Function constants = theta=3
          set Function expression = theta*x*x; y*y
        end
        subsection Neumann boundary
          set Function expression = 3; -2
        end
        subsection Displacement boundary
          set Function expression = 1+x; 0
        end
        subsection Velocity boundary
          set Function expression = 2; 3
        end
      end
    end
  )");

  Problem problem(parameters);
  problem.make_grid();
  problem.setup_fe();

  types::global_dof_index previous_dofs = 0;
  for (unsigned int cycle = 0; cycle < 2; ++cycle)
    {
      problem.setup_system();
      problem.assemble_operators();
      EXPECT_EQ(problem.assembly_statistics().spatial_operators, cycle + 1u);
      EXPECT_GT(problem.n_dofs(), previous_dofs);
      previous_dofs = problem.n_dofs();

      // u=(1,0) has unit squared norm and zero strain on the unit square.
      const auto direction = component_direction(problem, 0);
      VectorType product;
      product.reinit(direction);
      for (unsigned int repeat = 0; repeat < 2; ++repeat)
        {
          problem.assemble_operators();
          problem.mass_matrix().vmult(product, direction);
          EXPECT_NEAR(direction * product, 1., 1.e-12);
          problem.stiffness_matrix().vmult(product, direction);
          EXPECT_NEAR(product.l2_norm(), 0., 1.e-12);
          EXPECT_EQ(problem.assembly_statistics().spatial_operators,
                    cycle + 1u);
        }

      VectorType force;
      const auto constraint_updates = problem.assembly_statistics().constraints;
      for (const double time : {0., 0.5, 0.})
        {
          problem.update_constraints(time);
          EXPECT_EQ(problem.assembly_statistics().constraints,
                    constraint_updates);
          problem.body_force_at_time(time, force);
          EXPECT_NEAR(resultant(problem, force, 0), 4., 1.e-12);
          EXPECT_NEAR(resultant(problem, force, 1), -5. / 3., 1.e-12);
          EXPECT_EQ(problem.assembly_statistics().body_force, cycle + 1u);
        }
      if (cycle == 0)
        problem.refine_global();
    }
}


TEST(Elastodynamics, BOTH_CoupledSetupOmitsStandaloneMatrices)
{
  ParameterAcceptor::clear();
  ElastodynamicsParameters<2> parameters;
  configure_reuse_problem(R"(
    subsection Elastodynamics
      set Robin boundary ids = 0,1
      subsection Fixed step
        set Policy = fixed
        set Time step = 0.1
      end
      subsection Functions
        subsection Robin coefficient
          set Function expression = 2+x+t
        end
      end
    end
  )");

  Problem problem(parameters);
  problem.make_grid();
  problem.setup_fe();
  problem.setup_system(false);
  problem.assemble_operators();

  EXPECT_GT(problem.homogeneous_mass_matrix().n_nonzero_elements(), 0u);
  EXPECT_THROW(problem.homogeneous_stiffness_matrix(), ExceptionBase);
  EXPECT_THROW(problem.homogeneous_damping_matrix(), ExceptionBase);

  EXPECT_EQ(problem.assembly_statistics().robin_operators, 1u);
  problem.update_boundary_operators(0.);
  EXPECT_EQ(problem.assembly_statistics().robin_operators, 1u);
  const auto x_translation = component_direction(problem, 0);
  VectorType action;
  action.reinit(x_translation);
  problem.stiffness_matrix().vmult(action, x_translation);
  EXPECT_NEAR(x_translation * action, 5., 1.e-12);
  problem.update_boundary_operators(.4);
  EXPECT_EQ(problem.assembly_statistics().robin_operators, 2u);
  problem.stiffness_matrix().vmult(action, x_translation);
  EXPECT_NEAR(x_translation * action, 5.8, 1.e-12);

  VectorType acceleration;
  problem.initial_acceleration(acceleration);
  EXPECT_TRUE(std::isfinite(acceleration.l2_norm()));
  EXPECT_THROW(problem.solve(), ExceptionBase);
}


TEST(Elastodynamics, BOTH_TimeDependentLoadsUseConfiguredTimeVariable)
{
  ParameterAcceptor::clear();
  ElastodynamicsParameters<2> parameters;
  configure_reuse_problem(R"(
    subsection Elastodynamics
      set Neumann boundary ids = 1
      subsection Functions
        subsection Body force
          set Variable names = x,y,tau
          set Function expression = x+tau; 2*y-3*tau
        end
        subsection Neumann boundary
          set Variable names = x,y,tau
          set Function expression = 2*tau; 3*tau
        end
      end
    end
  )");

  Problem problem(parameters);
  problem.make_grid();
  problem.setup_fe();
  problem.setup_system();

  VectorType force;
  // Residual evaluations can revisit earlier candidate times after rejection.
  for (const double time : {0., 0.25, 0.25, 0.75, 0.25})
    {
      problem.body_force_at_time(time, force);
      EXPECT_NEAR(resultant(problem, force, 0), 0.5 + 3. * time, 1.e-12);
      EXPECT_NEAR(resultant(problem, force, 1), 1., 1.e-12);
    }
  EXPECT_EQ(problem.assembly_statistics().body_force, 4u);
}


TEST(Elastodynamics, BOTH_TimeDependentConstraintsRefreshAfterInitialState)
{
  ParameterAcceptor::clear();
  ElastodynamicsParameters<2> parameters;
  configure_reuse_problem(R"(
    subsection Elastodynamics
      set Dirichlet boundary ids = 0,1,2,3
      subsection Functions
        subsection Displacement boundary
          set Variable names = x,y,tau
          set Function expression = (1+x)*tau; 2*tau
        end
        subsection Velocity boundary
          set Variable names = x,y,tau
          set Function expression = (1+x)*(1+tau); 2+tau
        end
        subsection Initial velocity
          set Function expression = 7; 8
        end
      end
    end
  )");

  Problem problem(parameters);
  problem.make_grid();
  problem.setup_fe();
  problem.setup_system();
  problem.assemble_operators();
  problem.set_initial_conditions();
  const auto points      = support_points(problem);
  const auto x_component = component_direction(problem, 0);

  double previous_time = -1.;
  for (const double time : {0., 0.25, 0.25, 0.75, 0.25})
    {
      const auto previous_updates = problem.assembly_statistics().constraints;
      problem.update_constraints(time);
      EXPECT_EQ(problem.assembly_statistics().constraints,
                previous_updates + (time != previous_time ? 1u : 0u));
      previous_time = time;
      for (const auto index : problem.locally_owned_dofs())
        if (problem.constraints().is_constrained(index))
          {
            const bool   is_x  = x_component(index) > 0.5;
            const double scale = 1. + points.at(index)[0];
            EXPECT_NEAR(problem.constraints().get_inhomogeneity(index),
                        is_x ? scale * time : 2. * time,
                        1.e-13);
            EXPECT_NEAR(problem.velocity_constraints().get_inhomogeneity(index),
                        is_x ? scale * (1. + time) : 2. + time,
                        1.e-13);
          }
    }
}


TEST(Elastodynamics, BOTH_TrapezoidalMovingBoundaryWithHangingNodes)
{
  ParameterAcceptor::clear();
  ElastodynamicsParameters<2> parameters;
  configure_reuse_problem(R"(
    subsection Elastodynamics
      set Dirichlet boundary ids = 0,1,2,3
      subsection Fixed step
        set Policy = fixed
        set Strategy = trapezoidal
        set Time step = 0.025
      end
      subsection Functions
        subsection Body force
          set Function expression = 2*(1+x); 0
        end
        subsection Displacement boundary
          set Function expression = t*t*(1+x); 0
        end
      end
    end
  )");

  Problem problem(parameters);
  problem.make_grid();
  refine_lower_left(problem);
  problem.setup_fe();
  problem.setup_system();
  problem.assemble_operators();
  problem.set_initial_conditions();
  EXPECT_EQ(problem.system_matrix().m(), 0u);

  AffineConstraints<double> hanging;
  hanging.reinit(problem.locally_owned_dofs(), problem.locally_relevant_dofs());
  DoFTools::make_hanging_node_constraints(problem.dof_handler(), hanging);
  hanging.close();
  EXPECT_GT(Utilities::MPI::sum(hanging.n_constraints(), MPI_COMM_WORLD), 0u);

  const auto points      = support_points(problem);
  const auto x_component = component_direction(problem, 0);
  // Affine space dependence and quadratic time dependence are represented
  // exactly by Q1 and the trapezoidal rule, including hanging-node traces.
  for (unsigned int step = 0; step < 3; ++step)
    {
      if (step == 1)
        parameters.fixed_step_parameters.time_step = 0.01;
      problem.advance_one_timestep();
      EXPECT_EQ(problem.system_matrix().m(), 2 * problem.n_dofs());
      const double time   = problem.current_time();
      const auto  &matrix = problem.system_matrix();
      for (const auto row : problem.locally_owned_dofs())
        {
          const bool constrained = problem.constraints().is_constrained(row);
          EXPECT_EQ(matrix.row_length(row), 2u);
          const double diagonal =
            problem.diagonal_mass_matrix().diag_element(row);
          EXPECT_NEAR(matrix.el(row, row),
                      constrained ? 1. : diagonal / problem.time_step(),
                      1.e-13);
          EXPECT_NEAR(matrix.el(row, problem.n_dofs() + row),
                      constrained ? 0. : -0.5 * diagonal,
                      1.e-13);
        }
      for (const auto index : problem.locally_owned_dofs())
        {
          const double scale = x_component(index) * (1. + points.at(index)[0]);
          EXPECT_NEAR(problem.displacement()(index),
                      time * time * scale,
                      1.e-10);
          EXPECT_NEAR(problem.velocity()(index), 2. * time * scale, 1.e-9);
        }
      EXPECT_EQ(problem.assembly_statistics().time_system_matrix,
                step == 0 ? 1u : 2u);
    }
  EXPECT_EQ(problem.assembly_statistics().spatial_operators, 1u);
  EXPECT_EQ(problem.assembly_statistics().body_force, 1u);
  EXPECT_EQ(problem.assembly_statistics().time_system_matrix, 2u);
}


TEST(Elastodynamics, BOTH_BackwardEulerMovingBoundaryWithHangingNodes)
{
  ParameterAcceptor::clear();
  ElastodynamicsParameters<2> parameters;
  configure_reuse_problem(R"(
    subsection Elastodynamics
      set Dirichlet boundary ids = 0,1,2,3
      subsection Material properties
        subsection default
          set Rayleigh alpha = 1
        end
      end
      subsection Fixed step
        set Policy = fixed
        set Strategy = backward_euler
        set Time step = 0.025
      end
      subsection Functions
        subsection Body force
          set Function expression = 1+x; 0
        end
        subsection Displacement boundary
          set Function expression = t*(1+x); 0
        end
        subsection Initial velocity
          set Function expression = 1+x; 0
        end
      end
    end
  )");

  Problem problem(parameters);
  problem.make_grid();
  refine_lower_left(problem);
  problem.setup_fe();
  problem.setup_system();
  problem.assemble_operators();
  problem.set_initial_conditions();
  AffineConstraints<double> hanging;
  hanging.reinit(problem.locally_owned_dofs(), problem.locally_relevant_dofs());
  DoFTools::make_hanging_node_constraints(problem.dof_handler(), hanging);
  hanging.close();
  EXPECT_GT(Utilities::MPI::sum(hanging.n_constraints(), MPI_COMM_WORLD), 0u);
  const auto points      = support_points(problem);
  const auto x_component = component_direction(problem, 0);

  // u=t*(1+x,0) has zero acceleration and interior elastic force. With
  // Rayleigh alpha=1 its nonzero damping force is exactly (1+x,0).
  for (unsigned int step = 0; step < 3; ++step)
    {
      problem.advance_one_timestep();
      for (const auto index : problem.locally_owned_dofs())
        {
          const double scale = x_component(index) * (1. + points.at(index)[0]);
          EXPECT_NEAR(problem.displacement()(index),
                      problem.current_time() * scale,
                      1.e-10);
          EXPECT_NEAR(problem.velocity()(index), scale, 1.e-9);
        }
    }
  EXPECT_EQ(problem.assembly_statistics().spatial_operators, 1u);
  EXPECT_EQ(problem.assembly_statistics().body_force, 1u);
  EXPECT_EQ(problem.assembly_statistics().time_system_matrix, 1u);
}


TEST(Elastodynamics, BOTH_RetainedMatrixOwnersSurviveRobinUpdates)
{
  ParameterAcceptor::clear();
  ElastodynamicsParameters<2> parameters;
  configure_reuse_problem(R"(
    subsection Elastodynamics
      set Dirichlet boundary ids = 0
      set Robin boundary ids = 1
      subsection Material properties
        subsection default
          set Rayleigh alpha = 2
        end
      end
      subsection Functions
        subsection Robin coefficient
          set Function expression = 2+t
        end
        subsection Displacement boundary
          set Function expression = t; 0
        end
      end
    end
  )");

  Problem problem(parameters);
  problem.make_grid();
  problem.setup_fe();
  problem.setup_system();
  problem.assemble_operators();

  StateLayout                     layout;
  SemiDiscreteModel<VectorType>   model;
  SemidiscreteBuilder<VectorType> builder(layout, model);
  const auto                      fields    = contribute(builder, problem);
  const auto                      u         = fields.displacement.id();
  const auto                      v         = fields.velocity.id();
  const auto                      direction = component_direction(problem, 0);
  VectorType                      zero, raw_diagonal_before, product;
  zero.reinit(direction);
  raw_diagonal_before.reinit(direction);
  product.reinit(direction);
  problem.diagonal_mass_matrix().vmult(raw_diagonal_before, direction);
  StateView<VectorType> state0(layout, 0.);
  state0.bind(u, zero).bind(v, zero);
  const EvaluationContext<VectorType> context0(0., state0);
  model.update_context(context0);
  const auto retained0 = model.retained_linearization(context0);
  const auto mass0 =
    retained0.derivative_matrix_operator(v, v, context0).value();
  const auto diagonal0 =
    retained0.derivative_matrix_operator(u, u, context0).value();
  const auto negative_diagonal0 =
    retained0.state_matrix_operator(u, v, context0).value();
  const auto identity0 =
    retained0.state_matrix_operator(u, u, context0).value();
  const auto damping0 = retained0.state_matrix_operator(v, v, context0).value();
  const auto stiffness0 =
    retained0.state_matrix_operator(v, u, context0).value();
  stiffness0.view.vmult(product, direction);
  const double initial_energy      = direction * product;
  const auto   same_direct_sources = [](const auto &left, const auto &right) {
    if (left.direct_matrix_terms.empty() ||
        left.direct_matrix_terms.size() != right.direct_matrix_terms.size())
      return false;
    for (std::size_t i = 0; i < left.direct_matrix_terms.size(); ++i)
      if (left.direct_matrix_terms[i].source.get() !=
          right.direct_matrix_terms[i].source.get())
        return false;
    return true;
  };

  // Materializing the identity mask must not overwrite the diagonal mass owner.
  identity0.matrix();
  problem.diagonal_mass_matrix().vmult(product, direction);
  product -= raw_diagonal_before;
  EXPECT_EQ(product.l2_norm(), 0.);

  for (const double time : {0., 0.5, 0.5, 0.})
    {
      StateView<VectorType> state(layout, time);
      state.bind(u, zero).bind(v, zero);
      const EvaluationContext<VectorType> context(time, state);
      model.update_context(context);
      const auto snapshot = model.retained_linearization(context);
      const auto mass =
        snapshot.derivative_matrix_operator(v, v, context).value();
      const auto diagonal =
        snapshot.derivative_matrix_operator(u, u, context).value();
      const auto negative_diagonal =
        snapshot.state_matrix_operator(u, v, context).value();
      const auto identity =
        snapshot.state_matrix_operator(u, u, context).value();
      const auto damping =
        snapshot.state_matrix_operator(v, v, context).value();
      const auto stiffness =
        snapshot.state_matrix_operator(v, u, context).value();
      EXPECT_TRUE(mass.immutable && diagonal.immutable && damping.immutable &&
                  stiffness.immutable && negative_diagonal.immutable &&
                  identity.immutable);
      EXPECT_TRUE(same_direct_sources(mass, mass0));
      EXPECT_TRUE(same_direct_sources(diagonal, diagonal0));
      EXPECT_TRUE(same_direct_sources(negative_diagonal, negative_diagonal0));
      EXPECT_TRUE(same_direct_sources(identity, identity0));
      EXPECT_TRUE(same_direct_sources(damping, damping0));
      const auto current_stiffness = model.state_matrix_operator(v, u, context);
      ASSERT_TRUE(current_stiffness.has_value());
      EXPECT_TRUE(same_direct_sources(stiffness, *current_stiffness));
      if (time == 0.5)
        {
          EXPECT_FALSE(same_direct_sources(stiffness, stiffness0));
        }
      stiffness.view.vmult(product, direction);
      // Constant x displacement has unit squared boundary norm on x=1.
      EXPECT_NEAR(direction * product - initial_energy, time, 1.e-11);
      stiffness0.view.vmult(product, direction);
      EXPECT_NEAR(direction * product, initial_energy, 1.e-12);
    }

  // A new spatial assembly replaces the current owners even at the same time.
  problem.setup_system();
  problem.assemble_operators();
  model.update_context(context0);
  const auto rebuilt = model.retained_linearization(context0);
  EXPECT_NE(rebuilt.derivative_matrix_operator(v, v, context0)->matrix().get(),
            mass0.matrix().get());
  EXPECT_NE(rebuilt.derivative_matrix_operator(u, u, context0)->matrix().get(),
            diagonal0.matrix().get());
  EXPECT_NE(rebuilt.state_matrix_operator(v, v, context0)->matrix().get(),
            damping0.matrix().get());
  stiffness0.view.vmult(product, direction);
  EXPECT_NEAR(direction * product, initial_energy, 1.e-12);
}
