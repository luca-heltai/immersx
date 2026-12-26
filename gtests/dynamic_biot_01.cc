// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <deal.II/base/config.h>

#include <gtest/gtest.h>
#include <immersx/io/utils.h>
#include <immersx/physics/dynamic_biot.h>

#include <fstream>
#include <sstream>

#include "test_paths.h"

using namespace ImmersX;


#ifdef DEAL_II_WITH_SUNDIALS
#  include <deal.II/base/function_parser.h>

#  include <deal.II/numerics/vector_tools.h>

#  include <immersx/core/sundials_ida_adapter.h>
#  include <immersx/core/theta_method_adapter.h>
#  include <immersx/physics/dynamic_biot_semidiscrete.h>

TEST(DynamicBiotAdapter, BOTH_MovingBoundaryAndJacobians)
{
  ParameterAcceptor::clear();
  DynamicBiotParameters<2> parameters;
  TimeIntervalParameters   interval;
  IDAParameters            controls;
  initialize_parameters_from_string(R"(
    subsection Dynamic Biot
      set Dirichlet boundary ids = 0, 2, 3
      set Robin boundary ids = 1
      set Pore pressure boundary ids = 0, 1, 2, 3
      subsection Domain
        set Grid generator arguments = 0:1:true
        set Initial refinement = 1
      end
      subsection Material properties
        subsection default
          set Density = 2
          set Shear modulus = 2
          set Shear viscosity = 0.3
          set Fiber direction = 1, 1
          set Fiber modulus = 3
          set Fiber viscosity = 0.6
          set Bulk compliance = 0.005
          set Bulk viscosity = 20
          set Biot coefficient = 0.8
          set Biot anisotropy = 0.4
          set Storage coefficient = 0.3
        end
      end
      subsection Functions
        subsection Dirichlet boundary conditions
          set Function expression = t^3*(0.005*x+y); 0; 0; t^3*(1+x+y)
        end
        subsection Right hand side
          set Function expression = 12*t*(0.005*x+y)+t^3; t^3
        end
        subsection Fluid source
          set Function expression = 3*t^2*(0.3*(1+x+y)+0.204)
        end
        subsection Robin coefficient
          set Function expression = 1+t
        end
        subsection Robin boundary conditions 1
          set Function expression = t^3*(1.01-0.8*(2+y)+(1+t)*(0.005+y))+0.3045*t^2; t^3*(2.75-0.2*(2+y))+1.35*t^2
        end
        subsection Exact solution
          set Function expression = t^3*(0.005*x+y); 0; t^3*(0.8*(1+x+y)-1)-0.3*t^2; t^3*(1+x+y)
        end
      end
    end
  )");
  interval.final_time           = 0.1;
  interval.output_time_interval = 0.05;
  // Differentiating the prescribed trace amplifies changes of BDF step size.
  // Limit growth through startup while retaining adaptive order and step size.
  controls.maximum_step_size  = 8.e-4;
  controls.maximum_order      = 3;
  controls.absolute_tolerance = 1.e-7;
  controls.relative_tolerance = 1.e-8;
  DynamicBiotProblem<2> problem(parameters);
  problem.initialize();
  using Vector  = ImmersXLA::MPI::BlockVector;
  using Adapter = IDAAdapter<ImmersXLA::MPI::Vector, Vector>;
  Adapter    adapter(interval, controls, MPI_COMM_WORLD);
  const auto handle = adapter.add(problem, "biot");
  auto       y      = adapter.make_state();
  auto       rate   = adapter.make_state();
  initialize_dynamic_biot_adapter_state(adapter, handle, problem, y, rate);

  ASSERT_EQ(problem.dof_handler().get_fe().n_components(), 6u);
  ASSERT_EQ(y.n_blocks(), 4u);
  auto initial   = problem.solution();
  auto direction = adapter.make_state();
  for (unsigned int b = 0; b < direction.n_blocks(); ++b)
    for (const auto i : direction.block(b).locally_owned_elements())
      direction.block(b)[i] = std::sin(i + 1. + b);
  direction.compress(VectorOperation::insert);
  auto         baseline   = adapter.make_state();
  auto         difference = adapter.make_state();
  auto         action     = adapter.make_state();
  auto        &ida        = adapter.solver();
  const double time       = 0.06;
  ida.residual(time, y, rate, baseline);
  const auto &fields    = handle.fields();
  double      max_trace = 0.;
  for (const auto &line : fields.displacement.constraints().get_lines())
    {
      max_trace = std::max(max_trace, std::abs(line.inhomogeneity));
      EXPECT_FALSE(fields.velocity.constraints().is_constrained(line.index));
      if (baseline.block(0).locally_owned_elements().is_element(line.index))
        {
          EXPECT_NEAR(baseline.block(0)[line.index], 0., 1.e-12);
          EXPECT_NEAR(baseline.block(1)[line.index],
                      -line.inhomogeneity,
                      1.e-12);
        }
    }
  EXPECT_GT(Utilities::MPI::max(max_trace, MPI_COMM_WORLD), 0.);

  for (const double alpha : {0., 2.})
    {
      ida.setup_jacobian(time, y, rate, alpha);
      adapter.current_jacobian().vmult(action, direction);
      auto         perturbed      = y;
      auto         perturbed_rate = rate;
      const double epsilon        = 1.e-5;
      perturbed.add(epsilon, direction);
      perturbed_rate.add(alpha * epsilon, direction);
      ida.residual(time, perturbed, perturbed_rate, difference);
      difference -= baseline;
      difference *= 1. / epsilon;
      difference -= action;
      EXPECT_LT(difference.l2_norm(), 1.e-8);
    }
  adapter.solve(y, rate);
  auto              exact = problem.solution();
  FunctionParser<2> solution(6);
  solution.initialize(
    "x,y,t",
    "t^3*(0.005*x+y);0;3*t^2*(0.005*x+y);0;t^3*(0.8*(1+x+y)-1)-0.3*t^2;t^3*(1+x+y)",
    {},
    true);
  solution.set_time(interval.final_time);
  VectorTools::interpolate(problem.mapping(),
                           problem.dof_handler(),
                           solution,
                           exact);
  exact -= y;
  EXPECT_LT(exact.l2_norm(), 2.e-6);
  EXPECT_EQ(problem.time(), 0.);
  initial -= problem.solution();
  EXPECT_EQ(initial.l2_norm(), 0.);

  // The endpoint trace fixes u. Only the kinematic equation determines v.
  FixedStepParameters step("/Fixed step/", false);
  step.time_step_strategy = "trapezoidal";
  step.number_of_steps    = 2;
  ThetaMethodAdapter<ImmersXLA::MPI::Vector, Vector> theta(interval,
                                                           step,
                                                           MPI_COMM_WORLD);
  auto first  = theta.add(problem, "first");
  auto second = theta.add(problem, "second");
  auto state = theta.make_state(), derivative = theta.make_state();
  initialize_dynamic_biot_adapter_state(
    theta, first, problem, state, derivative);
  initialize_dynamic_biot_adapter_state(
    theta, second, problem, state, derivative);
  theta.solve(state, derivative);
  ASSERT_EQ(state.n_blocks(), 8u);
  for (unsigned int i = 0; i < 4; ++i)
    {
      auto error = state.block(i);
      error -= state.block(i + 4);
      EXPECT_LT(error.l2_norm(), 1.e-8);
    }
  auto kin = theta.field(derivative, second.fields().displacement);
  kin -= theta.field(state, second.fields().velocity);
  EXPECT_LT(kin.l2_norm(), 1.e-8);
  EXPECT_GT(theta.field(state, second.fields().velocity).l2_norm(), 1.e-3);
}

// Two sealed unit squares exchange fluid with unit conductance. Inject one
// unit per unit time into the first. For uniform pressure and unit storage,
// the sum satisfies s'=1 and the difference satisfies d'=1-2d.
TEST(DynamicBiotAdapter, BOTH_ConservativeExchange)
{
  using Block  = ImmersXLA::MPI::Vector;
  using Vector = ImmersXLA::MPI::BlockVector;
  ParameterAcceptor::clear();
  DynamicBiotParameters<2> a("/Left/"), b("/Right/");
  TimeIntervalParameters   interval;
  IDAParameters            ida;
  initialize_parameters_from_string(R"(
    subsection Left
      set Pore pressure boundary ids =
      set Flux boundary ids = 0
      subsection Material properties
        subsection default
          set Storage coefficient = 1
          set Bulk compliance = 0.001
        end
      end
      subsection Functions
        subsection Fluid source
          set Function expression = 1
        end
      end
      subsection Domain
        set Initial refinement = 1
      end
    end
    subsection Right
      set Pore pressure boundary ids =
      set Flux boundary ids = 0
      subsection Material properties
        subsection default
          set Storage coefficient = 1
          set Bulk compliance = 0.001
        end
      end
      subsection Domain
        set Initial refinement = 1
      end
    end
  )");
  interval.final_time           = .2;
  interval.output_time_interval = .1;
  ida.maximum_order             = 4;
  ida.absolute_tolerance        = 1.e-10;
  ida.relative_tolerance        = 1.e-8;
  DynamicBiotProblem<2> left_problem(a), right_problem(b);
  left_problem.initialize();
  right_problem.initialize();
  DynamicBiotProblem<2>::Linearization sys;
  left_problem.update_linearization(0., sys);
  // Reuse the assembled storage mass matrix on the identical grids.
  auto test = [&](auto &adapter, double difference, double tol) {
    const auto left  = adapter.add(left_problem, "left"),
               right = adapter.add(right_problem, "right");
    auto p           = left.fields().pore_pressure.id(),
         q           = right.fields().pore_pressure.id();
    adapter.add(
      [&](auto &builder) {
        using Model = typename std::decay_t<decltype(builder)>::Model;
        auto       mass_matrix = builder.matrix_operator(sys.rate->block(3, 3));
        const auto insert      = [&](FieldId i, FieldId j) {
          builder.term(i, "exchange")
            .residual([=](const auto &ctx) {
              return mass_matrix.view * ctx.state(i) -
                     mass_matrix.view * ctx.state(j);
            })
            .state(i, mass_matrix)
            .state(j, typename Model::OperatorFactory([=](const auto &) {
                     return -1. * mass_matrix.view;
                   }));
        };
        insert(p, q);
        insert(q, p);
        return std::make_pair(p, q);
      },
      "coupling");
    auto y = adapter.make_state(), r = adapter.make_state();
    initialize_dynamic_biot_adapter_state(adapter, left, left_problem, y, r);
    initialize_dynamic_biot_adapter_state(adapter, right, right_problem, y, r);
    adapter.solve(y, r);
    auto mass = adapter.field(y, p), delta = mass;
    mass += adapter.field(y, q);
    mass.add(-interval.final_time);
    delta -= adapter.field(y, q);
    delta.add(-difference);
    EXPECT_GT(adapter.field(y, q).l2_norm(), .01);
    EXPECT_LT(mass.l2_norm(), tol);
    EXPECT_LT(delta.l2_norm(), tol);
  };
  auto &step           = *a.fixed_step;
  step.number_of_steps = 10;
  const double dt      = interval.final_time / step.number_of_steps;
  for (std::string method : {"trapezoidal", "backward_euler"})
    {
      step.time_step_strategy = method;
      double factor =
        method == "trapezoidal" ? (1. - dt) / (1. + dt) : 1. / (1. + 2. * dt);
      ThetaMethodAdapter<Block, Vector> adapter(interval, step, MPI_COMM_WORLD);
      test(adapter, .5 * (1. - std::pow(factor, step.number_of_steps)), 1.e-8);
    }
  IDAAdapter<Block, Vector> adaptive(interval, ida, MPI_COMM_WORLD);
  test(adaptive, .5 * (1. - std::exp(-2. * interval.final_time)), 1.e-7);
}
#endif

TEST(DynamicBiotAdapter, BOTH_ConsistentInitialFields)
{
  ParameterAcceptor::clear();
  DynamicBiotParameters<2> parameters;
  initialize_parameters_from_string(R"(
    subsection Dynamic Biot
      set Fixed initial fields = displacement, velocity, pore_pressure
      subsection Material properties
        subsection default
          set Storage coefficient = 1
          set Bulk compliance = 0.1
        end
      end
      subsection Functions
        subsection Initial solution
          set Function expression = 0;0;2;0
        end
        subsection Fluid source
          set Function expression = 1
        end
      end
    end
  )");
  DynamicBiotProblem<2> projected(parameters);
  projected.initialize();
  EXPECT_LT(projected.solution().l2_norm(), 1.e-8);
  EXPECT_GT(projected.initial_rate().block(3).l2_norm(), 1.e-3);
  parameters.fixed_initial_fields.emplace_back("total_pressure");
  DynamicBiotProblem<2> incompatible(parameters);
  EXPECT_THROW(incompatible.initialize(), dealii::ExceptionBase);
}

TEST(DynamicBiotAdapter, BOTH_EnergyAndMass)
{
  // Affine patch on the unit square. Both displacement and pressure traces
  // move, so dropping boundary reactions changes the energy balance.
  for (const std::string strategy : {"trapezoidal", "backward_euler"})
    {
      ParameterAcceptor::clear();
      DynamicBiotParameters<2> parameters;
      initialize_parameters_from_string(R"(
      subsection Dynamic Biot
        set Write balances = true
        set Write VTU = false
        subsection Domain
          set Initial refinement = 1
        end
        subsection Material properties
          subsection default
            set Density = 2
            set Shear modulus = 2
            set Shear viscosity = 0.3
            set Bulk viscosity = 3
            set Bulk compliance = 0.01
            set Biot coefficient = 0.8
            set Storage coefficient = 0.3
          end
        end
        subsection Functions
          subsection Initial solution
            set Function expression = 0;0;0.8*(1+y)-3;1+y
          end
          subsection Initial velocity
            set Function expression = x;0
          end
          subsection Dirichlet boundary conditions
            set Function expression = t*x;0;0;(1+t)*(1+y)
          end
          subsection Right hand side
            set Function expression = 0;0.8*(1+t)
          end
          subsection Fluid source
            set Function expression = 0.3*(1+y)+0.8
          end
        end
        subsection Time
          set Final time = 0.2
          set Number of steps = 2
        end
      end
    )");
      parameters.fixed_step->time_step_strategy = strategy;
#ifdef DEBUG
      const std::string prefix = "dynamic-biot-debug-";
#else
      const std::string prefix = "dynamic-biot-";
#endif
      parameters.output_directory = TestPaths::output_directory(
        prefix + strategy + "-" +
        std::to_string(Utilities::MPI::n_mpi_processes(MPI_COMM_WORLD)));
      DynamicBiotProblem<2> problem(parameters);
      problem.run();
      if (Utilities::MPI::this_mpi_process(MPI_COMM_WORLD) == 0)
        {
          std::ifstream table(
            std::filesystem::path(parameters.output_directory) /
            "dynamic_biot_balances.csv");
          std::string line;
          EXPECT_TRUE(bool(std::getline(table, line)));
          unsigned int n = 0;
          while (std::getline(table, line))
            {
              std::replace(line.begin(), line.end(), ',', ' ');
              std::array<double, 17> row{};
              std::istringstream     input(line);
              for (auto &value : row)
                EXPECT_TRUE(bool(input >> value));
              const double time = .1 * n;
              EXPECT_NEAR(row[0], time, 1.e-14);
              EXPECT_NEAR(row[1], 1. / 3., 1.e-8);
              EXPECT_NEAR(row[2], time * time, 1.e-8);
              EXPECT_NEAR(row[3], 50. * time * time, 1.e-8);
              EXPECT_NEAR(row[4], .35 * (1. + time) * (1. + time), 1.e-8);
              EXPECT_NEAR(row[14], .45 + 1.25 * time, 1.e-8);
              EXPECT_NEAR(row[12], 0., 1.e-8);
              EXPECT_NEAR(row[13], 0., 1.e-8);
              EXPECT_NEAR(row[16], 0., 1.e-8);
              if (n)
                {
                  const double t_eval =
                    strategy == "trapezoidal" ? time - .05 : time;
                  EXPECT_NEAR(row[6], .03, 1.e-8);
                  EXPECT_NEAR(row[7], .3, 1.e-8);
                  EXPECT_NEAR(row[8],
                              .1 * (1. + t_eval) * (1. + t_eval),
                              1.e-8);
                  EXPECT_NEAR(row[11],
                              strategy == "trapezoidal" ? 0. : .5135,
                              1.e-8);
                  EXPECT_NEAR(row[15], .125, 1.e-8);
                }
              ++n;
            }
          EXPECT_EQ(n, 3u);
        }
    }
}
