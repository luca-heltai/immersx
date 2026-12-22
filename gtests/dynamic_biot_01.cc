// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <deal.II/base/config.h>
#ifdef DEAL_II_WITH_SUNDIALS
#  include <deal.II/numerics/vector_tools.h>

#  include <gtest/gtest.h>
#  include <immersx/core/sundials_ida_adapter.h>
#  include <immersx/io/utils.h>
#  include <immersx/physics/dynamic_biot_semidiscrete.h>

using namespace ImmersX;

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
        subsection Velocity boundary
          set Function expression = 3*t^2*(0.005*x+y); 0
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
  controls.maximum_order        = 3;
  controls.absolute_tolerance   = 1.e-10;
  controls.relative_tolerance   = 1.e-8;
  DynamicBiotProblem<2> problem(parameters);
  problem.initialize();
  using Vector  = ImmersXLA::MPI::BlockVector;
  using Adapter = IDAAdapter<ImmersXLA::MPI::Vector, Vector>;
  Adapter    adapter(interval, controls, MPI_COMM_WORLD);
  const auto handle = adapter.add(problem, "biot");
  auto       y      = adapter.make_state();
  auto       rate   = adapter.make_state();
  initialize_dynamic_biot_adapter_state(adapter, handle, problem, y, rate);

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
      EXPECT_NEAR(fields.velocity.constraints().get_inhomogeneity(line.index),
                  3. * line.inhomogeneity / time,
                  1.e-12);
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
  auto exact = problem.solution();
  parameters.exact.set_time(interval.final_time);
  VectorTools::interpolate(problem.mapping(),
                           problem.dof_handler(),
                           parameters.exact,
                           exact);
  exact.block(0) -= adapter.field(y, fields.displacement);
  exact.block(1) -= adapter.field(y, fields.total_pressure);
  exact.block(2) -= adapter.field(y, fields.pore_pressure);
  EXPECT_LT(exact.l2_norm(), 2.e-6);
  auto velocity = adapter.field(y, fields.velocity);
  velocity.add(-3. / interval.final_time,
               adapter.field(y, fields.displacement));
  EXPECT_LT(velocity.l2_norm(), 2.e-6);
  EXPECT_EQ(problem.time(), 0.);
  EXPECT_EQ(problem.solution().l2_norm(), 0.);
}
#endif
