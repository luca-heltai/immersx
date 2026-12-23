// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef immersx_theta_method_adapter_h
#define immersx_theta_method_adapter_h

#include <deal.II/lac/solver_gmres.h>

#include <immersx/core/detail/execution_composition.h>
#include <immersx/core/problem_handle.h>
#include <immersx/core/time_parameters.h>

namespace ImmersX
{
  /** Implicit theta rule on F(t,y,y')=0. The incoming derivative must be
   * consistent for trapezoidal integration. Algebraic rows are imposed at the
   * new endpoint, even for time-dependent operators and boundary data.
   */
  template <typename Block, typename Vector>
  class ThetaMethodAdapter
  {
  public:
    ThetaMethodAdapter(const TimeIntervalParameters &interval,
                       const FixedStepParameters    &steps,
                       MPI_Comm                      comm)
      : interval(interval)
      , steps(steps)
      , composition(comm)
    {}

    template <typename Problem, typename... Args>
    auto
    add(const Problem     &problem,
        const std::string &name = {},
        const Args &...args)
    {
      auto fields = composition.add(problem, name, args...);
      return ProblemHandle<ThetaMethodAdapter, decltype(fields)>(
        *this, std::move(fields));
    }

    Vector
    make_state() const
    {
      return composition.make_state();
    }
    Block &
    field(Vector &state, FieldId id) const
    {
      return composition.field(state, id);
    }
    const Block &
    field(const Vector &state, FieldId id) const
    {
      return composition.field(state, id);
    }
    template <typename Field, typename V>
    auto &
    field(V &state, const Field &f) const
    {
      return field(state, f.id());
    }

    double
    theta() const
    {
      if (steps.time_step_strategy == "trapezoidal")
        return .5;
      AssertThrow(steps.time_step_strategy == "backward_euler",
                  dealii::ExcMessage("Unknown theta strategy."));
      return 1.;
    }

    /** Advance one accepted step. Leave both input vectors unchanged on
     * failure. */
    unsigned int
    advance(double                    time,
            double                    dt,
            Vector                   &y,
            Vector                   &rate,
            dealii::ReductionControl &control,
            unsigned int              basis_size = 60)
    {
      AssertThrow(dt > 0., dealii::ExcMessage("Time must increase."));
      const double weight     = 1. / (theta() * dt);
      auto         candidate  = y;
      auto         derivative = rate;
      derivative *= 1. - 1. / theta();
      auto residual = make_state();
      composition.evaluate_residual(time, candidate, &derivative, residual);
      const double target =
        std::max(control.tolerance(), control.reduction() * residual.l2_norm());
      unsigned int iterations = 0;
      for (unsigned int k = 0; k < 12; ++k)
        {
          if (residual.l2_norm() <= target)
            {
              y    = candidate;
              rate = derivative;
              return iterations;
            }
          auto snapshot =
            composition.make_snapshot(time, candidate, derivative, true);
          const auto jacobian = composition.jacobian(snapshot->context,
                                                     weight,
                                                     &snapshot->linearization);
          auto       inverse =
            dealii::identity_operator<Vector>(jacobian.reinit_domain_vector);
          if (composition.has_group_preconditioner())
            inverse = composition.group_preconditioner(*snapshot, weight);
          else if (composition.has_complete_local_preconditioners())
            inverse = composition.block_triangular_preconditioner(
              candidate, true, &derivative, weight, snapshot.get());
          auto correction = make_state();
          residual *= -1.;
          dealii::SolverFGMRES<Vector> solver(
            control,
            typename dealii::SolverFGMRES<Vector>::AdditionalData(basis_size));
          solver.solve(jacobian, correction, residual, inverse);
          iterations += control.last_step();
          candidate += correction;
          derivative.add(weight, correction);
          composition.evaluate_residual(time, candidate, &derivative, residual);
        }
      AssertThrow(false,
                  dealii::SolverControl::NoConvergence(iterations,
                                                       residual.l2_norm()));
      return iterations;
    }

    void
    solve(Vector &y, Vector &rate)
    {
      const auto length = interval.final_time - interval.initial_time;
      const auto count  = steps.number_of_steps;
      AssertThrow(length > 0. &&
                    (steps.time_step_policy == "fixed" ? steps.time_step > 0. :
                                                         count > 0),
                  dealii::ExcMessage("Invalid fixed-step interval."));
      const double dt =
        steps.time_step_policy == "fixed" ? steps.time_step : length / count;
      dealii::ReductionControl control(500, 1.e-13, 1.e-10);
      double                   start = interval.initial_time;
      for (unsigned int n = 1; start < interval.final_time; ++n)
        {
          const double end =
            steps.time_step_policy == "number_of_steps" && n == count ?
              interval.final_time :
              std::min(interval.final_time, interval.initial_time + n * dt);
          advance(end, end - start, y, rate, control);
          start = end;
        }
    }

  private:
    const TimeIntervalParameters               &interval;
    const FixedStepParameters                  &steps;
    detail::ExecutionComposition<Block, Vector> composition;
  };
} // namespace ImmersX
#endif
