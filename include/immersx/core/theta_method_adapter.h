// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef immersx_theta_method_adapter_h
#define immersx_theta_method_adapter_h

#include <deal.II/lac/solver_gmres.h>

#include <immersx/core/detail/execution_composition.h>
#include <immersx/core/problem_handle.h>
#include <immersx/core/time_parameters.h>

#include <cmath>
#include <functional>
#include <limits>

namespace ImmersX
{
  /** Implicit theta rule on F(t,y,y')=0. An inconsistent initial rate
   * triggers one backward Euler startup step in solve(). Algebraic rows are
   * imposed at the new endpoint, even for time-dependent operators and boundary
   * data.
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

    using Output =
      std::function<void(double, const Vector &, const Vector &, unsigned int)>;
    using Residual =
      std::function<void(double, const Vector &, const Vector &, Vector &)>;
    using LinearSolve = std::function<unsigned int(double,
                                                   const Vector &,
                                                   const Vector &,
                                                   double,
                                                   const Vector &,
                                                   Vector &)>;
    using Admissible  = std::function<bool(const Vector &)>;

    void
    set_output_step(Output callback)
    {
      output = std::move(callback);
    }
    double
    theta() const
    {
      return coefficient(steps);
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
      return step(steps,
                  time,
                  dt,
                  theta(),
                  y,
                  rate,
                  control.tolerance(),
                  control.reduction(),
                  residual_function(),
                  linear_solver(control, basis_size),
                  {});
    }

    unsigned int
    solve(Vector &y, Vector &rate, unsigned int cycle = 0)
    {
      dealii::ReductionControl control(500,
                                       steps.linear_absolute_tolerance,
                                       steps.linear_relative_tolerance);
      return integrate(interval,
                       steps,
                       cycle,
                       y,
                       rate,
                       residual_function(),
                       linear_solver(control, 60),
                       output);
    }

    /** Reuse a configured execution backend, including its linear solver and
     * constraints, without starting an adaptive time integrator. */
    static unsigned int
    integrate(const TimeIntervalParameters &interval,
              const FixedStepParameters    &steps,
              unsigned int                  cycle,
              Vector                       &y,
              Vector                       &rate,
              const Residual               &evaluate,
              const LinearSolve            &solve_linear,
              const Output                 &write,
              const Admissible             &admissible = {})
    {
      const double length = interval.final_time - interval.initial_time;
      const bool   fixed  = steps.time_step_policy == "fixed";
      AssertThrow(std::isfinite(length) && length > 0. &&
                    (fixed ? steps.time_step > 0. : steps.number_of_steps > 0),
                  dealii::ExcMessage("Invalid fixed-step interval."));
      const double dt =
        std::ldexp(fixed ? steps.time_step : length / steps.number_of_steps,
                   steps.refine_time_step ? -static_cast<int>(cycle) : 0);
      AssertThrow(std::isfinite(dt) && dt > 0.,
                  dealii::ExcMessage("Invalid refined time step."));
      const double count = length / dt;
      AssertThrow(count < std::numeric_limits<unsigned int>::max(),
                  dealii::ExcMessage("Invalid refined time step."));
      const double eps = steps.time_comparison_tolerance;
      AssertThrow(
        eps * count < 1.,
        dealii::ExcMessage(
          "Time comparison tolerance must be smaller than one time step."));
      const auto n_steps =
        static_cast<unsigned int>(std::max(1., std::ceil(count * (1. - eps))));
      const double theta       = coefficient(steps);
      const double period      = interval.output_time_interval;
      double       start       = interval.initial_time;
      double       next_output = start + period;
      AssertThrow(!admissible || admissible(y),
                  dealii::ExcMessage("Invalid initial state."));
      // A zero initial rate supplied by a flow model can be inconsistent
      // with the initial forcing. Start such a trajectory with one BE step.
      double first = theta;
      if (theta != 1.)
        {
          auto initial = y;
          evaluate(start, y, rate, initial);
          if (initial.l2_norm() > steps.initial_residual_tolerance)
            first = 1.;
        }
      if (write && period > 0.)
        write(start, y, rate, 0);
      for (unsigned int n = 1; n <= n_steps; ++n)
        {
          const double end =
            n == n_steps ? interval.final_time : interval.initial_time + n * dt;
          step(steps,
               end,
               end - start,
               n == 1 ? first : theta,
               y,
               rate,
               steps.newton_absolute_tolerance,
               steps.newton_relative_tolerance,
               evaluate,
               solve_linear,
               admissible);
          start             = end;
          const double edge = end + eps * std::max(std::abs(end), length);
          if (write && (n == n_steps || (period > 0. && edge >= next_output)))
            {
              write(end, y, rate, n);
              if (period > 0. && edge >= next_output)
                next_output +=
                  (1. + std::floor((edge - next_output) / period)) * period;
            }
        }
      return n_steps;
    }

  private:
    static double
    coefficient(const FixedStepParameters &steps)
    {
      if (steps.time_step_strategy == "trapezoidal")
        return .5;
      AssertThrow(steps.time_step_strategy == "backward_euler",
                  dealii::ExcMessage("Unknown theta strategy."));
      return 1.;
    }

    Residual
    residual_function()
    {
      return
        [this](double time, const Vector &y, const Vector &rate, Vector &dst) {
          composition.evaluate_residual(time, y, &rate, dst);
        };
    }

    LinearSolve
    linear_solver(dealii::ReductionControl &control, unsigned int basis_size)
    {
      return [this, &control, basis_size](double        time,
                                          const Vector &candidate,
                                          const Vector &derivative,
                                          double        weight,
                                          const Vector &residual,
                                          Vector       &correction) {
        auto snapshot =
          composition.make_snapshot(time, candidate, derivative, true);
        const auto jacobian = composition.jacobian(snapshot->context,
                                                   weight,
                                                   &snapshot->linearization);
        auto       inverse =
          dealii::identity_operator<Vector>(jacobian.reinit_domain_vector);
        if (composition.has_group_preconditioner())
          inverse = composition.group_preconditioner(*snapshot, weight);
        else if (composition.has_isolated_second_order_pair())
          inverse = composition.second_order_preconditioner(candidate,
                                                            derivative,
                                                            weight,
                                                            snapshot.get());
        else if (composition.has_complete_local_preconditioners())
          inverse = composition.block_triangular_preconditioner(
            candidate, true, &derivative, weight, snapshot.get());
        dealii::SolverFGMRES<Vector> solver(
          control,
          typename dealii::SolverFGMRES<Vector>::AdditionalData(basis_size));
        solver.solve(jacobian, correction, residual, inverse);
        return control.last_step();
      };
    }

    static unsigned int
    step(const FixedStepParameters &steps,
         double                     time,
         double                     dt,
         double                     theta,
         Vector                    &y,
         Vector                    &rate,
         double                     absolute,
         double                     relative,
         const Residual            &evaluate,
         const LinearSolve         &solve_linear,
         const Admissible          &admissible)
    {
      AssertThrow(dt > 0., dealii::ExcMessage("Time must increase."));
      const double weight    = 1. / (theta * dt);
      auto         candidate = y, derivative = rate, residual = y;
      derivative *= 1. - 1. / theta;
      evaluate(time, candidate, derivative, residual);
      const double target = std::max(absolute, relative * residual.l2_norm());
      unsigned int iterations = 0;
      unsigned int updates    = 0;
      for (; updates < steps.maximum_newton_iterations &&
             residual.l2_norm() > target;
           ++updates)
        {
          auto correction = y;
          correction      = 0.;
          residual *= -1.;
          iterations += solve_linear(
            time, candidate, derivative, weight, residual, correction);
          double damping = 1.;
          auto   trial   = candidate;
          trial += correction;
          while (admissible && !admissible(trial))
            {
              damping *= .5;
              AssertThrow(
                damping > 0. && damping >= steps.minimum_newton_damping,
                dealii::ExcMessage(
                  "Cannot find an admissible Newton trial. Reduce the fixed step."));
              trial = candidate;
              trial.add(damping, correction);
            }
          candidate = trial;
          derivative.add(damping * weight, correction);
          evaluate(time, candidate, derivative, residual);
        }
      const double norm = residual.l2_norm();
      AssertThrow(std::isfinite(norm) && norm <= target,
                  dealii::SolverControl::NoConvergence(updates, norm));
      y    = candidate;
      rate = derivative;
      return iterations;
    }

    Output output;

    const TimeIntervalParameters               &interval;
    const FixedStepParameters                  &steps;
    detail::ExecutionComposition<Block, Vector> composition;
  };
} // namespace ImmersX
#endif
