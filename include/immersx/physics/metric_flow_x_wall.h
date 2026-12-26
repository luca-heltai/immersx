// ---------------------------------------------------------------------
// Copyright (C) 2026 by Luca Heltai
// This file is part of the ImmersX application, based on deal.II.
// ---------------------------------------------------------------------
#ifndef immersx_metric_flow_x_wall_h
#define immersx_metric_flow_x_wall_h

#include <immersx/config.h>

#ifdef IMMERSX_WITH_METRIC_FLOW_X

#  include <immersx/core/constraint.h>
#  include <immersx/core/observable_lift.h>
#  include <immersx/core/weak_term.h>
#  include <immersx/physics/metric_flow_x_pressure.h>

#  include <memory>
#  include <type_traits>
#  include <vector>

namespace ImmersX
{
  namespace detail
  {
    struct LinearizedRadiusChange
    {
      double
      evaluate(double reference_radius, double area) const
      {
        const double circumference =
          2. * dealii::numbers::PI * reference_radius;
        return (.5 * reference_radius * circumference - area) / circumference;
      }

      double
      linearize(double reference_radius,
                double area,
                double delta_radius,
                double delta_area) const
      {
        const double circumference =
          2. * dealii::numbers::PI * reference_radius;
        return (.5 + area / (circumference * reference_radius)) * delta_radius -
               delta_area / circumference;
      }
    };

    /** Register the multiplier and the radial wall rows
     * B^T u - P_h(A) = 0 on the overlap and lambda = 0 outside it.
     * The area expression is either the live flow area or frozen data.
     */
    template <bool linearize_area = false,
              typename Builder,
              typename Displacement,
              typename Area,
              typename Multiplier,
              typename ReferenceWall,
              typename WallLift,
              typename Radius,
              typename Supports,
              typename Metric,
              typename Reaction>
    FieldId
    add_metric_flow_x_wall_rows(Builder                    &builder,
                                const Displacement         &displacement,
                                const Area                 &area,
                                const Multiplier           &lambda,
                                const ReferenceWall        &reference_wall,
                                const WallLift             &wall_lift,
                                const Radius               &radius,
                                const Supports             &supports,
                                const Metric               &multiplier_metric,
                                const Reaction             &reaction_field,
                                const std::vector<FieldId> &primal_ids)
    {
      const auto id                  = builder.algebraic_field(lambda.name(),
                                              lambda.locally_owned_dofs(),
                                              lambda.locally_relevant_dofs());
      const auto multiplier          = lambda.with_id(id);
      const auto lambda_wall         = reference_wall.with_id(id);
      const auto inward_displacement = [&]() {
        if constexpr (linearize_area)
          return transform(radius, area, LinearizedRadiusChange{});
        else
          return radius - sqrt(area / dealii::numbers::PI);
      }();
      const auto negative_wall_displacement =
        lift(inward_displacement, wall_lift, radius);

      weak_term(value(displacement), test(lambda_wall))
        .on(supports.overlap)
        .with_cached_assembly()
        .add_constraint_terms(builder, id, 1., 0, reaction_field);
      weak_term(negative_wall_displacement, test(multiplier))
        .on(supports.overlap)
        .add(builder);
      weak_term(-1. * value(multiplier), test(multiplier))
        .on(supports.outside)
        .with_cached_assembly()
        .add(builder);

      auto metric        = builder.matrix_operator(*multiplier_metric);
      metric.materialize = [multiplier_metric] { return multiplier_metric; };
      metric.materialize_into = [multiplier_metric](auto &destination) {
        destination.copy_from(*multiplier_metric);
      };
      builder.saddle_point(id, primal_ids, metric);
      return id;
    }
  } // namespace detail

  /** Couple native flow radius to lifted displacement with radial traction.
   * The reaction field selects the solid equilibrium row: displacement for
   * statics, velocity for the first-order elastodynamics formulation.
   * With linearize_area, the wall motion uses the variation of area on the
   * reference circumference. Geometry, reference fields and the native flow
   * must outlive the adapter.
   */
  template <bool linearize_area = false,
            typename Flow,
            typename Displacement,
            typename FlowFields,
            typename Multiplier,
            typename WallLift,
            typename Radius,
            typename Supports,
            typename Projection,
            typename Metric,
            typename Reaction>
  auto
  metric_flow_x_wall_constraint(Flow                &flow_problem,
                                Displacement         displacement,
                                FlowFields           flow_fields,
                                Multiplier           lambda,
                                const WallLift      &wall_lift,
                                Radius               reference_radius,
                                const Supports      &supports,
                                Projection           pressure_projection,
                                Metric               multiplier_metric,
                                Reaction             reaction_field,
                                std::vector<FieldId> primal_ids,
                                const bool           pressure_feedback = true)
  {
    using namespace dealii;
    const auto reference_wall =
      lift(value(lambda), wall_lift, reference_radius);
    return [=, &flow_problem, &wall_lift](auto &builder) {
      const auto id =
        detail::add_metric_flow_x_wall_rows<linearize_area>(builder,
                                                            displacement,
                                                            value(
                                                              flow_fields.area),
                                                            lambda,
                                                            reference_wall,
                                                            wall_lift,
                                                            reference_radius,
                                                            supports,
                                                            multiplier_metric,
                                                            reaction_field,
                                                            primal_ids);
      const auto multiplier = lambda.with_id(id);

      if (pressure_feedback)
        {
          const auto pressure      = -1. * value(multiplier);
          const auto flow_id       = flow_fields.state;
          auto       pressure_term = builder.term(flow_id, "native-pressure");
          pressure_term.residual(
            [&flow_problem, pressure_projection, pressure, flow_id, id](
              const auto &context) {
              auto contribution = std::make_shared<MetricFlowX::VectorType>(
                flow_problem.make_state());
              *contribution = 0.;
              flow_problem.add_external_pressure_residual(
                context.time(),
                context.state(flow_id),
                metric_flow_x_pressure_provider(pressure,
                                                context.state(id),
                                                pressure_projection),
                *contribution);
              dealii::PackagedOperation<MetricFlowX::VectorType> result;
              result.reinit_vector = [&flow_problem](auto &dst, const bool) {
                flow_problem.reinit_state(dst);
              };
              result.apply = [contribution](auto &dst) { dst = *contribution; };
              result.apply_add = [contribution](auto &dst) {
                dst += *contribution;
              };
              return result;
            });
          typename std::decay_t<decltype(builder)>::Model::MatrixOperatorFactory
            pressure_jacobian =
              [&flow_problem, pressure_projection, pressure, flow_id](
                const auto &context) {
                return metric_flow_x_pressure_operator(flow_problem,
                                                       pressure,
                                                       context.state(flow_id),
                                                       context.time(),
                                                       pressure_projection);
              };
          pressure_term.state(id, std::move(pressure_jacobian));
          if constexpr (detail::has_external_pressure_state_jacobian<
                          std::decay_t<decltype(flow_problem)>>::value)
            {
              if (detail::needs_external_pressure_state_jacobian(flow_problem))
                {
                  const auto pressure_state_sparsity =
                    metric_flow_x_pressure_state_sparsity(flow_problem);
                  typename std::decay_t<decltype(builder)>::Model::
                    MatrixOperatorFactory pressure_state_jacobian =
                      [&flow_problem,
                       pressure_projection,
                       pressure,
                       flow_id,
                       id,
                       pressure_state_sparsity](const auto &context) {
                        return metric_flow_x_pressure_state_operator(
                          flow_problem,
                          pressure,
                          context.state(id),
                          context.state(flow_id),
                          context.time(),
                          pressure_projection,
                          pressure_state_sparsity);
                      };
                  pressure_term.state(flow_id,
                                      std::move(pressure_state_jacobian));
                }
            }
        }

      return ConstraintFields<std::decay_t<decltype(lambda)>>{multiplier};
    };
  }

  /** Couple a prescribed vessel area to lifted static displacement.
   *
   * This is the one-way wall constraint of metric_flow_x_wall_constraint()
   * with the area given as data rather than as a flow state field, for
   * example a frozen() expression sharing coefficients read from MetricFlowX
   * checkpoints. The rows are linear in displacement and multiplier; only
   * P_h(A) changes when the shared area changes. The traction reacts on the
   * displacement equilibrium row. Geometry and area data must outlive the
   * adapter.
   */
  template <typename Displacement,
            typename Area,
            typename Multiplier,
            typename WallLift,
            typename Radius,
            typename Supports,
            typename Metric>
  auto
  metric_flow_x_prescribed_wall_constraint(Displacement    displacement,
                                           Area            area,
                                           Multiplier      lambda,
                                           const WallLift &wall_lift,
                                           Radius          reference_radius,
                                           const Supports &supports,
                                           Metric          multiplier_metric)
  {
    AssertThrow(area.is_frozen() && area.dependencies().empty(),
                dealii::ExcMessage(
                  "A prescribed wall area must be frozen data."));
    const auto reference_wall =
      lift(value(lambda), wall_lift, reference_radius);
    return [=, &wall_lift](auto &builder) {
      const auto id = detail::add_metric_flow_x_wall_rows(builder,
                                                          displacement,
                                                          area,
                                                          lambda,
                                                          reference_wall,
                                                          wall_lift,
                                                          reference_radius,
                                                          supports,
                                                          multiplier_metric,
                                                          displacement,
                                                          {displacement.id()});
      return ConstraintFields<std::decay_t<decltype(lambda)>>{
        lambda.with_id(id)};
    };
  }
} // namespace ImmersX
#endif // IMMERSX_WITH_METRIC_FLOW_X
#endif // immersx_metric_flow_x_wall_h
