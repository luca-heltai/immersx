// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef immersx_metric_flow_x_starling_h
#define immersx_metric_flow_x_starling_h

#include <immersx/config.h>

#ifdef IMMERSX_WITH_METRIC_FLOW_X

#  include <immersx/core/weak_term.h>
#  include <immersx/coupling/particle_coupling.h>
#  include <immersx/coupling/reference_frame.h>
#  include <immersx/physics/metric_flow_x_pressure.h>

#  include <cstdint>

namespace ImmersX
{
  namespace detail
  {
    template <typename Flow, typename = void>
    struct has_wall_exchange : std::false_type
    {};

    template <typename Flow>
    struct has_wall_exchange<Flow,
                             std::void_t<typename Flow::WallExchangePressure>>
      : std::true_type
    {};

    struct StarlingEntry
    {
      dealii::types::global_dof_index row, column;
      double                          value;
    };

    using StarlingMatrix = MetricFlowX::MatrixType;
    using StarlingVector = MetricFlowX::VectorType;

    inline std::shared_ptr<StarlingMatrix>
    starling_matrix(const dealii::IndexSet           &rows,
                    const dealii::IndexSet           &relevant,
                    const dealii::IndexSet           &columns,
                    const std::vector<StarlingEntry> &entries,
                    const MPI_Comm                    comm)
    {
      dealii::DynamicSparsityPattern pattern(rows.size(),
                                             columns.size(),
                                             relevant);
      for (const auto &entry : entries)
        pattern.add(entry.row, entry.column);
      dealii::SparsityTools::distribute_sparsity_pattern(pattern,
                                                         rows,
                                                         comm,
                                                         relevant);
      auto matrix = std::make_shared<StarlingMatrix>();
      initialize_weak_matrix(*matrix, rows, columns, pattern, comm);
      for (const auto &entry : entries)
        matrix->add(entry.row, entry.column, entry.value);
      matrix->compress(dealii::VectorOperation::add);
      return matrix;
    }

    inline std::shared_ptr<StarlingMatrix>
    starling_product(const StarlingMatrix &left, const StarlingMatrix &right)
    {
      auto product = std::make_shared<StarlingMatrix>();
      left.mmult(*product, right, StarlingVector());
      return product;
    }

    template <typename Flow, typename Pressure>
    struct WallSamples
    {
      using Point = typename Flow::WallExchangePoint;
      using Index = dealii::types::global_dof_index;

      WallSamples(const Flow        &flow,
                  const Pressure    &pore,
                  const unsigned int ring_points,
                  const double       conductivity)
        : comm(flow.mpi_communicator())
      {
        using namespace dealii;
        flow.visit_wall_exchange_points(0., [&](const Point &point) {
          points.push_back(point);
        });
        const auto counts =
          Utilities::MPI::all_gather(comm, static_cast<Index>(points.size()));
        const auto rank = Utilities::MPI::this_mpi_process(comm);
        Index      size = 0;
        for (unsigned int i = 0; i < counts.size(); ++i)
          {
            if (i < rank)
              offset += counts[i];
            size += counts[i];
          }
        owned.set_size(size);
        owned.add_range(offset, offset + points.size());

        ParticleCouplingParameters<3> parameters("/Biot wall quadrature/");
        ParticleCoupling<3>           particles(parameters);
        particles.initialize_particle_handler(
          pore.dof_handler().get_triangulation(), pore.mapping(), 4);
        std::vector<dealii::Point<3>>    locations;
        std::vector<std::vector<double>> weights;
        for (unsigned int i = 0; i < points.size(); ++i)
          {
            const auto &point = points[i];
            point_indices.emplace(std::make_pair(point.location.cell_id,
                                                 point.quadrature_index),
                                  offset + i);
            const auto  &x = point.location.point;
            const double radius =
              std::sqrt(flow.reference_area(point.cell, x) / numbers::PI);
            conductance.push_back(2. * numbers::PI * radius * conductivity);
            const auto rotation = reference_to_physical_rotation(
              point.cell->vertex(1) - point.cell->vertex(0));
            for (unsigned int k = 0; k < ring_points; ++k)
              {
                const double angle = 2. * numbers::PI * (k + .5) / ring_points;
                Tensor<1, 3> radial;
                radial[0] = std::cos(angle);
                radial[1] = std::sin(angle);
                locations.push_back(x + radius * (rotation * radial));
                // Keep the sample with its quadrature weights so that ranks
                // without cells take part in the same insertion collectives.
                const std::uint64_t sample = offset + i;
                weights.emplace_back(std::vector<double>{
                  conductance.back() / ring_points,
                  point.weight / ring_points,
                  static_cast<double>(sample >> 32),
                  static_cast<double>(sample & 0xffffffffu)});
              }
          }
        particles.insert_points(locations, weights);
        AssertThrow(
          particles.get_particles().n_global_particles() == size * ring_points,
          ExcMessage(
            "The reference vessel circumference must be inside the tissue mesh for Starling exchange."));
        std::vector<StarlingEntry> pressure_entries, residual_entries;
        for (const auto &particle : particles.get_particles())
          {
            const auto cell =
              particle.get_surrounding_cell()->as_dof_handler_iterator(
                pore.dof_handler());
            const Quadrature<3> rule(particle.get_reference_location());
            FEValues<3>         values(pore.mapping(),
                               cell->get_fe(),
                               rule,
                               update_values);
            values.reinit(cell);
            std::vector<Index> indices(cell->get_fe().n_dofs_per_cell());
            cell->get_dof_indices(indices);
            const auto property = particle.get_properties();
            const auto sample   = static_cast<Index>(
              (static_cast<std::uint64_t>(property[2]) << 32) |
              static_cast<std::uint64_t>(property[3]));
            for (const auto j : values.dof_indices())
              if (pore.has_execution_index(indices[j]))
                {
                  const auto   row   = pore.execution_index(indices[j]);
                  const double shape = values[pore.extractor()].value(j, 0);
                  pressure_entries.push_back(
                    {row, sample, property[0] * shape});
                  const double weight = property[1] * shape;
                  if (const auto *constraint =
                        pore.constraints().get_constraint_entries(row))
                    for (const auto &[master, value] : *constraint)
                      residual_entries.push_back(
                        {master, sample, weight * value});
                  else
                    residual_entries.push_back({row, sample, weight});
                }
          }
        const auto pressure_matrix =
          starling_matrix(pore.locally_owned_dofs(),
                          pore.locally_relevant_dofs(),
                          owned,
                          pressure_entries,
                          comm);
        pore_to_samples = transpose_matrix(pressure_matrix);
        samples_to_pore = starling_matrix(pore.locally_owned_dofs(),
                                          pore.locally_relevant_dofs(),
                                          owned,
                                          residual_entries,
                                          comm);
      }

      Index
      index(const Point &point) const
      {
        return point_indices.at(
          {point.location.cell_id, point.quadrature_index});
      }

      MPI_Comm                                                 comm;
      Index                                                    offset = 0;
      dealii::IndexSet                                         owned;
      std::vector<Point>                                       points;
      std::vector<double>                                      conductance;
      std::map<std::pair<dealii::CellId, unsigned int>, Index> point_indices;
      std::shared_ptr<StarlingMatrix> pore_to_samples, samples_to_pore;
    };

    template <typename Flow, typename Pressure>
    struct StarlingLinearization
    {
      using Point = typename Flow::WallExchangePoint;

      StarlingLinearization(
        const WallSamples<Flow, Pressure>             &samples,
        const Flow                                    &flow,
        const Pressure                                &pore,
        const typename Flow::ExternalPressureProvider &external,
        const StarlingVector                          &flow_state,
        const StarlingVector                          &pore_state,
        const double                                   time,
        const double                                   oncotic_pressure)
        : flux(samples.owned, samples.comm)
        , flow_residual(flow.make_state())
        , tissue_residual(pore.locally_owned_dofs(), samples.comm)
      {
        samples.pore_to_samples->vmult(flux, pore_state);
        flux *= -1.;
        for (unsigned int j = 0; j < samples.points.size(); ++j)
          {
            auto point          = samples.points[j];
            point.location.time = time;
            const auto blood = flow.wall_exchange_pressure(point, flow_state);
            flux[samples.offset + j] +=
              samples.conductance[j] *
              (blood.value + external(point.location) - oncotic_pressure);
          }
        flux.compress(dealii::VectorOperation::add);
        flow_residual = 0.;
        flow.add_wall_exchange_residual(
          time,
          flow_state,
          [&](const Point &point) {
            return static_cast<const StarlingVector &>(
              flux)[samples.index(point)];
          },
          flow_residual);
        samples.samples_to_pore->vmult(tissue_residual, flux);
        tissue_residual *= -1.;
      }

      void
      linearize(const WallSamples<Flow, Pressure>                  &samples,
                const Flow                                         &flow,
                const typename Flow::ExternalPressureBasisProvider &external,
                const dealii::IndexSet                             &wall_owned,
                const StarlingVector                               &flow_state,
                const double                                        time)
      {
        if (flow_flux)
          return;
        std::vector<StarlingEntry> blood, traction, through_flow, fixed_flux;
        for (unsigned int j = 0; j < samples.points.size(); ++j)
          {
            auto point          = samples.points[j];
            point.location.time = time;
            const auto row      = samples.offset + j;
            const auto pressure =
              flow.wall_exchange_pressure(point, flow_state);
            for (const auto &[column, value] : pressure.area_derivative)
              blood.push_back({row, column, samples.conductance[j] * value});
            for (const auto &[column, value] : external(point.location))
              traction.push_back({row, column, samples.conductance[j] * value});
          }
        flow.visit_wall_exchange_jacobian(
          time,
          flow_state,
          [&](const Point &point) {
            return static_cast<const StarlingVector &>(
              flux)[samples.index(point)];
          },
          [&](const Point &point) {
            return std::vector<
              std::pair<dealii::types::global_dof_index, double>>{
              {samples.index(point), 1.}};
          },
          [&](auto row, auto col, double value) {
            fixed_flux.push_back({row, col, value});
          },
          [&](auto row, auto col, double value) {
            through_flow.push_back({row, col, value});
          });
        const auto &owned = flow.locally_owned_dofs();
        const auto &comm  = samples.comm;
        flow_flux =
          starling_matrix(owned, owned, samples.owned, through_flow, comm);
        fixed = starling_matrix(owned, owned, owned, fixed_flux, comm);
        flux_area =
          starling_matrix(samples.owned, samples.owned, owned, blood, comm);
        flux_traction = starling_matrix(
          samples.owned, samples.owned, wall_owned, traction, comm);
      }

      StarlingVector                  flux, flow_residual, tissue_residual;
      std::shared_ptr<StarlingMatrix> flow_flux, fixed, flux_area,
        flux_traction;
    };
  } // namespace detail

  /** Couple the two continuity equations at common native flow quadrature
   * points. The tissue load is the circumference transfer with the opposite
   * sign. Hydraulic conductivity and oncotic pressure are prescribed data.
   */
  template <typename Adapter,
            typename Flow,
            typename Pressure,
            typename Wall,
            typename Projection>
  std::function<std::pair<double, double>(double,
                                          const detail::StarlingVector &,
                                          const detail::StarlingVector &,
                                          const detail::StarlingVector &)>
  add_starling_exchange(Adapter           &adapter,
                        const Flow        &flow,
                        const FieldId      flow_id,
                        const Pressure    &pore,
                        const Wall        &lambda,
                        const Projection  &projection,
                        const unsigned int ring_points,
                        const double       conductivity,
                        const double       oncotic_pressure)
  {
    if (conductivity == 0.)
      return {};
    if constexpr (!detail::has_wall_exchange<Flow>::value)
      AssertThrow(
        false,
        dealii::ExcMessage(
          "Starling exchange requires a MetricFlowX package with the wall exchange API."));
    else
      {
        using Vector = detail::StarlingVector;
        using Cache  = detail::StarlingLinearization<Flow, Pressure>;
        const auto wall_pressure = -1. * value(lambda);
        const auto external_basis =
          metric_flow_x_pressure_basis_provider(wall_pressure, projection);
        AssertThrow(
          external_basis,
          dealii::ExcMessage(
            "Starling exchange requires cell-local multiplier pressure stencils."));
        const auto samples =
          std::make_shared<detail::WallSamples<Flow, Pressure>>(flow,
                                                                pore,
                                                                ring_points,
                                                                conductivity);
        const auto pore_id = pore.id(), lambda_id = lambda.id();
        adapter.add(
          [=, &flow](auto &builder) {
            const auto cache = std::make_shared<std::shared_ptr<Cache>>();
            builder.context_update([=, &flow](const auto &context) {
              const auto external =
                metric_flow_x_pressure_provider(wall_pressure,
                                                context.state(lambda_id),
                                                projection);
              *cache = std::make_shared<Cache>(*samples,
                                               flow,
                                               pore,
                                               external,
                                               context.state(flow_id),
                                               context.state(pore_id),
                                               context.time(),
                                               oncotic_pressure);
            });
            const auto residual = [cache](const bool flow_row) {
              return [cache, flow_row](const auto &) {
                const auto  retained = *cache;
                const auto *value    = flow_row ? &retained->flow_residual :
                                                  &retained->tissue_residual;
                dealii::PackagedOperation<Vector> action;
                action.reinit_vector = [retained, value](auto      &dst,
                                                         const bool omit) {
                  dst.reinit(*value, omit);
                };
                action.apply = [retained, value](auto &dst) { dst = *value; };
                action.apply_add = [retained, value](auto &dst) {
                  dst += *value;
                };
                return action;
              };
            };
            const auto derivative = [=, &flow](const FieldId row,
                                               const FieldId column) {
              using Factory = typename std::decay_t<
                decltype(builder)>::Model::MatrixOperatorFactory;
              return Factory([=, &flow](const auto &context) {
                const auto retained = *cache;
                retained->linearize(*samples,
                                    flow,
                                    external_basis,
                                    lambda.locally_owned_dofs(),
                                    context.state(flow_id),
                                    context.time());
                const auto left  = row == flow_id ? retained->flow_flux :
                                                    samples->samples_to_pore;
                const auto right = column == flow_id ? retained->flux_area :
                                   column == lambda_id ?
                                                       retained->flux_traction :
                                                       samples->pore_to_samples;
                const auto sign =
                  (row == flow_id ? 1. : -1.) * (column == pore_id ? -1. : 1.);
                return sign * matrix_operator<Vector>(
                                detail::starling_product(*left, *right));
              });
            };
            builder.term(flow_id, "filtration")
              .residual(residual(true))
              .state(flow_id, derivative(flow_id, flow_id))
              .state(lambda_id, derivative(flow_id, lambda_id))
              .state(pore_id, derivative(flow_id, pore_id));
            builder.term(flow_id, "filtration transport derivative")
              .state(flow_id,
                     typename std::decay_t<decltype(builder)>::Model::
                       MatrixOperatorFactory([=, &flow](const auto &context) {
                         const auto retained = *cache;
                         retained->linearize(*samples,
                                             flow,
                                             external_basis,
                                             lambda.locally_owned_dofs(),
                                             context.state(flow_id),
                                             context.time());
                         return matrix_operator<Vector>(retained->fixed);
                       }));
            builder.term(pore_id, "filtration")
              .residual(residual(false))
              .state(flow_id, derivative(pore_id, flow_id))
              .state(lambda_id, derivative(pore_id, lambda_id))
              .state(pore_id, derivative(pore_id, pore_id));
            return pore_id;
          },
          "wall-filtration");
        return
          [samples, pore, wall_pressure, projection, oncotic_pressure, &flow](
            const double                  time,
            const detail::StarlingVector &flow_state,
            const detail::StarlingVector &tissue_state,
            const detail::StarlingVector &traction) {
            const auto external = metric_flow_x_pressure_provider(wall_pressure,
                                                                  traction,
                                                                  projection);
            const Cache accepted(*samples,
                                 flow,
                                 pore,
                                 external,
                                 flow_state,
                                 tissue_state,
                                 time,
                                 oncotic_pressure);
            double      vessel_loss = 0., tissue_gain = 0.;
            for (const auto i : flow.component_dofs(Flow::Component::area))
              if (flow.locally_owned_dofs().is_element(i))
                vessel_loss += accepted.flow_residual[i];
            for (const auto i : pore.locally_owned_dofs())
              tissue_gain -= accepted.tissue_residual[i];
            return std::make_pair(
              dealii::Utilities::MPI::sum(vessel_loss, samples->comm),
              dealii::Utilities::MPI::sum(tissue_gain, samples->comm));
          };
      }
    return {};
  }
} // namespace ImmersX
#endif // IMMERSX_WITH_METRIC_FLOW_X
#endif
