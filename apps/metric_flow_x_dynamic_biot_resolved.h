// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef immersx_metric_flow_x_dynamic_biot_resolved_h
#define immersx_metric_flow_x_dynamic_biot_resolved_h

#include <immersx/algebra/mumps_preconditioner.h>
#include <immersx/physics/metric_flow_x_starling.h>

#if __has_include(<metric_flow_x/mixed_vessel.h>)
#  include <metric_flow_x/mixed_vessel.h>
#  define IMMERSX_METRIC_FLOW_X_RESOLVED_LUMEN
#endif

#include <deal.II/base/parameter_acceptor.h>
#include <deal.II/base/parsed_function.h>

namespace ImmersX::Application
{
  struct ResolvedVesselParameters : dealii::ParameterAcceptor
  {
    ResolvedVesselParameters()
      : ParameterAcceptor("/Resolved lumen/")
      , inflow("/Resolved lumen/Inlet discharge/")
      , reservoir("/Resolved lumen/Terminal pressure/")
    {
      using namespace dealii;
      add_parameter("Length",
                    length,
                    "Length of the reference vessel.",
                    prm,
                    Patterns::Double(0.));
      add_parameter("Radius",
                    radius,
                    "Radius of the reference cylinder.",
                    prm,
                    Patterns::Double(0.));
      add_parameter("Axial cells",
                    cells,
                    "Number of axial control volumes.",
                    prm,
                    Patterns::Integer(1));
      add_parameter("Lumen boundary id", lumen_id);
      add_parameter("Blood density", density, "", prm, Patterns::Double(0.));
      add_parameter("Axial friction", friction, "", prm, Patterns::Double(0.));
      add_parameter("Discharge diffusion",
                    diffusion,
                    "Numerical diffusion in the axial discharge flux.",
                    prm,
                    Patterns::Double(0.));
      add_parameter(
        "Proximal resistance", proximal, "", prm, Patterns::Double(0.));
      add_parameter("Distal resistance", distal, "", prm, Patterns::Double(0.));
      add_parameter("Capacitance", capacitance, "", prm, Patterns::Double(0.));
      add_parameter("Wall exchange momentum",
                    momentum_model,
                    "",
                    prm,
                    Patterns::Selection("zero_axial_momentum|mean_velocity"));
    }

    double length = .24137, radius = .01, density = 1060.;
    double friction = 0., diffusion = 0., proximal = 0., distal = 0.,
           capacitance                        = 0.;
    unsigned int               cells          = 4;
    dealii::types::boundary_id lumen_id       = 0;
    std::string                momentum_model = "zero_axial_momentum";
    dealii::ParameterAcceptorProxy<dealii::Functions::ParsedFunction<1>> inflow,
      reservoir;
  };

#ifdef IMMERSX_METRIC_FLOW_X_RESOLVED_LUMEN
  using MixedVessel = MetricFlowX::MixedVessel;
  using Vector      = MetricFlowX::VectorType;
  using Matrix      = MetricFlowX::MatrixType;
  using State       = ImmersXLA::MPI::BlockVector;
  using Adapter     = IDAAdapter<Vector, State>;
  using Index       = dealii::types::global_dof_index;
  using Entry       = detail::StarlingEntry;

  inline std::shared_ptr<Matrix>
  resolved_matrix(const dealii::IndexSet   &rows,
                  const dealii::IndexSet   &columns,
                  const std::vector<Entry> &entries,
                  const MPI_Comm            comm)
  {
    auto relevant = rows;
    for (const auto &entry : entries)
      relevant.add_index(entry.row);
    relevant.compress();
    return detail::starling_matrix(rows, relevant, columns, entries, comm);
  }

  /** Static trace matrices for the fitted lumen. Pressure and the surface
   * flux use the same trace test space on the inner boundary. The outward
   * normal of the fluid is the negative of the tissue outward normal.
   */
  template <typename Displacement, typename Pressure>
  auto
  map_resolved_lumen(const MixedVessel              &flow,
                     const Displacement             &displacement,
                     const Pressure                 &pore,
                     const ResolvedVesselParameters &parameters,
                     const MPI_Comm                  comm)
  {
    using namespace dealii;
    const auto        &dofs  = pore.dof_handler();
    const auto         trace = DoFTools::extract_boundary_dofs(dofs,
                                                       pore.component_mask(),
                                                       {parameters.lumen_id});
    std::vector<Index> owned_trace;
    for (const auto i : trace)
      if (dofs.locally_owned_dofs().is_element(i))
        owned_trace.push_back(i);
    const auto tracers = Utilities::MPI::all_gather(comm, owned_trace);
    const auto rank    = Utilities::MPI::this_mpi_process(comm);
    std::map<Index, Index> flux_index;
    Index                  begin = 0, total = 0;
    for (unsigned int owner = 0; owner < tracers.size(); ++owner)
      {
        if (owner == rank)
          begin = total;
        for (const auto i : tracers[owner])
          flux_index.emplace(i, total++);
      }
    AssertThrow(total > 0,
                ExcMessage("The resolved lumen has no surface flux DoFs."));
    IndexSet flux_owned(total);
    flux_owned.add_range(begin, begin + owned_trace.size());

    const QGauss<2>     quadrature(dofs.get_fe().degree + 2);
    FEFaceValues<3>     face(pore.mapping(),
                         dofs.get_fe(),
                         quadrature,
                         update_values | update_normal_vectors |
                           update_quadrature_points | update_JxW_values);
    std::vector<Index>  indices(dofs.get_fe().n_dofs_per_cell());
    std::vector<Entry>  area, pore_trace, blood_trace, blood_flux;
    const double        h             = parameters.length / flow.n_cells();
    double              local_surface = 0.;
    std::vector<double> reference_areas(flow.n_cells(), 0.);
    unsigned int        invalid = 0;
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned())
        for (const auto f : cell->face_indices())
          if (cell->face(f)->at_boundary() &&
              cell->face(f)->boundary_id() == parameters.lumen_id)
            {
              cell->get_dof_indices(indices);
              for (const auto vertex : cell->face(f)->vertex_indices())
                {
                  const auto   point  = cell->face(f)->vertex(vertex);
                  const double radius = std::hypot(point[0], point[1]);
                  if (std::abs(radius - parameters.radius) >
                      64. * std::numeric_limits<double>::epsilon() *
                        parameters.radius)
                    invalid = 1;
                }
              face.reinit(cell, f);
              for (const auto q : face.quadrature_point_indices())
                {
                  const auto   point = face.quadrature_point(q);
                  const double z     = point[2];
                  if (z < 0. || z > parameters.length)
                    {
                      invalid = 1;
                      continue;
                    }
                  const auto bin =
                    std::min(flow.n_cells() - 1, static_cast<Index>(z / h));
                  const double weight = face.JxW(q);
                  local_surface += weight;
                  const auto normal = face.normal_vector(q);
                  reference_areas[bin] -=
                    .5 * weight *
                    (point[0] * normal[0] + point[1] * normal[1]) / h;
                  for (const auto j : face.dof_indices())
                    if (displacement.has_execution_index(indices[j]))
                      {
                        const auto col =
                          displacement.execution_index(indices[j]);
                        const double v =
                          face[displacement.extractor()].value(j, q) *
                          face.normal_vector(q) * weight / h;
                        if (const auto *line =
                              displacement.constraints().get_constraint_entries(
                                col))
                          for (const auto &[master, coeff] : *line)
                            area.push_back(
                              {flow.pressure_index(bin), master, coeff * v});
                        else
                          area.push_back({flow.pressure_index(bin), col, v});
                      }
                  for (const auto i : face.dof_indices())
                    if (const auto row = flux_index.find(indices[i]);
                        row != flux_index.end())
                      {
                        const double test =
                          face[pore.extractor()].value(i, q) * weight;
                        if (test == 0.)
                          continue;
                        blood_trace.push_back(
                          {row->second, flow.pressure_index(bin), -test});
                        blood_flux.push_back(
                          {flow.area_index(bin), row->second, test / h});
                        for (const auto j : face.dof_indices())
                          if (pore.has_execution_index(indices[j]))
                            {
                              const auto col = pore.execution_index(indices[j]);
                              const double trial =
                                test * face[pore.extractor()].value(j, q);
                              if (trial != 0.)
                                pore_trace.push_back({row->second, col, trial});
                            }
                      }
                }
            }
    AssertThrow(
      Utilities::MPI::max(invalid, comm) == 0 &&
        Utilities::MPI::sum(local_surface, comm) > 0.,
      ExcMessage(
        "The resolved z-aligned lumen must have the prescribed radius and lie within the axial interval."));
    const auto &flow_owned = flow.locally_owned_dofs();
    Utilities::MPI::sum(reference_areas, comm, reference_areas);
    return std::tuple{
      flux_owned,
      reference_areas,
      resolved_matrix(
        flow_owned, displacement.locally_owned_dofs(), area, comm),
      resolved_matrix(flux_owned, pore.locally_owned_dofs(), pore_trace, comm),
      resolved_matrix(flux_owned, flow_owned, blood_trace, comm),
      resolved_matrix(flow_owned, flux_owned, blood_flux, comm)};
  }

  inline void
  run_resolved_lumen(ResolvedVesselParameters     &parameters,
                     DynamicBiotParameters<3>     &tissue_parameters,
                     const TimeIntervalParameters &time,
                     const IDAParameters          &ida,
                     const FixedStepParameters    &steps,
                     const std::string            &linear_solver,
                     const MPI_Comm                comm)
  {
    using namespace dealii;
    AssertThrow(
      parameters.length > 0. && parameters.radius > 0.,
      ExcMessage(
        "Give the resolved reference cylinder a positive length and radius."));
    AssertThrow(
      tissue_parameters.pressure_ids.empty(),
      ExcMessage(
        "The resolved cylinder example uses a sealed outer tissue boundary."));
    MixedVessel::Parameters hydraulic;
    hydraulic.density             = parameters.density;
    hydraulic.friction            = parameters.friction;
    hydraulic.discharge_diffusion = parameters.diffusion;
    hydraulic.proximal_resistance = parameters.proximal;
    hydraulic.distal_resistance   = parameters.distal;
    hydraulic.capacitance         = parameters.capacitance;
    hydraulic.axial_exchange =
      parameters.momentum_model == "mean_velocity" ?
        MixedVessel::AxialExchange::mean_velocity :
        MixedVessel::AxialExchange::zero_axial_momentum;
    const double h = parameters.length / parameters.cells;
    MixedVessel flow(std::vector<double>(parameters.cells, h), hydraulic, comm);
    tissue_parameters.initial_time = time.initial_time;
    tissue_parameters.final_time   = time.final_time;
    DynamicBiotProblem<3> tissue(tissue_parameters, comm);
    tissue.initialize();
    Adapter adapter(time, ida, comm);
    adapter.set_schur_primal_coupling();
    if (linear_solver == "mumps")
      adapter.set_linear_solver(Adapter::LinearSolver::mumps);
    else if (linear_solver == "umfpack")
      adapter.set_linear_solver(Adapter::LinearSolver::umfpack);
    const auto  tissue_handle = adapter.add(tissue, "tissue");
    const auto &solid         = tissue_handle.fields();
    const auto [flux_owned,
                reference_areas,
                area,
                pore_trace,
                blood_trace,
                blood_flux]   = map_resolved_lumen(flow,
                                                 solid.displacement,
                                                 solid.pore_pressure,
                                                 parameters,
                                                 comm);
    for (const double area : reference_areas)
      AssertThrow(
        area > 0.,
        ExcMessage(
          "Every flow cell requires a positive reference lumen area."));
    const auto evaluate_input = [&](const double t) {
      parameters.inflow.set_time(t);
      parameters.reservoir.set_time(t);
      return MixedVessel::Data{reference_areas,
                               std::vector<double>(parameters.cells, 0.),
                               parameters.inflow.value(Point<1>()),
                               parameters.reservoir.value(Point<1>())};
    };
    const auto initial = evaluate_input(time.initial_time);
    AssertThrow(
      initial.inlet_discharge == 0. && initial.terminal_pressure == 0.,
      ExcMessage(
        "The resolved lumen example initializes at rest and zero reference pressure."));
    const auto flux_handle = adapter.add(
      [&](auto &builder) {
        return builder.algebraic_field("wall_flux", flux_owned, flux_owned);
      },
      "surface-flux");
    const auto flux_id   = flux_handle.fields();
    const auto wall_data = [&](const auto &context) {
      auto data    = evaluate_input(context.time());
      auto leakage = flow.make_state();
      blood_flux->vmult(leakage, context.state(flux_id));
      Vector relevant_leakage(flow.locally_owned_dofs(),
                              flow.locally_relevant_dofs(),
                              comm);
      relevant_leakage = leakage;
      for (Index cell = 0; cell < flow.n_cells(); ++cell)
        if (flow.locally_relevant_dofs().is_element(flow.area_index(cell)))
          data.exchange[cell] = static_cast<const Vector &>(
            relevant_leakage)[flow.area_index(cell)];
      return data;
    };
    const auto flow_handle = adapter.add(
      [&](auto &builder) {
        IndexSet differential(flow.locally_owned_dofs().size());
        for (Index cell = 0; cell < flow.n_cells(); ++cell)
          differential.add_index(flow.area_index(cell));
        for (Index face = 1; face <= flow.n_cells(); ++face)
          differential.add_index(flow.discharge_index(face));
        if (flow.has_capacitor())
          differential.add_index(flow.capacitor_index());
        const auto id = builder.field("state",
                                      flow.locally_owned_dofs(),
                                      flow.locally_relevant_dofs(),
                                      differential);
        using Factory = typename std::decay_t<
          decltype(builder)>::Model::MatrixOperatorFactory;
        auto term = builder.term(id, "mixed-flow");
        term.residual([&, id](const auto &context) {
          const auto value = std::make_shared<Vector>(flow.make_state());
          flow.assemble(context.state(id),
                        context.derivative(id),
                        wall_data(context),
                        value.get());
          dealii::PackagedOperation<Vector> action;
          action.reinit_vector = [value](auto &dst, bool omit) {
            dst.reinit(*value, omit);
          };
          action.apply     = [value](auto &dst) { dst = *value; };
          action.apply_add = [value](auto &dst) { dst += *value; };
          return action;
        });
        const auto jacobian = [&](const bool rate_jacobian) {
          return Factory([&, id, rate_jacobian](const auto &context) {
            std::vector<Entry>       entries;
            const MixedVessel::Entry add =
              [&](auto row, auto col, double value) {
                entries.push_back({row, col, value});
              };
            flow.assemble(context.state(id),
                          context.derivative(id),
                          wall_data(context),
                          nullptr,
                          rate_jacobian ? MixedVessel::Entry() : add,
                          rate_jacobian ? add : MixedVessel::Entry());
            return matrix_operator<Vector>(
              resolved_matrix(flow.locally_owned_dofs(),
                              flow.locally_owned_dofs(),
                              entries,
                              comm));
          });
        };
        term.state(id, jacobian(false));
        term.derivative(id, jacobian(true));
        term.state(flux_id, Factory([&, id](const auto &context) {
                     std::vector<Entry>       entries;
                     const MixedVessel::Entry add =
                       [&](auto row, auto cell, double value) {
                         entries.push_back({row, flow.area_index(cell), value});
                       };
                     flow.assemble(context.state(id),
                                   context.derivative(id),
                                   wall_data(context),
                                   nullptr,
                                   {},
                                   {},
                                   {},
                                   add);
                     return matrix_operator<Vector>(detail::starling_product(
                       *resolved_matrix(flow.locally_owned_dofs(),
                                        flow.locally_owned_dofs(),
                                        entries,
                                        comm),
                       *blood_flux));
                   }));
#  ifdef DEAL_II_WITH_MUMPS
        builder.preconditioner(
          id, [comm](const auto &matrix, const auto &prototype) {
            return make_mumps_preconditioner<Vector>(matrix, prototype, comm);
          });
#  endif
        return id;
      },
      "resolved-flow");
    const auto flow_id = flow_handle.fields();

    adapter.add(
      [&](auto &builder) {
        const auto id  = flux_id;
        const auto add = [&](FieldId            row,
                             FieldId            column,
                             const std::string &name,
                             const auto        &matrix) {
          builder.term(row, name)
            .residual([column, matrix](const auto &ctx) {
              return matrix.view * ctx.state(column);
            })
            .state(column, matrix);
        };
        const auto area_op = matrix_operator<Vector>(area);
        const auto pore_op = matrix_operator<Vector>(pore_trace);
        add(flow_id, solid.displacement.id(), "wall area", area_op);
        add(solid.velocity.id(),
            flow_id,
            "blood traction",
            h * transpose_operator(area_op));
        add(id, solid.pore_pressure.id(), "tissue pressure trace", pore_op);
        add(id,
            flow_id,
            "blood pressure trace",
            matrix_operator<Vector>(blood_trace));
        add(solid.pore_pressure.id(),
            id,
            "tissue intake",
            -1. * transpose_operator(pore_op));
        // The multiplier preconditioner uses the surface pressure trace mass.
        const auto metric_matrix =
          detail::starling_product(*pore_trace,
                                   *detail::transpose_matrix(pore_trace));
        builder.saddle_point(id,
                             {solid.displacement.id(),
                              solid.velocity.id(),
                              solid.total_pressure.id(),
                              solid.pore_pressure.id(),
                              flow_id},
                             matrix_operator<Vector>(metric_matrix));
        return id;
      },
      "lumen-surface");

    auto state = adapter.make_state(), rate = adapter.make_state();
    initialize_dynamic_biot_adapter_state(
      adapter, tissue_handle, tissue, state, rate);
    auto  positive = adapter.make_state();
    auto &vessel   = adapter.field(state, flow_id);
    auto &mask     = adapter.field(positive, flow_id);
    for (Index i = 0; i < flow.n_cells(); ++i)
      if (flow.locally_owned_dofs().is_element(flow.area_index(i)))
        {
          vessel[flow.area_index(i)] = reference_areas[i];
          mask[flow.area_index(i)]   = 2.;
        }
    state.compress(VectorOperation::insert);
    positive.compress(VectorOperation::insert);

    State tissue_state(tissue.solution()), tissue_rate(tissue.initial_rate());
    const std::array<FieldId, 4> solid_ids{{solid.displacement.id(),
                                            solid.velocity.id(),
                                            solid.total_pressure.id(),
                                            solid.pore_pressure.id()}};
    const auto                   directory =
      std::filesystem::path(tissue_parameters.output_directory);
    std::filesystem::create_directories(directory);
    const bool    root = Utilities::MPI::this_mpi_process(comm) == 0;
    std::ofstream balance;
    if (root)
      {
        balance.open(directory / "resolved_balance.csv");
        balance
          << "time,volume,volume_rate,inlet,outlet,vessel_loss,tissue_gain,defect\n";
      }
    AssertThrow(Utilities::MPI::min(!root || balance.good() ? 1u : 0u, comm),
                ExcIO());
    std::vector<std::pair<double, std::string>> records;
    adapter.set_output_step(
      [&](double t, const State &y, const State &ydot, unsigned int step) {
        for (unsigned int i = 0; i < solid_ids.size(); ++i)
          {
            tissue_state.block(i) = adapter.field(y, solid_ids[i]);
            tissue_rate.block(i)  = adapter.field(ydot, solid_ids[i]);
          }
        tissue.accept_state(tissue_state, tissue_rate, t);
        const auto name =
          tissue_parameters.output_name + "_" + std::to_string(step) + ".vtu";
        tissue.output_results(name);
        auto leakage = flow.make_state();
        auto uptake  = tissue_state.block(3);
        blood_flux->vmult(leakage, adapter.field(y, flux_id));
        pore_trace->Tvmult(uptake, adapter.field(y, flux_id));
        double      loss = 0., gain = 0., volume = 0., volume_rate = 0.;
        const auto &flow_state = adapter.field(y, flow_id);
        const auto &flow_rate  = adapter.field(ydot, flow_id);
        for (Index i = 0; i < flow.n_cells(); ++i)
          if (flow.locally_owned_dofs().is_element(flow.area_index(i)))
            {
              loss += h * leakage[flow.area_index(i)];
              volume += h * flow_state[flow.area_index(i)];
              volume_rate += h * flow_rate[flow.area_index(i)];
            }
        for (const auto i : uptake.locally_owned_elements())
          gain += uptake[i];
        const auto sum = [&](const double x) {
          return Utilities::MPI::sum(x, comm);
        };
        loss                = sum(loss);
        gain                = sum(gain);
        volume              = sum(volume);
        volume_rate         = sum(volume_rate);
        const auto terminal = [&](const Index i) {
          return sum(flow.locally_owned_dofs().is_element(i) ? flow_state[i] :
                                                               0.);
        };
        const double inlet  = terminal(flow.discharge_index(0));
        const double outlet = terminal(flow.discharge_index(flow.n_cells()));
        if (root)
          {
            balance << std::setprecision(17) << t << ',' << volume << ','
                    << volume_rate << ',' << inlet << ',' << outlet << ','
                    << loss << ',' << gain << ','
                    << volume_rate - inlet + outlet + loss << '\n';
            records.emplace_back(t, name);
            std::ofstream pvd(directory /
                              (tissue_parameters.output_name + ".pvd"));
            AssertThrow(pvd, ExcIO());
            DataOutBase::write_pvd_record(pvd, records);
          }
      });
    adapter.solver().get_constraint_vector = [&]() -> State & {
      return positive;
    };
    if (steps.use_theta_method)
      adapter.solve_with_theta(state, rate, steps, 0, &positive);
    else
      adapter.solve(state, rate);
  }
#endif

} // namespace ImmersX::Application
#endif
