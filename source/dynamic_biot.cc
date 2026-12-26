// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_simplex_p.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>

#include <deal.II/lac/block_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/linear_operator.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparsity_tools.h>

#include <deal.II/numerics/data_out.h>
#include <deal.II/numerics/vector_tools.h>

#include <immersx/core/integration_support.h>
#include <immersx/core/robin_boundary.h>
#include <immersx/core/theta_method_adapter.h>
#include <immersx/physics/dynamic_biot_semidiscrete.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

#include "biot_cut_cylinder.h"
#include "biot_functions.h"


namespace ImmersX
{
  using namespace biot_detail;

  template <int dim>
  void
  DynamicBiotProblem<dim>::exclude_cylinder(const Point<dim> &axis,
                                            const double      radius,
                                            const double      penalty)
  {
    AssertThrow(
      dim == 3 && !fe && std::isfinite(radius) && radius > 0. &&
        std::isfinite(penalty) && penalty > 0.,
      ExcMessage(
        "Configure a positive radius and ghost penalty before initializing a 3D Biot problem."));
    lumen = ExcludedCylinder{axis, radius, penalty, {}};
  }

  template <int dim>
  void
  DynamicBiotProblem<dim>::setup_excluded_cylinder()
  {
    if constexpr (dim == 3)
      if (lumen)
        {
          AssertThrow(
            !Utilities::MPI::max(
              static_cast<unsigned int>(
                dofs.get_triangulation().has_hanging_nodes()),
              communicator) &&
              parameters.fe_degree == 2,
            ExcMessage(
              "Cylindrical exclusion currently requires uniform Q2/Q1 cells."));
          AssertThrow(
            parameters.traction_ids.empty() && parameters.flux_ids.empty() &&
              parameters.robin_ids.empty(),
            ExcMessage(
              "Cut end faces currently support homogeneous natural data or strong data."));
          lumen->quadratures.clear();
          const auto order =
            parameters.quadrature_order == 0 ? 6u : parameters.quadrature_order;
          ImmersXLA::MPI::Vector               support(owned, communicator);
          std::vector<types::global_dof_index> indices(fe->n_dofs_per_cell());
          const std::vector<double>            ones(indices.size(), 1.);
          for (const auto &cell : dofs.active_cell_iterators())
            if (!cell->is_artificial())
              {
                auto rule =
                  cut_cylinder_volume(cell, lumen->axis, lumen->radius, order);
                const bool active = !rule || rule->size() != 0;
                if (rule)
                  lumen->quadratures.emplace(cell->id(), std::move(*rule));
                if (active && cell->is_locally_owned())
                  {
                    cell->get_dof_indices(indices);
                    support.add(indices, ones);
                  }
              }
          support.compress(VectorOperation::add);
          ImmersXLA::MPI::Vector ghost_support(owned, relevant, communicator);
          ghost_support       = support;
          Base::inactive_dofs = IndexSet(dofs.n_dofs());
          for (const auto i : relevant)
            if (static_cast<const ImmersXLA::MPI::Vector &>(ghost_support)[i] ==
                0.)
              Base::inactive_dofs.add_index(i);
          Base::inactive_dofs.compress();
          update_constraints();
        }
  }

  template <int dim>
  const Quadrature<dim> *
  DynamicBiotProblem<dim>::tissue_quadrature(
    const typename DoFHandler<dim>::active_cell_iterator &cell) const
  {
    if (!lumen)
      return nullptr;
    const auto entry = lumen->quadratures.find(cell->id());
    return entry == lumen->quadratures.end() ? nullptr : &entry->second;
  }

  template <int dim>
  bool
  DynamicBiotProblem<dim>::ghost_penalty_face(
    const typename DoFHandler<dim>::active_cell_iterator &cell,
    const unsigned int                                    face) const
  {
    if (!lumen || cell->at_boundary(face) ||
        cell->neighbor(face)->is_artificial() ||
        cell->neighbor(face)->id() < cell->id())
      return false;
    const auto *here  = tissue_quadrature(cell);
    const auto *there = tissue_quadrature(cell->neighbor(face));
    return (here || there) && (!here || here->size() != 0) &&
           (!there || there->size() != 0);
  }

  template <int dim>
  void
  DynamicBiotProblem<dim>::visit_ghost_penalty(const GhostEntry &entry) const
  {
    if (!lumen)
      return;
    FEInterfaceValues<dim> interface(mapping(),
                                     *fe,
                                     *face_quadrature,
                                     update_gradients | update_hessians |
                                       update_normal_vectors |
                                       update_JxW_values);
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned())
        for (const auto f : cell->face_indices())
          if (ghost_penalty_face(cell, f))
            {
              const auto other = cell->neighbor(f);
              interface.reinit(cell,
                               f,
                               numbers::invalid_unsigned_int,
                               other,
                               cell->neighbor_of_neighbor(f),
                               numbers::invalid_unsigned_int);
              const auto   indices = interface.get_interface_dof_indices();
              const auto  &left    = parameters.material(cell->material_id());
              const auto  &right   = parameters.material(other->material_id());
              const double h = std::min(cell->diameter(), other->diameter()) /
                               std::sqrt(static_cast<double>(dim));
              const double shear = left.shear_modulus + right.shear_modulus;
              const double viscous =
                left.shear_viscosity + right.shear_viscosity;
              const double density = .5 * (left.density + right.density);
              const double compliance =
                .5 * (left.bulk_compliance + right.bulk_compliance) +
                1. / shear;
              const double storage = .5 * (left.storage + right.storage);
              const double mobility =
                .5 *
                (std::max(left.axial_mobility, left.transverse_mobility) +
                 std::max(right.axial_mobility, right.transverse_mobility));
              FullMatrix<double> stiffness(indices.size(), indices.size());
              FullMatrix<double> mass(indices.size(), indices.size());
              for (const auto q : interface.quadrature_point_indices())
                {
                  const NormalDerivativeJumps<dim> jump(interface, q);
                  const double factor = lumen->penalty * h * interface.JxW(q);
                  for (unsigned int i = 0; i < indices.size(); ++i)
                    for (unsigned int j = 0; j < indices.size(); ++j)
                      {
                        const auto row = jump.components[i],
                                   col = jump.components[j];
                        const double g =
                          factor * (jump.first[i] * jump.first[j] +
                                    h * h * jump.second[i] * jump.second[j]);
                        if (row >= dim && row < 2 * dim && col + dim == row)
                          stiffness(i, j) += shear * g;
                        else if (row >= dim && row < 2 * dim && col == row)
                          {
                            stiffness(i, j) += viscous * g;
                            mass(i, j) += density * h * h * g;
                          }
                        else if (row == 2 * dim && col == row)
                          stiffness(i, j) -= compliance * h * h * g;
                        else if (row == 2 * dim + 1 && col == row)
                          {
                            stiffness(i, j) += mobility * g;
                            mass(i, j) += storage * h * h * g;
                          }
                      }
                }
              for (unsigned int i = 0; i < indices.size(); ++i)
                for (unsigned int j = 0; j < indices.size(); ++j)
                  if (stiffness(i, j) != 0. || mass(i, j) != 0.)
                    entry(indices[i], indices[j], stiffness(i, j), mass(i, j));
            }
  }

  template <int dim>
  void
  DynamicBiotProblem<dim>::initialize()
  {
    check_boundaries();
    domain->make_grid();
    dofs.reinit(domain->triangulation());
    setup();
    setup_excluded_cylinder();
    initialize_state();
    initialize_consistent();
  }

  template <int dim>
  void
  DynamicBiotProblem<dim>::accept_state(const VectorType &solution,
                                        const VectorType &rate,
                                        const double      time)
  {
    state         = solution;
    rates         = rate;
    current_time  = time;
    ghosted_state = state;
  }

  template <int dim>
  void
  DynamicBiotProblem<dim>::update_linearization(double         time,
                                                Linearization &system,
                                                bool           enforce) const
  {
    AssertThrow(fe,
                ExcMessage("Initialize dynamic Biot before registering it."));
    if (system.state && system.time == time && system.enforce == enforce)
      return;
    using Index           = types::global_dof_index;
    const auto         nu = block_sizes[0];
    const auto         n  = fe->n_dofs_per_cell();
    std::vector<Index> indices(n);
    const bool         rebuild = !system.state || system.enforce != enforce ||
                         !parameters.robin_ids.empty();
    if (rebuild)
      {
        AssertThrow(owned_blocks[0] == owned_blocks[1] &&
                      relevant_blocks[0] == relevant_blocks[1],
                    ExcMessage("The two vector partitions must agree."));
        auto make_matrix = [&](bool mass) {
          Table<2, DoFTools::Coupling> coupling(2 * dim + 2, 2 * dim + 2);
          auto                         block = [](unsigned int c) {
            return c < dim ? 0u : c < 2 * dim ? 1u : 2u + c - 2 * dim;
          };
          for (unsigned int i = 0; i < 2 * dim + 2; ++i)
            for (unsigned int j = 0; j < 2 * dim + 2; ++j)
              {
                const auto row = block(i), col = block(j);
                const bool active = mass ? (row == col && row != 2) :
                                           (row == 0 ? col == 1 :
                                            row == 3 ? (col == 1 || col == 3) :
                                                       true);
                coupling[i][j]    = active ? DoFTools::always : DoFTools::none;
              }
          BlockDynamicSparsityPattern pattern(relevant_blocks);
          DoFTools::make_sparsity_pattern(dofs, coupling, pattern);
          visit_ghost_penalty([&](auto row, auto col, double a, double m) {
            if ((mass ? m : a) != 0.)
              pattern.add(row, col);
          });
          SparsityTools::distribute_sparsity_pattern(pattern,
                                                     owned,
                                                     communicator,
                                                     relevant);
          auto matrix = std::make_shared<MatrixType>();
          matrix->reinit(owned_blocks, pattern, communicator);
          return matrix;
        };
        system.state = make_matrix(false);
        system.rate  = make_matrix(true);
        system.load.reinit(owned_blocks, communicator);
      }
    AffineConstraints<double> boundary;
    make_constraints(time, boundary);
    Index offset = 0;
    for (unsigned int block = 0; block < block_sizes.size(); ++block)
      {
        IndexSet mask(dofs.n_dofs());
        mask.add_range(offset, offset + block_sizes[block]);
        system.field_constraints[block] = boundary.get_view(mask);
        offset += block_sizes[block];
      }
    // Evaluate the common vector basis once for the two identical spaces.
    std::vector<unsigned int> physical;
    std::vector<unsigned int> paired(n);
    for (unsigned int i = 0; i < n; ++i)
      {
        const auto [component, index] = fe->system_to_component_index(i);
        if (component >= dim && component < 2 * dim)
          continue;
        physical.push_back(i);
        paired[i] = component < dim ?
                      fe->component_to_system_index(component + dim, index) :
                      i;
      }
    system.load = 0.;
    FEValues<dim>      full_values(mapping(),
                              *fe,
                              *quadrature,
                              update_values | update_gradients |
                                update_quadrature_points | update_JxW_values);
    FEFaceValues<dim>  faces(mapping(),
                            *fe,
                            *face_quadrature,
                            update_values | update_quadrature_points |
                              update_JxW_values);
    FullMatrix<double> stiffness(n, n), damping(n, n), mass(n, n);
    Vector<double>     load(n);
    struct Shape
    {
      Tensor<1, dim>          vector, gradient, flux;
      SymmetricTensor<2, dim> dev;
      double                  div, axial, coupling, total, p;
    };
    std::vector<Shape> basis(n);
    unsigned int       invalid_robin = 0;
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto *cut_rule = tissue_quadrature(cell);
          if (cut_rule && cut_rule->size() == 0)
            continue;
          std::optional<FEValues<dim>> cut_values;
          if (cut_rule)
            cut_values.emplace(mapping(),
                               *fe,
                               *cut_rule,
                               update_values | update_gradients |
                                 update_quadrature_points | update_JxW_values);
          auto &values = cut_values ? *cut_values : full_values;
          cell->get_dof_indices(indices);
          values.reinit(cell);
          const auto                id       = cell->material_id();
          const auto               &m        = parameters.material(id);
          const auto                fiber    = m.fiber();
          const auto                biot     = m.deviatoric_biot();
          const auto                mobility = m.mobility();
          const FunctionAtTime<dim> body(
            select_function<dim>(parameters.body_force_by_id,
                                 id,
                                 parameters.body_force),
            time);
          const FunctionAtTime<dim> source(
            select_function<dim>(parameters.source_by_id,
                                 id,
                                 parameters.source),
            time);
          load      = 0.;
          stiffness = 0.;
          damping   = 0.;
          mass      = 0.;
          for (const auto q : values.quadrature_point_indices())
            {
              const auto    &point  = values.quadrature_point(q);
              const double   weight = values.JxW(q);
              Tensor<1, dim> force;
              for (unsigned int d = 0; d < dim; ++d)
                force[d] = body.value(point, d);
              const double injection = source.value(point);
              for (const auto i : physical)
                {
                  auto &phi  = basis[i];
                  phi.vector = values[displacement].value(i, q);
                  phi.p      = values[pore_pressure].value(i, q);
                  load(i) += weight * (force * phi.vector + injection * phi.p);
                  if (!rebuild)
                    continue;
                  phi.total    = values[total_pressure].value(i, q);
                  phi.gradient = values[pore_pressure].gradient(i, q);
                  phi.flux     = mobility * phi.gradient;
                  const auto strain =
                    values[displacement].symmetric_gradient(i, q);
                  phi.dev      = deviator(strain);
                  phi.div      = trace(strain);
                  phi.axial    = fiber * strain;
                  phi.coupling = biot * strain;
                }
              if (!rebuild)
                continue;
              for (const auto i : physical)
                {
                  const auto &test = basis[i];
                  for (const auto j : physical)
                    {
                      const auto  &trial = basis[j];
                      const double shear = 2. * (test.dev * trial.dev);
                      const double axial = test.axial * trial.axial;
                      stiffness(i, j) +=
                        weight *
                        (m.shear_modulus * shear + m.fiber_modulus * axial -
                         trial.total * test.div - trial.p * test.coupling -
                         test.total *
                           (trial.div +
                            m.bulk_compliance *
                              (trial.total - m.biot_coefficient * trial.p)) +
                         test.gradient * trial.flux);
                      damping(i, j) +=
                        weight *
                        (m.shear_viscosity * shear + m.fiber_viscosity * axial -
                         test.total * m.bulk_compliance * m.bulk_viscosity *
                           trial.div +
                         test.p *
                           (m.biot_coefficient * trial.div + trial.coupling));
                      mass(i, j) +=
                        weight * (m.density * (test.vector * trial.vector) +
                                  m.storage * test.p * trial.p);
                    }
                }
            }
          invalid_robin |=
            assemble_boundary(cell, faces, time, -1., stiffness, load, nullptr);

          for (const auto i : physical)
            {
              const auto row = indices[paired[i]];
              if (rebuild && paired[i] != i)
                AssertThrow(row == indices[i] + nu,
                            ExcMessage(
                              "Kinematic DoFs have different orderings."));
              if (enforce && boundary.is_constrained(indices[i]))
                continue;
              system.load(row) += load(i);
              if (rebuild)
                for (const auto j : physical)
                  {
                    if (stiffness(i, j) != 0.)
                      system.state->add(row, indices[j], stiffness(i, j));
                    if (damping(i, j) != 0.)
                      system.state->add(row, indices[paired[j]], damping(i, j));
                    if (mass(i, j) != 0.)
                      system.rate->add(row, indices[paired[j]], mass(i, j));
                  }
            }
        }
    if (rebuild)
      visit_ghost_penalty([&](auto row, auto col, double a, double m) {
        const auto test = row >= nu && row < 2 * nu ? row - nu : row;
        if (!enforce || !boundary.is_constrained(test))
          {
            if (a != 0.)
              system.state->add(row, col, a);
            if (m != 0.)
              system.rate->add(row, col, m);
          }
      });
    robin_detail::assert_valid_boundary_data(invalid_robin, communicator);
    if (rebuild)
      for (const auto i : owned_blocks[0])
        {
          system.rate->add(i, i, 1.);
          system.state->add(i, nu + i, -1.);
        }
    // Replace boundary momentum by u=g. Keep u'-v on every kinematic row.
    if (enforce)
      for (const auto &line : boundary.get_lines())
        if (owned.is_element(line.index) &&
            !(line.index >= nu && line.index < 2 * nu))
          {
            const auto row = line.index < nu ? line.index + nu : line.index;
            system.load(row) += line.inhomogeneity;
            if (rebuild)
              {
                system.state->add(row, line.index, 1.);
                for (const auto &entry : line.entries)
                  system.state->add(row, entry.first, -entry.second);
              }
          }
    if (rebuild)
      {
        system.state->compress(VectorOperation::add);
        system.rate->compress(VectorOperation::add);
      }
    system.load.compress(VectorOperation::add);
    system.enforce = enforce;
    system.time    = time;
  }

  // Eliminate v only during this approximate inverse. The residual and the
  // operator seen by FGMRES retain all four fields and all interaction terms.
  template <int dim>
  auto
  BiotPreconditioner<dim>::build(
    const DynamicBiotProblem<dim>                         &problem,
    const typename DynamicBiotProblem<dim>::Linearization &system,
    double                                                 weight) -> Action
  {
    using MatrixType = typename DynamicBiotProblem<dim>::MatrixType;
    using Block      = ImmersXLA::MPI::Vector;
    using AMG        = ImmersXLA::MPI::PreconditionAMG;
    using Jacobi     = ImmersXLA::MPI::PreconditionJacobi;
    struct Inverse
    {
      MatrixType              diagonal;
      AMG                     elasticity, fluid;
      Jacobi                  total;
      std::array<IndexSet, 4> fixed;
    };
    auto data = std::make_shared<Inverse>();
    for (unsigned int i = 0; i < 4; ++i)
      {
        data->fixed[i].set_size(problem.block_sizes[i]);
        for (const auto &line : system.field_constraints[i].get_lines())
          if (problem.owned_blocks[i].is_element(line.index))
            data->fixed[i].add_index(line.index);
        data->fixed[i].compress();
      }
    BlockDynamicSparsityPattern  pattern(problem.relevant_blocks);
    Table<2, DoFTools::Coupling> coupling(problem.fe->n_components(),
                                          problem.fe->n_components());
    for (unsigned int i = 0; i < problem.fe->n_components(); ++i)
      for (unsigned int j = 0; j < problem.fe->n_components(); ++j)
        coupling[i][j] = (i < dim && j < dim) || (i == j && i >= 2 * dim) ?
                           DoFTools::always :
                           DoFTools::none;
    DoFTools::make_sparsity_pattern(
      problem.dofs, coupling, pattern, problem.constraints, false);
    const auto nu             = problem.block_sizes[0];
    const auto ghost_diagonal = [&](const auto &add) {
      problem.visit_ghost_penalty([&](auto row, auto col, double a, double m) {
        double value;
        if (row >= nu && row < 2 * nu)
          {
            row -= nu;
            if (col >= nu && col < 2 * nu)
              {
                col -= nu;
                value = weight * (a + weight * m);
              }
            else
              value = a;
          }
        else if (row < 2 * nu + problem.block_sizes[2])
          value = -a;
        else
          value = a + weight * m;
        if (value != 0. && !problem.constraints.is_constrained(row) &&
            !problem.constraints.is_constrained(col))
          add(row, col, value);
      });
    };
    ghost_diagonal([&](auto row, auto col, double) { pattern.add(row, col); });
    SparsityTools::distribute_sparsity_pattern(pattern,
                                               problem.owned,
                                               problem.communicator,
                                               problem.relevant);
    data->diagonal.reinit(problem.owned_blocks, pattern, problem.communicator);

    FEValues<dim>                        full_values(problem.mapping(),
                              *problem.fe,
                              *problem.quadrature,
                              update_values | update_gradients |
                                update_JxW_values);
    FEFaceValues<dim>                    faces(problem.mapping(),
                            *problem.fe,
                            *problem.face_quadrature,
                            update_values | update_quadrature_points |
                              update_JxW_values);
    const auto                           n = problem.fe->n_dofs_per_cell();
    FullMatrix<double>                   local(n, n);
    Vector<double>                       unused(n);
    std::vector<types::global_dof_index> indices(n);
    std::vector<unsigned int>            mechanical, pressures;
    for (unsigned int i = 0; i < n; ++i)
      {
        const auto component = problem.fe->system_to_component_index(i).first;
        if (component < dim)
          mechanical.push_back(i);
        if (component >= 2 * dim)
          pressures.push_back(i);
      }
    struct Shape
    {
      Tensor<1, dim>          value;
      SymmetricTensor<2, dim> dev;
      double                  div, axial;
    };
    std::vector<Shape> basis(n);
    unsigned int       invalid = 0;
    for (const auto &cell : problem.dofs.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto *cut_rule = problem.tissue_quadrature(cell);
          if (cut_rule && cut_rule->size() == 0)
            continue;
          std::optional<FEValues<dim>> cut_values;
          if (cut_rule)
            cut_values.emplace(problem.mapping(),
                               *problem.fe,
                               *cut_rule,
                               update_values | update_gradients |
                                 update_JxW_values);
          auto &values = cut_values ? *cut_values : full_values;
          values.reinit(cell);
          cell->get_dof_indices(indices);
          local          = 0.;
          const auto  &m = problem.parameters.material(cell->material_id());
          const double scale =
            1. + weight * m.bulk_compliance * m.bulk_viscosity;
          const double chi   = m.bulk_compliance / scale;
          const auto   fiber = m.fiber(), biot = m.deviatoric_biot(),
                     mobility = m.mobility();
          const double shear =
            2. * (m.shear_modulus + weight * m.shear_viscosity);
          const double axial   = m.fiber_modulus + weight * m.fiber_viscosity;
          const double storage = m.storage +
                                 m.biot_coefficient * m.biot_coefficient * chi +
                                 (biot * biot) / shear;
          for (const auto q : values.quadrature_point_indices())
            {
              for (const auto i : mechanical)
                {
                  const auto strain =
                    values[problem.displacement].symmetric_gradient(i, q);
                  basis[i] = {values[problem.displacement].value(i, q),
                              deviator(strain),
                              trace(strain),
                              fiber * strain};
                }
              for (const auto i : mechanical)
                {
                  const auto &a = basis[i];
                  for (const auto j : mechanical)
                    {
                      const auto &b = basis[j];
                      local(i, j) +=
                        values.JxW(q) *
                        (weight * weight * m.density * (a.value * b.value) +
                         shear * (a.dev * b.dev + a.div * b.div) +
                         axial * a.axial * b.axial);
                    }
                }
              for (const auto i : pressures)
                for (const auto j : pressures)
                  local(i, j) +=
                    values.JxW(q) *
                    (scale * (chi + 1. / shear) *
                       values[problem.total_pressure].value(i, q) *
                       values[problem.total_pressure].value(j, q) +
                     weight * storage *
                       values[problem.pore_pressure].value(i, q) *
                       values[problem.pore_pressure].value(j, q) +
                     values[problem.pore_pressure].gradient(i, q) *
                       (mobility *
                        values[problem.pore_pressure].gradient(j, q)));
            }
          if (!problem.parameters.robin_ids.empty())
            invalid |= problem.assemble_boundary(
              cell, faces, system.time, 0., local, unused, nullptr);
          problem.constraints.distribute_local_to_global(local,
                                                         indices,
                                                         data->diagonal);
        }
    ghost_diagonal([&](auto row, auto col, double value) {
      data->diagonal.add(row, col, value);
    });
    if (problem.lumen)
      for (const auto i : problem.inactive_dofs)
        if (problem.owned.is_element(i) && !(i >= nu && i < 2 * nu))
          data->diagonal.add(i, i, 1.);
    robin_detail::assert_valid_boundary_data(invalid, problem.communicator);
    data->diagonal.compress(VectorOperation::add);
    typename AMG::AdditionalData elastic_data, pressure_data;
#ifdef IMMERSX_USE_PETSC_LA
    elastic_data.symmetric_operator = pressure_data.symmetric_operator = true;
#else
    elastic_data.constant_modes.assign(
      dim, std::vector<bool>(problem.owned_blocks[0].n_elements(), false));
    for (unsigned int component = 0; component < dim; ++component)
      {
        const auto selected =
          DoFTools::extract_dofs(problem.dofs,
                                 problem.fe->component_mask(
                                   FEValuesExtractors::Scalar(component)));
        unsigned int j = 0;
        for (const auto i : problem.owned_blocks[0])
          elastic_data.constant_modes[component][j++] = selected.is_element(i);
      }
    elastic_data.higher_order_elements = true;
#endif
    data->elasticity.initialize(data->diagonal.block(0, 0), elastic_data);
    data->total.initialize(data->diagonal.block(2, 2));
    data->fluid.initialize(data->diagonal.block(3, 3), pressure_data);
    return [data,
            weight,
            A      = system.state,
            M      = system.rate,
            max_it = problem.parameters.inner_max_iterations,
            tol    = problem.parameters.inner_relative_tolerance](
             const std::vector<Block *>       &dst,
             const std::vector<const Block *> &src) {
      ReductionControl control(max_it, 0., tol);
      SolverCG<Block>  cg(control);
      auto &u = *dst[0], &v = *dst[1], &total = *dst[2], &p = *dst[3];
      // Lift known problem.displacement increments before solving the
      // homogeneous SPD block.
      auto lift         = *src[1];
      lift              = 0.;
      const auto impose = [&](Block &x, unsigned int k, const Block *rhs) {
        for (const auto i : data->fixed[k])
          x[i] = rhs ? (*rhs)[i] : 0.;
        x.compress(VectorOperation::insert);
      };
      impose(lift, 0, src[1]);
      v = lift;
      v.sadd(weight, -1., *src[0]);
      auto force = *src[1];
      auto work  = force;
      A->block(1, 0).vmult(work, lift);
      A->block(1, 1).vmult_add(work, v);
      force -= work;
      M->block(1, 1).vmult(work, v);
      force.add(-weight, work);
      impose(force, 0, nullptr);
      u = 0.;
      cg.solve(data->diagonal.block(0, 0), u, force, data->elasticity);
      u += lift;
      v = u;
      v.sadd(weight, -1., *src[0]);
      auto volume = *src[2];
      A->block(2, 0).vmult(volume, u);
      A->block(2, 1).vmult_add(volume, v);
      volume -= *src[2];
      data->total.vmult(total, volume);
      impose(total, 2, src[2]);
      auto injection = *src[3];
      p              = 0.;
      impose(p, 3, src[3]);
      auto balance = p;
      A->block(3, 1).vmult(balance, v);
      A->block(3, 3).vmult_add(balance, p);
      injection -= balance;
      M->block(3, 3).vmult(balance, p);
      injection.add(-weight, balance);
      impose(injection, 3, nullptr);
      p = 0.;
      cg.solve(data->diagonal.block(3, 3), p, injection, data->fluid);
      impose(p, 3, src[3]);
    };
  }

  template struct BiotPreconditioner<2>;
  template struct BiotPreconditioner<3>;

  // Correct only the requested free initial fields. CGLS yields a minimum
  // Euclidean correction even when the algebraic constraints are rectangular.
  template <int dim>
  void
  DynamicBiotProblem<dim>::initialize_consistent()
  {
    using Block = ImmersXLA::MPI::Vector;
    Linearization system;
    update_linearization(current_time, system);
    const auto                      &A = *system.state, &M = *system.rate;
    const auto                      &locked = parameters.fixed_initial_fields;
    const std::array<std::string, 4> names  = {
      {"displacement", "velocity", "total_pressure", "pore_pressure"}};
    const auto fixed = [&](unsigned int b) {
      return std::find(locked.begin(), locked.end(), names[b]) != locked.end();
    };
    rates.reinit(state);
    // One-sided differences of the prescribed trace at the initial endpoint.
    // Subsequent rates are determined by the integrator's kinematic equation.
    std::array<AffineConstraints<double>, 3> trace;
    const double h = 1.e-4 * (parameters.final_time - parameters.initial_time);
    AssertThrow(h > 0., ExcMessage("Positive initial interval required."));
    for (unsigned int j = 0; j < 3; ++j)
      make_constraints(current_time + (j + 1) * h, trace[j]);
    unsigned int inconsistent = 0;
    for (const auto &line : constraints.get_lines())
      {
        const auto i = line.index;
        if (!owned.is_element(i) || !line.entries.empty())
          continue;
        const auto   a     = trace[0].get_inhomogeneity(i) - line.inhomogeneity;
        const auto   b     = trace[1].get_inhomogeneity(i) - line.inhomogeneity;
        const auto   d     = trace[2].get_inhomogeneity(i) - line.inhomogeneity;
        const double first = (18 * a - 9 * b + 2 * d) / (6 * h);
        if (i < block_sizes[0])
          {
            if (fixed(1) && std::abs(state.block(1)[i] - first) >
                              1.e-7 * (1. + std::abs(first)))
              inconsistent = 1;
            state.block(1)[i] = first;
            rates.block(1)[i] = (-5 * a + 4 * b - d) / (h * h);
          }
        else if (i >= 2 * block_sizes[0] + block_sizes[2])
          rates(i) = first;
      }
    state.compress(VectorOperation::insert);
    rates.compress(VectorOperation::insert);
    AssertThrow(!Utilities::MPI::max(inconsistent, communicator),
                ExcMessage(
                  "Incompatible fixed initial velocity on a moving boundary."));
    const auto zero_trace = [&](Block &x, unsigned int b) {
      system.field_constraints[b == 1 ? 0 : b].set_zero(x);
    };
    auto free_values = [&](VectorType &x) {
      for (unsigned int b = 0; b < 4; ++b)
        if (fixed(b))
          x.block(b) = 0.;
        else
          zero_trace(x.block(b), b);
    };
    // Where chi vanishes, enforce the differentiated constraint D v = 0 too.
    IndexSet tangent(block_sizes[2]);
    for (const auto i : owned_blocks[2])
      if (A.block(2, 2).diag_element(i) == 0.)
        tangent.add_index(i);
    tangent.compress();
    const bool incompressible =
      Utilities::MPI::sum(tangent.n_elements(), communicator) > 0;
    IndexSet algebraic(block_sizes[3]);
    for (const auto i : owned_blocks[3])
      if (M.block(3, 3).diag_element(i) == 0.)
        algebraic.add_index(i);
    algebraic.compress();
    auto restrict_rows = [&](VectorType &x, Block &hidden) {
      x.block(0) = 0.;
      x.block(1) = 0.;
      for (const auto i : owned_blocks[3])
        if (!algebraic.is_element(i))
          x.block(3)[i] = 0.;
      x.block(3).compress(VectorOperation::insert);
      if (incompressible)
        {
          for (const auto i : owned_blocks[2])
            if (!tangent.is_element(i))
              hidden[i] = 0.;
          hidden.compress(VectorOperation::insert);
        }
    };
    auto defect = system.load;
    auto hidden = state.block(2);
    hidden      = 0.;
    A.vmult(defect, state);
    defect.sadd(-1., 1., system.load);
    if (incompressible)
      {
        A.block(2, 0).vmult(hidden, state.block(1));
        hidden *= -1.;
      }
    restrict_rows(defect, hidden);
    auto gradient = state;
    auto adjoint  = [&]() {
      A.Tvmult(gradient, defect);
      if (incompressible)
        A.block(2, 0).Tvmult_add(gradient.block(1), hidden);
      free_values(gradient);
      return gradient.norm_sqr();
    };
    const double tolerance = 1.e-11 * (1. + system.load.l2_norm());
    if (std::hypot(defect.l2_norm(), hidden.l2_norm()) > tolerance)
      {
        double norm      = adjoint();
        auto   direction = gradient;
        auto   image     = defect;
        auto   extra     = hidden;
        for (unsigned int k = 0; k < 2000 && norm > 0.; ++k)
          {
            A.vmult(image, direction);
            if (incompressible)
              A.block(2, 0).vmult(extra, direction.block(1));
            restrict_rows(image, extra);
            const double denom = image.norm_sqr() + extra.norm_sqr();
            if (denom == 0.)
              break;
            const double step = norm / denom;
            state.add(step, direction);
            defect.add(-step, image);
            hidden.add(-step, extra);
            if (std::hypot(defect.l2_norm(), hidden.l2_norm()) <= tolerance)
              break;
            const double next = adjoint();
            direction.sadd(next / norm, 1., gradient);
            norm = next;
          }
      }
    AssertThrow(
      std::hypot(defect.l2_norm(), hidden.l2_norm()) <= tolerance,
      ExcMessage(
        "Incompatible initial algebraic data or failed projection. Check Fixed initial fields."));
    rates.block(0) = state.block(1);
    A.vmult(defect, state);
    M.vmult_add(defect, rates);
    defect.sadd(-1., 1., system.load);
    for (unsigned int b : {1u, 3u})
      {
        auto &rhs  = defect.block(b);
        auto  mask = [&](Block &x) {
          zero_trace(x, b);
          if (b == 3)
            {
              for (const auto i : algebraic)
                x[i] = 0.;
              x.compress(VectorOperation::insert);
            }
        };
        mask(rhs);
        if (rhs.l2_norm() <= tolerance)
          continue;
        auto mass  = dealii::linear_operator<Block>(M.block(b, b));
        mass.vmult = [&](Block &dst, const Block &src) {
          M.block(b, b).vmult(dst, src);
          mask(dst);
        };
        auto correction = rhs;
        correction      = 0.;
        SolverControl   control(1000, tolerance);
        SolverCG<Block> solver(control);
        solver.solve(mass, correction, rhs, PreconditionIdentity());
        rates.block(b) += correction;
      }
    A.vmult(defect, state);
    M.vmult_add(defect, rates);
    defect -= system.load;
    AssertThrow(defect.l2_norm() <= 5. * tolerance,
                ExcMessage("Inconsistent initial Biot residual."));
    ghosted_state = state;
  }
  // Reassemble the physical rows before boundary replacement to recover
  // reactions and drain fluxes. All integrals are taken on the accepted step.
  template <int dim>
  void
  DynamicBiotProblem<dim>::write_balance(std::ostream     &out,
                                         Linearization    &raw,
                                         double            time,
                                         double            theta,
                                         const VectorType &next,
                                         const VectorType &next_rate) const
  {
    using Block     = ImmersXLA::MPI::Vector;
    const double dt = time - current_time;
    const auto   endpoint =
      [&](double t, const VectorType &y, const VectorType &rate) {
        update_linearization(t, raw, false);
        auto reaction = raw.load;
        raw.state->vmult(reaction, y);
        raw.rate->vmult_add(reaction, rate);
        reaction -= raw.load;
        for (unsigned int b : {1u, 3u})
          {
            auto &values = reaction.block(b);
            for (const auto i : owned_blocks[b])
              if (!raw.field_constraints[b == 1 ? 0 : 3].is_constrained(i))
                values[i] = 0.;
            values.compress(VectorOperation::insert);
          }
        reaction += raw.load;
        return reaction;
      };
    auto       supply   = endpoint(current_time, state, rates);
    const auto previous = raw.state;
    const auto now      = endpoint(time, next, next_rate);
    supply.sadd(1. - theta, theta, now);
    const auto &A = *raw.state, &M = *raw.rate;
    const auto  form = [](const auto &matrix, const Block &x) {
      auto tmp = x;
      matrix.vmult(tmp, x);
      return x * tmp;
    };
    auto mean = next;
    mean.sadd(theta, 1. - theta, state);
    auto increment = next;
    increment -= state;
    const auto kinetic = [&](const auto &y) {
      return .5 * form(M.block(1, 1), y.block(1));
    };
    const auto storage = [&](const auto &y) {
      return .5 * form(M.block(3, 3), y.block(3));
    };
    const auto elastic = [&](const auto &matrix, const auto &y) {
      return .5 * form(matrix.block(1, 0), y.block(0));
    };
    const auto content = [&](const auto &y) {
      auto fluid = y.block(3);
      A.block(3, 1).vmult(fluid, y.block(0));
      M.block(3, 3).vmult_add(fluid, y.block(3));
      return fluid.mean_value() * fluid.size();
    };
    const double work =
      dt * (supply.block(1) * mean.block(1) + supply.block(3) * mean.block(3));
    const double influx =
      dt * supply.block(3).mean_value() * supply.block(3).size();
    const double darcy       = dt * form(A.block(3, 3), mean.block(3));
    const double viscous     = dt * form(A.block(1, 1), mean.block(1));
    double       spring_work = 0.;
    if (previous != raw.state)
      {
        auto change = state.block(0), temp = change;
        A.block(1, 0).vmult(change, state.block(0));
        previous->block(1, 0).vmult(temp, state.block(0));
        change -= temp;
        spring_work = .5 * (change * state.block(0)) +
                      (1. - theta) * (change * increment.block(0));
      }
    VectorType ghost(owned_blocks, relevant_blocks, communicator);
    ghost = next;
    FEValues<dim>       values(mapping(),
                         *fe,
                         *quadrature,
                         update_gradients | update_JxW_values);
    std::vector<double> old_div(quadrature->size()), new_div(old_div),
      div_v(old_div), old_div_v(old_div);
    double bulk = 0., old_bulk = 0., bulk_loss = 0., bulk_numerical = 0.;
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          const auto &m = parameters.material(cell->material_id());
          values.reinit(cell);
          values[displacement].get_function_divergences(ghosted_state, old_div);
          values[displacement].get_function_divergences(ghost, new_div);
          values[velocity].get_function_divergences(ghosted_state, old_div_v);
          values[velocity].get_function_divergences(ghost, div_v);
          for (const auto q : values.quadrature_point_indices())
            {
              const double rate =
                theta * div_v[q] + (1. - theta) * old_div_v[q];
              bulk_loss += dt * values.JxW(q) * m.bulk_viscosity * rate * rate;
              if (m.bulk_compliance > 0.)
                {
                  const double w = .5 * values.JxW(q) / m.bulk_compliance;
                  bulk += w * new_div[q] * new_div[q];
                  old_bulk += w * old_div[q] * old_div[q];
                  bulk_numerical += w * std::pow(new_div[q] - old_div[q], 2);
                }
            }
        }
    for (double *x : {&bulk, &old_bulk, &bulk_loss, &bulk_numerical})
      *x = Utilities::MPI::sum(*x, communicator);
    const double algorithmic =
      (2. * theta - 1.) * (kinetic(increment) + storage(increment) +
                           elastic(A, increment) + bulk_numerical);
    const double energy =
      kinetic(next) + storage(next) + elastic(A, next) + bulk;
    const double initial =
      kinetic(state) + storage(state) + elastic(*previous, state) + old_bulk;
    const double delta      = energy - initial;
    const double mass       = content(next);
    const double mass_error = mass - content(state) - influx;
    // The volume relation is tested in Q_T. For div V outside Q_T the
    // pointwise bulk energy includes a projection error. Report it separately.
    auto coupling = mean.block(1);
    A.block(1, 2).vmult(coupling, mean.block(2));
    A.block(1, 3).vmult_add(coupling, mean.block(3));
    auto fluid = mean.block(3);
    A.block(3, 1).vmult(fluid, mean.block(1));
    const double volume_work =
      dt * (mean.block(1) * coupling + mean.block(3) * fluid);
    const double projection = volume_work - (bulk - old_bulk) - bulk_loss -
                              (2. * theta - 1.) * bulk_numerical;
    const double defect = delta + viscous + bulk_loss + darcy + algorithmic +
                          projection - work - spring_work;
    const double ke = kinetic(next), se = storage(next), ee = elastic(A, next);
    if (Utilities::MPI::this_mpi_process(communicator) == 0)
      {
        out << std::setprecision(16) << time << ',' << ke << ',' << ee << ','
            << bulk << ',' << se << ',' << energy << ',' << viscous << ','
            << bulk_loss << ',' << darcy << ',' << work << ',' << spring_work
            << ',' << algorithmic << ',' << projection << ',' << defect << ','
            << mass << ',' << influx << ',' << mass_error << '\n';
      }
  }
  template <int dim>
  void
  DynamicBiotProblem<dim>::run()
  {
    run_cycles(
      [this]() { initialize_consistent(); },
      [this](unsigned int       steps,
             double             dt,
             const auto        &write_step,
             const std::string &series) {
        TimeIntervalParameters interval("/Time interval/", false);
        interval.initial_time = parameters.initial_time;
        interval.final_time   = parameters.final_time;
        ThetaMethodAdapter<ImmersXLA::MPI::Vector, VectorType> adapter(
          interval, *parameters.fixed_step, communicator);
        const auto handle = adapter.add(*this, "biot");
        auto       y = adapter.make_state(), rate = adapter.make_state();
        initialize_dynamic_biot_adapter_state(adapter, handle, *this, y, rate);
        std::ofstream balances;
        Linearization raw;
        if (parameters.write_balances)
          {
            unsigned int failed = 0;
            if (Utilities::MPI::this_mpi_process(communicator) == 0)
              {
                balances.open(
                  std::filesystem::path(parameters.output_directory) /
                  (series + "_balances.csv"));
                balances
                  << "time,kinetic,elastic_and_springs,bulk,storage,energy,viscous_loss,bulk_loss,darcy_loss,external_work,spring_work,algorithmic_loss,projection_work,energy_defect,fluid_content,net_influx,mass_defect\n";
                failed = balances.fail();
              }
            AssertThrow(!Utilities::MPI::max(failed, communicator),
                        ExcMessage("Cannot open Biot balance table."));
            write_balance(
              balances, raw, current_time, adapter.theta(), y, rate);
          }
        unsigned int iterations = 0;
        for (unsigned int n = 1; n <= steps; ++n)
          {
            const auto   time = n == steps ? parameters.final_time :
                                             parameters.initial_time + n * dt;
            const double step = (n == steps ? time - current_time : dt);
            iterations =
              std::max(iterations,
                       adapter.advance(time,
                                       step,
                                       y,
                                       rate,
                                       parameters.solver_control,
                                       parameters.krylov_basis_size));
            if (parameters.write_balances)
              write_balance(balances, raw, time, adapter.theta(), y, rate);
            accept_state(y, rate, time);
            write_step(n);
          }
        return iterations;
      });
  }
  template class DynamicBiotProblem<2>;
  template class DynamicBiotProblem<3>;
} // namespace ImmersX
