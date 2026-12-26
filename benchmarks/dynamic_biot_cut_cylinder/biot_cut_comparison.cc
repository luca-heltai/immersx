// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <deal.II/base/function.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>
#include <deal.II/base/symmetric_tensor.h>

#include <deal.II/distributed/shared_tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_interface_values.h>
#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>
#include <deal.II/fe/mapping_q.h>

#include <deal.II/grid/grid_generator.h>
#include <deal.II/grid/grid_tools.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/sparse_direct.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/trilinos_precondition.h>
#include <deal.II/lac/trilinos_sparse_matrix.h>

#include <deal.II/numerics/vector_tools.h>

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <queue>

using namespace dealii;

namespace
{
  constexpr int    dim            = 3;
  constexpr double inner_radius   = .36;
  constexpr double outer_radius   = 1.;
  constexpr double chi            = .01;
  constexpr double shear          = 1.;
  constexpr double viscosity      = .2;
  constexpr double bulk_viscosity = .4;
  constexpr double alpha          = .8;
  constexpr double storage        = .1;
  const auto       identity       = unit_symmetric_tensor<dim>();
  using Dofs                      = DoFHandler<dim>;
  using Index                     = types::global_dof_index;
  using LV                        = TrilinosWrappers::MPI::Vector;
  using Cell                      = Dofs::active_cell_iterator;

  const FEValuesExtractors::Vector displacement(0), velocity(dim);
  const FEValuesExtractors::Scalar total(2 * dim), pore(2 * dim + 1);

  struct Exact
  {
    explicit Exact(const Point<dim> &x)
    {
      if (std::getenv("BIOT_AFFINE"))
        {
          u[0]         = .03 * x[0];
          u[1]         = -.02 * x[1];
          strain[0][0] = .03;
          strain[1][1] = -.02;
          pressure     = .3 + .1 * (x[0] + 2. * x[1]);
          total_pressure =
            alpha * pressure - (1. / chi + bulk_viscosity) * trace(strain);
          stress = 2. * (shear + viscosity) * deviator(strain) -
                   total_pressure * identity;
          Tensor<1, dim> grad_pressure;
          grad_pressure[0] = .1;
          grad_pressure[1] = .2;
          body             = u + alpha * grad_pressure;
          flux             = mobility() * grad_pressure;
          source           = storage * pressure + alpha * trace(strain);
          return;
        }
      u[0]         = .03 * x[0] * x[0] * x[0];
      u[1]         = .03 * x[1] * x[1] * x[1];
      strain[0][0] = .09 * x[0] * x[0];
      strain[1][1] = .09 * x[1] * x[1];
      pressure     = .3 + .1 * (x[0] * x[0] + 2. * x[1] * x[1]);
      total_pressure =
        alpha * pressure - (1. / chi + bulk_viscosity) * trace(strain);
      Tensor<1, dim> grad_pressure, grad_div;
      grad_pressure[0] = .2 * x[0];
      grad_pressure[1] = .4 * x[1];
      grad_div[0]      = .18 * x[0];
      grad_div[1]      = .18 * x[1];
      stress =
        2. * (shear + viscosity) * deviator(strain) - total_pressure * identity;
      body =
        u + alpha * grad_pressure -
        (1. / chi + bulk_viscosity + 4. / 3. * (shear + viscosity)) * grad_div;
      flux   = mobility() * grad_pressure;
      source = storage * pressure + alpha * trace(strain) - .22;
    }

    static SymmetricTensor<2, dim>
    mobility()
    {
      SymmetricTensor<2, dim> result;
      result[0][0] = .7;
      result[1][1] = .2;
      result[2][2] = .3;
      return result;
    }

    Tensor<1, dim>          u, body, flux;
    SymmetricTensor<2, dim> strain, stress;
    double                  pressure, total_pressure, source;
  };

  struct Shape
  {
    Tensor<1, dim>          u, v, grad_p;
    SymmetricTensor<2, dim> dev_u, dev_v;
    double                  div_u, div_v, p_total, p;
  };

  struct Volume
  {
    double measure  = 0.;
    bool   interior = false;
  };

  struct CylinderQuadrature
  {
    Quadrature<dim>             volume, wall;
    std::vector<double>         wall_weights;
    std::vector<Tensor<1, dim>> normals;
  };

  CylinderQuadrature
  intersect_cylinder(const Cell &cell, const Quadrature<1> &gauss)
  {
    const auto lo    = cell->vertex(0);
    const auto hi    = cell->vertex(7);
    const auto size  = hi - lo;
    const auto local = [&](double x, double y, double z) {
      return Point<dim>((x - lo[0]) / size[0], (y - lo[1]) / size[1], z);
    };
    const double        pi = numbers::PI;
    std::vector<double> angles{0., .5 * pi, pi, 1.5 * pi, 2. * pi};
    const auto          add_angle = [&](double angle) {
      angles.push_back(angle < 0. ? angle + 2. * pi : angle);
    };
    for (const double x : {lo[0], hi[0]})
      for (const double y : {lo[1], hi[1]})
        add_angle(std::atan2(y, x));
    for (const double radius : {inner_radius, outer_radius})
      {
        for (const double x : {lo[0], hi[0]})
          if (std::abs(x) < radius)
            {
              const double angle = std::acos(x / radius);
              angles.push_back(angle);
              angles.push_back(2. * pi - angle);
            }
        for (const double y : {lo[1], hi[1]})
          if (std::abs(y) < radius)
            {
              const double angle = std::asin(y / radius);
              add_angle(angle);
              add_angle(pi - angle);
            }
      }
    std::sort(angles.begin(), angles.end());
    angles.erase(std::unique(angles.begin(), angles.end()), angles.end());

    std::vector<Point<dim>>     volume_points, wall_points;
    std::vector<double>         volume_weights, wall_weights;
    std::vector<Tensor<1, dim>> normals;
    const QGauss<1>             radial(5), axial_rule(3);
    for (unsigned int i = 1; i < angles.size(); ++i)
      for (unsigned int q = 0; q < gauss.size(); ++q)
        {
          const double span  = angles[i] - angles[i - 1];
          const double angle = angles[i - 1] + span * gauss.point(q)[0];
          const double a = std::cos(angle), b = std::sin(angle);
          const double angle_weight = span * gauss.weight(q);
          const double lower_x      = std::min(lo[0] / a, hi[0] / a);
          const double upper_x      = std::max(lo[0] / a, hi[0] / a);
          const double lower_y      = std::min(lo[1] / b, hi[1] / b);
          const double upper_y      = std::max(lo[1] / b, hi[1] / b);
          const double lower_r = std::max({inner_radius, lower_x, lower_y});
          const double upper_r = std::min({outer_radius, upper_x, upper_y});
          if (upper_r <= lower_r)
            continue;
          for (unsigned int z = 0; z < axial_rule.size(); ++z)
            {
              const double axial  = axial_rule.point(z)[0];
              const double weight = angle_weight * axial_rule.weight(z);
              for (unsigned int r = 0; r < radial.size(); ++r)
                {
                  const double radius =
                    lower_r + (upper_r - lower_r) * radial.point(r)[0];
                  volume_points.push_back(local(radius * a, radius * b, axial));
                  volume_weights.push_back(weight * (upper_r - lower_r) *
                                           radial.weight(r) * radius /
                                           (size[0] * size[1]));
                }
              for (const double radius : {inner_radius, outer_radius})
                if (radius > lower_x && radius < upper_x && radius > lower_y &&
                    radius < upper_y)
                  {
                    const double orientation =
                      radius == inner_radius ? -1. : 1.;
                    Tensor<1, dim> normal;
                    normal[0] = orientation * a;
                    normal[1] = orientation * b;
                    normals.push_back(normal);
                    wall_points.push_back(local(radius * a, radius * b, axial));
                    wall_weights.push_back(weight * size[2] * radius);
                  }
            }
        }
    return {Quadrature<dim>(volume_points, volume_weights),
            Quadrature<dim>(wall_points),
            std::move(wall_weights),
            std::move(normals)};
  }

  void
  assemble_volume(const FEValuesBase<dim> &values,
                  FullMatrix<double>      &matrix,
                  Vector<double>          &rhs)
  {
    std::vector<Shape> shape(values.dofs_per_cell);
    const auto         mobility = Exact::mobility();
    for (const auto q : values.quadrature_point_indices())
      {
        const Exact  exact(values.quadrature_point(q));
        const double weight = values.JxW(q);
        for (const auto i : values.dof_indices())
          {
            const auto grad_u = values[displacement].symmetric_gradient(i, q);
            const auto grad_v = values[velocity].symmetric_gradient(i, q);
            shape[i]          = {values[displacement].value(i, q),
                                 values[velocity].value(i, q),
                                 values[pore].gradient(i, q),
                                 deviator(grad_u),
                                 deviator(grad_v),
                                 trace(grad_u),
                                 trace(grad_v),
                                 values[total].value(i, q),
                                 values[pore].value(i, q)};
          }
        for (const auto i : values.dof_indices())
          {
            const auto &test = shape[i];
            rhs(i) += weight * (test.v * exact.body + test.p * exact.source);
            for (const auto j : values.dof_indices())
              {
                const auto &trial = shape[j];
                matrix(i, j) +=
                  weight *
                  (test.u * (trial.u - trial.v) + test.v * trial.v +
                   2. * (test.dev_v *
                         (shear * trial.dev_u + viscosity * trial.dev_v)) -
                   test.div_v * trial.p_total -
                   test.p_total *
                     (trial.div_u + chi * (trial.p_total - alpha * trial.p +
                                           bulk_viscosity * trial.div_v)) +
                   test.p * (storage * trial.p + alpha * trial.div_v) +
                   test.grad_p * (mobility * trial.grad_p));
              }
          }
      }
  }

  void
  natural(const FEValuesBase<dim> &values,
          const unsigned int       q,
          const Tensor<1, dim>    &normal,
          const double             weight,
          Vector<double>          &rhs)
  {
    const Exact exact(values.quadrature_point(q));
    for (const auto i : values.dof_indices())
      rhs(i) +=
        weight * (values[velocity].value(i, q) * (exact.stress * normal) +
                  values[pore].value(i, q) * (exact.flux * normal));
  }

  // The cut geometry and exact fields are invariant along the axis. Collapsing
  // a volume rule onto a flat end cap preserves its cross-sectional weights.
  void
  cap_load(const Cell              &cell,
           const FEValuesBase<dim> &values,
           const Mapping<dim>      &mapping,
           Vector<double>          &rhs)
  {
    for (const auto f : cell->face_indices())
      if (cell->face(f)->at_boundary())
        {
          const double z = cell->face(f)->center()[2];
          if (z != 0. && z != 1.)
            continue;
          Tensor<1, dim> normal;
          normal[2] = z == 0. ? -1. : 1.;
          std::vector<Point<dim>> unit_points;
          std::vector<double>     weights;
          for (const auto q : values.quadrature_point_indices())
            {
              auto point = values.quadrature_point(q);
              point[2]   = z;
              unit_points.push_back(
                mapping.transform_real_to_unit_cell(cell, point));
              weights.push_back(values.JxW(q) /
                                (cell->vertex(4)[2] - cell->vertex(0)[2]));
            }
          const Quadrature<dim> cap(unit_points, weights);
          FEValues<dim>         cap_values(mapping,
                                   cell->get_fe(),
                                   cap,
                                   update_values | update_quadrature_points);
          cap_values.reinit(cell);
          for (const auto q : cap_values.quadrature_point_indices())
            natural(cap_values, q, normal, weights[q], rhs);
        }
  }

  void
  assemble_ghost_penalty(const FEInterfaceValues<dim> &face,
                         const FESystem<dim>          &element,
                         const double                  h,
                         const double                  penalty,
                         FullMatrix<double>           &matrix)
  {
    const auto n = face.n_current_interface_dofs();
    matrix.reinit(n, n);
    std::vector<unsigned int> components(n);
    std::vector<double>       first_jump(n), second_jump(n);
    for (unsigned int i = 0; i < n; ++i)
      {
        const auto indices = face.interface_dof_to_dof_indices(i);
        const auto index =
          indices[0] == numbers::invalid_unsigned_int ? indices[1] : indices[0];
        components[i] = element.system_to_component_index(index).first;
      }
    for (const auto q : face.quadrature_point_indices())
      {
        const auto normal = face.get_normal_vectors()[q];
        for (unsigned int i = 0; i < n; ++i)
          {
            first_jump[i] =
              normal * face.jump_in_shape_gradients(i, q, components[i]);
            second_jump[i] =
              normal *
              (face.jump_in_shape_hessians(i, q, components[i]) * normal);
          }
        for (unsigned int i = 0; i < n; ++i)
          for (unsigned int j = 0; j < n; ++j)
            {
              const auto row = components[i], col = components[j];
              double     scale = 0.;
              if (row < dim && col == row)
                scale = h * h;
              else if (row < dim && col == row + dim)
                scale = -h * h;
              else if (row >= dim && row < 2 * dim && col == row - dim)
                scale = 2. * shear;
              else if (row >= dim && row < 2 * dim && col == row)
                scale = 2. * viscosity + h * h;
              else if (row == 2 * dim && col == row)
                scale = -chi * h * h;
              else if (row == 2 * dim + 1 && col == row)
                scale = .7 + storage * h * h;
              if (scale != 0.)
                matrix(i, j) += penalty * face.JxW(q) * scale *
                                (h * first_jump[i] * first_jump[j] +
                                 h * h * h * second_jump[i] * second_jump[j]);
            }
      }
  }

  AffineConstraints<double>
  make_constraints(const Dofs                &dofs,
                   const Mapping<dim>        &mapping,
                   const std::vector<Volume> &volumes,
                   const bool                 aggregate)
  {
    AffineConstraints<double> constraints;
    const auto               &element = dofs.get_fe();
    std::vector<Cell>         active_support(dofs.n_dofs(), dofs.end());
    std::vector<Point<dim>>   support(dofs.n_dofs());
    std::vector<unsigned int> components(dofs.n_dofs());
    std::vector<bool>         interior_support(dofs.n_dofs(), false);
    std::vector<Index>        indices(element.n_dofs_per_cell());

    // A multi-source graph search finds the nearest interior cell by face
    // distance. Every rank sees the same graph in this small benchmark.
    std::vector<Cell> roots(volumes.size(), dofs.end());
    std::queue<Cell>  queue;
    for (const auto &cell : dofs.active_cell_iterators())
      {
        const auto &volume = volumes[cell->active_cell_index()];
        if (volume.measure == 0.)
          continue;
        if (volume.interior)
          {
            roots[cell->active_cell_index()] = cell;
            queue.push(cell);
          }
        cell->get_dof_indices(indices);
        for (unsigned int i = 0; i < indices.size(); ++i)
          {
            const auto index      = indices[i];
            active_support[index] = cell;
            interior_support[index] =
              interior_support[index] || volume.interior;
            components[index] = element.system_to_component_index(i).first;
            support[index]    = mapping.transform_unit_to_real_cell(
              cell, element.unit_support_point(i));
          }
      }
    if (aggregate)
      while (!queue.empty())
        {
          const auto cell = queue.front();
          queue.pop();
          for (const auto face : cell->face_indices())
            if (!cell->at_boundary(face))
              {
                const auto neighbor = cell->neighbor(face);
                const auto n        = neighbor->active_cell_index();
                if (volumes[n].measure > 0. && roots[n] == dofs.end())
                  {
                    roots[n] = roots[cell->active_cell_index()];
                    queue.push(neighbor);
                  }
              }
        }

    for (Index i = 0; i < dofs.n_dofs(); ++i)
      if (active_support[i] == dofs.end())
        constraints.constrain_dof_to_zero(i);
      else if (aggregate && !interior_support[i])
        {
          const auto root = roots[active_support[i]->active_cell_index()];
          AssertThrow(root != dofs.end(),
                      ExcMessage("Active component has no interior cell."));
          const auto point =
            mapping.transform_real_to_unit_cell(root, support[i]);
          root->get_dof_indices(indices);
          constraints.add_line(i);
          for (unsigned int j = 0; j < indices.size(); ++j)
            if (element.system_to_component_index(j).first == components[i])
              constraints.add_entry(i,
                                    indices[j],
                                    element.shape_value(j, point));
        }
    constraints.close();
    return constraints;
  }

  void
  run(const std::string &method,
      const unsigned int cells,
      const double       shift,
      const double       penalty,
      const MPI_Comm     comm)
  {
    const bool fitted    = method == "fitted";
    const bool ghost     = method == "ghost";
    const bool aggregate = method == "aggregate";
    AssertThrow(fitted || ghost || aggregate,
                ExcMessage("Unknown benchmark method."));

    parallel::shared::Triangulation<dim> mesh(comm);
    if (fitted)
      GridGenerator::cylinder_shell(
        mesh, 1., inner_radius, outer_radius, 4 * cells, cells / 2, true);
    else
      GridGenerator::subdivided_hyper_rectangle(
        mesh,
        {cells, cells, cells / 2},
        Point<dim>(-1.08 + shift, -1.08 + shift, 0.),
        Point<dim>(1.08 + shift, 1.08 + shift, 1.));
    MappingQ<dim> mapping(fitted ? 3 : 1);
    FESystem<dim> element(FE_Q<dim>(2), 2 * dim, FE_Q<dim>(1), 2);
    Dofs          dofs(mesh);
    dofs.distribute_dofs(element);
    const QGauss<dim>     quadrature(4);
    const QGauss<dim - 1> face_quadrature(4);
    const auto            updates = update_values | update_gradients |
                         update_quadrature_points | update_JxW_values;
    FEValues<dim>          values(mapping, element, quadrature, updates);
    FEFaceValues<dim>      boundary(mapping,
                               element,
                               face_quadrature,
                               updates | update_normal_vectors);
    FEInterfaceValues<dim> face(mapping,
                                element,
                                face_quadrature,
                                update_gradients | update_hessians |
                                  update_JxW_values | update_normal_vectors);
    const QGauss<1>        cylinder_rule(6);
    std::vector<CylinderQuadrature> cut_quadratures(mesh.n_active_cells());
    std::vector<Volume>             volumes(mesh.n_active_cells());
    double                          minimum_fraction = 1.;
    for (const auto &cell : dofs.active_cell_iterators())
      {
        const auto index  = cell->active_cell_index();
        auto      &volume = volumes[index];
        if (fitted)
          {
            volume = {cell->measure(), true};
            continue;
          }
        const auto lo = cell->vertex(0), hi = cell->vertex(7);
        double     min_radius_squared = 0., max_radius_squared = 0.;
        for (unsigned int d = 0; d < 2; ++d)
          {
            if (lo[d] * hi[d] > 0.)
              min_radius_squared += std::min(lo[d] * lo[d], hi[d] * hi[d]);
            max_radius_squared += std::max(lo[d] * lo[d], hi[d] * hi[d]);
          }
        if (min_radius_squared >= outer_radius * outer_radius ||
            max_radius_squared <= inner_radius * inner_radius)
          continue;
        if (min_radius_squared >= inner_radius * inner_radius &&
            max_radius_squared <= outer_radius * outer_radius)
          {
            volume = {cell->measure(), true};
            continue;
          }
        auto &cut = cut_quadratures[index];
        cut       = intersect_cylinder(cell, cylinder_rule);
        for (const auto weight : cut.volume.get_weights())
          volume.measure += weight * cell->measure();
        if (volume.measure > 0.)
          minimum_fraction =
            std::min(minimum_fraction, volume.measure / cell->measure());
      }
    const auto constraints =
      make_constraints(dofs, mapping, volumes, aggregate);
    const auto touches_cut = [&](const Cell &cell, const unsigned int f) {
      if (!ghost || cell->at_boundary(f) ||
          cell->active_cell_index() >= cell->neighbor(f)->active_cell_index())
        return false;
      const auto &left  = volumes[cell->active_cell_index()];
      const auto &right = volumes[cell->neighbor(f)->active_cell_index()];
      return left.measure > 0. && right.measure > 0. &&
             (!left.interior || !right.interior);
    };
    DynamicSparsityPattern pattern(complete_index_set(dofs.n_dofs()));
    DoFTools::make_sparsity_pattern(dofs, pattern, constraints, false);
    if (ghost)
      for (const auto &cell : dofs.active_cell_iterators())
        for (const auto f : cell->face_indices())
          if (touches_cut(cell, f))
            {
              face.reinit(cell,
                          f,
                          numbers::invalid_unsigned_int,
                          cell->neighbor(f),
                          cell->neighbor_of_neighbor(f),
                          numbers::invalid_unsigned_int);
              constraints.add_entries_local_to_global(
                face.get_interface_dof_indices(), pattern, false);
            }
    const auto &owned = dofs.locally_owned_dofs();
    SparsityTools::distribute_sparsity_pattern(
      pattern, owned, comm, complete_index_set(dofs.n_dofs()));
    TrilinosWrappers::SparseMatrix matrix;
    matrix.reinit(owned, owned, pattern, comm);
    LV                 rhs(owned, comm), solution(owned, comm);
    const auto         n = element.n_dofs_per_cell();
    FullMatrix<double> local(n, n), penalty_matrix;
    Vector<double>     local_rhs(n);
    std::vector<Index> indices(n);
    const double       assembly_start = MPI_Wtime();
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned() &&
          volumes[cell->active_cell_index()].measure > 0.)
        {
          local     = 0.;
          local_rhs = 0.;
          if (fitted)
            {
              values.reinit(cell);
              assemble_volume(values, local, local_rhs);
              for (const auto f : cell->face_indices())
                if (cell->at_boundary(f))
                  {
                    boundary.reinit(cell, f);
                    for (const auto q : boundary.quadrature_point_indices())
                      natural(boundary,
                              q,
                              boundary.normal_vector(q),
                              boundary.JxW(q),
                              local_rhs);
                  }
            }
          else
            {
              const auto             index = cell->active_cell_index();
              const auto            &cut   = cut_quadratures[index];
              const Quadrature<dim> &volume_rule =
                volumes[index].interior ?
                  static_cast<const Quadrature<dim> &>(quadrature) :
                  cut.volume;
              FEValues<dim> inside(mapping, element, volume_rule, updates);
              inside.reinit(cell);
              assemble_volume(inside, local, local_rhs);
              cap_load(cell, inside, mapping, local_rhs);
              if (cut.wall.size() != 0)
                {
                  FEValues<dim> surface(mapping, element, cut.wall, updates);
                  surface.reinit(cell);
                  for (const auto q : surface.quadrature_point_indices())
                    natural(surface,
                            q,
                            cut.normals[q],
                            cut.wall_weights[q],
                            local_rhs);
                }
            }
          cell->get_dof_indices(indices);
          constraints.distribute_local_to_global(
            local, local_rhs, indices, matrix, rhs);
          for (const auto f : cell->face_indices())
            if (touches_cut(cell, f))
              {
                face.reinit(cell,
                            f,
                            numbers::invalid_unsigned_int,
                            cell->neighbor(f),
                            cell->neighbor_of_neighbor(f),
                            numbers::invalid_unsigned_int);
                assemble_ghost_penalty(
                  face, element, 2.16 / cells, penalty, penalty_matrix);
                constraints.distribute_local_to_global(
                  penalty_matrix, face.get_interface_dof_indices(), matrix);
              }
        }
    matrix.compress(VectorOperation::add);
    rhs.compress(VectorOperation::add);
    for (const auto i : owned)
      if (constraints.is_constrained(i))
        matrix.set(i, i, 1.);
    matrix.compress(VectorOperation::insert);
    const double assembly_time =
      Utilities::MPI::max(MPI_Wtime() - assembly_start, comm);

    double local_volume = 0.;
    LV     interpolation(owned, comm);
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned())
        {
          local_volume += volumes[cell->active_cell_index()].measure;
          cell->get_dof_indices(indices);
          for (unsigned int j = 0; j < indices.size(); ++j)
            if (owned.is_element(indices[j]) &&
                !constraints.is_constrained(indices[j]))
              {
                const auto  c = element.system_to_component_index(j).first;
                const Exact exact(mapping.transform_unit_to_real_cell(
                  cell, element.unit_support_point(j)));
                interpolation[indices[j]] = c < 6  ? exact.u[c % 3] :
                                            c == 6 ? exact.total_pressure :
                                                     exact.pressure;
              }
        }
    interpolation.compress(VectorOperation::insert);
    LV manufactured(owned, comm);
    matrix.vmult(manufactured, interpolation);
    manufactured -= rhs;
    const auto volume              = Utilities::MPI::sum(local_volume, comm);
    const auto manufactured_defect = manufactured.l2_norm();
    if (Utilities::MPI::this_mpi_process(comm) == 0)
      std::cout << "WITNESS " << volume << ' ' << manufactured_defect << '\n';
    const double      solve_start = MPI_Wtime();
    SparseDirectMUMPS direct({}, comm);
    direct.initialize(matrix);
    direct.vmult(solution, rhs);
    const double solve_time =
      Utilities::MPI::max(MPI_Wtime() - solve_start, comm);
    LV residual(owned, comm);
    matrix.vmult(residual, solution);
    residual -= rhs;
    const double relative_residual = residual.l2_norm() / rhs.l2_norm();
    AssertThrow(relative_residual < 1.e-8,
                ExcMessage("Direct solve residual is too large."));

    // Estimate ||A^{-1}||_infinity by estimating ||A^{-T}||_1.
    LV probe(owned, comm), image(owned, comm), sign(owned, comm),
      dual(owned, comm);
    probe                        = 1. / dofs.n_dofs();
    double inverse_norm_estimate = 0.;
    Index  last                  = numbers::invalid_dof_index;
    for (unsigned int k = 0; k < 6; ++k)
      {
        direct.Tvmult(image, probe);
        inverse_norm_estimate =
          std::max(inverse_norm_estimate, image.l1_norm());
        for (const auto i : owned)
          sign[i] = image[i] < 0. ? -1. : 1.;
        sign.compress(VectorOperation::insert);
        direct.vmult(dual, sign);
        const double maximum     = dual.linfty_norm();
        Index        local_index = numbers::invalid_dof_index;
        for (const auto i : owned)
          if (std::abs(dual[i]) == maximum)
            local_index = std::min(local_index, i);
        const auto index = Utilities::MPI::min(local_index, comm);
        if (index == last)
          break;
        probe = 0.;
        if (owned.is_element(index))
          probe[index] = 1.;
        probe.compress(VectorOperation::insert);
        last = index;
      }
    const double condition_estimate =
      matrix.linfty_norm() * inverse_norm_estimate;
    constraints.distribute(solution);
    LV ghosted(owned, complete_index_set(dofs.n_dofs()), comm);
    ghosted                   = solution;
    double displacement_error = 0., velocity_error = 0., total_error = 0.,
           pressure_error = 0.;
    const auto error      = [&](const FEValuesBase<dim> &fe_values) {
      const auto                  count = fe_values.n_quadrature_points;
      std::vector<Tensor<1, dim>> u(count), v(count);
      std::vector<double>         pt(count), p(count);
      fe_values[displacement].get_function_values(ghosted, u);
      fe_values[velocity].get_function_values(ghosted, v);
      fe_values[total].get_function_values(ghosted, pt);
      fe_values[pore].get_function_values(ghosted, p);
      for (const auto q : fe_values.quadrature_point_indices())
        {
          const Exact  exact(fe_values.quadrature_point(q));
          const double weight = fe_values.JxW(q);
          displacement_error += weight * (u[q] - exact.u).norm_square();
          velocity_error += weight * (v[q] - exact.u).norm_square();
          total_error +=
            weight * Utilities::fixed_power<2>(pt[q] - exact.total_pressure);
          pressure_error +=
            weight * Utilities::fixed_power<2>(p[q] - exact.pressure);
        }
    };
    for (const auto &cell : dofs.active_cell_iterators())
      if (cell->is_locally_owned() &&
          volumes[cell->active_cell_index()].measure > 0.)
        {
          if (fitted)
            {
              values.reinit(cell);
              error(values);
            }
          else
            {
              const auto             index = cell->active_cell_index();
              const Quadrature<dim> &rule =
                volumes[index].interior ?
                  static_cast<const Quadrature<dim> &>(quadrature) :
                  cut_quadratures[index].volume;
              FEValues<dim> inside(mapping, element, rule, updates);
              inside.reinit(cell);
              error(inside);
            }
        }
    const double eu  = std::sqrt(Utilities::MPI::sum(displacement_error, comm));
    const double ev  = std::sqrt(Utilities::MPI::sum(velocity_error, comm));
    const double ept = std::sqrt(Utilities::MPI::sum(total_error, comm));
    const double ep  = std::sqrt(Utilities::MPI::sum(pressure_error, comm));
    if (Utilities::MPI::this_mpi_process(comm) == 0)
      std::cout << std::setprecision(10) << "RESULT," << method << ',' << cells
                << ',' << shift << ',' << penalty << ','
                << Utilities::MPI::n_mpi_processes(comm) << ','
                << dofs.n_dofs() - constraints.n_constraints() << ','
                << minimum_fraction << ',' << eu << ',' << ev << ',' << ept
                << ',' << ep << ',' << relative_residual << ','
                << condition_estimate << ',' << assembly_time << ','
                << solve_time << std::endl;
  }
} // namespace

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi(argc, argv, 1);
  AssertThrow(
    argc == 5,
    ExcMessage(
      "Usage: biot_cut_comparison fitted|ghost|aggregate cells shift penalty"));
  run(argv[1],
      std::stoul(argv[2]),
      std::stod(argv[3]),
      std::stod(argv[4]),
      MPI_COMM_WORLD);
}
