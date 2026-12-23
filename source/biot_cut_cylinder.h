// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef immersx_biot_cut_cylinder_h
#define immersx_biot_cut_cylinder_h

#include <deal.II/base/quadrature_lib.h>

#include <deal.II/dofs/dof_handler.h>

#include <deal.II/fe/fe_interface_values.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace ImmersX::biot_detail
{
  using CylinderCell = dealii::DoFHandler<3>::active_cell_iterator;

  // A null rule denotes an uncut tissue cell. An empty rule denotes a lumen
  // cell. The remaining rules integrate tissue on the Cartesian cut cells.
  inline std::optional<dealii::Quadrature<3>>
  cut_cylinder_volume(const CylinderCell     &cell,
                      const dealii::Point<3> &center,
                      const double            radius,
                      const unsigned int      order)
  {
    using namespace dealii;
    const auto origin = cell->vertex(0);
    const auto extent = cell->vertex(7) - origin;
    for (const auto vertex : cell->vertex_indices())
      for (unsigned int d = 0; d < 3; ++d)
        AssertThrow(
          extent[d] > 0. &&
            std::abs(cell->vertex(vertex)[d] - origin[d] -
                     ((vertex & (1u << d)) ? extent[d] : 0.)) <=
              64. * std::numeric_limits<double>::epsilon() * cell->diameter(),
          ExcMessage("Cylindrical exclusion requires Cartesian cells."));
    const Point<2> lo(origin[1] - center[1], origin[2] - center[2]);
    const Point<2> hi(lo[0] + extent[1], lo[1] + extent[2]);
    double         minimum = 0., maximum = 0.;
    for (unsigned int d = 0; d < 2; ++d)
      {
        if (lo[d] * hi[d] > 0.)
          minimum += std::min(lo[d] * lo[d], hi[d] * hi[d]);
        maximum += std::max(lo[d] * lo[d], hi[d] * hi[d]);
      }
    if (minimum >= radius * radius)
      return std::nullopt;
    if (maximum <= radius * radius)
      return Quadrature<3>();

    const double        pi = numbers::PI;
    std::vector<double> angles{0., .5 * pi, pi, 1.5 * pi, 2. * pi};
    const auto          add_angle = [&](double angle) {
      angles.push_back(angle < 0. ? angle + 2. * pi : angle);
    };
    for (const double y : {lo[0], hi[0]})
      for (const double z : {lo[1], hi[1]})
        add_angle(std::atan2(z, y));
    for (const double y : {lo[0], hi[0]})
      if (std::abs(y) < radius)
        {
          const double t = std::acos(y / radius);
          angles.push_back(t);
          angles.push_back(2. * pi - t);
        }
    for (const double z : {lo[1], hi[1]})
      if (std::abs(z) < radius)
        {
          const double t = std::asin(z / radius);
          add_angle(t);
          add_angle(pi - t);
        }
    std::sort(angles.begin(), angles.end());
    angles.erase(std::unique(angles.begin(), angles.end()), angles.end());

    const QGauss<1>       angular(order), radial(order), axial(order);
    std::vector<Point<3>> points;
    std::vector<double>   weights;
    for (unsigned int interval = 1; interval < angles.size(); ++interval)
      for (unsigned int q = 0; q < angular.size(); ++q)
        {
          const double length = angles[interval] - angles[interval - 1];
          const double angle =
            angles[interval - 1] + length * angular.point(q)[0];
          const double c = std::cos(angle), s = std::sin(angle);
          const double lower = std::max({radius,
                                         std::min(lo[0] / c, hi[0] / c),
                                         std::min(lo[1] / s, hi[1] / s)});
          const double upper = std::min(std::max(lo[0] / c, hi[0] / c),
                                        std::max(lo[1] / s, hi[1] / s));
          if (upper <= lower)
            continue;
          for (unsigned int j = 0; j < radial.size(); ++j)
            {
              const double r = lower + (upper - lower) * radial.point(j)[0];
              const double w = (upper - lower) * radial.weight(j) * r * length *
                               angular.weight(q) / (extent[1] * extent[2]);
              for (unsigned int k = 0; k < axial.size(); ++k)
                {
                  points.emplace_back(axial.point(k)[0],
                                      (r * c - lo[0]) / extent[1],
                                      (r * s - lo[1]) / extent[2]);
                  weights.push_back(w * axial.weight(k));
                }
            }
        }
    return Quadrature<3>(points, weights);
  }

  template <int dim>
  struct NormalDerivativeJumps
  {
    explicit NormalDerivativeJumps(const dealii::FEInterfaceValues<dim> &face,
                                   const unsigned int                    q)
      : first(face.n_current_interface_dofs())
      , second(face.n_current_interface_dofs())
      , components(face.n_current_interface_dofs())
    {
      const auto &element = face.get_fe();
      const auto  normal  = face.get_normal_vectors()[q];
      for (unsigned int i = 0; i < first.size(); ++i)
        {
          const auto indices = face.interface_dof_to_dof_indices(i);
          const auto j = indices[0] == dealii::numbers::invalid_unsigned_int ?
                           indices[1] :
                           indices[0];
          const auto component = element.system_to_component_index(j).first;
          components[i]        = component;
          first[i] = normal * face.jump_in_shape_gradients(i, q, component);
          second[i] =
            normal * (face.jump_in_shape_hessians(i, q, component) * normal);
        }
    }

    std::vector<double>       first, second;
    std::vector<unsigned int> components;
  };
} // namespace ImmersX::biot_detail
#endif
