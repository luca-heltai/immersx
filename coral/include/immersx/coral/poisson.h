// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_poisson_h
#define immersx_coral_poisson_h

#include <immersx/coral/spaces.h>
#include <immersx/physics/poisson.h>

namespace ImmersX::Coral
{
  template <int dim, int spacedim>
  inline std::string
  poisson_parameters_name()
  {
    return "ImmersX::PoissonParameters<" + dimensions(dim, spacedim) + ">";
  }

  template <int dim, int spacedim>
  inline std::string
  poisson_name()
  {
    return "ImmersX::Poisson<" + dimensions(dim, spacedim) + ">";
  }

  template <int dim, int spacedim>
  double
  poisson_solution_l2_norm(const ImmersX::PoissonSolver<dim, spacedim> &problem)
  {
    return problem.solution_l2_norm();
  }

  template <int dim, int spacedim>
  bool
  poisson_solution_is_finite(
    const ImmersX::PoissonSolver<dim, spacedim> &problem)
  {
    return problem.solution_is_finite();
  }

  template <int dim, int spacedim>
  void
  register_poisson_types()
  {
    using Parameters = ImmersX::PoissonParameters<dim, spacedim>;
    using Problem    = ImmersX::PoissonSolver<dim, spacedim>;

    const auto name = poisson_name<dim, spacedim>();
    register_parameter_type<Parameters>(
      poisson_parameters_name<dim, spacedim>());

    coral::register_constructor<Problem, const Parameters &>(name).input(
      "parameters");

    using Space = ImmersX::FiniteElementSpaceView<dim, spacedim>;
    register_finite_element_space_type<dim, spacedim>();
    coral::register_function(
      name + "::space",
      std::function<Space(const Problem &)>([](const Problem &problem) {
        return ImmersX::finite_element_space_view(problem);
      }))
      .input("problem")
      .metadata(finite_element_space_metadata("Poisson", dim, spacedim));
    coral::register_method(name + "::make_grid", &Problem::make_grid)
      .receiver("problem");
    coral::register_method(name + "::setup_fe", &Problem::setup_fe)
      .receiver("problem");
    coral::register_method(name + "::setup_system", &Problem::setup_system)
      .receiver("problem");
    coral::register_method(name + "::assemble_system",
                           &Problem::assemble_system)
      .receiver("problem");
    coral::register_method(name + "::solve", &Problem::solve)
      .receiver("problem");
    coral::register_method(name + "::output_results",
                           static_cast<void (Problem::*)() const>(
                             &Problem::output_results))
      .receiver("problem");
    coral::register_function(name + "::solution_l2_norm",
                             std::function<double(const Problem &)>(
                               &poisson_solution_l2_norm<dim, spacedim>))
      .input("problem");
    coral::register_function(name + "::solution_is_finite",
                             std::function<bool(const Problem &)>(
                               &poisson_solution_is_finite<dim, spacedim>))
      .input("problem");
  }
} // namespace ImmersX::Coral

#endif // immersx_coral_poisson_h
