// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_elasticity_h
#define immersx_coral_elasticity_h

#include <immersx/coral/spaces.h>
#include <immersx/physics/elastic_static.h>
#include <immersx/physics/elastodynamics.h>

namespace ImmersX::Coral
{
  template <int dim, int spacedim>
  void
  write_elastic_static_output(
    ImmersX::ElasticStaticProblem<dim, spacedim> &problem)
  {
    problem.output_results(0);
  }

  template <int dim, int spacedim>
  bool
  elastodynamics_state_is_finite(
    const ImmersX::ElastodynamicsSolver<dim, spacedim> &problem)
  {
    return problem.state_is_finite();
  }

  template <int dim, int spacedim>
  double
  elastodynamics_current_time(
    const ImmersX::ElastodynamicsSolver<dim, spacedim> &problem)
  {
    return problem.current_time();
  }

  template <int dim, int spacedim>
  void
  write_elastodynamics_output(
    ImmersX::ElastodynamicsSolver<dim, spacedim> &problem)
  {
    problem.output_results();
  }

  template <int dim, int spacedim>
  void
  register_elastic_static_types()
  {
    using Parameters = ImmersX::ElasticStaticParameters<dim, spacedim>;
    using Problem    = ImmersX::ElasticStaticProblem<dim, spacedim>;
    const auto name =
      "ImmersX::ElasticStatic<" + dimensions(dim, spacedim) + ">";

    register_parameter_type<Parameters>("ImmersX::ElasticStaticParameters<" +
                                        dimensions(dim, spacedim) + ">");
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
      .metadata(finite_element_space_metadata("Elastic static", dim, spacedim));
    coral::register_method(name + "::setup", &Problem::setup)
      .receiver("problem");
    coral::register_method(name + "::solve", &Problem::solve)
      .receiver("problem");
    coral::register_method(name + "::run", &Problem::run).receiver("problem");
    coral::register_function(name + "::output_results",
                             std::function<void(Problem &)>(
                               &write_elastic_static_output<dim, spacedim>))
      .input("problem");
  }

  template <int dim, int spacedim>
  void
  register_elastodynamics_types()
  {
    using Parameters = ImmersX::ElastodynamicsParameters<dim, spacedim>;
    using Problem    = ImmersX::ElastodynamicsSolver<dim, spacedim>;
    const auto name =
      "ImmersX::Elastodynamics<" + dimensions(dim, spacedim) + ">";

    register_parameter_type<Parameters>("ImmersX::ElastodynamicsParameters<" +
                                        dimensions(dim, spacedim) + ">");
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
      .metadata(finite_element_space_metadata("Elastodynamics", dim, spacedim));
    coral::register_method(name + "::make_grid",
                           static_cast<void (Problem::*)()>(
                             &Problem::make_grid))
      .receiver("problem");
    coral::register_method(name + "::setup_fe", &Problem::setup_fe)
      .receiver("problem");
    coral::register_method(name + "::setup_system",
                           static_cast<void (Problem::*)()>(
                             &Problem::setup_system))
      .receiver("problem");
    coral::register_method(name + "::assemble_operators",
                           &Problem::assemble_operators)
      .receiver("problem");
    coral::register_method(name + "::set_initial_conditions",
                           &Problem::set_initial_conditions)
      .receiver("problem");
    coral::register_method(name + "::advance_one_timestep",
                           static_cast<void (Problem::*)()>(
                             &Problem::advance_one_timestep))
      .receiver("problem");
    coral::register_method(name + "::solve",
                           static_cast<void (Problem::*)()>(&Problem::solve))
      .receiver("problem");
    coral::register_method(name + "::run", &Problem::run).receiver("problem");
    coral::register_function(name + "::output_results",
                             std::function<void(Problem &)>(
                               &write_elastodynamics_output<dim, spacedim>))
      .input("problem");
    coral::register_function(name + "::state_is_finite",
                             std::function<bool(const Problem &)>(
                               &elastodynamics_state_is_finite<dim, spacedim>))
      .input("problem");
    coral::register_function(name + "::current_time",
                             std::function<double(const Problem &)>(
                               &elastodynamics_current_time<dim, spacedim>))
      .input("problem");
  }
} // namespace ImmersX::Coral

#endif // immersx_coral_elasticity_h
