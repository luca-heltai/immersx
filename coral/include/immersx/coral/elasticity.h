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
  register_elastic_static_types()
  {
    using Parameters = ImmersX::ElasticStaticParameters<dim, spacedim>;
    using Problem    = ImmersX::ElasticStaticProblem<dim, spacedim>;
    const auto name  = operation_id("ElasticStatic", dim, spacedim);
    register_parameter_type<Parameters>(operation_id("ElasticStaticParameters",
                                                     dim,
                                                     spacedim),
                                        "Static elasticity parameters");
    coral::register_constructor<Problem, const Parameters &>(name)
      .input("parameters", "Parameters")
      .display_name("Static elasticity")
      .description(
        "Create the Static elasticity problem from initialized parameters.")
      .output("result", "Static elasticity")
      .category("ImmersX/Static elasticity");
    coral::register_function(name + "::space",
                             [](const Problem &problem) {
                               return ImmersX::finite_element_space_view(
                                 problem);
                             })
      .input("problem", "Problem")
      .output("result", "Finite element space")
      .category("ImmersX/Spaces")
      .metadata(
        finite_element_space_metadata("Static elasticity", dim, spacedim));
    coral::register_method(name + "::use_fixed_stiffness",
                           &Problem::use_fixed_stiffness)
      .receiver("problem", "Problem")
      .display_name("Reuse stiffness")
      .description("Select fixed stiffness before finite element setup.")
      .category("ImmersX/Static elasticity");
    coral::register_method(name + "::setup", &Problem::setup)
      .receiver("problem", "Problem")
      .display_name("Set up static elasticity")
      .description("Build the mesh and assemble the stiffness matrix.")
      .category("ImmersX/Static elasticity");
    coral::register_function(name + "::make_grid",
                             [](Problem &problem) { problem.make_grid(); })
      .input("problem", "Problem")
      .display_name("Create mesh")
      .description("Generate the configured mesh.")
      .category("ImmersX/Static elasticity");
    coral::register_method(name + "::setup_fe", &Problem::setup_fe)
      .receiver("problem", "Problem")
      .display_name("Set up finite elements")
      .description("Initialize finite elements and quadrature on the mesh.")
      .category("ImmersX/Static elasticity");
    coral::register_method(name + "::solve", &Problem::solve)
      .receiver("problem", "Problem")
      .display_name("Solve")
      .description("Solve the assembled system.")
      .category("ImmersX/Static elasticity");
    if constexpr (dim > 1)
      coral::register_method(name + "::refine_global", &Problem::refine_global)
        .receiver("problem", "Problem")
        .display_name("Refine mesh")
        .description("Refine a distributed mesh globally after setup.")
        .category("ImmersX/Static elasticity");
    coral::register_method(name + "::run", &Problem::run)
      .receiver("problem", "Problem")
      .display_name("Run")
      .description(
        "Run all configured refinement cycles and write the results.")
      .category("ImmersX/Static elasticity");
    coral::register_method(name + "::uses_fixed_stiffness",
                           &Problem::uses_fixed_stiffness)
      .receiver("problem", "Problem")
      .display_name("Fixed stiffness")
      .description("Check whether stiffness reuse is enabled.")
      .output("result", "Fixed stiffness")
      .category("ImmersX/Static elasticity");
    coral::register_method(name + "::stiffness_assemblies",
                           &Problem::stiffness_assemblies)
      .receiver("problem", "Problem")
      .display_name("Stiffness assemblies")
      .description("Count stiffness assembly passes.")
      .output("result", "Stiffness assemblies")
      .category("ImmersX/Static elasticity");

    coral::register_function(name + "::output_results",
                             [](Problem &problem) {
                               problem.output_results(0);
                             })
      .input("problem", "Problem")
      .display_name("Write results")
      .description("Write displacement at cycle zero.")
      .category("ImmersX/Static elasticity");
    coral::register_method(
      name + "::output_cycle",
      static_cast<void (Problem::*)(unsigned int, double) const>(
        &Problem::output_results))
      .receiver("problem", "Problem")
      .input("cycle", "Cycle")
      .input("time", "Time")
      .display_name("Write cycle")
      .description("Write displacement at the given cycle and time.")
      .category("ImmersX/Static elasticity");
    coral::register_method(name + "::update_time", &Problem::update_time)
      .receiver("problem", "Problem")
      .input("time", "Time")
      .display_name("Update loads")
      .description("Update loads and constraints at the specified time.")
      .category("ImmersX/Static elasticity");
    coral::register_method(name + "::save_checkpoint",
                           &Problem::save_checkpoint)
      .receiver("problem", "Problem")
      .input("filename", "Filename")
      .display_name("Save checkpoint")
      .description("Save a fully distributed mesh and displacement.")
      .category("ImmersX/Static elasticity");
    coral::register_function(name + "::setup_from_checkpoint",
                             [](Problem &problem, const std::string &filename) {
                               problem.setup_from_checkpoint(filename);
                             })
      .input("problem", "Problem")
      .input("filename", "Checkpoint file")
      .display_name("Load checkpoint")
      .description(
        "Restore a fully distributed mesh and displacement before updating time.")
      .category("ImmersX/Static elasticity");
  }

  template <int dim, int spacedim>
  void
  register_elastodynamics_types()
  {
    using Parameters = ImmersX::ElastodynamicsParameters<dim, spacedim>;
    using Problem    = ImmersX::ElastodynamicsSolver<dim, spacedim>;
    const auto name  = operation_id("Elastodynamics", dim, spacedim);
    register_parameter_type<Parameters>(operation_id("ElastodynamicsParameters",
                                                     dim,
                                                     spacedim),
                                        "Elastodynamics parameters");
    coral::register_constructor<Problem, const Parameters &>(name)
      .input("parameters", "Parameters")
      .display_name("Elastodynamics")
      .description(
        "Create the Elastodynamics problem from initialized parameters.")
      .output("result", "Elastodynamics")
      .category("ImmersX/Elastodynamics");
    coral::register_function(name + "::space",
                             [](const Problem &problem) {
                               return ImmersX::finite_element_space_view(
                                 problem);
                             })
      .input("problem", "Problem")
      .output("result", "Finite element space")
      .category("ImmersX/Spaces")
      .metadata(finite_element_space_metadata("Elastodynamics", dim, spacedim));
    coral::register_method(name + "::make_grid",
                           static_cast<void (Problem::*)()>(
                             &Problem::make_grid))
      .receiver("problem", "Problem")
      .display_name("Create mesh")
      .description("Generate the configured mesh.")
      .category("ImmersX/Elastodynamics");
    coral::register_method(name + "::setup_fe", &Problem::setup_fe)
      .receiver("problem", "Problem")
      .display_name("Set up finite elements")
      .description("Initialize finite elements and quadrature on the mesh.")
      .category("ImmersX/Elastodynamics");
    coral::register_method(name + "::setup_system",
                           static_cast<void (Problem::*)()>(
                             &Problem::setup_system))
      .receiver("problem", "Problem")
      .display_name("Set up system")
      .description(
        "Distribute degrees of freedom and allocate the linear system.")
      .category("ImmersX/Elastodynamics");
    coral::register_method(name + "::assemble_operators",
                           &Problem::assemble_operators)
      .receiver("problem", "Problem")
      .display_name("Assemble operators")
      .description("Assemble mass, stiffness and damping operators.")
      .category("ImmersX/Elastodynamics");
    coral::register_method(name + "::set_initial_conditions",
                           &Problem::set_initial_conditions)
      .receiver("problem", "Problem")
      .display_name("Set initial conditions")
      .description("Initialize displacement and velocity.")
      .category("ImmersX/Elastodynamics");
    coral::register_method(name + "::advance_one_timestep",
                           static_cast<void (Problem::*)()>(
                             &Problem::advance_one_timestep))
      .receiver("problem", "Problem")
      .display_name("Advance one step")
      .description("Advance the solution by one time step.")
      .category("ImmersX/Elastodynamics");
    coral::register_method(name + "::solve",
                           static_cast<void (Problem::*)()>(&Problem::solve))
      .receiver("problem", "Problem")
      .display_name("Solve one step")
      .description("Advance one standalone integration step.")
      .category("ImmersX/Elastodynamics");
    if constexpr (dim > 1)
      coral::register_method(name + "::refine_global", &Problem::refine_global)
        .receiver("problem", "Problem")
        .display_name("Refine mesh")
        .description("Refine a distributed mesh globally after setup.")
        .category("ImmersX/Elastodynamics");
    coral::register_method(name + "::compute_error", &Problem::compute_error)
      .receiver("problem", "Problem")
      .display_name("Compute error")
      .description("Record displacement error in the convergence table.")
      .category("ImmersX/Elastodynamics");
    coral::register_method(name + "::run", &Problem::run)
      .receiver("problem", "Problem")
      .display_name("Run")
      .description(
        "Run all configured refinement cycles and write the results.")
      .category("ImmersX/Elastodynamics");
    coral::register_method(name + "::state_is_finite",
                           &Problem::state_is_finite)
      .receiver("problem", "Problem")
      .display_name("Finite state")
      .description("Check that all state norms are finite.")
      .output("result", "Finite state")
      .category("ImmersX/Elastodynamics");
    coral::register_method(name + "::current_time", &Problem::current_time)
      .receiver("problem", "Problem")
      .display_name("Current time")
      .description("Read the accepted simulation time.")
      .output("result", "Current time")
      .category("ImmersX/Elastodynamics");
    coral::register_method(name + "::n_dofs", &Problem::n_dofs)
      .receiver("problem", "Problem")
      .display_name("Degrees of freedom")
      .description("Count global degrees of freedom.")
      .output("result", "Degrees of freedom")
      .category("ImmersX/Elastodynamics");
    coral::register_method(name + "::time_step_number",
                           &Problem::time_step_number)
      .receiver("problem", "Problem")
      .display_name("Step number")
      .description("Read the number of accepted steps.")
      .output("result", "Step number")
      .category("ImmersX/Elastodynamics");
    coral::register_method(name + "::time_step", &Problem::time_step)
      .receiver("problem", "Problem")
      .display_name("Step size")
      .description("Read the last time increment.")
      .output("result", "Step size")
      .category("ImmersX/Elastodynamics");
    // Forward the problem so downstream operations can wait for file output.
    coral::register_function(name + "::output_results",
                             [](Problem &problem) { problem.output_results(); })
      .input("problem", "Problem")
      .display_name("Write results")
      .description("Write current displacement and velocity.")
      .category("ImmersX/Elastodynamics");
  }

} // namespace ImmersX::Coral

#endif // immersx_coral_elasticity_h
