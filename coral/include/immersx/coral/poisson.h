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
  void
  register_poisson_types()
  {
    using Parameters = ImmersX::PoissonParameters<dim, spacedim>;
    using Problem    = ImmersX::PoissonSolver<dim, spacedim>;
    const auto name  = operation_id("Poisson", dim, spacedim);
    register_parameter_type<Parameters>(
      operation_id("PoissonParameters", dim, spacedim), "Poisson parameters");
    coral::register_constructor<Problem, const Parameters &>(name)
      .input("parameters", "Parameters")
      .display_name("Poisson")
      .description("Create the Poisson problem from initialized parameters.")
      .output("result", "Poisson")
      .category("ImmersX/Poisson");
    coral::register_function(name + "::space",
                             [](const Problem &problem) {
                               return ImmersX::finite_element_space_view(
                                 problem);
                             })
      .input("problem", "Problem")
      .output("result", "Finite element space")
      .category("ImmersX/Spaces")
      .metadata(finite_element_space_metadata("Poisson", dim, spacedim));
    coral::register_method(name + "::setup", &Problem::setup)
      .receiver("problem", "Problem")
      .display_name("Set up Poisson")
      .description(
        "Generate the mesh, initialize finite elements and assemble the system.")
      .category("ImmersX/Poisson");
    coral::register_method(name + "::make_grid", &Problem::make_grid)
      .receiver("problem", "Problem")
      .display_name("Create mesh")
      .description("Generate the configured mesh.")
      .category("ImmersX/Poisson");
    coral::register_method(name + "::setup_fe", &Problem::setup_fe)
      .receiver("problem", "Problem")
      .display_name("Set up finite elements")
      .description("Initialize finite elements and quadrature on the mesh.")
      .category("ImmersX/Poisson");
    coral::register_method(name + "::setup_system", &Problem::setup_system)
      .receiver("problem", "Problem")
      .display_name("Set up system")
      .description(
        "Distribute degrees of freedom and allocate the linear system.")
      .category("ImmersX/Poisson");
    coral::register_method(name + "::assemble_system",
                           &Problem::assemble_system)
      .receiver("problem", "Problem")
      .display_name("Assemble system")
      .description("Assemble the Poisson operator and load vector.")
      .category("ImmersX/Poisson");
    coral::register_method(name + "::solve", &Problem::solve)
      .receiver("problem", "Problem")
      .display_name("Solve")
      .description("Solve the assembled system.")
      .category("ImmersX/Poisson");
    coral::register_method(name + "::output_results",
                           static_cast<void (Problem::*)() const>(
                             &Problem::output_results))
      .receiver("problem", "Problem")
      .display_name("Write results")
      .description("Write the current solution to the configured directory.")
      .category("ImmersX/Poisson");
    if constexpr (dim > 1)
      coral::register_method(name + "::refine_grid", &Problem::refine_grid)
        .receiver("problem", "Problem")
        .display_name("Refine mesh")
        .description("Adapt the distributed mesh and transfer the solution.")
        .category("ImmersX/Poisson");
    coral::register_method(name + "::run", &Problem::run)
      .receiver("problem", "Problem")
      .display_name("Run")
      .description(
        "Run all configured refinement cycles and write the results.")
      .category("ImmersX/Poisson");
    coral::register_method(name + "::n_dofs", &Problem::n_dofs)
      .receiver("problem", "Problem")
      .display_name("Degrees of freedom")
      .description("Count global degrees of freedom.")
      .output("result", "Degrees of freedom")
      .category("ImmersX/Poisson");
    coral::register_method(name + "::solution_l2_norm",
                           &Problem::solution_l2_norm)
      .receiver("problem", "Problem")
      .display_name("Solution norm")
      .description("Compute the global L2 norm of the Poisson solution.")
      .output("result", "Solution norm")
      .category("ImmersX/Poisson");
    coral::register_method(name + "::solution_is_finite",
                           &Problem::solution_is_finite)
      .receiver("problem", "Problem")
      .display_name("Finite solution")
      .description("Check that the solution norm is finite.")
      .output("result", "Finite solution")
      .category("ImmersX/Poisson");
    coral::register_method(name + "::output_cycle",
                           static_cast<void (Problem::*)(unsigned int) const>(
                             &Problem::output_results))
      .receiver("problem", "Problem")
      .input("cycle", "Cycle")
      .display_name("Write cycle")
      .description("Write the solution for a specific refinement cycle.")
      .category("ImmersX/Poisson");
  }

} // namespace ImmersX::Coral

#endif // immersx_coral_poisson_h
