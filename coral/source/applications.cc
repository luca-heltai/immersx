// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include <immersx/coral/applications.h>
#include <immersx/physics/elasticity_explicit.h>
#include <immersx/physics/laplacian.h>
#include <immersx/physics/lifted_elasticity.h>
#include <immersx/physics/navier_stokes.h>
#include <immersx/physics/static_biot.h>
#include <immersx/physics/vessel_elasticity.h>
#ifdef DEAL_II_WITH_VTK
#  include <immersx/physics/reduced_poisson.h>
#endif
#include <immersx/physics/dynamic_biot.h>

namespace ImmersX::Coral
{
  template <int dim, int spacedim>
  void
  register_immersed_problems()
  {
    using LaplaceParameters = ProblemParameters<dim, spacedim>;
    register_parameter_type<LaplaceParameters>(operation_id("ProblemParameters",
                                                            dim,
                                                            spacedim),
                                               "Immersed Laplacian parameters");
    register_driver<PoissonProblem<dim, spacedim>, LaplaceParameters>(
      operation_id("PoissonProblem", dim, spacedim),
      "Immersed Laplacian",
      "Solve the Laplace problem with immersed constraints.");

    using SolidParameters = ElasticityProblemParameters<dim, spacedim>;
    register_parameter_type<SolidParameters>(
      operation_id("ElasticityProblemParameters", dim, spacedim),
      "Immersed elasticity parameters");
    register_driver<ElasticityProblem<dim, spacedim>, SolidParameters>(
      operation_id("ElasticityProblem", dim, spacedim),
      "Immersed elasticity",
      "Solve the static, quasi-static or Newmark elasticity problem.");
    register_driver<ElasticityExplicit<dim, spacedim>, SolidParameters>(
      operation_id("ElasticityExplicit", dim, spacedim),
      "Explicit elasticity",
      "Advance uncoupled elasticity with forward Euler.");
    if constexpr (dim == 3)
      {
        using Vessel    = VesselElasticityProblem<3>;
        const auto name = operation_id("VesselElasticityProblem", 3, 3);
        register_driver<Vessel, SolidParameters>(
          name,
          "Vessel elasticity",
          "Solve the tissue problem and compute the vessel wall response.");
        coral::register_method(name + "::run_timestep0", &Vessel::run_timestep0)
          .receiver("problem", "Vessel elasticity")
          .display_name("Initialize vessel elasticity")
          .description("Prepare the vessel and tissue for a coupled time loop.")
          .category("ImmersX/Vessels");
        coral::register_method(name + "::run_timestep",
                               static_cast<void (Vessel::*)(double)>(
                                 &Vessel::run_timestep))
          .receiver("problem", "Vessel elasticity")
          .input("time", "Physical time")
          .display_name("Advance vessel elasticity")
          .description(
            "Solve for the vessel wall response at the given physical time.")
          .category("ImmersX/Vessels");
        coral::register_method(name + "::n_vessels", &Vessel::n_vessels)
          .receiver("problem", "Vessel elasticity")
          .output("result", "Vessels")
          .display_name("Vessel count")
          .description("Count the vessels represented by the tissue model.")
          .category("ImmersX/Vessels");
      }
  }

#ifdef DEAL_II_WITH_VTK
  template <int dim, int spacedim, int reduced_dim, int cross_dim>
  void
  register_reduced_problem()
  {
    using Parameters =
      ReducedPoissonParameters<spacedim, reduced_dim, cross_dim>;
    using Problem = ReducedPoisson<dim, spacedim, reduced_dim, cross_dim>;
    const auto suffix =
      std::to_string(spacedim) + "," + dimensions(reduced_dim, cross_dim) + ">";
    const auto name =
      "ImmersX::ReducedPoisson<" + std::to_string(dim) + "," + suffix;
    register_parameter_type<Parameters>("ImmersX::ReducedPoissonParameters<" +
                                          suffix,
                                        "Reduced Poisson parameters");
    register_driver<Problem, Parameters>(
      name,
      "Reduced Poisson",
      "Solve for bulk and reduced unknowns on the configured immersed geometry.");
    coral::register_method(name + "::n_reduced_dofs", &Problem::n_reduced_dofs)
      .receiver("problem", "Reduced Poisson")
      .output("result", "Reduced DoFs")
      .display_name("Reduced DoFs")
      .description("Count the reduced degrees of freedom.")
      .category("ImmersX/Reduced Poisson");
    coral::register_method(name + "::bulk_solution_l2_norm",
                           &Problem::bulk_solution_l2_norm)
      .receiver("problem", "Reduced Poisson")
      .output("result", "Bulk solution norm")
      .display_name("Bulk solution norm")
      .description("Compute the L2 norm of the bulk solution.")
      .category("ImmersX/Reduced Poisson");
    coral::register_method(name + "::multiplier_solution_l2_norm",
                           &Problem::multiplier_solution_l2_norm)
      .receiver("problem", "Reduced Poisson")
      .output("result", "Multiplier norm")
      .display_name("Multiplier norm")
      .description("Compute the L2 norm of the multiplier solution.")
      .category("ImmersX/Reduced Poisson");
  }
#endif

  template <int dim>
  void
  register_applications()
  {
    const auto suffix = "<" + std::to_string(dim) + ">";
    register_immersed_problems<2, dim>();
    if constexpr (dim == 3)
      register_immersed_problems<3, 3>();
#ifdef DEAL_II_WITH_VTK
    register_reduced_problem<1, dim, 0, 1>();
    register_reduced_problem<2, dim, 0, 2>();
    if constexpr (dim == 3)
      register_reduced_problem<3, 3, 0, 3>();
    register_reduced_problem<dim, dim, 1, 2>();
#endif
    register_parameter_type<StaticBiotParameters<dim>>(
      "ImmersX::StaticBiotParameters" + suffix, "Static Biot parameters");
    register_driver<StaticBiotProblem<dim>, StaticBiotParameters<dim>>(
      "ImmersX::StaticBiotProblem" + suffix,
      "Static Biot",
      "Solve quasi-static poroelasticity with displacement, total pressure and pore pressure.");
    register_parameter_type<DynamicBiotParameters<dim>>(
      "ImmersX::DynamicBiotParameters" + suffix, "Dynamic Biot parameters");
    register_driver<DynamicBiotProblem<dim>, DynamicBiotParameters<dim>>(
      "ImmersX::DynamicBiotProblem" + suffix,
      "Dynamic Biot",
      "Solve the four-field poroviscoelastic problem including solid inertia.");
    coral::register_method("ImmersX::DynamicBiotProblem" + suffix +
                             "::initialize",
                           &DynamicBiotProblem<dim>::initialize)
      .receiver("problem", "Dynamic Biot")
      .display_name("Initialize dynamic Biot")
      .description("Prepare the initial state and its rate for a time adapter.")
      .category("ImmersX/Biot");
    using Lift = LiftedElasticity<dim>;
    register_parameter_type<LiftedElasticityParameters<dim>>(
      "ImmersX::LiftedElasticityParameters" + suffix,
      "Lifted elasticity parameters");
    register_driver<Lift, LiftedElasticityParameters<dim>>(
      "ImmersX::LiftedElasticity" + suffix,
      "Lifted elasticity",
      "Solve the displacement and modal coupling problem.");
    coral::register_method("ImmersX::LiftedElasticity" + suffix +
                             "::residual_norm",
                           &Lift::residual_norm)
      .receiver("problem", "Lifted elasticity")
      .output("result", "Residual norm")
      .display_name("Lifted elasticity residual")
      .description("Measure the assembled residual after solving.")
      .category("ImmersX/Lifted elasticity");

    using Flow      = NavierStokesSolver<dim>;
    const auto name = "ImmersX::NavierStokesSolver" + suffix;
    register_parameter_type<NavierStokesParameters<dim>>(
      "ImmersX::NavierStokesParameters" + suffix, "Navier-Stokes parameters");
    register_driver<Flow, NavierStokesParameters<dim>>(
      name,
      "Navier-Stokes",
      "Run the native transient velocity and pressure solve.");
    coral::register_method(name + "::make_grid", &Flow::make_grid)
      .receiver("problem", "Problem")
      .display_name("Create flow mesh")
      .description("Generate the configured fluid mesh.")
      .category("ImmersX/Navier-Stokes");
    coral::register_method(name + "::setup_fe", &Flow::setup_fe)
      .receiver("problem", "Problem")
      .display_name("Set up flow elements")
      .description("Initialize the velocity and pressure elements.")
      .category("ImmersX/Navier-Stokes");
    coral::register_method(name + "::setup_system", &Flow::setup_system)
      .receiver("problem", "Problem")
      .display_name("Allocate flow system")
      .description(
        "Distribute degrees of freedom and allocate the two-block system.")
      .category("ImmersX/Navier-Stokes");
    coral::register_method(name + "::assemble_system", &Flow::assemble_system)
      .receiver("problem", "Problem")
      .display_name("Assemble flow system")
      .description("Assemble the time-discrete Navier-Stokes operator.")
      .category("ImmersX/Navier-Stokes");
    coral::register_method(name + "::solve", &Flow::solve)
      .receiver("problem", "Problem")
      .display_name("Solve flow system")
      .description("Solve the assembled velocity and pressure system.")
      .category("ImmersX/Navier-Stokes");
    coral::register_method(name + "::advance_one_timestep",
                           &Flow::advance_one_timestep)
      .receiver("problem", "Problem")
      .display_name("Advance flow")
      .description("Take and accept one backward Euler step.")
      .category("ImmersX/Navier-Stokes");
    coral::register_method(name + "::output_results", &Flow::output_results)
      .receiver("problem", "Problem")
      .display_name("Write flow results")
      .description("Write velocity and pressure for the accepted state.")
      .category("ImmersX/Navier-Stokes");
    coral::register_method(name + "::current_time", &Flow::current_time)
      .receiver("problem", "Problem")
      .display_name("Flow time")
      .description("Read the current flow time.")
      .output("result", "Flow time")
      .category("ImmersX/Navier-Stokes");
    coral::register_method(name + "::solution_l2_norm", &Flow::solution_l2_norm)
      .receiver("problem", "Problem")
      .display_name("Velocity and pressure norm")
      .description("Compute the solution norm.")
      .output("result", "Velocity and pressure norm")
      .category("ImmersX/Navier-Stokes");
    coral::register_method(name + "::divergence_l2_norm",
                           &Flow::divergence_l2_norm)
      .receiver("problem", "Problem")
      .display_name("Divergence norm")
      .description("Measure the L2 norm of the velocity divergence.")
      .output("result", "Divergence norm")
      .category("ImmersX/Navier-Stokes");
    coral::register_method(name + "::system_residual_l2_norm",
                           &Flow::system_residual_l2_norm)
      .receiver("problem", "Problem")
      .display_name("Flow residual")
      .description("Compute the algebraic residual norm.")
      .output("result", "Flow residual")
      .category("ImmersX/Navier-Stokes");
    coral::register_method(name + "::solution_is_finite",
                           &Flow::solution_is_finite)
      .receiver("problem", "Problem")
      .display_name("Finite flow state")
      .description("Check the velocity and pressure norms.")
      .output("result", "Finite flow state")
      .category("ImmersX/Navier-Stokes");
  }
  template void
  register_applications<IMMERSX_CORAL_SPACEDIM>();
} // namespace ImmersX::Coral
