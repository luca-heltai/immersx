// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_workflows_h
#define immersx_coral_workflows_h

#include <immersx/coral/coupled_poisson_elasticity.h>
#include <immersx/coral/ida_elastodynamics.h>
#include <immersx/coral/parameters.h>
#include <immersx/coral/reduced_poisson.h>

namespace ImmersX::Coral
{
  inline void
  register_coupled_poisson_elasticity_types()
  {
    using Workflow         = CoupledPoissonElasticity3D;
    const std::string name = "ImmersX::CoupledPoissonElasticity<3>";
    coral::register_constructor<Workflow, const std::string &>(name)
      .input("parameter_file", "Parameter file")
      .mutex(parameter_acceptor_mutex)
      .display_name("Coupled Poisson and elasticity")
      .description("Load the 1D pressure and 3D elasticity configuration.")
      .output("result", "Coupled Poisson and elasticity")
      .category("ImmersX/Coupled Poisson and elasticity");
    coral::register_method(name + "::run", &Workflow::run)
      .receiver("workflow", "Workflow")
      .display_name("Run Coupled Poisson and elasticity")
      .description(
        "Solve the configured Coupled Poisson and elasticity problem.")
      .category("ImmersX/Coupled Poisson and elasticity");
    coral::register_method(name + "::residual_norm", &Workflow::residual_norm)
      .receiver("workflow", "Workflow")
      .display_name("Residual norm")
      .description("Compute the norm of the coupled residual.")
      .output("result", "Residual norm")
      .category("ImmersX/Coupled Poisson and elasticity");
    coral::register_method(name + "::pressure_scale_error",
                           &Workflow::pressure_scale_error)
      .receiver("workflow", "Workflow")
      .display_name("Pressure scale error")
      .description("Measure the pressure scaling error.")
      .output("result", "Pressure scale error")
      .category("ImmersX/Coupled Poisson and elasticity");
    coral::register_method(name + "::traction_balance_error",
                           &Workflow::traction_balance_error)
      .receiver("workflow", "Workflow")
      .display_name("Traction balance error")
      .description("Measure the error in traction balance.")
      .output("result", "Traction balance error")
      .category("ImmersX/Coupled Poisson and elasticity");
  }
  inline void
  register_reduced_poisson_types()
  {
    using Workflow         = ReducedPoisson3D;
    const std::string name = "ImmersX::ReducedPoissonWorkflow<3>";
    coral::register_constructor<Workflow, const std::string &>(name)
      .input("parameter_file", "Parameter file")
      .mutex(parameter_acceptor_mutex)
      .display_name("Reduced Poisson workflow")
      .description("Load a point-backed 3D reduced Poisson problem.")
      .output("result", "Reduced Poisson workflow")
      .category("ImmersX/Reduced Poisson workflow");
    coral::register_method(name + "::run", &Workflow::run)
      .receiver("workflow", "Workflow")
      .display_name("Run Reduced Poisson workflow")
      .description("Solve the configured Reduced Poisson workflow problem.")
      .category("ImmersX/Reduced Poisson workflow");
    coral::register_method(name + "::state_is_finite",
                           &Workflow::state_is_finite)
      .receiver("workflow", "Workflow")
      .display_name("Finite state")
      .description("Check that all state norms are finite.")
      .output("result", "Finite state")
      .category("ImmersX/Reduced Poisson workflow");
    coral::register_method(name + "::n_reduced_dofs", &Workflow::n_reduced_dofs)
      .receiver("workflow", "Workflow")
      .display_name("Reduced DoFs")
      .description("Count the degrees of freedom in the reduced space.")
      .output("result", "Reduced DoFs")
      .category("ImmersX/Reduced Poisson workflow");
    coral::register_method(name + "::coupling_matrix_frobenius_norm",
                           &Workflow::coupling_matrix_frobenius_norm)
      .receiver("workflow", "Workflow")
      .display_name("Coupling matrix norm")
      .description("Compute the Frobenius norm of the coupling matrix.")
      .output("result", "Coupling matrix norm")
      .category("ImmersX/Reduced Poisson workflow");
    coral::register_method(name + "::bulk_solution_l2_norm",
                           &Workflow::bulk_solution_l2_norm)
      .receiver("workflow", "Workflow")
      .display_name("Bulk solution norm")
      .description("Compute the L2 norm of the bulk solution.")
      .output("result", "Bulk solution norm")
      .category("ImmersX/Reduced Poisson workflow");
    coral::register_method(name + "::multiplier_solution_l2_norm",
                           &Workflow::multiplier_solution_l2_norm)
      .receiver("workflow", "Workflow")
      .display_name("Multiplier norm")
      .description("Compute the L2 norm of the multiplier.")
      .output("result", "Multiplier norm")
      .category("ImmersX/Reduced Poisson workflow");
  }
#ifdef DEAL_II_WITH_SUNDIALS
  inline void
  register_ida_elastodynamics_types()
  {
    using Workflow         = IDAElastodynamics2D;
    const std::string name = "ImmersX::IDAElastodynamics<2,2>";
    coral::register_constructor<Workflow, const std::string &>(name)
      .input("parameter_file", "Parameter file")
      .mutex(parameter_acceptor_mutex)
      .display_name("IDA elastodynamics")
      .description("Load a 2D elastodynamics problem with IDA integration.")
      .output("result", "IDA elastodynamics")
      .category("ImmersX/IDA elastodynamics");
    coral::register_method(name + "::run", &Workflow::run)
      .receiver("workflow", "Workflow")
      .display_name("Run IDA elastodynamics")
      .description("Solve the configured IDA elastodynamics problem.")
      .category("ImmersX/IDA elastodynamics");
    coral::register_method(name + "::state_is_finite",
                           &Workflow::state_is_finite)
      .receiver("workflow", "Workflow")
      .display_name("Finite state")
      .description("Check that all state norms are finite.")
      .output("result", "Finite state")
      .category("ImmersX/IDA elastodynamics");
    coral::register_method(name + "::current_time", &Workflow::current_time)
      .receiver("workflow", "Workflow")
      .display_name("Current time")
      .description("Read the accepted simulation time.")
      .output("result", "Current time")
      .category("ImmersX/IDA elastodynamics");
  }
#endif

} // namespace ImmersX::Coral

#endif // immersx_coral_workflows_h
