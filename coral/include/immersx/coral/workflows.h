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
  inline double
  coupled_poisson_elasticity_residual_norm(
    const CoupledPoissonElasticity3D &workflow)
  {
    return workflow.residual_norm();
  }

  inline double
  coupled_poisson_elasticity_pressure_scale_error(
    const CoupledPoissonElasticity3D &workflow)
  {
    return workflow.pressure_scale_error();
  }

  inline double
  coupled_poisson_elasticity_traction_balance_error(
    const CoupledPoissonElasticity3D &workflow)
  {
    return workflow.traction_balance_error();
  }

  inline void
  register_coupled_poisson_elasticity_types()
  {
    using Workflow         = CoupledPoissonElasticity3D;
    const std::string name = "ImmersX::CoupledPoissonElasticity<3>";
    coral::register_constructor<Workflow, const std::string &>(name)
      .input("parameter_file")
      .mutex(parameter_acceptor_mutex);
    coral::register_method(name + "::run", &Workflow::run).receiver("workflow");
    coral::register_function(name + "::residual_norm",
                             std::function<double(const Workflow &)>(
                               &coupled_poisson_elasticity_residual_norm))
      .input("workflow");
    coral::register_function(
      name + "::pressure_scale_error",
      std::function<double(const Workflow &)>(
        &coupled_poisson_elasticity_pressure_scale_error))
      .input("workflow");
    coral::register_function(
      name + "::traction_balance_error",
      std::function<double(const Workflow &)>(
        &coupled_poisson_elasticity_traction_balance_error))
      .input("workflow");
  }

  inline bool
  reduced_poisson_state_is_finite(const ReducedPoisson3D &workflow)
  {
    return workflow.state_is_finite();
  }

  inline void
  register_reduced_poisson_types()
  {
    using Workflow         = ReducedPoisson3D;
    const std::string name = "ImmersX::ReducedPoissonWorkflow<3>";
    coral::register_constructor<Workflow, const std::string &>(name)
      .input("parameter_file")
      .mutex(parameter_acceptor_mutex);
    coral::register_method(name + "::run", &Workflow::run).receiver("workflow");
    coral::register_function(name + "::state_is_finite",
                             std::function<bool(const Workflow &)>(
                               &reduced_poisson_state_is_finite))
      .input("workflow");
    coral::register_function(name + "::n_reduced_dofs",
                             std::function<unsigned int(const Workflow &)>(
                               &Workflow::n_reduced_dofs))
      .input("workflow");
    coral::register_function(name + "::coupling_matrix_frobenius_norm",
                             std::function<double(const Workflow &)>(
                               &Workflow::coupling_matrix_frobenius_norm))
      .input("workflow");
    coral::register_function(name + "::bulk_solution_l2_norm",
                             std::function<double(const Workflow &)>(
                               &Workflow::bulk_solution_l2_norm))
      .input("workflow");
    coral::register_function(name + "::multiplier_solution_l2_norm",
                             std::function<double(const Workflow &)>(
                               &Workflow::multiplier_solution_l2_norm))
      .input("workflow");
  }

#ifdef DEAL_II_WITH_SUNDIALS
  inline bool
  ida_elastodynamics_state_is_finite(const IDAElastodynamics2D &workflow)
  {
    return workflow.state_is_finite();
  }

  inline double
  ida_elastodynamics_current_time(const IDAElastodynamics2D &workflow)
  {
    return workflow.current_time();
  }

  inline void
  register_ida_elastodynamics_types()
  {
    using Workflow         = IDAElastodynamics2D;
    const std::string name = "ImmersX::IDAElastodynamics<2,2>";
    coral::register_constructor<Workflow, const std::string &>(name)
      .input("parameter_file")
      .mutex(parameter_acceptor_mutex);
    coral::register_method(name + "::run", &Workflow::run).receiver("workflow");
    coral::register_function(name + "::state_is_finite",
                             std::function<bool(const Workflow &)>(
                               &ida_elastodynamics_state_is_finite))
      .input("workflow");
    coral::register_function(name + "::current_time",
                             std::function<double(const Workflow &)>(
                               &ida_elastodynamics_current_time))
      .input("workflow");
  }
#endif
} // namespace ImmersX::Coral

#endif // immersx_coral_workflows_h
