// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_fibers_h
#define immersx_coral_fibers_h

#include <immersx/coral/fiber_reinforced_elastodynamics.h>
#include <immersx/coral/parameters.h>
#include <immersx/physics/fiber_reinforced_elastodynamics.h>

namespace ImmersX::Coral
{
  template <int dim>
  std::string
  fiber_reinforced_name()
  {
    return "ImmersX::FiberReinforcedElastodynamics<" + std::to_string(dim) +
           ">";
  }

  template <int dim>
  bool
  fiber_reinforced_state_is_finite(
    const ImmersX::FiberReinforcedElastodynamics<dim> &workflow)
  {
    return workflow.matrix_problem().state_is_finite() &&
           workflow.fiber_problem().state_is_finite();
  }

  template <int dim>
  double
  fiber_reinforced_matrix_velocity_residual(
    const ImmersX::FiberReinforcedElastodynamics<dim> &workflow)
  {
    return workflow.residuals().matrix_velocity;
  }

  template <int dim>
  double
  fiber_reinforced_fiber_velocity_residual(
    const ImmersX::FiberReinforcedElastodynamics<dim> &workflow)
  {
    return workflow.residuals().fiber_velocity;
  }

  template <int dim>
  double
  fiber_reinforced_constraint_residual(
    const ImmersX::FiberReinforcedElastodynamics<dim> &workflow)
  {
    return workflow.residuals().velocity_constraint;
  }

  template <int dim>
  double
  fiber_reinforced_displacement_residual(
    const ImmersX::FiberReinforcedElastodynamics<dim> &workflow)
  {
    return workflow.residuals().displacement_compatibility;
  }

  template <int dim>
  void
  register_fiber_reinforced_types()
  {
    using Parameters = ImmersX::FiberReinforcedElastodynamicsParameters<dim>;
    using Workflow   = ImmersX::FiberReinforcedElastodynamics<dim>;
    const auto name  = fiber_reinforced_name<dim>();

    register_parameter_type<Parameters>(
      "ImmersX::FiberReinforcedElastodynamicsParameters<" +
        std::to_string(dim) + ">",
      "Fiber elastodynamics parameters");
    coral::register_constructor<Workflow, const Parameters &>(name)
      .input("parameters", "Parameters")
      .display_name("Fiber elastodynamics")
      .description("Create the coupled matrix and fiber problems.")
      .output("result", "Fiber elastodynamics")
      .category("ImmersX/Fiber dynamics");
    coral::register_method(name + "::prepare_matrix_problem",
                           &Workflow::prepare_matrix_problem)
      .receiver("workflow", "Workflow")
      .display_name("Prepare matrix")
      .description("Set up only the matrix problem.")
      .category("ImmersX/Fiber dynamics");
    coral::register_method(name + "::prepare_fiber_problem",
                           &Workflow::prepare_fiber_problem)
      .receiver("workflow", "Workflow")
      .display_name("Prepare fibers")
      .description("Set up only the embedded fiber problem.")
      .category("ImmersX/Fiber dynamics");
    coral::register_method(name + "::prepare_velocity_continuity",
                           &Workflow::prepare_velocity_continuity)
      .receiver("workflow", "Workflow")
      .display_name("Prepare velocity coupling")
      .description("Build the multiplier and the velocity constraint.")
      .category("ImmersX/Fiber dynamics");
    coral::register_method(name + "::setup", &Workflow::setup)
      .receiver("workflow", "Workflow")
      .display_name("Set up matrix and fibers")
      .description("Create both meshes and assemble both problems.")
      .category("ImmersX/Fiber dynamics");
    coral::register_method(name + "::set_initial_conditions",
                           &Workflow::set_initial_conditions)
      .receiver("workflow", "Workflow")
      .display_name("Set initial conditions")
      .description("Initialize displacement and velocity.")
      .category("ImmersX/Fiber dynamics");
    coral::register_method(name + "::advance_one_timestep",
                           &Workflow::advance_one_timestep)
      .receiver("workflow", "Workflow")
      .display_name("Advance one step")
      .description("Advance the solution by one time step.")
      .category("ImmersX/Fiber dynamics");
    coral::register_method(name + "::run", &Workflow::run)
      .receiver("workflow", "Workflow")
      .display_name("Run fiber dynamics")
      .description("Set up, initialize and solve the coupled evolution.")
      .category("ImmersX/Fiber dynamics");
    coral::register_method(name + "::run_execution", &Workflow::run_execution)
      .receiver("workflow", "Workflow")
      .display_name("Run prepared dynamics")
      .description("Advance a prepared matrix, fiber and interaction.")
      .category("ImmersX/Fiber dynamics");
#ifdef DEAL_II_WITH_SUNDIALS
    coral::register_method(name + "::run_ida_execution",
                           &Workflow::run_ida_execution)
      .receiver("workflow", "Workflow")
      .display_name("Run prepared IDA dynamics")
      .description("Advance the prepared composition with IDA.")
      .category("ImmersX/Fiber dynamics");
#endif
    coral::register_method(name + "::current_time", &Workflow::current_time)
      .receiver("workflow", "Workflow")
      .display_name("Current time")
      .description("Read the accepted simulation time.")
      .output("result", "Current time")
      .category("ImmersX/Fiber dynamics");
    coral::register_method(name + "::time_step_number",
                           &Workflow::time_step_number)
      .receiver("workflow", "Workflow")
      .display_name("Step number")
      .description("Read the number of accepted steps.")
      .output("result", "Step number")
      .category("ImmersX/Fiber dynamics");
    coral::register_method(name + "::fiber_excess_elastic_energy",
                           &Workflow::fiber_excess_elastic_energy)
      .receiver("workflow", "Workflow")
      .display_name("Fiber energy")
      .description("Compute the excess elastic energy of the fibers.")
      .output("result", "Fiber energy")
      .category("ImmersX/Fiber dynamics");
    coral::register_function(name + "::state_is_finite",
                             &fiber_reinforced_state_is_finite<dim>)
      .input("workflow", "Workflow")
      .display_name("Finite state")
      .description("Check that all state norms are finite.")
      .output("result", "Finite state")
      .category("ImmersX/Fiber dynamics");
    coral::register_function(name + "::matrix_velocity_residual",
                             &fiber_reinforced_matrix_velocity_residual<dim>)
      .input("workflow", "Workflow")
      .display_name("Matrix velocity residual")
      .description("Read the matrix velocity residual.")
      .output("result", "Matrix velocity residual")
      .category("ImmersX/Fiber dynamics");
    coral::register_function(name + "::fiber_velocity_residual",
                             &fiber_reinforced_fiber_velocity_residual<dim>)
      .input("workflow", "Workflow")
      .display_name("Fiber velocity residual")
      .description("Read the fiber velocity residual.")
      .output("result", "Fiber velocity residual")
      .category("ImmersX/Fiber dynamics");
    coral::register_function(name + "::velocity_constraint_residual",
                             &fiber_reinforced_constraint_residual<dim>)
      .input("workflow", "Workflow")
      .display_name("Velocity constraint residual")
      .description("Measure the velocity mismatch across the coupling.")
      .output("result", "Velocity constraint residual")
      .category("ImmersX/Fiber dynamics");
    coral::register_function(name + "::displacement_compatibility",
                             &fiber_reinforced_displacement_residual<dim>)
      .input("workflow", "Workflow")
      .display_name("Displacement compatibility")
      .description("Measure displacement mismatch between matrix and fibers.")
      .output("result", "Displacement compatibility")
      .category("ImmersX/Fiber dynamics");
  }
  template <int dim>
  void
  register_fiber_reinforced_composition_types()
  {
    using Graph       = ImmersX::Coral::FiberReinforcedElastodynamicsGraph<dim>;
    using Matrix      = ImmersX::Coral::FiberMatrixProblem<dim>;
    using Fiber       = ImmersX::Coral::FiberEmbeddedProblem<dim>;
    using Interaction = ImmersX::Coral::FiberVelocityContinuity<dim>;
    using Adapter     = ImmersX::Coral::FiberExecutionAdapter<dim>;

    const auto graph_name = "ImmersX::FiberReinforcedElastodynamicsGraph<" +
                            std::to_string(dim) + ">";
    const auto matrix_name =
      "ImmersX::FiberMatrixProblem<" + std::to_string(dim) + ">";
    const auto fiber_name =
      "ImmersX::FiberEmbeddedProblem<" + std::to_string(dim) + ">";
    const auto interaction_name =
      "ImmersX::FiberVelocityContinuity<" + std::to_string(dim) + ">";
    const auto adapter_name =
      "ImmersX::FiberExecutionAdapter<" + std::to_string(dim) + ">";

    coral::detail::set_type_alias<Matrix>(matrix_name);
    coral::detail::set_type_alias<Fiber>(fiber_name);
    coral::detail::set_type_alias<Interaction>(interaction_name);
    coral::detail::set_type_alias<Adapter>(adapter_name);

    coral::register_constructor<Graph, const std::string &>(graph_name)
      .input("parameter_file", "Parameter file")
      .mutex(parameter_acceptor_mutex)
      .display_name("Fiber assembly")
      .description(
        "Read the shared parameters for the matrix, fibers and velocity constraint.")
      .output("result", "Fiber assembly")
      .category("ImmersX/Fiber assembly");
    coral::register_method(graph_name + "::matrix_problem",
                           &Graph::matrix_problem)
      .receiver("graph", "Graph")
      .display_name("Matrix problem")
      .description("Get the matrix problem from the same coupled model.")
      .output("result", "Matrix problem")
      .category("ImmersX/Fiber assembly");
    coral::register_method(graph_name + "::embedded_problem",
                           &Graph::embedded_problem)
      .receiver("graph", "Graph")
      .display_name("Fiber problem")
      .description("Get the fiber problem from the same coupled model.")
      .output("result", "Fiber problem")
      .category("ImmersX/Fiber assembly");
    coral::register_method(graph_name + "::velocity_continuity",
                           &Graph::velocity_continuity)
      .receiver("graph", "Graph")
      .display_name("Velocity continuity")
      .description("Get the velocity continuity from the same coupled model.")
      .output("result", "Velocity continuity")
      .category("ImmersX/Fiber assembly");
    coral::register_method(graph_name + "::execution_adapter",
                           &Graph::execution_adapter)
      .receiver("graph", "Graph")
      .display_name("Execution adapter")
      .description("Get the execution adapter from the same coupled model.")
      .output("result", "Execution adapter")
      .category("ImmersX/Fiber assembly");
    coral::register_method(matrix_name + "::prepare", &Matrix::prepare)
      .receiver("problem", "Problem")
      .display_name("Prepare matrix")
      .description("Prepare the matrix problem.")
      .category("ImmersX/Fiber assembly");
    coral::register_method(fiber_name + "::prepare", &Fiber::prepare)
      .receiver("problem", "Problem")
      .display_name("Prepare fiber")
      .description("Prepare the embedded problem.")
      .category("ImmersX/Fiber assembly");
    coral::register_method(interaction_name + "::prepare",
                           &Interaction::prepare)
      .receiver("interaction", "Interaction")
      .input("matrix", "Matrix")
      .input("fiber", "Fiber")
      .display_name("Prepare interaction")
      .description("Prepare velocity continuity between the two problems.")
      .category("ImmersX/Fiber assembly");
    coral::register_method(adapter_name + "::run", &Adapter::run)
      .receiver("adapter", "Adapter")
      .input("matrix", "Matrix")
      .input("fiber", "Fiber")
      .input("interaction", "Interaction")
      .display_name("Run adapter")
      .description("Run both prepared problems with the velocity constraint.")
      .category("ImmersX/Fiber assembly");
    coral::register_method(adapter_name + "::state_is_finite",
                           &Adapter::state_is_finite)
      .receiver("adapter", "Adapter")
      .display_name("Finite state")
      .description("Check that all state norms are finite.")
      .output("result", "Finite state")
      .category("ImmersX/Fiber assembly");
    coral::register_method(adapter_name + "::matrix_velocity_residual",
                           &Adapter::matrix_velocity_residual)
      .receiver("adapter", "Adapter")
      .display_name("Matrix velocity residual")
      .description("Read the matrix velocity residual.")
      .output("result", "Matrix velocity residual")
      .category("ImmersX/Fiber assembly");
    coral::register_method(adapter_name + "::fiber_velocity_residual",
                           &Adapter::fiber_velocity_residual)
      .receiver("adapter", "Adapter")
      .display_name("Fiber velocity residual")
      .description("Read the fiber velocity residual.")
      .output("result", "Fiber velocity residual")
      .category("ImmersX/Fiber assembly");
    coral::register_method(adapter_name + "::velocity_constraint_residual",
                           &Adapter::velocity_constraint_residual)
      .receiver("adapter", "Adapter")
      .display_name("Velocity constraint residual")
      .description("Measure the velocity mismatch across the coupling.")
      .output("result", "Velocity constraint residual")
      .category("ImmersX/Fiber assembly");
    coral::register_method(adapter_name + "::displacement_compatibility",
                           &Adapter::displacement_compatibility)
      .receiver("adapter", "Adapter")
      .display_name("Displacement compatibility")
      .description("Measure displacement mismatch between matrix and fibers.")
      .output("result", "Displacement compatibility")
      .category("ImmersX/Fiber assembly");
  }

} // namespace ImmersX::Coral

#endif // immersx_coral_fibers_h
