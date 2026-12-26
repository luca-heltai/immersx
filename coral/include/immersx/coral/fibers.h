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
      std::to_string(dim) + ">");
    coral::register_constructor<Workflow, const Parameters &>(name).input(
      "parameters");
    coral::register_method(name + "::run", &Workflow::run).receiver("workflow");
    coral::register_function(name + "::state_is_finite",
                             std::function<bool(const Workflow &)>(
                               &fiber_reinforced_state_is_finite<dim>))
      .input("workflow");
    coral::register_function(name + "::matrix_velocity_residual",
                             std::function<double(const Workflow &)>(
                               &fiber_reinforced_matrix_velocity_residual<dim>))
      .input("workflow");
    coral::register_function(name + "::fiber_velocity_residual",
                             std::function<double(const Workflow &)>(
                               &fiber_reinforced_fiber_velocity_residual<dim>))
      .input("workflow");
    coral::register_function(name + "::velocity_constraint_residual",
                             std::function<double(const Workflow &)>(
                               &fiber_reinforced_constraint_residual<dim>))
      .input("workflow");
    coral::register_function(name + "::displacement_compatibility",
                             std::function<double(const Workflow &)>(
                               &fiber_reinforced_displacement_residual<dim>))
      .input("workflow");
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
      .input("parameter_file")
      .mutex(parameter_acceptor_mutex);

    // The graph supplies fully initialized components as function results.
    coral::register_function(graph_name + "::matrix_problem",
                             std::function<Matrix(const Graph &)>(
                               [](const Graph &graph) {
                                 return graph.matrix_problem();
                               }))
      .input("graph");
    coral::register_function(graph_name + "::embedded_problem",
                             std::function<Fiber(const Graph &)>(
                               [](const Graph &graph) {
                                 return graph.embedded_problem();
                               }))
      .input("graph");
    coral::register_function(graph_name + "::velocity_continuity",
                             std::function<Interaction(const Graph &)>(
                               [](const Graph &graph) {
                                 return graph.velocity_continuity();
                               }))
      .input("graph");
    coral::register_function(graph_name + "::execution_adapter",
                             std::function<Adapter(const Graph &)>(
                               [](const Graph &graph) {
                                 return graph.execution_adapter();
                               }))
      .input("graph");

    coral::register_method(matrix_name + "::prepare", &Matrix::prepare)
      .receiver("problem");
    coral::register_method(fiber_name + "::prepare", &Fiber::prepare)
      .receiver("problem");
    coral::register_method(interaction_name + "::prepare",
                           &Interaction::prepare)
      .receiver("interaction")
      .input("matrix")
      .input("fiber");
    coral::register_method(adapter_name + "::run", &Adapter::run)
      .receiver("adapter")
      .input("matrix")
      .input("fiber")
      .input("interaction");

    coral::register_function(adapter_name + "::state_is_finite",
                             std::function<bool(const Adapter &)>(
                               [](const Adapter &adapter) {
                                 return adapter.state_is_finite();
                               }))
      .input("adapter");
    coral::register_function(adapter_name + "::matrix_velocity_residual",
                             std::function<double(const Adapter &)>(
                               [](const Adapter &adapter) {
                                 return adapter.matrix_velocity_residual();
                               }))
      .input("adapter");
    coral::register_function(adapter_name + "::fiber_velocity_residual",
                             std::function<double(const Adapter &)>(
                               [](const Adapter &adapter) {
                                 return adapter.fiber_velocity_residual();
                               }))
      .input("adapter");
    coral::register_function(adapter_name + "::velocity_constraint_residual",
                             std::function<double(const Adapter &)>(
                               [](const Adapter &adapter) {
                                 return adapter.velocity_constraint_residual();
                               }))
      .input("adapter");
    coral::register_function(adapter_name + "::displacement_compatibility",
                             std::function<double(const Adapter &)>(
                               [](const Adapter &adapter) {
                                 return adapter.displacement_compatibility();
                               }))
      .input("adapter");
  }
} // namespace ImmersX::Coral

#endif // immersx_coral_fibers_h
