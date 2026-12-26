// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_linear_execution_h
#define immersx_coral_linear_execution_h

#include <immersx/coral/output.h>
#include <immersx/coral/poisson.h>
#include <immersx/core/constraint.h>
#include <immersx/physics/poisson_residual.h>

#include <cmath>

namespace ImmersX::Coral
{
  inline void
  assert_finite_below(const double value, const double limit)
  {
    AssertThrow(std::isfinite(value) && value < limit,
                dealii::ExcMessage("The supplied residual is not below the "
                                   "requested finite limit."));
  }

  template <int dim, int spacedim>
  void
  register_linear_problem_operations()
  {
    using Adapter           = LinearAdapterFor<dim, spacedim>;
    using Problem           = ImmersX::PoissonSolver<dim, spacedim>;
    using Fields            = ImmersX::PoissonFields<dim, spacedim>;
    using ProblemHandleType = ImmersX::ProblemHandle<Adapter, Fields>;
    using AdapterHandle     = std::shared_ptr<Adapter>;
    const auto handle_name =
      "ImmersX::LinearProblemHandle<" + dimensions(dim, spacedim) + ">";
    coral::detail::set_type_alias<ProblemHandleType>(handle_name);
    coral::NodeObject::register_output_type<ProblemHandleType>();

    coral::RegistryMetadata add_metadata;
    add_metadata.operation    = "Add problem to linear execution";
    add_metadata.display_name = "Add problem";
    add_metadata.variant_name = "Poisson problem. " + dimensions(dim, spacedim);
    add_metadata.description =
      "Add a generic assembled Problem to a LinearAdapter.";
    add_metadata.class_name  = "LinearExecution";
    add_metadata.method_name = "add_problem";
    coral::register_function(operation_id("add_poisson", dim, spacedim),
                             [](AdapterHandle     &adapter,
                                const Problem     &problem,
                                const std::string &prefix) {
                               return adapter->add(problem, prefix);
                             })
      .input("adapter", "Adapter")
      .input("problem", "Problem")
      .input("prefix", "Prefix")
      .category("ImmersX/Linear execution")
      .metadata(add_metadata);

    coral::RegistryMetadata field_metadata;
    field_metadata.operation    = "Problem solution field";
    field_metadata.display_name = "Problem solution field";
    field_metadata.variant_name =
      "Poisson solution. " + dimensions(dim, spacedim);
    field_metadata.description =
      "Return the semantic solution field registered by a Problem handle.";
    field_metadata.class_name  = "PoissonProblem";
    field_metadata.method_name = "solution_field";
    coral::register_function(operation_id("solution_field", dim, spacedim),
                             [](const ProblemHandleType &handle) {
                               return handle.fields().solution;
                             })
      .input("handle", "Handle")
      .category("ImmersX/Linear execution")
      .metadata(field_metadata);

    coral::register_method(operation_id("Poisson", dim, spacedim) +
                             "::set_solution",
                           &Problem::set_solution)
      .receiver("problem", "Problem")
      .input("solution", "Solution")
      .display_name("Set Poisson solution")
      .description(
        "Distribute constraints and update ghost values from an external solution.")
      .category("ImmersX/Poisson");
  }

  template <int spacedim>
  inline void
  register_linear_execution_types()
  {
    using Adapter           = LinearAdapterFor<spacedim, spacedim>;
    using AdapterParameters = ImmersX::LinearAdapterParameters;
    using FieldVector       = ImmersXLA::MPI::Vector;
    using GlobalVector      = ImmersXLA::MPI::BlockVector;
    using AdapterHandle     = std::shared_ptr<Adapter>;
    using BulkField =
      ImmersX::Field<spacedim, spacedim, dealii::FEValuesExtractors::Scalar>;
    using LineField =
      ImmersX::Field<1, spacedim, dealii::FEValuesExtractors::Scalar>;
    using Constraint =
      std::decay_t<decltype(ImmersX::make_continuity_constraint(
        std::declval<const BulkField &>(),
        std::declval<const LineField &>(),
        std::declval<const LineField &>()))>;
    using ConstraintFields = ImmersX::ConstraintFields<LineField>;
    using ConstraintHandle = ImmersX::ProblemHandle<Adapter, ConstraintFields>;

    coral::detail::set_type_alias<Adapter>("ImmersX::LinearAdapter<" +
                                           std::to_string(spacedim) + ">");
    coral::detail::set_type_alias<AdapterHandle>("ImmersX::LinearExecution");
    coral::detail::set_type_alias<FieldVector>("ImmersX::LinearFieldVector");
    coral::detail::set_type_alias<GlobalVector>("ImmersX::LinearState");
    coral::detail::set_type_alias<Constraint>("ImmersX::ContinuityConstraint<" +
                                              std::to_string(spacedim) + ">");
    coral::detail::set_type_alias<ConstraintHandle>(
      "ImmersX::LinearConstraintHandle");

    coral::NodeObject::register_output_type<AdapterHandle>();
    coral::NodeObject::register_output_type<FieldVector>();
    coral::NodeObject::register_output_type<GlobalVector>();
    coral::NodeObject::register_output_type<Constraint>();
    coral::NodeObject::register_output_type<ConstraintHandle>();

    register_parameter_type<AdapterParameters>(
      "ImmersX::LinearAdapterParameters", "Linear solver parameters");
    register_parameter_type<ImmersX::OutputHandlerParameters>(
      "ImmersX::OutputHandlerParameters", "Output parameters");

    coral::RegistryMetadata adapter_metadata;
    adapter_metadata.operation    = "Create linear execution";
    adapter_metadata.display_name = "Linear execution";
    adapter_metadata.variant_name = "LinearAdapter";
    adapter_metadata.description =
      "Create the generic execution adapter for a composed linear system.";
    adapter_metadata.class_name  = "LinearExecution";
    adapter_metadata.method_name = "create";
    coral::register_function("ImmersX::create_linear_execution",
                             [](const AdapterParameters &parameters) {
                               return std::make_shared<Adapter>(parameters,
                                                                MPI_COMM_WORLD);
                             })
      .input("parameters", "Parameters")
      .category("ImmersX/Linear execution")
      .metadata(adapter_metadata);

    coral::RegistryMetadata constraint_metadata;
    constraint_metadata.operation    = "Continuity constraint";
    constraint_metadata.display_name = "Continuity constraint";
    constraint_metadata.variant_name = "Scalar fields";
    constraint_metadata.description =
      "Build a generic Lagrange-multiplier continuity Constraint.";
    constraint_metadata.class_name  = "Constraint";
    constraint_metadata.method_name = "continuity";
    coral::register_function("ImmersX::continuity_constraint",
                             [](const BulkField &bulk,
                                const LineField &line,
                                const LineField &multiplier) {
                               return ImmersX::make_continuity_constraint(
                                 bulk, line, multiplier);
                             })
      .input("left_field", "Left field")
      .input("right_field", "Right field")
      .input("multiplier_field", "Multiplier field")
      .category("ImmersX/Linear execution")
      .metadata(constraint_metadata);

    coral::RegistryMetadata constraint_add_metadata;
    constraint_add_metadata.operation    = "Add constraint to linear execution";
    constraint_add_metadata.display_name = "Add constraint";
    constraint_add_metadata.variant_name = "Lagrange-multiplier Constraint";
    constraint_add_metadata.description =
      "Add an Interaction or Constraint to a LinearAdapter.";
    constraint_add_metadata.class_name  = "LinearExecution";
    constraint_add_metadata.method_name = "add_constraint";
    coral::register_function("ImmersX::add_constraint",
                             [](AdapterHandle     &adapter,
                                const Constraint  &constraint,
                                const std::string &prefix) {
                               return adapter->add(constraint, prefix);
                             })
      .input("adapter", "Adapter")
      .input("constraint", "Constraint")
      .input("prefix", "Prefix")
      .category("ImmersX/Linear execution")
      .metadata(constraint_add_metadata);

    coral::RegistryMetadata multiplier_metadata;
    multiplier_metadata.operation    = "Constraint multiplier field";
    multiplier_metadata.display_name = "Constraint multiplier field";
    multiplier_metadata.variant_name = "Lagrange multiplier";
    multiplier_metadata.description =
      "Return the semantic multiplier field registered by a Constraint.";
    multiplier_metadata.class_name  = "Constraint";
    multiplier_metadata.method_name = "multiplier_field";
    coral::register_function("ImmersX::multiplier_field",
                             [](const ConstraintHandle &handle) {
                               return handle.fields().multiplier;
                             })
      .input("handle", "Handle")
      .category("ImmersX/Linear execution")
      .metadata(multiplier_metadata);

    coral::RegistryMetadata state_metadata;
    state_metadata.operation    = "Create linear state";
    state_metadata.display_name = "Linear state";
    state_metadata.variant_name = "Global block vector";
    state_metadata.description =
      "Allocate the execution state owned by a LinearAdapter.";
    state_metadata.class_name  = "LinearExecution";
    state_metadata.method_name = "create_state";
    coral::register_function("ImmersX::create_linear_state",
                             [](const AdapterHandle &adapter) {
                               return adapter->make_state();
                             })
      .input("adapter", "Adapter")
      .category("ImmersX/Linear execution")
      .metadata(state_metadata);

    coral::RegistryMetadata field_value_metadata;
    field_value_metadata.operation    = "Linear state field";
    field_value_metadata.display_name = "Linear state field";
    field_value_metadata.variant_name = "Distributed field vector";
    field_value_metadata.description =
      "Extract one semantic field vector from an execution state.";
    field_value_metadata.class_name  = "LinearExecution";
    field_value_metadata.method_name = "field";
    coral::register_function("ImmersX::field_values",
                             [](const AdapterHandle    &adapter,
                                const GlobalVector     &state,
                                const ImmersX::FieldId &field) {
                               return adapter->field(state, field);
                             })
      .input("adapter", "Adapter")
      .input("state", "State")
      .input("field", "Field")
      .category("ImmersX/Linear execution")
      .metadata(field_value_metadata);

    coral::register_function("ImmersX::solve_linear_state",
                             [](const AdapterHandle &adapter,
                                GlobalVector &state) { adapter->solve(state); })
      .input("adapter", "Adapter")
      .input("state", "State")
      .category("ImmersX/Linear execution")
      .metadata(method_metadata("Solve linear state",
                                "Solve",
                                "LinearAdapter",
                                "Solve the composed linear system.",
                                "LinearExecution",
                                "solve"));

    coral::register_function("ImmersX::evaluate_residual",
                             [](const AdapterHandle &adapter,
                                const GlobalVector  &state,
                                GlobalVector        &residual) {
                               adapter->evaluate_residual(state, residual);
                             })
      .input("adapter", "Adapter")
      .input("state", "State")
      .input("residual", "Residual")
      .category("ImmersX/Linear execution")
      .metadata(method_metadata("Evaluate linear residual",
                                "Evaluate residual",
                                "LinearAdapter",
                                "Evaluate the residual of a composed state.",
                                "LinearExecution",
                                "evaluate_residual"));

    coral::register_function("ImmersX::state_norm",
                             [](const GlobalVector &vector) {
                               return vector.l2_norm();
                             })
      .input("vector", "Vector")
      .category("ImmersX/Linear execution")
      .metadata(method_metadata("Linear state norm",
                                "State norm",
                                "Global block vector",
                                "Compute a distributed execution-state norm.",
                                "LinearState",
                                "norm"));

    coral::register_function("ImmersX::assert_finite_below",
                             &assert_finite_below)
      .input("value", "Value")
      .input("limit", "Limit")
      .category("ImmersX/Linear execution")
      .metadata(
        method_metadata("Assert finite below",
                        "Assert finite below",
                        "Scalar diagnostic",
                        "Require a finite scalar below a prescribed limit.",
                        "LinearExecution",
                        "assert_finite_below"));
  }
} // namespace ImmersX::Coral

#endif // immersx_coral_linear_execution_h
