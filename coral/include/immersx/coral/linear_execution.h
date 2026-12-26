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
    using SolutionField     = typename Fields::ScalarField;
    using ProblemHandleType = ImmersX::ProblemHandle<Adapter, Fields>;
    using AdapterHandle     = std::shared_ptr<Adapter>;
    using Vector            = ImmersXLA::MPI::Vector;

    coral::detail::set_type_alias<Adapter>("ImmersX::LinearAdapter<2>");
    coral::detail::set_type_alias<AdapterHandle>("ImmersX::LinearExecution");
    coral::detail::set_type_alias<Vector>("ImmersX::LinearFieldVector");
    coral::NodeObject::register_output_type<AdapterHandle>();
    coral::NodeObject::register_output_type<Vector>();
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
    coral::register_function(
      operation_id("add_poisson", dim, spacedim),
      std::function<ProblemHandleType(
        AdapterHandle &, const Problem &, const std::string &)>(
        [](AdapterHandle     &adapter,
           const Problem     &problem,
           const std::string &prefix) {
          return (*adapter).add(problem, prefix);
        }))
      .input("adapter")
      .input("problem")
      .input("prefix")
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
    coral::register_function(
      operation_id("solution_field", dim, spacedim),
      std::function<SolutionField(const ProblemHandleType &)>(
        [](const ProblemHandleType &handle) {
          return handle.fields().solution;
        }))
      .input("handle")
      .metadata(field_metadata);

    coral::register_method(poisson_name<dim, spacedim>() + "::set_solution",
                           &Problem::set_solution)
      .receiver("problem")
      .input("solution");
  }

  template <int spacedim = 2>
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

    using ConstraintFactory = std::function<
      Constraint(const BulkField &, const LineField &, const LineField &)>;
    using AddConstraintFactory = std::function<ConstraintHandle(
      AdapterHandle &, const Constraint &, const std::string &)>;
    coral::NodeObject::register_output_type<AdapterHandle>();
    coral::NodeObject::register_output_type<FieldVector>();
    coral::NodeObject::register_output_type<GlobalVector>();
    coral::NodeObject::register_output_type<Constraint>();
    coral::NodeObject::register_output_type<ConstraintHandle>();

    register_parameter_type<AdapterParameters>(
      "ImmersX::LinearAdapterParameters");
    register_parameter_type<ImmersX::OutputHandlerParameters>(
      "ImmersX::OutputHandlerParameters");
    register_linear_output_handler_types<1, spacedim>();
    register_linear_output_handler_types<spacedim, spacedim>();

    coral::RegistryMetadata adapter_metadata;
    adapter_metadata.operation    = "Create linear execution";
    adapter_metadata.display_name = "Linear execution";
    adapter_metadata.variant_name = "LinearAdapter";
    adapter_metadata.description =
      "Create the generic execution adapter for a composed linear system.";
    adapter_metadata.class_name  = "LinearExecution";
    adapter_metadata.method_name = "create";
    coral::register_function(
      "ImmersX::create_linear_execution",
      std::function<AdapterHandle(const AdapterParameters &)>(
        [](const AdapterParameters &parameters) {
          return std::make_shared<Adapter>(parameters, MPI_COMM_WORLD);
        }))
      .input("parameters")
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
                             ConstraintFactory([](const BulkField &bulk,
                                                  const LineField &line,
                                                  const LineField &multiplier) {
                               return ImmersX::make_continuity_constraint(
                                 bulk, line, multiplier);
                             }))
      .input("left_field")
      .input("right_field")
      .input("multiplier_field")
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
                             AddConstraintFactory(
                               [](AdapterHandle     &adapter,
                                  const Constraint  &constraint,
                                  const std::string &prefix) {
                                 return (*adapter).add(constraint, prefix);
                               }))
      .input("adapter")
      .input("constraint")
      .input("prefix")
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
                             std::function<LineField(const ConstraintHandle &)>(
                               [](const ConstraintHandle &handle) {
                                 return handle.fields().multiplier;
                               }))
      .input("handle")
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
                             std::function<GlobalVector(const AdapterHandle &)>(
                               [](const AdapterHandle &adapter) {
                                 return adapter->make_state();
                               }))
      .input("adapter")
      .metadata(state_metadata);

    coral::RegistryMetadata field_value_metadata;
    field_value_metadata.operation    = "Linear state field";
    field_value_metadata.display_name = "Linear state field";
    field_value_metadata.variant_name = "Distributed field vector";
    field_value_metadata.description =
      "Extract one semantic field vector from an execution state.";
    field_value_metadata.class_name  = "LinearExecution";
    field_value_metadata.method_name = "field";
    coral::register_function(
      "ImmersX::field_values",
      std::function<FieldVector(
        const AdapterHandle &, const GlobalVector &, const ImmersX::FieldId &)>(
        [](const AdapterHandle    &adapter,
           const GlobalVector     &state,
           const ImmersX::FieldId &field) {
          return adapter->field(state, field);
        }))
      .input("adapter")
      .input("state")
      .input("field")
      .metadata(field_value_metadata);

    coral::register_function(
      "ImmersX::solve_linear_state",
      std::function<void(const AdapterHandle &, GlobalVector &)>(
        [](const AdapterHandle &adapter, GlobalVector &state) {
          adapter->solve(state);
        }))
      .input("adapter")
      .input("state")
      .metadata(method_metadata("Solve linear state",
                                "Solve",
                                "LinearAdapter",
                                "Solve the composed linear system.",
                                "LinearExecution",
                                "solve"));

    coral::register_function(
      "ImmersX::evaluate_residual",
      std::function<
        void(const AdapterHandle &, const GlobalVector &, GlobalVector &)>(
        [](const AdapterHandle &adapter,
           const GlobalVector  &state,
           GlobalVector        &residual) {
          adapter->evaluate_residual(state, residual);
        }))
      .input("adapter")
      .input("state")
      .input("residual")
      .metadata(method_metadata("Evaluate linear residual",
                                "Evaluate residual",
                                "LinearAdapter",
                                "Evaluate the residual of a composed state.",
                                "LinearExecution",
                                "evaluate_residual"));

    coral::register_function("ImmersX::state_norm",
                             std::function<double(const GlobalVector &)>(
                               [](const GlobalVector &vector) {
                                 return vector.l2_norm();
                               }))
      .input("vector")
      .metadata(method_metadata("Linear state norm",
                                "State norm",
                                "Global block vector",
                                "Compute a distributed execution-state norm.",
                                "LinearState",
                                "norm"));

    coral::register_function(
      "ImmersX::assert_finite_below",
      std::function<void(const double &, const double &)>(&assert_finite_below))
      .input("value")
      .input("limit")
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
