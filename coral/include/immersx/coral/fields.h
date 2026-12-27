// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_fields_h
#define immersx_coral_fields_h

#include <immersx/coral/expressions.h>
#include <immersx/coral/functions.h>
#include <immersx/coral/spaces.h>
#include <immersx/core/boundary_conditions.h>

namespace ImmersX::Coral
{
  inline coral::RegistryMetadata
  field_metadata(const std::string &operation,
                 const std::string &field_kind,
                 const int          dim,
                 const int          spacedim)
  {
    coral::RegistryMetadata metadata;
    metadata.operation    = operation;
    metadata.display_name = field_kind;
    metadata.variant_name = field_kind + ". " + std::to_string(dim) + "D";
    if (dim != spacedim)
      metadata.variant_name += " in " + std::to_string(spacedim) + "D";
    metadata.description =
      "Describe a generic " + field_kind + " over the finite element space.";
    metadata.class_name  = "Field";
    metadata.method_name = field_kind == "Scalar field" ? "scalar" : "vector";
    return metadata;
  }

  template <int dim, int spacedim>
  inline void
  register_scalar_field_types()
  {
    using Space = ImmersX::FiniteElementSpaceView<dim, spacedim>;
    using Field =
      ImmersX::Field<dim, spacedim, dealii::FEValuesExtractors::Scalar>;

    coral::detail::set_type_alias<Field>(
      "ImmersX::Field<" + dimensions(dim, spacedim) + ",Scalar>");
    coral::NodeObject::register_output_type<Field>();

    const auto metadata =
      field_metadata("Scalar field", "Scalar field", dim, spacedim);
    coral::register_function(operation_id("scalar_field", dim, spacedim),
                             [](const Space &space, const std::string &name) {
                               return ImmersX::scalar_field(space, name);
                             })
      .input("space", "Space")
      .input("name", "Name")
      .category("ImmersX/Fields")
      .metadata(metadata);

    coral::RegistryMetadata registered_metadata = method_metadata(
      "Registered scalar field",
      "Registered scalar field",
      "Scalar field with semantic id. " + std::to_string(dim) + "D" +
        (dim == spacedim ? "" : " in " + std::to_string(spacedim) + "D"),
      "Bind a semantic FieldId to a scalar field description.",
      "FiniteElementSpace",
      "field");
    coral::register_function(
      operation_id("registered_scalar_field", dim, spacedim),
      [](const Space            &space,
         const ImmersX::FieldId &id,
         const std::string      &name) {
        return space.field(id, name, dealii::FEValuesExtractors::Scalar(0));
      })
      .input("space", "Space")
      .input("field", "Field")
      .input("name", "Name")
      .category("ImmersX/Fields")
      .metadata(registered_metadata);
  }

  template <int dim, int spacedim>
  inline void
  register_vector_field_types()
  {
    using Space = ImmersX::FiniteElementSpaceView<dim, spacedim>;
    using Field =
      ImmersX::Field<dim, spacedim, dealii::FEValuesExtractors::Vector>;

    coral::detail::set_type_alias<Field>(
      "ImmersX::Field<" + dimensions(dim, spacedim) + ",Vector>");
    coral::NodeObject::register_output_type<Field>();

    const auto metadata =
      field_metadata("Vector field", "Vector field", dim, spacedim);
    coral::register_function(operation_id("vector_field", dim, spacedim),
                             [](const Space &space, const std::string &name) {
                               return ImmersX::vector_field(space, name);
                             })
      .input("space", "Space")
      .input("name", "Name")
      .category("ImmersX/Fields")
      .metadata(metadata);
  }

  inline coral::RegistryMetadata
  boundary_condition_metadata(const std::string &operation,
                              const std::string &variant_name,
                              const std::string &description,
                              const int          dim,
                              const int          spacedim)
  {
    auto metadata =
      expression_metadata(operation, variant_name, description, dim, spacedim);
    metadata.class_name = "BoundaryConditions";
    if (operation == "Boundary conditions")
      metadata.method_name = "create";
    else if (operation == "Dirichlet boundary condition")
      metadata.method_name = "add_dirichlet";
    else if (operation == "Apply boundary conditions")
      metadata.method_name = "apply";
    return metadata;
  }

  template <int dim, int spacedim, typename Extractor>
  inline void
  register_boundary_condition_operations(const std::string &field_kind)
  {
    using Field      = ImmersX::Field<dim, spacedim, Extractor>;
    using Conditions = ImmersX::BoundaryConditions<dim, spacedim>;

    coral::register_function(
      operation_id("boundary_conditions", dim, spacedim, field_kind),
      [](const Field &field) { return Conditions(field); })
      .input("field", "Field")
      .category("ImmersX/Fields")
      .metadata(
        boundary_condition_metadata("Boundary conditions",
                                    field_kind + " field",
                                    "Select boundary conditions for a " +
                                      field_kind + " field.",
                                    dim,
                                    spacedim));
    coral::register_function(
      operation_id("apply_boundary_conditions", dim, spacedim, field_kind),
      [](const Conditions &conditions, const Field &field) {
        conditions.update(0.);
        return field;
      })
      .input("conditions", "Conditions")
      .input("field", "Field")
      .category("ImmersX/Fields")
      .metadata(boundary_condition_metadata(
        "Apply boundary conditions",
        field_kind + " field",
        "Apply the selected boundary conditions to a " + field_kind + " field.",
        dim,
        spacedim));
  }

  template <int dim, int spacedim>
  inline void
  register_boundary_condition_operations()
  {
    using Conditions = ImmersX::BoundaryConditions<dim, spacedim>;
    using Function   = ImmersX::Function<spacedim>;
    coral::detail::set_type_alias<Conditions>("ImmersX::BoundaryConditions<" +
                                              dimensions(dim, spacedim) + ">");
    coral::NodeObject::register_output_type<Conditions>();
    coral::register_function(operation_id("dirichlet", dim, spacedim),
                             [](const Conditions  &conditions,
                                const unsigned int boundary_id,
                                const Function    &function) {
                               auto result = conditions;
                               result.add_dirichlet(boundary_id,
                                                    function.value);
                               return result;
                             })
      .input("conditions", "Conditions")
      .input("boundary_id", "Boundary id")
      .input("function", "Function")
      .category("ImmersX/Fields")
      .metadata(boundary_condition_metadata(
        "Dirichlet boundary condition",
        "Scalar or vector field",
        "Add a Dirichlet boundary condition to the selected field.",
        dim,
        spacedim));
    register_boundary_condition_operations<dim,
                                           spacedim,
                                           dealii::FEValuesExtractors::Scalar>(
      "Scalar");
    register_boundary_condition_operations<dim,
                                           spacedim,
                                           dealii::FEValuesExtractors::Vector>(
      "Vector");
  }

  template <int dim, int spacedim>
  inline void
  register_field_types()
  {
    register_scalar_field_types<dim, spacedim>();
    register_vector_field_types<dim, spacedim>();
    register_field_observable_operations<dim, spacedim>();
    register_test_expression_operations<dim, spacedim>();
    register_boundary_condition_operations<dim, spacedim>();
    register_expression_algebra<dim, spacedim>();
  }
} // namespace ImmersX::Coral

#endif // immersx_coral_fields_h
