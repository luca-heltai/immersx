// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_expressions_h
#define immersx_coral_expressions_h

#include <immersx/coral/metadata.h>
#include <immersx/core/observable.h>

#include <type_traits>
#include <utility>

namespace ImmersX::Coral
{
  inline coral::RegistryMetadata
  field_observable_metadata(const std::string &operation,
                            const std::string &field_kind,
                            const std::string &observable_kind,
                            const int          dim,
                            const int          spacedim)
  {
    coral::RegistryMetadata metadata;
    metadata.operation    = operation;
    metadata.display_name = operation;
    metadata.variant_name =
      field_kind + " field · " + std::to_string(dim) + "D";
    if (dim != spacedim)
      metadata.variant_name += " in " + std::to_string(spacedim) + "D";
    metadata.description =
      "Apply " + observable_kind + " to a generic " + field_kind + " field.";
    metadata.class_name  = "Field";
    metadata.method_name = observable_kind;
    return metadata;
  }

  inline coral::RegistryMetadata
  expression_metadata(const std::string &operation,
                      const std::string &variant_name,
                      const std::string &description,
                      const int          dim,
                      const int          spacedim)
  {
    coral::RegistryMetadata metadata;
    metadata.operation    = operation;
    metadata.display_name = operation;
    metadata.variant_name = variant_name + ". " + std::to_string(dim) + "D";
    if (dim != spacedim)
      metadata.variant_name += " in " + std::to_string(spacedim) + "D";
    metadata.description = description;
    metadata.class_name  = "Expression";
    metadata.method_name = operation;
    return metadata;
  }

  template <int dim, int spacedim, typename Extractor, typename Function>
  inline void
  register_field_observable_operation(const std::string &field_kind,
                                      const std::string &operation,
                                      const std::string &observable_kind,
                                      Function           function)
  {
    using Field = ImmersX::Field<dim, spacedim, Extractor>;

    using Observable =
      std::decay_t<decltype(function(std::declval<const Field &>()))>;
    coral::detail::set_type_alias<Observable>(
      "ImmersX::Observable<" + dimensions(dim, spacedim) + "," + field_kind +
      "," + observable_kind + ">");
    coral::NodeObject::register_output_type<Observable>();
    coral::register_function(
      operation_id(observable_kind, dim, spacedim, field_kind),
      std::function<Observable(const Field &)>(function))
      .input("field")
      .metadata(field_observable_metadata(
        operation, field_kind, observable_kind, dim, spacedim));
  }

  template <int dim, int spacedim, typename Extractor>
  inline void
  register_field_observable_operations(const std::string &field_kind)
  {
    register_field_observable_operation<dim, spacedim, Extractor>(
      field_kind, "Value", "value", [](const auto &field) {
        return ImmersX::value(field);
      });
    register_field_observable_operation<dim, spacedim, Extractor>(
      field_kind, "Gradient", "gradient", [](const auto &field) {
        return ImmersX::gradient(field);
      });
  }

  template <int dim, int spacedim>
  inline void
  register_vector_field_observable_operations()
  {
    using Extractor = dealii::FEValuesExtractors::Vector;

    register_field_observable_operation<dim, spacedim, Extractor>(
      "Vector", "Divergence", "divergence", [](const auto &field) {
        return ImmersX::divergence(field);
      });
    register_field_observable_operation<dim, spacedim, Extractor>(
      "Vector",
      "Symmetric gradient",
      "symmetric_gradient",
      [](const auto &field) { return ImmersX::symmetric_gradient(field); });
    if constexpr (spacedim > 1)
      register_field_observable_operation<dim, spacedim, Extractor>(
        "Vector", "Curl", "curl", [](const auto &field) {
          return ImmersX::curl(field);
        });
  }

  template <int dim, int spacedim>
  inline void
  register_field_observable_operations()
  {
    register_field_observable_operations<dim,
                                         spacedim,
                                         dealii::FEValuesExtractors::Scalar>(
      "Scalar");
    register_field_observable_operations<dim,
                                         spacedim,
                                         dealii::FEValuesExtractors::Vector>(
      "Vector");
    register_vector_field_observable_operations<dim, spacedim>();
  }

  template <int dim, int spacedim, typename Extractor, typename Function>
  inline void
  register_test_expression_operation(const std::string &field_kind,
                                     const std::string &operation,
                                     const std::string &observable_kind,
                                     Function           function)
  {
    using Field = ImmersX::Field<dim, spacedim, Extractor>;
    using Test =
      std::decay_t<decltype(ImmersX::test(std::declval<const Field &>()))>;
    using Expression =
      std::decay_t<decltype(function(std::declval<const Test &>()))>;

    const auto type_name = [&] {
      auto result = "ImmersX::TestExpression<" + dimensions(dim, spacedim) +
                    "," + field_kind;
      if (observable_kind != "value")
        result += "," + observable_kind;
      return result + ">";
    }();
    coral::detail::set_type_alias<Expression>(type_name);
    coral::NodeObject::register_output_type<Expression>();
    coral::register_function(
      operation_id("test_" + observable_kind, dim, spacedim, field_kind),
      std::function<Expression(const Test &)>(function))
      .input("expression")
      .metadata(expression_metadata(operation,
                                    field_kind + " test expression",
                                    "Apply " + observable_kind +
                                      " to a test expression.",
                                    dim,
                                    spacedim));
  }

  template <int dim, int spacedim, typename Extractor>
  inline void
  register_test_expression_operations(const std::string &field_kind)
  {
    using Field = ImmersX::Field<dim, spacedim, Extractor>;
    using Test =
      std::decay_t<decltype(ImmersX::test(std::declval<const Field &>()))>;

    coral::detail::set_type_alias<Test>("ImmersX::TestExpression<" +
                                        dimensions(dim, spacedim) + "," +
                                        field_kind + ">");
    coral::NodeObject::register_output_type<Test>();
    coral::register_function(operation_id("test", dim, spacedim, field_kind),
                             std::function<Test(const Field &)>(
                               [](const Field &field) {
                                 return ImmersX::test(field);
                               }))
      .input("field")
      .metadata(
        expression_metadata("Test",
                            field_kind + " test expression",
                            "Create the residual test expression for a " +
                              field_kind + " field.",
                            dim,
                            spacedim));

    register_test_expression_operation<dim, spacedim, Extractor>(
      field_kind, "Value", "value", [](const auto &expression) {
        return ImmersX::value(expression);
      });
    register_test_expression_operation<dim, spacedim, Extractor>(
      field_kind, "Gradient", "gradient", [](const auto &expression) {
        return ImmersX::gradient(expression);
      });
  }

  template <int dim, int spacedim>
  inline void
  register_vector_test_expression_operations()
  {
    using Extractor = dealii::FEValuesExtractors::Vector;

    register_test_expression_operation<dim, spacedim, Extractor>(
      "Vector", "Divergence", "divergence", [](const auto &expression) {
        return ImmersX::divergence(expression);
      });
    register_test_expression_operation<dim, spacedim, Extractor>(
      "Vector",
      "Symmetric gradient",
      "symmetric_gradient",
      [](const auto &expression) {
        return ImmersX::symmetric_gradient(expression);
      });
    if constexpr (spacedim > 1)
      register_test_expression_operation<dim, spacedim, Extractor>(
        "Vector", "Curl", "curl", [](const auto &expression) {
          return ImmersX::curl(expression);
        });
  }

  template <int dim, int spacedim>
  inline void
  register_test_expression_operations()
  {
    register_test_expression_operations<dim,
                                        spacedim,
                                        dealii::FEValuesExtractors::Scalar>(
      "Scalar");
    register_test_expression_operations<dim,
                                        spacedim,
                                        dealii::FEValuesExtractors::Vector>(
      "Vector");
    register_vector_test_expression_operations<dim, spacedim>();
  }

  template <typename Expression>
  inline void
  register_scaled_expression(const std::string &id,
                             const std::string &variant_name,
                             const std::string &description,
                             const int          dim,
                             const int          spacedim)
  {
    using Scaled = std::decay_t<decltype(std::declval<double>() *
                                         std::declval<const Expression &>())>;
    coral::register_function(id,
                             std::function<Scaled(double, const Expression &)>(
                               [](const double      coefficient,
                                  const Expression &expression) {
                                 return coefficient * expression;
                               }))
      .input("coefficient")
      .input("term")
      .metadata(expression_metadata(
        "Scale term", variant_name, description, dim, spacedim));
  }

  template <int dim, int spacedim, typename Extractor>
  inline void
  register_nonlinear_product_operation(const std::string &field_kind)
  {
    using Field = ImmersX::Field<dim, spacedim, Extractor>;
    using Gradient =
      std::decay_t<decltype(ImmersX::gradient(std::declval<const Field &>()))>;
    using Product = std::decay_t<decltype(std::declval<const Gradient &>() *
                                          std::declval<const Field &>())>;

    const auto variant_name = field_kind + " gradient times field";
    coral::detail::set_type_alias<Product>("ImmersX::NonlinearProduct<" +
                                           dimensions(dim, spacedim) + "," +
                                           field_kind + ">");
    coral::NodeObject::register_output_type<Product>();
    coral::register_function(
      operation_id("nonlinear_product", dim, spacedim, field_kind),
      std::function<Product(const Gradient &, const Field &)>(
        [](const Gradient &gradient, const Field &field) {
          return gradient * field;
        }))
      .input("gradient")
      .input("field")
      .metadata(expression_metadata(
        "Nonlinear product",
        variant_name,
        "Build the nonlinear gradient-times-field term used by convection.",
        dim,
        spacedim));
    register_scaled_expression<Product>(
      operation_id("scale_product", dim, spacedim, field_kind),
      variant_name,
      "Scale the nonlinear gradient-times-field term.",
      dim,
      spacedim);
  }

  template <int dim, int spacedim, typename Extractor>
  inline void
  register_expression_algebra(const std::string &field_kind)
  {
    using Field = ImmersX::Field<dim, spacedim, Extractor>;
    using Value =
      std::decay_t<decltype(ImmersX::value(std::declval<const Field &>()))>;
    using Gradient =
      std::decay_t<decltype(ImmersX::gradient(std::declval<const Field &>()))>;

    register_scaled_expression<Value>(
      operation_id("scale_value", dim, spacedim, field_kind),
      field_kind + " value",
      "Scale a field value expression.",
      dim,
      spacedim);
    register_scaled_expression<Gradient>(
      operation_id("scale_gradient", dim, spacedim, field_kind),
      field_kind + " gradient",
      "Scale a field gradient expression.",
      dim,
      spacedim);
    register_nonlinear_product_operation<dim, spacedim, Extractor>(field_kind);
  }

  template <int dim, int spacedim>
  inline void
  register_expression_algebra()
  {
    register_expression_algebra<dim,
                                spacedim,
                                dealii::FEValuesExtractors::Scalar>("Scalar");
    register_expression_algebra<dim,
                                spacedim,
                                dealii::FEValuesExtractors::Vector>("Vector");
  }
} // namespace ImmersX::Coral

#endif // immersx_coral_expressions_h
