// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_register_h
#define immersx_coral_register_h

#include <deal.II/base/config.h>

#include <deal.II/base/exceptions.h>
#include <deal.II/base/function_parser.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/numbers.h>
#include <deal.II/base/parameter_acceptor.h>

#include <deal.II/grid/tria.h>

#ifdef DEAL_II_WITH_VTK
#  if DEAL_II_VERSION_GTE(9, 8, 0)
#    include <deal.II/vtk/utilities.h>
#  else
#    include <immersx/compatibility/dealii_9_8/vtk/utilities.h>
#  endif
#endif

#include <coral.h>
#include <coral_log.h>
#include <coral_network.h>
#include <coral_plugin.h>
#include <immersx/coral/coupled_poisson_elasticity.h>
#include <immersx/coral/fiber_reinforced_elastodynamics.h>
#include <immersx/coral/ida_elastodynamics.h>
#include <immersx/coral/reduced_poisson.h>
#include <immersx/core/boundary_conditions.h>
#include <immersx/core/constraint.h>
#include <immersx/core/fe_space.h>
#include <immersx/core/linear_adapter.h>
#include <immersx/core/observable.h>
#include <immersx/io/output_handler.h>
#include <immersx/io/utils.h>
#include <immersx/physics/elastic_static.h>
#include <immersx/physics/elastodynamics.h>
#include <immersx/physics/fiber_reinforced_elastodynamics.h>
#include <immersx/physics/modulated_parsed_function.h>
#include <immersx/physics/poisson.h>
#include <immersx/physics/poisson_residual.h>
#include <nlohmann/json.hpp>

#include <cmath>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ImmersX
{
  template <int spacedim>
  using FunctionHandle = std::shared_ptr<const dealii::Function<spacedim>>;

  template <int spacedim>
  struct Function
  {
    using DealiiFunction = dealii::Function<spacedim>;
    using FunctionHandle = ImmersX::FunctionHandle<spacedim>;

    FunctionHandle value;
  };
} // namespace ImmersX

namespace ImmersX::Coral
{
  using json = nlohmann::json;

  inline std::string
  dimensions(const int dim, const int spacedim)
  {
    return std::to_string(dim) + "," + std::to_string(spacedim);
  }


  /** Stable node identity, independent of labels and compiler type names. */
  inline std::string
  operation_id(const std::string &operation,
               const int          dim,
               const int          spacedim,
               const std::string &kind = {})
  {
    return "ImmersX::" + operation + "<" + dimensions(dim, spacedim) +
           (kind.empty() ? "" : "," + kind) + ">";
  }
  inline coral::RegistryMetadata
  method_metadata(const std::string &operation,
                  const std::string &display_name,
                  const std::string &variant_name,
                  const std::string &description,
                  const std::string &class_name,
                  const std::string &method_name)
  {
    return coral::RegistryMetadata{operation,
                                   display_name,
                                   variant_name,
                                   description,
                                   class_name,
                                   method_name};
  }

  inline coral::RegistryMetadata
  finite_element_space_metadata(const std::string &problem_name,
                                const int          dim,
                                const int          spacedim)
  {
    coral::RegistryMetadata metadata;
    metadata.operation    = "Finite element space";
    metadata.display_name = "Finite element space";
    metadata.variant_name = problem_name + ". " + std::to_string(dim) + "D";
    if (dim != spacedim)
      metadata.variant_name += " in " + std::to_string(spacedim) + "D";
    metadata.description =
      "Extract the finite element space from the " + problem_name + " problem.";
    metadata.class_name  = "FiniteElementSpace";
    metadata.method_name = "view";
    return metadata;
  }

  template <int dim, int spacedim>
  inline void
  register_finite_element_space_type()
  {
    using Space = ImmersX::FiniteElementSpaceView<dim, spacedim>;
    coral::detail::set_type_alias<Space>("ImmersX::FiniteElementSpaceView<" +
                                         dimensions(dim, spacedim) + ">");
    coral::NodeObject::register_output_type<Space>();
  }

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

    register_finite_element_space_type<dim, spacedim>();
    coral::detail::set_type_alias<Field>(
      "ImmersX::Field<" + dimensions(dim, spacedim) + ",Scalar>");
    coral::NodeObject::register_output_type<Field>();

    const auto metadata =
      field_metadata("Scalar field", "Scalar field", dim, spacedim);
    coral::register_function(
      operation_id("scalar_field", dim, spacedim),
      std::function<Field(const Space &, const std::string &)>(
        [](const Space &space, const std::string &name) {
          return ImmersX::scalar_field(space, name);
        }))
      .input("space")
      .input("name")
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
      std::function<
        Field(const Space &, const ImmersX::FieldId &, const std::string &)>(
        [](const Space            &space,
           const ImmersX::FieldId &id,
           const std::string      &name) {
          return space.field(id, name, dealii::FEValuesExtractors::Scalar(0));
        }))
      .input("space")
      .input("field")
      .input("name")
      .metadata(registered_metadata);
  }

  template <int dim, int spacedim>
  inline void
  register_vector_field_types()
  {
    using Space = ImmersX::FiniteElementSpaceView<dim, spacedim>;
    using Field =
      ImmersX::Field<dim, spacedim, dealii::FEValuesExtractors::Vector>;

    register_finite_element_space_type<dim, spacedim>();
    coral::detail::set_type_alias<Field>(
      "ImmersX::Field<" + dimensions(dim, spacedim) + ",Vector>");
    coral::NodeObject::register_output_type<Field>();

    const auto metadata =
      field_metadata("Vector field", "Vector field", dim, spacedim);
    coral::register_function(
      operation_id("vector_field", dim, spacedim),
      std::function<Field(const Space &, const std::string &)>(
        [](const Space &space, const std::string &name) {
          return ImmersX::vector_field(space, name);
        }))
      .input("space")
      .input("name")
      .metadata(metadata);
  }

  template <int dim, int spacedim>
  inline void
  register_field_observable_operations();

  template <int dim, int spacedim>
  inline void
  register_expression_algebra();

  template <int dim, int spacedim>
  inline void
  register_test_expression_operations();

  template <int dim, int spacedim>
  inline void
  register_boundary_condition_operations();

  template <int spacedim>
  inline void
  register_function_types();

  template <typename Parameters>
  void
  register_parameter_type(const std::string &type_name);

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

  inline std::string
  function_parser_constants()
  {
    std::ostringstream constants;
    constants << std::setprecision(std::numeric_limits<double>::max_digits10)
              << "E=" << dealii::numbers::E << ",PI=" << dealii::numbers::PI;
    return constants.str();
  }

  template <int spacedim>
  inline void
  register_function_types()
  {
    using Function       = ImmersX::Function<spacedim>;
    using ParsedFunction = ImmersX::ModulatedParsedFunction<spacedim>;

    coral::detail::set_type_alias<Function>("ImmersX::Function<" +
                                            std::to_string(spacedim) + ">");
    coral::NodeObject::register_output_type<Function>();
    register_parameter_type<ParsedFunction>(
      "ImmersX::ModulatedParsedFunction<" + std::to_string(spacedim) + ">");
    coral::register_function(
      "ImmersX::constant<" + std::to_string(spacedim) + ">",
      std::function<Function(double)>([](const double value) {
        return Function{
          std::make_shared<const dealii::Functions::ConstantFunction<spacedim>>(
            value)};
      }))
      .input("value")
      .metadata(method_metadata("Constant function",
                                "Constant function",
                                std::to_string(spacedim) + "D",
                                "Create a scalar constant function.",
                                "Function",
                                "constant"));
    coral::register_function(
      "ImmersX::vector_constant<" + std::to_string(spacedim) + ">",
      std::function<Function(const std::vector<double> &)>(
        [](const std::vector<double> &values) {
          return Function{std::make_shared<
            const dealii::Functions::ConstantFunction<spacedim>>(values)};
        }))
      .input("values")
      .metadata(method_metadata("Constant function",
                                "Constant function",
                                std::to_string(spacedim) + "D vector",
                                "Create a vector-valued constant function.",
                                "Function",
                                "constant"));
    coral::register_function(
      "ImmersX::parsed_function<" + std::to_string(spacedim) + ">",
      std::function<Function(const std::string &)>(
        [](const std::string &expression) {
          using FunctionParser = dealii::FunctionParser<spacedim>;
          return Function{std::make_shared<const FunctionParser>(
            expression,
            function_parser_constants(),
            FunctionParser::default_variable_names() + ",t")};
        }))
      .input("expression")
      .metadata(
        method_metadata("Parsed function",
                        "Parsed function",
                        "Expression. " + std::to_string(spacedim) + "D",
                        "Create a scalar parsed function from one expression.",
                        "Function",
                        "parsed"));
    coral::register_function("ImmersX::parameterized_function<" +
                               std::to_string(spacedim) + ">",
                             std::function<Function(const ParsedFunction &)>(
                               [](const ParsedFunction &function) {
                                 return Function{function.function_handle()};
                               }))
      .input("function")
      .metadata(method_metadata(
        "Parsed function",
        "Parsed function",
        "Parameterized. " + std::to_string(spacedim) + "D",
        "Expose a parameterized ModulatedParsedFunction as a function.",
        "Function",
        "parsed"));
  }

  template <int dim, int spacedim, typename Extractor>
  inline void
  register_boundary_condition_operations(const std::string &field_kind)
  {
    using Field      = ImmersX::Field<dim, spacedim, Extractor>;
    using Conditions = ImmersX::BoundaryConditions<dim, spacedim>;

    coral::register_function(
      operation_id("boundary_conditions", dim, spacedim, field_kind),
      std::function<Conditions(const Field &)>(
        [](const Field &field) { return Conditions(field); }))
      .input("field")
      .metadata(
        boundary_condition_metadata("Boundary conditions",
                                    field_kind + " field",
                                    "Select boundary conditions for a " +
                                      field_kind + " field.",
                                    dim,
                                    spacedim));
    coral::register_function(
      operation_id("apply_boundary_conditions", dim, spacedim, field_kind),
      std::function<Field(const Conditions &, const Field &)>(
        [](const Conditions &conditions, const Field &field) {
          conditions.update(0.);
          return field;
        }))
      .input("conditions")
      .input("field")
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
    coral::register_function(
      operation_id("dirichlet", dim, spacedim),
      std::function<
        Conditions(const Conditions &, const unsigned int, const Function &)>(
        [](const Conditions  &conditions,
           const unsigned int boundary_id,
           const Function    &function) {
          auto result = conditions;
          result.add_dirichlet(boundary_id, function.value);
          return result;
        }))
      .input("conditions")
      .input("boundary_id")
      .input("function")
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

  inline void
  register_common_types()
  {
    coral::detail::set_type_alias<unsigned int>("unsigned int");
    coral::detail::set_type_alias<std::string>("std::string");
    coral::detail::set_type_alias<std::vector<double>>("std::vector<double>");
    coral::detail::set_type_alias<ImmersX::FieldId>("ImmersX::FieldId");
    coral::detail::set_type_alias<dealii::ParameterAcceptor>(
      "dealii::ParameterAcceptor");

    coral::NodeObject::register_abstract_type<dealii::ParameterAcceptor>();

    coral::NodeObject::register_elementary_type<std::string>();
    coral::NodeObject::register_elementary_type<bool>();
    coral::NodeObject::register_elementary_type<int>();
    coral::NodeObject::register_elementary_type<unsigned int>();
    coral::NodeObject::register_elementary_type<double>();
    coral::NodeObject::register_elementary_type<std::vector<double>>();
    coral::NodeObject::register_output_type<ImmersX::FieldId>();
    coral::Network::register_node();
  }

#ifdef DEAL_II_WITH_VTK
  template <int dim, int spacedim>
  inline void
  register_vtk_types()
  {
    using Triangulation = dealii::Triangulation<dim, spacedim>;
    using Writer        = void (*)(const std::string &,
                            const Triangulation &,
                            const std::string &,
                            const std::string &,
                            const std::string &);

    const std::string triangulation_name = "dealii::Triangulation<" +
                                           std::to_string(dim) + ", " +
                                           std::to_string(spacedim) + ">";
    coral::register_constructor<Triangulation>(triangulation_name);

#  if DEAL_II_VERSION_GTE(9, 8, 0)
    const Writer writer = &dealii::VTKWrappers::write_vtk<dim, spacedim>;
#  else
    const Writer writer = &ImmersX::VTKWrappers::write_vtk<dim, spacedim>;
#  endif

    const auto dimension_name =
      std::to_string(dim) + "D" +
      (dim == spacedim ? "" : " in " + std::to_string(spacedim) + "D");

    const auto metadata = [dimension_name](const std::string &variant) {
      coral::RegistryMetadata fields;
      fields.operation    = "Write VTK";
      fields.display_name = "Write VTK";
      fields.variant_name = variant + ". " + dimension_name;
      fields.description  = "Write a deal.II triangulation to a VTK file.";
      return fields;
    };

    coral::register_function(operation_id("write_vtk_all_ids", dim, spacedim),
                             std::function<void(const std::string &,
                                                const Triangulation &,
                                                const std::string &,
                                                const std::string &,
                                                const std::string &)>(writer))
      .input("vtk_filename")
      .input("triangulation")
      .input("material_id_field")
      .input("boundary_id_field")
      .input("manifold_id_field")
      .metadata(metadata("All id fields"));

    coral::register_function(
      operation_id("write_vtk", dim, spacedim),
      std::function<void(const std::string &, const Triangulation &)>(
        [writer](const std::string &vtk_filename, const Triangulation &tria) {
          writer(vtk_filename, tria, "", "", "");
        }))
      .input("vtk_filename")
      .input("triangulation")
      .metadata(metadata("Default id fields"));

    coral::register_function(
      operation_id("write_vtk_material", dim, spacedim),
      std::function<
        void(const std::string &, const Triangulation &, const std::string &)>(
        [writer](const std::string   &vtk_filename,
                 const Triangulation &tria,
                 const std::string   &material_id_field) {
          writer(vtk_filename, tria, material_id_field, "", "");
        }))
      .input("vtk_filename")
      .input("triangulation")
      .input("material_id_field")
      .metadata(metadata("Material id field"));

    coral::register_function(
      operation_id("write_vtk_material_boundary", dim, spacedim),
      std::function<void(const std::string &,
                         const Triangulation &,
                         const std::string &,
                         const std::string &)>(
        [writer](const std::string   &vtk_filename,
                 const Triangulation &tria,
                 const std::string   &material_id_field,
                 const std::string   &boundary_id_field) {
          writer(vtk_filename, tria, material_id_field, boundary_id_field, "");
        }))
      .input("vtk_filename")
      .input("triangulation")
      .input("material_id_field")
      .input("boundary_id_field")
      .metadata(metadata("Material and boundary id fields"));
  }
#endif

  template <int dim, int spacedim>
  inline std::string
  poisson_parameters_name()
  {
    return "ImmersX::PoissonParameters<" + dimensions(dim, spacedim) + ">";
  }

  template <int dim, int spacedim>
  inline std::string
  poisson_name()
  {
    return "ImmersX::Poisson<" + dimensions(dim, spacedim) + ">";
  }

  template <int dim, int spacedim>
  double
  poisson_solution_l2_norm(const ImmersX::PoissonSolver<dim, spacedim> &problem)
  {
    return problem.solution_l2_norm();
  }

  template <int dim, int spacedim>
  bool
  poisson_solution_is_finite(
    const ImmersX::PoissonSolver<dim, spacedim> &problem)
  {
    return problem.solution_is_finite();
  }

  // All acceptors share the deal.II registry and its current subsection,
  // even when different nodes read different parameter files.
  inline constexpr char parameter_acceptor_mutex[] =
    "dealii::ParameterAcceptor";

  inline void
  initialize_parameter_file(const std::string &file_name)
  {
    const auto communicator = MPI_COMM_WORLD;
    const auto rank = dealii::Utilities::MPI::this_mpi_process(communicator);
    const std::filesystem::path parameter_path(file_name);
    auto                        used_parameter_path = parameter_path;
    used_parameter_path.replace_filename(parameter_path.stem().string() +
                                         "_used" +
                                         parameter_path.extension().string());

    bool file_exists = false;
    if (rank == 0)
      file_exists = std::filesystem::exists(parameter_path);

    file_exists =
      dealii::Utilities::MPI::broadcast(communicator, file_exists, 0);
    if (file_exists)
      {
        // Keep ImmersX's two-pass initialization and its normal exception
        // behavior for unreadable or invalid existing files.
        ImmersX::initialize_parameters(file_name, used_parameter_path.string());
        return;
      }

    std::string directory_error;
    if (rank == 0)
      try
        {
          const auto parent = parameter_path.parent_path();
          if (!parent.empty())
            std::filesystem::create_directories(parent);
        }
      catch (const std::filesystem::filesystem_error &error)
        {
          directory_error = error.what();
        }

    directory_error =
      dealii::Utilities::MPI::broadcast(communicator, directory_error, 0);
    AssertThrow(directory_error.empty(),
                dealii::ExcMessage(
                  "Could not create the parent directory for Coral parameter "
                  "file '" +
                  file_name + "': " + directory_error));

    if (rank == 0)
      {
        try
          {
            ImmersX::initialize_parameters(file_name);
          }
        catch (const dealii::ExcMessage &error)
          {
            // ImmersX deliberately throws after generating a missing input
            // file. Continue only for that documented first-run exception;
            // declaration and generation errors remain errors.
            const std::string message = error.what();
            AssertThrow(message.find("We created it for you.") !=
                          std::string::npos,
                        dealii::ExcMessage(message));
          }
      }

#ifdef DEAL_II_WITH_MPI
    AssertThrowMPI(MPI_Barrier(communicator));
#endif

    // Parse the generated file in the same execution, including on rank zero,
    // using ImmersX's two-pass initialization.
    ImmersX::initialize_parameters(file_name, used_parameter_path.string());
  }

  template <std::size_t>
  using parameter_acceptor_reference = dealii::ParameterAcceptor &;

  template <std::size_t... I>
  void
  register_initialize_parameters(std::index_sequence<I...>)
  {
    using Function = std::function<void(parameter_acceptor_reference<I>...,
                                        const std::string &)>;

    Function function = [](parameter_acceptor_reference<I>... parameters,
                           const std::string &file_name) {
      (static_cast<void>(parameters), ...);
      initialize_parameter_file(file_name);
    };

    auto registration =
      coral::register_function("ImmersX::initialize_parameters<" +
                                 std::to_string(sizeof...(I)) + ">",
                               function);
    (registration.input("parameter_" + std::to_string(I + 1)), ...);
    registration.input("parameter_file").mutex(parameter_acceptor_mutex);

    coral::RegistryMetadata metadata;
    metadata.operation    = "Initialize parameters";
    metadata.display_name = "Initialize parameters";
    metadata.variant_name =
      std::to_string(sizeof...(I)) +
      (sizeof...(I) == 1 ? " parameter object" : " parameter objects");
    metadata.description =
      "Initialize all live ParameterAcceptor objects from a parameter file.";

    registration.metadata(metadata);
  }

  template <std::size_t... Arity>
  void
  register_initialize_parameter_families(std::index_sequence<Arity...>)
  {
    (register_initialize_parameters(std::make_index_sequence<Arity + 1>{}),
     ...);
  }

  inline void
  register_initialize_parameter_types()
  {
    register_initialize_parameter_families(std::make_index_sequence<8>{});
  }

  template <typename Parameters>
  void
  register_parameter_type(const std::string &type_name)
  {
    static_assert(std::is_base_of_v<dealii::ParameterAcceptor, Parameters>,
                  "Coral parameter types must derive from ParameterAcceptor.");

    coral::register_constructor<Parameters, const std::string &>(type_name)
      .input("subsection")
      .mutex(parameter_acceptor_mutex);
    coral::NodeObject::register_base<Parameters, dealii::ParameterAcceptor>();
  }

  inline void
  assert_finite_below(const double value, const double limit)
  {
    AssertThrow(std::isfinite(value) && value < limit,
                dealii::ExcMessage("The supplied residual is not below the "
                                   "requested finite limit."));
  }

  template <int dim, int spacedim>
  void
  register_owned_finite_element_space_types()
  {
    using Parameters = ImmersX::FiniteElementSpaceParameters<dim, spacedim>;
    using Space      = ImmersX::FiniteElementSpace<dim, spacedim>;
    using View       = ImmersX::FiniteElementSpaceView<dim, spacedim>;
    using OwnedSpace = std::shared_ptr<Space>;

    const auto parameter_name = "ImmersX::FiniteElementSpaceParameters<" +
                                dimensions(dim, spacedim) + ">";
    register_parameter_type<Parameters>(parameter_name);

    const auto space_name =
      "ImmersX::FiniteElementSpace<" + dimensions(dim, spacedim) + ">";
    coral::detail::set_type_alias<Space>(space_name);
    coral::detail::set_type_alias<OwnedSpace>(
      "ImmersX::OwnedFiniteElementSpace<" + dimensions(dim, spacedim) + ">");
    coral::NodeObject::register_output_type<OwnedSpace>();

    coral::RegistryMetadata create_metadata;
    create_metadata.operation    = "Create finite element space";
    create_metadata.display_name = "Create finite element space";
    create_metadata.variant_name =
      "From finite element space view. " + dimensions(dim, spacedim);
    create_metadata.description =
      "Create an owning finite element space on an existing geometry.";
    create_metadata.class_name  = "FiniteElementSpace";
    create_metadata.method_name = "create";
    coral::register_function(
      operation_id("space_from_view", dim, spacedim),
      std::function<OwnedSpace(const View &, const Parameters &)>(
        [](const View &view, const Parameters &parameters) {
          return std::make_shared<Space>(view.distributed_triangulation(),
                                         parameters);
        }))
      .input("source")
      .input("parameters")
      .metadata(create_metadata);

    coral::RegistryMetadata view_metadata;
    view_metadata.operation    = "Finite element space";
    view_metadata.display_name = "Finite element space";
    view_metadata.variant_name =
      "Owning space view. " + dimensions(dim, spacedim);
    view_metadata.description =
      "Expose the non-owning view of an owning finite element space.";
    view_metadata.class_name  = "FiniteElementSpace";
    view_metadata.method_name = "view";
    coral::register_function(operation_id("space_view", dim, spacedim),
                             std::function<View(const OwnedSpace &)>(
                               [](const OwnedSpace &space) {
                                 return space->view();
                               }))
      .input("space")
      .metadata(view_metadata);
  }

  template <int dim, int spacedim>
  using LinearAdapterFor =
    ImmersX::LinearAdapter<ImmersXLA::MPI::Vector, ImmersXLA::MPI::BlockVector>;

  template <typename Adapter, typename GlobalVector, typename FieldVector>
  class LinearStateAccessor : public ImmersX::StateAccessor<FieldVector>
  {
  public:
    LinearStateAccessor(const Adapter &adapter, const GlobalVector &state)
      : adapter_(adapter)
      , state_(state)
    {}

    const FieldVector &
    field(const ImmersX::FieldId field_id, const double) const override
    {
      return adapter_.field(state_, field_id);
    }

  private:
    const Adapter      &adapter_;
    const GlobalVector &state_;
  };

  template <int dim, int spacedim>
  void
  write_linear_output(
    const std::shared_ptr<
      ImmersX::OutputHandler<dim, spacedim, ImmersXLA::MPI::Vector>> &output,
    const std::shared_ptr<LinearAdapterFor<dim, spacedim>>           &adapter,
    const ImmersXLA::MPI::BlockVector                                &state,
    const double                                                      time)
  {
    LinearStateAccessor<LinearAdapterFor<dim, spacedim>,
                        ImmersXLA::MPI::BlockVector,
                        ImmersXLA::MPI::Vector>
      accessor(*adapter, state);
    output->write(accessor, time);
  }

  template <int dim, int spacedim>
  void
  register_linear_output_handler_types()
  {
    using Adapter       = LinearAdapterFor<dim, spacedim>;
    using AdapterHandle = std::shared_ptr<Adapter>;
    using FieldVector   = ImmersXLA::MPI::Vector;
    using GlobalVector  = ImmersXLA::MPI::BlockVector;
    using Parameters    = ImmersX::OutputHandlerParameters;
    using Handler       = ImmersX::OutputHandler<dim, spacedim, FieldVector>;
    using HandlerHandle = std::shared_ptr<Handler>;
    using Space         = ImmersX::FiniteElementSpaceView<dim, spacedim>;
    using ScalarField =
      ImmersX::Field<dim, spacedim, dealii::FEValuesExtractors::Scalar>;
    using VectorField =
      ImmersX::Field<dim, spacedim, dealii::FEValuesExtractors::Vector>;

    const auto handler_name =
      "ImmersX::OutputHandler<" + dimensions(dim, spacedim) + ">";
    coral::detail::set_type_alias<Handler>(handler_name);
    coral::detail::set_type_alias<HandlerHandle>(
      "ImmersX::OutputHandlerHandle<" + dimensions(dim, spacedim) + ">");
    coral::NodeObject::register_output_type<HandlerHandle>();

    const auto create_metadata = method_metadata(
      "Create output handler",
      "Output handler",
      "Semantic FE output. " + dimensions(dim, spacedim),
      "Create an output handler for one semantic finite-element space.",
      "OutputHandler",
      "create");
    coral::register_function(
      handler_name + "::create",
      std::function<
        HandlerHandle(const Space &, const Parameters &, const std::string &)>(
        [](const Space       &space,
           const Parameters  &parameters,
           const std::string &basename) {
          return std::make_shared<Handler>(space, parameters, basename);
        }))
      .input("space")
      .input("parameters")
      .input("basename")
      .metadata(create_metadata);

    coral::register_shared_method(
      handler_name + "::add_scalar_field",
      static_cast<void (Handler::*)(const ScalarField &)>(&Handler::add_field))
      .receiver("output")
      .input("field")
      .metadata(coral::RegistryMetadata{"OutputHandler::add_scalar_field",
                                        "Add scalar field",
                                        dimensions(dim, spacedim),
                                        "Register a scalar semantic field.",
                                        "OutputHandler",
                                        "add_scalar_field"});

    coral::register_shared_method(
      handler_name + "::add_vector_field",
      static_cast<void (Handler::*)(const VectorField &)>(&Handler::add_field))
      .receiver("output")
      .input("field")
      .metadata(coral::RegistryMetadata{"OutputHandler::add_vector_field",
                                        "Add vector field",
                                        dimensions(dim, spacedim),
                                        "Register a vector semantic field.",
                                        "OutputHandler",
                                        "add_vector_field"});

    coral::RegistryMetadata write_metadata;
    write_metadata.operation    = "OutputHandler::write_output";
    write_metadata.display_name = "Write output";
    write_metadata.variant_name = dimensions(dim, spacedim);
    write_metadata.description  = "Write semantic fields at one time.";
    write_metadata.class_name   = "OutputHandler";
    write_metadata.method_name  = "write_output";
    coral::register_function(handler_name + "::write_output",
                             std::function<void(const HandlerHandle &,
                                                const AdapterHandle &,
                                                const GlobalVector &,
                                                const double &)>(
                               &write_linear_output<dim, spacedim>))
      .input("output")
      .input("adapter")
      .input("state")
      .input("time")
      .metadata(write_metadata);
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

  template <int dim, int spacedim>
  void
  write_elastic_static_output(
    ImmersX::ElasticStaticProblem<dim, spacedim> &problem)
  {
    problem.output_results(0);
  }

  template <int dim, int spacedim>
  bool
  elastodynamics_state_is_finite(
    const ImmersX::ElastodynamicsSolver<dim, spacedim> &problem)
  {
    return problem.state_is_finite();
  }

  template <int dim, int spacedim>
  double
  elastodynamics_current_time(
    const ImmersX::ElastodynamicsSolver<dim, spacedim> &problem)
  {
    return problem.current_time();
  }

  template <int dim, int spacedim>
  void
  write_elastodynamics_output(
    ImmersX::ElastodynamicsSolver<dim, spacedim> &problem)
  {
    problem.output_results();
  }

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

  template <int dim, int spacedim>
  void
  register_poisson_types()
  {
    using Parameters = ImmersX::PoissonParameters<dim, spacedim>;
    using Problem    = ImmersX::PoissonSolver<dim, spacedim>;

    const auto name = poisson_name<dim, spacedim>();
    register_parameter_type<Parameters>(
      poisson_parameters_name<dim, spacedim>());

    coral::register_constructor<Problem, const Parameters &>(name).input(
      "parameters");

    using Space = ImmersX::FiniteElementSpaceView<dim, spacedim>;
    register_finite_element_space_type<dim, spacedim>();
    coral::register_function(
      name + "::space",
      std::function<Space(const Problem &)>([](const Problem &problem) {
        return ImmersX::finite_element_space_view(problem);
      }))
      .input("problem")
      .metadata(finite_element_space_metadata("Poisson", dim, spacedim));
    coral::register_method(name + "::make_grid", &Problem::make_grid)
      .receiver("problem");
    coral::register_method(name + "::setup_fe", &Problem::setup_fe)
      .receiver("problem");
    coral::register_method(name + "::setup_system", &Problem::setup_system)
      .receiver("problem");
    coral::register_method(name + "::assemble_system",
                           &Problem::assemble_system)
      .receiver("problem");
    coral::register_method(name + "::solve", &Problem::solve)
      .receiver("problem");
    coral::register_method(name + "::output_results",
                           static_cast<void (Problem::*)() const>(
                             &Problem::output_results))
      .receiver("problem");
    coral::register_function(name + "::solution_l2_norm",
                             std::function<double(const Problem &)>(
                               &poisson_solution_l2_norm<dim, spacedim>))
      .input("problem");
    coral::register_function(name + "::solution_is_finite",
                             std::function<bool(const Problem &)>(
                               &poisson_solution_is_finite<dim, spacedim>))
      .input("problem");
  }

  template <int dim, int spacedim>
  void
  register_elastic_static_types()
  {
    using Parameters = ImmersX::ElasticStaticParameters<dim, spacedim>;
    using Problem    = ImmersX::ElasticStaticProblem<dim, spacedim>;
    const auto name =
      "ImmersX::ElasticStatic<" + dimensions(dim, spacedim) + ">";

    register_parameter_type<Parameters>("ImmersX::ElasticStaticParameters<" +
                                        dimensions(dim, spacedim) + ">");
    coral::register_constructor<Problem, const Parameters &>(name).input(
      "parameters");
    using Space = ImmersX::FiniteElementSpaceView<dim, spacedim>;
    register_finite_element_space_type<dim, spacedim>();
    coral::register_function(
      name + "::space",
      std::function<Space(const Problem &)>([](const Problem &problem) {
        return ImmersX::finite_element_space_view(problem);
      }))
      .input("problem")
      .metadata(finite_element_space_metadata("Elastic static", dim, spacedim));
    coral::register_method(name + "::setup", &Problem::setup)
      .receiver("problem");
    coral::register_method(name + "::solve", &Problem::solve)
      .receiver("problem");
    coral::register_method(name + "::run", &Problem::run).receiver("problem");
    coral::register_function(name + "::output_results",
                             std::function<void(Problem &)>(
                               &write_elastic_static_output<dim, spacedim>))
      .input("problem");
  }

  template <int dim, int spacedim>
  void
  register_elastodynamics_types()
  {
    using Parameters = ImmersX::ElastodynamicsParameters<dim, spacedim>;
    using Problem    = ImmersX::ElastodynamicsSolver<dim, spacedim>;
    const auto name =
      "ImmersX::Elastodynamics<" + dimensions(dim, spacedim) + ">";

    register_parameter_type<Parameters>("ImmersX::ElastodynamicsParameters<" +
                                        dimensions(dim, spacedim) + ">");
    coral::register_constructor<Problem, const Parameters &>(name).input(
      "parameters");
    using Space = ImmersX::FiniteElementSpaceView<dim, spacedim>;
    register_finite_element_space_type<dim, spacedim>();
    coral::register_function(
      name + "::space",
      std::function<Space(const Problem &)>([](const Problem &problem) {
        return ImmersX::finite_element_space_view(problem);
      }))
      .input("problem")
      .metadata(finite_element_space_metadata("Elastodynamics", dim, spacedim));
    coral::register_method(name + "::make_grid",
                           static_cast<void (Problem::*)()>(
                             &Problem::make_grid))
      .receiver("problem");
    coral::register_method(name + "::setup_fe", &Problem::setup_fe)
      .receiver("problem");
    coral::register_method(name + "::setup_system",
                           static_cast<void (Problem::*)()>(
                             &Problem::setup_system))
      .receiver("problem");
    coral::register_method(name + "::assemble_operators",
                           &Problem::assemble_operators)
      .receiver("problem");
    coral::register_method(name + "::set_initial_conditions",
                           &Problem::set_initial_conditions)
      .receiver("problem");
    coral::register_method(name + "::advance_one_timestep",
                           static_cast<void (Problem::*)()>(
                             &Problem::advance_one_timestep))
      .receiver("problem");
    coral::register_method(name + "::solve",
                           static_cast<void (Problem::*)()>(&Problem::solve))
      .receiver("problem");
    coral::register_method(name + "::run", &Problem::run).receiver("problem");
    coral::register_function(name + "::output_results",
                             std::function<void(Problem &)>(
                               &write_elastodynamics_output<dim, spacedim>))
      .input("problem");
    coral::register_function(name + "::state_is_finite",
                             std::function<bool(const Problem &)>(
                               &elastodynamics_state_is_finite<dim, spacedim>))
      .input("problem");
    coral::register_function(name + "::current_time",
                             std::function<double(const Problem &)>(
                               &elastodynamics_current_time<dim, spacedim>))
      .input("problem");
  }

  template <int dim, int spacedim>
  inline void
  register_primitive_domain_types();

  template <int dim, int spacedim>
  inline void
  register_primitive_types();

  template <int spacedim>
  inline void
  register_local_co_refinement_types();

  inline void
  register_lifted_poisson_types();

  template <int dim, int spacedim>
  void
  register_primitive_field_operations();

  template <int dim, int spacedim>
  void
  register_primitive_finite_element_space_types();

  void
  register_lifted_elasticity_operations();

  template <int spacedim>
  void
  register_immersx_types()
  {
    register_common_types();
    register_initialize_parameter_types();
#ifdef DEAL_II_WITH_VTK
    register_vtk_types<1, spacedim>();
#endif
    register_primitive_domain_types<1, spacedim>();
    register_function_types<spacedim>();
    register_field_types<1, spacedim>();
    register_poisson_types<1, spacedim>();
    register_elastic_static_types<1, spacedim>();
    register_elastodynamics_types<1, spacedim>();
    if constexpr (spacedim >= 2)
      {
#ifdef DEAL_II_WITH_VTK
        register_vtk_types<2, spacedim>();
#endif
        register_primitive_domain_types<2, spacedim>();
        register_field_types<2, spacedim>();
        register_poisson_types<2, spacedim>();
        register_elastic_static_types<2, spacedim>();
        register_elastodynamics_types<2, spacedim>();
        if constexpr (spacedim == 2)
          {
            register_owned_finite_element_space_types<1, spacedim>();
            register_linear_problem_operations<1, spacedim>();
            register_linear_problem_operations<2, spacedim>();
            register_linear_execution_types();
            register_primitive_types<2, spacedim>();
            register_fiber_reinforced_types<2>();
            register_fiber_reinforced_composition_types<2>();
#ifdef DEAL_II_WITH_SUNDIALS
            register_ida_elastodynamics_types();
#endif
          }
      }
    if constexpr (spacedim >= 3)
      {
#ifdef DEAL_II_WITH_VTK
        register_vtk_types<3, spacedim>();
#endif
        register_primitive_domain_types<3, spacedim>();
        register_field_types<3, spacedim>();
        register_poisson_types<3, spacedim>();
        register_elastic_static_types<3, spacedim>();
        register_elastodynamics_types<3, spacedim>();
        if constexpr (spacedim == 3)
          {
            register_coupled_poisson_elasticity_types();
            register_fiber_reinforced_types<3>();
            register_fiber_reinforced_composition_types<3>();
            register_reduced_poisson_types();
            register_owned_finite_element_space_types<1, spacedim>();
            register_linear_execution_types<spacedim>();
            register_lifted_poisson_types();
            register_primitive_field_operations<1, spacedim>();
            register_lifted_elasticity_operations();
          }
      }
    register_local_co_refinement_types<spacedim>();
  }

  template <int spacedim>
  struct PluginState
  {
    static inline std::unique_ptr<dealii::Utilities::MPI::MPI_InitFinalize>
      mpi_session;
  };

  template <int spacedim>
  inline std::string
  plugin_name()
  {
    return "immersx-coral-" + std::to_string(spacedim) + "d";
  }

  template <int spacedim>
  int
  load_plugin(const char *subjson, const CoralLogger *logger)
  {
    coral_active_logger      = logger;
    coral_active_plugin_name = coral_plugin_name();

    unsigned int max_num_threads = dealii::numbers::invalid_unsigned_int;
    std::vector<std::string> args;

    if (subjson != nullptr)
      {
        try
          {
            const auto init = json::parse(subjson);
            if (init.contains("MPI"))
              {
                const auto &mpi = init.at("MPI");
                max_num_threads = mpi.value("max_num_threads", max_num_threads);
                args            = mpi.value("args", args);
              }
          }
        catch (const std::exception &exception)
          {
            coral_log_error("Invalid ImmersX plugin initialization JSON: %s",
                            exception.what());
            return 1;
          }
      }

    // ImmersX uses MPI-backed deal.II data structures even for a one-rank
    // local run.  The platform-level MPI setting controls whether the host
    // is launched with multiple ranks, not whether the MPI runtime exists.
    // Initialize it here when the host has not already done so, before Coral
    // creates its worker threads or constructs any workflow node.
    if (!dealii::Utilities::MPI::job_supports_mpi())
      {
        std::vector<char *> argv;
        argv.reserve(args.size());
        for (auto &argument : args)
          argv.push_back(argument.data());
        int    argc     = static_cast<int>(argv.size());
        char **argv_ptr = argv.data();
        PluginState<spacedim>::mpi_session =
          std::make_unique<dealii::Utilities::MPI::MPI_InitFinalize>(
            argc, argv_ptr, max_num_threads);
      }

    register_immersx_types<spacedim>();
    return 0;
  }

  template <int spacedim>
  void
  unload_plugin()
  {
    PluginState<spacedim>::mpi_session.reset();
  }
} // namespace ImmersX::Coral

#include <immersx/coral/lifted_poisson.h>
#include <immersx/coral/local_co_refinement.h>
#include <immersx/coral/register_primitives.h>

#endif // immersx_coral_register_h
