// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_functions_h
#define immersx_coral_functions_h

#include <deal.II/base/function_parser.h>
#include <deal.II/base/numbers.h>

#include <immersx/coral/metadata.h>
#include <immersx/coral/parameters.h>
#include <immersx/physics/modulated_parsed_function.h>

#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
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
} // namespace ImmersX::Coral

#endif // immersx_coral_functions_h
