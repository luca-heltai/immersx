// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_weak_terms_h
#define immersx_coral_weak_terms_h

#include <immersx/coral/functions.h>
#include <immersx/coral/output.h>
#include <immersx/core/field_contributor.h>
#include <immersx/core/known_term.h>
#include <immersx/core/robin_term.h>

#include <type_traits>
#include <utility>

namespace ImmersX::Coral
{
  template <int spacedim, typename Value>
  inline ImmersX::KnownSource<Value, spacedim>
  known_source_from_function(const ImmersX::Function<spacedim> &function)
  {
    AssertThrow(function.value != nullptr,
                dealii::ExcMessage("A known source function cannot be null."));

    const auto function_value = function.value;
    return ImmersX::KnownSource<Value, spacedim>(
      [function_value](const ImmersX::KnownTermContext<spacedim> &context) {
        ImmersX::detail::set_function_time(*function_value, context.time);
        if constexpr (std::is_arithmetic_v<Value>)
          return function_value->value(context.point);
        else
          {
            Value result;
            for (unsigned int component = 0; component < spacedim; ++component)
              result[component] =
                function_value->value(context.point, component);
            return result;
          }
      });
  }

  template <int dim, int spacedim, typename Extractor>
  inline void
  register_primitive_known_term_operations(const std::string &field_kind)
  {
    using Adapter       = LinearAdapterFor<dim, spacedim>;
    using AdapterHandle = std::shared_ptr<Adapter>;
    using Field         = ImmersX::Field<dim, spacedim, Extractor>;
    using Value         = typename Field::value_type;
    using Test =
      std::decay_t<decltype(ImmersX::test(std::declval<const Field &>()))>;
    using Source = ImmersX::KnownSource<Value, spacedim>;
    using Term =
      std::decay_t<decltype(ImmersX::known_term(std::declval<const Source &>(),
                                                std::declval<const Test &>()))>;
    using Function = ImmersX::Function<spacedim>;
    const std::string operation_prefix =
      field_kind == "Vector" ? "Vector " : "";

    // KnownSource is parameterized by its value and spacedim, not field dim.
    // Keep its Coral identity stable across field-dimension registrations.
    coral::detail::set_type_alias<Source>("ImmersX::KnownSource<" +
                                          dimensions(spacedim, spacedim) + "," +
                                          field_kind + ">");
    coral::detail::set_type_alias<Term>("ImmersX::KnownTerm<" +
                                        dimensions(dim, spacedim) + "," +
                                        field_kind + ">");
    using TermFactory = std::function<Term(const Source &, const Test &)>;
    using BoundaryTermFactory = std::function<Term(const Term &, unsigned int)>;
    using AddTermFactory =
      std::function<void(AdapterHandle &, const Term &, const std::string &)>;
    coral::NodeObject::register_output_type<Source>();
    coral::NodeObject::register_output_type<Term>();

    if constexpr (dim == spacedim)
      coral::register_function(
        "ImmersX::known_source<" + std::to_string(spacedim) + "," + field_kind +
          ">",
        std::function<Source(const Function &)>([](const Function &function) {
          return known_source_from_function<spacedim, Value>(function);
        }))
        .input("function")
        .metadata(method_metadata(
          operation_prefix + "Known source",
          "Known source",
          field_kind + " boundary source. " + dimensions(dim, spacedim),
          "Create a generic context-aware known source from a function.",
          "KnownSource",
          "from_function"));

    coral::register_function(
      operation_id("known_term", dim, spacedim, field_kind),
      TermFactory([](const Source &source, const Test &test_expression) {
        return ImmersX::known_term(source, test_expression);
      }))
      .input("source")
      .input("test")
      .metadata(method_metadata(
        operation_prefix + "Known term",
        "Known term",
        field_kind + " test expression. " + dimensions(dim, spacedim),
        "Pair a generic known source with a residual test expression.",
        "KnownTerm",
        "create"));

    coral::register_function(
      operation_id("boundary_known_term", dim, spacedim, field_kind),
      BoundaryTermFactory([](const Term &term, const unsigned int boundary_id) {
        return term.on_boundary(boundary_id);
      }))
      .input("term")
      .input("boundary_id")
      .metadata(
        method_metadata(operation_prefix + "Boundary known term",
                        "Boundary known term",
                        field_kind + " field. " + dimensions(dim, spacedim),
                        "Restrict a generic known term to one boundary id.",
                        "KnownTerm",
                        "on_boundary"));

    coral::register_function(
      operation_id("add_known_term", dim, spacedim, field_kind),
      AddTermFactory(
        [](AdapterHandle     &adapter,
           const Term        &term,
           const std::string &prefix) { (*adapter).add(term, prefix); }))
      .input("adapter")
      .input("term")
      .input("prefix")
      .metadata(method_metadata(
        operation_prefix + "Add known term to linear execution",
        "Add known term",
        "LinearAdapter",
        "Add a generic known source term to a linear execution.",
        "LinearExecution",
        "add_known_term"));
  }

  template <int dim, int spacedim>
  inline void
  register_primitive_vector_weak_terms()
  {
    using Adapter       = LinearAdapterFor<dim, spacedim>;
    using AdapterHandle = std::shared_ptr<Adapter>;
    using Field =
      ImmersX::Field<dim, spacedim, dealii::FEValuesExtractors::Vector>;
    using SymmetricGradient = std::decay_t<decltype(ImmersX::symmetric_gradient(
      std::declval<const Field &>()))>;
    using Divergence        = std::decay_t<decltype(ImmersX::divergence(
      std::declval<const Field &>()))>;
    using Test =
      std::decay_t<decltype(ImmersX::test(std::declval<const Field &>()))>;
    using TestSymmetricGradient =
      std::decay_t<decltype(ImmersX::symmetric_gradient(
        std::declval<const Test &>()))>;
    using TestDivergence =
      std::decay_t<decltype(ImmersX::divergence(std::declval<const Test &>()))>;
    using SymmetricGradientWeak = std::decay_t<decltype(ImmersX::weak_term(
      std::declval<const SymmetricGradient &>(),
      std::declval<const TestSymmetricGradient &>()))>;
    using DivergenceWeak        = std::decay_t<
      decltype(ImmersX::weak_term(std::declval<const Divergence &>(),
                                  std::declval<const TestDivergence &>()))>;

    coral::detail::set_type_alias<SymmetricGradientWeak>(
      "ImmersX::WeakTerm<" + dimensions(dim, spacedim) +
      ",VectorSymmetricGradient,VectorTestExpressionSymmetricGradient>");
    coral::detail::set_type_alias<DivergenceWeak>(
      "ImmersX::WeakTerm<" + dimensions(dim, spacedim) +
      ",VectorDivergence,VectorTestExpressionDivergence>");
    coral::NodeObject::register_output_type<SymmetricGradientWeak>();
    coral::NodeObject::register_output_type<DivergenceWeak>();

    using SymmetricGradientFactory =
      std::function<SymmetricGradientWeak(const SymmetricGradient &,
                                          const TestSymmetricGradient &)>;
    using DivergenceFactory =
      std::function<DivergenceWeak(const Divergence &, const TestDivergence &)>;
    using AddSymmetricGradientFactory = std::function<void(
      AdapterHandle &, const SymmetricGradientWeak &, const std::string &)>;
    using AddDivergenceFactory        = std::function<
      void(AdapterHandle &, const DivergenceWeak &, const std::string &)>;

    coral::register_function(
      operation_id("symmetric_gradient_term", dim, spacedim),
      SymmetricGradientFactory(
        [](const SymmetricGradient     &trial,
           const TestSymmetricGradient &test_expression) {
          return ImmersX::weak_term(trial, test_expression);
        }))
      .input("trial")
      .input("test")
      .metadata(method_metadata(
        "Weak term",
        "Weak term",
        "Vector symmetric gradient. " + dimensions(dim, spacedim),
        "Build the generic symmetric-gradient part of a linear elasticity "
        "weak term.",
        "WeakTerm",
        "create"));
    coral::register_function(
      operation_id("divergence_term", dim, spacedim),
      DivergenceFactory(
        [](const Divergence &trial, const TestDivergence &test_expression) {
          return ImmersX::weak_term(trial, test_expression);
        }))
      .input("trial")
      .input("test")
      .metadata(method_metadata(
        "Weak term",
        "Weak term",
        "Vector divergence. " + dimensions(dim, spacedim),
        "Build the generic divergence part of a linear elasticity weak "
        "term.",
        "WeakTerm",
        "create"));

    coral::register_function(
      operation_id("add_symmetric_gradient_term", dim, spacedim),
      AddSymmetricGradientFactory(
        [](AdapterHandle               &adapter,
           const SymmetricGradientWeak &term,
           const std::string &prefix) { (*adapter).add(term, prefix); }))
      .input("adapter")
      .input("term")
      .input("prefix")
      .metadata(method_metadata(
        "Add weak term to linear execution",
        "Add weak term",
        "Vector symmetric gradient. " + dimensions(dim, spacedim),
        "Add a generic symmetric-gradient weak term to a linear execution.",
        "LinearExecution",
        "add_weak_term"));
    coral::register_function(operation_id("add_divergence_term", dim, spacedim),
                             AddDivergenceFactory(
                               [](AdapterHandle        &adapter,
                                  const DivergenceWeak &term,
                                  const std::string    &prefix) {
                                 (*adapter).add(term, prefix);
                               }))
      .input("adapter")
      .input("term")
      .input("prefix")
      .metadata(method_metadata(
        "Add weak term to linear execution",
        "Add weak term",
        "Vector divergence. " + dimensions(dim, spacedim),
        "Add a generic divergence weak term to a linear execution.",
        "LinearExecution",
        "add_weak_term"));
  }
} // namespace ImmersX::Coral

#endif // immersx_coral_weak_terms_h
