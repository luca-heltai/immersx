// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_register_primitives_h
#define immersx_coral_register_primitives_h

#include <immersx/algebra/local_preconditioner.h>
#include <immersx/coral/domains.h>
#include <immersx/coral/weak_terms.h>
#include <immersx/core/boundary_conditions.h>
#include <immersx/physics/poisson.h>

#include <set>

namespace ImmersX::Coral
{
  template <int dim, int spacedim>
  inline void
  register_primitive_field_operations()
  {
    using Adapter       = LinearAdapterFor<dim, spacedim>;
    using AdapterHandle = std::shared_ptr<Adapter>;
    using FieldVector   = ImmersXLA::MPI::Vector;
    using ScalarField =
      ImmersX::Field<dim, spacedim, dealii::FEValuesExtractors::Scalar>;
    using TestExpression         = std::decay_t<decltype(ImmersX::test(
      std::declval<const ScalarField &>()))>;
    using Gradient               = std::decay_t<decltype(ImmersX::gradient(
      std::declval<const ScalarField &>()))>;
    using TestGradientExpression = std::decay_t<decltype(ImmersX::gradient(
      ImmersX::test(std::declval<const ScalarField &>())))>;
    using Weak                   = std::decay_t<decltype(ImmersX::weak_term(
      std::declval<const Gradient &>(),
      std::declval<const TestGradientExpression &>()))>;
    using ParsedRhs              = ImmersX::Function<spacedim>;
    using KnownSource            = ImmersX::KnownSource<double, spacedim>;
    using ParsedWeakTerm         = std::decay_t<
      decltype(ImmersX::known_term(std::declval<const KnownSource &>(),
                                   std::declval<const TestExpression &>()))>;
    using FrozenSource = std::decay_t<
      decltype(ImmersX::frozen(std::declval<const ScalarField &>(),
                               std::declval<const FieldVector &>()))>;
    using StaticWeakTerm = std::decay_t<
      decltype(ImmersX::weak_term(std::declval<const FrozenSource &>(),
                                  std::declval<const TestExpression &>()))>;

    coral::detail::set_type_alias<Weak>("ImmersX::WeakTerm<" +
                                        dimensions(dim, spacedim) +
                                        ",ScalarGradient,"
                                        "ScalarTestExpressionGradient>");
    // Parsed scalar terms and generic known terms use the same type.
    register_primitive_known_term_operations<
      dim,
      spacedim,
      dealii::FEValuesExtractors::Scalar>("Scalar");
    register_primitive_known_term_operations<
      dim,
      spacedim,
      dealii::FEValuesExtractors::Vector>("Vector");
    coral::detail::set_type_alias<StaticWeakTerm>(
      "ImmersX::WeakTerm<" + dimensions(dim, spacedim) +
      ",ScalarStaticFieldRhs,ScalarTestExpression>");
    coral::NodeObject::register_output_type<Weak>();
    coral::NodeObject::register_output_type<StaticWeakTerm>();

    using WeakFactory =
      std::function<Weak(const Gradient &, const TestGradientExpression &)>;
    using AddWeakFactory =
      std::function<void(AdapterHandle &, const Weak &, const std::string &)>;
    using StaticWeakFactory = std::function<StaticWeakTerm(
      const typename ImmersX::Domain<dim, spacedim>::ImportedFields::FieldView
        &,
      const TestExpression &)>;
    using ParsedWeakFactory =
      std::function<ParsedWeakTerm(const ParsedRhs &, const TestExpression &)>;
    using AddStaticWeakFactory = std::function<
      void(AdapterHandle &, const StaticWeakTerm &, const std::string &)>;

    coral::register_function(
      operation_id("register_field", dim, spacedim, "Scalar"),
      std::function<
        ScalarField(AdapterHandle &, const ScalarField &, const std::string &)>(
        [](AdapterHandle     &adapter,
           const ScalarField &field,
           const std::string &prefix) {
          const auto registered_field =
            (*adapter).add(ImmersX::algebraic_field(field), prefix).fields();
          (*adapter).add_preconditioner(
            registered_field.id(),
            [](const auto &linearized_matrix, const auto &reinit_vector) {
              return make_amg_preconditioner(linearized_matrix, reinit_vector);
            });
          return registered_field;
        }))
      .input("adapter")
      .input("field")
      .input("prefix")
      .metadata(method_metadata(
        "Register algebraic field",
        "Register algebraic field",
        "Scalar field. " + dimensions(dim, spacedim),
        "Register an existing scalar Field and its AMG local preconditioner "
        "in a linear execution.",
        "LinearExecution",
        "register_algebraic_field"));

    coral::register_function(
      operation_id("add_scalar_robin", dim, spacedim),
      std::function<void(AdapterHandle &,
                         const ScalarField &,
                         const PoissonParameters<dim, spacedim> &)>(
        [](AdapterHandle                          &adapter,
           const ScalarField                      &field,
           const PoissonParameters<dim, spacedim> &parameters) {
          robin_detail::assert_disjoint_boundary_ids(
            parameters.robin_ids,
            parameters.dirichlet_ids,
            std::set<dealii::types::boundary_id>{},
            field.space().mpi_communicator());
          parameters.robin_coefficient.set_time(0.);
          parameters.robin_rhs.set_time(0.);
          const std::set<dealii::types::boundary_id> ids(
            parameters.robin_ids.begin(), parameters.robin_ids.end());
          adapter->add(
            robin_boundary_term(
              field,
              ids,
              [&parameters](const auto) -> const dealii::Function<spacedim> & {
                return parameters.robin_coefficient;
              },
              [&parameters](const auto) -> const dealii::Function<spacedim> & {
                return parameters.robin_rhs;
              },
              [](const auto) { return 1.; }),
            "robin");
        }))
      .input("adapter")
      .input("field")
      .input("parameters")
      .metadata(method_metadata(
        "Add scalar Robin boundary",
        "Add scalar Robin boundary",
        dimensions(dim, spacedim),
        "Add outward flux + beta*u = g from Poisson boundary parameters.",
        "LinearExecution",
        "add_robin"));

    coral::register_function(
      operation_id("gradient_term", dim, spacedim),
      WeakFactory([](const Gradient               &gradient,
                     const TestGradientExpression &test_gradient) {
        return ImmersX::weak_term(gradient, test_gradient);
      }))
      .input("trial_gradient")
      .input("test_gradient")
      .metadata(method_metadata("Weak term",
                                "Weak term",
                                "Scalar gradient / scalar test expression. " +
                                  dimensions(dim, spacedim),
                                "Build a generic scalar gradient weak term.",
                                "WeakTerm",
                                "create"));

    coral::register_function(
      operation_id("parsed_term", dim, spacedim),
      ParsedWeakFactory(
        [](const ParsedRhs &rhs, const TestExpression &test_expression) {
          AssertThrow(rhs.value != nullptr,
                      dealii::ExcMessage(
                        "A parsed RHS must contain a function."));
          const auto  function = rhs.value;
          KnownSource source(
            [function](const typename KnownSource::Context &context) {
              ImmersX::detail::set_function_time(*function, context.time);
              return function->value(context.point);
            });
          return ImmersX::known_term(source, test_expression);
        }))
      .input("rhs")
      .input("test")
      .metadata(method_metadata(
        "Weak term",
        "Weak term",
        "Scalar parsed-function RHS / scalar test. " +
          dimensions(dim, spacedim),
        "Build a known scalar RHS weak term from a parsed function.",
        "WeakTerm",
        "create"));

    coral::register_function(
      operation_id("static_term", dim, spacedim),
      StaticWeakFactory(
        [](const auto &rhs, const TestExpression &test_expression) {
          return ImmersX::weak_term(ImmersX::frozen(rhs.field(),
                                                    rhs.coefficients()),
                                    test_expression);
        }))
      .input("rhs")
      .input("test")
      .metadata(method_metadata(
        "Weak term",
        "Weak term",
        "Scalar static-field RHS / scalar test. " + dimensions(dim, spacedim),
        "Build a known scalar RHS weak term from a field imported by a "
        "Domain.",
        "WeakTerm",
        "create"));

    coral::register_function(operation_id("add_gradient_term", dim, spacedim),
                             AddWeakFactory([](AdapterHandle     &adapter,
                                               const Weak        &weak,
                                               const std::string &prefix) {
                               (*adapter).add(weak, prefix);
                             }))
      .input("adapter")
      .input("term")
      .input("prefix")
      .metadata(method_metadata("Add weak term to linear execution",
                                "Add weak term",
                                "LinearAdapter",
                                "Add a generic WeakTerm to a linear execution.",
                                "LinearExecution",
                                "add_weak_term"));

    coral::register_function(operation_id("add_static_term", dim, spacedim),
                             AddStaticWeakFactory(
                               [](AdapterHandle        &adapter,
                                  const StaticWeakTerm &term,
                                  const std::string    &prefix) {
                                 (*adapter).add(term, prefix);
                               }))
      .input("adapter")
      .input("term")
      .input("prefix")
      .metadata(
        method_metadata("Add weak term to linear execution",
                        "Add weak term",
                        "Static-field RHS. " + dimensions(dim, spacedim),
                        "Add a known imported-field RHS to a linear execution.",
                        "LinearExecution",
                        "add_weak_term"));

    using VectorField =
      ImmersX::Field<dim, spacedim, dealii::FEValuesExtractors::Vector>;
    coral::register_function(
      operation_id("register_field", dim, spacedim, "Vector"),
      std::function<
        VectorField(AdapterHandle &, const VectorField &, const std::string &)>(
        [](AdapterHandle     &adapter,
           const VectorField &field,
           const std::string &prefix) {
          return (*adapter)
            .add(ImmersX::algebraic_field(field), prefix)
            .fields();
        }))
      .input("adapter")
      .input("field")
      .input("prefix")
      .metadata(method_metadata(
        "Register algebraic field",
        "Register algebraic field",
        "Vector field. " + dimensions(dim, spacedim),
        "Register an existing vector Field in a linear execution.",
        "LinearExecution",
        "register_algebraic_field"));

    register_primitive_vector_weak_terms<dim, spacedim>();
  }

  template <int dim, int spacedim>
  inline void
  register_primitive_types()
  {
    register_owned_finite_element_space_types<dim, spacedim>();
    register_primitive_finite_element_space_types<dim, spacedim>();
    register_primitive_field_operations<dim, spacedim>();
  }
} // namespace ImmersX::Coral

#endif // immersx_coral_register_primitives_h
