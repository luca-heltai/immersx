// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_register_primitives_h
#define immersx_coral_register_primitives_h

#include <deal.II/base/mpi.h>

#include <deal.II/fe/fe_values_extractors.h>

#include <deal.II/grid/tria.h>

#include <coral.h>
#include <immersx/algebra/local_preconditioner.h>
#include <immersx/core/boundary_conditions.h>
#include <immersx/core/domain.h>
#include <immersx/core/field_contributor.h>
#include <immersx/core/known_term.h>
#include <immersx/core/robin_term.h>
#include <immersx/physics/poisson.h>

#include <functional>
#include <memory>
#include <set>
#include <string>
#include <type_traits>

#ifdef DEAL_II_WITH_TRILINOS
// EnTT detects this distributed vector as a sequence, but its iterators
// cover only locally owned entries. Expose it as an opaque vector instead.
namespace entt
{
  template <>
  struct meta_sequence_container_traits<dealii::TrilinosWrappers::MPI::Vector>;
}
#endif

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

  template <int dim, int spacedim>
  inline void
  register_primitive_domain_types()
  {
    using Parameters    = ImmersX::DomainParameters<dim, spacedim>;
    using DomainType    = ImmersX::Domain<dim, spacedim>;
    using DomainHandle  = std::shared_ptr<DomainType>;
    using Triangulation = dealii::Triangulation<dim, spacedim>;
    using StaticField   = typename DomainType::ImportedFields::FieldView;

    register_parameter_type<Parameters>("ImmersX::DomainParameters<" +
                                        dimensions(dim, spacedim) + ">");
    coral::detail::set_type_alias<DomainHandle>(
      "ImmersX::OwnedDomain<" + dimensions(dim, spacedim) + ">");
    coral::NodeObject::register_output_type<DomainHandle>();
    coral::detail::set_type_alias<StaticField>("ImmersX::StaticScalarField<" +
                                               dimensions(dim, spacedim) + ">");
    coral::NodeObject::register_output_type<StaticField>();

    coral::register_function(operation_id("create_domain", dim, spacedim),
                             std::function<DomainHandle(const Parameters &)>(
                               [](const Parameters &parameters) {
                                 return std::make_shared<DomainType>(
                                   parameters, MPI_COMM_WORLD);
                               }))
      .input("parameters")
      .metadata(method_metadata("Create domain",
                                "Domain",
                                "Owned domain. " + dimensions(dim, spacedim),
                                "Create a generic owning computational domain.",
                                "Domain",
                                "create"));

    coral::register_function(operation_id("generate_domain", dim, spacedim),
                             std::function<void(DomainHandle &)>(
                               [](DomainHandle &domain) {
                                 domain->make_grid();
                               }))
      .input("domain")
      .metadata(method_metadata("Generate domain",
                                "Generate domain",
                                "Owned domain. " + dimensions(dim, spacedim),
                                "Generate the mesh in an owned domain.",
                                "Domain",
                                "make_grid"));

    coral::register_function(operation_id("triangulation", dim, spacedim),
                             std::function<Triangulation(const DomainHandle &)>(
                               [](const DomainHandle &domain) {
                                 Triangulation triangulation;
                                 triangulation.copy_triangulation(
                                   domain->triangulation());
                                 return triangulation;
                               }))
      .input("domain")
      .metadata(method_metadata(
        "Triangulation",
        "Triangulation",
        "From domain. " + dimensions(dim, spacedim),
        "Extract a serial triangulation snapshot from an owning domain.",
        "Domain",
        "triangulation"));

    coral::register_function(
      operation_id("static_scalar_field", dim, spacedim),
      std::function<StaticField(const DomainHandle &, const std::string &)>(
        [](const DomainHandle &domain, const std::string &name) {
          return domain->field(name);
        }))
      .input("domain")
      .input("name")
      .metadata(method_metadata(
        "Static scalar field",
        "Static scalar field",
        "Domain field. " + dimensions(dim, spacedim),
        "Extract a named scalar field imported from the domain VTK mesh.",
        "Domain",
        "field"));
  }

  template <int dim, int spacedim>
  inline void
  register_primitive_finite_element_space_types()
  {
    using Parameters   = ImmersX::FiniteElementSpaceParameters<dim, spacedim>;
    using Space        = ImmersX::FiniteElementSpace<dim, spacedim>;
    using SpaceHandle  = std::shared_ptr<Space>;
    using DomainHandle = std::shared_ptr<ImmersX::Domain<dim, spacedim>>;

    coral::register_function(
      operation_id("space_from_domain", dim, spacedim),
      std::function<SpaceHandle(const DomainHandle &, const Parameters &)>(
        [](const DomainHandle &domain, const Parameters &parameters) {
          return std::make_shared<Space>(domain->triangulation(), parameters);
        }))
      .input("domain")
      .input("parameters")
      .metadata(method_metadata(
        "Create finite element space",
        "Create finite element space",
        "From domain. " + dimensions(dim, spacedim),
        "Create an owning finite element space directly on a domain.",
        "FiniteElementSpace",
        "create"));
  }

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
