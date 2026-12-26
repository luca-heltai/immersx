// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_domains_h
#define immersx_coral_domains_h

#include <deal.II/grid/tria.h>

#include <immersx/coral/spaces.h>
#include <immersx/core/domain.h>

namespace ImmersX::Coral
{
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
} // namespace ImmersX::Coral

#endif // immersx_coral_domains_h
