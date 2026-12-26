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
                                          dimensions(dim, spacedim) + ">",
                                        "Domain parameters");
    coral::detail::set_type_alias<DomainHandle>(
      "ImmersX::OwnedDomain<" + dimensions(dim, spacedim) + ">");
    coral::NodeObject::register_output_type<DomainHandle>();
    coral::detail::set_type_alias<StaticField>("ImmersX::StaticScalarField<" +
                                               dimensions(dim, spacedim) + ">");
    coral::NodeObject::register_output_type<StaticField>();

    coral::register_function(operation_id("create_domain", dim, spacedim),
                             [](const Parameters &parameters) {
                               return std::make_shared<DomainType>(
                                 parameters, MPI_COMM_WORLD);
                             })
      .input("parameters", "Parameters")
      .category("ImmersX/Meshes")
      .metadata(method_metadata("Create domain",
                                "Domain",
                                "Owned domain. " + dimensions(dim, spacedim),
                                "Create a generic owning computational domain.",
                                "Domain",
                                "create"));

    coral::register_shared_method(
      operation_id("generate_domain", dim, spacedim), &DomainType::make_grid)
      .receiver("domain", "Domain")
      .category("ImmersX/Meshes")
      .metadata(method_metadata("Generate domain",
                                "Generate domain",
                                "Owned domain. " + dimensions(dim, spacedim),
                                "Generate the mesh in an owned domain.",
                                "Domain",
                                "make_grid"));

    coral::register_shared_method(operation_id("prepare_grid", dim, spacedim),
                                  static_cast<void (DomainType::*)(bool)>(
                                    &DomainType::prepare_grid))
      .receiver("domain", "Domain")
      .input("serial", "Serial")
      .display_name("Prepare grid")
      .description("Prepare the mesh before co-refinement.")
      .category("ImmersX/Meshes");
    coral::register_shared_method(operation_id("finalize_grid", dim, spacedim),
                                  static_cast<void (DomainType::*)()>(
                                    &DomainType::finalize_grid))
      .receiver("domain", "Domain")
      .display_name("Finalize grid")
      .description("Finalize a prepared mesh before creating spaces.")
      .category("ImmersX/Meshes");
    coral::register_shared_method(operation_id("grid_is_prepared",
                                               dim,
                                               spacedim),
                                  &DomainType::grid_is_prepared)
      .receiver("domain", "Domain")
      .display_name("Grid prepared")
      .description("Check whether the domain is ready for co-refinement.")
      .output("result", "Grid prepared")
      .category("ImmersX/Meshes");
    coral::register_shared_method(
      operation_id("uses_fully_distributed_triangulation", dim, spacedim),
      &DomainType::uses_fully_distributed_triangulation)
      .receiver("domain", "Domain")
      .display_name("Fully distributed mesh")
      .description("Check whether the domain uses fully distributed storage.")
      .output("result", "Fully distributed mesh")
      .category("ImmersX/Meshes");
    coral::register_shared_method(operation_id("has_vtk_fields", dim, spacedim),
                                  &DomainType::has_vtk_fields)
      .receiver("domain", "Domain")
      .display_name("Has VTK fields")
      .description("Check whether the domain imported VTK data.")
      .output("result", "Has VTK fields")
      .category("ImmersX/Meshes");
    coral::register_function(operation_id("triangulation", dim, spacedim),
                             [](const DomainHandle &domain) {
                               Triangulation triangulation;
                               triangulation.copy_triangulation(
                                 domain->triangulation());
                               return triangulation;
                             })
      .input("domain", "Domain")
      .category("ImmersX/Meshes")
      .metadata(method_metadata(
        "Triangulation",
        "Triangulation",
        "From domain. " + dimensions(dim, spacedim),
        "Extract a serial triangulation snapshot from an owning domain.",
        "Domain",
        "triangulation"));

    coral::register_function(operation_id("static_scalar_field", dim, spacedim),
                             [](const DomainHandle &domain,
                                const std::string  &name) {
                               return domain->field(name);
                             })
      .input("domain", "Domain")
      .input("name", "Name")
      .category("ImmersX/Meshes")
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
    using DomainHandle = std::shared_ptr<ImmersX::Domain<dim, spacedim>>;

    coral::register_function(
      operation_id("space_from_domain", dim, spacedim),
      [](const DomainHandle &domain, const Parameters &parameters) {
        return std::make_shared<Space>(domain->triangulation(), parameters);
      })
      .input("domain", "Domain")
      .input("parameters", "Parameters")
      .category("ImmersX/Meshes")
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
