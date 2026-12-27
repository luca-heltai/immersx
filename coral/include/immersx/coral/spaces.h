// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_spaces_h
#define immersx_coral_spaces_h

#include <immersx/coral/metadata.h>
#include <immersx/coral/parameters.h>
#include <immersx/core/fe_space.h>

#include <memory>

namespace ImmersX::Coral
{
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
    register_parameter_type<Parameters>(parameter_name,
                                        "Finite element space parameters");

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
      [](const View &view, const Parameters &parameters) {
        return std::make_shared<Space>(view.distributed_triangulation(),
                                       parameters);
      })
      .input("source", "Source")
      .input("parameters", "Parameters")
      .category("ImmersX/Spaces")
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
                             [](const OwnedSpace &space) {
                               return space->view();
                             })
      .input("space", "Space")
      .category("ImmersX/Spaces")
      .metadata(view_metadata);
  }
} // namespace ImmersX::Coral

#endif // immersx_coral_spaces_h
