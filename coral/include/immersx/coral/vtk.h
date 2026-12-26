// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_vtk_h
#define immersx_coral_vtk_h

#include <deal.II/base/config.h>

#include <deal.II/grid/tria.h>

#include <immersx/coral/metadata.h>

#ifdef DEAL_II_WITH_VTK
#  if DEAL_II_VERSION_GTE(9, 8, 0)
#    include <deal.II/vtk/utilities.h>
#  else
#    include <immersx/compatibility/dealii_9_8/vtk/utilities.h>
#  endif
#endif

namespace ImmersX::Coral
{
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
} // namespace ImmersX::Coral

#endif // immersx_coral_vtk_h
