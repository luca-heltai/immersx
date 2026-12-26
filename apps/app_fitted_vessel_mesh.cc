// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of ImmersX.
//
// ---------------------------------------------------------------------

// Generate a hexahedral cube mesh whose cells fit a straight vessel of radius
// R along the x axis. The cube [-l, l]^3 with a cylindrical hole comes from
// GridGenerator::plate_with_a_hole(); the hole is filled with a
// GridGenerator::subdivided_cylinder(). The default geometry is the
// MetricFlowX elastodynamics manufactured solution (issue #379).

#include <deal.II/base/mpi.h>

#include <immersx/vascularization/fitted_vessel_mesh.h>

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace dealii;
namespace
{
  using Options = ImmersX::Vascularization::FittedVesselMesh;
  void
  print_usage(std::ostream &out)
  {
    out
      << "Usage: fitted_vessel_mesh [options]\n"
      << "  --refinement N        global refinements of the coarse mesh "
         "(default 0)\n"
      << "  --output FILE         mesh file; the format follows the extension "
         "(msh, vtk, vtu, ...)\n"
      << "  --summary FILE        write mesh diagnostics as JSON\n"
      << "  --half-width L        cube is [-L, L]^3 (default 0.120685)\n"
      << "  --radius R            vessel radius (default sqrt(A0/pi), "
         "A0 = 3.0605e-4)\n"
      << "  --box-factor F        half width of the square around the hole, "
         "in units of R (default 2)\n"
      << "  --axial-cells N       coarse cells along the axis, even "
         "(default: about 2L/(F R))\n"
      << "  --vessel-material-id  material id of cells inside the vessel "
         "(default 1)\n";
  }

  void
  parse_options(int argc, char *argv[], Options &options)
  {
    for (int i = 1; i < argc; ++i)
      {
        const std::string key = argv[i];
        if (key == "-h" || key == "--help")
          {
            print_usage(std::cout);
            std::exit(0);
          }
        if (i + 1 >= argc)
          throw std::invalid_argument("Missing value for option " + key);
        const std::string value = argv[++i];
        if (key == "--refinement")
          options.refinement = std::stoul(value);
        else if (key == "--output")
          options.output = value;
        else if (key == "--summary")
          options.summary = value;
        else if (key == "--half-width")
          options.half_width = std::stod(value);
        else if (key == "--radius")
          options.radius = std::stod(value);
        else if (key == "--box-factor")
          options.box_factor = std::stod(value);
        else if (key == "--axial-cells")
          options.axial_cells = std::stoul(value);
        else if (key == "--vessel-material-id")
          options.vessel_material_id = std::stoul(value);
        else
          throw std::invalid_argument("Unknown option " + key);
      }
  }
} // namespace

int
main(int argc, char *argv[])
{
  try
    {
      Options options;
      parse_options(argc, argv, options);
      // MPI also initializes optional packages such as PETSc. These options
      // belong to this application and have already been consumed.
      argc    = 1;
      argv[1] = nullptr;
      Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
      options.run();
    }
  catch (std::exception &exc)
    {
      std::cerr << "Error: " << exc.what() << std::endl;
      return 1;
    }
  return 0;
}
