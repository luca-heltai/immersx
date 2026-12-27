// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef immersx_vascularization_fitted_vessel_mesh_h
#define immersx_vascularization_fitted_vessel_mesh_h

#include <deal.II/base/parameter_acceptor.h>

#include <cmath>
#include <string>

namespace ImmersX::Vascularization
{
  /** Generate a cube with a conforming cylindrical vessel along the x axis.
   * Set the geometry and output options directly or through a parameter file.
   * The mesh generator runs on one MPI rank.
   */
  struct FittedVesselMesh : dealii::ParameterAcceptor
  {
    explicit FittedVesselMesh(
      const std::string &section = "/Fitted vessel mesh/");
    void
    run();
    // Half width of the cube and vessel radius sqrt(A0/pi), A0 = 3.0605e-4.
    double       half_width         = 0.120685;
    double       radius             = std::sqrt(9.7418740666549138e-5);
    double       box_factor         = 2.0;
    unsigned int axial_cells        = 0;
    unsigned int refinement         = 0;
    unsigned int vessel_material_id = 1;
    std::string  output             = "fitted_vessel.msh";
    std::string  summary;
  };

} // namespace ImmersX::Vascularization
#endif
