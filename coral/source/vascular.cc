// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0
#include <immersx/coral/applications.h>
#include <immersx/vascularization/application.h>
#include <immersx/vascularization/fitted_vessel_mesh.h>
#include <immersx/vascularization/liver.h>

namespace ImmersX::Coral
{
  void
  register_vascular_problems()
  {
    using namespace ImmersX::Vascularization;
    using Result           = std::shared_ptr<GenerationResult>;
    const std::string name = "ImmersX::Vascularization::";
    register_parameter_type<FittedVesselMesh>(name + "FittedVesselMesh",
                                              "Fitted vessel mesh");
    coral::register_method(name + "FittedVesselMesh::run",
                           &FittedVesselMesh::run)
      .receiver("mesh", "Fitted vessel mesh")
      .display_name("Generate fitted vessel mesh")
      .description("Write a conforming vessel and tissue mesh on one MPI rank.")
      .category("ImmersX/Vessels");
#ifdef DEAL_II_WITH_VTK
    coral::register_constructor<LiverVascular, const std::string &>(
      name + "LiverVascular")
      .input("parameter_file", "Parameter file")
      .mutex(parameter_acceptor_mutex)
      .output("result", "Liver vascularization")
      .display_name("Liver vascularization")
      .description(
        "Parse the liver input and resolve paths relative to its parameter file.")
      .category("ImmersX/Vessels");
    coral::register_method(name + "LiverVascular::run", &LiverVascular::run)
      .receiver("problem", "Liver vascularization")
      .output("result", "Completion status")
      .display_name("Grow liver vessels")
      .description(
        "Prepare the liver mesh and grow vascular trees in a new output directory.")
      .category("ImmersX/Vessels");
#endif
    register_parameter_type<ApplicationParameters>(
      name + "ApplicationParameters", "Vascular network parameters");
    coral::detail::set_type_alias<Result>(name + "GenerationResult");
    coral::register_function(name + "run",
                             [](const ApplicationParameters &parameters) {
                               return std::make_shared<GenerationResult>(
                                 Vascularization::run(parameters,
                                                      MPI_COMM_WORLD));
                             })
      .display_name("Generate vascular network")
      .description(
        "Generate or load a network and write its configured reports. Check the validation result before using the network.")
      .input("parameters", "Vascular network parameters")
      .output("result", "Generation result")
      .category("ImmersX/Vessels");
    coral::register_function(name + "valid",
                             [](const Result &result) {
                               return result->validation.valid();
                             })
      .display_name("Valid vascular network")
      .description("Check the validation report for the generated network.")
      .input("generation", "Generation result")
      .output("result", "Valid")
      .category("ImmersX/Vessels");
    coral::register_function(name + "effective_terminal_count",
                             [](const Result &result) {
                               return result->effective_terminal_count;
                             })
      .display_name("Effective terminal count")
      .description("Read the effective number of terminals after generation.")
      .input("generation", "Generation result")
      .output("result", "Terminals")
      .category("ImmersX/Vessels");
  }
} // namespace ImmersX::Coral
