// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include <immersx/coral/applications.h>
#include <immersx/physics/fiber_reinforced_elasticity_freq.h>

namespace ImmersX::Coral
{
  template <int dim, int spacedim>
  void
  register_harmonic_pair()
  {
    using Solid      = ElasticityFreqProblem<dim, spacedim>;
    using Parameters = ElasticityFreqProblemParameters<dim, spacedim>;
    const auto name  = operation_id("ElasticityFreqProblem", dim, spacedim);
    register_parameter_type<Parameters>(
      operation_id("ElasticityFreqProblemParameters", dim, spacedim),
      "Harmonic elasticity parameters");
    register_driver<Solid, Parameters>(
      name,
      "Harmonic elasticity",
      "Solve for real and imaginary displacements at the configured frequencies.");
    coral::register_method(name + "::prepare_frequency",
                           &Solid::prepare_frequency)
      .receiver("problem", "Harmonic elasticity")
      .input("frequency_hz", "Frequency (Hz)")
      .display_name("Prepare frequency")
      .description("Prepare the harmonic operator at a given frequency.")
      .category("ImmersX/Harmonic elasticity");
    coral::register_method(name + "::frequency", &Solid::frequency)
      .receiver("problem", "Harmonic elasticity")
      .output("result", "Frequency (Hz)")
      .display_name("Current frequency")
      .description("Read the current excitation frequency.")
      .category("ImmersX/Harmonic elasticity");

    using Fiber = FiberReinforcedElasticityFreq<dim, spacedim>;
    using FiberParameters =
      FiberReinforcedElasticityFreqParameters<dim, spacedim>;
    const auto fiber =
      operation_id("FiberReinforcedElasticityFreq", dim, spacedim);
    register_parameter_type<FiberParameters>(
      operation_id("FiberReinforcedElasticityFreqParameters", dim, spacedim),
      "Harmonic fiber parameters");
    register_driver<Fiber, FiberParameters>(
      fiber,
      "Harmonic fiber elasticity",
      "Solve for matrix and fiber displacements over the frequency sweep.");
    coral::register_method(fiber + "::setup", &Fiber::setup)
      .receiver("problem", "Fiber problem")
      .display_name("Set up harmonic fibers")
      .description(
        "Prepare both mechanical problems before solving single frequencies.")
      .category("ImmersX/Harmonic elasticity");
    coral::register_method(fiber + "::solve_frequency", &Fiber::solve_frequency)
      .receiver("problem", "Fiber problem")
      .input("frequency", "Frequency (Hz)")
      .input("index", "Output index")
      .display_name("Solve one frequency")
      .description(
        "Compute the coupled solution for one excitation frequency after setup.")
      .category("ImmersX/Harmonic elasticity");
    coral::register_method(fiber + "::residual_norm", &Fiber::residual_norm)
      .receiver("problem", "Fiber problem")
      .output("result", "Residual norm")
      .display_name("Harmonic residual")
      .description("Read the coupled system residual norm.")
      .category("ImmersX/Harmonic elasticity");
    coral::register_method(fiber + "::continuity_norm", &Fiber::continuity_norm)
      .receiver("problem", "Fiber problem")
      .output("result", "Continuity norm")
      .display_name("Harmonic continuity")
      .description("Read the norm of the fiber continuity defect.")
      .category("ImmersX/Harmonic elasticity");
    coral::register_method(fiber + "::reinforcement_measure",
                           &Fiber::reinforcement_measure)
      .receiver("problem", "Fiber problem")
      .output("result", "Reinforcement measure")
      .display_name("Reinforcement measure")
      .description("Measure the extent of the fiber reinforcement.")
      .category("ImmersX/Harmonic elasticity");
  }

  template <int spacedim>
  void
  register_frequency_problems()
  {
    register_harmonic_pair<1, spacedim>();
    if constexpr (spacedim >= 2)
      register_harmonic_pair<2, spacedim>();
    if constexpr (spacedim == 3)
      register_harmonic_pair<3, spacedim>();
  }
  template void
  register_frequency_problems<IMMERSX_CORAL_SPACEDIM>();
} // namespace ImmersX::Coral
