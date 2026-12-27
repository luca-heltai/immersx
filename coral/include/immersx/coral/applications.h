// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#ifndef immersx_coral_applications_h
#define immersx_coral_applications_h

#include <immersx/coral/metadata.h>
#include <immersx/coral/parameters.h>

namespace ImmersX::Coral
{
  /** A native driver retains a reference to its initialized parameters.
   * Keep the two nodes separate so a graph can share the parameter object.
   */
  template <typename Problem, typename Parameters>
  void
  register_driver(const std::string &name,
                  const std::string &label,
                  const std::string &description)
  {
    coral::register_constructor<Problem, const Parameters &>(name)
      .display_name(label)
      .description("Create " + label + " from initialized parameters.")
      .input("parameters", "Parameters")
      .output("result", label)
      .category("ImmersX/Problems");
    coral::register_method(name + "::run", &Problem::run)
      .display_name("Run " + label)
      .description(description)
      .mutex(parameter_acceptor_mutex)
      .receiver("problem", label)
      .category("ImmersX/Problems");
  }

  template <int spacedim>
  void
  register_applications();
  template <int spacedim>
  void
  register_frequency_problems();
  template <int spacedim>
  void
  register_adapters();
  void
  register_vascular_problems();
  void
  register_metric_flow_x();
} // namespace ImmersX::Coral
#endif
