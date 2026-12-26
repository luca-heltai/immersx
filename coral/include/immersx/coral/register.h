// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_register_h
#define immersx_coral_register_h

#include <deal.II/base/mpi.h>

#include <coral_log.h>
#include <coral_network.h>
#include <coral_plugin.h>
#include <immersx/coral/elasticity.h>
#include <immersx/coral/fibers.h>
#include <immersx/coral/fields.h>
#include <immersx/coral/lifted_poisson.h>
#include <immersx/coral/linear_execution.h>
#include <immersx/coral/local_co_refinement.h>
#include <immersx/coral/vtk.h>
#include <immersx/coral/workflows.h>
#include <nlohmann/json.hpp>

namespace ImmersX::Coral
{
  inline void
  register_common_types()
  {
    coral::detail::set_type_alias<unsigned int>("unsigned int");
    coral::detail::set_type_alias<std::string>("std::string");
    coral::detail::set_type_alias<std::vector<double>>("std::vector<double>");
    coral::detail::set_type_alias<ImmersX::FieldId>("ImmersX::FieldId");
    coral::detail::set_type_alias<dealii::ParameterAcceptor>(
      "dealii::ParameterAcceptor");

    coral::NodeObject::register_abstract_type<dealii::ParameterAcceptor>();

    coral::NodeObject::register_elementary_type<std::string>();
    coral::NodeObject::register_elementary_type<bool>();
    coral::NodeObject::register_elementary_type<int>();
    coral::NodeObject::register_elementary_type<unsigned int>();
    coral::NodeObject::register_elementary_type<double>();
    coral::NodeObject::register_elementary_type<std::vector<double>>();
    coral::NodeObject::register_output_type<ImmersX::FieldId>();
    coral::Network::register_node();
  }
  void
  register_lifted_elasticity_operations();

  template <int spacedim>
  void
  register_immersx_types()
  {
    register_common_types();
    register_initialize_parameter_types();
#ifdef DEAL_II_WITH_VTK
    register_vtk_types<1, spacedim>();
#endif
    register_primitive_domain_types<1, spacedim>();
    register_function_types<spacedim>();
    register_field_types<1, spacedim>();
    register_poisson_types<1, spacedim>();
    register_elastic_static_types<1, spacedim>();
    register_elastodynamics_types<1, spacedim>();
    if constexpr (spacedim >= 2)
      {
#ifdef DEAL_II_WITH_VTK
        register_vtk_types<2, spacedim>();
#endif
        register_primitive_domain_types<2, spacedim>();
        register_field_types<2, spacedim>();
        register_poisson_types<2, spacedim>();
        register_elastic_static_types<2, spacedim>();
        register_elastodynamics_types<2, spacedim>();
        if constexpr (spacedim == 2)
          {
            register_owned_finite_element_space_types<1, spacedim>();
            register_linear_problem_operations<1, spacedim>();
            register_linear_problem_operations<2, spacedim>();
            register_linear_execution_types();
            register_primitive_types<2, spacedim>();
            register_fiber_reinforced_types<2>();
            register_fiber_reinforced_composition_types<2>();
#ifdef DEAL_II_WITH_SUNDIALS
            register_ida_elastodynamics_types();
#endif
          }
      }
    if constexpr (spacedim >= 3)
      {
#ifdef DEAL_II_WITH_VTK
        register_vtk_types<3, spacedim>();
#endif
        register_primitive_domain_types<3, spacedim>();
        register_field_types<3, spacedim>();
        register_poisson_types<3, spacedim>();
        register_elastic_static_types<3, spacedim>();
        register_elastodynamics_types<3, spacedim>();
        if constexpr (spacedim == 3)
          {
            register_coupled_poisson_elasticity_types();
            register_fiber_reinforced_types<3>();
            register_fiber_reinforced_composition_types<3>();
            register_reduced_poisson_types();
            register_owned_finite_element_space_types<1, spacedim>();
            register_linear_execution_types<spacedim>();
            register_lifted_poisson_types();
            register_primitive_field_operations<1, spacedim>();
            register_lifted_elasticity_operations();
          }
      }
    register_local_co_refinement_types<spacedim>();
  }

  template <int spacedim>
  struct PluginState
  {
    static inline std::unique_ptr<dealii::Utilities::MPI::MPI_InitFinalize>
      mpi_session;
  };

  template <int spacedim>
  inline std::string
  plugin_name()
  {
    return "immersx-coral-" + std::to_string(spacedim) + "d";
  }

  template <int spacedim>
  int
  load_plugin(const char *subjson, const CoralLogger *logger)
  {
    coral_active_logger      = logger;
    coral_active_plugin_name = coral_plugin_name();

    unsigned int max_num_threads = dealii::numbers::invalid_unsigned_int;
    std::vector<std::string> args;

    if (subjson != nullptr)
      {
        try
          {
            const auto init = nlohmann::json::parse(subjson);
            if (init.contains("MPI"))
              {
                const auto &mpi = init.at("MPI");
                max_num_threads = mpi.value("max_num_threads", max_num_threads);
                args            = mpi.value("args", args);
              }
          }
        catch (const std::exception &exception)
          {
            coral_log_error("Invalid ImmersX plugin initialization JSON: %s",
                            exception.what());
            return 1;
          }
      }

    // ImmersX uses MPI-backed deal.II data structures even for a one-rank
    // local run.  The platform-level MPI setting controls whether the host
    // is launched with multiple ranks, not whether the MPI runtime exists.
    // Initialize it here when the host has not already done so, before Coral
    // creates its worker threads or constructs any workflow node.
    if (!dealii::Utilities::MPI::job_supports_mpi())
      {
        std::vector<char *> argv;
        argv.reserve(args.size());
        for (auto &argument : args)
          argv.push_back(argument.data());
        int    argc     = static_cast<int>(argv.size());
        char **argv_ptr = argv.data();
        PluginState<spacedim>::mpi_session =
          std::make_unique<dealii::Utilities::MPI::MPI_InitFinalize>(
            argc, argv_ptr, max_num_threads);
      }

    register_immersx_types<spacedim>();
    return 0;
  }

  template <int spacedim>
  void
  unload_plugin()
  {
    PluginState<spacedim>::mpi_session.reset();
  }
} // namespace ImmersX::Coral

#endif // immersx_coral_register_h
