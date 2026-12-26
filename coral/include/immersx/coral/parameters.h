// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_parameters_h
#define immersx_coral_parameters_h

#include <deal.II/base/mpi.h>
#include <deal.II/base/parameter_acceptor.h>

#include <coral.h>
#include <immersx/io/utils.h>

#include <filesystem>
#include <string>
#include <type_traits>
#include <utility>

namespace ImmersX::Coral
{
  // All acceptors share the deal.II registry and its current subsection,
  // even when different nodes read different parameter files.
  inline constexpr char parameter_acceptor_mutex[] =
    "dealii::ParameterAcceptor";

  inline void
  initialize_parameter_file(const std::string &file_name)
  {
    const auto communicator = MPI_COMM_WORLD;
    const auto rank = dealii::Utilities::MPI::this_mpi_process(communicator);
    const std::filesystem::path parameter_path(file_name);
    auto                        used_parameter_path = parameter_path;
    used_parameter_path.replace_filename(parameter_path.stem().string() +
                                         "_used" +
                                         parameter_path.extension().string());

    bool file_exists = false;
    if (rank == 0)
      file_exists = std::filesystem::exists(parameter_path);

    file_exists =
      dealii::Utilities::MPI::broadcast(communicator, file_exists, 0);
    if (file_exists)
      {
        // Keep ImmersX's two-pass initialization and its normal exception
        // behavior for unreadable or invalid existing files.
        ImmersX::initialize_parameters(file_name, used_parameter_path.string());
        return;
      }

    std::string directory_error;
    if (rank == 0)
      try
        {
          const auto parent = parameter_path.parent_path();
          if (!parent.empty())
            std::filesystem::create_directories(parent);
        }
      catch (const std::filesystem::filesystem_error &error)
        {
          directory_error = error.what();
        }

    directory_error =
      dealii::Utilities::MPI::broadcast(communicator, directory_error, 0);
    AssertThrow(directory_error.empty(),
                dealii::ExcMessage(
                  "Could not create the parent directory for Coral parameter "
                  "file '" +
                  file_name + "': " + directory_error));

    if (rank == 0)
      {
        try
          {
            ImmersX::initialize_parameters(file_name);
          }
        catch (const dealii::ExcMessage &error)
          {
            // ImmersX deliberately throws after generating a missing input
            // file. Continue only for that documented first-run exception;
            // declaration and generation errors remain errors.
            const std::string message = error.what();
            AssertThrow(message.find("We created it for you.") !=
                          std::string::npos,
                        dealii::ExcMessage(message));
          }
      }

#ifdef DEAL_II_WITH_MPI
    AssertThrowMPI(MPI_Barrier(communicator));
#endif

    // Parse the generated file in the same execution, including on rank zero,
    // using ImmersX's two-pass initialization.
    ImmersX::initialize_parameters(file_name, used_parameter_path.string());
  }

  template <std::size_t>
  using parameter_acceptor_reference = dealii::ParameterAcceptor &;

  template <std::size_t... I>
  void
  register_initialize_parameters(std::index_sequence<I...>)
  {
    const auto function = [](parameter_acceptor_reference<I>... parameters,
                             const std::string &file_name) {
      (static_cast<void>(parameters), ...);
      initialize_parameter_file(file_name);
    };

    auto registration =
      coral::register_function("ImmersX::initialize_parameters<" +
                                 std::to_string(sizeof...(I)) + ">",
                               function);
    (registration.input("parameter_" + std::to_string(I + 1),
                        "Parameters " + std::to_string(I + 1)),
     ...);
    registration.input("parameter_file", "Parameter file")
      .mutex(parameter_acceptor_mutex);

    coral::RegistryMetadata metadata;
    metadata.operation    = "Initialize parameters";
    metadata.display_name = "Initialize parameters";
    metadata.variant_name =
      std::to_string(sizeof...(I)) +
      (sizeof...(I) == 1 ? " parameter object" : " parameter objects");
    metadata.description =
      "Initialize all live ParameterAcceptor objects from a parameter file.";

    registration.metadata(metadata).category("ImmersX/Parameters");
  }

  template <std::size_t... Arity>
  void
  register_initialize_parameter_families(std::index_sequence<Arity...>)
  {
    (register_initialize_parameters(std::make_index_sequence<Arity + 1>{}),
     ...);
  }

  inline void
  register_initialize_parameter_types()
  {
    register_initialize_parameter_families(std::make_index_sequence<8>{});
  }

  template <typename Parameters>
  void
  register_parameter_type(const std::string &type_name,
                          const std::string &label)
  {
    static_assert(std::is_base_of_v<dealii::ParameterAcceptor, Parameters>,
                  "Coral parameter types must derive from ParameterAcceptor.");

    auto registration = [&] {
      if constexpr (std::is_constructible_v<Parameters, const std::string &>)
        return coral::register_constructor<Parameters, const std::string &>(
          type_name);
      else
        return coral::register_constructor<Parameters>(type_name);
    }();
    if constexpr (std::is_constructible_v<Parameters, const std::string &>)
      registration.input("subsection", "Parameter subsection");
    registration.display_name(label)
      .description("Declare " + label +
                   " before initializing the parameter file.")
      .output("result", label)
      .category("ImmersX/Parameters")
      .mutex(parameter_acceptor_mutex);
    coral::NodeObject::register_base<Parameters, dealii::ParameterAcceptor>();
  }
} // namespace ImmersX::Coral

#endif // immersx_coral_parameters_h
