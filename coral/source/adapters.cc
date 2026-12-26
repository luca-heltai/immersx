// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include <immersx/coral/applications.h>
#include <immersx/coral/output.h>
#include <immersx/core/sundials_ida_adapter.h>
#include <immersx/core/sundials_kinsol_adapter.h>
#include <immersx/core/theta_method_adapter.h>
#include <immersx/physics/dynamic_biot_semidiscrete.h>
#include <immersx/physics/elastic_static.h>
#include <immersx/physics/elastodynamics_semidiscrete.h>
#include <immersx/physics/navier_stokes_semidiscrete.h>
#include <immersx/physics/poisson_residual.h>

namespace ImmersX::Coral
{
  using Block = ImmersXLA::MPI::Vector;
  using State = ImmersXLA::MPI::BlockVector;

  // A handle identifies both the fields and the execution that owns their
  // layout.
  template <typename Adapter, typename Problem>
  using Handle =
    decltype(std::declval<Adapter &>().add(std::declval<const Problem &>(),
                                           std::string{}));

  template <typename Adapter, typename Problem>
  void
  register_contributor(const std::string &key, const std::string &label)
  {
    using Fields = Handle<Adapter, Problem>;
    coral::detail::set_type_alias<Fields>(key + "::Fields");
    coral::register_function(key,
                             [](std::shared_ptr<Adapter> &adapter,
                                const Problem            &problem,
                                const std::string        &prefix) {
                               return adapter->add(problem, prefix);
                             })
      .display_name("Add " + label)
      .description(
        "Register the prepared problem before creating the state. Give each contribution a distinct prefix.")
      .input("adapter", "Execution adapter")
      .input("problem", "Problem")
      .input("prefix", "Field prefix")
      .output("result", "Registered fields")
      .category("ImmersX/Adapters");
  }

  template <typename Fields, typename Field>
  void
  register_state_field(const std::string &key,
                       const std::string &label,
                       Field              field)
  {
    coral::register_function(
      key,
      [field](const Fields &handle, const State &state) -> Block {
        return handle.adapter().field(state, handle.fields().*field);
      })
      .display_name(label)
      .description(
        "Copy the distributed field from the matching execution state.")
      .input("fields", "Registered fields")
      .input("state", "Execution state")
      .output("result", label)
      .category("ImmersX/Adapters");
  }

  template <typename Adapter, typename Problem, typename Initialize>
  void
  register_initial_state(const std::string &key,
                         const std::string &label,
                         Initialize         initialize)
  {
    using Fields = Handle<Adapter, Problem>;
    coral::register_function(
      key + "::initialize",
      [initialize](const Fields  &handle,
                   const Problem &problem,
                   State         &state,
                   State         &rate) {
        initialize(handle.adapter(), handle, problem, state, rate);
      })
      .display_name("Initialize " + label)
      .description(
        "Fill only this contributor's blocks of the state and its time derivative.")
      .input("fields", "Registered fields")
      .input("problem", "Initialized problem")
      .input("state", "State")
      .input("rate", "State derivative")
      .category("ImmersX/Adapters");
  }

  template <typename Adapter, int dim, int spacedim>
  void
  register_steady_solid(const std::string &name)
  {
    using Solid = ElasticStaticProblem<dim, spacedim>;
    const auto key =
      name + "::add_elastic_static<" + dimensions(dim, spacedim) + ">";
    register_contributor<Adapter, Solid>(key, "static elasticity");
    register_state_field<Handle<Adapter, Solid>>(
      key + "::displacement",
      "Displacement",
      &ElasticStaticFields<dim, spacedim>::displacement);
  }

  template <int dim, int spacedim>
  void
  register_steady_contributors()
  {
    using Solid = ElasticStaticProblem<dim, spacedim>;
    register_steady_solid<LinearAdapterFor<dim, spacedim>, dim, spacedim>(
      "ImmersX::LinearExecution");
    coral::register_method(operation_id("ElasticStatic", dim, spacedim) +
                             "::set_solution",
                           &Solid::set_solution)
      .receiver("problem", "Static elasticity")
      .input("solution", "Displacement")
      .display_name("Accept static solution")
      .description(
        "Apply displacement constraints and refresh the locally relevant solution.")
      .category("ImmersX/Static elasticity");
#ifdef DEAL_II_WITH_SUNDIALS
    using Steady  = KINSOLAdapter<Block, State>;
    using Poisson = PoissonSolver<dim, spacedim>;
    register_steady_solid<Steady, dim, spacedim>("ImmersX::KINSOLAdapter");
    const auto key =
      "ImmersX::KINSOLAdapter::add_poisson<" + dimensions(dim, spacedim) + ">";
    register_contributor<Steady, Poisson>(key, "Poisson to KINSOL");
    register_state_field<Handle<Steady, Poisson>>(
      key + "::solution",
      "Poisson solution",
      &PoissonFields<dim, spacedim>::solution);
#endif
  }

  template <typename Adapter, int dim, int spacedim>
  void
  register_transient_solid(const std::string &name)
  {
    using Solid  = ElastodynamicsSolver<dim, spacedim>;
    using Fields = Handle<Adapter, Solid>;
    const auto key =
      name + "::add_elastodynamics<" + dimensions(dim, spacedim) + ">";
    register_contributor<Adapter, Solid>(key, "elastodynamics");
    register_initial_state<Adapter, Solid>(
      key,
      "elastodynamics",
      [](auto       &adapter,
         const auto &handle,
         const auto &problem,
         auto       &state,
         auto       &rate) {
        initialize_elastodynamics_adapter_state(
          adapter, handle, problem, state, rate);
      });
    register_state_field<Fields>(
      key + "::displacement",
      "Displacement",
      &ElastodynamicsFields<dim, spacedim>::displacement);
    register_state_field<Fields>(
      key + "::velocity",
      "Solid velocity",
      &ElastodynamicsFields<dim, spacedim>::velocity);
  }

  template <typename Adapter, int dim>
  void
  register_transient_contributors(const std::string &name)
  {
    register_transient_solid<Adapter, 1, dim>(name);
    if constexpr (dim >= 2)
      {
        register_transient_solid<Adapter, 2, dim>(name);
        using Biot = DynamicBiotProblem<dim>;
        using Flow = NavierStokesSolver<dim>;
        const auto biot =
          name + "::add_dynamic_biot<" + std::to_string(dim) + ">";
        const auto flow =
          name + "::add_navier_stokes<" + std::to_string(dim) + ">";
        register_contributor<Adapter, Biot>(biot, "dynamic Biot");
        register_initial_state<Adapter, Biot>(
          biot,
          "dynamic Biot",
          [](auto       &adapter,
             const auto &handle,
             const auto &problem,
             auto       &state,
             auto       &rate) {
            initialize_dynamic_biot_adapter_state(
              adapter, handle, problem, state, rate);
          });
        using B = Handle<Adapter, Biot>;
        register_state_field<B>(biot + "::displacement",
                                "Displacement",
                                &DynamicBiotFields<dim>::displacement);
        register_state_field<B>(biot + "::velocity",
                                "Solid velocity",
                                &DynamicBiotFields<dim>::velocity);
        register_state_field<B>(biot + "::total_pressure",
                                "Total pressure",
                                &DynamicBiotFields<dim>::total_pressure);
        register_state_field<B>(biot + "::pore_pressure",
                                "Pore pressure",
                                &DynamicBiotFields<dim>::pore_pressure);
        register_contributor<Adapter, Flow>(flow, "Navier-Stokes");
        register_initial_state<Adapter, Flow>(
          flow,
          "Navier-Stokes",
          [](auto       &adapter,
             const auto &handle,
             const auto &problem,
             auto       &state,
             auto       &rate) {
            const auto &fields                    = handle.fields();
            adapter.field(state, fields.velocity) = problem.solution().block(0);
            adapter.field(state, fields.pressure) = problem.solution().block(1);
            adapter.field(rate, fields.velocity)  = 0.;
            adapter.field(rate, fields.pressure)  = 0.;
          });
        register_state_field<Handle<Adapter, Flow>>(
          flow + "::velocity",
          "Fluid velocity",
          &NavierStokesFields<dim>::velocity);
        register_state_field<Handle<Adapter, Flow>>(
          flow + "::pressure", "Pressure", &NavierStokesFields<dim>::pressure);
      }
    if constexpr (dim == 3)
      register_transient_solid<Adapter, 3, dim>(name);
  }

  template <typename Adapter>
  void
  register_state(const std::string &name, const std::string &label)
  {
    coral::register_shared_method(name + "::make_state", &Adapter::make_state)
      .display_name("Create " + label + " state")
      .description(
        "Allocate a distributed block vector after registering all contributors.")
      .receiver("adapter", label)
      .output("result", "State")
      .category("ImmersX/Adapters");
  }

  template <int spacedim>
  void
  register_adapters()
  {
    using Theta             = ThetaMethodAdapter<Block, State>;
    const std::string theta = "ImmersX::ThetaMethodAdapter";
    register_parameter_type<TimeIntervalParameters>(
      "ImmersX::TimeIntervalParameters", "Time interval");
    register_parameter_type<FixedStepParameters>("ImmersX::FixedStepParameters",
                                                 "Fixed step parameters");
    coral::register_method("ImmersX::FixedStepParameters::offer_theta_method",
                           &FixedStepParameters::offer_theta_method)
      .receiver("parameters", "Fixed step parameters")
      .mutex(parameter_acceptor_mutex)
      .display_name("Declare theta tolerances")
      .description(
        "Declare additional theta solver controls before reading the parameter file.")
      .category("ImmersX/Parameters");
    coral::detail::set_type_alias<std::shared_ptr<Theta>>(theta);
    coral::register_function(theta + "::create",
                             [](const TimeIntervalParameters &interval,
                                const FixedStepParameters    &steps) {
                               return std::make_shared<Theta>(interval,
                                                              steps,
                                                              MPI_COMM_WORLD);
                             })
      .display_name("Theta method adapter")
      .description(
        "Create a fixed-step backward Euler or trapezoidal execution.")
      .input("interval", "Time interval")
      .input("steps", "Fixed steps")
      .output("result", "Theta method adapter")
      .category("ImmersX/Adapters");
    register_state<Theta>(theta, "Theta");
    register_transient_contributors<Theta, spacedim>(theta);
    coral::register_shared_method(theta + "::theta", &Theta::theta)
      .receiver("adapter", "Theta method adapter")
      .output("result", "Theta")
      .display_name("Theta coefficient")
      .description(
        "Read the coefficient for the selected integration strategy.")
      .category("ImmersX/Adapters");
    coral::register_shared_method(theta + "::solve", &Theta::solve)
      .receiver("adapter", "Theta method adapter")
      .input("state", "State")
      .input("rate", "State derivative")
      .input("cycle", "Refinement cycle")
      .output("result", "Steps")
      .display_name("Solve with theta method")
      .description(
        "Advance state and derivative over the configured interval. Use cycle zero for the first mesh.")
      .category("ImmersX/Adapters");

#ifdef DEAL_II_WITH_SUNDIALS
    using IDA             = IDAAdapter<Block, State>;
    const std::string ida = "ImmersX::IDAAdapter";
    register_parameter_type<IDAParameters>("ImmersX::IDAParameters",
                                           "IDA parameters");
    coral::detail::set_type_alias<std::shared_ptr<IDA>>(ida);
    coral::register_function(ida + "::create",
                             [](const TimeIntervalParameters &interval,
                                const IDAParameters          &parameters) {
                               return std::make_shared<IDA>(interval,
                                                            parameters,
                                                            MPI_COMM_WORLD);
                             })
      .display_name("IDA adapter")
      .description("Create an adaptive SUNDIALS time integrator.")
      .input("interval", "Time interval")
      .input("parameters", "IDA parameters")
      .output("result", "IDA adapter")
      .category("ImmersX/Adapters");
    register_state<IDA>(ida, "IDA");
    register_transient_contributors<IDA, spacedim>(ida);
    coral::register_shared_method(ida + "::solve", &IDA::solve_and_release)
      .receiver("adapter", "IDA adapter")
      .input("state", "State")
      .input("rate", "State derivative")
      .output("result", "Steps")
      .display_name("Solve with IDA")
      .description(
        "Integrate the composed system and update its state and derivative.")
      .category("ImmersX/Adapters");
    using Steady             = KINSOLAdapter<Block, State>;
    const std::string kinsol = "ImmersX::KINSOLAdapter";
    register_parameter_type<KINSOLAdapterParameters>(
      "ImmersX::KINSOLAdapterParameters", "KINSOL parameters");
    coral::detail::set_type_alias<std::shared_ptr<Steady>>(kinsol);
    coral::register_function(kinsol + "::create",
                             [](const KINSOLAdapterParameters &parameters) {
                               return std::make_shared<Steady>(parameters,
                                                               MPI_COMM_WORLD);
                             })
      .display_name("KINSOL adapter")
      .description("Create a steady nonlinear solver for algebraic problems.")
      .input("parameters", "KINSOL parameters")
      .output("result", "KINSOL adapter")
      .category("ImmersX/Adapters");
    register_state<Steady>(kinsol, "KINSOL");
    coral::register_shared_method(kinsol + "::solve", &Steady::solve)
      .receiver("adapter", "KINSOL adapter")
      .input("state", "Initial guess")
      .output("result", "Iterations")
      .display_name("Solve with KINSOL")
      .description(
        "Solve the nonlinear system in place from the supplied initial guess.")
      .category("ImmersX/Adapters");
#endif
    register_steady_contributors<1, spacedim>();
    if constexpr (spacedim >= 2)
      register_steady_contributors<2, spacedim>();
    if constexpr (spacedim == 3)
      register_steady_contributors<3, spacedim>();
  }
  template void
  register_adapters<IMMERSX_CORAL_SPACEDIM>();
} // namespace ImmersX::Coral
