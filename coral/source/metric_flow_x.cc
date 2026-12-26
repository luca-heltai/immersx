// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0
#include <immersx/coral/applications.h>
#include <immersx/coral/output.h>
#include <immersx/core/sundials_ida_adapter.h>
#include <immersx/core/theta_method_adapter.h>
#include <immersx/physics/metric_flow_x.h>
#include <immersx/physics/metric_flow_x_elastostatic_replay.h>

namespace ImmersX::Coral
{
  using BloodFlow = ::MetricFlowX::BloodFlowSystem<1, 3>;
  using State     = ImmersXLA::MPI::BlockVector;

  template <typename Adapter>
  void
  register_flow_contributor(const std::string &name)
  {
    using Fields   = ProblemHandle<Adapter, MetricFlowXFields>;
    const auto key = name + "::add_metric_flow_x";
    coral::detail::set_type_alias<Fields>(key + "::Fields");
    coral::register_function(key,
                             [](std::shared_ptr<Adapter> &adapter,
                                BloodFlow                &flow,
                                const std::string        &prefix) {
                               return adapter->add(metric_flow_x(flow), prefix);
                             })
      .display_name("Add MetricFlowX")
      .description(
        "Register a prepared blood flow system before allocating the state.")
      .input("adapter", "Time adapter")
      .input("problem", "Blood flow")
      .input("prefix", "Field prefix")
      .output("result", "Registered fields")
      .category("ImmersX/Adapters");
    coral::register_function(
      key + "::initialize",
      [](const Fields                 &handle,
         BloodFlow                    &flow,
         State                        &state,
         State                        &rate,
         const TimeIntervalParameters &interval) {
        auto       &adapter = handle.adapter();
        const auto &field   = handle.fields().state;
        flow.initialize_state(adapter.field(state, field),
                              interval.initial_time);
        flow.initialize_state_derivative(adapter.field(rate, field),
                                         interval.initial_time);
      })
      .display_name("Initialize MetricFlowX")
      .description(
        "Fill the flow blocks of state and derivative at the initial time.")
      .input("fields", "Registered fields")
      .input("problem", "Blood flow")
      .input("state", "State")
      .input("rate", "State derivative")
      .input("interval", "Time interval")
      .category("ImmersX/Adapters");
    coral::register_function(
      key + "::state",
      [](const Fields &handle,
         const State  &state) -> ::MetricFlowX::VectorType {
        return handle.adapter().field(state, handle.fields().state);
      })
      .display_name("Blood flow state")
      .description("Copy the blood flow block from the execution state.")
      .input("fields", "Registered fields")
      .input("state", "State")
      .output("result", "Blood flow state")
      .category("ImmersX/Adapters");
  }

  void
  register_metric_flow_x()
  {
    const std::string flow = "MetricFlowX::BloodFlowSystem<1,3>";
    coral::register_constructor<BloodFlow>(flow)
      .display_name("Blood flow system")
      .description(
        "Declare the native MetricFlowX parameters for a one-dimensional vessel network.")
      .mutex(parameter_acceptor_mutex)
      .output("result", "Blood flow")
      .category("ImmersX/Vessels");
    coral::register_method(
      flow + "::initialize_params",
      static_cast<void (BloodFlow::*)(const std::string &)>(
        &BloodFlow::initialize_params))
      .display_name("Read blood flow parameters")
      .description(
        "Read the MetricFlowX parameter file after declaring all time parameters.")
      .mutex(parameter_acceptor_mutex)
      .receiver("problem", "Blood flow")
      .input("parameter_file", "Parameter file")
      .category("ImmersX/Vessels");
    coral::register_method(
      flow + "::setup", static_cast<void (BloodFlow::*)()>(&BloodFlow::setup))
      .display_name("Prepare blood flow")
      .description("Build the initialized network and its discretization.")
      .receiver("problem", "Blood flow")
      .category("ImmersX/Vessels");
    register_flow_contributor<
      ThetaMethodAdapter<::MetricFlowX::VectorType, State>>(
      "ImmersX::ThetaMethodAdapter");
    register_flow_contributor<IDAAdapter<::MetricFlowX::VectorType, State>>(
      "ImmersX::IDAAdapter");

    using Replay             = MetricFlowXElastostaticReplay;
    using Parameters         = MetricFlowXElastostaticReplayParameters;
    const std::string replay = "ImmersX::MetricFlowXElastostaticReplay";
    register_parameter_type<Parameters>(replay + "Parameters",
                                        "Flow replay parameters");
    coral::register_constructor<Replay, const Parameters &>(replay)
      .display_name("Elastostatic replay")
      .description(
        "Create an elastostatic replay of saved MetricFlowX checkpoints.")
      .input("parameters", "Replay parameters")
      .output("result", "Replay")
      .category("ImmersX/Vessels");
    coral::register_method(replay + "::run", &Replay::run)
      .display_name("Run elastostatic replay")
      .description(
        "Load and solve all checkpoints. Run in a dedicated graph because setup clears the parameter registry.")
      .mutex(parameter_acceptor_mutex)
      .receiver("problem", "Replay")
      .category("ImmersX/Vessels");
    coral::register_method(replay + "::setup", &Replay::setup)
      .display_name("Prepare replay")
      .description(
        "Load the flow layout once. This clears the global parameter registry.")
      .mutex(parameter_acceptor_mutex)
      .receiver("problem", "Replay")
      .category("ImmersX/Vessels");
    coral::register_method(replay + "::solve_step", &Replay::solve_step)
      .display_name("Solve replay step")
      .description("Load a zero-based checkpoint and solve for displacement.")
      .receiver("problem", "Replay")
      .input("step", "Step")
      .category("ImmersX/Vessels");
    coral::register_method(replay + "::output_step", &Replay::output_step)
      .display_name("Write replay step")
      .description("Write the most recently solved checkpoint.")
      .receiver("problem", "Replay")
      .input("step", "Step")
      .category("ImmersX/Vessels");
    coral::register_method(replay + "::time", &Replay::time)
      .display_name("Replay time")
      .description("Read the time at a zero-based checkpoint.")
      .receiver("problem", "Replay")
      .input("step", "Step")
      .output("result", "Time")
      .category("ImmersX/Vessels");
    coral::register_method(replay + "::n_steps", &Replay::n_steps)
      .display_name("Replay length")
      .description("Count the available checkpoints after setup.")
      .receiver("problem", "Replay")
      .output("result", "Steps")
      .category("ImmersX/Vessels");
    coral::register_method(replay + "::residual_norm", &Replay::residual_norm)
      .display_name("Replay residual")
      .description("Read the residual norm after solving a checkpoint.")
      .receiver("problem", "Replay")
      .output("result", "Residual norm")
      .category("ImmersX/Vessels");
  }
} // namespace ImmersX::Coral
