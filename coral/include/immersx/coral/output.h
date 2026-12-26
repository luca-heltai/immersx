// ---------------------------------------------------------------------
//
// Copyright (C) 2026 by Luca Heltai
//
// This file is part of the ImmersX application, based on the deal.II library.
//
// ---------------------------------------------------------------------

#ifndef immersx_coral_output_h
#define immersx_coral_output_h

#include <immersx/coral/metadata.h>
#include <immersx/core/linear_adapter.h>
#include <immersx/io/output_handler.h>

#include <memory>

#ifdef DEAL_II_WITH_TRILINOS
// EnTT detects this distributed vector as a sequence, but its iterators
// cover only locally owned entries. Expose it as an opaque vector instead.
namespace entt
{
  template <>
  struct meta_sequence_container_traits<dealii::TrilinosWrappers::MPI::Vector>;
}
#endif


namespace ImmersX::Coral
{
  template <int dim, int spacedim>
  using LinearAdapterFor =
    ImmersX::LinearAdapter<ImmersXLA::MPI::Vector, ImmersXLA::MPI::BlockVector>;

  template <typename Adapter, typename GlobalVector, typename FieldVector>
  class LinearStateAccessor : public ImmersX::StateAccessor<FieldVector>
  {
  public:
    LinearStateAccessor(const Adapter &adapter, const GlobalVector &state)
      : adapter_(adapter)
      , state_(state)
    {}

    const FieldVector &
    field(const ImmersX::FieldId field_id, const double) const override
    {
      return adapter_.field(state_, field_id);
    }

  private:
    const Adapter      &adapter_;
    const GlobalVector &state_;
  };

  template <int dim, int spacedim>
  void
  write_linear_output(
    const std::shared_ptr<
      ImmersX::OutputHandler<dim, spacedim, ImmersXLA::MPI::Vector>> &output,
    const std::shared_ptr<LinearAdapterFor<dim, spacedim>>           &adapter,
    const ImmersXLA::MPI::BlockVector                                &state,
    const double                                                      time)
  {
    LinearStateAccessor<LinearAdapterFor<dim, spacedim>,
                        ImmersXLA::MPI::BlockVector,
                        ImmersXLA::MPI::Vector>
      accessor(*adapter, state);
    output->write(accessor, time);
  }

  template <int dim, int spacedim>
  void
  register_linear_output_handler_types()
  {
    using Adapter       = LinearAdapterFor<dim, spacedim>;
    using AdapterHandle = std::shared_ptr<Adapter>;
    using FieldVector   = ImmersXLA::MPI::Vector;
    using GlobalVector  = ImmersXLA::MPI::BlockVector;
    using Parameters    = ImmersX::OutputHandlerParameters;
    using Handler       = ImmersX::OutputHandler<dim, spacedim, FieldVector>;
    using HandlerHandle = std::shared_ptr<Handler>;
    using Space         = ImmersX::FiniteElementSpaceView<dim, spacedim>;
    using ScalarField =
      ImmersX::Field<dim, spacedim, dealii::FEValuesExtractors::Scalar>;
    using VectorField =
      ImmersX::Field<dim, spacedim, dealii::FEValuesExtractors::Vector>;

    const auto handler_name =
      "ImmersX::OutputHandler<" + dimensions(dim, spacedim) + ">";
    coral::detail::set_type_alias<Handler>(handler_name);
    coral::detail::set_type_alias<HandlerHandle>(
      "ImmersX::OutputHandlerHandle<" + dimensions(dim, spacedim) + ">");
    coral::NodeObject::register_output_type<HandlerHandle>();

    const auto create_metadata = method_metadata(
      "Create output handler",
      "Output handler",
      "Semantic FE output. " + dimensions(dim, spacedim),
      "Create an output handler for one semantic finite-element space.",
      "OutputHandler",
      "create");
    coral::register_function(
      handler_name + "::create",
      std::function<
        HandlerHandle(const Space &, const Parameters &, const std::string &)>(
        [](const Space       &space,
           const Parameters  &parameters,
           const std::string &basename) {
          return std::make_shared<Handler>(space, parameters, basename);
        }))
      .input("space")
      .input("parameters")
      .input("basename")
      .metadata(create_metadata);

    coral::register_shared_method(
      handler_name + "::add_scalar_field",
      static_cast<void (Handler::*)(const ScalarField &)>(&Handler::add_field))
      .receiver("output")
      .input("field")
      .metadata(coral::RegistryMetadata{"OutputHandler::add_scalar_field",
                                        "Add scalar field",
                                        dimensions(dim, spacedim),
                                        "Register a scalar semantic field.",
                                        "OutputHandler",
                                        "add_scalar_field"});

    coral::register_shared_method(
      handler_name + "::add_vector_field",
      static_cast<void (Handler::*)(const VectorField &)>(&Handler::add_field))
      .receiver("output")
      .input("field")
      .metadata(coral::RegistryMetadata{"OutputHandler::add_vector_field",
                                        "Add vector field",
                                        dimensions(dim, spacedim),
                                        "Register a vector semantic field.",
                                        "OutputHandler",
                                        "add_vector_field"});

    coral::RegistryMetadata write_metadata;
    write_metadata.operation    = "OutputHandler::write_output";
    write_metadata.display_name = "Write output";
    write_metadata.variant_name = dimensions(dim, spacedim);
    write_metadata.description  = "Write semantic fields at one time.";
    write_metadata.class_name   = "OutputHandler";
    write_metadata.method_name  = "write_output";
    coral::register_function(handler_name + "::write_output",
                             std::function<void(const HandlerHandle &,
                                                const AdapterHandle &,
                                                const GlobalVector &,
                                                const double &)>(
                               &write_linear_output<dim, spacedim>))
      .input("output")
      .input("adapter")
      .input("state")
      .input("time")
      .metadata(write_metadata);
  }
} // namespace ImmersX::Coral

#endif // immersx_coral_output_h
