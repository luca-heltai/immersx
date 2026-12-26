// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0
#include <immersx/coral/register_primitives.h>
#include <immersx/physics/lifted_poisson.h>

namespace ImmersX::Coral
{
  void
  register_lifted_poisson_types()
  {
    register_parameter_type<LiftedPoissonParameters>(
      "ImmersX::LiftedPoissonParameters", "Lifted Poisson parameters");
    coral::register_function("ImmersX::run_lifted_poisson",
                             &ImmersX::run_lifted_poisson)
      .display_name("Run lifted Poisson")
      .description("Solve the coupled bulk and modal Poisson problem.")
      .input("parameters", "Lifted Poisson parameters")
      .mutex(parameter_acceptor_mutex)
      .category("ImmersX/Problems");
    using Bulk  = ImmersX::Field<3, 3, dealii::FEValuesExtractors::Scalar>;
    using Modal = ImmersX::Field<1, 3, dealii::FEValuesExtractors::Scalar>;
    using Lift  = ImmersX::TensorProductLift<1, 2, 3>;
    using NativeGeometry = ImmersX::ModalLiftedObservable<Modal>;
    using NativeInteraction =
      ImmersX::LiftedMultiplierInteraction<Bulk, NativeGeometry>;
    using Geometry      = std::shared_ptr<NativeGeometry>;
    using Interaction   = std::shared_ptr<NativeInteraction>;
    using Adapter       = ImmersX::LiftedPoissonAdapter;
    using AdapterHandle = std::shared_ptr<Adapter>;
    using State         = ImmersX::LiftedPoissonState;
    using Input         = ImmersX::ImportedFiniteElementFields<1, 3>::FieldView;
    using Function      = ImmersX::Function<3>;
    register_parameter_type<Lift>("ImmersX::TensorProductLift<1,2,3>",
                                  "Modal lift parameters");
    coral::detail::set_type_alias<Geometry>(
      "ImmersX::ModalLiftedObservable<1,2,3>");
    coral::detail::set_type_alias<Interaction>(
      "ImmersX::LiftedMultiplierInteraction<3>");
    coral::NodeObject::register_output_type<Geometry>();
    coral::NodeObject::register_output_type<Interaction>();

    coral::register_function("ImmersX::modal_lift",
                             [](const Modal &field, const Lift &lift) {
                               return std::make_shared<NativeGeometry>(
                                 ImmersX::modal_lift(field, lift));
                             })
      .input("modal_coefficients", "Modal coefficients")
      .input("lift_parameters", "Lift parameters")
      .category("ImmersX/Lifted Poisson")
      .metadata(method_metadata(
        "Modal lift",
        "Modal lift",
        "Spatial radius",
        "Lift every representative FE component with its selected transverse mode.",
        "ModalLift",
        "create"));

    coral::register_function(
      "ImmersX::imported_modal_lift",
      [](const Modal &field, const Lift &lift, const Input &radius) {
        return std::make_shared<NativeGeometry>(
          ImmersX::modal_lift(field,
                              lift,
                              ImmersX::modal_radius(ImmersX::frozen(
                                radius.field(), radius.coefficients()))));
      })
      .input("modal_coefficients", "Modal coefficients")
      .input("lift_parameters", "Lift parameters")
      .input("radius_field", "Radius field")
      .category("ImmersX/Lifted Poisson")
      .metadata(method_metadata(
        "Modal lift",
        "Modal lift",
        "Imported radius",
        "Use a retained imported scalar radius with distributed FE coefficients.",
        "ModalLift",
        "create"));

    coral::register_function(
      "ImmersX::modal_data",
      [](const std::string &expressions, const Lift &lift) {
        const ImmersX::TensorProductLiftSupport<1, 2, 3> resolved(
          lift.parameters());
        auto function = std::make_shared<dealii::FunctionParser<3>>(
          resolved.reference_cross_section().n_selected_basis());
        function->initialize("x,y,z,t",
                             expressions,
                             {{"pi", dealii::numbers::PI},
                              {"E", dealii::numbers::E}},
                             true);
        return Function{function};
      })
      .input("coefficient_expressions", "Coefficient expressions")
      .input("lift_parameters", "Lift parameters")
      .category("ImmersX/Lifted Poisson")
      .metadata(method_metadata(
        "Modal data",
        "Modal data",
        "Selected-mode coefficients",
        "Prescribe representative modal data, not a pointwise surface value.",
        "ModalLift",
        "data"));
    using Data         = ImmersX::ModalDataEvaluator;
    using DomainHandle = std::shared_ptr<ImmersX::Domain<1, 3>>;
    coral::detail::set_type_alias<Data>("ImmersX::ModalDataEvaluator<3>");
    coral::NodeObject::register_output_type<Data>();

    coral::register_function(
      "ImmersX::imported_modal_data",
      [](const DomainHandle &domain,
         const std::string  &expressions,
         const Lift         &lift,
         const std::string  &selector) {
        const ImmersX::TensorProductLiftSupport<1, 2, 3> support(
          lift.parameters());
        return ImmersX::modal_data_evaluator(*domain,
                                             expressions,
                                             support.selected_modes().size(),
                                             selector);
      })
      .input("representative_domain", "Representative domain")
      .input("coefficient_expressions", "Coefficient expressions")
      .input("lift_parameters", "Lift parameters")
      .input("input_field_selector", "Input field selector")
      .category("ImmersX/Lifted Poisson")
      .metadata(method_metadata(
        "Modal data",
        "Modal data",
        "Imported coefficients",
        "Evaluate modal coefficients using Domain-owned imported scalar aliases.",
        "ModalLift",
        "data"));

    coral::register_function(
      "ImmersX::imported_lifted_multiplier",
      [](const Bulk &bulk, const Geometry &lift, const Data &data) {
        return std::make_shared<NativeInteraction>(bulk, *lift, data);
      })
      .input("bulk_field", "Bulk field")
      .input("modal_observable", "Modal observable")
      .input("modal_data", "Modal data")
      .category("ImmersX/Lifted Poisson")
      .metadata(method_metadata(
        "Lifted multiplier interaction",
        "Lifted multiplier interaction",
        "Imported modal coefficients",
        "Build the section-weighted constraint using retained imported modal data.",
        "LiftedMultiplierInteraction",
        "create"));

    coral::register_function(
      "ImmersX::lifted_multiplier",
      [](const Bulk &bulk, const Geometry &lift, const Function &data) {
        return std::make_shared<NativeInteraction>(bulk, *lift, data.value);
      })
      .input("bulk_field", "Bulk field")
      .input("modal_observable", "Modal observable")
      .input("modal_data", "Modal data")
      .category("ImmersX/Lifted Poisson")
      .metadata(method_metadata(
        "Lifted multiplier interaction",
        "Lifted multiplier interaction",
        "Scalar modal constraint",
        "Build the modal constraint and its section-weighted AL metric.",
        "LiftedMultiplierInteraction",
        "create"));

    coral::register_function(
      "ImmersX::add_lifted_multiplier",
      [](AdapterHandle     &adapter,
         const Interaction &interaction,
         const std::string &prefix) {
        return adapter->add(*interaction, prefix).fields().multiplier;
      })
      .input("adapter", "Adapter")
      .input("interaction", "Interaction")
      .input("prefix", "Prefix")
      .category("ImmersX/Lifted Poisson")
      .metadata(method_metadata(
        "Add lifted multiplier",
        "Add lifted multiplier",
        "Linear execution",
        "Register the interaction directly in the adapter; return its semantic multiplier field.",
        "LinearExecution",
        "add_interaction"));
    coral::register_function(
      "ImmersX::modal_output_field",
      [](const Modal &field, unsigned int component) {
        AssertThrow(component < field.finite_element().n_components(),
                    dealii::ExcMessage("Invalid modal component."));
        return field.space()
          .field("lambda_" + std::to_string(component),
                 dealii::FEValuesExtractors::Scalar(component))
          .with_id(field.id());
      })
      .input("multiplier_field", "Multiplier field")
      .input("component", "Component")
      .category("ImmersX/Lifted Poisson")
      .metadata(method_metadata(
        "Modal output coefficient field",
        "Modal output coefficient field",
        "Representative output",
        "Select a coefficient for native FE output without allocating another state field.",
        "ModalLift",
        "coefficient_field"));

    coral::register_function("ImmersX::write_modal_lift",
                             [](const AdapterHandle &adapter,
                                const State         &state,
                                const Bulk          &bulk,
                                const Geometry      &geometry,
                                const Modal         &field,
                                const std::string   &filename) {
                               geometry->write_lifted_output(
                                 bulk, adapter->field(state, field), filename);
                             })
      .input("adapter", "Adapter")
      .input("state", "State")
      .input("bulk_field", "Bulk field")
      .input("modal_observable", "Modal observable")
      .input("multiplier_field", "Multiplier field")
      .input("filename", "Filename")
      .category("ImmersX/Lifted Poisson")
      .metadata(method_metadata(
        "Write modal lift",
        "Write modal lift",
        "Distributed particles",
        "Write reconstructed multiplier and quadrature weights on the physical surface.",
        "ModalLift",
        "write"));
  }
} // namespace ImmersX::Coral
