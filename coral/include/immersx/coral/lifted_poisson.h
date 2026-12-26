// Copyright (C) 2026 by Luca Heltai
// SPDX-License-Identifier: Apache-2.0
#ifndef immersx_coral_lifted_poisson_h
#define immersx_coral_lifted_poisson_h
#include <immersx/coral/register_primitives.h>
#include <immersx/physics/lifted_poisson.h>

namespace ImmersX::Coral
{
  inline void
  register_lifted_poisson_types()
  {
    register_primitive_types<3, 3>();
    register_primitive_finite_element_space_types<1, 3>();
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
    register_parameter_type<Lift>("ImmersX::TensorProductLift<1,2,3>");
    coral::detail::set_type_alias<Geometry>(
      "ImmersX::ModalLiftedObservable<1,2,3>");
    coral::detail::set_type_alias<Interaction>(
      "ImmersX::LiftedMultiplierInteraction<3>");
    coral::NodeObject::register_output_type<Geometry>();
    coral::NodeObject::register_output_type<Interaction>();

    using MakeLift = std::function<Geometry(const Modal &, const Lift &)>;
    coral::register_function("ImmersX::modal_lift",
                             MakeLift([](const Modal &field, const Lift &lift) {
                               return std::make_shared<NativeGeometry>(
                                 ImmersX::modal_lift(field, lift));
                             }))
      .input("modal_coefficients")
      .input("lift_parameters")
      .metadata(method_metadata(
        "Modal lift",
        "Modal lift",
        "Spatial radius",
        "Lift every representative FE component with its selected transverse mode.",
        "ModalLift",
        "create"));
    using MakeImportedLift =
      std::function<Geometry(const Modal &, const Lift &, const Input &)>;
    coral::register_function(
      "ImmersX::imported_modal_lift",
      MakeImportedLift(
        [](const Modal &field, const Lift &lift, const Input &radius) {
          return std::make_shared<NativeGeometry>(
            ImmersX::modal_lift(field,
                                lift,
                                ImmersX::modal_radius(ImmersX::frozen(
                                  radius.field(), radius.coefficients()))));
        }))
      .input("modal_coefficients")
      .input("lift_parameters")
      .input("radius_field")
      .metadata(method_metadata(
        "Modal lift",
        "Modal lift",
        "Imported radius",
        "Use a retained imported scalar radius with distributed FE coefficients.",
        "ModalLift",
        "create"));
    using MakeData = std::function<Function(const std::string &, const Lift &)>;
    coral::register_function(
      "ImmersX::modal_data",
      MakeData([](const std::string &expressions, const Lift &lift) {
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
      }))
      .input("coefficient_expressions")
      .input("lift_parameters")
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
    using ImportedDataFactory = std::function<Data(const DomainHandle &,
                                                   const std::string &,
                                                   const Lift &,
                                                   const std::string &)>;
    coral::register_function(
      "ImmersX::imported_modal_data",
      ImportedDataFactory([](const DomainHandle &domain,
                             const std::string  &expressions,
                             const Lift         &lift,
                             const std::string  &selector) {
        const ImmersX::TensorProductLiftSupport<1, 2, 3> support(
          lift.parameters());
        return ImmersX::modal_data_evaluator(*domain,
                                             expressions,
                                             support.selected_modes().size(),
                                             selector);
      }))
      .input("representative_domain")
      .input("coefficient_expressions")
      .input("lift_parameters")
      .input("input_field_selector")
      .metadata(method_metadata(
        "Modal data",
        "Modal data",
        "Imported coefficients",
        "Evaluate modal coefficients using Domain-owned imported scalar aliases.",
        "ModalLift",
        "data"));
    using ImportedInteractionFactory =
      std::function<Interaction(const Bulk &, const Geometry &, const Data &)>;
    coral::register_function(
      "ImmersX::imported_lifted_multiplier",
      ImportedInteractionFactory(
        [](const Bulk &bulk, const Geometry &lift, const Data &data) {
          return std::make_shared<NativeInteraction>(bulk, *lift, data);
        }))
      .input("bulk_field")
      .input("modal_observable")
      .input("modal_data")
      .metadata(method_metadata(
        "Lifted multiplier interaction",
        "Lifted multiplier interaction",
        "Imported modal coefficients",
        "Build the section-weighted constraint using retained imported modal data.",
        "LiftedMultiplierInteraction",
        "create"));

    using MakeInteraction = std::function<
      Interaction(const Bulk &, const Geometry &, const Function &)>;
    coral::register_function(
      "ImmersX::lifted_multiplier",
      MakeInteraction(
        [](const Bulk &bulk, const Geometry &lift, const Function &data) {
          return std::make_shared<NativeInteraction>(bulk, *lift, data.value);
        }))
      .input("bulk_field")
      .input("modal_observable")
      .input("modal_data")
      .metadata(method_metadata(
        "Lifted multiplier interaction",
        "Lifted multiplier interaction",
        "Scalar modal constraint",
        "Build the modal constraint and its section-weighted AL metric.",
        "LiftedMultiplierInteraction",
        "create"));
    using AddInteraction = std::function<
      Modal(AdapterHandle &, const Interaction &, const std::string &)>;
    coral::register_function(
      "ImmersX::add_lifted_multiplier",
      AddInteraction([](AdapterHandle     &adapter,
                        const Interaction &interaction,
                        const std::string &prefix) {
        return adapter->add(*interaction, prefix).fields().multiplier;
      }))
      .input("adapter")
      .input("interaction")
      .input("prefix")
      .metadata(method_metadata(
        "Add lifted multiplier",
        "Add lifted multiplier",
        "Linear execution",
        "Register the interaction directly in the adapter; return its semantic multiplier field.",
        "LinearExecution",
        "add_interaction"));
    using Coefficient = std::function<Modal(const Modal &, unsigned int)>;
    coral::register_function(
      "ImmersX::modal_output_field",
      Coefficient([](const Modal &field, unsigned int component) {
        AssertThrow(component < field.finite_element().n_components(),
                    dealii::ExcMessage("Invalid modal component."));
        return field.space()
          .field("lambda_" + std::to_string(component),
                 dealii::FEValuesExtractors::Scalar(component))
          .with_id(field.id());
      }))
      .input("multiplier_field")
      .input("component")
      .metadata(method_metadata(
        "Modal output coefficient field",
        "Modal output coefficient field",
        "Representative output",
        "Select a coefficient for native FE output without allocating another state field.",
        "ModalLift",
        "coefficient_field"));
    using Output = std::function<void(const AdapterHandle &,
                                      const State &,
                                      const Bulk &,
                                      const Geometry &,
                                      const Modal &,
                                      const std::string &)>;
    coral::register_function("ImmersX::write_modal_lift",
                             Output([](const AdapterHandle &adapter,
                                       const State         &state,
                                       const Bulk          &bulk,
                                       const Geometry      &geometry,
                                       const Modal         &field,
                                       const std::string   &filename) {
                               geometry->write_lifted_output(
                                 bulk, adapter->field(state, field), filename);
                             }))
      .input("adapter")
      .input("state")
      .input("bulk_field")
      .input("modal_observable")
      .input("multiplier_field")
      .input("filename")
      .metadata(method_metadata(
        "Write modal lift",
        "Write modal lift",
        "Distributed particles",
        "Write reconstructed multiplier and quadrature weights on the physical surface.",
        "ModalLift",
        "write"));
  }
} // namespace ImmersX::Coral
#endif
