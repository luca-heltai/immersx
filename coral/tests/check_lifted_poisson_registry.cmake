# The combined plugin must expose both scalar and vector modal components.
if(SPACEDIM EQUAL 3)
  foreach(_type
      "ImmersX::ModalLiftedObservable<1,2,3>"
      "ImmersX::LiftedMultiplierInteraction<3>"
      "ImmersX::ModalDataEvaluator<3>")
    string(JSON _node_type ERROR_VARIABLE _error
      GET "${_registry}" "${_type}" node_type)
    if(_error OR NOT _node_type STREQUAL "output_only")
      message(FATAL_ERROR "Missing output-only Poisson component '${_type}'.")
    endif()
  endforeach()
  foreach(_spec
      "ImmersX::modal_lift|2"
      "ImmersX::imported_modal_lift|3"
      "ImmersX::modal_data|2"
      "ImmersX::imported_modal_data|4"
      "ImmersX::lifted_multiplier|3"
      "ImmersX::imported_lifted_multiplier|3"
      "ImmersX::add_lifted_multiplier|3"
      "ImmersX::modal_output_field|2"
      "ImmersX::write_modal_lift|6"
      "ImmersX::add_scalar_robin<3,3>|3")
    string(REPLACE "|" ";" _parts "${_spec}")
    list(GET _parts 0 _key)
    list(GET _parts 1 _expected_arity)
    string(JSON _arity LENGTH "${_registry}" "${_key}" inputs)
    if(NOT _arity EQUAL _expected_arity)
      message(FATAL_ERROR "${_key} must have ${_expected_arity} inputs.")
    endif()
  endforeach()
endif()
