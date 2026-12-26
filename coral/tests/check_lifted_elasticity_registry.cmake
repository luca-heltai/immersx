# Component-level static elasticity must remain a composable graph API.
if(SPACEDIM EQUAL 3)
  foreach(_type
      "ImmersX::ModalVectorLift"
      "ImmersX::ModalVectorLiftTest"
      "ImmersX::ModalVectorWeakTerm"
      "ImmersX::ModalVectorWeakSum"
      "ImmersX::ModalProjection"
      "ImmersX::LiftedModalInteraction"
      "ImmersX::IsotropicElasticStress<3>"
      "ImmersX::IsotropicElasticityTerm<3>")
    string(JSON _node_type ERROR_VARIABLE _error
      GET "${_registry}" "${_type}" node_type)
    if(_error OR NOT _node_type STREQUAL "output_only")
      message(FATAL_ERROR "Missing output-only elasticity component '${_type}'.")
    endif()
  endforeach()
  foreach(_spec
      "ImmersX::isotropic_elastic_law|2"
      "ImmersX::elasticity_energy|2"
      "ImmersX::add_elasticity_energy|2"
      "ImmersX::add_elasticity_robin|3"
      "ImmersX::modal_coefficient_field|3"
      "ImmersX::vector_lift|3"
      "ImmersX::lifted_vector_test|1"
      "ImmersX::lifted_vector_term|2"
      "ImmersX::modal_weak_sum|1"
      "ImmersX::append_modal_term|2"
      "ImmersX::project_modal_data|3"
      "ImmersX::sum_modal_projections|2"
      "ImmersX::modal_interaction|2"
      "ImmersX::add_modal_interaction|2"
      "ImmersX::registered_modal_component|2")
    string(REPLACE "|" ";" _parts "${_spec}")
    list(GET _parts 0 _key)
    list(GET _parts 1 _expected_arity)
    string(JSON _arity LENGTH "${_registry}" "${_key}" inputs)
    if(NOT _arity EQUAL _expected_arity)
      message(FATAL_ERROR "${_key} must have ${_expected_arity} inputs.")
    endif()
  endforeach()
endif()
