if(NOT DEFINED CORAL_EXECUTABLE OR NOT DEFINED PLUGIN OR
   NOT DEFINED REGISTRY OR NOT DEFINED SPACEDIM)
  message(FATAL_ERROR "Coral registry test requires executable, plugin, registry, and spacedim.")
endif()

execute_process(
  COMMAND "${CORAL_EXECUTABLE}" -p "${PLUGIN}" register
          --registry-path "${REGISTRY}"
  RESULT_VARIABLE _result
  OUTPUT_VARIABLE _stdout
  ERROR_VARIABLE _stderr)
if(NOT _result EQUAL 0)
  message(FATAL_ERROR
    "Coral registry generation failed with ${_result}.\n${_stdout}\n${_stderr}")
endif()

if(NOT EXISTS "${REGISTRY}")
  message(FATAL_ERROR "Coral did not produce registry '${REGISTRY}'.")
endif()
file(READ "${REGISTRY}" _registry)

# Detect accidental reintroduction of compiler signatures or hidden outputs.
foreach(_forbidden "::std::function<" "Factory<" "\"output_type\"")
  string(FIND "${_registry}" "${_forbidden}" _found)
  if(NOT _found EQUAL -1)
    message(FATAL_ERROR "Unexpected registry token '${_forbidden}'.")
  endif()
endforeach()

# Ordinals are directional. Resolve each one through its argument table.
function(_check_output key ordinal port_id type)
  string(JSON _index GET "${_registry}" "${key}" outputs ${ordinal})
  string(JSON _port GET "${_registry}" "${key}" arguments ${_index})
  string(JSON _actual_id GET "${_port}" port_id)
  string(JSON _actual_type GET "${_port}" type)
  if(NOT _actual_id STREQUAL port_id OR NOT _actual_type STREQUAL type)
    message(FATAL_ERROR "${key} output ${ordinal} must be '${port_id}' of type '${type}'.")
  endif()
endfunction()

foreach(_dim RANGE 1 ${SPACEDIM})
  set(_dims "${_dim},${SPACEDIM}")
  set(_problem "ImmersX::Poisson<${_dims}>")
  _check_output("${_problem}" 0 result "${_problem}")
  _check_output("ImmersX::dirichlet<${_dims}>" 0 result
    "ImmersX::BoundaryConditions<${_dims}>")
  set(_generate "ImmersX::generate_domain<${_dims}>")
  string(JSON _count LENGTH "${_registry}" "${_generate}" outputs)
  if(NOT _count EQUAL 1)
    message(FATAL_ERROR "${_generate} must return only the mutated domain.")
  endif()
  _check_output("${_generate}" 0 domain "ImmersX::OwnedDomain<${_dims}>")
endforeach()

if(SPACEDIM GREATER 1)
  _check_output("ImmersX::register_field<${SPACEDIM},${SPACEDIM},Scalar>"
    0 result "ImmersX::Field<${SPACEDIM},${SPACEDIM},Scalar>")
  _check_output("ImmersX::register_field<${SPACEDIM},${SPACEDIM},Scalar>"
    1 adapter "ImmersX::LinearExecution")
  foreach(_component MatrixProblem EmbeddedProblem VelocityContinuity ExecutionAdapter)
    set(_key "ImmersX::Fiber${_component}<${SPACEDIM}>")
    string(JSON _kind GET "${_registry}" "${_key}" node_type)
    if(NOT _kind STREQUAL "output_only")
      message(FATAL_ERROR "Only the fiber graph can provide ${_key}.")
    endif()
  endforeach()
endif()

function(_registry_has_base registry_json derived_type expected_base result_var)
  string(JSON _base_count ERROR_VARIABLE _bases_error
    LENGTH "${registry_json}" "${derived_type}" bases)
  if(_bases_error OR _base_count LESS 1)
    set(${result_var} FALSE PARENT_SCOPE)
    return()
  endif()

  set(_found FALSE)
  math(EXPR _last_base "${_base_count} - 1")
  foreach(_base_index RANGE 0 ${_last_base})
    string(JSON _registered_base GET "${registry_json}" "${derived_type}"
      bases ${_base_index})
    if("${_registered_base}" STREQUAL "${expected_base}")
      set(_found TRUE)
      break()
    endif()
  endforeach()
  set(${result_var} "${_found}" PARENT_SCOPE)
endfunction()

include("${CMAKE_CURRENT_LIST_DIR}/check_co_refinement_registry.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/check_lifted_elasticity_registry.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/check_lifted_poisson_registry.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/check_poisson_diagnostic_registry.cmake")

if(VTK_AVAILABLE)
  set(_vtk_variant_count 0)
  string(JSON _registry_size LENGTH "${_registry}")
  math(EXPR _registry_last_index "${_registry_size} - 1")
  foreach(_registry_index RANGE 0 ${_registry_last_index})
    string(JSON _registry_key MEMBER "${_registry}" ${_registry_index})
    string(JSON _operation ERROR_VARIABLE _operation_error
      GET "${_registry}" "${_registry_key}" operation)
    if(NOT _operation_error AND _operation STREQUAL "Write VTK")
      math(EXPR _vtk_variant_count "${_vtk_variant_count} + 1")
      string(JSON _vtk_variant GET
        "${_registry}" "${_registry_key}" variant_name)
      if(_vtk_variant MATCHES "^Default id fields\\. ")
        set(_vtk_expected_arity 2)
      elseif(_vtk_variant MATCHES "^Material id field\\. ")
        set(_vtk_expected_arity 3)
      elseif(_vtk_variant MATCHES "^Material and boundary id fields\\. ")
        set(_vtk_expected_arity 4)
      elseif(_vtk_variant MATCHES "^All id fields\\. ")
        set(_vtk_expected_arity 5)
      else()
        message(FATAL_ERROR
          "Registry ${SPACEDIM}d contains an unknown VTK writer variant "
          "'${_vtk_variant}'.")
      endif()

      string(JSON _vtk_argument_count LENGTH
        "${_registry}" "${_registry_key}" arguments)
      if(NOT _vtk_argument_count EQUAL _vtk_expected_arity)
        message(FATAL_ERROR
          "VTK writer variant '${_vtk_variant}' has ${_vtk_argument_count} "
          "arguments; expected ${_vtk_expected_arity}.")
      endif()

      string(JSON _vtk_output_count LENGTH
        "${_registry}" "${_registry_key}" outputs)
      if(NOT _vtk_output_count EQUAL 0)
        message(FATAL_ERROR
          "VTK writer variant '${_vtk_variant}' must not expose outputs.")
      endif()

      math(EXPR _vtk_last_argument "${_vtk_argument_count} - 1")
      foreach(_vtk_argument RANGE 0 ${_vtk_last_argument})
        string(JSON _vtk_connection_type GET
          "${_registry}" "${_registry_key}" arguments ${_vtk_argument}
          connection_type)
        if(NOT _vtk_connection_type STREQUAL "input")
          message(FATAL_ERROR
            "VTK writer variant '${_vtk_variant}' must use input arguments.")
        endif()
      endforeach()
    endif()
  endforeach()

  math(EXPR _expected_vtk_variant_count "${SPACEDIM} * 4")
  if(NOT _vtk_variant_count EQUAL _expected_vtk_variant_count)
    message(FATAL_ERROR
      "Registry ${SPACEDIM}d contains ${_vtk_variant_count} VTK writer "
      "variants; expected ${_expected_vtk_variant_count}.")
  endif()

  foreach(_dim RANGE 1 ${SPACEDIM})
    if(_dim EQUAL SPACEDIM)
      set(_vtk_dimension "${_dim}D")
    else()
      set(_vtk_dimension "${_dim}D in ${SPACEDIM}D")
    endif()

    string(FIND "${_registry}"
      "dealii::Triangulation<${_dim}, ${SPACEDIM}>" _vtk_tria_found)
    if(_vtk_tria_found EQUAL -1)
      message(FATAL_ERROR
        "Registry ${SPACEDIM}d is missing the VTK triangulation type for "
        "${_dim}D.")
    endif()

    foreach(_vtk_variant
        "Default id fields"
        "Material id field"
        "Material and boundary id fields"
        "All id fields")
      string(FIND "${_registry}"
        "\"operation\": \"Write VTK\"" _vtk_operation_found)
      string(FIND "${_registry}"
        "\"variant_name\": \"${_vtk_variant}. ${_vtk_dimension}\""
        _vtk_variant_found)
      if(_vtk_operation_found EQUAL -1 OR _vtk_variant_found EQUAL -1)
        message(FATAL_ERROR
          "Registry ${SPACEDIM}d is missing the ${_vtk_variant} VTK writer "
          "variant for ${_vtk_dimension}.")
      endif()
    endforeach()
  endforeach()
endif()

foreach(_dim RANGE 1 ${SPACEDIM})
  foreach(_family Poisson ElasticStatic Elastodynamics)
    string(FIND "${_registry}"
      "ImmersX::${_family}<${_dim},${SPACEDIM}>" _found)
    if(_found EQUAL -1)
      message(FATAL_ERROR
        "Registry ${SPACEDIM}d does not contain ${_family}<${_dim},${SPACEDIM}>.")
    endif()

    string(FIND "${_registry}"
      "ImmersX::${_family}Parameters<${_dim},${SPACEDIM}>" _parameters_found)
    if(_parameters_found EQUAL -1)
      message(FATAL_ERROR
        "Registry ${SPACEDIM}d is missing ${_family} parameter type.")
    endif()

  endforeach()

  set(_space_type "ImmersX::FiniteElementSpaceView<${_dim},${SPACEDIM}>")
  string(JSON _space_node_type ERROR_VARIABLE _space_error
    GET "${_registry}" "${_space_type}" node_type)
  if(_space_error OR NOT _space_node_type STREQUAL "output_only")
    message(FATAL_ERROR
      "Registry ${SPACEDIM}d does not register ${_space_type} as output-only.")
  endif()

  foreach(_field_kind Scalar Vector)
    set(_field_type "ImmersX::Field<${_dim},${SPACEDIM},${_field_kind}>")
    string(JSON _field_node_type ERROR_VARIABLE _field_error
      GET "${_registry}" "${_field_type}" node_type)
    if(_field_error OR NOT _field_node_type STREQUAL "output_only")
      message(FATAL_ERROR
        "Registry ${SPACEDIM}d does not register ${_field_type} as output-only.")
    endif()

    foreach(_observable_kind value gradient)
      set(_observable_type
        "ImmersX::Observable<${_dim},${SPACEDIM},${_field_kind},${_observable_kind}>")
      string(JSON _observable_node_type ERROR_VARIABLE _observable_error
        GET "${_registry}" "${_observable_type}" node_type)
      if(_observable_error OR NOT _observable_node_type STREQUAL "output_only")
        message(FATAL_ERROR
          "Registry ${SPACEDIM}d does not register ${_observable_type} as output-only.")
      endif()
    endforeach()

    set(_test_type
      "ImmersX::TestExpression<${_dim},${SPACEDIM},${_field_kind}>")
    string(JSON _test_node_type ERROR_VARIABLE _test_error
      GET "${_registry}" "${_test_type}" node_type)
    if(_test_error OR NOT _test_node_type STREQUAL "output_only")
      message(FATAL_ERROR
        "Registry ${SPACEDIM}d does not register ${_test_type} as output-only.")
    endif()

    foreach(_test_observable_kind gradient)
      set(_test_observable_type
        "ImmersX::TestExpression<${_dim},${SPACEDIM},${_field_kind},${_test_observable_kind}>")
      string(JSON _test_observable_node_type ERROR_VARIABLE _test_observable_error
        GET "${_registry}" "${_test_observable_type}" node_type)
      if(_test_observable_error OR
         NOT _test_observable_node_type STREQUAL "output_only")
        message(FATAL_ERROR
          "Registry ${SPACEDIM}d does not register ${_test_observable_type} as output-only.")
      endif()
    endforeach()

    set(_boundary_type "ImmersX::BoundaryConditions<${_dim},${SPACEDIM}>")
    string(JSON _boundary_node_type ERROR_VARIABLE _boundary_error
      GET "${_registry}" "${_boundary_type}" node_type)
    if(_boundary_error OR NOT _boundary_node_type STREQUAL "output_only")
      message(FATAL_ERROR
        "Registry ${SPACEDIM}d does not register ${_boundary_type} as output-only.")
    endif()
  endforeach()

  foreach(_observable_kind divergence symmetric_gradient)
    set(_observable_type
      "ImmersX::Observable<${_dim},${SPACEDIM},Vector,${_observable_kind}>")
    string(JSON _observable_node_type ERROR_VARIABLE _observable_error
      GET "${_registry}" "${_observable_type}" node_type)
    if(_observable_error OR NOT _observable_node_type STREQUAL "output_only")
      message(FATAL_ERROR
        "Registry ${SPACEDIM}d does not register ${_observable_type} as output-only.")
    endif()

    set(_test_observable_type
      "ImmersX::TestExpression<${_dim},${SPACEDIM},Vector,${_observable_kind}>")
    string(JSON _test_observable_node_type ERROR_VARIABLE _test_observable_error
      GET "${_registry}" "${_test_observable_type}" node_type)
    if(_test_observable_error OR
       NOT _test_observable_node_type STREQUAL "output_only")
      message(FATAL_ERROR
        "Registry ${SPACEDIM}d does not register ${_test_observable_type} as output-only.")
    endif()
  endforeach()

  if(SPACEDIM GREATER 1)
    set(_observable_type
      "ImmersX::Observable<${_dim},${SPACEDIM},Vector,curl>")
    string(JSON _observable_node_type ERROR_VARIABLE _observable_error
      GET "${_registry}" "${_observable_type}" node_type)
    if(_observable_error OR NOT _observable_node_type STREQUAL "output_only")
      message(FATAL_ERROR
        "Registry ${SPACEDIM}d does not register ${_observable_type} as output-only.")
    endif()
    set(_test_observable_type
      "ImmersX::TestExpression<${_dim},${SPACEDIM},Vector,curl>")
    string(JSON _test_observable_node_type ERROR_VARIABLE _test_observable_error
      GET "${_registry}" "${_test_observable_type}" node_type)
    if(_test_observable_error OR
       NOT _test_observable_node_type STREQUAL "output_only")
      message(FATAL_ERROR
        "Registry ${SPACEDIM}d does not register ${_test_observable_type} as output-only.")
    endif()
  endif()
endforeach()

set(_function_type "ImmersX::Function<${SPACEDIM}>")
string(JSON _function_node_type ERROR_VARIABLE _function_error
  GET "${_registry}" "${_function_type}" node_type)
if(_function_error OR
   NOT _function_node_type STREQUAL "output_only")
  message(FATAL_ERROR
    "Registry ${SPACEDIM}d does not register ${_function_type} as output-only.")
endif()

string(JSON _modulated_kind GET "${_registry}"
  "ImmersX::ModulatedParsedFunction<${SPACEDIM}>" node_type)

if(NOT _modulated_kind STREQUAL "constructor")
  message(FATAL_ERROR "The modulated function needs a parameter constructor.")
endif()

foreach(_parsed_id parsed_function parameterized_function)
  if(_parsed_id STREQUAL "parsed_function")
    set(_variant "Expression. ${SPACEDIM}D")
  else()
    set(_variant "Parameterized. ${SPACEDIM}D")
  endif()
  set(_key "ImmersX::${_parsed_id}<${SPACEDIM}>")
  string(JSON _operation GET "${_registry}" "${_key}" operation)
  string(JSON _actual_variant GET "${_registry}" "${_key}" variant_name)
  _check_output("${_key}" 0 result "${_function_type}")
  if(NOT _operation STREQUAL "Parsed function" OR NOT _actual_variant STREQUAL _variant)
    message(FATAL_ERROR "Incorrect parsed function registration for ${_key}.")
  endif()
endforeach()

set(_parameter_acceptor_type "dealii::ParameterAcceptor")
string(JSON _parameter_acceptor_node_type ERROR_VARIABLE _parameter_acceptor_error
  GET "${_registry}" "${_parameter_acceptor_type}" node_type)
if(_parameter_acceptor_error OR
   NOT _parameter_acceptor_node_type STREQUAL "abstract")
  message(FATAL_ERROR
    "Registry ${SPACEDIM}d does not expose the abstract ParameterAcceptor type.")
endif()

string(JSON _parameter_acceptor_derived_count ERROR_VARIABLE _derived_error
  LENGTH "${_registry}" "${_parameter_acceptor_type}" derived)
if(_derived_error OR _parameter_acceptor_derived_count LESS 1)
  message(FATAL_ERROR
    "Registry ${SPACEDIM}d does not expose ParameterAcceptor derived types.")
endif()

foreach(_arity RANGE 1 8)
  if(_arity EQUAL 1)
    set(_variant "1 parameter object")
  else()
    set(_variant "${_arity} parameter objects")
  endif()
  string(FIND "${_registry}" "\"variant_name\": \"${_variant}\"" _variant_found)
  if(_variant_found EQUAL -1)
    message(FATAL_ERROR
      "Registry ${SPACEDIM}d is missing the ${_variant} initialization operation.")
  endif()
endforeach()

foreach(_dim RANGE 1 ${SPACEDIM})
  foreach(_family Poisson ElasticStatic Elastodynamics)
    set(_parameter_type
      "ImmersX::${_family}Parameters<${_dim},${SPACEDIM}>")
    _registry_has_base("${_registry}" "${_parameter_type}"
      "${_parameter_acceptor_type}" _parameter_has_base)
    if(NOT _parameter_has_base)
      message(FATAL_ERROR
        "${_parameter_type} is not registered as a ParameterAcceptor derived type.")
    endif()
  endforeach()
endforeach()

if(SPACEDIM EQUAL 2)
  foreach(_primitive_type
      "ImmersX::DomainParameters<2,2>"
      "ImmersX::OwnedDomain<2,2>"
      "dealii::Triangulation<2, 2>"
      "ImmersX::OwnedFiniteElementSpace<2,2>"
      "ImmersX::StaticScalarField<2,2>"
      "ImmersX::TestExpression<2,2,Scalar>"
      "ImmersX::TestExpression<2,2,Scalar,gradient>"
      "ImmersX::KnownTerm<2,2,Scalar>"
      "ImmersX::WeakTerm<2,2,ScalarStaticFieldRhs,ScalarTestExpression>"
      "ImmersX::WeakTerm<2,2,ScalarGradient,ScalarTestExpressionGradient>"
      "ImmersX::KnownSource<2,2,Vector>"
      "ImmersX::KnownTerm<2,2,Vector>"
      "ImmersX::WeakTerm<2,2,VectorDivergence,VectorTestExpressionDivergence>"
      "ImmersX::WeakTerm<2,2,VectorSymmetricGradient,VectorTestExpressionSymmetricGradient>")
    string(FIND "${_registry}" "${_primitive_type}" _primitive_found)
    if(_primitive_found EQUAL -1)
      message(FATAL_ERROR
        "Registry 2d is missing generic primitive type ${_primitive_type}.")
    endif()
  endforeach()

  foreach(_primitive_operation
      "Create domain"
      "Generate domain"
      "Triangulation"
      "Create finite element space"
      "Boundary conditions"
      "Constant function"
      "Dirichlet boundary condition"
      "Apply boundary conditions"
      "Test"
      "Static scalar field"
      "Register algebraic field"
      "Weak term"
      "Add weak term to linear execution"
      "Known source"
      "Known term"
      "Boundary known term"
      "Add known term to linear execution"
      "Vector Known source"
      "Vector Known term"
      "Vector Boundary known term"
      "Vector Add known term to linear execution")
    string(FIND "${_registry}" "\"operation\": \"${_primitive_operation}\""
      _primitive_operation_found)
    if(_primitive_operation_found EQUAL -1)
      message(FATAL_ERROR
        "Registry 2d is missing generic primitive operation '${_primitive_operation}'.")
      endif()
  endforeach()

  string(FIND "${_registry}" "Set constant Dirichlet boundary condition"
    _legacy_boundary_condition_found)
  if(NOT _legacy_boundary_condition_found EQUAL -1)
    message(FATAL_ERROR
      "Registry still contains the specialized constant Dirichlet operation.")
  endif()

  foreach(_test_operation test test_value test_gradient)
    set(_key "ImmersX::${_test_operation}<2,2,Scalar>")
    string(JSON _output GET "${_registry}" "${_key}" outputs 0)
    string(JSON _type GET "${_registry}" "${_key}" arguments ${_output} type)
    if(NOT _type MATCHES "^ImmersX::TestExpression<")
      message(FATAL_ERROR "${_key} must return a test expression.")
    endif()
  endforeach()

  foreach(_parameter_type
      "ImmersX::FiniteElementSpaceParameters<1,2>"
      "ImmersX::LinearAdapterParameters"
      "ImmersX::OutputHandlerParameters")
    _registry_has_base("${_registry}" "${_parameter_type}"
      "${_parameter_acceptor_type}" _parameter_has_base)
    if(NOT _parameter_has_base)
      message(FATAL_ERROR
        "${_parameter_type} is not registered as a ParameterAcceptor derived type.")
    endif()
  endforeach()

  string(FIND "${_registry}" "\"operation\": \"Test gradient\""
    _specialized_test_gradient_found)
  if(NOT _specialized_test_gradient_found EQUAL -1)
    message(FATAL_ERROR
      "Registry still contains the specialized Test gradient operation.")
  endif()

  foreach(_stable_primitive_function_key
      "ImmersX::gradient_term<2,2>"
      "ImmersX::continuity_constraint")
    string(FIND "${_registry}" "${_stable_primitive_function_key}"
      _stable_primitive_function_key_found)
    if(_stable_primitive_function_key_found EQUAL -1)
      message(FATAL_ERROR
        "Registry 2d is missing a stable support-aware primitive function key: ${_stable_primitive_function_key}")
    endif()
  endforeach()
endif()

set(_initialize_arity4_found FALSE)
string(JSON _registry_size LENGTH "${_registry}")
math(EXPR _registry_last_index "${_registry_size} - 1")
foreach(_registry_index RANGE 0 ${_registry_last_index})
  string(JSON _registry_key MEMBER "${_registry}" ${_registry_index})
  string(JSON _operation ERROR_VARIABLE _operation_error
    GET "${_registry}" "${_registry_key}" operation)
  if(NOT _operation_error AND _operation STREQUAL "Initialize parameters")
    string(JSON _variant ERROR_VARIABLE _variant_error
      GET "${_registry}" "${_registry_key}" variant_name)
    if(NOT _variant_error AND _variant STREQUAL "4 parameter objects")
      set(_initialize_arity4_found TRUE)
      string(JSON _argument_count LENGTH
        "${_registry}" "${_registry_key}" arguments)
      if(NOT _argument_count EQUAL 5)
        message(FATAL_ERROR
          "The 4-parameter Initialize parameters node has the wrong arity.")
      endif()
      foreach(_parameter_argument RANGE 0 3)
        string(JSON _connection_type GET
          "${_registry}" "${_registry_key}" arguments ${_parameter_argument}
          connection_type)
        if(NOT _connection_type STREQUAL "pass_through")
          message(FATAL_ERROR
            "Initialize parameters must pass through ParameterAcceptor arguments.")
        endif()
        string(JSON _argument_type GET
          "${_registry}" "${_registry_key}" arguments ${_parameter_argument} type)
        if(NOT _argument_type STREQUAL "${_parameter_acceptor_type}")
          message(FATAL_ERROR
            "Initialize parameters must accept ParameterAcceptor references.")
        endif()
        string(JSON _output_index GET
          "${_registry}" "${_registry_key}" outputs ${_parameter_argument})
        if(NOT _output_index EQUAL _parameter_argument)
          message(FATAL_ERROR
            "Initialize parameters must expose each ParameterAcceptor pass-through output.")
        endif()
      endforeach()
      string(JSON _file_connection_type GET
        "${_registry}" "${_registry_key}" arguments 4 connection_type)
      if(NOT _file_connection_type STREQUAL "input")
        message(FATAL_ERROR
          "Initialize parameters must consume the parameter file as input.")
      endif()
    endif()
  endif()
endforeach()
if(NOT _initialize_arity4_found)
  message(FATAL_ERROR
    "Registry ${SPACEDIM}d is missing the generic four-parameter initialization operation.")
endif()

string(FIND "${_registry}" "Multiple parameter objects" _multiple_parameter_objects)
if(NOT _multiple_parameter_objects EQUAL -1)
  message(FATAL_ERROR "Registry still contains Multiple parameter objects.")
endif()
string(FIND "${_registry}" "Load parameters" _legacy_parameter_loaders)
if(NOT _legacy_parameter_loaders EQUAL -1)
  message(FATAL_ERROR "Registry still contains legacy Load parameters operations.")
endif()

if(SPACEDIM GREATER 1)
  set(_fiber_type
    "ImmersX::FiberReinforcedElastodynamicsParameters<${SPACEDIM}>")
  string(FIND "${_registry}" "${_fiber_type}" _fiber_parameters_found)
  if(_fiber_parameters_found EQUAL -1)
    message(FATAL_ERROR
      "Registry ${SPACEDIM}d is missing ${_fiber_type}.")
  endif()
endif()

foreach(_wrong_spacedim RANGE 1 3)
  if(NOT _wrong_spacedim EQUAL SPACEDIM)
    foreach(_family Poisson ElasticStatic Elastodynamics)
      string(FIND "${_registry}"
        "ImmersX::${_family}<1,${_wrong_spacedim}>" _found)
      if(NOT _found EQUAL -1)
        message(FATAL_ERROR
          "Registry ${SPACEDIM}d contains a ${_family} node for "
          "spacedim=${_wrong_spacedim}.")
      endif()
    endforeach()
  endif()
endforeach()

foreach(_type "std::string" "bool" "int" "unsigned int" "double")
  string(FIND "${_registry}" "\"${_type}\"" _found)
  if(_found EQUAL -1)
    message(FATAL_ERROR "Registry is missing elementary type '${_type}'.")
  endif()
endforeach()

string(FIND "${_registry}" "Finite element space" _found)
if(_found EQUAL -1)
  message(FATAL_ERROR "Registry is missing the finite-element-space operation.")
endif()

foreach(_field_operation "Scalar field" "Vector field")
  string(FIND "${_registry}" "${_field_operation}" _found)
  if(_found EQUAL -1)
    message(FATAL_ERROR
      "Registry is missing the '${_field_operation}' operation family.")
  endif()
endforeach()

foreach(_observable_operation
    "Value"
    "Gradient"
    "Divergence"
    "Symmetric gradient")
  string(FIND "${_registry}" "${_observable_operation}" _found)
  if(_found EQUAL -1)
    message(FATAL_ERROR
      "Registry is missing the '${_observable_operation}' operation family.")
  endif()
endforeach()

foreach(_expression_operation "Scale term" "Nonlinear product")
  string(FIND "${_registry}" "${_expression_operation}" _found)
  if(_found EQUAL -1)
    message(FATAL_ERROR
      "Registry is missing the '${_expression_operation}' operation family.")
  endif()
endforeach()

if(SPACEDIM GREATER 1)
  string(FIND "${_registry}" "\"operation\": \"Curl\"" _found)
  if(_found EQUAL -1)
    message(FATAL_ERROR "Registry is missing the 'Curl' operation family.")
  endif()
else()
  string(FIND "${_registry}" "\"operation\": \"Curl\"" _found)
  if(NOT _found EQUAL -1)
    message(FATAL_ERROR "1D registry must not expose the unsupported Curl operation.")
  endif()
endif()

foreach(_test_operation "Test" "Value" "Gradient")
  string(FIND "${_registry}" "\"operation\": \"${_test_operation}\""
    _test_operation_found)
  if(_test_operation_found EQUAL -1)
    message(FATAL_ERROR
      "Registry is missing the '${_test_operation}' test-expression operation family.")
  endif()
endforeach()

string(FIND "${_registry}" "ImmersX::PoissonParameters<1,${SPACEDIM}>" _found)
if(_found EQUAL -1)
  message(FATAL_ERROR "Registry is missing stable Poisson parameter type name.")
endif()

if(SPACEDIM EQUAL 2)
  string(FIND "${_registry}" "ImmersX::CoupledPoisson<2>" _found)
  if(NOT _found EQUAL -1)
    message(FATAL_ERROR "2D registry still contains the coupled Poisson façade.")
  endif()
  foreach(_operation
      "Create finite element space"
      "Registered scalar field"
      "Create linear execution"
      "Add problem to linear execution"
      "Problem solution field"
      "Continuity constraint"
      "Add constraint to linear execution"
      "Constraint multiplier field"
      "Create output handler"
      "Add scalar field"
      "Add vector field"
      "Write output"
      "Create linear state"
      "Solve linear state"
      "Evaluate linear residual"
      "Linear state norm"
      "Assert finite below")
    string(FIND "${_registry}" "${_operation}" _operation_found)
    if(_operation_found EQUAL -1)
      message(FATAL_ERROR
        "2D registry is missing the generic operation '${_operation}'.")
    endif()
  endforeach()
elseif(SPACEDIM EQUAL 1 OR SPACEDIM EQUAL 3)
  string(FIND "${_registry}" "ImmersX::CoupledPoisson<2>" _found)
  if(NOT _found EQUAL -1)
    message(FATAL_ERROR
      "${SPACEDIM}D registry contains the 2D coupled Poisson façade.")
  endif()
endif()

if(SPACEDIM EQUAL 3)
  string(FIND "${_registry}" "ImmersX::CoupledPoissonElasticity<3>" _found)
  if(_found EQUAL -1)
    message(FATAL_ERROR
      "3D registry is missing the coupled Poisson-elasticity façade.")
  endif()
  string(FIND "${_registry}" "ImmersX::ReducedPoissonWorkflow<3>" _found)
  if(_found EQUAL -1)
    message(FATAL_ERROR "3D registry is missing the ReducedPoisson workflow.")
  endif()
else()
  string(FIND "${_registry}" "ImmersX::CoupledPoissonElasticity<3>" _found)
  if(NOT _found EQUAL -1)
    message(FATAL_ERROR
      "${SPACEDIM}D registry contains the 3D coupled Poisson-elasticity "
      "façade.")
  endif()
  string(FIND "${_registry}" "ImmersX::ReducedPoissonWorkflow<3>" _found)
  if(NOT _found EQUAL -1)
    message(FATAL_ERROR
      "${SPACEDIM}D registry contains the 3D ReducedPoisson workflow.")
  endif()
endif()

if(SPACEDIM EQUAL 2)
  string(FIND "${_registry}" "ImmersX::FiberReinforcedElastodynamics<2>" _found)
  if(_found EQUAL -1)
    message(FATAL_ERROR "2D registry is missing fiber elastodynamics.")
  endif()
  foreach(_type
      "ImmersX::FiberReinforcedElastodynamicsGraph<2>"
      "ImmersX::FiberMatrixProblem<2>"
      "ImmersX::FiberEmbeddedProblem<2>"
      "ImmersX::FiberVelocityContinuity<2>"
      "ImmersX::FiberExecutionAdapter<2>")
    string(FIND "${_registry}" "${_type}" _found)
    if(_found EQUAL -1)
      message(FATAL_ERROR "2D registry is missing compositional fiber type '${_type}'.")
    endif()
  endforeach()
elseif(SPACEDIM EQUAL 3)
  string(FIND "${_registry}" "ImmersX::FiberReinforcedElastodynamics<3>" _found)
  if(_found EQUAL -1)
    message(FATAL_ERROR "3D registry is missing fiber elastodynamics.")
  endif()
  foreach(_type
      "ImmersX::FiberReinforcedElastodynamicsGraph<3>"
      "ImmersX::FiberMatrixProblem<3>"
      "ImmersX::FiberEmbeddedProblem<3>"
      "ImmersX::FiberVelocityContinuity<3>"
      "ImmersX::FiberExecutionAdapter<3>")
    string(FIND "${_registry}" "${_type}" _found)
    if(_found EQUAL -1)
      message(FATAL_ERROR "3D registry is missing compositional fiber type '${_type}'.")
    endif()
  endforeach()
else()
  foreach(_fiber_dim 2 3)
    string(FIND "${_registry}"
      "ImmersX::FiberReinforcedElastodynamics<${_fiber_dim}>" _found)
    if(NOT _found EQUAL -1)
      message(FATAL_ERROR
        "${SPACEDIM}D registry contains ${_fiber_dim}D fiber elastodynamics.")
    endif()
  endforeach()
endif()

# Native drivers and composable adapters share the parameter-file path.
# Check the actual keys (a type may also occur inside a port description).
function(_require_node key)
  string(FIND "${_registry}" "\"${key}\":" _found)
  if(_found EQUAL -1)
    message(FATAL_ERROR "Missing native operation '${key}' in ${SPACEDIM}d")
  endif()
endfunction()

set(_transient ThetaMethodAdapter)
if(SUNDIALS_AVAILABLE)
  list(APPEND _transient IDAAdapter)
  _require_node("ImmersX::KINSOLAdapter::create")
  _require_node("ImmersX::KINSOLAdapter::solve")
endif()
foreach(_adapter IN LISTS _transient)
  _check_output("ImmersX::${_adapter}::create" 0 result "ImmersX::${_adapter}")
  _check_output("ImmersX::${_adapter}::make_state" 0 result "ImmersX::LinearState")
  _check_output("ImmersX::${_adapter}::solve" 2 state "ImmersX::LinearState")
  _check_output("ImmersX::${_adapter}::solve" 3 rate "ImmersX::LinearState")
  if(SPACEDIM GREATER 1)
    foreach(_problem dynamic_biot navier_stokes)
      _require_node("ImmersX::${_adapter}::add_${_problem}<${SPACEDIM}>::initialize")
    endforeach()
  endif()
endforeach()
foreach(_dim RANGE 1 ${SPACEDIM})
  set(_pair "<${_dim},${SPACEDIM}>")
  foreach(_problem ElasticityFreqProblem FiberReinforcedElasticityFreq)
    _require_node("ImmersX::${_problem}${_pair}::run")
  endforeach()
  if(_dim GREATER 1)
    foreach(_problem PoissonProblem ElasticityProblem ElasticityExplicit)
      _require_node("ImmersX::${_problem}${_pair}::run")
    endforeach()
  endif()
  _require_node("ImmersX::LinearExecution::add_elastic_static${_pair}")
  foreach(_adapter IN LISTS _transient)
    _require_node("ImmersX::${_adapter}::add_elastodynamics${_pair}::initialize")
  endforeach()
  if(SUNDIALS_AVAILABLE)
    _require_node("ImmersX::KINSOLAdapter::add_poisson${_pair}::solution")
    _require_node("ImmersX::KINSOLAdapter::add_elastic_static${_pair}::displacement")
  endif()
endforeach()
if(SPACEDIM GREATER 1)
  foreach(_problem StaticBiotProblem DynamicBiotProblem LiftedElasticity NavierStokesSolver)
    set(_key "ImmersX::${_problem}<${SPACEDIM}>")
    _check_output("${_key}" 0 result "${_key}")
    _check_output("${_key}::run" 0 problem "${_key}")
  endforeach()
  if(VTK_AVAILABLE)
    _require_node("ImmersX::ReducedPoisson<1,${SPACEDIM},0,1>::run")
    _require_node("ImmersX::ReducedPoisson<2,${SPACEDIM},0,2>::run")
    _require_node("ImmersX::ReducedPoisson<${SPACEDIM},${SPACEDIM},1,2>::run")
  endif()
endif()
if(SPACEDIM EQUAL 3)
  _require_node("ImmersX::VesselElasticityProblem<3,3>::run")
  _require_node("ImmersX::run_lifted_poisson")
  _require_node("ImmersX::Vascularization::run")
  _require_node("ImmersX::Vascularization::FittedVesselMesh::run")
  if(VTK_AVAILABLE)
    _require_node("ImmersX::Vascularization::LiverVascular::run")
    _require_node("ImmersX::ReducedPoisson<3,3,0,3>::run")
  endif()
  if(METRIC_FLOW_AVAILABLE AND SUNDIALS_AVAILABLE)
    _require_node("MetricFlowX::BloodFlowSystem<1,3>::setup")
    _require_node("ImmersX::MetricFlowXElastostaticReplay::run")
    foreach(_adapter IN LISTS _transient)
      _require_node("ImmersX::${_adapter}::add_metric_flow_x::initialize")
    endforeach()
  endif()
endif()
