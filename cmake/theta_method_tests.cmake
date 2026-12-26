if(NOT Python3_Interpreter_FOUND)
  return()
endif()
find_program(_theta_launcher NAMES mpirun mpiexec)
set(_theta_ranks 1)
if(_theta_launcher AND DEAL_II_WITH_MPI)
  list(APPEND _theta_ranks 2)
endif()
foreach(_target IN LISTS IMMERSX_APPLICATION_TARGETS)
  if(NOT _target MATCHES "^(elastodynamics(_adapter)?|metric_flow_x(_elastodynamics)?)(_debug)?$")
    continue()
  endif()
  set(_app "${CMAKE_MATCH_1}")
  if(_app STREQUAL "elastodynamics_adapter" AND NOT DEAL_II_WITH_SUNDIALS)
    continue()
  endif()
  if(_app STREQUAL "metric_flow_x")
    set(_input "gtests/parameters/metric_flow_x.prm")
  elseif(_app STREQUAL "metric_flow_x_elastodynamics")
    set(_input "tutorials/metric_flow_x_elastodynamics/two_way.prm")
  else()
    set(_input "tests/theta_method/translation.prm")
  endif()
  foreach(_ranks IN LISTS _theta_ranks)
    set(_test "ImmersX.ThetaMethod.${_target}.${_ranks}Rank")
    add_test(NAME "${_test}" COMMAND "${Python3_EXECUTABLE}" -B
      "${CMAKE_SOURCE_DIR}/scripts/test_theta_applications.py"
      --app "${_app}" --executable "$<TARGET_FILE:${_target}>"
      --parameters "${CMAKE_BINARY_DIR}/${_input}"
      --output "${TEST_OUTPUT_DIR}/${_test}"
      --ranks "${_ranks}" --mpiexec "${_theta_launcher}")
    set_tests_properties("${_test}" PROPERTIES
      LABELS "integration;quick" PROCESSORS "${_ranks}" TIMEOUT 115
      ENVIRONMENT "${IMMERSX_NUMERICAL_TEST_ENVIRONMENT}")
    if(_ranks GREATER 1)
      set_property(TEST "${_test}" APPEND PROPERTY LABELS mpi)
    endif()
  endforeach()
endforeach()
