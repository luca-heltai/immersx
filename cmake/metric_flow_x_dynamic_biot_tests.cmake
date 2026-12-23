if(NOT Python3_Interpreter_FOUND OR NOT IMMERSX_WITH_METRIC_FLOW_X OR
   NOT DEAL_II_WITH_SUNDIALS)
  return()
endif()
find_program(_biot_flow_launcher NAMES mpirun mpiexec)
set(_biot_flow_ranks 1)
if(_biot_flow_launcher AND DEAL_II_WITH_MPI)
  list(APPEND _biot_flow_ranks 2)
endif()
foreach(_target IN LISTS IMMERSX_APPLICATION_TARGETS)
  if(NOT _target MATCHES "^metric_flow_x_dynamic_biot(_debug)?$")
    continue()
  endif()
  foreach(_case immersed cut permeable cut_permeable resolved resolved_pressure)
    foreach(_ranks IN LISTS _biot_flow_ranks)
      set(_test "ImmersX.DynamicBiotFlow.${_target}.${_case}.${_ranks}Rank")
      add_test(NAME "${_test}" COMMAND "${Python3_EXECUTABLE}" -B
        "${CMAKE_SOURCE_DIR}/scripts/test_metric_flow_x_dynamic_biot.py"
        --executable "$<TARGET_FILE:${_target}>"
        --parameters "${CMAKE_BINARY_DIR}/tutorials/metric_flow_x_dynamic_biot/${_case}_cylinder.prm"
        --output "${TEST_OUTPUT_DIR}/${_test}"
        --case "${_case}" --ranks "${_ranks}" --mpiexec "${_biot_flow_launcher}")
      set_tests_properties("${_test}" PROPERTIES
        LABELS "integration;quick" PROCESSORS "${_ranks}" TIMEOUT 220 SKIP_RETURN_CODE 77
        ENVIRONMENT "${IMMERSX_NUMERICAL_TEST_ENVIRONMENT}")
      if(_ranks GREATER 1)
        set_property(TEST "${_test}" APPEND PROPERTY LABELS mpi)
      endif()
    endforeach()
  endforeach()
endforeach()
