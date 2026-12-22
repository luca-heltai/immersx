# Parameter-driven manufactured solutions through the standalone executable.
find_program(_biot_mpiexec NAMES mpirun mpiexec)
set(_biot_ranks 1)
if(_biot_mpiexec)
  list(APPEND _biot_ranks 2)
endif()

foreach(_target IN LISTS IMMERSX_APPLICATION_TARGETS)
  if(_target MATCHES "^static_biot(_debug)?$")
    set(_biot_section "Static Biot")
    set(_biot_app static_biot)
  elseif(_target MATCHES "^dynamic_biot(_debug)?$")
    set(_biot_section "Dynamic Biot")
    set(_biot_app dynamic_biot)
  else()
    continue()
  endif()
  string(REPLACE " " "" _suite "${_biot_section}")
  foreach(_case spatial_mms temporal_mms incompressible_3d_mms material_interface_mms simplex_mms)
    foreach(_ranks IN LISTS _biot_ranks)
      set(_name "ImmersX.${_suite}.${_target}.${_case}.${_ranks}Rank")
      set(_dir "${CMAKE_BINARY_DIR}/application_tests/${_name}")
      set(_params "${_dir}/parameters.prm")
      file(MAKE_DIRECTORY "${_dir}")
      file(WRITE "${_params}"
        "include ${CMAKE_BINARY_DIR}/tutorials/${_biot_app}/${_case}.prm\n"
        "subsection ${_biot_section}\n  set Output directory = ${_dir}\nend\n")
      if(_target MATCHES "_debug$" AND _case STREQUAL "incompressible_3d_mms")
        # Keep the 3D convergence check quick with deal.II assertions enabled.
        file(APPEND "${_params}"
          "subsection ${_biot_section}\n  subsection Refinement\n"
          "    set Number of refinement cycles = 2\n  end\n"
          "  subsection Time\n    set Number of steps = 1\n  end\nend\n")
      endif()
      set(_command "$<TARGET_FILE:${_target}>" "${_params}")
      if(_ranks GREATER 1)
        list(PREPEND _command "${_biot_mpiexec}" "-np" "${_ranks}")
      endif()
      add_test(NAME "${_name}" COMMAND ${_command})
      set_tests_properties("${_name}" PROPERTIES
        LABELS "integration;quick"
        PROCESSORS "${_ranks}"
        ENVIRONMENT "${IMMERSX_NUMERICAL_TEST_ENVIRONMENT}"
        TIMEOUT 150
        WORKING_DIRECTORY "${_dir}")
      if(_ranks GREATER 1)
        set_property(TEST "${_name}" APPEND PROPERTY LABELS mpi)
      endif()
    endforeach()
  endforeach()
endforeach()
