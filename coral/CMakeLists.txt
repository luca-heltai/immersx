cmake_minimum_required(VERSION 3.18)

set(_immersx_coral_include_dir "${CMAKE_CURRENT_SOURCE_DIR}/include")
set(_immersx_coral_install_dir "${CMAKE_INSTALL_LIBDIR}/immersx/coral")

function(immersx_native_graph example directory parameters outputs)
  set(_test "ImmersX.Coral.Graph.${example}${_postfix}")
  add_test(NAME "${_test}"
    COMMAND ${CMAKE_COMMAND}
            -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
            -DPLUGIN=$<TARGET_FILE:${_plugin}>
            -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/${directory}/${example}.json
            -DPARAMETERS_SOURCE=${parameters}
            -DWORKING_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/graph_${example}${_postfix}
            -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
            -DEXPECTED_OUTPUTS=${outputs}
            -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
  set_tests_properties("${_test}" PROPERTIES
    LABELS "integration;quick;mpi" TIMEOUT 115)
endfunction()

function(immersx_configure_lifted_poisson_graph input_directory output_directory)
  set(LIFTED_GRAPH_PARAMETERS
    "${input_directory}/lifted_poisson_primitives_3d.prm")
  set(LIFTED_GRAPH_OUTPUT "${output_directory}")
  set(LIFTED_GRAPH_MODAL_DATA "0.3;0;0")
  set(LIFTED_GRAPH_DATA_FIELDS "")
  if(DEAL_II_WITH_SYMENGINE)
    set(LIFTED_GRAPH_MODAL_DATA "1+r*r+0.01*h;0.1*r;0.2*r")
    set(LIFTED_GRAPH_DATA_FIELDS "r=cell:radius,h=point:height")
  endif()
  configure_file(examples/lifted_poisson_primitives_3d.prm.in
    "${LIFTED_GRAPH_PARAMETERS}" @ONLY)
  configure_file(examples/lifted_poisson_primitives_3d.json.in
    "${input_directory}/lifted_poisson_primitives_3d.json" @ONLY)
endfunction()

immersx_configure_lifted_poisson_graph(
  "${CMAKE_CURRENT_BINARY_DIR}/examples"
  "${CMAKE_CURRENT_BINARY_DIR}/lifted_poisson_output")

function(immersx_configure_lifted_elasticity_graph input_directory output_directory)
  set(LIFTED_ELASTICITY_PARAMETERS
    "${input_directory}/lifted_elasticity_3d.prm")
  set(LIFTED_ELASTICITY_OUTPUT "${output_directory}")
  configure_file(examples/lifted_elasticity_3d.prm.in
    "${LIFTED_ELASTICITY_PARAMETERS}" @ONLY)
  configure_file(examples/lifted_elasticity_3d.json.in
    "${input_directory}/lifted_elasticity_3d.json" @ONLY)
endfunction()

immersx_configure_lifted_elasticity_graph(
  "${CMAKE_CURRENT_BINARY_DIR}/examples"
  "${CMAKE_CURRENT_BINARY_DIR}/lifted_elasticity_output")

foreach(_build_type ${_d2_build_types})
  if(NOT _build_type IN_LIST IMMERSX_REQUESTED_BUILD_TYPES)
    continue()
  endif()

  string(TOUPPER "${_build_type}" _build_type_upper)
  set(_postfix "${${_build_type}_postfix}")
  set(_immersx_library "immersx_lib${_postfix}")
  get_target_property(_coral_core_location
    coral::core IMPORTED_LOCATION_${_build_type_upper})
  if(NOT _coral_core_location)
    get_target_property(_coral_core_location
      coral::core IMPORTED_LOCATION)
  endif()
  if(_coral_core_location)
    get_filename_component(_coral_core_directory
      "${_coral_core_location}" DIRECTORY)
    set(_coral_test_environment
      "DYLD_LIBRARY_PATH=${_coral_core_directory}"
      "LD_LIBRARY_PATH=${_coral_core_directory}")
  endif()

  foreach(_spacedim RANGE 1 3)
    set(_plugin "coral_backend_immersx_${_spacedim}${_postfix}")
    add_library(${_plugin} MODULE
      source/plugin_${_spacedim}d.cc
      source/adapters.cc
      source/frequency.cc)
    target_compile_definitions(${_plugin} PRIVATE IMMERSX_CORAL_SPACEDIM=${_spacedim})
    if(_spacedim GREATER 1)
      target_sources(${_plugin} PRIVATE source/applications.cc)
    endif()
    if(_spacedim EQUAL 2)
      target_sources(${_plugin}
        PRIVATE source/ida_elastodynamics_2d.cc)
    elseif(_spacedim EQUAL 3)
      target_sources(${_plugin}
        PRIVATE source/coupled_poisson_elasticity_3d.cc
                source/reduced_poisson_3d.cc
                source/lifted_poisson_3d.cc
                source/lifted_elasticity_3d.cc
                source/vascular.cc)
      if(IMMERSX_WITH_METRIC_FLOW_X AND DEAL_II_WITH_SUNDIALS)
        target_sources(${_plugin} PRIVATE source/metric_flow_x.cc)
      endif()
    endif()

    target_compile_features(${_plugin} PRIVATE cxx_std_20)
    target_include_directories(${_plugin}
      PRIVATE
        "${_immersx_coral_include_dir}"
        "${CMAKE_SOURCE_DIR}/include"
        "${CMAKE_SOURCE_DIR}/apps"
        "${CMAKE_BINARY_DIR}/include")
    target_link_libraries(${_plugin}
      ${_immersx_library}
      coral::core)
    DEAL_II_SETUP_TARGET(${_plugin} ${_build_type_upper})

    # GCC 12 reports a false positive in libstdc++'s _Rb_tree while
    # optimizing Coral's nlohmann::json registry construction. Keep the
    # workaround limited to optimized Coral plugins.
    if(_build_type STREQUAL "Release" AND
       CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
       CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12 AND
       CMAKE_CXX_COMPILER_VERSION VERSION_LESS 13)
      target_compile_options(${_plugin} PRIVATE -Wno-array-bounds)
    endif()

    set_target_properties(${_plugin} PROPERTIES
      OUTPUT_NAME "coral_backend_immersx_${_spacedim}${_postfix}"
      INSTALL_RPATH_USE_LINK_PATH TRUE)
    if(APPLE)
      set_property(TARGET ${_plugin} APPEND PROPERTY
        BUILD_RPATH "$<TARGET_FILE_DIR:${_immersx_library}>")
      set_target_properties(${_plugin} PROPERTIES
        INSTALL_RPATH "@loader_path/../..")
    elseif(UNIX)
      set_property(TARGET ${_plugin} APPEND PROPERTY
        BUILD_RPATH "$<TARGET_FILE_DIR:${_immersx_library}>")
      set_target_properties(${_plugin} PROPERTIES
        INSTALL_RPATH "$ORIGIN/../..")
    endif()

    install(TARGETS ${_plugin}
      LIBRARY DESTINATION "${_immersx_coral_install_dir}"
      RUNTIME DESTINATION "${_immersx_coral_install_dir}")

    if(TARGET coral::coral)
      set(_registry
        "${CMAKE_CURRENT_BINARY_DIR}/registry_${_spacedim}d${_postfix}.json")
      if(DEFINED DEAL_II_WITH_VTK AND DEAL_II_WITH_VTK)
        set(_vtk_registry_test TRUE)
      else()
        set(_vtk_registry_test FALSE)
      endif()
      add_test(NAME "ImmersX.Coral.Registry.${_spacedim}d${_postfix}"
        COMMAND ${CMAKE_COMMAND}
                -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                -DPLUGIN=$<TARGET_FILE:${_plugin}>
                -DREGISTRY=${_registry}
                -DSPACEDIM=${_spacedim}
                -DVTK_AVAILABLE=${_vtk_registry_test}
                -DSUNDIALS_AVAILABLE=${DEAL_II_WITH_SUNDIALS}
                -DMETRIC_FLOW_AVAILABLE=${IMMERSX_WITH_METRIC_FLOW_X}
                -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_registry.cmake")
      set_tests_properties(
        "ImmersX.Coral.Registry.${_spacedim}d${_postfix}"
        PROPERTIES LABELS "unit;quick"
                   TIMEOUT 115
                   ENVIRONMENT "${_coral_test_environment}")

      # These editor examples end in values and have no output file to compare.
      if(IMMERSX_ENABLE_CORAL_GRAPH_TESTS AND _spacedim EQUAL 2)
        foreach(_example
            ui_finite_element_space_poisson_2d
            ui_finite_element_space_elastic_static_2d
            ui_scalar_vector_fields_elastic_static_2d)
          set(_test "ImmersX.Coral.Graph.Validate.${_example}${_postfix}")
          add_test(NAME "${_test}"
            COMMAND coral::coral -p $<TARGET_FILE:${_plugin}> validate
                    "${CMAKE_CURRENT_SOURCE_DIR}/examples/${_example}.json")
          set_tests_properties("${_test}" PROPERTIES
            LABELS "integration;quick;mpi"
            TIMEOUT 115
            ENVIRONMENT "${_coral_test_environment}")
        endforeach()
      endif()

      if(IMMERSX_ENABLE_CORAL_GRAPH_TESTS AND _spacedim EQUAL 3)
        if(NOT IMMERSX_PYTHON_EXECUTABLE)
          message(FATAL_ERROR "Coral Robin graph checks require Python 3.")
        endif()
        find_program(_robin_mpiexec NAMES mpirun mpiexec)
        set(_robin_ranks 1)
        if(_robin_mpiexec)
          list(APPEND _robin_ranks 2)
        endif()
        foreach(_family scalar elasticity)
          foreach(_case mms overlap negative nonfinite)
            foreach(_ranks IN LISTS _robin_ranks)
              set(_test
                "ImmersX.Coral.Graph.Robin.${_family}.${_case}.${_ranks}Rank${_postfix}")
              add_test(NAME "${_test}"
                COMMAND "${IMMERSX_PYTHON_EXECUTABLE}"
                  "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_robin_graph.py"
                  --coral $<TARGET_FILE:coral::coral>
                  --plugin $<TARGET_FILE:${_plugin}>
                  --graph "${CMAKE_CURRENT_SOURCE_DIR}/examples/robin_${_family}_3d.json"
                  --parameters "${CMAKE_CURRENT_SOURCE_DIR}/examples/robin_${_family}_3d.prm"
                  --working-directory
                    "${CMAKE_CURRENT_BINARY_DIR}/graph_robin_${_family}_${_case}_${_ranks}${_postfix}"
                  --family "${_family}" --case "${_case}"
                  --ranks "${_ranks}" --mpiexec "${_robin_mpiexec}")
              set_tests_properties("${_test}" PROPERTIES
                LABELS "integration;quick" TIMEOUT 115 PROCESSORS "${_ranks}"
                ENVIRONMENT "${_coral_test_environment}")
              if(_ranks GREATER 1)
                set_property(TEST "${_test}" APPEND PROPERTY LABELS "mpi")
              endif()
            endforeach()
          endforeach()
        endforeach()
      endif()

      if(IMMERSX_ENABLE_CORAL_GRAPH_TESTS)
        set(_examples "${CMAKE_CURRENT_SOURCE_DIR}/examples")
        if(_spacedim EQUAL 2)
          immersx_native_graph(dynamic_biot_2d examples
            "${_examples}/dynamic_biot_2d.prm" "output/biot_balances.csv,output/biot_0.vtu")
          immersx_native_graph(theta_biot_2d examples
            "${_examples}/theta_biot_2d.prm" "theta_biot_2d_used.prm,pore_pressure.succeeded")
          if(DEAL_II_WITH_SUNDIALS)
            immersx_native_graph(ida_biot_2d examples
              "${_examples}/ida_biot_2d.prm" "ida_biot_2d_used.prm,pore_pressure.succeeded")
            immersx_native_graph(kinsol_poisson_2d examples
              "${_examples}/poisson_2d.prm" "output/poisson_2d.pvd")
          endif()
        elseif(_spacedim EQUAL 3)
          immersx_native_graph(fitted_vessel_3d examples
            "${_examples}/fitted_vessel_3d.prm" "vessel.msh,diagnostics.json")
          if(DEAL_II_WITH_VTK AND DEAL_II_GMSH_WITH_API)
            file(READ "${CMAKE_BINARY_DIR}/data/vascularization/liver_smoke/smoke.prm" _liver)
            string(REGEX REPLACE "set Output directory = [^\n]+" "set Output directory = result"
              _liver "${_liver}")
            file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/liver_3d.prm" "${_liver}")
            immersx_native_graph(liver_3d tests
              "${CMAKE_CURRENT_BINARY_DIR}/liver_3d.prm" "result/summary.csv")
          endif()
        endif()
      endif()

      if(IMMERSX_ENABLE_CORAL_GRAPH_TESTS AND _spacedim EQUAL 2)
        # No plugin.MPI block here. The CLI would otherwise force one worker.
        set(_test "ImmersX.Coral.Graph.ThreadedParameters2D${_postfix}")
        add_test(NAME "${_test}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/threaded_parameters.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/tests/threaded_parameters.prm
                  -DWORKING_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/threaded_parameters${_postfix}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DCORAL_WORKERS=4
                  -DEXPECTED_OUTPUTS=threaded_parameters_used.prm
                  -DEXPECTED_USED_PARAMETER_FILE=threaded_parameters_used.prm
                  "-DEXPECTED_USED_PARAMETER_MARKERS== bulk_field|= embedded_field"
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties("${_test}" PROPERTIES
          LABELS "integration;quick;mpi" PROCESSORS 4 TIMEOUT 120)

        set(_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_poisson_2d${_postfix}")
        add_test(NAME "ImmersX.Coral.Graph.Poisson2D${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_2d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_2d.prm
                  -DEXPECTED_USED_PARAMETER_FILE=poisson_2d_used.prm
                  "-DEXPECTED_USED_PARAMETER_MARKERS=set Initial refinement|= 1"
                  -DWORKING_DIRECTORY=${_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.Poisson2D${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)

        set(_serial_initialization_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_poisson_2d_serial${_postfix}")
        add_test(NAME "ImmersX.Coral.Graph.Poisson2DSerial${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_2d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_2d.prm
                  -DWORKING_DIRECTORY=${_serial_initialization_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DSTRIP_PLUGIN_CONFIGURATION=ON
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.Poisson2DSerial${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)

        set(_weak_terms_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_poisson_weak_terms_2d${_postfix}")
        add_test(NAME "ImmersX.Coral.Graph.PoissonWeakTerms2D${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_weak_terms_2d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_2d.prm
                  -DWORKING_DIRECTORY=${_weak_terms_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DOUTPUT_FILE=output/poisson_2d.pvd
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.PoissonWeakTerms2D${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)

        set(_primitive_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_poisson_primitives_2d${_postfix}")
        add_test(NAME "ImmersX.Coral.Graph.PoissonPrimitives2D${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_primitives_2d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_primitives_2d.prm
                  -DWORKING_DIRECTORY=${_primitive_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DOUTPUT_FILE=output/solution.pvd
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.PoissonPrimitives2D${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)

        set(_primitive_first_run_parameter_file
          "generated/parameters/poisson_primitives_first_run.prm")
        set(_primitive_first_run_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_poisson_primitives_first_run_2d${_postfix}")
        add_test(NAME "ImmersX.Coral.Graph.PoissonPrimitivesFirstRun2D${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_primitives_2d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_primitives_2d.prm
                  -DSKIP_PARAMETER_COPY=ON
                  -DPARAMETER_REFERENCE=${_primitive_first_run_parameter_file}
                  -DEXPECTED_PARAMETER_FILE=${_primitive_first_run_parameter_file}
                  "-DEXPECTED_PARAMETER_MARKERS=set Initial refinement|= 0|set Output directory|= ."
                  -DWORKING_DIRECTORY=${_primitive_first_run_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DOUTPUT_FILE=solution.pvd
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.PoissonPrimitivesFirstRun2D${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)

        set(_primitive_first_run_serial_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_poisson_primitives_first_run_2d_serial${_postfix}")
        add_test(NAME "ImmersX.Coral.Graph.PoissonPrimitivesFirstRun2DSerial${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_primitives_2d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_primitives_2d.prm
                  -DSKIP_PARAMETER_COPY=ON
                  -DPARAMETER_REFERENCE=${_primitive_first_run_parameter_file}
                  -DEXPECTED_PARAMETER_FILE=${_primitive_first_run_parameter_file}
                  "-DEXPECTED_PARAMETER_MARKERS=set Initial refinement|= 0|set Output directory|= ."
                  -DWORKING_DIRECTORY=${_primitive_first_run_serial_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DOUTPUT_FILE=solution.pvd
                  -DSTRIP_PLUGIN_CONFIGURATION=ON
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.PoissonPrimitivesFirstRun2DSerial${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)

        set(_primitive_vtk_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_poisson_primitives_vtk_2d${_postfix}")
        add_test(NAME "ImmersX.Coral.Graph.PoissonPrimitivesVTK2D${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_primitives_vtk_2d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_primitives_vtk_2d.prm
                  -DINPUT_FILES=${CMAKE_CURRENT_SOURCE_DIR}/examples/poisson_primitives_vtk_2d.vtk
                  -DWORKING_DIRECTORY=${_primitive_vtk_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DOUTPUT_FILE=output/solution.pvd
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.PoissonPrimitivesVTK2D${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)

        find_program(_immersx_coral_mpiexec NAMES mpirun mpiexec)
        set(_co_refinement_ranks 1)
        if(_immersx_coral_mpiexec)
          list(APPEND _co_refinement_ranks 2)
        endif()
        foreach(_ranks IN LISTS _co_refinement_ranks)
          set(_co_refinement_test
            "ImmersX.Coral.Graph.LocalCoRefinement2D.${_ranks}Rank${_postfix}")
          add_test(NAME "${_co_refinement_test}"
            COMMAND ${CMAKE_COMMAND}
                    -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                    -DPLUGIN=$<TARGET_FILE:${_plugin}>
                    -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/local_co_refinement_2d.json
                    -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/local_co_refinement_2d.prm
                    "-DINPUT_FILES=${CMAKE_CURRENT_SOURCE_DIR}/examples/local_co_refinement_space_2d.vtk;${CMAKE_CURRENT_SOURCE_DIR}/examples/local_co_refinement_embedded_2d.vtk"
                    -DWORKING_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/graph_local_co_refinement_2d_${_ranks}${_postfix}
                    -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                    -DOUTPUT_FILE=output/solution.pvd
                    -DMPIEXEC=${_immersx_coral_mpiexec}
                    -DMPI_RANKS=${_ranks}
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
          set_tests_properties("${_co_refinement_test}"
            PROPERTIES LABELS "integration;quick;mpi"
                       PROCESSORS ${_ranks}
                       TIMEOUT 300)
        endforeach()

        set(_static_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_elastic_static_2d${_postfix}")
        add_test(NAME "ImmersX.Coral.Graph.ElasticStatic2D${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/elastic_static_2d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/elastic_static_2d.prm
                  -DWORKING_DIRECTORY=${_static_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DOUTPUT_FILE=output/elastic_static.pvd
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.ElasticStatic2D${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)

        set(_primitive_static_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_elastic_static_primitives_2d${_postfix}")
        add_test(NAME "ImmersX.Coral.Graph.ElasticStaticPrimitives2D${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/elastic_static_primitives_2d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/elastic_static_primitives_2d.prm
                  -DWORKING_DIRECTORY=${_primitive_static_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DOUTPUT_FILE=output/elastic_static_primitives.pvd
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.ElasticStaticPrimitives2D${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)

        set(_elastodynamics_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_elastodynamics_2d${_postfix}")
        add_test(NAME "ImmersX.Coral.Graph.Elastodynamics2D${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/elastodynamics_2d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/elastodynamics_2d.prm
                  -DWORKING_DIRECTORY=${_elastodynamics_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DOUTPUT_FILE=output/elastodynamics.pvd
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.Elastodynamics2D${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)

        if(DEAL_II_WITH_SUNDIALS)
          set(_ida_elastodynamics_graph_working_directory
            "${CMAKE_CURRENT_BINARY_DIR}/graph_ida_elastodynamics_2d${_postfix}")
          add_test(NAME "ImmersX.Coral.Graph.IDAElastodynamics2D${_postfix}"
            COMMAND ${CMAKE_COMMAND}
                    -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                    -DPLUGIN=$<TARGET_FILE:${_plugin}>
                    -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/ida_elastodynamics_2d.json
                    -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/ida_elastodynamics_2d.prm
                    -DWORKING_DIRECTORY=${_ida_elastodynamics_graph_working_directory}
                    -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                    -DOUTPUT_FILE=output/ida_elastodynamics.pvd
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
          set_tests_properties(
            "ImmersX.Coral.Graph.IDAElastodynamics2D${_postfix}"
            PROPERTIES LABELS "integration;quick;mpi"
                       TIMEOUT 300)
        endif()

        set(_coupled_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_coupled_poisson_2d${_postfix}")
        add_test(NAME "ImmersX.Coral.Graph.CoupledPoisson2D${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/coupled_poisson_2d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/coupled_poisson_2d.prm
                  -DWORKING_DIRECTORY=${_coupled_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DEXPECTED_OUTPUTS=output/bulk_solution.pvd,output/embedded_solution.pvd,output/coupled_multiplier.pvd
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.CoupledPoisson2D${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)

        set(_fiber_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_fiber_reinforced_elastodynamics_2d${_postfix}")
        add_test(
          NAME "ImmersX.Coral.Graph.FiberReinforcedElastodynamics2D${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/fiber_reinforced_elastodynamics_2d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/fiber_reinforced_elastodynamics_2d.prm
                  -DWORKING_DIRECTORY=${_fiber_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DOUTPUT_FILE=output/interaction/velocity_multiplier.pvd
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.FiberReinforcedElastodynamics2D${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)
      endif()

      if(IMMERSX_ENABLE_CORAL_GRAPH_TESTS AND _spacedim EQUAL 3)
        find_program(_immersx_coral_mpiexec NAMES mpirun mpiexec REQUIRED)
        foreach(_ranks 1 2)
          set(_lifted_working_directory
            "${CMAKE_CURRENT_BINARY_DIR}/graph_lifted_poisson_3d_${_ranks}${_postfix}")
          set(_lifted_inputs
            "${CMAKE_CURRENT_BINARY_DIR}/lifted_inputs_${_ranks}${_postfix}")
          immersx_configure_lifted_poisson_graph(
            "${_lifted_inputs}" "${_lifted_working_directory}/output")
          add_test(NAME "ImmersX.Coral.Graph.LiftedPoisson3D.${_ranks}Rank${_postfix}"
            COMMAND ${CMAKE_COMMAND}
              -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
              -DPLUGIN=$<TARGET_FILE:${_plugin}>
              -DGRAPH_SOURCE=${_lifted_inputs}/lifted_poisson_primitives_3d.json
              -DPARAMETERS_SOURCE=${_lifted_inputs}/lifted_poisson_primitives_3d.prm
              -DWORKING_DIRECTORY=${_lifted_working_directory}
              -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
              -DMPIEXEC=${_immersx_coral_mpiexec}
              -DMPI_RANKS=${_ranks}
              -DEXPECTED_OUTPUTS=output/u.pvd,output/lambda.pvd,output/lifted.vtu
              -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
          set_tests_properties("ImmersX.Coral.Graph.LiftedPoisson3D.${_ranks}Rank${_postfix}"
            PROPERTIES LABELS "integration;quick" TIMEOUT 300)
          if(_ranks GREATER 1)
            set_property(TEST "ImmersX.Coral.Graph.LiftedPoisson3D.${_ranks}Rank${_postfix}"
              APPEND PROPERTY LABELS mpi)
          endif()
        endforeach()
        find_program(_immersx_coral_mpiexec NAMES mpirun mpiexec)
        set(_lifted_elasticity_ranks 1)
        if(_immersx_coral_mpiexec)
          list(APPEND _lifted_elasticity_ranks 2)
        endif()
        foreach(_ranks IN LISTS _lifted_elasticity_ranks)
          set(_test "ImmersX.Coral.Graph.LiftedElasticity3D.${_ranks}Rank${_postfix}")
          set(_elasticity_working_directory
            "${CMAKE_CURRENT_BINARY_DIR}/graph_lifted_elasticity_3d_${_ranks}${_postfix}")
          set(_elasticity_inputs
            "${CMAKE_CURRENT_BINARY_DIR}/lifted_elasticity_inputs_${_ranks}${_postfix}")
          immersx_configure_lifted_elasticity_graph(
            "${_elasticity_inputs}" "${_elasticity_working_directory}/output")
          add_test(NAME "${_test}"
            COMMAND ${CMAKE_COMMAND}
                    -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                    -DPLUGIN=$<TARGET_FILE:${_plugin}>
                    -DGRAPH_SOURCE=${_elasticity_inputs}/lifted_elasticity_3d.json
                    -DPARAMETERS_SOURCE=${_elasticity_inputs}/lifted_elasticity_3d.prm
                    -DSKIP_PARAMETER_COPY=ON
                    -DWORKING_DIRECTORY=${_elasticity_working_directory}
                    -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                    -DEXPECTED_OUTPUTS=output/displacement.pvd,output/multiplier.pvd
                    -DMPIEXEC=${_immersx_coral_mpiexec}
                    -DMPI_RANKS=${_ranks}
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
          set_tests_properties("${_test}" PROPERTIES
            LABELS "integration;quick" TIMEOUT 300 PROCESSORS "${_ranks}")
          if(_ranks GREATER 1)
            set_property(TEST "${_test}" APPEND PROPERTY LABELS "mpi")
          endif()
        endforeach()
        set(_coupled_elasticity_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_coupled_poisson_elasticity_3d${_postfix}")
        add_test(
          NAME "ImmersX.Coral.Graph.CoupledPoissonElasticity3D${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/coupled_poisson_elasticity_3d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/coupled_poisson_elasticity_3d.prm
                  -DWORKING_DIRECTORY=${_coupled_elasticity_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DOUTPUT_FILE=output/coupled_poisson_elasticity_diagnostics.txt
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.CoupledPoissonElasticity3D${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)

        set(_fiber_3d_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_fiber_reinforced_elastodynamics_3d${_postfix}")
        add_test(
          NAME "ImmersX.Coral.Graph.FiberReinforcedElastodynamics3D${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/fiber_reinforced_elastodynamics_3d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/fiber_reinforced_elastodynamics_3d.prm
                  -DWORKING_DIRECTORY=${_fiber_3d_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DOUTPUT_FILE=output/interaction/velocity_multiplier.pvd
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.FiberReinforcedElastodynamics3D${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)

        set(_reduced_poisson_graph_working_directory
          "${CMAKE_CURRENT_BINARY_DIR}/graph_reduced_poisson_3d${_postfix}")
        add_test(NAME "ImmersX.Coral.Graph.ReducedPoisson3D${_postfix}"
          COMMAND ${CMAKE_COMMAND}
                  -DCORAL_EXECUTABLE=$<TARGET_FILE:coral::coral>
                  -DPLUGIN=$<TARGET_FILE:${_plugin}>
                  -DGRAPH_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/reduced_poisson_3d.json
                  -DPARAMETERS_SOURCE=${CMAKE_CURRENT_SOURCE_DIR}/examples/reduced_poisson_3d.prm
                  -DWORKING_DIRECTORY=${_reduced_poisson_graph_working_directory}
                  -DCORAL_LIBRARY_DIRECTORY=${_coral_core_directory}
                  -DOUTPUT_FILE=output/reduced_poisson.pvd
                  -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/run_graph.cmake")
        set_tests_properties(
          "ImmersX.Coral.Graph.ReducedPoisson3D${_postfix}"
          PROPERTIES LABELS "integration;quick;mpi"
                     TIMEOUT 300)
      endif()
    endif()
  endforeach()
endforeach()

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/examples/"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/immersx/coral/examples")
