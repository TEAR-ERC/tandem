include(CTest)
include(../cmake/doctest.cmake)

find_package(MPI REQUIRED COMPONENTS CXX)
add_executable(test-gf-checkpoint-matrix gf_checkpoint_matrix.cpp)
target_link_libraries(test-gf-checkpoint-matrix PRIVATE PkgConfig::PETSc MPI::MPI_CXX)

# Exercise a different MPI partition when reading the checkpoint.
set(GF_CHECKPOINT_TEST_DIR "${CMAKE_CURRENT_BINARY_DIR}/gf-checkpoint")
file(MAKE_DIRECTORY "${GF_CHECKPOINT_TEST_DIR}")
foreach(mode IN ITEMS write read)
    if(mode STREQUAL "write")
        set(ranks 3)
    else()
        set(ranks 2)
    endif()
    add_test(NAME gf-checkpoint-${mode}
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks} ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:test-gf-checkpoint-matrix> ${MPIEXEC_POSTFLAGS} ${mode}
        WORKING_DIRECTORY "${GF_CHECKPOINT_TEST_DIR}")
    set_tests_properties(gf-checkpoint-${mode} PROPERTIES PROCESSORS ${ranks})
endforeach()
set_tests_properties(gf-checkpoint-write PROPERTIES FIXTURES_SETUP GFCheckpoint)
set_tests_properties(gf-checkpoint-read PROPERTIES FIXTURES_REQUIRED GFCheckpoint)
add_test(NAME gf-checkpoint-cleanup COMMAND ${CMAKE_COMMAND} -E rm -f
    gf-chunked.bin gf-native.bin gf-legacy.bin
    gf-chunked.bin.info gf-native.bin.info gf-legacy.bin.info
    WORKING_DIRECTORY "${GF_CHECKPOINT_TEST_DIR}")
set_tests_properties(gf-checkpoint-cleanup PROPERTIES FIXTURES_CLEANUP GFCheckpoint)

option(RUN_CI_TESTS "Enable CI integration tests" OFF)
set(TEST_DATA_BRANCH "master" CACHE STRING "Branch of tandem_test_data to use")
# Define the list of polynomial degrees that have reference data
set(ORDERS_WITH_REFERENCE_DATA "2;3") # Use a semicolon-separated list for multiple, e.g., "3;4;5"

add_library(test-runner main.cpp)
target_compile_options(test-runner PUBLIC ${CPU_ARCH_FLAGS})
target_include_directories(test-runner PUBLIC
    ../external
)
target_link_libraries(test-runner PUBLIC tandem-lib)

add_library(test-runner-mpi main-mpi.cpp)
target_compile_options(test-runner-mpi PUBLIC ${CPU_ARCH_FLAGS})
target_include_directories(test-runner-mpi PUBLIC
    ../external
)
target_link_libraries(test-runner-mpi PUBLIC tandem-lib)

add_executable(test-basis basis.cpp)
target_link_libraries(test-basis test-runner)
doctest_discover_tests(test-basis)

add_executable(test-form form.cpp)
target_link_libraries(test-form test-runner)
doctest_discover_tests(test-form)

add_executable(test-geometry geometry.cpp)
target_link_libraries(test-geometry test-runner-mpi)
doctest_discover_tests(test-geometry)

add_executable(test-volume-tagging volume_tagging.cpp)
target_link_libraries(test-volume-tagging test-runner-mpi)
doctest_discover_tests(test-volume-tagging)

add_executable(test-parallel parallel.cpp)
target_link_libraries(test-parallel test-runner)
doctest_discover_tests(test-parallel)

add_executable(test-quadrules quadrules.cpp)
target_link_libraries(test-quadrules test-runner)
doctest_discover_tests(test-quadrules)

add_executable(test-io io.cpp)
target_link_libraries(test-io test-runner)
doctest_discover_tests(test-io)

add_executable(test-script script.cpp)
target_link_libraries(test-script test-runner)
doctest_discover_tests(test-script)

add_executable(test-simplex simplex.cpp)
target_link_libraries(test-simplex test-runner)
doctest_discover_tests(test-simplex)

add_executable(test-tensor tensor.cpp)
target_link_libraries(test-tensor test-runner)
doctest_discover_tests(test-tensor)

add_executable(test-util util.cpp)
target_link_libraries(test-util test-runner)
doctest_discover_tests(test-util)

add_executable(test-HDF5MeshParser HDF5MeshParser.cpp)
target_link_libraries(test-HDF5MeshParser test-runner-mpi)
doctest_discover_tests(test-HDF5MeshParser)

add_executable(test-HDF5Writer HDF5Writer.cpp)
target_link_libraries(test-HDF5Writer test-runner-mpi)
doctest_discover_tests(test-HDF5Writer)


if(RUN_CI_TESTS)
    find_package(Python COMPONENTS Interpreter Development REQUIRED)
    find_package(Git REQUIRED)

    # Fetch test data only when needed
    set(TEST_DATA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/test_data")
    if(NOT EXISTS "${TEST_DATA_DIR}/.git")
        execute_process(
            COMMAND ${GIT_EXECUTABLE} clone
            --depth 1
            --branch ${TEST_DATA_BRANCH}
            https://github.com/TEAR-ERC/tandem_test_data
            ${TEST_DATA_DIR}
            RESULT_VARIABLE GIT_CLONE_RESULT
        )
        if(NOT GIT_CLONE_RESULT EQUAL 0)
            message(FATAL_ERROR "Failed to clone test data repository")
        endif()
    else()
        execute_process(
            COMMAND ${GIT_EXECUTABLE} fetch --depth 1 origin ${TEST_DATA_BRANCH}
            WORKING_DIRECTORY ${TEST_DATA_DIR}
            RESULT_VARIABLE GIT_FETCH_RESULT
        )
        if(NOT GIT_FETCH_RESULT EQUAL 0)
            message(WARNING "Failed to fetch test data — using cached branch ${TEST_DATA_BRANCH}")
        endif()

        execute_process(
            COMMAND ${GIT_EXECUTABLE} checkout -B ${TEST_DATA_BRANCH} FETCH_HEAD
            WORKING_DIRECTORY ${TEST_DATA_DIR}
            RESULT_VARIABLE GIT_CHECKOUT_RESULT
        )
        if(NOT GIT_CHECKOUT_RESULT EQUAL 0)
            message(FATAL_ERROR "Failed to checkout branch ${TEST_DATA_BRANCH}")
        endif()

        execute_process(
            COMMAND ${GIT_EXECUTABLE} clean -fd
            WORKING_DIRECTORY ${TEST_DATA_DIR}
            RESULT_VARIABLE GIT_CLEAN_RESULT
        )
        if(NOT GIT_CLEAN_RESULT EQUAL 0)
            message(FATAL_ERROR "Failed to clean working tree for branch ${TEST_DATA_BRANCH}")
        endif()
    endif()

    # Pre-clean to remove stale outputs from any previous test run
    add_test(NAME pre-clean-test-outputs
        COMMAND bash -c
        "source ${CMAKE_CURRENT_SOURCE_DIR}/scripts/cleanup_test_outputs.sh ${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(pre-clean-test-outputs PROPERTIES
        FIXTURES_SETUP PreClean
    )

    # Generate test outputs before any pytest test runs
    add_test(NAME generate-test-outputs
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_test_outputs.sh
        ${CMAKE_BINARY_DIR}
        ${CMAKE_SOURCE_DIR}/test/temp_test_results
        ${DOMAIN_DIMENSION}
        ${POLYNOMIAL_DEGREE}
        ${ENABLE_HDF5}
    )
    set_tests_properties(generate-test-outputs PROPERTIES
        FIXTURES_REQUIRED PreClean
        FIXTURES_SETUP TestData
    )

    # Helper macro for adding Python pytest-based tests
    macro(add_pytest_test test_name file_name)
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${file_name}")
            add_test(
                NAME ${test_name}
                COMMAND ${Python_EXECUTABLE} -m pytest ${file_name} --domain_dimension=${DOMAIN_DIMENSION}
                --polynomial_degree=${POLYNOMIAL_DEGREE}
                WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
            )
            set_tests_properties(${test_name} PROPERTIES
                FIXTURES_REQUIRED TestData
            )
        else()
            message(WARNING "Python test file ${file_name} not found. Skipping test ${test_name}.")
        endif()
    endmacro()

    # Add tests that do not require reference data (they should run for any polynomial degree)
    add_pytest_test("parallel-consistency-test-${DOMAIN_DIMENSION}D-p${POLYNOMIAL_DEGREE}"
        "test_parallel_consistency_static.py")
    add_pytest_test("convergence-test-${DOMAIN_DIMENSION}D-p${POLYNOMIAL_DEGREE}"
        "test_convergence_static.py")

    # HDF5 mesh parser integration test - order-invariant, runs whenever HDF5 is on and dim=2
    if(ENABLE_HDF5 AND DOMAIN_DIMENSION EQUAL 2)
        add_pytest_test("probe-writer-consistency-test-${DOMAIN_DIMENSION}D-p${POLYNOMIAL_DEGREE}" "test_probe_writer_consistency.py")
    endif()
    # HDF5 mesh parser integration test - order-invariant, runs whenever HDF5 is on and dim=3
    if(ENABLE_HDF5 AND DOMAIN_DIMENSION EQUAL 3)
        set(MESH_DIR ${CMAKE_CURRENT_SOURCE_DIR}/test_data/reference_meshes/${DOMAIN_DIMENSION}D)

        configure_file(
            MeshParserIntegrationPaths.h.in
            MeshParserIntegrationPaths.h
        )

        add_executable(test-mesh-parser-integration MeshParserIntegration.cpp)
        target_link_libraries(test-mesh-parser-integration test-runner-mpi)
        target_include_directories(test-mesh-parser-integration PRIVATE
            ${CMAKE_CURRENT_BINARY_DIR}
        )
        doctest_discover_tests(test-mesh-parser-integration
            PROPERTIES FIXTURES_REQUIRED TestData
        )
    endif()

    if(DOMAIN_DIMENSION EQUAL 2)
        add_pytest_test("volume-tagging-correctness-test-${DOMAIN_DIMENSION}D-p${POLYNOMIAL_DEGREE}"
            "test_correctness_volume_tagging.py")
        add_pytest_test("volume-tagging-parallel-consistency-test-${DOMAIN_DIMENSION}D-p${POLYNOMIAL_DEGREE}"
            "test_parallel_consistency_volume_tagging.py")
    endif()
    list(FIND ORDERS_WITH_REFERENCE_DATA "${POLYNOMIAL_DEGREE}" has_reference_data)

    if(${has_reference_data} GREATER -1)
        # Add tests that REQUIRE reference data for specific polynomial degree
        add_pytest_test("static-regression-test-${DOMAIN_DIMENSION}D-p${POLYNOMIAL_DEGREE}"
            "test_regression_static.py")

        if(DOMAIN_DIMENSION EQUAL 2)
            add_pytest_test("SEAS-regression-test-${DOMAIN_DIMENSION}D-p${POLYNOMIAL_DEGREE}" "test_regression_SEAS.py")
        endif()
    else()
        message(STATUS "Skipping regression tests for p=${POLYNOMIAL_DEGREE} (No baseline data available).")

        add_test(NAME "regression-tests-skipped-p${POLYNOMIAL_DEGREE}"
            COMMAND ${CMAKE_COMMAND} -E echo
            "Regression tests skipped for p=${POLYNOMIAL_DEGREE}. No baseline data available. Baseline exists for orders: ${ORDERS_WITH_REFERENCE_DATA}."
        )
        set_tests_properties("regression-tests-skipped-p${POLYNOMIAL_DEGREE}" PROPERTIES
            FIXTURES_REQUIRED TestData
        )
    endif()

    # Remove test outputs after all pytest tests finish
    add_test(NAME cleanup-test-outputs
        COMMAND bash -c
        "source ${CMAKE_CURRENT_SOURCE_DIR}/scripts/cleanup_test_outputs.sh ${CMAKE_SOURCE_DIR}"
    )
    set_tests_properties(cleanup-test-outputs PROPERTIES
        FIXTURES_CLEANUP TestData
    )

endif()
