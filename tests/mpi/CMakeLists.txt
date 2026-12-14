# MPI tests: one GoogleTest executable per file, each registered with CTest
# for 2, 3 and 4 processes (3 catches asymmetries that 2 and 4 hide).
# SINGLE_PROCESS also registers it for 1 process, for the tests whose
# expectations depend on the process count.
# Only configured when WITH_MPI=ON (see tests/CMakeLists.txt).
#
# Every test registered here carries the CTest label `mpi`, and the target
# `mpi_tests` builds every executable they run, so that
#   cmake --build build --target mpi_tests
#   ctest --test-dir build -L mpi
# build and run them all; the MPI job of the CI does exactly that. Register a
# new test with add_mpi_gtest, or label it with add_mpi_test_label, so that the
# CI picks it up.

find_package(MPI REQUIRED COMPONENTS CXX)

set(MPI_TEST_PROCS 2 3 4)

add_custom_target(mpi_tests)

# Labels the tests `mpi` and adds the executable they run to `mpi_tests`.
function(add_mpi_test_label target)
    set_tests_properties(${ARGN} PROPERTIES LABELS mpi)
    add_dependencies(mpi_tests ${target})
endfunction()

function(add_mpi_gtest name)
    cmake_parse_arguments(PARSE_ARGV 1 ARG "SINGLE_PROCESS" "" "")
    set(procs ${MPI_TEST_PROCS})
    if(ARG_SINGLE_PROCESS)
        list(PREPEND procs 1)
    endif()

    add_executable(${name} main.cpp ${name}.cpp)
    target_include_directories(${name} PRIVATE ${SAMURAI_INCLUDE_DIR})

    if(MSVC)
        target_compile_options(${name} PUBLIC /bigobj)
    endif()

    target_link_libraries(${name} samurai gtest)

    foreach(np IN LISTS procs)
        add_test(NAME ${name}_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:${name}> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(${name}_np${np} PROPERTIES PROCESSORS ${np} TIMEOUT 120)
        add_mpi_test_label(${name} ${name}_np${np})
    endforeach()
endfunction()

add_mpi_gtest(test_lb_migration)
add_mpi_gtest(test_lb_metrics)
add_mpi_gtest(test_lb_sfc)
add_mpi_gtest(test_lb_sfc_tube)
add_mpi_gtest(test_lb_diffusion)
add_mpi_gtest(test_lb_ghosts)
add_mpi_gtest(test_mr_outer_ghosts SINGLE_PROCESS)
add_mpi_gtest(test_update_sub_mesh SINGLE_PROCESS)
add_mpi_gtest(test_mr_initial_condition SINGLE_PROCESS)
add_mpi_gtest(test_outer_ghosts)
add_mpi_gtest(test_entry_tables_neighbours)
add_mpi_gtest(test_neighbourhood_exchanges)
add_mpi_gtest(test_neighbour_exchange)
add_mpi_gtest(test_flux_tables_periodic)
add_mpi_gtest(test_graduation_parallel SINGLE_PROCESS)
add_mpi_gtest(test_lb_flux)
add_mpi_gtest(test_flux_hole)
add_mpi_gtest(test_initial_partition)
add_mpi_gtest(test_local_save SINGLE_PROCESS)
add_mpi_gtest(test_save_options SINGLE_PROCESS)

# This suite sweeps a large matrix (stencil size x geometry x decomposition, in
# 2D and 3D) so it needs a longer wall-clock budget than the default MPI tests.
add_mpi_gtest(test_ghost_update_parallel)
foreach(np IN LISTS MPI_TEST_PROCS)
    set_tests_properties(test_ghost_update_parallel_np${np} PROPERTIES TIMEOUT 600)
endforeach()

# Restart files read by another number of processes than the one that wrote
# them: the `write` test runs once on 3 processes, then the `read` test runs on
# fewer, as many and more processes. They share their files through the
# working directory.
add_executable(test_restart_process_count main.cpp test_restart_process_count.cpp)
target_include_directories(test_restart_process_count PRIVATE ${SAMURAI_INCLUDE_DIR})
target_link_libraries(test_restart_process_count samurai gtest)
set(RESTART_DIR ${CMAKE_CURRENT_BINARY_DIR}/restart_process_count)
file(MAKE_DIRECTORY ${RESTART_DIR})
add_test(NAME test_restart_process_count_write_np3
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 3 ${MPIEXEC_PREFLAGS}
                 $<TARGET_FILE:test_restart_process_count> ${MPIEXEC_POSTFLAGS} --gtest_filter=*.write
         WORKING_DIRECTORY ${RESTART_DIR})
set_tests_properties(test_restart_process_count_write_np3 PROPERTIES PROCESSORS 3 TIMEOUT 120
                     FIXTURES_SETUP restart_process_count_files)
add_mpi_test_label(test_restart_process_count test_restart_process_count_write_np3)
foreach(np 1 2 3 4)
    add_test(NAME test_restart_process_count_read_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:test_restart_process_count> ${MPIEXEC_POSTFLAGS} --gtest_filter=*.read
             WORKING_DIRECTORY ${RESTART_DIR})
    set_tests_properties(test_restart_process_count_read_np${np} PROPERTIES PROCESSORS ${np} TIMEOUT 120
                         FIXTURES_REQUIRED restart_process_count_files)
    add_mpi_test_label(test_restart_process_count test_restart_process_count_read_np${np})
endforeach()

# Graph construction test (always built with MPI; no external library needed)
add_mpi_gtest(test_lb_graph)

# PETSc block solvers in parallel (only if PETSc is enabled)
if(WITH_PETSC)
    add_mpi_gtest(test_petsc_block_fieldsplit)
    samurai_test_petsc(test_petsc_block_fieldsplit)
    add_mpi_gtest(test_petsc_domain_shapes)
    samurai_test_petsc(test_petsc_domain_shapes)

    # The explicit/implicit consistency tests of test_fv_operators_petsc (built in
    # tests/) compare op(u) with A*u, so they also check the parallel assembly of
    # square and non-square operators.
    foreach(np 1 ${MPI_TEST_PROCS})
        add_test(NAME test_fv_operators_petsc_explicit_vs_implicit_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:test_fv_operators_petsc> ${MPIEXEC_POSTFLAGS}
                         --gtest_filter=fv_operators.explicit_vs_implicit_*)
        set_tests_properties(test_fv_operators_petsc_explicit_vs_implicit_np${np} PROPERTIES PROCESSORS ${np} TIMEOUT 120)
        add_mpi_test_label(test_fv_operators_petsc test_fv_operators_petsc_explicit_vs_implicit_np${np})
    endforeach()
endif()

# ParMETIS tests (only if ParMETIS is available)
if(SAMURAI_WITH_PARMETIS)
    add_mpi_gtest(test_lb_metis)
    target_compile_definitions(test_lb_metis PRIVATE SAMURAI_WITH_PARMETIS)
    target_link_libraries(test_lb_metis ParMETIS::ParMETIS ParMETIS::Metis)

endif()

# PT-Scotch tests (only if PT-Scotch is available)
if(SAMURAI_WITH_PTSCOTCH)
    add_mpi_gtest(test_lb_scotch)
    target_compile_definitions(test_lb_scotch PRIVATE SAMURAI_WITH_PTSCOTCH)
    target_link_libraries(test_lb_scotch PTScotch::PTScotch PTScotch::Scotch)
endif()
