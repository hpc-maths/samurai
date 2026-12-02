# MPI tests: one GoogleTest executable per file, each registered with CTest
# for 2, 3 and 4 processes (3 catches asymmetries that 2 and 4 hide).
# SINGLE_PROCESS also registers it for 1 process, for the tests whose
# expectations depend on the process count.
# Only configured when WITH_MPI=ON (see tests/CMakeLists.txt).

find_package(MPI REQUIRED COMPONENTS CXX)

set(MPI_TEST_PROCS 2 3 4)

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
    endforeach()
endfunction()

add_mpi_gtest(test_lb_migration)
add_mpi_gtest(test_lb_metrics)
add_mpi_gtest(test_lb_sfc)
add_mpi_gtest(test_lb_sfc_tube)
add_mpi_gtest(test_lb_diffusion)
add_mpi_gtest(test_lb_ghosts)
add_mpi_gtest(test_mr_outer_ghosts SINGLE_PROCESS)
add_mpi_gtest(test_outer_ghosts)
add_mpi_gtest(test_entry_tables_neighbours)
add_mpi_gtest(test_neighbourhood_exchanges)

# A margin too small for the mesh makes the ranks abort with a message instead of waiting for each
# other: this run forces it, and passes when the message is printed.
add_test(NAME test_neighbourhood_exchanges_small_margin_np2
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                 $<TARGET_FILE:test_neighbourhood_exchanges> ${MPIEXEC_POSTFLAGS}
                 --gtest_filter=*a_margin_that_is_too_small_aborts_with_a_message)
set_tests_properties(test_neighbourhood_exchanges_small_margin_np2 PROPERTIES
                     PROCESSORS 2 TIMEOUT 120
                     ENVIRONMENT "SAMURAI_TEST_FORCE_MARGIN=1"
                     PASS_REGULAR_EXPRESSION "does not cover this mesh")
add_mpi_gtest(test_lb_flux)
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
foreach(np 1 2 3 4)
    add_test(NAME test_restart_process_count_read_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:test_restart_process_count> ${MPIEXEC_POSTFLAGS} --gtest_filter=*.read
             WORKING_DIRECTORY ${RESTART_DIR})
    set_tests_properties(test_restart_process_count_read_np${np} PROPERTIES PROCESSORS ${np} TIMEOUT 120
                         FIXTURES_REQUIRED restart_process_count_files)
endforeach()

# Graph construction test (always built with MPI; no external library needed)
add_mpi_gtest(test_lb_graph)

# PETSc block solvers in parallel (only if PETSc is enabled)
if(WITH_PETSC)
    add_mpi_gtest(test_petsc_block_fieldsplit)
    samurai_test_petsc(test_petsc_block_fieldsplit)

    # The explicit/implicit consistency tests of test_fv_operators_petsc (built in
    # tests/) compare op(u) with A*u, so they also check the parallel assembly of
    # square and non-square operators.
    foreach(np 1 ${MPI_TEST_PROCS})
        add_test(NAME test_fv_operators_petsc_explicit_vs_implicit_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:test_fv_operators_petsc> ${MPIEXEC_POSTFLAGS}
                         --gtest_filter=fv_operators.explicit_vs_implicit_*)
        set_tests_properties(test_fv_operators_petsc_explicit_vs_implicit_np${np} PROPERTIES PROCESSORS ${np} TIMEOUT 120)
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
