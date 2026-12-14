# List of files requiring PETSc
set(PETSC_DEMOS
heat.cpp:finite-volume-heat
heat_heterogeneous.cpp:finite-volume-heat-heterogeneous
heat_nonlinear.cpp:finite-volume-heat-nonlinear
stokes_2d.cpp:finite-volume-stokes-2d
lid_driven_cavity.cpp:finite-volume-lid-driven-cavity
diff_heated_cavity.cpp:finite-volume-diff-heated-cavity
nagumo.cpp:finite-volume-nagumo
manual_block_matrix_assembly.cpp:manual_block_matrix_assembly
linear_convection.cpp:finite-volume-linear-convection
)

# List of standard files (without PETSc)
set(STANDARD_DEMOS
AMR_Burgers_Hat.cpp:finite-volume-amr-burgers-hat
level_set_AMR.cpp:finite-volume-level-set-amr
level_set_MRA.cpp:finite-volume-level-set-mra
level_set_from_scratch.cpp:finite-volume-level-set-from-scratch
advection_1d.cpp:finite-volume-advection-1d
advection_2d.cpp:finite-volume-advection-2d
advection_3d.cpp:finite-volume-advection-3d
advection_2d_user_bc.cpp:finite-volume-advection-2d-user-bc
scalar_burgers_2d.cpp:finite-volume-scalar-burgers-2d
linear_convection_obstacle.cpp:finite-volume-linear-convection-obstacle
obstacle_check.cpp:finite-volume-obstacle-check
burgers.cpp:finite-volume-burgers
burgers_mra.cpp:finite-volume-burgers-mra
burgers_os.cpp:finite-volume-burgers-os
)

# List of MPI demos (only if WITH_MPI is enabled)
if(${WITH_MPI})
    list(APPEND STANDARD_DEMOS
        burgers_os_2d_mpi.cpp:finite-volume-burgers-os-2d-mpi
    )
endif()

# Create executables with PETSc
if(${WITH_PETSC})
    message(STATUS "Building demos with PETSc support")

    include(CMakeFindDependencyMacro)
    find_dependency(PkgConfig)
    pkg_check_modules(PETSC REQUIRED PETSc)

    include_directories(${PETSC_INCLUDE_DIRS})

    foreach(demo_entry ${PETSC_DEMOS})
        string(REPLACE ":" ";" demo_parts ${demo_entry})
        list(GET demo_parts 0 source_file)
        list(GET demo_parts 1 executable_name)

        add_executable(${executable_name} ${source_file})
        target_compile_definitions(${executable_name} PUBLIC SAMURAI_WITH_PETSC)
        target_link_libraries(${executable_name} samurai ${PETSC_LINK_LIBRARIES})
    endforeach()

    # 3D variants of two demos
    foreach(demo_entry heat.cpp:finite-volume-heat-3d linear_convection.cpp:finite-volume-linear-convection-3d)
        string(REPLACE ":" ";" demo_parts ${demo_entry})
        list(GET demo_parts 0 source_file)
        list(GET demo_parts 1 executable_name)

        add_executable(${executable_name} ${source_file})
        target_compile_definitions(${executable_name} PUBLIC SAMURAI_WITH_PETSC SAMURAI_DEMO_DIM=3)
        target_link_libraries(${executable_name} samurai ${PETSC_LINK_LIBRARIES})
    endforeach()
endif()

# Create standard executables
foreach(demo_entry ${STANDARD_DEMOS})
    string(REPLACE ":" ";" demo_parts ${demo_entry})
    list(GET demo_parts 0 source_file)
    list(GET demo_parts 1 executable_name)

    add_executable(${executable_name} ${source_file})
    target_link_libraries(${executable_name} samurai)
endforeach()

# Specific options for MSVC
if(MSVC)
    target_compile_options(finite-volume-level-set-from-scratch PUBLIC /bigobj)
    target_compile_options(finite-volume-level-set-amr PUBLIC /bigobj)
    target_compile_options(finite-volume-level-set-mra PUBLIC /bigobj)
endif()
