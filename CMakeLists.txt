cmake_minimum_required(VERSION 3.16)

# Set version
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/version.txt")
  file(READ "${CMAKE_CURRENT_SOURCE_DIR}/version.txt" SAMURAI_VERSION)
  string(STRIP "${SAMURAI_VERSION}" SAMURAI_VERSION)
else()
  message(FATAL_ERROR "File ${CMAKE_CURRENT_SOURCE_DIR}/version.txt not found")
endif()

project(samurai VERSION ${SAMURAI_VERSION} LANGUAGES CXX C)

# Extra CMake search paths (FindParMETIS, FindPTScotch, etc.)
list(APPEND CMAKE_MODULE_PATH "${PROJECT_SOURCE_DIR}/cmake")

# Defines CMAKE_INSTALL_INCLUDEDIR, used by the install interface of the samurai target
include(GNUInstallDirs)

if (NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
endif()

# Avoid warning about DOWNLOAD_EXTRACT_TIMESTAMP in CMake 3.24:
if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24.0")
  cmake_policy(SET CMP0135 NEW)
endif()

# Add project_options v0.44.0
# https://github.com/aminya/project_options
include(FetchContent)
FetchContent_Declare(_project_options URL https://github.com/aminya/project_options/archive/refs/tags/v0.44.0.zip)
FetchContent_MakeAvailable(_project_options)
include(${_project_options_SOURCE_DIR}/Index.cmake)

# install vcpkg dependencies: - should be called before defining project()
option(ENABLE_VCPKG "Use vcpkg to install dependencies" OFF)
option(ENABLE_CONAN_OPTION "Use Conan to install dependencies" OFF)

if(${ENABLE_VCPKG})
  run_vcpkg()
  set(VCPKG_BUILD_TYPE release)
endif()

if(${ENABLE_CONAN_OPTION})
  set(ENABLE_CONAN "ENABLE_CONAN")
endif()

# Enable sanitizers and static analyzers when running the tests
option(CLANG_TIDY "Activate clang-tidy" OFF)
option(CPPCHECK "Activate cppcheck" OFF)
option(IWYU "Activate include-what-you-use" OFF)
option(SAMURAI_ENABLE_CACHE "Use a compiler cache (ccache/sccache) when available" ON)
option(SANITIZERS "Activate sanitizers" OFF)
option(ENABLE_COVERAGE "Activate coverage" OFF)
option(WITH_MPI "Enable MPI" OFF)
option(WITH_OPENMP "Enable OpenMP" OFF)
option(WITH_PETSC "Enable PETSc" OFF)
option(SAMURAI_EMBED_GIT_SHA "Expose the short SHA of the current commit to samurai::git_sha()" ON)
option(SAMURAI_ENABLE_INLINE "Enable inline keyword for performance" ON)
option(SAMURAI_FORCE_INLINE "Force aggressive inlining (takes precedence)" OFF)

set(FIELD_CONTAINER_LIST "xtensor" "eigen3")
set(SAMURAI_FIELD_CONTAINER "xtensor" CACHE STRING "Container to store fields: ${FIELD_CONTAINER_LIST}")
set_property(CACHE SAMURAI_FIELD_CONTAINER PROPERTY STRINGS ${FIELD_CONTAINER_LIST})

set(FLUX_CONTAINER_LIST "array" "xtensor" "eigen3")
set(SAMURAI_FLUX_CONTAINER "xtensor" CACHE STRING "Container to store fluxes: ${FLUX_CONTAINER_LIST}")
set_property(CACHE SAMURAI_FLUX_CONTAINER PROPERTY STRINGS ${FLUX_CONTAINER_LIST})

set(STATIC_MATRIX_CONTAINER_LIST "xtensor" "eigen3")
set(SAMURAI_STATIC_MAT_CONTAINER "xtensor" CACHE STRING "Container to store static matrices: ${STATIC_MATRIX_CONTAINER_LIST}")
set_property(CACHE SAMURAI_STATIC_MAT_CONTAINER PROPERTY STRINGS ${STATIC_MATRIX_CONTAINER_LIST})

set(CELL_LIST_CONTAINER_LIST "flat_map" "list_of_intervals")
set(SAMURAI_CELL_LIST_CONTAINER "flat_map" CACHE STRING "Container to store the rows of a LevelCellList: ${CELL_LIST_CONTAINER_LIST}")
set_property(CACHE SAMURAI_CELL_LIST_CONTAINER PROPERTY STRINGS ${CELL_LIST_CONTAINER_LIST})

SET(FEATURES)

if(${CLANG_TIDY})
  LIST(APPEND FEATURES ENABLE_CLANG_TIDY)
endif()

if(${CPPCHECK})
  LIST(APPEND FEATURES ENABLE_CPPCHECK)
endif()

if(${IWYU})
  LIST(APPEND FEATURES ENABLE_INCLUDE_WHAT_YOU_USE)
endif()

if(${SAMURAI_ENABLE_CACHE})
  LIST(APPEND FEATURES ENABLE_CACHE)
endif()

if(${SANITIZERS})
  LIST(APPEND FEATURES ENABLE_SANITIZER_ADDRESS)
  LIST(APPEND FEATURES ENABLE_SANITIZER_UNDEFINED)
endif()

if(${ENABLE_COVERAGE})
  LIST(APPEND FEATURES ENABLE_COVERAGE)
endif()

message(STATUS "Available FEATURES: ${FEATURES}")
project_options(
  ${FEATURES}
  ENABLE_VS_ANALYSIS
  ${ENABLE_CONAN}
  )

if(${ENABLE_COVERAGE})
  # Tests that run several threads update the same counters: without atomic
  # updates, gcov reads negative hit counts that gcovr rejects.
  target_compile_options(project_options INTERFACE -fprofile-update=atomic)
endif()

add_library(samurai INTERFACE)
target_compile_features(samurai INTERFACE cxx_std_20)
target_link_libraries(samurai INTERFACE project_options project_warnings)

# Expose the samurai version to the C++ code (see include/samurai/version.hpp)
target_compile_definitions(samurai INTERFACE
  SAMURAI_VERSION_MAJOR=${samurai_VERSION_MAJOR}
  SAMURAI_VERSION_MINOR=${samurai_VERSION_MINOR}
  SAMURAI_VERSION_PATCH=${samurai_VERSION_PATCH})

# When the current commit is not exactly on a tag (i.e. not a release), also
# expose its short SHA so that `--info` can display it. Captured at configure
# time; harmless when git is unavailable (e.g. building from a source tarball).
#
# The SHA is a compile definition of every translation unit, and samurai.hpp
# expands it through version.hpp: with a compiler cache, every file that
# includes samurai.hpp is compiled again at each new commit, whatever the
# commit changes. SAMURAI_EMBED_GIT_SHA=OFF leaves the SHA out, for the builds
# that rely on the cache across commits, such as the CI.
find_package(Git QUIET)
if(SAMURAI_EMBED_GIT_SHA AND Git_FOUND AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
  execute_process(
    COMMAND ${GIT_EXECUTABLE} describe --tags --exact-match
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    RESULT_VARIABLE SAMURAI_GIT_ON_TAG
    OUTPUT_QUIET ERROR_QUIET)
  if(NOT SAMURAI_GIT_ON_TAG EQUAL 0)
    execute_process(
      COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
      OUTPUT_VARIABLE SAMURAI_GIT_SHA
      OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    if(SAMURAI_GIT_SHA)
      target_compile_definitions(samurai INTERFACE SAMURAI_GIT_SHA="${SAMURAI_GIT_SHA}")
    endif()
  endif()
endif()

# Includes
set(INCLUDE_DIR "include") # must be relative paths
target_include_directories(samurai INTERFACE "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/${INCLUDE_DIR}>"
  "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")

# Find dependencies:
set(DEPENDENCIES_CONFIGURED HighFive pugixml fmt CLI11)

if(${ENABLE_VCPKG})
  list(APPEND DEPENDENCIES_CONFIGURED hdf5)
endif()

# Force HIGHFIVE_USE_INSTALL_DEPS option to be true
option(HIGHFIVE_USE_INSTALL_DEPS "End applications by default use detected dependencies here" OFF)

foreach(DEPENDENCY ${DEPENDENCIES_CONFIGURED})
  find_package(${DEPENDENCY} CONFIG REQUIRED)
endforeach()

# Link dependencies:
target_link_system_libraries(
  samurai
  INTERFACE
  HighFive
  pugixml::pugixml
  fmt::fmt
  CLI11::CLI11
)

if(SAMURAI_FIELD_CONTAINER MATCHES xtensor)
  message(STATUS "Using xtensor as field container")
  list(APPEND DEPENDENCIES_CONFIGURED xtensor)
  find_package(xtensor CONFIG REQUIRED)

  if (xtensor_VERSION VERSION_LESS_EQUAL "0.25.0")
    message(FATAL_ERROR "xtensor version ${xtensor_VERSION} is too old. Minimum allowed version is 0.26.")
  endif()

  target_link_system_libraries(
    samurai
    INTERFACE
    xtensor
  )

endif()
if(SAMURAI_FIELD_CONTAINER MATCHES eigen3)
  message(STATUS "Using Eigen3 as field container")
endif()

if(SAMURAI_FIELD_CONTAINER MATCHES eigen3 OR SAMURAI_FLUX_CONTAINER MATCHES eigen3 OR SAMURAI_STATIC_MAT_CONTAINER MATCHES eigen3)
  message(STATUS "Using Eigen3 as field container")
  list(APPEND DEPENDENCIES_CONFIGURED Eigen3)
  find_package(Eigen3 CONFIG REQUIRED)
  target_link_system_libraries(
    samurai
    INTERFACE
    Eigen3::Eigen
  )
  target_compile_definitions(samurai INTERFACE EIGEN_ARRAYBASE_PLUGIN="${CMAKE_CURRENT_SOURCE_DIR}/include/samurai/storage/eigen/array_eigen_addons.hpp")
endif()

# The optional features below (OpenMP, MPI, ParMETIS, PT-Scotch, NaN checks,
# statistics) only apply to the targets of this build (BUILD_INTERFACE): an
# installed samurai does not export them. A project that uses it turns each one
# on with the matching option of samuraiConfig.cmake.
if(${WITH_OPENMP})
  find_package(OpenMP)
  if(OpenMP_CXX_FOUND)
      target_link_libraries(samurai INTERFACE "$<BUILD_INTERFACE:OpenMP::OpenMP_CXX>")
      target_compile_definitions(samurai INTERFACE "$<BUILD_INTERFACE:SAMURAI_WITH_OPENMP>")
  else()
      message(FATAL_ERROR "OpenMP not found")
  endif()
endif()

if(${WITH_MPI})
  if (NOT HDF5_IS_PARALLEL)
    message(FATAL_ERROR "HDF5 is not parallel. Please install a parallel version.")
  endif()
  find_package(Boost REQUIRED COMPONENTS serialization mpi)
  # Boost targets are imported, so CMake already treats their headers as system headers.
  target_link_libraries(samurai INTERFACE "$<BUILD_INTERFACE:Boost::serialization;Boost::mpi>")
  target_compile_definitions(samurai INTERFACE "$<BUILD_INTERFACE:SAMURAI_WITH_MPI>")
endif()

# Optional: ParMETIS graph partitioner
option(SAMURAI_WITH_PARMETIS "Enable ParMETIS-based load balancing strategy" OFF)
if(SAMURAI_WITH_PARMETIS AND NOT WITH_MPI)
  message(FATAL_ERROR "SAMURAI_WITH_PARMETIS=ON needs WITH_MPI=ON")
endif()
if(SAMURAI_WITH_PARMETIS)
  find_package(ParMETIS REQUIRED)
  target_link_libraries(samurai INTERFACE "$<BUILD_INTERFACE:ParMETIS::ParMETIS;ParMETIS::Metis>")
  target_compile_definitions(samurai INTERFACE "$<BUILD_INTERFACE:SAMURAI_WITH_PARMETIS>")
endif()

# Optional: PT-Scotch graph partitioner
option(SAMURAI_WITH_PTSCOTCH "Enable PT-Scotch-based load balancing strategy" OFF)
if(SAMURAI_WITH_PTSCOTCH AND NOT WITH_MPI)
  message(FATAL_ERROR "SAMURAI_WITH_PTSCOTCH=ON needs WITH_MPI=ON")
endif()
if(SAMURAI_WITH_PTSCOTCH)
  find_package(PTScotch REQUIRED)
  target_link_libraries(samurai INTERFACE "$<BUILD_INTERFACE:PTScotch::PTScotch;PTScotch::Scotch>")
  target_compile_definitions(samurai INTERFACE "$<BUILD_INTERFACE:SAMURAI_WITH_PTSCOTCH>")
endif()


target_compile_features(samurai INTERFACE cxx_std_20)
# (CMAKE_MODULE_PATH already set above, after project())

OPTION(BUILD_BENCHMARKS "samurai benchmark suite" OFF)
OPTION(BUILD_SNIPPETS "samurai snippets for the documentation" OFF)
OPTION(BUILD_DEMOS "samurai build all demos" OFF)
OPTION(BUILD_TESTS "samurai test suite" OFF)
OPTION(SPLIT_TESTS "samurai split each test and create an executable for each" OFF)
set(SAMURAI_TESTS_COMPILE_OPTIONS "" CACHE STRING "Compile options added to the tests, after those of the build type (e.g. -O1)")
OPTION(WITH_STATS "samurai mesh stats" OFF)
option(SAMURAI_CHECK_NAN "Check NaN in computations" OFF)

if(WITH_STATS)
  find_package(nlohmann_json REQUIRED)
  target_link_libraries(samurai INTERFACE "$<BUILD_INTERFACE:nlohmann_json::nlohmann_json>")
  target_compile_definitions(samurai INTERFACE "$<BUILD_INTERFACE:WITH_STATS>")
endif()

if(SAMURAI_CHECK_NAN)
  target_compile_definitions(samurai INTERFACE "$<BUILD_INTERFACE:SAMURAI_CHECK_NAN>")
endif()

if(SAMURAI_ENABLE_INLINE)
  target_compile_definitions(samurai INTERFACE SAMURAI_ENABLE_INLINE)
endif()

if(SAMURAI_FORCE_INLINE)
  target_compile_definitions(samurai INTERFACE SAMURAI_FORCE_INLINE)
endif()

# The value is only given to the targets of this build (demos, tests). An
# installed samurai does not export it: the samuraiConfig.cmake of the consuming
# project defines it from its own SAMURAI_MAX_LEVEL.
include(cmake/samuraiMaxLevel.cmake)
target_compile_definitions(samurai INTERFACE "$<BUILD_INTERFACE:SAMURAI_MAX_LEVEL=${SAMURAI_MAX_LEVEL}>")

if(BUILD_BENCHMARKS)
  add_subdirectory(benchmark)
endif()

if(BUILD_SNIPPETS)
  include(snippetOutputs)
  add_subdirectory(docs/source/howto/snippet)
  add_subdirectory(docs/source/tutorial/snippet)
  add_subdirectory(docs/source/reference/snippet)
endif()

if(BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

if(BUILD_DEMOS)
  add_subdirectory(demos)
else()
  add_subdirectory(demos EXCLUDE_FROM_ALL)
endif()

if(NOT SAMURAI_FIELD_CONTAINER IN_LIST FIELD_CONTAINER_LIST)
  message(FATAL_ERROR "SAMURAI_FIELD_CONTAINER must be one of: ${FIELD_CONTAINER_LIST}")
else()
  string(TOUPPER ${SAMURAI_FIELD_CONTAINER} SAMURAI_FIELD_CONTAINER)
  target_compile_definitions(samurai INTERFACE SAMURAI_FIELD_CONTAINER_${SAMURAI_FIELD_CONTAINER})
endif()

if(NOT SAMURAI_FLUX_CONTAINER IN_LIST FLUX_CONTAINER_LIST)
    message(FATAL_ERROR "SAMURAI_FLUX_CONTAINER must be one of: ${FLUX_CONTAINER_LIST}")
else()
    string(TOUPPER ${SAMURAI_FLUX_CONTAINER} SAMURAI_FLUX_CONTAINER)
    # Only for the targets of this build: an installed samurai does not export the
    # flux container, the samuraiConfig.cmake of the consuming project defines it
    # from its own SAMURAI_FLUX_CONTAINER.
    target_compile_definitions(samurai INTERFACE "$<BUILD_INTERFACE:SAMURAI_FLUX_CONTAINER_${SAMURAI_FLUX_CONTAINER}>")
endif()

if(NOT SAMURAI_STATIC_MAT_CONTAINER IN_LIST STATIC_MATRIX_CONTAINER_LIST)
    message(FATAL_ERROR "SAMURAI_STATIC_MAT_CONTAINER must be one of: ${STATIC_MATRIX_CONTAINER_LIST}")
else()
    string(TOUPPER ${SAMURAI_STATIC_MAT_CONTAINER} SAMURAI_STATIC_MAT_CONTAINER)
    target_compile_definitions(samurai INTERFACE SAMURAI_STATIC_MAT_CONTAINER_${SAMURAI_STATIC_MAT_CONTAINER})
endif()

if(NOT SAMURAI_CELL_LIST_CONTAINER IN_LIST CELL_LIST_CONTAINER_LIST)
    message(FATAL_ERROR "SAMURAI_CELL_LIST_CONTAINER must be one of: ${CELL_LIST_CONTAINER_LIST}")
else()
    string(TOUPPER ${SAMURAI_CELL_LIST_CONTAINER} SAMURAI_CELL_LIST_CONTAINER)
    target_compile_definitions(samurai INTERFACE SAMURAI_CELL_LIST_CONTAINER_${SAMURAI_CELL_LIST_CONTAINER})
endif()

# Package the project. samurai is header-only, so the installed package does not
# depend on the pointer size: ARCH_INDEPENDENT lets 32-bit consumers find it.
package_project(
  TARGETS samurai project_options project_warnings
  ARCH_INDEPENDENT
  INTERFACE_DEPENDENCIES_CONFIGURED ${DEPENDENCIES_CONFIGURED}
  INTERFACE_INCLUDES ${INCLUDE_DIR}
)

# Append the content of the file cmake/samuraiConfig.cmake.in to the samurai.Config.cmake generated by the function `package_project`
# cmake/samuraiMaxLevel.cmake goes first: samuraiConfig.cmake.in uses SAMURAI_MAX_LEVEL.
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/cmake/samuraiMaxLevel.cmake MAX_LEVEL_TO_APPEND)
file(APPEND "${CMAKE_BINARY_DIR}/CMakeFiles/samuraiConfig.cmake.install" "${MAX_LEVEL_TO_APPEND}")
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/cmake/samuraiConfig.cmake.in CONFIG_TO_APPEND)
file(APPEND "${CMAKE_BINARY_DIR}/CMakeFiles/samuraiConfig.cmake.install" ${CONFIG_TO_APPEND})
# samuraiConfig.cmake finds ParMETIS and PT-Scotch with these modules.
install(FILES cmake/FindParMETIS.cmake cmake/FindPTScotch.cmake DESTINATION "${CMAKE_INSTALL_DATADIR}/samurai")
