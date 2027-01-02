add_executable(discontinuous-galerkin-convection-1d convection_1d.cpp)
target_link_libraries(discontinuous-galerkin-convection-1d samurai)
add_executable(discontinuous-galerkin-convection-2d convection_2d.cpp)
target_link_libraries(discontinuous-galerkin-convection-2d samurai)
